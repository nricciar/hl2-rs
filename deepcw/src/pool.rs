//! A small pool of decoders, for callers with many signals at once.
//!
//! The skimmer watches a whole band and may have a dozen stations going at the
//! same time. Each one needs its own window through the model, and at a few
//! tens of ms apiece that is real work — enough to stall the skimmer's own
//! thread if it were done inline, and enough to be worth spreading across
//! cores.
//!
//! Jobs are keyed so results can be matched back to whatever the caller is
//! tracking, and they come back in whatever order they finish. Submission never
//! blocks: when the pool is saturated the job is refused and the caller decides
//! what that means — for a skimmer it means this station waits for the next
//! round, which is exactly right.
//!
//! **Per-caller replies (hl2-rs change).** Upstream returned every result on
//! one channel owned by the pool. hl2-rs runs one skimmer per RX slot (up to
//! four bands at once) and wants them to share *one* bounded set of inference
//! threads rather than each spinning up its own, so each job carries the
//! [`Reply`] sender of whoever submitted it and the result goes straight back
//! there. No router thread, and a skimmer that is torn down simply drops its
//! receiver — results for it are discarded by the worker.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crossbeam_channel::{Receiver, Sender, bounded};

use crate::ctc::Decoded;
use crate::model::{Decoder, Error, Window};

/// Where a job's result goes: `(key, result)`.
pub type Reply = Sender<(u64, Result<Decoded, Error>)>;

/// A window to decode, tagged with whatever the caller calls it, and the
/// channel its result should be sent back on.
pub struct Job {
    pub key: u64,
    pub window: Window,
    pub reply: Reply,
}

/// Worker threads sharing the one loaded model.
pub struct Pool {
    jobs: Sender<Job>,
    in_flight: Arc<AtomicUsize>,
    threads: usize,
    _threads: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    /// Spawn `threads` decoders, sharing one inference pool of the same size.
    /// Clamped to at least one.
    ///
    /// The two numbers are deliberately the same. `threads` decides how many
    /// windows may be *in* the model at once; the inference pool decides how many
    /// cores they may use between them. Left to itself rten gives every decode
    /// the whole machine, so without the second bound the first one multiplies
    /// rather than caps — see [`Decoder::with_thread_pool`].
    pub fn new(threads: usize) -> Result<Self, Error> {
        crate::model::preload()?;
        let threads = threads.max(1);
        let infer = Arc::new(crate::ThreadPool::with_num_threads(threads));

        // Room for a round of work and a little slack, so a caller submitting a
        // batch is not refused halfway through it.
        let (job_tx, job_rx) = bounded::<Job>(threads * 4);
        let in_flight = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(threads);
        for n in 0..threads {
            let jobs: Receiver<Job> = job_rx.clone();
            let counter = Arc::clone(&in_flight);
            let infer = Arc::clone(&infer);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("hl2-deepcw-{n}"))
                    .spawn(move || {
                        let mut decoder = match Decoder::with_thread_pool(infer) {
                            Ok(d) => d,
                            Err(e) => {
                                eprintln!("[DEEPCW] pool thread failed to start: {e}");
                                return;
                            }
                        };
                        while let Ok(job) = jobs.recv() {
                            let decoded = decoder.decode_window(&job.window);
                            counter.fetch_sub(1, Ordering::Release);
                            // A caller that went away (skimmer torn down) has
                            // dropped its receiver; its result is simply lost.
                            let _ = job.reply.send((job.key, decoded));
                        }
                    })
                    .map_err(|e| Error::Load(e.to_string()))?,
            );
        }

        Ok(Pool {
            jobs: job_tx,
            in_flight,
            threads,
            _threads: handles,
        })
    }

    /// Queue a window whose result goes to `reply`. `false` means the pool is
    /// saturated and the job was not taken — try again next round rather than
    /// waiting on it.
    pub fn submit(&self, key: u64, window: Window, reply: &Reply) -> bool {
        self.in_flight.fetch_add(1, Ordering::Release);
        let job = Job {
            key,
            window,
            reply: reply.clone(),
        };
        if self.jobs.try_send(job).is_err() {
            self.in_flight.fetch_sub(1, Ordering::Release);
            return false;
        }
        true
    }

    /// Jobs queued or being decoded right now, across every caller.
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// How many decoder threads this pool runs.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

/// Inference threads for `cores` cores when `HL2_CW_THREADS` is not set: half
/// of them, at least one and at most six. Upstream capped at four for one
/// skimmer; hl2-rs may skim four bands at once off the same pool.
fn default_threads(cores: usize) -> usize {
    (cores / 2).clamp(1, 6)
}

static SHARED: OnceLock<Result<Arc<Pool>, Error>> = OnceLock::new();

/// The process-wide pool every skimmer shares, built on first use.
///
/// Sized by the `HL2_CW_THREADS` environment variable if it parses as a
/// positive integer, else [`default_threads`] of the machine's cores. The
/// threads live for the rest of the process — the model is loaded once and
/// they idle on an empty queue when nothing is skimming.
pub fn shared_pool() -> Result<Arc<Pool>, Error> {
    SHARED
        .get_or_init(|| {
            let threads = std::env::var("HL2_CW_THREADS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or_else(|| {
                    default_threads(std::thread::available_parallelism().map_or(2, |n| n.get()))
                });
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[DEEPCW] shared pool: {threads} inference thread(s)");
            }
            Pool::new(threads).map(Arc::new)
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signal;

    fn drain(rx: &Receiver<(u64, Result<Decoded, Error>)>, want: usize) -> Vec<(u64, Decoded)> {
        let mut out = Vec::new();
        for _ in 0..600 {
            for (key, decoded) in rx.try_iter() {
                out.push((key, decoded.expect("decode")));
            }
            if out.len() >= want {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        out
    }

    #[test]
    fn decodes_several_signals_and_keeps_them_apart() {
        let pool = Pool::new(3).expect("pool");
        let (tx, rx) = crossbeam_channel::unbounded();
        let messages = ["CQ TEST DE W1AW K", "599 TU DE K6XX", "QRZ DE JA1ZZZ"];
        for (i, msg) in messages.iter().enumerate() {
            let audio = test_signal::render(msg, 22.0 + i as f32 * 4.0, 800.0, 25.0, i as u64 + 1);
            assert!(pool.submit(i as u64, Window::Audio(audio), &tx));
        }

        let mut got = drain(&rx, messages.len());
        got.sort_by_key(|(key, _)| *key);
        assert_eq!(got.len(), messages.len(), "not every job came back");
        for (key, decoded) in got {
            let want = messages[key as usize];
            assert_eq!(decoded.normalized(), want, "job {key}");
        }
        assert_eq!(pool.in_flight(), 0);
    }

    #[test]
    fn each_caller_gets_only_its_own_results() {
        let pool = Pool::new(2).expect("pool");
        let (tx_a, rx_a) = crossbeam_channel::unbounded();
        let (tx_b, rx_b) = crossbeam_channel::unbounded();
        let a = test_signal::render("CQ DE W1AW K", 20.0, 800.0, 25.0, 1);
        let b = test_signal::render("TU DE K6XX", 24.0, 800.0, 25.0, 2);
        // Same key from both callers: routing must be by channel, not key.
        assert!(pool.submit(7, Window::Audio(a), &tx_a));
        assert!(pool.submit(7, Window::Audio(b), &tx_b));

        let got_a = drain(&rx_a, 1);
        let got_b = drain(&rx_b, 1);
        assert_eq!(got_a.len(), 1);
        assert_eq!(got_b.len(), 1);
        assert_eq!(got_a[0].1.normalized(), "CQ DE W1AW K");
        assert_eq!(got_b[0].1.normalized(), "TU DE K6XX");
    }

    #[test]
    fn a_dropped_caller_does_not_wedge_the_pool() {
        let pool = Pool::new(1).expect("pool");
        let audio = test_signal::render("CQ DE W1AW K", 20.0, 800.0, 25.0, 3);
        {
            let (tx, rx) = crossbeam_channel::unbounded();
            assert!(pool.submit(1, Window::Audio(audio.clone()), &tx));
            drop(rx);
        }
        let (tx, rx) = crossbeam_channel::unbounded();
        assert!(pool.submit(2, Window::Audio(audio), &tx));
        let got = drain(&rx, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, 2);
    }

    #[test]
    fn a_saturated_pool_refuses_rather_than_blocking() {
        let pool = Pool::new(1).expect("pool");
        let (tx, rx) = crossbeam_channel::unbounded();
        let audio = test_signal::render("CQ DE W1AW K", 20.0, 800.0, 25.0, 9);
        // Far more than the queue holds; some must be refused, and the call must
        // return either way.
        let refused = (0..64)
            .filter(|i| !pool.submit(*i, Window::Audio(audio.clone()), &tx))
            .count();
        assert!(refused > 0, "queue is supposed to be bounded");
        let done = drain(&rx, 64 - refused);
        assert!(!done.is_empty());
    }

    #[test]
    fn thread_budget_is_bounded() {
        assert_eq!(default_threads(1), 1);
        assert_eq!(default_threads(2), 1);
        assert_eq!(default_threads(8), 4);
        assert_eq!(default_threads(64), 6);
    }
}

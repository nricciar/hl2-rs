//! HL2 API — Rocket + WebSocket server.
//!
//! Boot the Rocket server, manage the `RadioHub` as shared state, and mount
//! the `/api/ws` WebSocket route.

mod hub;
mod kiss_tnc;
mod meter;
mod pskrep_hook;
mod skim;
mod spectrum;
mod vara_tnc;
mod ws;

#[cfg(feature = "embed-ui")]
mod web;

#[macro_use]
extern crate rocket;

#[launch]
fn rocket() -> _ {
    let hint: Option<std::net::IpAddr> =
        std::env::var("HL2_ADDR").ok().and_then(|s| s.parse().ok());

    let pskrep: pskrep_hook::SharedPsk =
        std::sync::Arc::new(std::sync::Mutex::new(pskrep_hook::Pskrep::from_env()));
    if std::env::var("HL2_DEBUG").is_ok() {
        let g = pskrep.lock().unwrap();
        eprintln!(
            "[PSKREP] spot posting {} (PSK_CALL={:?})",
            if g.enabled { "enabled" } else { "disabled" },
            g.station.callsign
        );
    }
    {
        let pskrep = pskrep.clone();
        std::thread::Builder::new()
            .name("pskrep-sender".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .enable_io()
                    .build()
                    .unwrap();
                rt.block_on(pskrep_hook::run_sender(pskrep));
            })
            .expect("spawn pskrep sender thread");
    }

    let kiss_tnc = match kiss_tnc::KissTnc::addr_from_env() {
        Some(addr) => {
            let tnc = kiss_tnc::KissTnc::new_bus();
            let tnc_srv = tnc.clone();
            std::thread::Builder::new()
                .name("kiss-tnc".into())
                .spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .enable_io()
                        .build()
                        .unwrap();
                    rt.block_on(kiss_tnc::run_listener(addr, tnc_srv));
                })
                .expect("spawn kiss-tnc thread");
            tnc
        }
        None => kiss_tnc::KissTnc::disabled(),
    };

    let vara_tnc = match vara_tnc::VaraTnc::addr_from_env() {
        Some(addr) => {
            let tnc = vara_tnc::VaraTnc::new_bus();
            let tnc_srv = tnc.clone();
            std::thread::Builder::new()
                .name("vara-tnc".into())
                .spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .enable_io()
                        .build()
                        .unwrap();
                    rt.block_on(vara_tnc::run_listener(addr, tnc_srv));
                })
                .expect("spawn vara-tnc thread");
            tnc
        }
        None => vara_tnc::VaraTnc::disabled(),
    };

    let hub = hub::RadioHub::new(hub::HubConfig::default(), hint, pskrep, kiss_tnc, vara_tnc);

    let rocket = rocket::build().manage(std::sync::Arc::new(hub));

    #[cfg(feature = "embed-ui")]
    let rocket = rocket.mount("/", routes![web::index_page, web::asset]);

    rocket.mount("/", routes![ws::ws_route])
}

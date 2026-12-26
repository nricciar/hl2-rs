//! International Morse for the model's alphabet (everything in
//! [`crate::CHARS`] except the word space).
//!
//! Upstream borrowed this from `sdroxide-dsp`; it is inlined here so the crate
//! has no dependency on the rest of sdroxide. [`crate::Decoded::wpm`] uses it
//! to count how many dit units a decoded transcript would have taken to send.

const TABLE: [(char, &str); 40] = [
    ('A', ".-"),
    ('B', "-..."),
    ('C', "-.-."),
    ('D', "-.."),
    ('E', "."),
    ('F', "..-."),
    ('G', "--."),
    ('H', "...."),
    ('I', ".."),
    ('J', ".---"),
    ('K', "-.-"),
    ('L', ".-.."),
    ('M', "--"),
    ('N', "-."),
    ('O', "---"),
    ('P', ".--."),
    ('Q', "--.-"),
    ('R', ".-."),
    ('S', "..."),
    ('T', "-"),
    ('U', "..-"),
    ('V', "...-"),
    ('W', ".--"),
    ('X', "-..-"),
    ('Y', "-.--"),
    ('Z', "--.."),
    ('0', "-----"),
    ('1', ".----"),
    ('2', "..---"),
    ('3', "...--"),
    ('4', "....-"),
    ('5', "....."),
    ('6', "-...."),
    ('7', "--..."),
    ('8', "---.."),
    ('9', "----."),
    ('/', "-..-."),
    ('?', "..--.."),
    ('.', ".-.-.-"),
    (',', "--..--"),
];

/// Dots and dashes for `ch` (case-insensitive), or `None` if it is not in the
/// model's alphabet.
pub fn encode(ch: char) -> Option<&'static str> {
    let ch = ch.to_ascii_uppercase();
    TABLE.iter().find(|(c, _)| *c == ch).map(|(_, code)| *code)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_model_character_but_space_has_a_code() {
        for &ch in crate::CHARS.iter().filter(|c| **c != ' ') {
            assert!(super::encode(ch).is_some(), "{ch:?}");
        }
        assert_eq!(super::encode(' '), None);
        assert_eq!(super::encode('k'), Some("-.-"));
    }
}

#![no_main]

use frse::SeedDictionary;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(seed) = SeedDictionary::from_bytes(data) {
        let fp = seed.fingerprint();
        let bytes = seed.to_bytes();
        let roundtrip = SeedDictionary::from_bytes(&bytes).expect("re-serialized seed must parse");
        assert_eq!(roundtrip.fingerprint(), fp);
        assert_eq!(roundtrip.to_bytes(), bytes);
    }
});

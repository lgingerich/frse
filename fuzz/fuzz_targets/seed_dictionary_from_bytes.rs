#![no_main]

use frse::SeedDictionary;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(seed) = SeedDictionary::from_bytes(data) {
        let fingerprint = seed.fingerprint();
        let bytes = seed.to_bytes();
        assert_eq!(seed.compressed_bytes(), bytes.len() as u64);
        let roundtrip = SeedDictionary::from_bytes(&bytes).expect("re-serialized seed must parse");
        assert_eq!(roundtrip.fingerprint(), fingerprint);
        assert_eq!(roundtrip.to_bytes(), bytes);
    }
});

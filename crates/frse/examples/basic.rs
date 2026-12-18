//! Basic FRSE encode, decode, random-access, pruning, and compressed-domain filter walkthrough.
//!
//! Run with: `cargo run --example basic`

use frse::{DecodeOptions, FrseCodec, FrseError, FrsePage};

fn main() -> Result<(), FrseError> {
    let codec = FrseCodec::default();

    let countries: &[&[u8]] = &[b"US", b"DE", b"CA", b"US"];
    let urls: &[&[u8]] = &[
        b"https://shop.example.com/checkout/cart",
        b"https://shop.example.com/checkout/pay",
        b"https://shop.example.com/products/4410",
        b"https://shop.example.com/checkout/pay",
    ];

    let country_buf = codec.encode(countries)?;
    let url_buf = codec.encode(urls)?;

    // Open borrowed wire bytes with canonical validation.
    let url_page = FrsePage::open(url_buf.as_bytes(), &DecodeOptions::default())?;
    println!(
        "Encoded {} URLs: {} B raw -> {} B wire",
        url_page.row_count(),
        url_page.total_raw_bytes(),
        url_buf.compressed_bytes(),
    );

    // Full-page decode into reusable flat buffers.
    let (mut data, mut offsets) = (Vec::new(), Vec::new());
    url_page.decode().all(&mut data, &mut offsets);
    assert_eq!(&data[offsets[0] as usize..offsets[1] as usize], urls[0]);

    // O(1) single-row random access.
    let mut row = Vec::new();
    url_page.decode().row(1, &mut row)?;
    assert_eq!(row, urls[1]);

    // Compressed-domain filter with selection-mask pushdown:
    // WHERE country IN ('US', 'CA') AND url LIKE 'https://shop.example.com/checkout/%'
    let (mut in_country, mut hits) = (Vec::new(), Vec::new());
    country_buf
        .as_page()
        .filter()
        .in_values(&[b"US", b"CA"], &mut in_country)?;
    url_page
        .filter()
        .with_selection_mask(&in_country)
        .starts_with(b"https://shop.example.com/checkout/", &mut hits)?;
    assert_eq!(hits[0], 0b1001);

    // Page-level pruning and O(1) scalar row predicates.
    assert!(
        url_page
            .prune()
            .might_contain_prefix(b"https://shop.example.com/")
    );
    assert!(url_page.rows().eq(3, urls[3])?);

    println!("Matched rows mask: {:#06b}", hits[0]);
    Ok(())
}

//! Basic `frse-arrow` roundtrip for Arrow `StringArray` and `StringViewArray` with NULLs.
//!
//! Run with: `cargo run -p frse-arrow --example arrow`

use arrow_array::{Array, StringArray};
use frse::FrseCodec;
use frse_arrow::{FrseArrowError, FrseCodecArrowExt, FrsePageArrowExt};

fn main() -> Result<(), FrseArrowError> {
    let input = StringArray::from(vec![
        Some("https://shop.example.com/checkout/cart"),
        None,
        Some("https://shop.example.com/products/4410"),
        Some("https://shop.example.com/checkout/pay"),
    ]);

    let buf = FrseCodec::default().encode_arrow(&input)?;
    let roundtrip = buf.to_string_array()?;
    assert_eq!(roundtrip, input);

    let views = buf.as_page().to_string_view_array()?;
    assert_eq!(views.len(), input.len());
    assert!(views.is_null(1));
    assert_eq!(views.value(3), "https://shop.example.com/checkout/pay");

    println!(
        "Roundtripped {} Arrow rows ({} B wire)",
        roundtrip.len(),
        buf.compressed_bytes(),
    );
    Ok(())
}

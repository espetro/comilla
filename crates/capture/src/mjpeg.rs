//! MJPEG frame decode for the nokhwa camera path, via `zune-jpeg` (pure Rust).
//! nokhwa's own `decoding` feature would do this through `mozjpeg-sys`, a C
//! dependency we avoid; the compressed payload is decoded here instead, before
//! frames enter the bounded channel. Platform-neutral so it is testable on macOS.

use anyhow::{anyhow, Context, Result};
use zune_jpeg::zune_core::bytestream::ZCursor;

/// Decodes one MJPEG payload to tightly packed RGB24.
/// Returns `(width, height, rgb)`.
pub fn decode_mjpeg(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut decoder = zune_jpeg::JpegDecoder::new(ZCursor::new(data));
    let rgb = decoder
        .decode()
        .map_err(|e| anyhow!("mjpeg decode failed: {e}"))?;
    let info = decoder.info().context("mjpeg decode produced no image info")?;
    Ok((u32::from(info.width), u32::from(info.height), rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/mjpeg_frame.jpg");

    #[test]
    fn decodes_fixture_to_rgb24() {
        let (w, h, rgb) = decode_mjpeg(FIXTURE).unwrap();
        assert_eq!((w, h), (64, 48));
        assert_eq!(rgb.len(), (w * h * 3) as usize);
        // The testsrc fixture is not a flat color.
        assert!(rgb.iter().any(|&p| p != rgb[0]));
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode_mjpeg(b"not a jpeg").is_err());
        assert!(decode_mjpeg(&[]).is_err());
    }
}

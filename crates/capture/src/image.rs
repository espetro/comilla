//! One camera or video frame, sampled like `MouthTracker.swift`'s `Luma`.

/// Color of a frame, kept separate from luma so the crop can read camera Y directly.
pub enum Color {
    /// No color; models see gray.
    Gray,
    /// Packed RGB24, `width * height * 3` bytes.
    Rgb(Vec<u8>),
    /// Interleaved full-range CbCr (BT.601) at half resolution, rows of `2 * ceil(width / 2)`.
    CbCr(Vec<u8>),
}

/// A frame with a full-range luma plane. Origin is top-left.
pub struct Image {
    width: usize,
    height: usize,
    luma: Vec<u8>,
    color: Color,
}

impl Image {
    /// Panics if a plane does not match the dimensions.
    pub fn new(width: usize, height: usize, luma: Vec<u8>, color: Color) -> Self {
        assert_eq!(luma.len(), width * height, "luma size");
        match &color {
            Color::Gray => {}
            Color::Rgb(rgb) => assert_eq!(rgb.len(), width * height * 3, "rgb size"),
            Color::CbCr(c) => assert_eq!(c.len(), width.div_ceil(2) * 2 * height.div_ceil(2)),
        }
        Self {
            width,
            height,
            luma,
            color,
        }
    }

    /// Builds luma with the cv2.COLOR_RGB2GRAY weights, as the Swift BGRA path does.
    pub fn from_rgb(width: usize, height: usize, rgb: Vec<u8>) -> Self {
        let luma = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| (0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).round() as u8)
            .collect();
        Self::new(width, height, luma, Color::Rgb(rgb))
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Bilinear luma at pixel-index coordinates; 0 outside the frame.
    pub fn sample_luma(&self, x: f64, y: f64) -> u8 {
        bilinear(x, y, |x, y| {
            [if self.inside(x, y) {
                self.luma[y as usize * self.width + x as usize] as f64
            } else {
                0.0
            }]
        })[0]
            .round()
            .clamp(0.0, 255.0) as u8
    }

    /// Bilinear RGB (0..=255) at pixel-index coordinates; black outside the frame.
    pub fn sample_rgb(&self, x: f64, y: f64) -> [f64; 3] {
        bilinear(x, y, |x, y| self.rgb(x, y))
    }

    fn inside(&self, x: i64, y: i64) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
    }

    fn rgb(&self, x: i64, y: i64) -> [f64; 3] {
        if !self.inside(x, y) {
            return [0.0; 3];
        }
        let (x, y) = (x as usize, y as usize);
        let luma = self.luma[y * self.width + x] as f64;
        match &self.color {
            Color::Gray => [luma; 3],
            Color::Rgb(rgb) => {
                let i = (y * self.width + x) * 3;
                [rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64]
            }
            Color::CbCr(chroma) => {
                let i = (y / 2) * self.width.div_ceil(2) * 2 + (x / 2) * 2;
                let (cb, cr) = (chroma[i] as f64 - 128.0, chroma[i + 1] as f64 - 128.0);
                [
                    luma + 1.402 * cr,
                    luma - 0.344_136 * cb - 0.714_136 * cr,
                    luma + 1.772 * cb,
                ]
                .map(|v| v.clamp(0.0, 255.0))
            }
        }
    }
}

fn bilinear<const N: usize>(x: f64, y: f64, value: impl Fn(i64, i64) -> [f64; N]) -> [f64; N] {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (a, b) = (value(x0, y0), value(x0 + 1, y0));
    let (c, d) = (value(x0, y0 + 1), value(x0 + 1, y0 + 1));
    std::array::from_fn(|i| {
        (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy
    })
}

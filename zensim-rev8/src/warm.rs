//! Warm reference pyramid (`1-Ref → N-Dist`, `0-ULP` bit-exact vs one-shot `FastRefUnifiedS4`),
//! explicit opt-in `8×8` `BlockMap` (`zenpsy` encoder AQ/RDO steering, zero overhead when off),
//! and strided multi-bit-depth row inputs (`Rgb16Rows`, `LinearRgbF32Rows`, `zenpixels::PixelSlice`).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

#[cfg(feature = "threads")]
use rayon::prelude::*;
use zenpixels::{ChannelLayout, ChannelType, PixelDescriptor, PixelSlice, TransferFunction};

use super::kernels::WarmKernels;
use super::stream::{
    C_FRAG, Geometry, MAX_LANES, PARALLEL_PIXELS, PixelStencil, RADIUS, RING, RowTotals,
    StripTotals, TAPS, mirror_plane, planes, y_tap,
};
use super::{
    BakedRev8Scorer, DEFAULT_HAAR_LUMA_MASK_K, Fx2Extraction, HAAR_START, IntensityTarget,
    REF_START, Result, RgbRows,
};

/// A borrowed 16-bit sRGB image (`[0..65535]`). Stride is in RGB pixels.
#[derive(Clone, Copy, Debug)]
pub struct Rgb16Rows<'a> {
    pixels: &'a [[u16; 3]],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> Rgb16Rows<'a> {
    /// Validates nonempty dimensions and backing extent, including the last row.
    pub fn new(pixels: &'a [[u16; 3]], width: usize, height: usize, stride: usize) -> Option<Self> {
        let end = height
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(width)?;
        if width == 0 || stride < width || end > pixels.len() || end > isize::MAX as usize / 8 {
            return None;
        }
        Some(Self {
            pixels,
            width,
            height,
            stride,
        })
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub(super) fn row(self, y: usize) -> &'a [[u16; 3]] {
        let start = y * self.stride;
        &self.pixels[start..start + self.width]
    }
}

/// A borrowed linear-light RGB `f32` image (`[0.0..1.0]`, negative values clamped to `0.0`).
/// Stride is in RGB pixels.
#[derive(Clone, Copy, Debug)]
pub struct LinearRgbF32Rows<'a> {
    pixels: &'a [[f32; 3]],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> LinearRgbF32Rows<'a> {
    /// Validates nonempty dimensions and backing extent, including the last row.
    pub fn new(pixels: &'a [[f32; 3]], width: usize, height: usize, stride: usize) -> Option<Self> {
        let end = height
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(width)?;
        if width == 0 || stride < width || end > pixels.len() || end > isize::MAX as usize / 16 {
            return None;
        }
        Some(Self {
            pixels,
            width,
            height,
            stride,
        })
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub(super) fn row(self, y: usize) -> &'a [[f32; 3]] {
        let start = y * self.stride;
        &self.pixels[start..start + self.width]
    }
}

/// Unified zero-copy strided pixel input (`sRGB u8`, `sRGB u16`, `linear RGB f32`, or `zenpixels::PixelSlice`).
#[derive(Clone, Copy)]
pub enum PixelInput<'a> {
    Rgb8(RgbRows<'a>),
    Rgb16(Rgb16Rows<'a>),
    LinearRgbF32(LinearRgbF32Rows<'a>),
    ZenPixels {
        data: &'a [u8],
        width: usize,
        height: usize,
        stride_bytes: usize,
        desc: PixelDescriptor,
    },
}

impl<'a> From<RgbRows<'a>> for PixelInput<'a> {
    fn from(v: RgbRows<'a>) -> Self {
        Self::Rgb8(v)
    }
}

impl<'a> From<Rgb16Rows<'a>> for PixelInput<'a> {
    fn from(v: Rgb16Rows<'a>) -> Self {
        Self::Rgb16(v)
    }
}

impl<'a> From<LinearRgbF32Rows<'a>> for PixelInput<'a> {
    fn from(v: LinearRgbF32Rows<'a>) -> Self {
        Self::LinearRgbF32(v)
    }
}

impl<'a> PixelInput<'a> {
    /// Wrap a strided [`zenpixels::PixelSlice`] (`RGB`/`RGBA` in `U8` sRGB, `U16` sRGB, or `F32` linear/sRGB).
    pub fn from_pixel_slice(slice: PixelSlice<'a>) -> Option<Self> {
        let w = slice.width() as usize;
        let h = slice.rows() as usize;
        if w == 0 || h == 0 {
            return None;
        }
        let desc = slice.descriptor();
        let layout_ok = matches!(desc.layout(), ChannelLayout::Rgb | ChannelLayout::Rgba);
        let type_ok = matches!(
            (desc.channel_type(), desc.transfer()),
            (
                ChannelType::U8,
                TransferFunction::Srgb | TransferFunction::Unknown
            ) | (
                ChannelType::U16,
                TransferFunction::Srgb | TransferFunction::Unknown
            ) | (
                ChannelType::F32,
                TransferFunction::Linear | TransferFunction::Srgb | TransferFunction::Unknown
            )
        );
        if !layout_ok || !type_ok {
            return None;
        }
        Some(Self::ZenPixels {
            data: slice.as_strided_bytes(),
            width: w,
            height: h,
            stride_bytes: slice.stride(),
            desc,
        })
    }

    pub fn width(self) -> usize {
        match self {
            Self::Rgb8(r) => r.width(),
            Self::Rgb16(r) => r.width(),
            Self::LinearRgbF32(r) => r.width(),
            Self::ZenPixels { width, .. } => width,
        }
    }

    pub fn height(self) -> usize {
        match self {
            Self::Rgb8(r) => r.height(),
            Self::Rgb16(r) => r.height(),
            Self::LinearRgbF32(r) => r.height(),
            Self::ZenPixels { height, .. } => height,
        }
    }
}

#[derive(Default)]
pub(super) struct RowConvertScratch {
    u8_rgb: Vec<[u8; 3]>,
    u16_rgb: Vec<[u16; 3]>,
    f32_rgb: Vec<[f32; 3]>,
}

pub(super) fn load_input_row<K: WarmKernels, const NITS500: bool>(
    math: K,
    input: PixelInput<'_>,
    y: usize,
    scratch: &mut RowConvertScratch,
    out: &mut [Vec<f32>],
) {
    match input {
        PixelInput::Rgb8(r) => math.color::<NITS500>(r.row(y), out),
        PixelInput::Rgb16(r) => math.color_u16::<NITS500>(r.row(y), out),
        PixelInput::LinearRgbF32(r) => math.color_linear_f32::<NITS500>(r.row(y), out),
        PixelInput::ZenPixels {
            data,
            width: w,
            stride_bytes,
            desc,
            ..
        } => {
            let row_start = y * stride_bytes;
            let raw = &data[row_start..];
            match (desc.channel_type(), desc.layout()) {
                (ChannelType::U8, ChannelLayout::Rgb) => {
                    let px: &[[u8; 3]] = bytemuck::cast_slice(&raw[..w * 3]);
                    math.color::<NITS500>(px, out);
                }
                (ChannelType::U8, ChannelLayout::Rgba) => {
                    scratch.u8_rgb.clear();
                    scratch.u8_rgb.reserve(w);
                    for c in raw[..w * 4].as_chunks::<4>().0 {
                        scratch.u8_rgb.push([c[0], c[1], c[2]]);
                    }
                    math.color::<NITS500>(&scratch.u8_rgb, out);
                }
                (ChannelType::U16, ChannelLayout::Rgb) => {
                    if let Ok(px) = bytemuck::try_cast_slice::<u8, [u16; 3]>(&raw[..w * 6]) {
                        math.color_u16::<NITS500>(px, out);
                    } else {
                        scratch.u16_rgb.clear();
                        scratch.u16_rgb.reserve(w);
                        for p in raw[..w * 6].as_chunks::<6>().0 {
                            scratch.u16_rgb.push([
                                u16::from_ne_bytes([p[0], p[1]]),
                                u16::from_ne_bytes([p[2], p[3]]),
                                u16::from_ne_bytes([p[4], p[5]]),
                            ]);
                        }
                        math.color_u16::<NITS500>(&scratch.u16_rgb, out);
                    }
                }
                (ChannelType::U16, ChannelLayout::Rgba) => {
                    scratch.u16_rgb.clear();
                    scratch.u16_rgb.reserve(w);
                    for p in raw[..w * 8].as_chunks::<8>().0 {
                        scratch.u16_rgb.push([
                            u16::from_ne_bytes([p[0], p[1]]),
                            u16::from_ne_bytes([p[2], p[3]]),
                            u16::from_ne_bytes([p[4], p[5]]),
                        ]);
                    }
                    math.color_u16::<NITS500>(&scratch.u16_rgb, out);
                }
                (ChannelType::F32, ChannelLayout::Rgb) => {
                    let is_srgb = desc.transfer() == TransferFunction::Srgb;
                    if !is_srgb
                        && let Ok(px) = bytemuck::try_cast_slice::<u8, [f32; 3]>(&raw[..w * 12])
                    {
                        math.color_linear_f32::<NITS500>(px, out);
                    } else {
                        scratch.f32_rgb.clear();
                        scratch.f32_rgb.reserve(w);
                        for p in raw[..w * 12].as_chunks::<12>().0 {
                            let mut rgb = [
                                f32::from_ne_bytes([p[0], p[1], p[2], p[3]]),
                                f32::from_ne_bytes([p[4], p[5], p[6], p[7]]),
                                f32::from_ne_bytes([p[8], p[9], p[10], p[11]]),
                            ];
                            if is_srgb {
                                linear_srgb::default::srgb_to_linear_slice(&mut rgb);
                            }
                            scratch.f32_rgb.push(rgb);
                        }
                        math.color_linear_f32::<NITS500>(&scratch.f32_rgb, out);
                    }
                }
                (ChannelType::F32, ChannelLayout::Rgba) => {
                    let is_srgb = desc.transfer() == TransferFunction::Srgb;
                    scratch.f32_rgb.clear();
                    scratch.f32_rgb.reserve(w);
                    for p in raw[..w * 16].as_chunks::<16>().0 {
                        let mut rgb = [
                            f32::from_ne_bytes([p[0], p[1], p[2], p[3]]),
                            f32::from_ne_bytes([p[4], p[5], p[6], p[7]]),
                            f32::from_ne_bytes([p[8], p[9], p[10], p[11]]),
                        ];
                        if is_srgb {
                            linear_srgb::default::srgb_to_linear_slice(&mut rgb);
                        }
                        scratch.f32_rgb.push(rgb);
                    }
                    math.color_linear_f32::<NITS500>(&scratch.f32_rgb, out);
                }
                _ => unreachable!("validated in PixelInput::from_pixel_slice"),
            }
        }
    }
}

/// Explicit opt-in `8×8` spatial perceptual distortion & masking map (`zenpsy` encoder steering).
///
/// Maps are **off by default** (`const EMIT_MAP: bool = false` incurs `0` branches and `0` bytes
/// on routine score-only sweeps). When explicitly requested, returns `(width.div_ceil(8)) ×
/// (height.div_ceil(8))` `f32` block planes aligned to `8×8` coding blocks (`zenjpeg`, `jxl-encoder`, `zenavif`).
#[derive(Clone, Debug)]
pub struct BlockMap {
    pub blocks_w: usize,
    pub blocks_h: usize,
    /// Per-`8×8`-block perceptual distortion (`scale 0` luma + luma-masked Haar chroma + `scale 1` XYB).
    pub jnd: Vec<f32>,
    /// Per-`8×8`-block directed reference detail/texture loss (`>= 0`; higher = over-smoothing / dead-zoning).
    pub detail_loss: Vec<f32>,
    /// Per-`8×8`-block directed artifact appearance (`>= 0`; higher = ringing / mosquito / blocking / Nyquist noise).
    pub artifact_gain: Vec<f32>,
    /// Per-`8×8`-block reference contrast-masking capacity (`>= 1.0`; higher = tolerates coarser quantization).
    pub masking: Vec<f32>,
}

impl BlockMap {
    /// Read `[jnd, detail_loss, artifact_gain, masking]` at `8×8` block coordinates `(bx, by)`.
    pub fn at(&self, bx: usize, by: usize) -> [f32; 4] {
        let idx = by * self.blocks_w + bx;
        [
            self.jnd[idx],
            self.detail_loss[idx],
            self.artifact_gain[idx],
            self.masking[idx],
        ]
    }
}

struct CachedSubScale {
    geometry: Geometry,
    padded: usize,
    pixel_stride: usize,
    /// Mirrored reference planes (`height × pixel_stride`) for `c in 0..3`.
    pixels: [Vec<f32>; 3],
    /// Precomputed 11×11 reference `mean_a` (`height × padded`) for `c in 0..3`.
    mean_a: [Vec<f32>; 3],
    /// Precomputed 11×11 reference `sa = va.sqrt()` (`height × padded`) for `c in 0..3`.
    sa: [Vec<f32>; 3],
}

impl CachedSubScale {
    fn alloc(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_stride = padded + MAX_LANES;
        let h = geometry.height;
        Self {
            geometry,
            padded,
            pixel_stride,
            pixels: core::array::from_fn(|_| vec![0.0; h * pixel_stride]),
            mean_a: core::array::from_fn(|_| vec![0.0; h * padded]),
            sa: core::array::from_fn(|_| vec![0.0; h * padded]),
        }
    }

    #[inline(always)]
    fn pixel_row(&self, c: usize, y: usize) -> &[f32] {
        let s = y * self.pixel_stride;
        &self.pixels[c][s..s + self.pixel_stride]
    }

    #[inline(always)]
    fn mean_row(&self, c: usize, y: usize) -> &[f32] {
        let s = y * self.padded;
        &self.mean_a[c][s..s + self.padded]
    }

    #[inline(always)]
    fn sa_row(&self, c: usize, y: usize) -> &[f32] {
        let s = y * self.padded;
        &self.sa[c][s..s + self.padded]
    }
}

/// Precomputed reference pyramid & 11×11 moment summaries for `1-Ref → N-Dist` scoring
/// (`Variant::FastRefUnifiedS4`).
///
/// Eliminates `100%` of reference color conversion, reference `2×2` downsampling, `2/3` of all
/// horizontal and vertical 11-tap moment blurs, `100%` of `va.sqrt()`, `100%` of reference `scale 0`
/// Haar subbands & luma-edge masks, and `100%` of `scale_fragility` sums on every distorted candidate,
/// while producing **`0-ULP` bit-exact** features and scores vs one-shot [`Variant::FastRefUnifiedS4`].
pub struct WarmFastRef {
    geometry: [Geometry; 4],
    target: IntensityTarget,
    y0_padded: usize,
    y0_pixel_stride: usize,
    y0_pixels: Vec<f32>,
    y0_mean_a: Vec<f32>,
    y0_sa: Vec<f32>,
    haar_stride: usize,
    haar_ha: [Vec<f32>; 2],
    haar_va: [Vec<f32>; 2],
    haar_da: [Vec<f32>; 2],
    haar_ymask: Vec<f32>,
    subs: [CachedSubScale; 3],
    scale_fragility: [[f64; 3]; 5],
}

impl WarmFastRef {
    /// Precompute the reference pyramid from an 8-bit sRGB image (`DEFAULT_HAAR_LUMA_MASK_K`).
    pub fn new(a: RgbRows<'_>, target: IntensityTarget, parallel: bool) -> Self {
        Self::new_with_ky(
            PixelInput::Rgb8(a),
            target,
            DEFAULT_HAAR_LUMA_MASK_K,
            parallel,
        )
    }

    /// Precompute the reference pyramid from any [`PixelInput`] (`u8` sRGB, `u16` sRGB, `linear f32`, `PixelSlice`).
    pub fn new_input(a: PixelInput<'_>, target: IntensityTarget, parallel: bool) -> Self {
        Self::new_with_ky(a, target, DEFAULT_HAAR_LUMA_MASK_K, parallel)
    }

    /// Precompute with an explicit `k_y` luma-mask gain.
    pub fn new_with_ky(
        a: PixelInput<'_>,
        target: IntensityTarget,
        k_y: f32,
        parallel: bool,
    ) -> Self {
        super::kernels::warm_prepare(a, target, k_y, parallel)
    }

    pub const fn width(&self) -> usize {
        self.geometry[0].width
    }

    pub const fn height(&self) -> usize {
        self.geometry[0].height
    }

    pub const fn target(&self) -> IntensityTarget {
        self.target
    }

    /// Precomputed reference-only `scale_fragility` (`[[f64; 3]; 5]`).
    pub const fn scale_fragility(&self) -> [[f64; 3]; 5] {
        self.scale_fragility
    }

    /// Approximate heap bytes held by this cached reference (`~31 MB` at `1024²`, `~369 MB` at `12 MP`).
    pub fn byte_size(&self) -> usize {
        let base_floats = self.y0_pixels.len()
            + self.y0_mean_a.len()
            + self.y0_sa.len()
            + self.haar_ymask.len()
            + 2 * (self.haar_ha[0].len() + self.haar_va[0].len() + self.haar_da[0].len());
        let sub_floats: usize = self
            .subs
            .iter()
            .map(|s| 3 * (s.pixels[0].len() + s.mean_a[0].len() + s.sa[0].len()))
            .sum();
        (base_floats + sub_floats) * core::mem::size_of::<f32>()
    }

    /// Emit the pre-encode `8×8` reference perceptual masking map (`masking` populated; distortion channels `0.0`).
    pub fn reference_masking_map(&self) -> BlockMap {
        let w = self.width();
        let h = self.height();
        let bw = w.div_ceil(8);
        let bh = h.div_ceil(8);
        let n_blocks = bw * bh;
        let mut masking = vec![0.0_f32; n_blocks];

        for y in 0..h {
            let sa_row = &self.y0_sa[y * self.y0_padded..y * self.y0_padded + w];
            let by = y >> 3;
            for (x, &sa) in sa_row.iter().enumerate() {
                masking[by * bw + (x >> 3)] += 1.0 + 4.0 * sa;
            }
        }
        let g1 = self.geometry[1];
        for yc in 0..g1.height {
            let ym_row = &self.haar_ymask[yc * self.haar_stride..yc * self.haar_stride + g1.width];
            let by = yc >> 2;
            for (xc, &ym) in ym_row.iter().enumerate() {
                masking[by * bw + (xc >> 2)] += 4.0 * 0.25 * ym;
            }
        }
        for by in 0..bh {
            let h_blk = ((by * 8 + 8).min(h) - by * 8) as f32;
            for bx in 0..bw {
                let w_blk = ((bx * 8 + 8).min(w) - bx * 8) as f32;
                masking[by * bw + bx] /= (w_blk * h_blk).max(1.0);
            }
        }
        BlockMap {
            blocks_w: bw,
            blocks_h: bh,
            jnd: vec![0.0; n_blocks],
            detail_loss: vec![0.0; n_blocks],
            artifact_gain: vec![0.0; n_blocks],
            masking,
        }
    }

    /// Extract `Variant::FastRefUnifiedS4` features for a distorted 8-bit sRGB candidate (`0-ULP` bit-exact!).
    pub fn extract_fx2(&self, b: RgbRows<'_>, parallel: bool) -> Option<Fx2Extraction> {
        self.extract_fx2_input(PixelInput::Rgb8(b), parallel)
    }

    /// Extract `Variant::FastRefUnifiedS4` features for any [`PixelInput`] candidate.
    pub fn extract_fx2_input(&self, b: PixelInput<'_>, parallel: bool) -> Option<Fx2Extraction> {
        if (b.width(), b.height()) != (self.width(), self.height()) {
            return None;
        }
        Some(super::kernels::warm_extract::<false>(self, b, parallel).0)
    }

    /// Explicit opt-in: extract `Variant::FastRefUnifiedS4` features AND an `8×8` [`BlockMap`].
    pub fn extract_fx2_with_block_map(
        &self,
        b: RgbRows<'_>,
        parallel: bool,
    ) -> Option<(Fx2Extraction, BlockMap)> {
        self.extract_fx2_input_with_block_map(PixelInput::Rgb8(b), parallel)
    }

    /// Explicit opt-in: extract `Variant::FastRefUnifiedS4` features AND an `8×8` [`BlockMap`] for any [`PixelInput`].
    pub fn extract_fx2_input_with_block_map(
        &self,
        b: PixelInput<'_>,
        parallel: bool,
    ) -> Option<(Fx2Extraction, BlockMap)> {
        if (b.width(), b.height()) != (self.width(), self.height()) {
            return None;
        }
        let (ext, map) = super::kernels::warm_extract::<true>(self, b, parallel);
        Some((ext, map.expect("EMIT_MAP=true always populates BlockMap")))
    }

    /// Score a distorted 8-bit sRGB candidate against a [`BakedRev8Scorer`] (`FastRefUnifiedS4` / `FastRefS4`).
    pub fn score(
        &self,
        b: RgbRows<'_>,
        scorer: &BakedRev8Scorer,
        parallel: bool,
    ) -> Option<Result> {
        self.score_input(PixelInput::Rgb8(b), scorer, parallel)
    }

    /// Score any [`PixelInput`] candidate against a [`BakedRev8Scorer`].
    pub fn score_input(
        &self,
        b: PixelInput<'_>,
        scorer: &BakedRev8Scorer,
        parallel: bool,
    ) -> Option<Result> {
        if scorer.target() != self.target {
            return None;
        }
        let ext = self.extract_fx2_input(b, parallel)?;
        let score = scorer.score_extraction(&ext)?;
        Some(Result {
            score,
            features: ext.features,
        })
    }

    /// Explicit opt-in: score a candidate AND emit an `8×8` [`BlockMap`] for encoder AQ/RDO steering.
    pub fn score_with_block_map(
        &self,
        b: RgbRows<'_>,
        scorer: &BakedRev8Scorer,
        parallel: bool,
    ) -> Option<(Result, BlockMap)> {
        if scorer.target() != self.target {
            return None;
        }
        let (ext, map) = self.extract_fx2_with_block_map(b, parallel)?;
        let score = scorer.score_extraction(&ext)?;
        Some((
            Result {
                score,
                features: ext.features,
            },
            map,
        ))
    }

    #[inline(always)]
    fn y0_pixel_row(&self, y: usize) -> &[f32] {
        let s = y * self.y0_pixel_stride;
        &self.y0_pixels[s..s + self.y0_pixel_stride]
    }

    #[inline(always)]
    fn y0_mean_row(&self, y: usize) -> &[f32] {
        let s = y * self.y0_padded;
        &self.y0_mean_a[s..s + self.y0_padded]
    }

    #[inline(always)]
    fn y0_sa_row(&self, y: usize) -> &[f32] {
        let s = y * self.y0_padded;
        &self.y0_sa[s..s + self.y0_padded]
    }
}

pub(super) fn prepare_warm_impl<K: WarmKernels, const NITS500: bool>(
    math: K,
    a: PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> WarmFastRef {
    let _ = parallel;
    let g0 = Geometry {
        width: a.width(),
        height: a.height(),
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    let geometry = [g0, g1, g2, g3];

    let y0_padded = g0.width.next_multiple_of(MAX_LANES);
    let y0_pixel_stride = y0_padded + MAX_LANES;
    let mut y0_pixels = vec![0.0_f32; g0.height * y0_pixel_stride];
    let mut y0_mean_a = vec![0.0_f32; g0.height * y0_padded];
    let mut y0_sa = vec![0.0_f32; g0.height * y0_padded];

    let haar_stride = g1.width;
    let mut haar_ha: [Vec<f32>; 2] =
        core::array::from_fn(|_| vec![0.0_f32; g1.height * haar_stride]);
    let mut haar_va: [Vec<f32>; 2] =
        core::array::from_fn(|_| vec![0.0_f32; g1.height * haar_stride]);
    let mut haar_da: [Vec<f32>; 2] =
        core::array::from_fn(|_| vec![0.0_f32; g1.height * haar_stride]);
    let mut haar_ymask = vec![0.0_f32; g1.height * haar_stride];

    let mut subs = [
        CachedSubScale::alloc(g1),
        CachedSubScale::alloc(g2),
        CachedSubScale::alloc(g3),
    ];

    let mut scratch = RowConvertScratch::default();
    let mut pair_ref: [[Vec<f32>; 3]; 2] = [planes(y0_pixel_stride), planes(y0_pixel_stride)];
    let mut grad_sums = [[0.0_f64; 3]; 5];

    // Step 1: Stream base scale 0 color -> y0_pixels + downsample + scale 0 Haar precompute into subs[0].pixels!
    for y in 0..g0.height {
        let p_slot = y & 1;
        load_input_row::<_, NITS500>(math, a, y, &mut scratch, &mut pair_ref[p_slot]);
        let dst_y = &mut y0_pixels[y * y0_pixel_stride..(y + 1) * y0_pixel_stride];
        dst_y[RADIUS..RADIUS + g0.width]
            .copy_from_slice(&pair_ref[p_slot][1][RADIUS..RADIUS + g0.width]);
        mirror_plane(dst_y, g0.width);

        let pair_complete = y % 2 == 1 || y == g0.height - 1;
        if pair_complete && (y / 2) < g1.height {
            let yc = y / 2;
            let top = (2 * yc) & 1;
            let bot = (2 * yc + 1).min(g0.height - 1) & 1;
            let ref_y_top = &pair_ref[top][1][RADIUS..RADIUS + g0.width];
            let ref_y_bot = &pair_ref[bot][1][RADIUS..RADIUS + g0.width];
            let s1_stride = subs[0].pixel_stride;
            {
                let out_y1 = &mut subs[0].pixels[1][yc * s1_stride..(yc + 1) * s1_stride];
                math.downsample_row(ref_y_top, ref_y_bot, &mut out_y1[RADIUS..RADIUS + g1.width]);
                mirror_plane(out_y1, g1.width);
            }
            for (h_idx, c) in [(0usize, 0usize), (1usize, 2usize)] {
                let out_c1 = &mut subs[0].pixels[c][yc * s1_stride..(yc + 1) * s1_stride];
                let hs = yc * haar_stride;
                grad_sums[0][c] += math.downsample_haar_ref_precompute_row(
                    &pair_ref[top][c][RADIUS..RADIUS + g0.width],
                    &pair_ref[bot][c][RADIUS..RADIUS + g0.width],
                    ref_y_top,
                    ref_y_bot,
                    k_y,
                    &mut out_c1[RADIUS..RADIUS + g1.width],
                    &mut haar_ha[h_idx][hs..hs + g1.width],
                    &mut haar_va[h_idx][hs..hs + g1.width],
                    &mut haar_da[h_idx][hs..hs + g1.width],
                    &mut haar_ymask[hs..hs + g1.width],
                    h_idx == 0,
                );
                mirror_plane(out_c1, g1.width);
            }
        }
    }

    // Step 2: Downsample subs[0] -> subs[1] -> subs[2]
    for sub_idx in 0..2 {
        let (head, tail) = subs.split_at_mut(sub_idx + 1);
        let parent = &head[sub_idx];
        let child = &mut tail[0];
        let pw = parent.geometry.width;
        let ph = parent.geometry.height;
        let cw = child.geometry.width;
        let ch = child.geometry.height;
        let cs = child.pixel_stride;
        for yc in 0..ch {
            let y0 = 2 * yc;
            let y1 = (y0 + 1).min(ph - 1);
            for c in 0..3 {
                let r_top = &parent.pixel_row(c, y0)[RADIUS..RADIUS + pw];
                let r_bot = &parent.pixel_row(c, y1)[RADIUS..RADIUS + pw];
                let out_row = &mut child.pixels[c][yc * cs..(yc + 1) * cs];
                math.downsample_row(r_top, r_bot, &mut out_row[RADIUS..RADIUS + cw]);
                mirror_plane(out_row, cw);
            }
        }
    }

    // Step 3: Compute 11x11 [ac, ac²] -> (mean_a, sa) + grad_sum on scale 0 Y
    {
        let ring = g0.height.min(RING);
        let mut ring_m0: Vec<Vec<f32>> = (0..ring).map(|_| vec![0.0; y0_padded]).collect();
        let mut ring_m2: Vec<Vec<f32>> = (0..ring).map(|_| vec![0.0; y0_padded]).collect();
        let mut next_out = 0usize;
        for y in 0..g0.height {
            let r_slot = y % ring;
            math.horizontal_ref_2m_row(
                &y0_pixels[y * y0_pixel_stride..(y + 1) * y0_pixel_stride],
                super::kernels::channel_center(1),
                &mut ring_m0[r_slot],
                &mut ring_m2[r_slot],
                y0_padded,
            );
            while next_out < g0.height && (next_out + RADIUS).min(g0.height - 1) <= y {
                let center_y = next_out as isize;
                let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                    y_tap(center_y + i as isize - RADIUS as isize, g0.height) % ring
                });
                let after_y = y_tap(center_y + 1, g0.height);
                grad_sums[0][1] += math.vertical_ref_precompute_row(
                    &taps.map(|i| ring_m0[i].as_slice()),
                    &taps.map(|i| ring_m2[i].as_slice()),
                    &y0_pixels[next_out * y0_pixel_stride..(next_out + 1) * y0_pixel_stride],
                    &y0_pixels[after_y * y0_pixel_stride..(after_y + 1) * y0_pixel_stride],
                    g0.width,
                    y0_padded,
                    1,
                    &mut y0_mean_a[next_out * y0_padded..(next_out + 1) * y0_padded],
                    &mut y0_sa[next_out * y0_padded..(next_out + 1) * y0_padded],
                );
                next_out += 1;
            }
        }
    }

    // Step 4: Compute 11x11 [ac, ac²] -> (mean_a, sa) + grad_sum on scales 1..3 [X, Y, B]
    for (sub_idx, sub) in subs.iter_mut().enumerate() {
        let s = sub_idx + 1;
        let gh = sub.geometry.height;
        let gw = sub.geometry.width;
        let pad = sub.padded;
        let pstride = sub.pixel_stride;
        let ring = gh.min(RING);
        let mut ring_m0: Vec<Vec<f32>> = (0..ring).map(|_| vec![0.0; pad]).collect();
        let mut ring_m2: Vec<Vec<f32>> = (0..ring).map(|_| vec![0.0; pad]).collect();
        for c in 0..3 {
            let mut next_out = 0usize;
            for y in 0..gh {
                let r_slot = y % ring;
                math.horizontal_ref_2m_row(
                    &sub.pixels[c][y * pstride..(y + 1) * pstride],
                    super::kernels::channel_center(c),
                    &mut ring_m0[r_slot],
                    &mut ring_m2[r_slot],
                    pad,
                );
                while next_out < gh && (next_out + RADIUS).min(gh - 1) <= y {
                    let center_y = next_out as isize;
                    let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                        y_tap(center_y + i as isize - RADIUS as isize, gh) % ring
                    });
                    let after_y = y_tap(center_y + 1, gh);
                    grad_sums[s][c] += math.vertical_ref_precompute_row(
                        &taps.map(|i| ring_m0[i].as_slice()),
                        &taps.map(|i| ring_m2[i].as_slice()),
                        &sub.pixels[c][next_out * pstride..(next_out + 1) * pstride],
                        &sub.pixels[c][after_y * pstride..(after_y + 1) * pstride],
                        gw,
                        pad,
                        c,
                        &mut sub.mean_a[c][next_out * pad..(next_out + 1) * pad],
                        &mut sub.sa[c][next_out * pad..(next_out + 1) * pad],
                    );
                    next_out += 1;
                }
            }
        }
    }

    let mut scale_fragility = [[0.0_f64; 3]; 5];
    for (s, shape) in geometry.iter().enumerate() {
        let inv_n = 1.0 / (shape.width * shape.height) as f64;
        let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            let mean_g = grad_sums[s][c] * inv_n;
            scale_fragility[s][c] = C_FRAG / (mean_g + C_FRAG);
        }
    }
    let inv_cells = 1.0 / (g1.width * g1.height) as f64;
    for c in [0usize, 2usize] {
        let mean_g = grad_sums[0][c] * inv_cells;
        scale_fragility[0][c] = C_FRAG / (mean_g + C_FRAG);
    }

    WarmFastRef {
        geometry,
        target,
        y0_padded,
        y0_pixel_stride,
        y0_pixels,
        y0_mean_a,
        y0_sa,
        haar_stride,
        haar_ha,
        haar_va,
        haar_da,
        haar_ymask,
        subs,
        scale_fragility,
    }
}

struct WarmDistBase {
    geometry: Geometry,
    padded: usize,
    y_dst_pixels: Vec<Vec<f32>>,
    pair_dst: [[Vec<f32>; 3]; 2],
    y_dst_bc: Vec<Vec<f32>>,
    scratch: RowConvertScratch,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl WarmDistBase {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            y_dst_pixels: (0..ring).map(|_| vec![0.0; pixel_len]).collect(),
            pair_dst: [planes(pixel_len), planes(pixel_len)],
            y_dst_bc: (0..ring).map(|_| vec![0.0; padded]).collect(),
            scratch: RowConvertScratch::default(),
            input: 0..0,
            output: 0..0,
            next_output: 0,
        }
    }

    fn reset(&mut self, output: Range<usize>, child_input: Option<&Range<usize>>) {
        self.input =
            output.start.saturating_sub(RADIUS)..(output.end + RADIUS).min(self.geometry.height);
        if let Some(child) = child_input {
            self.input.start = self.input.start.min(child.start * 2);
            self.input.end = self
                .input
                .end
                .max((child.end * 2).min(self.geometry.height));
        }
        self.next_output = output.start;
        self.output = output;
    }

    #[allow(clippy::too_many_arguments)]
    fn load_and_push_y<K: WarmKernels, const NITS500: bool, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        warm: &WarmFastRef,
        y: usize,
        b: PixelInput<'_>,
        y_total: &mut RowTotals,
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    ) {
        let Geometry { width, height } = self.geometry;
        let p_slot = y & 1;
        load_input_row::<_, NITS500>(math, b, y, &mut self.scratch, &mut self.pair_dst[p_slot]);

        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }

        let ring_slot = y % self.y_dst_pixels.len();
        {
            let dst = &mut self.y_dst_pixels[ring_slot];
            dst[RADIUS..RADIUS + width]
                .copy_from_slice(&self.pair_dst[p_slot][1][RADIUS..RADIUS + width]);
            mirror_plane(dst, width);
            math.horizontal_dist_1m_row(
                dst,
                super::kernels::channel_center(1),
                &mut self.y_dst_bc[ring_slot],
                self.padded,
            );
        }

        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let out_y = self.next_output;
            let center = out_y as isize;
            let ring = self.y_dst_pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [d_before, d_current, d_after] =
                [-1, 0, 1].map(|delta| &self.y_dst_pixels[y_tap(center + delta, height) % ring]);
            let r_before = warm.y0_pixel_row(y_tap(center - 1, height));
            let r_current = warm.y0_pixel_row(out_y);
            let r_after = warm.y0_pixel_row(y_tap(center + 1, height));

            math.vertical_and_terms_warm_row::<EMIT_MAP>(
                &taps.map(|i| self.y_dst_bc[i].as_slice()),
                warm.y0_mean_row(out_y),
                warm.y0_sa_row(out_y),
                PixelStencil {
                    before: [r_before, d_before],
                    center: [r_current, d_current],
                    after: [r_after, d_after],
                    width,
                    height,
                    y: out_y,
                },
                1,
                0,
                y_total,
                map_blocks,
                blocks_w,
            );
            self.next_output += 1;
        }
    }
}

struct WarmDistSub {
    geometry: Geometry,
    padded: usize,
    dst_pixels: Vec<[Vec<f32>; 3]>,
    dst_bc: Vec<[Vec<f32>; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl WarmDistSub {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            dst_pixels: (0..ring).map(|_| planes(pixel_len)).collect(),
            dst_bc: (0..ring).map(|_| planes(padded)).collect(),
            input: 0..0,
            output: 0..0,
            next_output: 0,
        }
    }

    fn reset(&mut self, output: Range<usize>, child_input: Option<&Range<usize>>) {
        self.input =
            output.start.saturating_sub(RADIUS)..(output.end + RADIUS).min(self.geometry.height);
        if let Some(child) = child_input {
            self.input.start = self.input.start.min(child.start * 2);
            self.input.end = self
                .input
                .end
                .max((child.end * 2).min(self.geometry.height));
        }
        self.next_output = output.start;
        self.output = output;
    }

    fn downsample_from_base<K: WarmKernels>(&mut self, math: K, base: &WarmDistBase, y: usize) {
        let width = self.geometry.width;
        let parent_width = base.geometry.width;
        let top = (2 * y) & 1;
        let bottom = (2 * y + 1).min(base.geometry.height - 1) & 1;
        let slot = y % self.dst_pixels.len();
        for (c, plane) in self.dst_pixels[slot].iter_mut().enumerate() {
            math.downsample_row(
                &base.pair_dst[top][c][RADIUS..RADIUS + parent_width],
                &base.pair_dst[bottom][c][RADIUS..RADIUS + parent_width],
                &mut plane[RADIUS..RADIUS + width],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn downsample_from_base_haar<K: WarmKernels, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        warm: &WarmFastRef,
        base: &WarmDistBase,
        y: usize,
        s0_totals: &mut [RowTotals; 3],
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    ) {
        let width = self.geometry.width;
        let parent_width = base.geometry.width;
        let top = (2 * y) & 1;
        let bottom = (2 * y + 1).min(base.geometry.height - 1) & 1;
        let slot = y % self.dst_pixels.len();
        let out = &mut self.dst_pixels[slot];

        math.downsample_row(
            &base.pair_dst[top][1][RADIUS..RADIUS + parent_width],
            &base.pair_dst[bottom][1][RADIUS..RADIUS + parent_width],
            &mut out[1][RADIUS..RADIUS + width],
        );

        let hs = y * warm.haar_stride;
        for (h_idx, c) in [(0usize, 0usize), (1usize, 2usize)] {
            math.downsample_haar_warm_row::<EMIT_MAP>(
                &warm.haar_ha[h_idx][hs..hs + width],
                &warm.haar_va[h_idx][hs..hs + width],
                &warm.haar_da[h_idx][hs..hs + width],
                &warm.haar_ymask[hs..hs + width],
                &base.pair_dst[top][c][RADIUS..RADIUS + parent_width],
                &base.pair_dst[bottom][c][RADIUS..RADIUS + parent_width],
                &mut out[c][RADIUS..RADIUS + width],
                c,
                y,
                &mut s0_totals[c],
                map_blocks,
                blocks_w,
            );
        }
    }

    fn downsample_from_sub<K: WarmKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.dst_pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.dst_pixels.len();
        let slot = y % self.dst_pixels.len();
        for (c, plane) in self.dst_pixels[slot].iter_mut().enumerate() {
            math.downsample_row(
                &parent.dst_pixels[top][c][RADIUS..RADIUS + parent_width],
                &parent.dst_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                &mut plane[RADIUS..RADIUS + width],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push<K: WarmKernels, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        ref_sub: &CachedSubScale,
        scale: usize,
        y: usize,
        totals: &mut [RowTotals; 3],
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.dst_pixels.len();
        for (c, plane) in self.dst_pixels[slot].iter_mut().enumerate() {
            mirror_plane(plane, width);
            math.horizontal_dist_1m_row(
                plane,
                super::kernels::channel_center(c),
                &mut self.dst_bc[slot][c],
                self.padded,
            );
        }

        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let out_y = self.next_output;
            let center = out_y as isize;
            let ring = self.dst_pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [d_before, d_current, d_after] =
                [-1, 0, 1].map(|delta| &self.dst_pixels[y_tap(center + delta, height) % ring]);
            let r_before_y = y_tap(center - 1, height);
            let r_after_y = y_tap(center + 1, height);

            for (c, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_warm_row::<EMIT_MAP>(
                    &taps.map(|i| self.dst_bc[i][c].as_slice()),
                    ref_sub.mean_row(c, out_y),
                    ref_sub.sa_row(c, out_y),
                    PixelStencil {
                        before: [ref_sub.pixel_row(c, r_before_y), &d_before[c]],
                        center: [ref_sub.pixel_row(c, out_y), &d_current[c]],
                        after: [ref_sub.pixel_row(c, r_after_y), &d_after[c]],
                        width,
                        height,
                        y: out_y,
                    },
                    c,
                    scale,
                    total,
                    map_blocks,
                    blocks_w,
                );
            }
            self.next_output += 1;
        }
    }
}

struct WarmDistStrip {
    base: WarmDistBase,
    subs: [WarmDistSub; 3],
}

impl WarmDistStrip {
    fn new(geometry: &[Geometry; 4]) -> Self {
        Self {
            base: WarmDistBase::new(geometry[0]),
            subs: [
                WarmDistSub::new(geometry[1]),
                WarmDistSub::new(geometry[2]),
                WarmDistSub::new(geometry[3]),
            ],
        }
    }

    fn scan<K: WarmKernels, const NITS500: bool, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        warm: &WarmFastRef,
        b: PixelInput<'_>,
        rows: Range<usize>,
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    ) -> StripTotals {
        let mut child: Option<Range<usize>> = None;
        for i in (0..3).rev() {
            let s = i + 1;
            let output = (rows.start >> s)..rows.end.div_ceil(1 << s);
            self.subs[i].reset(output, child.as_ref());
            child = Some(self.subs[i].input.clone());
        }
        self.base.reset(rows, child.as_ref());

        let mut totals = StripTotals::default();
        for y in self.base.input.clone() {
            self.base.load_and_push_y::<_, NITS500, EMIT_MAP>(
                math,
                warm,
                y,
                b,
                &mut totals[0][1],
                map_blocks,
                blocks_w,
            );
            let pair_complete = y % 2 == 1 || y == self.base.geometry.height - 1;
            if !pair_complete || !self.subs[0].input.contains(&(y / 2)) {
                continue;
            }
            let mut row = y / 2;
            if self.subs[0].output.contains(&row) {
                self.subs[0].downsample_from_base_haar::<_, EMIT_MAP>(
                    math,
                    warm,
                    &self.base,
                    row,
                    &mut totals[0],
                    map_blocks,
                    blocks_w,
                );
            } else {
                self.subs[0].downsample_from_base(math, &self.base, row);
            }
            self.subs[0].push::<_, EMIT_MAP>(
                math,
                &warm.subs[0],
                1,
                row,
                &mut totals[1],
                map_blocks,
                blocks_w,
            );

            for sub_idx in 0..2 {
                let (head, tail) = self.subs.split_at_mut(sub_idx + 1);
                let parent = &head[sub_idx];
                let child_sub = &mut tail[0];
                let done_pair = row % 2 == 1 || row == parent.geometry.height - 1;
                if !done_pair || !child_sub.input.contains(&(row / 2)) {
                    break;
                }
                row /= 2;
                child_sub.downsample_from_sub(math, parent, row);
                child_sub.push::<_, false>(
                    math,
                    &warm.subs[sub_idx + 1],
                    sub_idx + 2,
                    row,
                    &mut totals[sub_idx + 2],
                    &mut [],
                    0,
                );
            }
        }
        debug_assert_eq!(self.base.next_output, self.base.output.end);
        debug_assert!(self.subs.iter().all(|s| s.next_output == s.output.end));
        totals
    }
}

pub(super) fn extract_warm_impl<K: WarmKernels, const NITS500: bool, const EMIT_MAP: bool>(
    math: K,
    warm: &WarmFastRef,
    b: PixelInput<'_>,
    parallel: bool,
) -> (Fx2Extraction, Option<BlockMap>) {
    let geometry = warm.geometry;
    let w = geometry[0].width;
    let h = geometry[0].height;
    let use_strips = w * h >= PARALLEL_PIXELS;
    // Note: step is always a multiple of 32 (4 rows of 8x8 blocks!), so parallel strips map to
    // strictly disjoint 8x8 block rows with zero overlap and deterministic bit-exact BlockMaps!
    let step = if use_strips {
        h.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        h
    };
    let ranges = (0..h)
        .step_by(step)
        .map(|start| start..(start + step).min(h))
        .collect::<Vec<_>>();

    let bw = if EMIT_MAP { w.div_ceil(8) } else { 0 };
    let bh = if EMIT_MAP { h.div_ceil(8) } else { 0 };
    let mut full_blocks = if EMIT_MAP {
        vec![[0.0_f32; 4]; bw * bh]
    } else {
        Vec::new()
    };

    let mut pooled = StripTotals::default();
    let mut merge = |strip: StripTotals| {
        for (pooled, partial) in pooled.iter_mut().zip(strip) {
            for (pooled, partial) in pooled.iter_mut().zip(partial) {
                pooled.merge(partial);
            }
        }
    };

    #[cfg(not(feature = "threads"))]
    let _ = parallel;
    #[cfg(feature = "threads")]
    let threaded = use_strips && parallel && rayon::current_num_threads() > 1 && ranges.len() > 1;
    #[cfg(not(feature = "threads"))]
    let threaded = false;

    if threaded {
        #[cfg(feature = "threads")]
        {
            if EMIT_MAP {
                let parts = ranges
                    .into_par_iter()
                    .map_init(
                        || WarmDistStrip::new(&geometry),
                        |strip, rows| {
                            let by0 = rows.start >> 3;
                            let by1 = rows.end.div_ceil(8);
                            let mut local_map = vec![[0.0_f32; 4]; bh * bw];
                            let tot = strip.scan::<_, NITS500, EMIT_MAP>(
                                math,
                                warm,
                                b,
                                rows,
                                &mut local_map,
                                bw,
                            );
                            (tot, by0, by1, local_map)
                        },
                    )
                    .collect::<Vec<_>>();
                for (tot, by0, by1, local_map) in parts {
                    merge(tot);
                    let idx0 = by0 * bw;
                    let idx1 = by1 * bw;
                    full_blocks[idx0..idx1].copy_from_slice(&local_map[idx0..idx1]);
                }
            } else {
                ranges
                    .into_par_iter()
                    .map_init(
                        || WarmDistStrip::new(&geometry),
                        |strip, rows| {
                            strip.scan::<_, NITS500, false>(math, warm, b, rows, &mut [], 0)
                        },
                    )
                    .collect::<Vec<_>>()
                    .into_iter()
                    .for_each(&mut merge);
            }
        }
    } else {
        let mut strip = WarmDistStrip::new(&geometry);
        for rows in ranges {
            merge(strip.scan::<_, NITS500, EMIT_MAP>(math, warm, b, rows, &mut full_blocks, bw));
        }
    }

    for (s, shape) in geometry.iter().enumerate() {
        let n_f = (shape.width * shape.height) as f64;
        let inv_n = 1.0 / n_f;
        let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            let group = &mut pooled[s][c];
            for term in &mut group.features {
                *term *= inv_n;
            }
            let aux = &group.ref_aux;
            let ws_floor = 1e-4 * n_f;
            group.features[REF_START + 4] = libm::sqrt((aux[6] * inv_n).max(0.0));
            group.features[REF_START + 5] = libm::sqrt(libm::sqrt((aux[7] * inv_n).max(0.0)));
            group.features[REF_START + 8] = libm::sqrt(libm::sqrt((aux[9] * inv_n).max(0.0)));
            group.features[REF_START + 9] = aux[2] / (aux[3] + ws_floor);
            group.features[REF_START + 10] = aux[4] / (aux[5] + ws_floor);
            let var_src = aux[10] * inv_n;
            let var_dst = aux[11] * inv_n;
            let mad_src = aux[12] * inv_n;
            let mad_dst = aux[13] * inv_n;
            group.features[REF_START + 14] = (var_src - var_dst).max(0.0) / (var_src + 1e-5);
            group.features[REF_START + 15] = (mad_src - mad_dst).max(0.0) / (mad_src + 1e-4);
        }
    }
    {
        let n_cells = (geometry[1].width * geometry[1].height) as f64;
        let inv_cells = 1.0 / n_cells;
        for c in [0usize, 2usize] {
            let group = &mut pooled[0][c];
            group.features[HAAR_START] *= inv_cells;
            group.features[HAAR_START + 1] *= inv_cells;
            let ha = &group.haar_aux;
            group.features[HAAR_START + 2] = libm::sqrt((ha[0] * inv_cells).max(0.0));
            group.features[HAAR_START + 3] = libm::sqrt((ha[1] * inv_cells).max(0.0));
            group.features[HAAR_START + 4] = libm::sqrt(libm::sqrt((ha[2] * inv_cells).max(0.0)));
            group.features[HAAR_START + 5] = libm::sqrt(libm::sqrt((ha[3] * inv_cells).max(0.0)));
        }
    }

    let block_map = if EMIT_MAP {
        let n_blocks = bw * bh;
        let mut jnd = Vec::with_capacity(n_blocks);
        let mut detail_loss = Vec::with_capacity(n_blocks);
        let mut artifact_gain = Vec::with_capacity(n_blocks);
        let mut masking = Vec::with_capacity(n_blocks);
        for by in 0..bh {
            let h_blk = ((by * 8 + 8).min(h) - by * 8) as f32;
            for bx in 0..bw {
                let w_blk = ((bx * 8 + 8).min(w) - bx * 8) as f32;
                let inv_px = 1.0 / (w_blk * h_blk).max(1.0);
                let t = full_blocks[by * bw + bx];
                jnd.push(t[0] * inv_px);
                detail_loss.push(t[1] * inv_px);
                artifact_gain.push(t[2] * inv_px);
                masking.push((t[3] * inv_px).max(1.0));
            }
        }
        Some(BlockMap {
            blocks_w: bw,
            blocks_h: bh,
            jnd,
            detail_loss,
            artifact_gain,
            masking,
        })
    } else {
        None
    };

    (
        Fx2Extraction {
            features: pooled.map(|scale| scale.map(|group| group.features)),
            scale_fragility: warm.scale_fragility,
        },
        block_map,
    )
}

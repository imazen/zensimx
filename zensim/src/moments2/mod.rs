//! `ZensimProfile::B` (`zensim-b`) streaming SIMD `RefMoments2` (`UltraFastRefUnifiedS4`) engine.
//!
//! Architecture (`288` `fx2` features + `8.1 KB` ZNPR v3 monotone MLP + PCHIP calibration spline):
//! - Positive rescaled cube-root `XYB` (`255 cd/m²` SDR white; `203 cd/m²` unclamped relative
//!   linear sRGB on `compute_hdr` across `Linear`, `Pq`, and `Hlg` + `Srgb`/`DisplayP3`/`Bt2020`).
//! - Scales `0..1`: luma `Y`-only 2-moment `[ac, bc]` `11×11` reflect-101 box ring (`0` `x²` blur,
//!   `0` `sqrt`) + zero-ring cross-channel luma-masked (`k_y = 2.0`) `2×2` Haar `(HV, D)` chroma on `X, B`.
//! - Scales `2..3`: 3-channel `X, Y, B` 2-moment `[ac, bc]` `11×11` reflect-101 box ring.
//! - `WarmRefMoments2` (`PrecomputedReference` for `B`): caches reference `[ac]`, `sa_proxy`, and
//!   `s0..1` Haar `(ha, va, da, ymask)` so candidate scoring runs `1.484` `bc` blurs/px (`0`-ULP
//!   bit-exact vs cold `compute`), reusing `WarmBScratch` inside `ZensimScratch` with zero
//!   steady-state heap allocations.

mod kernels;
#[cfg(feature = "custom-profiles")]
mod sensitivity;

use core::ops::Range;

#[cfg(feature = "threads")]
use rayon::prelude::*;

use crate::color::{
    apply_gamut_matrix, composite_srgb8_bgra_to_linear, composite_srgb8_rgba_to_linear,
    srgb_u8_to_linear,
};
use crate::diffmap::{DiffmapOptions, DiffmapResult, DiffmapWeighting};
use crate::error::ZensimError;
use crate::feature_v2::{HDR_SDR_WHITE_NITS, HdrEncoding, HdrFrontEnd};
use crate::metric::{Zensim, ZensimResult, apply_mlp_scoring_with_codec, images_byte_identical};
use crate::profile::ZensimProfile;
use crate::source::{AlphaMode, ColorPrimaries, ImageSource, PixelFormat};

use self::kernels::{KernelCall, Moments2Kernels, OFFSETS, dispatch_with_kernels};

pub(super) const RADIUS: usize = 5;
pub(super) const TAPS: usize = 2 * RADIUS + 1;
const RING: usize = TAPS;
pub(super) const MAX_LANES: usize = 16;
pub(super) const PANEL: usize = 256;
pub(super) const PANEL_RAW: usize = PANEL + MAX_LANES;
pub(super) const MOMENTS_ULTRA: usize = 2;
const PARALLEL_PIXELS: usize = 192 * 192;
pub(super) const C_FRAG: f64 = 0.02;
pub(super) const DEFAULT_HAAR_LUMA_MASK_K: f32 = 2.0;

pub(super) type UltraMoments = [Vec<f32>; MOMENTS_ULTRA];
type PixelRowPair = [Vec<f32>; 6];

pub(super) struct PixelStencil<'a> {
    pub before: [&'a [f32]; 2],
    pub center: [&'a [f32]; 2],
    pub after: [&'a [f32]; 2],
    pub width: usize,
    pub height: usize,
    pub y: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct RowTotals {
    pub mom_acc: [f64; 19],
    pub haar_acc: [f64; 6],
    pub grad_sum: f64,
}

impl RowTotals {
    #[inline]
    fn merge(&mut self, other: &Self) {
        for (a, &b) in self.mom_acc.iter_mut().zip(&other.mom_acc) {
            *a += b;
        }
        for (a, &b) in self.haar_acc.iter_mut().zip(&other.haar_acc) {
            *a += b;
        }
        self.grad_sum += other.grad_sum;
    }
}

#[derive(Clone, Copy, Default)]
struct StripAcc {
    groups: [[RowTotals; 3]; 4],
    src_xyb_sum: [f64; 3],
    dst_xyb_sum: [f64; 3],
}

impl StripAcc {
    fn merge(&mut self, other: &Self) {
        for s in 0..4 {
            for c in 0..3 {
                self.groups[s][c].merge(&other.groups[s][c]);
            }
        }
        for c in 0..3 {
            self.src_xyb_sum[c] += other.src_xyb_sum[c];
            self.dst_xyb_sum[c] += other.dst_xyb_sum[c];
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Geometry {
    width: usize,
    height: usize,
}

impl Geometry {
    #[inline]
    const fn next(self) -> Self {
        Self {
            width: self.width.div_ceil(2),
            height: self.height.div_ceil(2),
        }
    }
}

#[inline]
fn geometry_4(width: usize, height: usize) -> [Geometry; 4] {
    let g0 = Geometry { width, height };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    [g0, g1, g2, g3]
}

#[inline]
fn strip_ranges(width: usize, height: usize) -> Vec<Range<usize>> {
    let use_strips = width * height >= PARALLEL_PIXELS;
    let step = if use_strips {
        height.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        height
    };
    (0..height)
        .step_by(step)
        .map(|start| start..(start + step).min(height))
        .collect()
}

#[inline(always)]
fn reflect_101(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    let phase = i.rem_euclid(2 * last);
    phase.min(2 * last - phase) as usize
}

#[inline(always)]
fn y_tap(y: isize, height: usize) -> usize {
    if (y as usize) < height {
        y as usize
    } else {
        reflect_101(y, height)
    }
}

fn mirror_plane(plane: &mut [f32], width: usize) {
    let right_end = RADIUS + width + 2 * RADIUS;
    if width > RADIUS {
        for k in 0..RADIUS {
            let src_l = RADIUS + (RADIUS - k);
            plane[k] = plane[src_l];
        }
        for k in 0..(2 * RADIUS) {
            let dst_r = RADIUS + width + k;
            let src_r = if width > 1 + k {
                RADIUS + width - 2 - k
            } else {
                RADIUS + reflect_101((width + k) as isize, width)
            };
            plane[dst_r] = plane[src_r];
        }
    } else {
        for x in (0..RADIUS).chain(RADIUS + width..right_end) {
            let source = RADIUS + reflect_101(x as isize - RADIUS as isize, width);
            plane[x] = plane[source];
        }
    }
}

fn planes<const N: usize>(len: usize) -> [Vec<f32>; N] {
    core::array::from_fn(|_| vec![0.0; len])
}

// ---------------------------------------------------------------------------
// Input row adapters (`ImageSource` SDR, `LinearPlanar`, `Hdr`)
// ---------------------------------------------------------------------------

enum RowFeed<'a, S: ImageSource> {
    Sdr(&'a S),
    LinearPlanar {
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
    },
    Hdr {
        src: &'a S,
        encoding: HdrEncoding,
        inv_unit_nits: f32,
    },
}

impl<'a, S: ImageSource> Copy for RowFeed<'a, S> {}
impl<'a, S: ImageSource> Clone for RowFeed<'a, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: ImageSource> RowFeed<'a, S> {
    #[inline]
    fn width(self) -> usize {
        match self {
            Self::Sdr(s) => s.width(),
            Self::LinearPlanar { width, .. } => width,
            Self::Hdr { src, .. } => src.width(),
        }
    }

    #[inline]
    fn height(self) -> usize {
        match self {
            Self::Sdr(s) => s.height(),
            Self::LinearPlanar { height, .. } => height,
            Self::Hdr { src, .. } => src.height(),
        }
    }
}

#[derive(Default)]
struct RowConvertScratch {
    rgb8: Vec<[u8; 3]>,
    lin: Vec<[f32; 3]>,
}

fn load_feed_row<K: Moments2Kernels, S: ImageSource>(
    math: K,
    feed: RowFeed<'_, S>,
    y: usize,
    scratch: &mut RowConvertScratch,
    out: &mut [Vec<f32>; 3],
) {
    match feed {
        RowFeed::LinearPlanar {
            planes,
            width,
            stride,
            ..
        } => {
            let off = y * stride;
            math.color_linear_planar_row(
                &planes[0][off..off + width],
                &planes[1][off..off + width],
                &planes[2][off..off + width],
                out,
            );
        }
        RowFeed::Hdr {
            src,
            encoding,
            inv_unit_nits,
        } => {
            let width = src.width();
            if scratch.lin.len() < width {
                scratch.lin.resize(width, [0.0; 3]);
            }
            crate::feature_v2_stream::hdr_source_row_to_nits(
                src,
                y,
                encoding,
                &mut scratch.lin[..width],
                crate::feature_defs::FormulaRevision::Rev7,
            );
            for px in &mut scratch.lin[..width] {
                px[0] *= inv_unit_nits;
                px[1] *= inv_unit_nits;
                px[2] *= inv_unit_nits;
            }
            math.color_linear_f32_row(&scratch.lin[..width], out);
        }
        RowFeed::Sdr(src) => {
            let width = src.width();
            let fmt = src.pixel_format();
            let opaque = matches!(src.alpha_mode(), AlphaMode::Opaque);
            let primaries = src.color_primaries();
            let need_gamut = primaries != ColorPrimaries::Srgb;
            let row_bytes = &src.row_bytes(y)[..width * fmt.bytes_per_pixel()];

            match fmt {
                PixelFormat::Srgb8Rgb => {
                    let rgb_row: &[[u8; 3]] = bytemuck::cast_slice(row_bytes);
                    if !need_gamut {
                        math.color_rgb8_row(&rgb_row[..width], out);
                    } else {
                        if scratch.lin.len() < width {
                            scratch.lin.resize(width, [0.0; 3]);
                        }
                        for (dst, &[r, g, b]) in
                            scratch.lin[..width].iter_mut().zip(&rgb_row[..width])
                        {
                            let mut px = [
                                srgb_u8_to_linear(r),
                                srgb_u8_to_linear(g),
                                srgb_u8_to_linear(b),
                            ];
                            apply_gamut_matrix(&mut px, primaries, src.gamut_mapping());
                            *dst = px;
                        }
                        math.color_linear_f32_row(&scratch.lin[..width], out);
                    }
                }
                PixelFormat::Srgb8Rgba => {
                    let rgba_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                    if opaque && !need_gamut {
                        if scratch.rgb8.len() < width {
                            scratch.rgb8.resize(width, [0; 3]);
                        }
                        for (dst, &[r, g, b, _]) in
                            scratch.rgb8[..width].iter_mut().zip(&rgba_row[..width])
                        {
                            *dst = [r, g, b];
                        }
                        math.color_rgb8_row(&scratch.rgb8[..width], out);
                    } else {
                        if scratch.lin.len() < width {
                            scratch.lin.resize(width, [0.0; 3]);
                        }
                        if opaque {
                            for (dst, &[r, g, b, _]) in
                                scratch.lin[..width].iter_mut().zip(&rgba_row[..width])
                            {
                                *dst = [
                                    srgb_u8_to_linear(r),
                                    srgb_u8_to_linear(g),
                                    srgb_u8_to_linear(b),
                                ];
                            }
                        } else {
                            composite_srgb8_rgba_to_linear(
                                &rgba_row[..width],
                                y,
                                &mut scratch.lin[..width],
                            );
                        }
                        if need_gamut {
                            for px in &mut scratch.lin[..width] {
                                apply_gamut_matrix(px, primaries, src.gamut_mapping());
                            }
                        }
                        math.color_linear_f32_row(&scratch.lin[..width], out);
                    }
                }
                PixelFormat::Srgb8Bgra => {
                    let bgra_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                    if opaque && !need_gamut {
                        if scratch.rgb8.len() < width {
                            scratch.rgb8.resize(width, [0; 3]);
                        }
                        for (dst, &[b, g, r, _]) in
                            scratch.rgb8[..width].iter_mut().zip(&bgra_row[..width])
                        {
                            *dst = [r, g, b];
                        }
                        math.color_rgb8_row(&scratch.rgb8[..width], out);
                    } else {
                        if scratch.lin.len() < width {
                            scratch.lin.resize(width, [0.0; 3]);
                        }
                        if opaque {
                            for (dst, &[b, g, r, _]) in
                                scratch.lin[..width].iter_mut().zip(&bgra_row[..width])
                            {
                                *dst = [
                                    srgb_u8_to_linear(r),
                                    srgb_u8_to_linear(g),
                                    srgb_u8_to_linear(b),
                                ];
                            }
                        } else {
                            composite_srgb8_bgra_to_linear(
                                &bgra_row[..width],
                                y,
                                &mut scratch.lin[..width],
                            );
                        }
                        if need_gamut {
                            for px in &mut scratch.lin[..width] {
                                apply_gamut_matrix(px, primaries, src.gamut_mapping());
                            }
                        }
                        math.color_linear_f32_row(&scratch.lin[..width], out);
                    }
                }
                PixelFormat::Srgb16Rgba | PixelFormat::LinearF32Rgba => {
                    if scratch.lin.len() < width {
                        scratch.lin.resize(width, [0.0; 3]);
                    }
                    crate::streaming::native_sdr_linear_row(src, y, y, &mut scratch.lin[..width]);
                    math.color_linear_f32_row(&scratch.lin[..width], out);
                }
                #[allow(unreachable_patterns)]
                other => panic!("zensim-b: unsupported pixel format {other:?}"),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Feature finalization (`288` `fx2` inputs matching `UltraFastRefUnifiedS4`)
// ---------------------------------------------------------------------------

fn finalize_moment_15(row: &RowTotals, shape: Geometry) -> ([f64; 15], f64) {
    let n_f = (shape.width * shape.height) as f64;
    let inv_n = 1.0 / n_f;
    let m = &row.mom_acc;
    let ws_floor = 1e-4 * n_f;
    let var_src = m[13] * inv_n;
    let var_dst = m[14] * inv_n;
    let mad_src = m[15] * inv_n;
    let mad_dst = m[16] * inv_n;
    let feats = [
        m[0] * inv_n,
        m[1] * inv_n,
        m[2] * inv_n,
        m[3] * inv_n,
        libm::sqrt((m[4] * inv_n).max(0.0)),
        libm::sqrt(libm::sqrt((m[5] * inv_n).max(0.0))),
        libm::sqrt(libm::sqrt((m[6] * inv_n).max(0.0))),
        m[7] / (m[8] + ws_floor),
        m[9] / (m[10] + ws_floor),
        m[11] * inv_n,
        m[12] * inv_n,
        (var_src - var_dst).max(0.0) / (var_src + 1e-5),
        (mad_src - mad_dst).max(0.0) / (mad_src + 1e-4),
        m[17] * inv_n,
        m[18] * inv_n,
    ];
    let mean_g = row.grad_sum * inv_n;
    let frag = C_FRAG / (mean_g + C_FRAG);
    (feats, frag)
}

fn finalize_moment_15_with_frag(row: &RowTotals, shape: Geometry, frag: f64) -> ([f64; 15], f64) {
    let (feats, _) = finalize_moment_15(row, shape);
    (feats, frag)
}

fn finalize_haar_6(row: &RowTotals, child_shape: Geometry) -> ([f64; 6], f64) {
    let n_cells = (child_shape.width * child_shape.height) as f64;
    let inv_c = 1.0 / n_cells;
    let h = &row.haar_acc;
    let feats = [
        h[0] * inv_c,
        h[1] * inv_c,
        libm::sqrt((h[2] * inv_c).max(0.0)),
        libm::sqrt((h[3] * inv_c).max(0.0)),
        libm::sqrt(libm::sqrt((h[4] * inv_c).max(0.0))),
        libm::sqrt(libm::sqrt((h[5] * inv_c).max(0.0))),
    ];
    let mean_g = row.grad_sum * inv_c;
    let frag = C_FRAG / (mean_g + C_FRAG);
    (feats, frag)
}

fn finalize_haar_6_with_frag(row: &RowTotals, child_shape: Geometry, frag: f64) -> ([f64; 6], f64) {
    let (feats, _) = finalize_haar_6(row, child_shape);
    (feats, frag)
}

fn pack_288_cold(acc: &StripAcc, g: &[Geometry; 4]) -> Vec<f64> {
    let mut out = vec![0.0_f64; 288];
    let mut idx = 0usize;
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            let (feats, frag) = finalize_moment_15(&acc.groups[s][c], shape);
            for d in feats {
                out[idx] = d;
                out[144 + idx] = d * frag;
                idx += 1;
            }
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            let (feats, frag) = finalize_haar_6(&acc.groups[s][c], g[s + 1]);
            for d in feats {
                out[idx] = d;
                out[144 + idx] = d * frag;
                idx += 1;
            }
        }
    }
    debug_assert_eq!(idx, 144);
    out
}

fn pack_288_warm(acc: &StripAcc, g: &[Geometry; 4], scale_frag: &[[f64; 3]; 4]) -> Vec<f64> {
    let mut out = vec![0.0_f64; 288];
    let mut idx = 0usize;
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            let (feats, frag) =
                finalize_moment_15_with_frag(&acc.groups[s][c], shape, scale_frag[s][c]);
            for d in feats {
                out[idx] = d;
                out[144 + idx] = d * frag;
                idx += 1;
            }
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            let (feats, frag) =
                finalize_haar_6_with_frag(&acc.groups[s][c], g[s + 1], scale_frag[s][c]);
            for d in feats {
                out[idx] = d;
                out[144 + idx] = d * frag;
                idx += 1;
            }
        }
    }
    debug_assert_eq!(idx, 144);
    out
}

// ---------------------------------------------------------------------------
// Cold `StripU3` (`compute` and `compute_hdr`)
// ---------------------------------------------------------------------------

struct ColdYLevel {
    geometry: Geometry,
    padded: usize,
    y_pixels: Vec<[Vec<f32>; 2]>,
    pair_pixels: [PixelRowPair; 2],
    y_blurred: Vec<UltraMoments>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl ColdYLevel {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            y_pixels: (0..ring).map(|_| planes(pixel_len)).collect(),
            pair_pixels: [planes(pixel_len), planes(pixel_len)],
            y_blurred: (0..ring).map(|_| planes(padded)).collect(),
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
            self.input.start &= !1;
        }
        self.next_output = output.start;
        self.output = output;
    }

    fn push_y_from_pair<K: Moments2Kernels>(&mut self, math: K, y: usize, y_total: &mut RowTotals) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let p_slot = y & 1;
        let ring_slot = y % self.y_pixels.len();
        {
            let src = &self.pair_pixels[p_slot];
            let dst = &mut self.y_pixels[ring_slot];
            let copy_range = RADIUS..RADIUS + width;
            dst[0][copy_range.clone()].copy_from_slice(&src[1][copy_range.clone()]);
            dst[1][copy_range.clone()].copy_from_slice(&src[4][copy_range]);
            mirror_plane(&mut dst[0], width);
            mirror_plane(&mut dst[1], width);
            math.horizontal_ultra_row(
                &dst[0],
                &dst[1],
                OFFSETS[1],
                &mut self.y_blurred[ring_slot],
                self.padded,
            );
        }
        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let center = self.next_output as isize;
            let ring = self.y_pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [before, current, after] =
                [-1, 0, 1].map(|delta| &self.y_pixels[y_tap(center + delta, height) % ring]);
            math.vertical_and_terms_ultra_row(
                &taps.map(|i| &self.y_blurred[i]),
                PixelStencil {
                    before: [&before[0], &before[1]],
                    center: [&current[0], &current[1]],
                    after: [&after[0], &after[1]],
                    width,
                    height,
                    y: self.next_output,
                },
                1,
                y_total,
            );
            self.next_output += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn downsample_from_pair<K: Moments2Kernels>(
        &self,
        math: K,
        y_child: usize,
        k_y: f32,
        emit_haar: bool,
        out_planes: &mut PixelRowPair,
        child_width: usize,
        parent_totals: &mut [RowTotals; 3],
    ) {
        let parent_width = self.geometry.width;
        let top = (2 * y_child) & 1;
        let bottom = (2 * y_child + 1).min(self.geometry.height - 1) & 1;
        if emit_haar {
            let (out_ref, out_dst) = out_planes.split_at_mut(3);
            let ref_y_top = &self.pair_pixels[top][1][RADIUS..RADIUS + parent_width];
            let ref_y_bot = &self.pair_pixels[bottom][1][RADIUS..RADIUS + parent_width];
            math.downsample_row(
                ref_y_top,
                ref_y_bot,
                &mut out_ref[1][RADIUS..RADIUS + child_width],
            );
            math.downsample_row(
                &self.pair_pixels[top][4][RADIUS..RADIUS + parent_width],
                &self.pair_pixels[bottom][4][RADIUS..RADIUS + parent_width],
                &mut out_dst[1][RADIUS..RADIUS + child_width],
            );
            for c in [0usize, 2usize] {
                math.downsample_haar_chroma_row(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[top][3 + c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][3 + c][RADIUS..RADIUS + parent_width],
                    ref_y_top,
                    ref_y_bot,
                    k_y,
                    &mut out_ref[c][RADIUS..RADIUS + child_width],
                    &mut out_dst[c][RADIUS..RADIUS + child_width],
                    &mut parent_totals[c],
                );
            }
        } else {
            for (channel, plane) in out_planes.iter_mut().enumerate() {
                let a = &self.pair_pixels[top][channel][RADIUS..RADIUS + parent_width];
                let b = &self.pair_pixels[bottom][channel][RADIUS..RADIUS + parent_width];
                math.downsample_row(a, b, &mut plane[RADIUS..RADIUS + child_width]);
            }
        }
    }
}

struct ColdSubLevel {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRowPair>,
    blurred: Vec<[UltraMoments; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl ColdSubLevel {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            pixels: (0..ring).map(|_| planes(pixel_len)).collect(),
            blurred: (0..ring)
                .map(|_| core::array::from_fn(|_| planes(padded)))
                .collect(),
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

    fn downsample_from_sub<K: Moments2Kernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let slot = y % self.pixels.len();
        let out = &mut self.pixels[slot];
        for (channel, plane) in out.iter_mut().enumerate() {
            let a = &parent.pixels[top][channel][RADIUS..RADIUS + parent_width];
            let b = &parent.pixels[bottom][channel][RADIUS..RADIUS + parent_width];
            math.downsample_row(a, b, &mut plane[RADIUS..RADIUS + width]);
        }
    }

    fn push<K: Moments2Kernels>(&mut self, math: K, y: usize, totals: &mut [RowTotals; 3]) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        {
            let row = &mut self.pixels[slot];
            for plane in &mut *row {
                mirror_plane(plane, width);
            }
            for (channel, moments) in self.blurred[slot].iter_mut().enumerate() {
                math.horizontal_ultra_row(
                    &row[channel],
                    &row[channel + 3],
                    OFFSETS[channel],
                    moments,
                    self.padded,
                );
            }
        }
        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let center = self.next_output as isize;
            let ring = self.pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [before, current, after] =
                [-1, 0, 1].map(|delta| &self.pixels[y_tap(center + delta, height) % ring]);
            for (channel, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_ultra_row(
                    &taps.map(|i| &self.blurred[i][channel]),
                    PixelStencil {
                        before: [&before[channel], &before[channel + 3]],
                        center: [&current[channel], &current[channel + 3]],
                        after: [&after[channel], &after[channel + 3]],
                        width,
                        height,
                        y: self.next_output,
                    },
                    channel,
                    total,
                );
            }
            self.next_output += 1;
        }
    }
}

struct ColdStripU3 {
    s0: ColdYLevel,
    s1: ColdYLevel,
    s2: ColdSubLevel,
    s3: ColdSubLevel,
    src_scratch: RowConvertScratch,
    dst_scratch: RowConvertScratch,
}

impl ColdStripU3 {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: ColdYLevel::new(g[0]),
            s1: ColdYLevel::new(g[1]),
            s2: ColdSubLevel::new(g[2]),
            s3: ColdSubLevel::new(g[3]),
            src_scratch: RowConvertScratch::default(),
            dst_scratch: RowConvertScratch::default(),
        }
    }

    fn scan<K: Moments2Kernels, S: ImageSource, D: ImageSource>(
        &mut self,
        math: K,
        src: RowFeed<'_, S>,
        dst: RowFeed<'_, D>,
        rows: Range<usize>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<StripAcc, ZensimError> {
        self.s3.reset((rows.start >> 3)..rows.end.div_ceil(8), None);
        self.s2.reset(
            (rows.start >> 2)..rows.end.div_ceil(4),
            Some(&self.s3.input),
        );
        self.s1.reset(
            (rows.start >> 1)..rows.end.div_ceil(2),
            Some(&self.s2.input),
        );
        self.s0.reset(rows, Some(&self.s1.input));

        let k_y = DEFAULT_HAAR_LUMA_MASK_K;
        let w0 = self.s0.geometry.width;
        let mut totals = StripAcc::default();

        for (step_idx, y0) in self.s0.input.clone().enumerate() {
            if step_idx % 16 == 0
                && let Some(st) = stop
            {
                st.check().map_err(ZensimError::from)?;
            }
            {
                let pair_row = &mut self.s0.pair_pixels[y0 & 1];
                let (a_ch, b_ch) = pair_row.split_at_mut(3);
                load_feed_row(
                    math,
                    src,
                    y0,
                    &mut self.src_scratch,
                    (&mut a_ch[..3]).try_into().unwrap(),
                );
                load_feed_row(
                    math,
                    dst,
                    y0,
                    &mut self.dst_scratch,
                    (&mut b_ch[..3]).try_into().unwrap(),
                );
                if self.s0.output.contains(&y0) {
                    for c in 0..3 {
                        totals.src_xyb_sum[c] += math.sum_plane_row(&a_ch[c][RADIUS..RADIUS + w0]);
                        totals.dst_xyb_sum[c] += math.sum_plane_row(&b_ch[c][RADIUS..RADIUS + w0]);
                    }
                }
            }
            self.s0.push_y_from_pair(math, y0, &mut totals.groups[0][1]);

            let p0 = y0 % 2 == 1 || y0 == self.s0.geometry.height - 1;
            if !p0 || !self.s1.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let emit0 = self.s1.output.contains(&y1);
            let w1 = self.s1.geometry.width;
            self.s0.downsample_from_pair(
                math,
                y1,
                k_y,
                emit0,
                &mut self.s1.pair_pixels[y1 & 1],
                w1,
                &mut totals.groups[0],
            );
            self.s1.push_y_from_pair(math, y1, &mut totals.groups[1][1]);

            let p1 = y1 % 2 == 1 || y1 == self.s1.geometry.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let emit1 = self.s2.output.contains(&y2);
            let slot2 = y2 % self.s2.pixels.len();
            let w2 = self.s2.geometry.width;
            self.s1.downsample_from_pair(
                math,
                y2,
                k_y,
                emit1,
                &mut self.s2.pixels[slot2],
                w2,
                &mut totals.groups[1],
            );
            self.s2.push(math, y2, &mut totals.groups[2]);

            let p2 = y2 % 2 == 1 || y2 == self.s2.geometry.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            self.s3.downsample_from_sub(math, &self.s2, y3);
            self.s3.push(math, y3, &mut totals.groups[3]);
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert_eq!(self.s1.next_output, self.s1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        Ok(totals)
    }
}

fn run_cold_walk<K: Moments2Kernels, S: ImageSource + Sync, D: ImageSource + Sync>(
    math: K,
    src: RowFeed<'_, S>,
    dst: RowFeed<'_, D>,
    parallel: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
    let w = src.width();
    let h = src.height();
    let g = geometry_4(w, h);
    let ranges = strip_ranges(w, h);

    #[cfg(feature = "threads")]
    let strip_results: Result<Vec<StripAcc>, ZensimError> = if parallel && ranges.len() > 1 {
        ranges
            .into_par_iter()
            .map_init(
                || ColdStripU3::new(&g),
                |strip, r| strip.scan(math, src, dst, r, stop),
            )
            .collect()
    } else {
        let mut strip = ColdStripU3::new(&g);
        ranges
            .into_iter()
            .map(|r| strip.scan(math, src, dst, r, stop))
            .collect()
    };
    #[cfg(not(feature = "threads"))]
    let strip_results: Result<Vec<StripAcc>, ZensimError> = {
        let _ = parallel;
        let mut strip = ColdStripU3::new(&g);
        ranges
            .into_iter()
            .map(|r| strip.scan(math, src, dst, r, stop))
            .collect()
    };

    let mut total = StripAcc::default();
    for s in &strip_results? {
        total.merge(s);
    }
    let inv_n = 1.0 / (w * h) as f64;
    let mean_offset =
        core::array::from_fn(|c| (total.src_xyb_sum[c] - total.dst_xyb_sum[c]) * inv_n);
    Ok((pack_288_cold(&total, &g), mean_offset))
}

// ---------------------------------------------------------------------------
// `WarmRefMoments2` (`PrecomputedReference` for `B`) + `WarmBScratch` (`ZensimScratch`)
// ---------------------------------------------------------------------------

struct CachedYScale {
    geometry: Geometry,
    padded: usize,
    pixel_stride: usize,
    pixels: Vec<f32>,
    mean_a: Vec<f32>,
    sa_proxy: Vec<f32>,
}

impl CachedYScale {
    fn alloc(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_stride = padded + MAX_LANES;
        let h = geometry.height;
        Self {
            geometry,
            padded,
            pixel_stride,
            pixels: vec![0.0; h * pixel_stride],
            mean_a: vec![0.0; h * padded],
            sa_proxy: vec![0.0; h * padded],
        }
    }

    #[inline(always)]
    fn pixel_row(&self, y: usize) -> &[f32] {
        let s = y * self.pixel_stride;
        &self.pixels[s..s + self.pixel_stride]
    }

    #[inline(always)]
    fn mean_row(&self, y: usize) -> &[f32] {
        let s = y * self.padded;
        &self.mean_a[s..s + self.padded]
    }

    #[inline(always)]
    fn sa_row(&self, y: usize) -> &[f32] {
        let s = y * self.padded;
        &self.sa_proxy[s..s + self.padded]
    }
}

struct CachedHaarLevel {
    stride: usize,
    ha: [Vec<f32>; 2],
    va: [Vec<f32>; 2],
    da: [Vec<f32>; 2],
    ymask: Vec<f32>,
}

impl CachedHaarLevel {
    fn alloc(child: Geometry) -> Self {
        let stride = child.width.next_multiple_of(MAX_LANES);
        let n = child.height * stride;
        Self {
            stride,
            ha: [vec![0.0; n], vec![0.0; n]],
            va: [vec![0.0; n], vec![0.0; n]],
            da: [vec![0.0; n], vec![0.0; n]],
            ymask: vec![0.0; n],
        }
    }
}

struct CachedSubScale2M {
    geometry: Geometry,
    padded: usize,
    pixel_stride: usize,
    pixels: [Vec<f32>; 3],
    mean_a: [Vec<f32>; 3],
    sa_proxy: [Vec<f32>; 3],
}

impl CachedSubScale2M {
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
            sa_proxy: core::array::from_fn(|_| vec![0.0; h * padded]),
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
        &self.sa_proxy[c][s..s + self.padded]
    }
}

pub(crate) struct WarmRefMoments2 {
    geometry: [Geometry; 4],
    y_scales: [CachedYScale; 2],
    haar: [CachedHaarLevel; 2],
    subs: [CachedSubScale2M; 2],
    scale_fragility: [[f64; 3]; 4],
    ref_xyb_sums: [f64; 3],
}

fn precompute_y_moments<K: Moments2Kernels>(
    math: K,
    y_scale: &mut CachedYScale,
    s0_ranges: &[Range<usize>],
    scale: usize,
) -> f64 {
    let Geometry { width, height } = y_scale.geometry;
    let padded = y_scale.padded;
    let ring = height.min(RING);
    let mut m0_ring: Vec<Vec<f32>> = (0..ring).map(|_| vec![0.0; padded]).collect();
    let mut next_out = 0usize;
    let mut row_grads = vec![0.0_f64; height];

    for y in 0..height {
        let slot = y % ring;
        let p_row = &y_scale.pixels[y * y_scale.pixel_stride..(y + 1) * y_scale.pixel_stride];
        math.horizontal_dist_1m_row(p_row, OFFSETS[1], &mut m0_ring[slot], padded);

        while next_out < height && (next_out + RADIUS).min(height - 1) <= y {
            let center = next_out as isize;
            let taps_m0 = core::array::from_fn::<_, TAPS, _>(|i| {
                let r = y_tap(center + i as isize - RADIUS as isize, height) % ring;
                m0_ring[r].as_slice()
            });
            let y_b = y_tap(center - 1, height);
            let y_c = next_out;
            let y_a = y_tap(center + 1, height);
            let s = y_scale.pixel_stride;
            row_grads[y_c] = math.vertical_ultra_ref_precompute_row(
                &taps_m0,
                &y_scale.pixels[y_b * s..(y_b + 1) * s],
                &y_scale.pixels[y_c * s..(y_c + 1) * s],
                &y_scale.pixels[y_a * s..(y_a + 1) * s],
                width,
                padded,
                1,
                &mut y_scale.mean_a[y_c * padded..(y_c + 1) * padded],
                &mut y_scale.sa_proxy[y_c * padded..(y_c + 1) * padded],
            );
            next_out += 1;
        }
    }
    debug_assert_eq!(next_out, height);
    let mut grad_sum = 0.0_f64;
    for r in s0_ranges {
        let out = (r.start >> scale)..r.end.div_ceil(1 << scale);
        let mut strip_g = 0.0_f64;
        for &g in &row_grads[out] {
            strip_g += g;
        }
        grad_sum += strip_g;
    }
    let inv_n = 1.0 / (width * height) as f64;
    C_FRAG / (grad_sum * inv_n + C_FRAG)
}

fn precompute_sub_moments_2m<K: Moments2Kernels>(
    math: K,
    sub: &mut CachedSubScale2M,
    s0_ranges: &[Range<usize>],
    scale: usize,
) -> [f64; 3] {
    let Geometry { width, height } = sub.geometry;
    let padded = sub.padded;
    let ring = height.min(RING);
    let mut m0_ring: Vec<[Vec<f32>; 3]> = (0..ring)
        .map(|_| core::array::from_fn(|_| vec![0.0; padded]))
        .collect();
    let mut next_out = 0usize;
    let mut row_grads = [
        vec![0.0_f64; height],
        vec![0.0_f64; height],
        vec![0.0_f64; height],
    ];

    for y in 0..height {
        let slot = y % ring;
        let s = sub.pixel_stride;
        for c in 0..3 {
            let p_row = &sub.pixels[c][y * s..(y + 1) * s];
            math.horizontal_dist_1m_row(p_row, OFFSETS[c], &mut m0_ring[slot][c], padded);
        }
        while next_out < height && (next_out + RADIUS).min(height - 1) <= y {
            let center = next_out as isize;
            let tap_slots = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let y_b = y_tap(center - 1, height);
            let y_c = next_out;
            let y_a = y_tap(center + 1, height);
            for (c, rg) in row_grads.iter_mut().enumerate() {
                let taps_m0 = tap_slots.map(|r| m0_ring[r][c].as_slice());
                rg[y_c] = math.vertical_ultra_ref_precompute_row(
                    &taps_m0,
                    &sub.pixels[c][y_b * s..(y_b + 1) * s],
                    &sub.pixels[c][y_c * s..(y_c + 1) * s],
                    &sub.pixels[c][y_a * s..(y_a + 1) * s],
                    width,
                    padded,
                    c,
                    &mut sub.mean_a[c][y_c * padded..(y_c + 1) * padded],
                    &mut sub.sa_proxy[c][y_c * padded..(y_c + 1) * padded],
                );
            }
            next_out += 1;
        }
    }
    debug_assert_eq!(next_out, height);
    let mut grad_sums = [0.0_f64; 3];
    for r in s0_ranges {
        let out = (r.start >> scale)..r.end.div_ceil(1 << scale);
        for c in 0..3 {
            let mut strip_g = 0.0_f64;
            for &g in &row_grads[c][out.clone()] {
                strip_g += g;
            }
            grad_sums[c] += strip_g;
        }
    }
    let inv_n = 1.0 / (width * height) as f64;
    grad_sums.map(|g| C_FRAG / (g * inv_n + C_FRAG))
}

fn prepare_warm_impl<K: Moments2Kernels, S: ImageSource>(
    math: K,
    src: RowFeed<'_, S>,
) -> WarmRefMoments2 {
    let geometry = geometry_4(src.width(), src.height());
    let [g0, g1, g2, g3] = geometry;
    let s0_ranges = strip_ranges(g0.width, g0.height);
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;

    let mut y0 = CachedYScale::alloc(g0);
    let mut y1 = CachedYScale::alloc(g1);
    let mut haar0 = CachedHaarLevel::alloc(g1);
    let mut haar1 = CachedHaarLevel::alloc(g2);
    let mut sub2 = CachedSubScale2M::alloc(g2);
    let mut sub3 = CachedSubScale2M::alloc(g3);
    let mut scale_fragility = [[0.0; 3]; 4];

    let mut scratch = RowConvertScratch::default();
    let mut pair_s0: [[Vec<f32>; 3]; 2] = [planes(y0.pixel_stride), planes(y0.pixel_stride)];
    let mut pair_s1: [[Vec<f32>; 3]; 2] = [planes(y1.pixel_stride), planes(y1.pixel_stride)];
    let mut haar0_row_grad = [vec![0.0_f64; g1.height], vec![0.0_f64; g1.height]];
    let mut haar1_row_grad = [vec![0.0_f64; g2.height], vec![0.0_f64; g2.height]];
    let mut row_xyb_sums = [
        vec![0.0_f64; g0.height],
        vec![0.0_f64; g0.height],
        vec![0.0_f64; g0.height],
    ];

    for r0 in 0..g0.height {
        let slot0 = r0 & 1;
        load_feed_row(math, src, r0, &mut scratch, &mut pair_s0[slot0]);
        for c in 0..3 {
            row_xyb_sums[c][r0] = math.sum_plane_row(&pair_s0[slot0][c][RADIUS..RADIUS + g0.width]);
        }
        {
            let dst_y0 = &mut y0.pixels[r0 * y0.pixel_stride..(r0 + 1) * y0.pixel_stride];
            dst_y0[RADIUS..RADIUS + g0.width]
                .copy_from_slice(&pair_s0[slot0][1][RADIUS..RADIUS + g0.width]);
            mirror_plane(dst_y0, g0.width);
        }

        if r0 % 2 == 1 || r0 == g0.height - 1 {
            let r1 = r0 / 2;
            let top0 = (2 * r1) & 1;
            let bot0 = (2 * r1 + 1).min(g0.height - 1) & 1;
            let slot1 = r1 & 1;
            let ref_y0_top = &pair_s0[top0][1][RADIUS..RADIUS + g0.width];
            let ref_y0_bot = &pair_s0[bot0][1][RADIUS..RADIUS + g0.width];
            math.downsample_row(
                ref_y0_top,
                ref_y0_bot,
                &mut pair_s1[slot1][1][RADIUS..RADIUS + g1.width],
            );
            {
                let dst_y1 = &mut y1.pixels[r1 * y1.pixel_stride..(r1 + 1) * y1.pixel_stride];
                dst_y1[RADIUS..RADIUS + g1.width]
                    .copy_from_slice(&pair_s1[slot1][1][RADIUS..RADIUS + g1.width]);
                mirror_plane(dst_y1, g1.width);
            }
            let h0_off = r1 * haar0.stride;
            for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                haar0_row_grad[ci][r1] = math.downsample_haar_ref_precompute_row(
                    &pair_s0[top0][c][RADIUS..RADIUS + g0.width],
                    &pair_s0[bot0][c][RADIUS..RADIUS + g0.width],
                    ref_y0_top,
                    ref_y0_bot,
                    k_y,
                    &mut pair_s1[slot1][c][RADIUS..RADIUS + g1.width],
                    &mut haar0.ha[ci][h0_off..h0_off + g1.width],
                    &mut haar0.va[ci][h0_off..h0_off + g1.width],
                    &mut haar0.da[ci][h0_off..h0_off + g1.width],
                    &mut haar0.ymask[h0_off..h0_off + g1.width],
                    ci == 0,
                );
            }

            if r1 % 2 == 1 || r1 == g1.height - 1 {
                let r2 = r1 / 2;
                let top1 = (2 * r2) & 1;
                let bot1 = (2 * r2 + 1).min(g1.height - 1) & 1;
                let ref_y1_top = &pair_s1[top1][1][RADIUS..RADIUS + g1.width];
                let ref_y1_bot = &pair_s1[bot1][1][RADIUS..RADIUS + g1.width];
                let s2_off = r2 * sub2.pixel_stride;
                math.downsample_row(
                    ref_y1_top,
                    ref_y1_bot,
                    &mut sub2.pixels[1][s2_off + RADIUS..s2_off + RADIUS + g2.width],
                );
                mirror_plane(
                    &mut sub2.pixels[1][s2_off..s2_off + sub2.pixel_stride],
                    g2.width,
                );
                let h1_off = r2 * haar1.stride;
                for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                    haar1_row_grad[ci][r2] = math.downsample_haar_ref_precompute_row(
                        &pair_s1[top1][c][RADIUS..RADIUS + g1.width],
                        &pair_s1[bot1][c][RADIUS..RADIUS + g1.width],
                        ref_y1_top,
                        ref_y1_bot,
                        k_y,
                        &mut sub2.pixels[c][s2_off + RADIUS..s2_off + RADIUS + g2.width],
                        &mut haar1.ha[ci][h1_off..h1_off + g2.width],
                        &mut haar1.va[ci][h1_off..h1_off + g2.width],
                        &mut haar1.da[ci][h1_off..h1_off + g2.width],
                        &mut haar1.ymask[h1_off..h1_off + g2.width],
                        ci == 0,
                    );
                    mirror_plane(
                        &mut sub2.pixels[c][s2_off..s2_off + sub2.pixel_stride],
                        g2.width,
                    );
                }

                if r2 % 2 == 1 || r2 == g2.height - 1 {
                    let r3 = r2 / 2;
                    let top2 = 2 * r3;
                    let bot2 = (2 * r3 + 1).min(g2.height - 1);
                    let s3_off = r3 * sub3.pixel_stride;
                    for c in 0..3 {
                        math.downsample_row(
                            &sub2.pixels[c][top2 * sub2.pixel_stride + RADIUS
                                ..top2 * sub2.pixel_stride + RADIUS + g2.width],
                            &sub2.pixels[c][bot2 * sub2.pixel_stride + RADIUS
                                ..bot2 * sub2.pixel_stride + RADIUS + g2.width],
                            &mut sub3.pixels[c][s3_off + RADIUS..s3_off + RADIUS + g3.width],
                        );
                        mirror_plane(
                            &mut sub3.pixels[c][s3_off..s3_off + sub3.pixel_stride],
                            g3.width,
                        );
                    }
                }
            }
        }
    }

    scale_fragility[0][1] = precompute_y_moments(math, &mut y0, &s0_ranges, 0);
    scale_fragility[1][1] = precompute_y_moments(math, &mut y1, &s0_ranges, 1);
    scale_fragility[2] = precompute_sub_moments_2m(math, &mut sub2, &s0_ranges, 2);
    scale_fragility[3] = precompute_sub_moments_2m(math, &mut sub3, &s0_ranges, 3);

    let inv_c0 = 1.0 / (g1.width * g1.height) as f64;
    let inv_c1 = 1.0 / (g2.width * g2.height) as f64;
    for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
        let mut g0_sum = 0.0_f64;
        let mut g1_sum = 0.0_f64;
        for r in &s0_ranges {
            let mut s0_g = 0.0_f64;
            for &v in &haar0_row_grad[ci][(r.start >> 1)..r.end.div_ceil(2)] {
                s0_g += v;
            }
            g0_sum += s0_g;
            let mut s1_g = 0.0_f64;
            for &v in &haar1_row_grad[ci][(r.start >> 2)..r.end.div_ceil(4)] {
                s1_g += v;
            }
            g1_sum += s1_g;
        }
        scale_fragility[0][c] = C_FRAG / (g0_sum * inv_c0 + C_FRAG);
        scale_fragility[1][c] = C_FRAG / (g1_sum * inv_c1 + C_FRAG);
    }

    let mut ref_xyb_sums = [0.0_f64; 3];
    for r in &s0_ranges {
        for c in 0..3 {
            let mut strip_s = 0.0_f64;
            for &v in &row_xyb_sums[c][r.clone()] {
                strip_s += v;
            }
            ref_xyb_sums[c] += strip_s;
        }
    }

    WarmRefMoments2 {
        geometry,
        y_scales: [y0, y1],
        haar: [haar0, haar1],
        subs: [sub2, sub3],
        scale_fragility,
        ref_xyb_sums,
    }
}

struct WarmDstYRing {
    geometry: Geometry,
    padded: usize,
    y_dst_pixels: Vec<Vec<f32>>,
    y_dst_bc: Vec<Vec<f32>>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl WarmDstYRing {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            y_dst_pixels: (0..ring).map(|_| vec![0.0; pixel_len]).collect(),
            y_dst_bc: (0..ring).map(|_| vec![0.0; padded]).collect(),
            input: 0..0,
            output: 0..0,
            next_output: 0,
        }
    }

    fn reset_even(&mut self, output: Range<usize>, child_input: Option<&Range<usize>>) {
        self.input =
            output.start.saturating_sub(RADIUS)..(output.end + RADIUS).min(self.geometry.height);
        if let Some(child) = child_input {
            self.input.start = self.input.start.min(child.start * 2);
            self.input.end = self
                .input
                .end
                .max((child.end * 2).min(self.geometry.height));
            self.input.start &= !1;
        }
        self.next_output = output.start;
        self.output = output;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_y_row<K: Moments2Kernels, const EMIT_DIFFMAP: bool>(
        &mut self,
        math: K,
        y: usize,
        src_y_row: &[f32],
        ref_y: &CachedYScale,
        y_total: &mut RowTotals,
        dm_plane: &mut [f32],
        dm_y0: usize,
        dm_weights: MomentMapWeights<'_>,
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let ring_slot = y % self.y_dst_pixels.len();
        {
            let dst = &mut self.y_dst_pixels[ring_slot];
            dst[RADIUS..RADIUS + width].copy_from_slice(&src_y_row[RADIUS..RADIUS + width]);
            mirror_plane(dst, width);
            math.horizontal_dist_1m_row(
                dst,
                OFFSETS[1],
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
            let dm_slice = if EMIT_DIFFMAP {
                let rel_y = out_y - dm_y0;
                &mut dm_plane[rel_y * width..(rel_y + 1) * width]
            } else {
                &mut []
            };
            math.vertical_and_terms_warm_row::<EMIT_DIFFMAP>(
                &taps.map(|i| self.y_dst_bc[i].as_slice()),
                ref_y.mean_row(out_y),
                ref_y.sa_row(out_y),
                PixelStencil {
                    before: [ref_y.pixel_row(y_tap(center - 1, height)), d_before],
                    center: [ref_y.pixel_row(out_y), d_current],
                    after: [ref_y.pixel_row(y_tap(center + 1, height)), d_after],
                    width,
                    height,
                    y: out_y,
                },
                1,
                y_total,
                dm_slice,
                dm_weights,
            );
            self.next_output += 1;
        }
    }
}

struct WarmDstSubRing {
    geometry: Geometry,
    padded: usize,
    dst_pixels: Vec<[Vec<f32>; 3]>,
    dst_bc: Vec<[Vec<f32>; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl WarmDstSubRing {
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

    fn downsample_from_sub<K: Moments2Kernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.dst_pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.dst_pixels.len();
        let slot = y % self.dst_pixels.len();
        let out = &mut self.dst_pixels[slot];
        for (c, plane) in out.iter_mut().enumerate() {
            let a = &parent.dst_pixels[top][c][RADIUS..RADIUS + parent_width];
            let b = &parent.dst_pixels[bottom][c][RADIUS..RADIUS + parent_width];
            math.downsample_row(a, b, &mut plane[RADIUS..RADIUS + width]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push<K: Moments2Kernels, const EMIT_DIFFMAP: bool>(
        &mut self,
        math: K,
        y: usize,
        ref_sub: &CachedSubScale2M,
        totals: &mut [RowTotals; 3],
        dm_plane: &mut [f32],
        dm_y0: usize,
        dm_weights: [MomentMapWeights<'_>; 3],
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.dst_pixels.len();
        {
            let row = &mut self.dst_pixels[slot];
            for (c, plane) in row.iter_mut().enumerate() {
                mirror_plane(plane, width);
                math.horizontal_dist_1m_row(
                    plane,
                    OFFSETS[c],
                    &mut self.dst_bc[slot][c],
                    self.padded,
                );
            }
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
            for (c, total) in totals.iter_mut().enumerate() {
                let dm_slice = if EMIT_DIFFMAP {
                    let rel_y = out_y - dm_y0;
                    &mut dm_plane[rel_y * width..(rel_y + 1) * width]
                } else {
                    &mut []
                };
                math.vertical_and_terms_warm_row::<EMIT_DIFFMAP>(
                    &taps.map(|i| self.dst_bc[i][c].as_slice()),
                    ref_sub.mean_row(c, out_y),
                    ref_sub.sa_row(c, out_y),
                    PixelStencil {
                        before: [
                            ref_sub.pixel_row(c, y_tap(center - 1, height)),
                            &d_before[c],
                        ],
                        center: [ref_sub.pixel_row(c, out_y), &d_current[c]],
                        after: [ref_sub.pixel_row(c, y_tap(center + 1, height)), &d_after[c]],
                        width,
                        height,
                        y: out_y,
                    },
                    c,
                    total,
                    dm_slice,
                    dm_weights[c],
                );
            }
            self.next_output += 1;
        }
    }
}

struct WarmCompareStrip {
    geometry: [Geometry; 4],
    pair_s0: [[Vec<f32>; 3]; 2],
    pair_s1: [[Vec<f32>; 3]; 2],
    s0_y: WarmDstYRing,
    s1_y: WarmDstYRing,
    s2: WarmDstSubRing,
    s3: WarmDstSubRing,
    scratch: RowConvertScratch,
}

impl WarmCompareStrip {
    fn new(g: &[Geometry; 4]) -> Self {
        let p0 = g[0].width.next_multiple_of(MAX_LANES) + MAX_LANES;
        let p1 = g[1].width.next_multiple_of(MAX_LANES) + MAX_LANES;
        Self {
            geometry: *g,
            pair_s0: [planes(p0), planes(p0)],
            pair_s1: [planes(p1), planes(p1)],
            s0_y: WarmDstYRing::new(g[0]),
            s1_y: WarmDstYRing::new(g[1]),
            s2: WarmDstSubRing::new(g[2]),
            s3: WarmDstSubRing::new(g[3]),
            scratch: RowConvertScratch::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan<K: Moments2Kernels, D: ImageSource, const EMIT_DIFFMAP: bool>(
        &mut self,
        math: K,
        warm: &WarmRefMoments2,
        dst: RowFeed<'_, D>,
        rows: Range<usize>,
        stop: Option<&dyn enough::Stop>,
        dm_scales: &mut [&mut [f32]; 4],
        dm_cfg: &WarmDiffmapWeights,
    ) -> Result<StripAcc, ZensimError> {
        let out_s3 = (rows.start >> 3)..rows.end.div_ceil(8);
        let out_s2 = (rows.start >> 2)..rows.end.div_ceil(4);
        let out_s1 = (rows.start >> 1)..rows.end.div_ceil(2);
        let out_s0 = rows;

        self.s3.reset(out_s3.clone(), None);
        self.s2.reset(out_s2.clone(), Some(&self.s3.input));
        self.s1_y.reset_even(out_s1.clone(), Some(&self.s2.input));
        self.s0_y.reset_even(out_s0.clone(), Some(&self.s1_y.input));

        let [g0, g1, g2, _g3] = warm.geometry;
        let mut totals = StripAcc::default();

        for (step_idx, y0) in self.s0_y.input.clone().enumerate() {
            if step_idx % 16 == 0
                && let Some(st) = stop
            {
                st.check().map_err(ZensimError::from)?;
            }
            let slot0 = y0 & 1;
            load_feed_row(math, dst, y0, &mut self.scratch, &mut self.pair_s0[slot0]);
            if self.s0_y.output.contains(&y0) {
                for c in 0..3 {
                    totals.dst_xyb_sum[c] +=
                        math.sum_plane_row(&self.pair_s0[slot0][c][RADIUS..RADIUS + g0.width]);
                }
            }
            self.s0_y.push_y_row::<K, EMIT_DIFFMAP>(
                math,
                y0,
                &self.pair_s0[slot0][1],
                &warm.y_scales[0],
                &mut totals.groups[0][1],
                dm_scales[0],
                out_s0.start,
                dm_cfg.moments(0, 1),
            );

            let p0 = y0 % 2 == 1 || y0 == g0.height - 1;
            if !p0 || !self.s1_y.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let top0 = (2 * y1) & 1;
            let bot0 = (2 * y1 + 1).min(g0.height - 1) & 1;
            let slot1 = y1 & 1;
            math.downsample_row(
                &self.pair_s0[top0][1][RADIUS..RADIUS + g0.width],
                &self.pair_s0[bot0][1][RADIUS..RADIUS + g0.width],
                &mut self.pair_s1[slot1][1][RADIUS..RADIUS + g1.width],
            );
            if self.s1_y.output.contains(&y1) {
                let h0 = &warm.haar[0];
                let h0_off = y1 * h0.stride;
                let dm_cell_s1 = if EMIT_DIFFMAP {
                    let rel = y1 - out_s1.start;
                    &mut dm_scales[1][rel * g1.width..(rel + 1) * g1.width]
                } else {
                    &mut []
                };
                for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                    math.downsample_haar_warm_row::<EMIT_DIFFMAP>(
                        &h0.ha[ci][h0_off..h0_off + g1.width],
                        &h0.va[ci][h0_off..h0_off + g1.width],
                        &h0.da[ci][h0_off..h0_off + g1.width],
                        &h0.ymask[h0_off..h0_off + g1.width],
                        &self.pair_s0[top0][c][RADIUS..RADIUS + g0.width],
                        &self.pair_s0[bot0][c][RADIUS..RADIUS + g0.width],
                        &mut self.pair_s1[slot1][c][RADIUS..RADIUS + g1.width],
                        &mut totals.groups[0][c],
                        dm_cell_s1,
                        dm_cfg.haar(0, ci),
                    );
                }
            } else {
                for c in [0usize, 2usize] {
                    math.downsample_row(
                        &self.pair_s0[top0][c][RADIUS..RADIUS + g0.width],
                        &self.pair_s0[bot0][c][RADIUS..RADIUS + g0.width],
                        &mut self.pair_s1[slot1][c][RADIUS..RADIUS + g1.width],
                    );
                }
            }
            self.s1_y.push_y_row::<K, EMIT_DIFFMAP>(
                math,
                y1,
                &self.pair_s1[slot1][1],
                &warm.y_scales[1],
                &mut totals.groups[1][1],
                dm_scales[1],
                out_s1.start,
                dm_cfg.moments(1, 1),
            );

            let p1 = y1 % 2 == 1 || y1 == g1.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let top1 = (2 * y2) & 1;
            let bot1 = (2 * y2 + 1).min(g1.height - 1) & 1;
            let slot2 = y2 % self.s2.dst_pixels.len();
            math.downsample_row(
                &self.pair_s1[top1][1][RADIUS..RADIUS + g1.width],
                &self.pair_s1[bot1][1][RADIUS..RADIUS + g1.width],
                &mut self.s2.dst_pixels[slot2][1][RADIUS..RADIUS + g2.width],
            );
            if self.s2.output.contains(&y2) {
                let h1 = &warm.haar[1];
                let h1_off = y2 * h1.stride;
                let dm_cell_s2 = if EMIT_DIFFMAP {
                    let rel = y2 - out_s2.start;
                    &mut dm_scales[2][rel * g2.width..(rel + 1) * g2.width]
                } else {
                    &mut []
                };
                for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                    math.downsample_haar_warm_row::<EMIT_DIFFMAP>(
                        &h1.ha[ci][h1_off..h1_off + g2.width],
                        &h1.va[ci][h1_off..h1_off + g2.width],
                        &h1.da[ci][h1_off..h1_off + g2.width],
                        &h1.ymask[h1_off..h1_off + g2.width],
                        &self.pair_s1[top1][c][RADIUS..RADIUS + g1.width],
                        &self.pair_s1[bot1][c][RADIUS..RADIUS + g1.width],
                        &mut self.s2.dst_pixels[slot2][c][RADIUS..RADIUS + g2.width],
                        &mut totals.groups[1][c],
                        dm_cell_s2,
                        dm_cfg.haar(1, ci),
                    );
                }
            } else {
                for c in [0usize, 2usize] {
                    math.downsample_row(
                        &self.pair_s1[top1][c][RADIUS..RADIUS + g1.width],
                        &self.pair_s1[bot1][c][RADIUS..RADIUS + g1.width],
                        &mut self.s2.dst_pixels[slot2][c][RADIUS..RADIUS + g2.width],
                    );
                }
            }
            self.s2.push::<K, EMIT_DIFFMAP>(
                math,
                y2,
                &warm.subs[0],
                &mut totals.groups[2],
                dm_scales[2],
                out_s2.start,
                core::array::from_fn(|c| dm_cfg.moments(2, c)),
            );

            let p2 = y2 % 2 == 1 || y2 == g2.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            self.s3.downsample_from_sub(math, &self.s2, y3);
            self.s3.push::<K, EMIT_DIFFMAP>(
                math,
                y3,
                &warm.subs[1],
                &mut totals.groups[3],
                dm_scales[3],
                out_s3.start,
                core::array::from_fn(|c| dm_cfg.moments(3, c)),
            );
        }
        debug_assert_eq!(self.s0_y.next_output, self.s0_y.output.end);
        debug_assert_eq!(self.s1_y.next_output, self.s1_y.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        Ok(totals)
    }
}

#[derive(Default)]
pub(crate) struct WarmBScratch {
    strips: Vec<WarmCompareStrip>,
}

impl WarmBScratch {
    fn ensure_strips(&mut self, g: &[Geometry; 4], count: usize) {
        if self.strips.first().is_some_and(|s| &s.geometry != g) {
            self.strips.clear();
        }
        while self.strips.len() < count {
            self.strips.push(WarmCompareStrip::new(g));
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum MapRowWeights<'a, Legacy, const N: usize> {
    Legacy(Legacy),
    #[cfg_attr(not(feature = "custom-profiles"), allow(dead_code))]
    Sensitivity(&'a [f32; N]),
}

pub(super) type MomentMapWeights<'a> = MapRowWeights<'a, [f32; 4], 19>;
pub(super) type HaarMapWeights<'a> = MapRowWeights<'a, f32, 6>;

#[derive(Default)]
struct WarmDiffmapWeights {
    per_scale: [[[f32; 4]; 3]; 4],
    haar_ch: [[f32; 2]; 2],
    scale_blend: [f32; 4],
    #[cfg(feature = "custom-profiles")]
    sensitivity: Option<sensitivity::PoolSensitivity>,
}

impl WarmDiffmapWeights {
    fn moments(&self, scale: usize, channel: usize) -> MomentMapWeights<'_> {
        #[cfg(feature = "custom-profiles")]
        if let Some(sensitivity) = &self.sensitivity {
            return MapRowWeights::Sensitivity(&sensitivity.moments[scale][channel]);
        }
        MapRowWeights::Legacy(self.per_scale[scale][channel])
    }

    fn haar(&self, scale: usize, channel: usize) -> HaarMapWeights<'_> {
        #[cfg(feature = "custom-profiles")]
        if let Some(sensitivity) = &self.sensitivity {
            return MapRowWeights::Sensitivity(&sensitivity.haar[scale][channel]);
        }
        MapRowWeights::Legacy(self.haar_ch[scale][channel])
    }

    fn from_options(options: DiffmapOptions) -> Self {
        let ch_rgb = match options.weighting {
            DiffmapWeighting::Trained => [0.10_f32, 0.80, 0.10],
            DiffmapWeighting::Balanced => [0.15_f32, 0.70, 0.15],
            DiffmapWeighting::Custom(w) => {
                let sum = w[0].max(0.0) + w[1].max(0.0) + w[2].max(0.0);
                if sum > 0.0 {
                    [
                        w[0].max(0.0) / sum,
                        w[1].max(0.0) / sum,
                        w[2].max(0.0) / sum,
                    ]
                } else {
                    [1.0 / 3.0; 3]
                }
            }
            #[allow(unreachable_patterns)]
            _ => [0.15_f32, 0.70, 0.15],
        };
        let scale_blend = match options.weighting {
            DiffmapWeighting::Trained => [0.12_f32, 0.28, 0.32, 0.28],
            #[allow(unreachable_patterns)]
            DiffmapWeighting::Balanced | DiffmapWeighting::Custom(_) | _ => [0.25_f32; 4],
        };
        let n_groups =
            1 + usize::from(options.include_edge_mse) * 2 + usize::from(options.include_hf);
        let per_group = 1.0 / n_groups as f32;
        let mk = |cw: f32| {
            [
                cw * per_group,
                if options.include_edge_mse {
                    cw * per_group
                } else {
                    0.0
                },
                if options.include_edge_mse {
                    cw * per_group
                } else {
                    0.0
                },
                if options.include_hf {
                    cw * per_group
                } else {
                    0.0
                },
            ]
        };
        let mut per_scale = [[[0.0_f32; 4]; 3]; 4];
        for (s, row) in per_scale.iter_mut().enumerate() {
            if s <= 1 {
                row[1] = mk(ch_rgb[1]);
            } else {
                for (dst, &cw) in row.iter_mut().zip(&ch_rgb) {
                    *dst = mk(cw);
                }
            }
        }
        let haar_ch = [
            [
                ch_rgb[0] * (scale_blend[0] / scale_blend[1].max(1e-6)),
                ch_rgb[2] * (scale_blend[0] / scale_blend[1].max(1e-6)),
            ],
            [
                ch_rgb[0] * (scale_blend[1] / scale_blend[2].max(1e-6)),
                ch_rgb[2] * (scale_blend[1] / scale_blend[2].max(1e-6)),
            ],
        ];
        Self {
            per_scale,
            haar_ch,
            scale_blend,
            #[cfg(feature = "custom-profiles")]
            sensitivity: None,
        }
    }
}

fn run_warm_walk<K: Moments2Kernels, D: ImageSource + Sync>(
    math: K,
    warm: &WarmRefMoments2,
    dst: RowFeed<'_, D>,
    scratch: &mut WarmBScratch,
    parallel: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
    let g = warm.geometry;
    let total = run_warm_totals(math, warm, dst, scratch, parallel, stop)?;
    let inv_n = 1.0 / (g[0].width * g[0].height) as f64;
    let mean_offset =
        core::array::from_fn(|c| (warm.ref_xyb_sums[c] - total.dst_xyb_sum[c]) * inv_n);
    Ok((
        pack_288_warm(&total, &g, &warm.scale_fragility),
        mean_offset,
    ))
}

fn run_warm_totals<K: Moments2Kernels, D: ImageSource + Sync>(
    math: K,
    warm: &WarmRefMoments2,
    dst: RowFeed<'_, D>,
    scratch: &mut WarmBScratch,
    parallel: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<StripAcc, ZensimError> {
    let g = warm.geometry;
    let ranges = strip_ranges(g[0].width, g[0].height);
    let strip_slots = if cfg!(feature = "threads") && parallel {
        ranges.len()
    } else {
        1
    };
    scratch.ensure_strips(&g, strip_slots);
    let dummy_cfg = WarmDiffmapWeights::default();

    #[cfg(feature = "threads")]
    let strip_results: Result<Vec<StripAcc>, ZensimError> = if parallel && ranges.len() > 1 {
        scratch.strips[..ranges.len()]
            .par_iter_mut()
            .zip(ranges.into_par_iter())
            .map(|(strip, r)| {
                let mut empty: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
                strip.scan::<K, D, false>(math, warm, dst, r, stop, &mut empty, &dummy_cfg)
            })
            .collect()
    } else {
        let s0 = &mut scratch.strips[0];
        ranges
            .into_iter()
            .map(|r| {
                let mut empty: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
                s0.scan::<K, D, false>(math, warm, dst, r, stop, &mut empty, &dummy_cfg)
            })
            .collect()
    };
    #[cfg(not(feature = "threads"))]
    let strip_results: Result<Vec<StripAcc>, ZensimError> = {
        let _ = parallel;
        let s0 = &mut scratch.strips[0];
        ranges
            .into_iter()
            .map(|r| {
                let mut empty: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
                s0.scan::<K, D, false>(math, warm, dst, r, stop, &mut empty, &dummy_cfg)
            })
            .collect()
    };

    let mut total = StripAcc::default();
    for s in &strip_results? {
        total.merge(s);
    }
    Ok(total)
}

fn apply_b_contrast_masking(diffmap: &mut [f32], ref_y: &CachedYScale, strength: f32) {
    let width = ref_y.geometry.width;
    let height = ref_y.geometry.height;
    let r = RADIUS;
    let iw = width + 1;
    let ih = height + 1;
    let mut int_sum = vec![0.0_f64; iw * ih];
    let mut int_sq = vec![0.0_f64; iw * ih];

    for y in 0..height {
        let y_row = &ref_y.pixel_row(y)[RADIUS..RADIUS + width];
        let mut row_sum = 0.0_f64;
        let mut row_sq = 0.0_f64;
        for (x, &yv) in y_row.iter().enumerate() {
            let v = f64::from(yv);
            row_sum += v;
            row_sq += v * v;
            let idx = (y + 1) * iw + (x + 1);
            int_sum[idx] = row_sum + int_sum[idx - iw];
            int_sq[idx] = row_sq + int_sq[idx - iw];
        }
    }

    for dy in 0..height {
        let y0 = dy.saturating_sub(r);
        let y1 = (dy + r + 1).min(height);
        let yh = y1 - y0;
        let row = &mut diffmap[dy * width..(dy + 1) * width];
        for (dx, dm_val) in row.iter_mut().enumerate() {
            let x0 = dx.saturating_sub(r);
            let x1 = (dx + r + 1).min(width);
            let tl = y0 * iw + x0;
            let tr = y0 * iw + x1;
            let bl = y1 * iw + x0;
            let br = y1 * iw + x1;
            let sum = int_sum[br] - int_sum[tr] - int_sum[bl] + int_sum[tl];
            let sq = int_sq[br] - int_sq[tr] - int_sq[bl] + int_sq[tl];
            let count = (yh * (x1 - x0)) as f64;
            let mean = sum / count;
            let variance = (sq / count - mean * mean).max(0.0) as f32;
            *dm_val /= 1.0 + strength * variance;
        }
    }
}

/// Blend a scale in fixed-width cells, with partial cells at the image edges.
fn blend_warm_diffmap_scale<const FACTOR: usize>(
    src: &[f32],
    src_w: usize,
    dst: &mut [f32],
    dst_w: usize,
    weight: f32,
) {
    if weight <= 0.0 {
        return;
    }
    debug_assert_eq!(src_w, dst_w.div_ceil(FACTOR));
    debug_assert_eq!(src.len() / src_w, (dst.len() / dst_w).div_ceil(FACTOR));
    for (src_row, dst_rows) in src.chunks_exact(src_w).zip(dst.chunks_mut(FACTOR * dst_w)) {
        for dst_row in dst_rows.chunks_exact_mut(dst_w) {
            let (cells, tail) = dst_row.as_chunks_mut::<FACTOR>();
            for (cell, &src_value) in cells.iter_mut().zip(src_row) {
                let value = src_value * weight;
                for pixel in cell {
                    *pixel += value;
                }
            }
            if !tail.is_empty() {
                let value = src_row[cells.len()] * weight;
                for pixel in tail {
                    *pixel += value;
                }
            }
        }
    }
}

#[test]
fn warm_diffmap_scale_blend_preserves_clipped_footprints() {
    fn check<const FACTOR: usize>() {
        let (w, h) = (19_usize, 11_usize);
        let src_w = w.div_ceil(FACTOR);
        let src_h = h.div_ceil(FACTOR);
        let src: Vec<f32> = (0..src_w * src_h).map(|i| i as f32 - 37.0).collect();
        let mut dst: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.01).collect();
        let before = dst.clone();
        let weight = 0.28;
        blend_warm_diffmap_scale::<FACTOR>(&src, src_w, &mut dst, w, weight);
        for (i, (actual, before)) in dst.into_iter().zip(before).enumerate() {
            let cell = (i / w / FACTOR) * src_w + (i % w / FACTOR);
            assert_eq!(actual.to_bits(), (before + src[cell] * weight).to_bits());
        }
    }

    check::<1>();
    check::<2>();
    check::<4>();
    check::<8>();
}

type DiffmapWalkOut = Result<(Vec<f64>, [f64; 3], Vec<f32>), ZensimError>;

fn process_warm_diffmap_strip<K: Moments2Kernels, D: ImageSource + Sync>(
    math: K,
    warm: &WarmRefMoments2,
    dst: RowFeed<'_, D>,
    r: Range<usize>,
    dm_cfg: &WarmDiffmapWeights,
    options: DiffmapOptions,
    strip: &mut WarmCompareStrip,
    local_dm: &mut [Vec<f32>; 4],
    fused_strip: &mut [f32],
    stop: Option<&dyn enough::Stop>,
) -> Result<StripAcc, ZensimError> {
    let g = warm.geometry;
    let w0 = g[0].width;
    let sh0 = r.len();
    let out_s1 = (r.start >> 1)..r.end.div_ceil(2);
    let out_s2 = (r.start >> 2)..r.end.div_ceil(4);
    let out_s3 = (r.start >> 3)..r.end.div_ceil(8);
    let lens = [
        sh0 * g[0].width,
        out_s1.len() * g[1].width,
        out_s2.len() * g[2].width,
        out_s3.len() * g[3].width,
    ];
    for (buf, &need) in local_dm.iter_mut().zip(&lens) {
        if buf.len() < need {
            buf.resize(need, 0.0);
        } else {
            buf[..need].fill(0.0);
        }
    }
    let [p0, p1, p2, p3] = local_dm;
    let mut slices: [&mut [f32]; 4] = [
        &mut p0[..lens[0]],
        &mut p1[..lens[1]],
        &mut p2[..lens[2]],
        &mut p3[..lens[3]],
    ];
    let acc = strip.scan::<K, D, true>(math, warm, dst, r, stop, &mut slices, dm_cfg)?;

    #[cfg(feature = "custom-profiles")]
    if dm_cfg.sensitivity.is_some() {
        for s in 0..4 {
            sensitivity::distribute_cells(
                &local_dm[s][..lens[s]],
                g[s].width,
                fused_strip,
                w0,
                sh0,
                1 << s,
            );
        }
        return Ok(acc);
    }

    let [blend0, blend1, blend2, blend3] = dm_cfg.scale_blend;
    blend_warm_diffmap_scale::<1>(&local_dm[0][..lens[0]], w0, fused_strip, w0, blend0);
    blend_warm_diffmap_scale::<2>(&local_dm[1][..lens[1]], g[1].width, fused_strip, w0, blend1);
    blend_warm_diffmap_scale::<4>(&local_dm[2][..lens[2]], g[2].width, fused_strip, w0, blend2);
    blend_warm_diffmap_scale::<8>(&local_dm[3][..lens[3]], g[3].width, fused_strip, w0, blend3);
    if options.masking_strength.is_none() {
        if options.sqrt {
            for v in &mut *fused_strip {
                let s = v.max(0.0).sqrt();
                *v = if s.is_finite() { s } else { 0.0 };
            }
        } else {
            for v in &mut *fused_strip {
                if !v.is_finite() || *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
    Ok(acc)
}

fn run_warm_diffmap_walk<K: Moments2Kernels, D: ImageSource + Sync>(
    math: K,
    warm: &WarmRefMoments2,
    dst: RowFeed<'_, D>,
    options: DiffmapOptions,
    parallel: bool,
    stop: Option<&dyn enough::Stop>,
) -> DiffmapWalkOut {
    let g = warm.geometry;
    let (w0, h0) = (g[0].width, g[0].height);
    let ranges = strip_ranges(w0, h0);
    let dm_cfg = WarmDiffmapWeights::from_options(options);
    #[cfg(feature = "custom-profiles")]
    let dm_cfg = if matches!(
        options.weighting,
        DiffmapWeighting::BScoreSensitivity | DiffmapWeighting::BLinearLossSensitivity(_)
    ) {
        if options.masking_strength.is_some()
            || options.sqrt
            || options.guided_coarse_redistribution
        {
            return Err(ZensimError::ModelForwardFailed {
                reason: "profile B score sensitivity requires a raw signed map",
            });
        }
        let mut scratch = WarmBScratch::default();
        let total = run_warm_totals(math, warm, dst, &mut scratch, parallel, stop)?;
        let pool = match options.weighting {
            DiffmapWeighting::BScoreSensitivity => {
                sensitivity::PoolSensitivity::for_candidate(&total, warm)?
            }
            DiffmapWeighting::BLinearLossSensitivity(weights) => {
                sensitivity::PoolSensitivity::from_loss_gradient(
                    &total,
                    warm,
                    weights.map(f64::from),
                )?
            }
            _ => unreachable!(),
        };
        WarmDiffmapWeights {
            sensitivity: Some(pool),
            ..dm_cfg
        }
    } else {
        dm_cfg
    };

    let mut fused = vec![0.0_f32; w0 * h0];
    let mut total = StripAcc::default();

    #[cfg(feature = "threads")]
    if parallel && ranges.len() > 1 {
        let step = ranges[0].len();
        let accs: Result<Vec<StripAcc>, ZensimError> = ranges
            .into_par_iter()
            .zip(fused.par_chunks_mut(step * w0))
            .map_init(
                || {
                    (
                        WarmCompareStrip::new(&g),
                        core::array::from_fn(|_| Vec::new()),
                    )
                },
                |(strip, local_dm), (r, fused_strip)| {
                    process_warm_diffmap_strip(
                        math,
                        warm,
                        dst,
                        r,
                        &dm_cfg,
                        options,
                        strip,
                        local_dm,
                        fused_strip,
                        stop,
                    )
                },
            )
            .collect();
        for a in &accs? {
            total.merge(a);
        }
    } else {
        let mut strip = WarmCompareStrip::new(&g);
        let mut local_dm: [Vec<f32>; 4] = core::array::from_fn(|_| Vec::new());
        for r in ranges {
            let start_px = r.start * w0;
            let end_px = r.end * w0;
            let acc = process_warm_diffmap_strip(
                math,
                warm,
                dst,
                r,
                &dm_cfg,
                options,
                &mut strip,
                &mut local_dm,
                &mut fused[start_px..end_px],
                stop,
            )?;
            total.merge(&acc);
        }
    }

    #[cfg(not(feature = "threads"))]
    {
        let _ = parallel;
        let mut strip = WarmCompareStrip::new(&g);
        let mut local_dm: [Vec<f32>; 4] = core::array::from_fn(|_| Vec::new());
        for r in ranges {
            let start_px = r.start * w0;
            let end_px = r.end * w0;
            let acc = process_warm_diffmap_strip(
                math,
                warm,
                dst,
                r,
                &dm_cfg,
                options,
                &mut strip,
                &mut local_dm,
                &mut fused[start_px..end_px],
                stop,
            )?;
            total.merge(&acc);
        }
    }

    if let Some(strength) = options.masking_strength {
        apply_b_contrast_masking(&mut fused, &warm.y_scales[0], strength);
        if options.sqrt {
            for v in &mut fused {
                *v = v.max(0.0).sqrt();
            }
        }
        for v in &mut fused {
            if !v.is_finite() || *v < 0.0 {
                *v = 0.0;
            }
        }
    }

    let inv_n = 1.0 / (w0 * h0) as f64;
    let mean_offset =
        core::array::from_fn(|c| (warm.ref_xyb_sums[c] - total.dst_xyb_sum[c]) * inv_n);
    Ok((
        pack_288_warm(&total, &g, &warm.scale_fragility),
        mean_offset,
        fused,
    ))
}

// ---------------------------------------------------------------------------
// Public-within-crate `ZensimProfile::B` entry points
// ---------------------------------------------------------------------------

fn finish_b_result(
    features: Vec<f64>,
    mean_offset: [f64; 3],
    width: usize,
    height: usize,
    force_identical: bool,
) -> Result<ZensimResult, ZensimError> {
    let all_zero = force_identical || features.iter().all(|&v| v == 0.0);
    let mut result = ZensimResult::new(100.0, 0.0, features, ZensimProfile::B, mean_offset);
    if all_zero {
        return Ok(result.mark_identical());
    }
    apply_mlp_scoring_with_codec(
        &mut result,
        ZensimProfile::B.params(),
        width as u32,
        height as u32,
        None,
    )?;
    Ok(result.with_profile(ZensimProfile::B))
}

pub(crate) fn compute_b(
    z: &Zensim,
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    parallel: bool,
) -> Result<ZensimResult, ZensimError> {
    crate::metric::validate_pair(source, distorted)?;
    crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())?;
    z.check_stop()?;
    if images_byte_identical(source, distorted) {
        return finish_b_result(
            vec![0.0; 288],
            [0.0; 3],
            source.width(),
            source.height(),
            true,
        );
    }
    struct ColdCall<'a, S: ImageSource, D: ImageSource> {
        src: RowFeed<'a, S>,
        dst: RowFeed<'a, D>,
        parallel: bool,
        stop: Option<&'a dyn enough::Stop>,
    }
    impl<S: ImageSource + Sync, D: ImageSource + Sync>
        KernelCall<Result<(Vec<f64>, [f64; 3]), ZensimError>> for ColdCall<'_, S, D>
    {
        fn call<K: Moments2Kernels>(
            &mut self,
            math: K,
        ) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
            run_cold_walk(math, self.src, self.dst, self.parallel, self.stop)
        }
    }
    let call = ColdCall {
        src: RowFeed::Sdr(source),
        dst: RowFeed::Sdr(distorted),
        parallel,
        stop: z.stop_ref(),
    };
    let (features, mean_offset) = dispatch_with_kernels(call)?;
    z.check_stop()?;
    finish_b_result(
        features,
        mean_offset,
        source.width(),
        source.height(),
        false,
    )
}

pub(crate) fn compute_b_hdr(
    z: &Zensim,
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    encoding: HdrEncoding,
    parallel: bool,
) -> Result<ZensimResult, ZensimError> {
    crate::feature_v2::validate_hdr_pair(
        source,
        distorted,
        encoding,
        HdrFrontEnd::CubeRoot {
            unit_nits: HDR_SDR_WHITE_NITS,
        },
        z.max_pixels(),
    )?;
    z.check_stop()?;
    if images_byte_identical(source, distorted) {
        return finish_b_result(
            vec![0.0; 288],
            [0.0; 3],
            source.width(),
            source.height(),
            true,
        );
    }
    let inv_unit_nits = 1.0_f32 / HDR_SDR_WHITE_NITS;
    struct HdrCall<'a, S: ImageSource, D: ImageSource> {
        src: RowFeed<'a, S>,
        dst: RowFeed<'a, D>,
        parallel: bool,
        stop: Option<&'a dyn enough::Stop>,
    }
    impl<S: ImageSource + Sync, D: ImageSource + Sync>
        KernelCall<Result<(Vec<f64>, [f64; 3]), ZensimError>> for HdrCall<'_, S, D>
    {
        fn call<K: Moments2Kernels>(
            &mut self,
            math: K,
        ) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
            run_cold_walk(math, self.src, self.dst, self.parallel, self.stop)
        }
    }
    let call = HdrCall {
        src: RowFeed::Hdr {
            src: source,
            encoding,
            inv_unit_nits,
        },
        dst: RowFeed::Hdr {
            src: distorted,
            encoding,
            inv_unit_nits,
        },
        parallel,
        stop: z.stop_ref(),
    };
    let (features, mean_offset) = dispatch_with_kernels(call)?;
    z.check_stop()?;
    finish_b_result(
        features,
        mean_offset,
        source.width(),
        source.height(),
        false,
    )
}

pub(crate) fn precompute_b_reference(source: &impl ImageSource) -> WarmRefMoments2 {
    struct PrepCall<'a, S: ImageSource> {
        src: RowFeed<'a, S>,
    }
    impl<S: ImageSource> KernelCall<WarmRefMoments2> for PrepCall<'_, S> {
        fn call<K: Moments2Kernels>(&mut self, math: K) -> WarmRefMoments2 {
            prepare_warm_impl(math, self.src)
        }
    }
    let call = PrepCall {
        src: RowFeed::Sdr(source),
    };
    dispatch_with_kernels(call)
}

#[derive(Clone, Copy)]
struct DummySource;
impl ImageSource for DummySource {
    fn width(&self) -> usize {
        0
    }
    fn height(&self) -> usize {
        0
    }
    fn pixel_format(&self) -> PixelFormat {
        PixelFormat::Srgb8Rgb
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }
    fn row_bytes(&self, _: usize) -> &[u8] {
        &[]
    }
}

pub(crate) fn precompute_b_reference_linear_planar(
    planes: [&[f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
) -> WarmRefMoments2 {
    struct PrepPlanarCall<'a> {
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
    }
    impl KernelCall<WarmRefMoments2> for PrepPlanarCall<'_> {
        fn call<K: Moments2Kernels>(&mut self, math: K) -> WarmRefMoments2 {
            let feed: RowFeed<'_, DummySource> = RowFeed::LinearPlanar {
                planes: self.planes,
                width: self.width,
                height: self.height,
                stride: self.stride,
            };
            prepare_warm_impl(math, feed)
        }
    }
    let call = PrepPlanarCall {
        planes,
        width,
        height,
        stride,
    };
    dispatch_with_kernels(call)
}

pub(crate) fn compute_b_with_ref_into(
    z: &Zensim,
    warm: &WarmRefMoments2,
    distorted: &impl ImageSource,
    scratch: &mut WarmBScratch,
    parallel: bool,
) -> Result<ZensimResult, ZensimError> {
    z.check_stop()?;
    struct WarmCall<'a, D: ImageSource> {
        warm: &'a WarmRefMoments2,
        dst: RowFeed<'a, D>,
        scratch: &'a mut WarmBScratch,
        parallel: bool,
        stop: Option<&'a dyn enough::Stop>,
    }
    impl<D: ImageSource + Sync> KernelCall<Result<(Vec<f64>, [f64; 3]), ZensimError>>
        for WarmCall<'_, D>
    {
        fn call<K: Moments2Kernels>(
            &mut self,
            math: K,
        ) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
            run_warm_walk(
                math,
                self.warm,
                self.dst,
                self.scratch,
                self.parallel,
                self.stop,
            )
        }
    }
    let call = WarmCall {
        warm,
        dst: RowFeed::Sdr(distorted),
        scratch,
        parallel,
        stop: z.stop_ref(),
    };
    let (features, mean_offset) = dispatch_with_kernels(call)?;
    z.check_stop()?;
    finish_b_result(
        features,
        mean_offset,
        distorted.width(),
        distorted.height(),
        false,
    )
}

pub(crate) fn compute_b_with_ref_and_diffmap(
    z: &Zensim,
    warm: &WarmRefMoments2,
    distorted: &impl ImageSource,
    options: DiffmapOptions,
    parallel: bool,
) -> Result<DiffmapResult, ZensimError> {
    z.check_stop()?;
    struct DmCall<'a, D: ImageSource> {
        warm: &'a WarmRefMoments2,
        dst: RowFeed<'a, D>,
        options: DiffmapOptions,
        parallel: bool,
        stop: Option<&'a dyn enough::Stop>,
    }
    impl<D: ImageSource + Sync> KernelCall<DiffmapWalkOut> for DmCall<'_, D> {
        fn call<K: Moments2Kernels>(&mut self, math: K) -> DiffmapWalkOut {
            run_warm_diffmap_walk(
                math,
                self.warm,
                self.dst,
                self.options,
                self.parallel,
                self.stop,
            )
        }
    }
    let call = DmCall {
        warm,
        dst: RowFeed::Sdr(distorted),
        options,
        parallel,
        stop: z.stop_ref(),
    };
    let (features, mean_offset, diffmap) = dispatch_with_kernels(call)?;
    z.check_stop()?;
    let width = distorted.width();
    let height = distorted.height();
    let result = finish_b_result(features, mean_offset, width, height, false)?;
    Ok(DiffmapResult::from_parts_internal(
        result, diffmap, width, height,
    ))
}

pub(crate) fn compute_b_with_ref_and_diffmap_linear_planar(
    z: &Zensim,
    warm: &WarmRefMoments2,
    planes: [&[f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
    options: DiffmapOptions,
    parallel: bool,
) -> Result<DiffmapResult, ZensimError> {
    z.check_stop()?;
    struct DmPlanarCall<'a> {
        warm: &'a WarmRefMoments2,
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
        options: DiffmapOptions,
        parallel: bool,
        stop: Option<&'a dyn enough::Stop>,
    }
    impl KernelCall<DiffmapWalkOut> for DmPlanarCall<'_> {
        fn call<K: Moments2Kernels>(&mut self, math: K) -> DiffmapWalkOut {
            let feed: RowFeed<'_, DummySource> = RowFeed::LinearPlanar {
                planes: self.planes,
                width: self.width,
                height: self.height,
                stride: self.stride,
            };
            run_warm_diffmap_walk(
                math,
                self.warm,
                feed,
                self.options,
                self.parallel,
                self.stop,
            )
        }
    }
    let call = DmPlanarCall {
        warm,
        planes,
        width,
        height,
        stride,
        options,
        parallel,
        stop: z.stop_ref(),
    };
    let (features, mean_offset, diffmap) = dispatch_with_kernels(call)?;
    z.check_stop()?;
    let result = finish_b_result(features, mean_offset, width, height, false)?;
    Ok(DiffmapResult::from_parts_internal(
        result, diffmap, width, height,
    ))
}

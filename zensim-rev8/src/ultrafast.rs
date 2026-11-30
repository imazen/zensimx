//! `UltraFast` Pareto kernel family (`Variant::UltraFast2MomS4`, `Variant::FastRefHaarS01`,
//! `Variant::UltraFastRefUnifiedS4`, `Variant::UltraFastHaarChromaS4`) and `WarmUltraFastRef`
//! (`1-Ref → N-Dist` precomputed reference pyramid, `0-ULP` bit-exact vs `UltraFastRefUnifiedS4`).
//!
//! All variants keep cross-channel luma-masked `scale 0` `2×2` Haar `(HV, D)` chroma (`k_y = 2.0`),
//! eliminating the `scale 0` chroma blind spot (`16/16` `2×2` Nyquist chroma, `4:2:2 > 4:2:0`) while
//! sweeping `11×11` moment blur work down from `5.95` planes/px (`FastRefUnifiedS4`) to:
//! - `U1` (`UltraFast2MomS4`, `324` inputs): `3.97` planes/px (`−33.3%`, `0` `sqrt`, `[ac, bc]` moments)
//! - `U2` (`FastRefHaarS01`, `288` inputs): `4.45` planes/px (`−25.2%`, Haar chroma on `s0` & `s1`)
//! - `U3` (`UltraFastRefUnifiedS4`, `288` inputs): `2.97` planes/px (`−50.1%`, `0` `sqrt`, `[ac, bc]` + Haar `s0..1`, `WarmUltraFastRef` `1.48` `bc` planes/px)
//! - `U4` (`UltraFastHaarChromaS4`, `204` inputs): `2.66` planes/px (`−55.4%`, `0` `sqrt`, `0` `11×11` chroma blurs; `Y`-only `[ac, bc]` `s0..3` + Haar chroma `s0..2` + `s3` `X, B` DC/MAE/PJND)

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

#[cfg(feature = "threads")]
use rayon::prelude::*;

use super::kernels::{UltraKernels, channel_center};
use super::rev9::{Rev9JndScorer, Rev9Result};
use super::stream::{
    C_FRAG, FastMoments, Geometry, MAX_LANES, PARALLEL_PIXELS, PixelStencil, RADIUS, RING,
    RowTotals, StripTotals, TAPS, UltraMoments, mirror_plane, planes, y_tap,
};
use super::warm::{PixelInput, RowConvertScratch, load_input_row};
use super::{
    BakedRev8Scorer, DEFAULT_HAAR_LUMA_MASK_K, Fx2Extraction, HAAR_START, IntensityTarget,
    REF_START, Result, RgbRows,
};

type PixelRow = [Vec<f32>; 6];

fn finalize_moment_group(group: &mut RowTotals, shape: Geometry, need_frag: bool) -> f64 {
    let n_f = (shape.width * shape.height) as f64;
    let inv_n = 1.0 / n_f;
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
    if need_frag {
        let mean_g = group.grad_sum * inv_n;
        C_FRAG / (mean_g + C_FRAG)
    } else {
        0.0
    }
}

fn finalize_moment_group_sym(group: &mut RowTotals, shape: Geometry, need_frag: bool) -> f64 {
    let n_f = (shape.width * shape.height) as f64;
    let inv_n = 1.0 / n_f;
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
    let var_a = aux[10] * inv_n;
    let var_b = aux[11] * inv_n;
    let mad_a = aux[12] * inv_n;
    let mad_b = aux[13] * inv_n;
    group.features[REF_START + 14] = (var_a - var_b).abs() / (0.5 * (var_a + var_b) + 1e-5);
    group.features[REF_START + 15] = (mad_a - mad_b).abs() / (0.5 * (mad_a + mad_b) + 1e-4);
    if need_frag {
        let mean_g = group.grad_sum * inv_n;
        C_FRAG / (mean_g + C_FRAG)
    } else {
        0.0
    }
}

fn finalize_haar_group(group: &mut RowTotals, child_shape: Geometry, need_frag: bool) -> f64 {
    let n_cells = (child_shape.width * child_shape.height) as f64;
    let inv_cells = 1.0 / n_cells;
    group.features[HAAR_START] *= inv_cells;
    group.features[HAAR_START + 1] *= inv_cells;
    let ha = &group.haar_aux;
    group.features[HAAR_START + 2] = libm::sqrt((ha[0] * inv_cells).max(0.0));
    group.features[HAAR_START + 3] = libm::sqrt((ha[1] * inv_cells).max(0.0));
    group.features[HAAR_START + 4] = libm::sqrt(libm::sqrt((ha[2] * inv_cells).max(0.0)));
    group.features[HAAR_START + 5] = libm::sqrt(libm::sqrt((ha[3] * inv_cells).max(0.0)));
    if need_frag {
        let mean_g = group.grad_sum * inv_cells;
        C_FRAG / (mean_g + C_FRAG)
    } else {
        0.0
    }
}

fn finalize_s3_dc_group(group: &mut RowTotals, shape: Geometry, need_frag: bool) -> f64 {
    let inv_n = 1.0 / (shape.width * shape.height) as f64;
    group.features[0] *= inv_n;
    group.features[7] *= inv_n;
    group.features[REF_START + 16] *= inv_n;
    if need_frag {
        let mean_g = group.grad_sum * inv_n;
        C_FRAG / (mean_g + C_FRAG)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Reusable level primitives (`Y`-only 11-row ring + 2-row `pair_pixels`, and `XYB` 11-row ring)
// ---------------------------------------------------------------------------

struct YPairLevel2M {
    geometry: Geometry,
    padded: usize,
    y_pixels: Vec<[Vec<f32>; 2]>,
    pair_pixels: [PixelRow; 2],
    y_blurred: Vec<UltraMoments>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl YPairLevel2M {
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

    fn load_base<K: UltraKernels, const NITS500: bool>(
        &mut self,
        math: K,
        y: usize,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
    ) {
        let row = &mut self.pair_pixels[y & 1];
        let (a_ch, b_ch) = row.split_at_mut(3);
        math.color::<NITS500>(a.row(y), a_ch);
        math.color::<NITS500>(b.row(y), b_ch);
    }

    fn push_y_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        y_total: &mut RowTotals,
    ) {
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
            math.horizontal_ultra(
                &dst[0],
                &dst[1],
                channel_center(1),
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
            math.vertical_and_terms_ultra::<NEED_FRAG>(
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

    fn downsample_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &self,
        math: K,
        y_child: usize,
        k_y: f32,
        emit_haar: bool,
        out_planes: &mut PixelRow,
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
                math.downsample_haar_chroma_row::<NEED_FRAG, true>(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[top][c + 3][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c + 3][RADIUS..RADIUS + parent_width],
                    ref_y_top,
                    ref_y_bot,
                    k_y,
                    &mut out_ref[c][RADIUS..RADIUS + child_width],
                    &mut out_dst[c][RADIUS..RADIUS + child_width],
                    &mut parent_totals[c],
                );
            }
        } else {
            for (c, plane) in out_planes.iter_mut().enumerate() {
                math.downsample_row(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &mut plane[RADIUS..RADIUS + child_width],
                );
            }
        }
    }

    fn load_base_input<K: UltraKernels, const NITS500: bool>(
        &mut self,
        math: K,
        y: usize,
        a: PixelInput<'_>,
        b: PixelInput<'_>,
        scratch: &mut RowConvertScratch,
    ) {
        let row = &mut self.pair_pixels[y & 1];
        let (a_ch, b_ch) = row.split_at_mut(3);
        let a_arr: &mut [Vec<f32>; 3] = a_ch.try_into().unwrap();
        load_input_row::<K, NITS500>(math, a, y, scratch, a_arr);
        let b_arr: &mut [Vec<f32>; 3] = b_ch.try_into().unwrap();
        load_input_row::<K, NITS500>(math, b, y, scratch, b_arr);
    }

    fn push_y_sym_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        y_total: &mut RowTotals,
    ) {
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
            math.horizontal_ultra(
                &dst[0],
                &dst[1],
                channel_center(1),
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
            math.vertical_and_terms_moments2_sym::<NEED_FRAG>(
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

    fn downsample_sym_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &self,
        math: K,
        y_child: usize,
        k_y: f32,
        emit_haar: bool,
        out_planes: &mut PixelRow,
        child_width: usize,
        parent_totals: &mut [RowTotals; 3],
    ) {
        let parent_width = self.geometry.width;
        let top = (2 * y_child) & 1;
        let bottom = (2 * y_child + 1).min(self.geometry.height - 1) & 1;
        if emit_haar {
            let (out_a, out_b) = out_planes.split_at_mut(3);
            let a_y_top = &self.pair_pixels[top][1][RADIUS..RADIUS + parent_width];
            let a_y_bot = &self.pair_pixels[bottom][1][RADIUS..RADIUS + parent_width];
            let b_y_top = &self.pair_pixels[top][4][RADIUS..RADIUS + parent_width];
            let b_y_bot = &self.pair_pixels[bottom][4][RADIUS..RADIUS + parent_width];
            math.downsample_row(
                a_y_top,
                a_y_bot,
                &mut out_a[1][RADIUS..RADIUS + child_width],
            );
            math.downsample_row(
                b_y_top,
                b_y_bot,
                &mut out_b[1][RADIUS..RADIUS + child_width],
            );
            for c in [0usize, 2usize] {
                math.downsample_haar_chroma_sym_row::<NEED_FRAG>(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[top][c + 3][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c + 3][RADIUS..RADIUS + parent_width],
                    a_y_top,
                    a_y_bot,
                    b_y_top,
                    b_y_bot,
                    k_y,
                    &mut out_a[c][RADIUS..RADIUS + child_width],
                    &mut out_b[c][RADIUS..RADIUS + child_width],
                    &mut parent_totals[c],
                );
            }
        } else {
            for (c, plane) in out_planes.iter_mut().enumerate() {
                math.downsample_row(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &mut plane[RADIUS..RADIUS + child_width],
                );
            }
        }
    }
}

struct YPairLevel3M {
    geometry: Geometry,
    padded: usize,
    y_pixels: Vec<[Vec<f32>; 2]>,
    pair_pixels: [PixelRow; 2],
    y_blurred: Vec<FastMoments>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl YPairLevel3M {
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

    fn load_base<K: UltraKernels, const NITS500: bool>(
        &mut self,
        math: K,
        y: usize,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
    ) {
        let row = &mut self.pair_pixels[y & 1];
        let (a_ch, b_ch) = row.split_at_mut(3);
        math.color::<NITS500>(a.row(y), a_ch);
        math.color::<NITS500>(b.row(y), b_ch);
    }

    fn push_y_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        y_total: &mut RowTotals,
    ) {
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
            math.horizontal_fast(
                &dst[0],
                &dst[1],
                channel_center(1),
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
            math.vertical_and_terms_fast::<NEED_FRAG>(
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

    fn downsample_from_pair<K: UltraKernels, const NEED_FRAG: bool>(
        &self,
        math: K,
        y_child: usize,
        k_y: f32,
        emit_haar: bool,
        out_planes: &mut PixelRow,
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
                math.downsample_haar_chroma_row::<NEED_FRAG, true>(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[top][c + 3][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c + 3][RADIUS..RADIUS + parent_width],
                    ref_y_top,
                    ref_y_bot,
                    k_y,
                    &mut out_ref[c][RADIUS..RADIUS + child_width],
                    &mut out_dst[c][RADIUS..RADIUS + child_width],
                    &mut parent_totals[c],
                );
            }
        } else {
            for (c, plane) in out_planes.iter_mut().enumerate() {
                math.downsample_row(
                    &self.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                    &self.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                    &mut plane[RADIUS..RADIUS + child_width],
                );
            }
        }
    }
}

struct SubLevel2M {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRow>,
    blurred: Vec<[UltraMoments; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl SubLevel2M {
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

    fn downsample_from_sub<K: UltraKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let slot = y % self.pixels.len();
        let out = &mut self.pixels[slot];
        for (c, plane) in out.iter_mut().enumerate() {
            math.downsample_row(
                &parent.pixels[top][c][RADIUS..RADIUS + parent_width],
                &parent.pixels[bottom][c][RADIUS..RADIUS + parent_width],
                &mut plane[RADIUS..RADIUS + width],
            );
        }
    }

    fn push<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        totals: &mut [RowTotals; 3],
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        let row = &mut self.pixels[slot];
        for plane in &mut *row {
            mirror_plane(plane, width);
        }
        for c in 0..3 {
            math.horizontal_ultra(
                &row[c],
                &row[c + 3],
                channel_center(c),
                &mut self.blurred[slot][c],
                self.padded,
            );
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
            for (c, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_ultra::<NEED_FRAG>(
                    &taps.map(|i| &self.blurred[i][c]),
                    PixelStencil {
                        before: [&before[c], &before[c + 3]],
                        center: [&current[c], &current[c + 3]],
                        after: [&after[c], &after[c + 3]],
                        width,
                        height,
                        y: self.next_output,
                    },
                    c,
                    total,
                );
            }
            self.next_output += 1;
        }
    }

    fn push_sym<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        totals: &mut [RowTotals; 3],
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        let row = &mut self.pixels[slot];
        for plane in &mut *row {
            mirror_plane(plane, width);
        }
        for c in 0..3 {
            math.horizontal_ultra(
                &row[c],
                &row[c + 3],
                channel_center(c),
                &mut self.blurred[slot][c],
                self.padded,
            );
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
            for (c, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_moments2_sym::<NEED_FRAG>(
                    &taps.map(|i| &self.blurred[i][c]),
                    PixelStencil {
                        before: [&before[c], &before[c + 3]],
                        center: [&current[c], &current[c + 3]],
                        after: [&after[c], &after[c + 3]],
                        width,
                        height,
                        y: self.next_output,
                    },
                    c,
                    total,
                );
            }
            self.next_output += 1;
        }
    }
}

struct SubLevel3M {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRow>,
    blurred: Vec<[FastMoments; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl SubLevel3M {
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

    fn downsample_from_sub<K: UltraKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let slot = y % self.pixels.len();
        let out = &mut self.pixels[slot];
        for (c, plane) in out.iter_mut().enumerate() {
            math.downsample_row(
                &parent.pixels[top][c][RADIUS..RADIUS + parent_width],
                &parent.pixels[bottom][c][RADIUS..RADIUS + parent_width],
                &mut plane[RADIUS..RADIUS + width],
            );
        }
    }

    fn push<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        totals: &mut [RowTotals; 3],
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        let row = &mut self.pixels[slot];
        for plane in &mut *row {
            mirror_plane(plane, width);
        }
        for c in 0..3 {
            math.horizontal_fast(
                &row[c],
                &row[c + 3],
                channel_center(c),
                &mut self.blurred[slot][c],
                self.padded,
            );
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
            for (c, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_fast::<NEED_FRAG>(
                    &taps.map(|i| &self.blurred[i][c]),
                    PixelStencil {
                        before: [&before[c], &before[c + 3]],
                        center: [&current[c], &current[c + 3]],
                        after: [&after[c], &after[c + 3]],
                        width,
                        height,
                        y: self.next_output,
                    },
                    c,
                    total,
                );
            }
            self.next_output += 1;
        }
    }
}

/// Terminal `scale 3` (`1/8`-res) level for `U4` (`UltraFastHaarChromaS4`):
/// `Y`-only 2-moment `[ac, bc]` 11-row ring + zero-blur 4-row ring for `X, B` DC/MAE/PJND!
struct S3YChromaDcLevel {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRow>,
    y_blurred: Vec<UltraMoments>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl S3YChromaDcLevel {
    fn new(geometry: Geometry) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_len = padded + MAX_LANES;
        let ring = geometry.height.min(RING);
        Self {
            geometry,
            padded,
            pixels: (0..ring).map(|_| planes(pixel_len)).collect(),
            y_blurred: (0..ring).map(|_| planes(padded)).collect(),
            input: 0..0,
            output: 0..0,
            next_output: 0,
        }
    }

    fn reset(&mut self, output: Range<usize>) {
        self.input =
            output.start.saturating_sub(RADIUS)..(output.end + RADIUS).min(self.geometry.height);
        self.next_output = output.start;
        self.output = output;
    }

    fn push<K: UltraKernels, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        totals: &mut [RowTotals; 3],
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        let row = &mut self.pixels[slot];
        for plane in &mut *row {
            mirror_plane(plane, width);
        }
        math.horizontal_ultra(
            &row[1],
            &row[4],
            channel_center(1),
            &mut self.y_blurred[slot],
            self.padded,
        );
        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let center = self.next_output as isize;
            let ring = self.pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [before, current, after] =
                [-1, 0, 1].map(|delta| &self.pixels[y_tap(center + delta, height) % ring]);
            math.vertical_and_terms_ultra::<NEED_FRAG>(
                &taps.map(|i| &self.y_blurred[i]),
                PixelStencil {
                    before: [&before[1], &before[4]],
                    center: [&current[1], &current[4]],
                    after: [&after[1], &after[4]],
                    width,
                    height,
                    y: self.next_output,
                },
                1,
                &mut totals[1],
            );
            for c in [0usize, 2usize] {
                math.s3_chroma_dc_row::<NEED_FRAG>(
                    PixelStencil {
                        before: [&before[c], &before[c + 3]],
                        center: [&current[c], &current[c + 3]],
                        after: [&after[c], &after[c + 3]],
                        width,
                        height,
                        y: self.next_output,
                    },
                    c,
                    &mut totals[c],
                );
            }
            self.next_output += 1;
        }
    }
}

fn run_strips<S: Send>(
    width: usize,
    height: usize,
    parallel: bool,
    init: impl Fn() -> S + Sync,
    scan: impl Fn(&mut S, Range<usize>) -> StripTotals + Sync,
) -> StripTotals {
    let use_strips = width * height >= PARALLEL_PIXELS;
    let step = if use_strips {
        height.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        height
    };
    let ranges: Vec<Range<usize>> = (0..height)
        .step_by(step)
        .map(|start| start..(start + step).min(height))
        .collect();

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
        ranges
            .into_par_iter()
            .map_init(&init, |s, rows| scan(s, rows))
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(&mut merge);
    } else {
        let mut s = init();
        for rows in ranges {
            merge(scan(&mut s, rows));
        }
    }
    pooled
}

fn geometry_4(a: RgbRows<'_>) -> [Geometry; 4] {
    let g0 = Geometry {
        width: a.width,
        height: a.height,
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    [g0, g1, g2, g3]
}

// ---------------------------------------------------------------------------
// U1: `Variant::UltraFast2MomS4` (`324` inputs, `3.97` blurs/px, `0` `sqrt`, Haar `s0`)
// ---------------------------------------------------------------------------

struct StripU1 {
    s0: YPairLevel2M,
    subs: [SubLevel2M; 3],
}

impl StripU1 {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: YPairLevel2M::new(g[0]),
            subs: [
                SubLevel2M::new(g[1]),
                SubLevel2M::new(g[2]),
                SubLevel2M::new(g[3]),
            ],
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        k_y: f32,
        rows: Range<usize>,
    ) -> StripTotals {
        let mut child = None;
        for i in (0..3).rev() {
            let s = i + 1;
            let output = (rows.start >> s)..rows.end.div_ceil(1 << s);
            self.subs[i].reset(output, child.as_ref());
            child = Some(self.subs[i].input.clone());
        }
        self.s0.reset(rows, child.as_ref());

        let mut totals = StripTotals::default();
        for y in self.s0.input.clone() {
            self.s0.load_base::<_, NITS500>(math, y, a, b);
            self.s0
                .push_y_from_pair::<_, NEED_FRAG>(math, y, &mut totals[0][1]);
            let pair_complete = y % 2 == 1 || y == self.s0.geometry.height - 1;
            if !pair_complete || !self.subs[0].input.contains(&(y / 2)) {
                continue;
            }
            let mut row = y / 2;
            let emit_haar = self.subs[0].output.contains(&row);
            let slot1 = row % self.subs[0].pixels.len();
            let w1 = self.subs[0].geometry.width;
            self.s0.downsample_from_pair::<_, NEED_FRAG>(
                math,
                row,
                k_y,
                emit_haar,
                &mut self.subs[0].pixels[slot1],
                w1,
                &mut totals[0],
            );
            self.subs[0].push::<_, NEED_FRAG>(math, row, &mut totals[1]);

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
                child_sub.push::<_, NEED_FRAG>(math, row, &mut totals[sub_idx + 2]);
            }
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert!(self.subs.iter().all(|s| s.next_output == s.output.end));
        totals
    }
}

pub(super) fn extract_u1_2mom<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g = geometry_4(a);
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;
    let mut pooled = run_strips(
        a.width,
        a.height,
        parallel,
        || StripU1::new(&g),
        |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, k_y, rows),
    );
    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            scale_fragility[s][c] = finalize_moment_group(&mut pooled[s][c], shape, NEED_FRAG);
        }
    }
    for c in [0usize, 2usize] {
        scale_fragility[0][c] = finalize_haar_group(&mut pooled[0][c], g[1], NEED_FRAG);
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

// ---------------------------------------------------------------------------
// U2 (`FastRefHaarS01`, 3-moment) & U3 (`UltraFastRefUnifiedS4`, 2-moment): `288` inputs, Haar `s0..1`
// ---------------------------------------------------------------------------

struct StripU2 {
    s0: YPairLevel3M,
    s1: YPairLevel3M,
    s2: SubLevel3M,
    s3: SubLevel3M,
}

impl StripU2 {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: YPairLevel3M::new(g[0]),
            s1: YPairLevel3M::new(g[1]),
            s2: SubLevel3M::new(g[2]),
            s3: SubLevel3M::new(g[3]),
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        k_y: f32,
        rows: Range<usize>,
    ) -> StripTotals {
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

        let mut totals = StripTotals::default();
        for y0 in self.s0.input.clone() {
            self.s0.load_base::<_, NITS500>(math, y0, a, b);
            self.s0
                .push_y_from_pair::<_, NEED_FRAG>(math, y0, &mut totals[0][1]);
            let p0 = y0 % 2 == 1 || y0 == self.s0.geometry.height - 1;
            if !p0 || !self.s1.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let emit0 = self.s1.output.contains(&y1);
            let w1 = self.s1.geometry.width;
            self.s0.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y1,
                k_y,
                emit0,
                &mut self.s1.pair_pixels[y1 & 1],
                w1,
                &mut totals[0],
            );
            self.s1
                .push_y_from_pair::<_, NEED_FRAG>(math, y1, &mut totals[1][1]);

            let p1 = y1 % 2 == 1 || y1 == self.s1.geometry.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let emit1 = self.s2.output.contains(&y2);
            let slot2 = y2 % self.s2.pixels.len();
            let w2 = self.s2.geometry.width;
            self.s1.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y2,
                k_y,
                emit1,
                &mut self.s2.pixels[slot2],
                w2,
                &mut totals[1],
            );
            self.s2.push::<_, NEED_FRAG>(math, y2, &mut totals[2]);

            let p2 = y2 % 2 == 1 || y2 == self.s2.geometry.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            self.s3.downsample_from_sub(math, &self.s2, y3);
            self.s3.push::<_, NEED_FRAG>(math, y3, &mut totals[3]);
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert_eq!(self.s1.next_output, self.s1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        totals
    }
}

pub(super) fn extract_u2_haar_s01_3m<
    K: UltraKernels,
    const NITS500: bool,
    const NEED_FRAG: bool,
>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g = geometry_4(a);
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;
    let mut pooled = run_strips(
        a.width,
        a.height,
        parallel,
        || StripU2::new(&g),
        |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, k_y, rows),
    );
    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            scale_fragility[s][c] = finalize_moment_group(&mut pooled[s][c], shape, NEED_FRAG);
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            scale_fragility[s][c] = finalize_haar_group(&mut pooled[s][c], g[s + 1], NEED_FRAG);
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

struct StripU3 {
    s0: YPairLevel2M,
    s1: YPairLevel2M,
    s2: SubLevel2M,
    s3: SubLevel2M,
}

impl StripU3 {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: YPairLevel2M::new(g[0]),
            s1: YPairLevel2M::new(g[1]),
            s2: SubLevel2M::new(g[2]),
            s3: SubLevel2M::new(g[3]),
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        k_y: f32,
        rows: Range<usize>,
    ) -> StripTotals {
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

        let mut totals = StripTotals::default();
        for y0 in self.s0.input.clone() {
            self.s0.load_base::<_, NITS500>(math, y0, a, b);
            self.s0
                .push_y_from_pair::<_, NEED_FRAG>(math, y0, &mut totals[0][1]);
            let p0 = y0 % 2 == 1 || y0 == self.s0.geometry.height - 1;
            if !p0 || !self.s1.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let emit0 = self.s1.output.contains(&y1);
            let w1 = self.s1.geometry.width;
            self.s0.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y1,
                k_y,
                emit0,
                &mut self.s1.pair_pixels[y1 & 1],
                w1,
                &mut totals[0],
            );
            self.s1
                .push_y_from_pair::<_, NEED_FRAG>(math, y1, &mut totals[1][1]);

            let p1 = y1 % 2 == 1 || y1 == self.s1.geometry.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let emit1 = self.s2.output.contains(&y2);
            let slot2 = y2 % self.s2.pixels.len();
            let w2 = self.s2.geometry.width;
            self.s1.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y2,
                k_y,
                emit1,
                &mut self.s2.pixels[slot2],
                w2,
                &mut totals[1],
            );
            self.s2.push::<_, NEED_FRAG>(math, y2, &mut totals[2]);

            let p2 = y2 % 2 == 1 || y2 == self.s2.geometry.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            self.s3.downsample_from_sub(math, &self.s2, y3);
            self.s3.push::<_, NEED_FRAG>(math, y3, &mut totals[3]);
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert_eq!(self.s1.next_output, self.s1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        totals
    }
}

pub(super) fn extract_u3_ultra_unified<
    K: UltraKernels,
    const NITS500: bool,
    const NEED_FRAG: bool,
>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g = geometry_4(a);
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;
    let mut pooled = run_strips(
        a.width,
        a.height,
        parallel,
        || StripU3::new(&g),
        |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, k_y, rows),
    );
    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            scale_fragility[s][c] = finalize_moment_group(&mut pooled[s][c], shape, NEED_FRAG);
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            scale_fragility[s][c] = finalize_haar_group(&mut pooled[s][c], g[s + 1], NEED_FRAG);
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

// ---------------------------------------------------------------------------
// Symmetric `Moments2` (`Variant::Moments2S4`, `288` inputs, `0`-ULP swap-symmetric)
// ---------------------------------------------------------------------------

struct StripMoments2Sym {
    s0: YPairLevel2M,
    s1: YPairLevel2M,
    s2: SubLevel2M,
    s3: SubLevel2M,
    scratch: RowConvertScratch,
}

impl StripMoments2Sym {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: YPairLevel2M::new(g[0]),
            s1: YPairLevel2M::new(g[1]),
            s2: SubLevel2M::new(g[2]),
            s3: SubLevel2M::new(g[3]),
            scratch: RowConvertScratch::default(),
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: PixelInput<'_>,
        b: PixelInput<'_>,
        k_y: f32,
        rows: Range<usize>,
    ) -> StripTotals {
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

        let mut totals = StripTotals::default();
        for y0 in self.s0.input.clone() {
            self.s0
                .load_base_input::<_, NITS500>(math, y0, a, b, &mut self.scratch);
            self.s0
                .push_y_sym_from_pair::<_, NEED_FRAG>(math, y0, &mut totals[0][1]);
            let p0 = y0 % 2 == 1 || y0 == self.s0.geometry.height - 1;
            if !p0 || !self.s1.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let emit0 = self.s1.output.contains(&y1);
            let w1 = self.s1.geometry.width;
            self.s0.downsample_sym_from_pair::<_, NEED_FRAG>(
                math,
                y1,
                k_y,
                emit0,
                &mut self.s1.pair_pixels[y1 & 1],
                w1,
                &mut totals[0],
            );
            self.s1
                .push_y_sym_from_pair::<_, NEED_FRAG>(math, y1, &mut totals[1][1]);

            let p1 = y1 % 2 == 1 || y1 == self.s1.geometry.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let emit1 = self.s2.output.contains(&y2);
            let slot2 = y2 % self.s2.pixels.len();
            let w2 = self.s2.geometry.width;
            self.s1.downsample_sym_from_pair::<_, NEED_FRAG>(
                math,
                y2,
                k_y,
                emit1,
                &mut self.s2.pixels[slot2],
                w2,
                &mut totals[1],
            );
            self.s2.push_sym::<_, NEED_FRAG>(math, y2, &mut totals[2]);

            let p2 = y2 % 2 == 1 || y2 == self.s2.geometry.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            self.s3.downsample_from_sub(math, &self.s2, y3);
            self.s3.push_sym::<_, NEED_FRAG>(math, y3, &mut totals[3]);
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert_eq!(self.s1.next_output, self.s1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        totals
    }
}

pub(super) fn extract_moments2_sym_input<
    K: UltraKernels,
    const NITS500: bool,
    const NEED_FRAG: bool,
>(
    math: K,
    a: PixelInput<'_>,
    b: PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g0 = Geometry {
        width: a.width(),
        height: a.height(),
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    let g = [g0, g1, g2, g3];
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;
    let mut pooled = run_strips(
        g0.width,
        g0.height,
        parallel,
        || StripMoments2Sym::new(&g),
        |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, k_y, rows),
    );
    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            scale_fragility[s][c] = finalize_moment_group_sym(&mut pooled[s][c], shape, NEED_FRAG);
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            scale_fragility[s][c] = finalize_haar_group(&mut pooled[s][c], g[s + 1], NEED_FRAG);
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

// ---------------------------------------------------------------------------
// U4: `Variant::UltraFastHaarChromaS4` (`204` inputs, `2.66` blurs/px, `0` `11×11` chroma blurs)
// ---------------------------------------------------------------------------

struct StripU4 {
    s0: YPairLevel2M,
    s1: YPairLevel2M,
    s2: YPairLevel2M,
    s3: S3YChromaDcLevel,
}

impl StripU4 {
    fn new(g: &[Geometry; 4]) -> Self {
        Self {
            s0: YPairLevel2M::new(g[0]),
            s1: YPairLevel2M::new(g[1]),
            s2: YPairLevel2M::new(g[2]),
            s3: S3YChromaDcLevel::new(g[3]),
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        k_y: f32,
        rows: Range<usize>,
    ) -> StripTotals {
        self.s3.reset((rows.start >> 3)..rows.end.div_ceil(8));
        self.s2.reset(
            (rows.start >> 2)..rows.end.div_ceil(4),
            Some(&self.s3.input),
        );
        self.s1.reset(
            (rows.start >> 1)..rows.end.div_ceil(2),
            Some(&self.s2.input),
        );
        self.s0.reset(rows, Some(&self.s1.input));

        let mut totals = StripTotals::default();
        for y0 in self.s0.input.clone() {
            self.s0.load_base::<_, NITS500>(math, y0, a, b);
            self.s0
                .push_y_from_pair::<_, NEED_FRAG>(math, y0, &mut totals[0][1]);
            let p0 = y0 % 2 == 1 || y0 == self.s0.geometry.height - 1;
            if !p0 || !self.s1.input.contains(&(y0 / 2)) {
                continue;
            }
            let y1 = y0 / 2;
            let emit0 = self.s1.output.contains(&y1);
            let w1 = self.s1.geometry.width;
            self.s0.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y1,
                k_y,
                emit0,
                &mut self.s1.pair_pixels[y1 & 1],
                w1,
                &mut totals[0],
            );
            self.s1
                .push_y_from_pair::<_, NEED_FRAG>(math, y1, &mut totals[1][1]);

            let p1 = y1 % 2 == 1 || y1 == self.s1.geometry.height - 1;
            if !p1 || !self.s2.input.contains(&(y1 / 2)) {
                continue;
            }
            let y2 = y1 / 2;
            let emit1 = self.s2.output.contains(&y2);
            let w2 = self.s2.geometry.width;
            self.s1.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y2,
                k_y,
                emit1,
                &mut self.s2.pair_pixels[y2 & 1],
                w2,
                &mut totals[1],
            );
            self.s2
                .push_y_from_pair::<_, NEED_FRAG>(math, y2, &mut totals[2][1]);

            let p2 = y2 % 2 == 1 || y2 == self.s2.geometry.height - 1;
            if !p2 || !self.s3.input.contains(&(y2 / 2)) {
                continue;
            }
            let y3 = y2 / 2;
            let emit2 = self.s3.output.contains(&y3);
            let slot3 = y3 % self.s3.pixels.len();
            let w3 = self.s3.geometry.width;
            self.s2.downsample_from_pair::<_, NEED_FRAG>(
                math,
                y3,
                k_y,
                emit2,
                &mut self.s3.pixels[slot3],
                w3,
                &mut totals[2],
            );
            self.s3.push::<_, NEED_FRAG>(math, y3, &mut totals[3]);
        }
        debug_assert_eq!(self.s0.next_output, self.s0.output.end);
        debug_assert_eq!(self.s1.next_output, self.s1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        totals
    }
}

pub(super) fn extract_u4_haar_chroma_all<
    K: UltraKernels,
    const NITS500: bool,
    const NEED_FRAG: bool,
>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g = geometry_4(a);
    let k_y = DEFAULT_HAAR_LUMA_MASK_K;
    let mut pooled = run_strips(
        a.width,
        a.height,
        parallel,
        || StripU4::new(&g),
        |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, k_y, rows),
    );
    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, &shape) in g.iter().enumerate() {
        scale_fragility[s][1] = finalize_moment_group(&mut pooled[s][1], shape, NEED_FRAG);
    }
    for s in 0..3 {
        for c in [0usize, 2usize] {
            scale_fragility[s][c] = finalize_haar_group(&mut pooled[s][c], g[s + 1], NEED_FRAG);
        }
    }
    for c in [0usize, 2usize] {
        scale_fragility[3][c] = finalize_s3_dc_group(&mut pooled[3][c], g[3], NEED_FRAG);
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

// ---------------------------------------------------------------------------
// `WarmUltraFastRef`: `1-Ref → N-Dist` precomputed pyramid for `U3` (`UltraFastRefUnifiedS4`)
//   - Precomputes reference `[ac]` (`0` `ac²` blur, `0` `sqrt`!), `sa_proxy`, `s0..1` Haar `(ha, va, da, ymask)`
//   - Candidate pass runs ONLY `1.484` `bc` blurs/px (`50.1%` fewer blurs than `WarmFastRef`!)
//   - `0-ULP` bit-exact (`to_bits()` identical) vs one-shot `UltraFastRefUnifiedS4`!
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

/// Precomputed reference pyramid for `1-Ref → N-Dist` scoring under [`super::Variant::UltraFastRefUnifiedS4`].
pub struct WarmUltraFastRef {
    geometry: [Geometry; 4],
    target: IntensityTarget,
    y_scales: [CachedYScale; 2],
    haar: [CachedHaarLevel; 2],
    subs: [CachedSubScale2M; 2],
    scale_fragility: [[f64; 3]; 5],
}

impl WarmUltraFastRef {
    /// Precompute the `UltraFastRefUnifiedS4` reference pyramid (`0` `ac²` blur, `0` `sqrt`).
    pub fn new(a: RgbRows<'_>, target: IntensityTarget, parallel: bool) -> Self {
        Self::new_input(PixelInput::Rgb8(a), target, parallel)
    }

    /// Precompute from any [`PixelInput`] (`u8` sRGB, `u16` sRGB, `linear f32`, `PixelSlice`).
    pub fn new_input(a: PixelInput<'_>, target: IntensityTarget, parallel: bool) -> Self {
        super::kernels::warm_ultra_prepare(a, target, DEFAULT_HAAR_LUMA_MASK_K, parallel)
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

    /// Approximate heap bytes held by this cached reference (`~19 MB` at `1024²`, `~227 MB` at `12 MP`, `~38%` smaller than `WarmFastRef`).
    pub fn byte_size(&self) -> usize {
        let y_f: usize = self
            .y_scales
            .iter()
            .map(|y| y.pixels.len() + y.mean_a.len() + y.sa_proxy.len())
            .sum();
        let h_f: usize = self
            .haar
            .iter()
            .map(|h| h.ymask.len() + 2 * (h.ha[0].len() + h.va[0].len() + h.da[0].len()))
            .sum();
        let sub_f: usize = self
            .subs
            .iter()
            .map(|s| 3 * (s.pixels[0].len() + s.mean_a[0].len() + s.sa_proxy[0].len()))
            .sum();
        (y_f + h_f + sub_f) * core::mem::size_of::<f32>()
    }

    /// Extract [`super::Variant::UltraFastRefUnifiedS4`] features for a distorted 8-bit sRGB candidate (`0-ULP` bit-exact!).
    pub fn extract_fx2(&self, b: RgbRows<'_>, parallel: bool) -> Option<Fx2Extraction> {
        self.extract_fx2_input(PixelInput::Rgb8(b), parallel)
    }

    /// Extract [`super::Variant::UltraFastRefUnifiedS4`] features for any [`PixelInput`] candidate.
    pub fn extract_fx2_input(&self, b: PixelInput<'_>, parallel: bool) -> Option<Fx2Extraction> {
        if (b.width(), b.height()) != (self.width(), self.height()) {
            return None;
        }
        Some(super::kernels::warm_ultra_extract(self, b, parallel))
    }

    /// Score a distorted 8-bit sRGB candidate against a [`BakedRev8Scorer`] (`UltraFastRefUnifiedS4`).
    pub fn score(
        &self,
        b: RgbRows<'_>,
        scorer: &BakedRev8Scorer,
        parallel: bool,
    ) -> Option<Result> {
        self.score_input(PixelInput::Rgb8(b), scorer, parallel)
    }

    /// Score any strided [`PixelInput`] candidate against a [`BakedRev8Scorer`] (`UltraFastRefUnifiedS4`).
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

    /// Score any strided [`PixelInput`] candidate against a [`BakedRev8Scorer`], returning `(raw_sim, cal_sim)`.
    pub fn score_raw_and_cal_input(
        &self,
        b: PixelInput<'_>,
        scorer: &BakedRev8Scorer,
        parallel: bool,
    ) -> Option<(f64, f64)> {
        if scorer.target() != self.target {
            return None;
        }
        let ext = self.extract_fx2_input(b, parallel)?;
        scorer.score_raw_and_cal_extraction(&ext)
    }

    /// Score a distorted 8-bit sRGB candidate against a [`Rev9JndScorer`] (`0-ULP` bit-exact vs one-shot!).
    pub fn score_rev9(
        &self,
        b: RgbRows<'_>,
        scorer: &Rev9JndScorer,
        parallel: bool,
    ) -> Option<Rev9Result> {
        self.score_rev9_input(PixelInput::Rgb8(b), scorer, parallel)
    }

    /// Score any strided [`PixelInput`] candidate against a [`Rev9JndScorer`] (`0-ULP` bit-exact vs one-shot!).
    pub fn score_rev9_input(
        &self,
        b: PixelInput<'_>,
        scorer: &Rev9JndScorer,
        parallel: bool,
    ) -> Option<Rev9Result> {
        if scorer.target() != self.target {
            return None;
        }
        let ext = self.extract_fx2_input(b, parallel)?;
        let (jnd, raw) = scorer.score_extraction(&ext)?;
        Some(Rev9Result {
            jnd,
            raw,
            features: ext.features,
        })
    }
}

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

fn precompute_y_moments<K: UltraKernels>(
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
        math.horizontal_dist_1m_row(p_row, channel_center(1), &mut m0_ring[slot], padded);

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
            let ref_before = &y_scale.pixels[y_b * s..(y_b + 1) * s];
            let ref_center = &y_scale.pixels[y_c * s..(y_c + 1) * s];
            let ref_after = &y_scale.pixels[y_a * s..(y_a + 1) * s];
            row_grads[y_c] = math.vertical_ultra_ref_precompute_row(
                &taps_m0,
                ref_before,
                ref_center,
                ref_after,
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
    let mean_g = grad_sum * inv_n;
    C_FRAG / (mean_g + C_FRAG)
}

fn precompute_sub_moments_2m<K: UltraKernels>(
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
            math.horizontal_dist_1m_row(p_row, channel_center(c), &mut m0_ring[slot][c], padded);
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
    grad_sums.map(|g| {
        let mean_g = g * inv_n;
        C_FRAG / (mean_g + C_FRAG)
    })
}

pub(super) fn prepare_warm_ultra_impl<K: UltraKernels, const NITS500: bool>(
    math: K,
    a: PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> WarmUltraFastRef {
    let _ = parallel;
    let g0 = Geometry {
        width: a.width(),
        height: a.height(),
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    let geometry = [g0, g1, g2, g3];
    let s0_ranges = strip_ranges(g0.width, g0.height);

    let mut y0 = CachedYScale::alloc(g0);
    let mut y1 = CachedYScale::alloc(g1);
    let mut haar0 = CachedHaarLevel::alloc(g1);
    let mut haar1 = CachedHaarLevel::alloc(g2);
    let mut sub2 = CachedSubScale2M::alloc(g2);
    let mut sub3 = CachedSubScale2M::alloc(g3);
    let mut scale_fragility = [[0.0; 3]; 5];

    let mut scratch = RowConvertScratch::default();
    let mut pair_s0: [[Vec<f32>; 3]; 2] = [planes(y0.pixel_stride), planes(y0.pixel_stride)];
    let mut pair_s1: [[Vec<f32>; 3]; 2] = [planes(y1.pixel_stride), planes(y1.pixel_stride)];
    let mut haar0_row_grad = [vec![0.0_f64; g1.height], vec![0.0_f64; g1.height]];
    let mut haar1_row_grad = [vec![0.0_f64; g2.height], vec![0.0_f64; g2.height]];

    for r0 in 0..g0.height {
        let slot0 = r0 & 1;
        load_input_row::<K, NITS500>(math, a, r0, &mut scratch, &mut pair_s0[slot0]);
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

    WarmUltraFastRef {
        geometry,
        target,
        y_scales: [y0, y1],
        haar: [haar0, haar1],
        subs: [sub2, sub3],
        scale_fragility,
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
    fn push_y_row<'a, K: UltraKernels, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        y: usize,
        src_y_row: &[f32],
        ref_pixel_row: impl Fn(usize) -> &'a [f32],
        ref_mean_row: impl Fn(usize) -> &'a [f32],
        ref_sa_row: impl Fn(usize) -> &'a [f32],
        scale: usize,
        y_total: &mut RowTotals,
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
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
                channel_center(1),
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
            math.vertical_and_terms_warm_row::<EMIT_MAP>(
                &taps.map(|i| self.y_dst_bc[i].as_slice()),
                ref_mean_row(out_y),
                ref_sa_row(out_y),
                PixelStencil {
                    before: [ref_pixel_row(y_tap(center - 1, height)), d_before],
                    center: [ref_pixel_row(out_y), d_current],
                    after: [ref_pixel_row(y_tap(center + 1, height)), d_after],
                    width,
                    height,
                    y: out_y,
                },
                1,
                scale,
                y_total,
                map_blocks,
                blocks_w,
            );
            self.next_output += 1;
        }
    }
}

struct WarmDstSubRing {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<[Vec<f32>; 3]>,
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
            pixels: (0..ring).map(|_| planes(pixel_len)).collect(),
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

    fn downsample_from_parent<K: UltraKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let slot = y % self.pixels.len();
        for (c, plane) in self.pixels[slot].iter_mut().enumerate() {
            math.downsample_row(
                &parent.pixels[top][c][RADIUS..RADIUS + parent_width],
                &parent.pixels[bottom][c][RADIUS..RADIUS + parent_width],
                &mut plane[RADIUS..RADIUS + width],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push<'a, K: UltraKernels, const EMIT_MAP: bool>(
        &mut self,
        math: K,
        y: usize,
        ref_pixel_row: impl Fn(usize, usize) -> &'a [f32],
        ref_mean_row: impl Fn(usize, usize) -> &'a [f32],
        ref_sa_row: impl Fn(usize, usize) -> &'a [f32],
        scale: usize,
        totals: &mut [RowTotals; 3],
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    ) {
        let Geometry { width, height } = self.geometry;
        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }
        let slot = y % self.pixels.len();
        for (c, plane) in self.pixels[slot].iter_mut().enumerate() {
            mirror_plane(plane, width);
            math.horizontal_dist_1m_row(
                plane,
                channel_center(c),
                &mut self.dst_bc[slot][c],
                self.padded,
            );
        }
        while self.next_output < self.output.end && (self.next_output + RADIUS).min(height - 1) <= y
        {
            let out_y = self.next_output;
            let center = out_y as isize;
            let ring = self.pixels.len();
            let taps = core::array::from_fn::<_, TAPS, _>(|i| {
                y_tap(center + i as isize - RADIUS as isize, height) % ring
            });
            let [d_before, d_current, d_after] =
                [-1, 0, 1].map(|delta| &self.pixels[y_tap(center + delta, height) % ring]);
            let rb_y = y_tap(center - 1, height);
            let ra_y = y_tap(center + 1, height);
            for (c, total) in totals.iter_mut().enumerate() {
                math.vertical_and_terms_warm_row::<EMIT_MAP>(
                    &taps.map(|i| self.dst_bc[i][c].as_slice()),
                    ref_mean_row(c, out_y),
                    ref_sa_row(c, out_y),
                    PixelStencil {
                        before: [ref_pixel_row(c, rb_y), &d_before[c]],
                        center: [ref_pixel_row(c, out_y), &d_current[c]],
                        after: [ref_pixel_row(c, ra_y), &d_after[c]],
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

struct WarmUltraStrip {
    y0: WarmDstYRing,
    y1: WarmDstYRing,
    pair_s0: [[Vec<f32>; 3]; 2],
    pair_s1: [[Vec<f32>; 3]; 2],
    s2: WarmDstSubRing,
    s3: WarmDstSubRing,
    scratch: RowConvertScratch,
}

impl WarmUltraStrip {
    fn new(g: &[Geometry; 4]) -> Self {
        let pad0 = g[0].width.next_multiple_of(MAX_LANES);
        let pad1 = g[1].width.next_multiple_of(MAX_LANES);
        Self {
            y0: WarmDstYRing::new(g[0]),
            y1: WarmDstYRing::new(g[1]),
            pair_s0: [planes(pad0 + MAX_LANES), planes(pad0 + MAX_LANES)],
            pair_s1: [planes(pad1 + MAX_LANES), planes(pad1 + MAX_LANES)],
            s2: WarmDstSubRing::new(g[2]),
            s3: WarmDstSubRing::new(g[3]),
            scratch: RowConvertScratch::default(),
        }
    }

    fn scan<K: UltraKernels, const NITS500: bool>(
        &mut self,
        math: K,
        warm: &WarmUltraFastRef,
        b: PixelInput<'_>,
        rows: Range<usize>,
    ) -> StripTotals {
        let mut empty_map: [[f32; 4]; 0] = [];
        self.s3.reset((rows.start >> 3)..rows.end.div_ceil(8), None);
        self.s2.reset(
            (rows.start >> 2)..rows.end.div_ceil(4),
            Some(&self.s3.input),
        );
        self.y1.reset_even(
            (rows.start >> 1)..rows.end.div_ceil(2),
            Some(&self.s2.input),
        );
        self.y0.reset_even(rows, Some(&self.y1.input));

        let g = &warm.geometry;
        let mut totals = StripTotals::default();
        for r0 in self.y0.input.clone() {
            let p0_slot = r0 & 1;
            load_input_row::<K, NITS500>(
                math,
                b,
                r0,
                &mut self.scratch,
                &mut self.pair_s0[p0_slot],
            );
            self.y0.push_y_row::<K, false>(
                math,
                r0,
                &self.pair_s0[p0_slot][1],
                |yr| warm.y_scales[0].pixel_row(yr),
                |yr| warm.y_scales[0].mean_row(yr),
                |yr| warm.y_scales[0].sa_row(yr),
                0,
                &mut totals[0][1],
                &mut empty_map,
                0,
            );

            let done0 = r0 % 2 == 1 || r0 == g[0].height - 1;
            if !done0 || !self.y1.input.contains(&(r0 / 2)) {
                continue;
            }
            let r1 = r0 / 2;
            let top0 = (2 * r1) & 1;
            let bot0 = (2 * r1 + 1).min(g[0].height - 1) & 1;
            let p1_slot = r1 & 1;
            math.downsample_row(
                &self.pair_s0[top0][1][RADIUS..RADIUS + g[0].width],
                &self.pair_s0[bot0][1][RADIUS..RADIUS + g[0].width],
                &mut self.pair_s1[p1_slot][1][RADIUS..RADIUS + g[1].width],
            );
            if self.y1.output.contains(&r1) {
                let h0 = &warm.haar[0];
                let off0 = r1 * h0.stride;
                for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                    math.downsample_haar_warm_row::<false>(
                        &h0.ha[ci][off0..off0 + g[1].width],
                        &h0.va[ci][off0..off0 + g[1].width],
                        &h0.da[ci][off0..off0 + g[1].width],
                        &h0.ymask[off0..off0 + g[1].width],
                        &self.pair_s0[top0][c][RADIUS..RADIUS + g[0].width],
                        &self.pair_s0[bot0][c][RADIUS..RADIUS + g[0].width],
                        &mut self.pair_s1[p1_slot][c][RADIUS..RADIUS + g[1].width],
                        c,
                        r1,
                        &mut totals[0][c],
                        &mut empty_map,
                        0,
                    );
                }
            } else {
                for c in [0usize, 2usize] {
                    math.downsample_row(
                        &self.pair_s0[top0][c][RADIUS..RADIUS + g[0].width],
                        &self.pair_s0[bot0][c][RADIUS..RADIUS + g[0].width],
                        &mut self.pair_s1[p1_slot][c][RADIUS..RADIUS + g[1].width],
                    );
                }
            }
            self.y1.push_y_row::<K, false>(
                math,
                r1,
                &self.pair_s1[p1_slot][1],
                |yr| warm.y_scales[1].pixel_row(yr),
                |yr| warm.y_scales[1].mean_row(yr),
                |yr| warm.y_scales[1].sa_row(yr),
                1,
                &mut totals[1][1],
                &mut empty_map,
                0,
            );

            let done1 = r1 % 2 == 1 || r1 == g[1].height - 1;
            if !done1 || !self.s2.input.contains(&(r1 / 2)) {
                continue;
            }
            let r2 = r1 / 2;
            let top1 = (2 * r2) & 1;
            let bot1 = (2 * r2 + 1).min(g[1].height - 1) & 1;
            let s2_slot = r2 % self.s2.pixels.len();
            math.downsample_row(
                &self.pair_s1[top1][1][RADIUS..RADIUS + g[1].width],
                &self.pair_s1[bot1][1][RADIUS..RADIUS + g[1].width],
                &mut self.s2.pixels[s2_slot][1][RADIUS..RADIUS + g[2].width],
            );
            if self.s2.output.contains(&r2) {
                let h1 = &warm.haar[1];
                let off1 = r2 * h1.stride;
                for (ci, c) in [0usize, 2usize].into_iter().enumerate() {
                    math.downsample_haar_warm_row::<false>(
                        &h1.ha[ci][off1..off1 + g[2].width],
                        &h1.va[ci][off1..off1 + g[2].width],
                        &h1.da[ci][off1..off1 + g[2].width],
                        &h1.ymask[off1..off1 + g[2].width],
                        &self.pair_s1[top1][c][RADIUS..RADIUS + g[1].width],
                        &self.pair_s1[bot1][c][RADIUS..RADIUS + g[1].width],
                        &mut self.s2.pixels[s2_slot][c][RADIUS..RADIUS + g[2].width],
                        c,
                        r2,
                        &mut totals[1][c],
                        &mut empty_map,
                        0,
                    );
                }
            } else {
                for c in [0usize, 2usize] {
                    math.downsample_row(
                        &self.pair_s1[top1][c][RADIUS..RADIUS + g[1].width],
                        &self.pair_s1[bot1][c][RADIUS..RADIUS + g[1].width],
                        &mut self.s2.pixels[s2_slot][c][RADIUS..RADIUS + g[2].width],
                    );
                }
            }
            self.s2.push::<K, false>(
                math,
                r2,
                |c, yr| warm.subs[0].pixel_row(c, yr),
                |c, yr| warm.subs[0].mean_row(c, yr),
                |c, yr| warm.subs[0].sa_row(c, yr),
                2,
                &mut totals[2],
                &mut empty_map,
                0,
            );

            let done2 = r2 % 2 == 1 || r2 == g[2].height - 1;
            if !done2 || !self.s3.input.contains(&(r2 / 2)) {
                continue;
            }
            let r3 = r2 / 2;
            self.s3.downsample_from_parent(math, &self.s2, r3);
            self.s3.push::<K, false>(
                math,
                r3,
                |c, yr| warm.subs[1].pixel_row(c, yr),
                |c, yr| warm.subs[1].mean_row(c, yr),
                |c, yr| warm.subs[1].sa_row(c, yr),
                3,
                &mut totals[3],
                &mut empty_map,
                0,
            );
        }
        debug_assert_eq!(self.y0.next_output, self.y0.output.end);
        debug_assert_eq!(self.y1.next_output, self.y1.output.end);
        debug_assert_eq!(self.s2.next_output, self.s2.output.end);
        debug_assert_eq!(self.s3.next_output, self.s3.output.end);
        totals
    }
}

pub(super) fn extract_warm_ultra_impl<K: UltraKernels, const NITS500: bool>(
    math: K,
    warm: &WarmUltraFastRef,
    b: PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g = &warm.geometry;
    let mut pooled = run_strips(
        warm.width(),
        warm.height(),
        parallel,
        || WarmUltraStrip::new(g),
        |strip, rows| strip.scan::<K, NITS500>(math, warm, b, rows),
    );
    for (s, &shape) in g.iter().enumerate() {
        let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
        for &c in chans {
            finalize_moment_group(&mut pooled[s][c], shape, false);
        }
    }
    for s in 0..2 {
        for c in [0usize, 2usize] {
            finalize_haar_group(&mut pooled[s][c], g[s + 1], false);
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility: warm.scale_fragility,
    }
}

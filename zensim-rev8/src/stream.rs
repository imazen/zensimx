use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

#[cfg(feature = "threads")]
use rayon::prelude::*;

use super::{
    COMMON, Features, Fx2Extraction, HAAR_COUNT, HAAR_START, HYBRID_START, IntensityTarget,
    REF_COUNT, REF_START, RgbRows, Variant,
    kernels::{RowKernels, UltraKernels},
};

pub(super) const RADIUS: usize = 5;
pub(super) const MAX_LANES: usize = 16;
pub(super) const MOMENTS: usize = 6;
pub(super) const MOMENTS_FAST: usize = 3;
pub(super) const MOMENTS_ULTRA: usize = 2;
pub(super) const PLANES: usize = 6;
pub(super) const TAPS: usize = 2 * RADIUS + 1;
pub(super) const RING: usize = TAPS;
pub(super) const PARALLEL_PIXELS: usize = 192 * 192;
pub(super) const TAU: f64 = 0.05;
pub(super) const C_FRAG: f64 = 0.02;

pub(super) type Moments = [Vec<f32>; MOMENTS];
pub(super) type FastMoments = [Vec<f32>; MOMENTS_FAST];
pub(super) type UltraMoments = [Vec<f32>; MOMENTS_ULTRA];
type PixelRow = [Vec<f32>; PLANES];
pub(super) type StripTotals = [[RowTotals; 3]; 5];

pub(super) struct PixelStencil<'a> {
    pub before: [&'a [f32]; 2],
    pub center: [&'a [f32]; 2],
    pub after: [&'a [f32]; 2],
    pub width: usize,
    pub height: usize,
    pub y: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RowTotals {
    pub features: Features,
    pub grad_sum: f64,
    pub orientation: [f64; 2],
    pub forward: [f64; 4],
    pub reverse: [f64; 4],
    /// `[ws_ssim_num, ws_ssim_den, ws_det_num, ws_det_den, ws_art_num, ws_art_den,
    ///   v1_det2, v1_det4, v1_art2, v1_art4, hf_sq_src, hf_sq_dst, hf_abs_src, hf_abs_dst]`
    pub ref_aux: [f64; 14],
    /// `[hv_det2, d_det2, hv_art4, d_art4]` for `FastRefHaarS4` `scale 0` `2×2` Haar chroma.
    pub haar_aux: [f64; 4],
    #[cfg(test)]
    pub orientation_parts: [[f64; 3]; 2],
    #[cfg(test)]
    pub mean_fragility: f64,
}

impl Default for RowTotals {
    fn default() -> Self {
        Self {
            features: [0.0; super::FEATURE_COUNT],
            grad_sum: 0.0,
            orientation: [0.0; 2],
            forward: [0.0; 4],
            reverse: [0.0; 4],
            ref_aux: [0.0; 14],
            haar_aux: [0.0; 4],
            #[cfg(test)]
            orientation_parts: [[0.0; 3]; 2],
            #[cfg(test)]
            mean_fragility: 0.0,
        }
    }
}

impl RowTotals {
    pub(super) fn merge(&mut self, other: Self) {
        for (own, rhs) in self.features[..COMMON]
            .iter_mut()
            .zip(&other.features[..COMMON])
        {
            *own += *rhs;
        }
        for (own, rhs) in self.features[REF_START..REF_START + REF_COUNT]
            .iter_mut()
            .zip(&other.features[REF_START..REF_START + REF_COUNT])
        {
            *own += *rhs;
        }
        for (own, rhs) in self.features[HAAR_START..HAAR_START + HAAR_COUNT]
            .iter_mut()
            .zip(&other.features[HAAR_START..HAAR_START + HAAR_COUNT])
        {
            *own += *rhs;
        }
        for (own, rhs) in self.ref_aux.iter_mut().zip(other.ref_aux) {
            *own += rhs;
        }
        for (own, rhs) in self.haar_aux.iter_mut().zip(other.haar_aux) {
            *own += rhs;
        }
        self.grad_sum += other.grad_sum;
        for (own, rhs) in self.orientation.iter_mut().zip(other.orientation) {
            *own += rhs;
        }
        for (own, rhs) in self.forward.iter_mut().zip(other.forward) {
            *own += rhs;
        }
        for (own, rhs) in self.reverse.iter_mut().zip(other.reverse) {
            *own += rhs;
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Geometry {
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Geometry {
    pub(super) fn next(self) -> Self {
        Self {
            width: self.width.div_ceil(2),
            height: self.height.div_ceil(2),
        }
    }
}

#[inline(always)]
pub(super) fn reflect_101(i: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    let phase = i.rem_euclid(2 * last);
    phase.min(2 * last - phase) as usize
}

#[inline(always)]
pub(super) fn y_tap(y: isize, height: usize) -> usize {
    if (y as usize) < height {
        y as usize
    } else {
        reflect_101(y, height)
    }
}

pub(super) fn planes<const N: usize>(len: usize) -> [Vec<f32>; N] {
    core::array::from_fn(|_| vec![0.0; len])
}

struct Level {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRow>,
    blurred: Vec<[Moments; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl Level {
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

    fn padded_row(&mut self, y: usize) -> &mut PixelRow {
        let slot = y % self.pixels.len();
        &mut self.pixels[slot]
    }

    fn load_base<K: RowKernels, const NITS500: bool>(
        &mut self,
        math: K,
        y: usize,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
    ) {
        let row = self.padded_row(y);
        let (a_channels, b_channels) = row.split_at_mut(3);
        math.color::<NITS500>(a.row(y), a_channels);
        math.color::<NITS500>(b.row(y), b_channels);
    }

    fn downsample<K: RowKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let out = self.padded_row(y);
        for (channel, plane) in out.iter_mut().enumerate() {
            let a = &parent.pixels[top][channel][RADIUS..RADIUS + parent_width];
            let b = &parent.pixels[bottom][channel][RADIUS..RADIUS + parent_width];
            let row = &mut plane[RADIUS..RADIUS + width];
            math.downsample_row(a, b, row);
        }
    }

    fn push<K: RowKernels, const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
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
        let right_end = RADIUS + width + 2 * RADIUS;
        if width > RADIUS {
            // Fast non-periodic mirror for normal widths (> 5): zero rem_euclid!
            for k in 0..RADIUS {
                let src_l = RADIUS + (RADIUS - k);
                for plane in &mut *row {
                    plane[k] = plane[src_l];
                }
            }
            for k in 0..(2 * RADIUS) {
                let dst_r = RADIUS + width + k;
                let src_r = if width > 1 + k {
                    RADIUS + width - 2 - k
                } else {
                    RADIUS + reflect_101((width + k) as isize, width)
                };
                for plane in &mut *row {
                    plane[dst_r] = plane[src_r];
                }
            }
        } else {
            for x in (0..RADIUS).chain(RADIUS + width..right_end) {
                let source = RADIUS + reflect_101(x as isize - RADIUS as isize, width);
                for plane in &mut *row {
                    plane[x] = plane[source];
                }
            }
        }

        for c in 0..3 {
            math.horizontal(
                &row[c],
                &row[c + 3],
                super::kernels::channel_center(c),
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
                math.vertical_and_terms::<HYBRID, REF_MODE, NEED_FRAG>(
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

struct Strip {
    levels: Vec<Level>,
}

impl Strip {
    fn new(geometry: &[Geometry]) -> Self {
        Self {
            levels: geometry.iter().copied().map(Level::new).collect(),
        }
    }

    fn scan<
        K: RowKernels,
        const HYBRID: bool,
        const REF_MODE: bool,
        const NITS500: bool,
        const NEED_FRAG: bool,
    >(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        rows: Range<usize>,
    ) -> StripTotals {
        let mut child = None;
        for (s, level) in self.levels.iter_mut().enumerate().rev() {
            let output = (rows.start >> s)..rows.end.div_ceil(1 << s);
            level.reset(output, child.as_ref());
            child = Some(level.input.clone());
        }

        let mut totals = StripTotals::default();
        for y in self.levels[0].input.clone() {
            self.levels[0].load_base::<_, NITS500>(math, y, a, b);
            let mut row = y;
            for (s, total) in totals[..self.levels.len()].iter_mut().enumerate() {
                let (processed, rest) = self.levels.split_at_mut(s + 1);
                let level = &mut processed[s];
                level.push::<_, HYBRID, REF_MODE, NEED_FRAG>(math, row, total);
                let Some(child) = rest.first_mut() else { break };
                let pair_complete = row % 2 == 1 || row == level.geometry.height - 1;
                if !pair_complete || !child.input.contains(&(row / 2)) {
                    break;
                }
                row /= 2;
                child.downsample(math, level, row);
            }
        }
        debug_assert!(self.levels.iter().all(|l| l.next_output == l.output.end));
        totals
    }
}

fn extract_mode<
    K: RowKernels,
    const HYBRID: bool,
    const REF_MODE: bool,
    const NITS500: bool,
    const NEED_FRAG: bool,
>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    scales: usize,
    parallel: bool,
) -> Fx2Extraction {
    let mut geometry = [Geometry::default(); 5];
    geometry[0] = Geometry {
        width: a.width,
        height: a.height,
    };
    for s in 1..scales {
        geometry[s] = geometry[s - 1].next();
    }
    let active = &geometry[..scales];
    let use_strips = a.width * a.height >= PARALLEL_PIXELS;
    let step = if use_strips {
        a.height.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        a.height
    };
    let ranges = (0..a.height)
        .step_by(step)
        .map(|start| start..(start + step).min(a.height))
        .collect::<Vec<_>>();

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
            .map_init(
                || Strip::new(active),
                |strip, rows| {
                    strip.scan::<_, HYBRID, REF_MODE, NITS500, NEED_FRAG>(math, a, b, rows)
                },
            )
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(&mut merge);
    } else {
        let mut strip = Strip::new(active);
        for rows in ranges {
            merge(strip.scan::<_, HYBRID, REF_MODE, NITS500, NEED_FRAG>(math, a, b, rows));
        }
    }

    let base_samples = (a.width * a.height) as f64;
    let [phi_a, phi_b] = pooled[0][1].orientation.map(|v| v / base_samples);
    let mut scale_fragility = [[0.0; 3]; 5];
    for ((scale, shape), frag) in pooled.iter_mut().zip(active).zip(&mut scale_fragility) {
        let n_f = (shape.width * shape.height) as f64;
        let inv_n = 1.0 / n_f;
        for (group, f) in scale.iter_mut().zip(frag.iter_mut()) {
            if HYBRID {
                group.features[HYBRID_START..HYBRID_START + 4].copy_from_slice(&blend(
                    phi_a,
                    phi_b,
                    group.forward,
                    group.reverse,
                ));
            }
            for term in &mut group.features {
                *term *= inv_n;
            }
            if REF_MODE {
                let aux = &group.ref_aux;
                let ws_floor = 1e-4 * n_f;
                // 24: ref_damage_l2, 25: ref_damage_l4 (Minkowski L2/L4 of damage)
                group.features[REF_START] = libm::sqrt(group.features[5].max(0.0));
                group.features[REF_START + 1] = libm::sqrt(libm::sqrt(group.features[6].max(0.0)));
                // 26: ref_ssim_soft_peak
                group.features[REF_START + 2] = aux[0] / (aux[1] + ws_floor);
                // 27: ref_v1_det_mean (already *= inv_n), 28: l2, 29: l4
                group.features[REF_START + 4] = libm::sqrt((aux[6] * inv_n).max(0.0));
                group.features[REF_START + 5] = libm::sqrt(libm::sqrt((aux[7] * inv_n).max(0.0)));
                // 30: ref_v1_art_mean (already *= inv_n), 31: l2, 32: l4
                group.features[REF_START + 7] = libm::sqrt((aux[8] * inv_n).max(0.0));
                group.features[REF_START + 8] = libm::sqrt(libm::sqrt((aux[9] * inv_n).max(0.0)));
                // 33: ref_v2_det_soft_peak, 34: ref_v2_art_soft_peak
                group.features[REF_START + 9] = aux[2] / (aux[3] + ws_floor);
                group.features[REF_START + 10] = aux[4] / (aux[5] + ws_floor);
                // 35..38: v2_hf_loss, v2_hf_gain, v2_hf_mag_loss (already *= inv_n)
                // 38: ref_v1_var_loss, 39: ref_v1_tex_loss
                let var_src = aux[10] * inv_n;
                let var_dst = aux[11] * inv_n;
                let mad_src = aux[12] * inv_n;
                let mad_dst = aux[13] * inv_n;
                group.features[REF_START + 14] = (var_src - var_dst).max(0.0) / (var_src + 1e-5);
                group.features[REF_START + 15] = (mad_src - mad_dst).max(0.0) / (mad_src + 1e-4);
                // 40: ref_pjnd, 41: ref_block_excess (already *= inv_n)
            }
            if NEED_FRAG {
                let mean_g = group.grad_sum * inv_n;
                *f = C_FRAG / (mean_g + C_FRAG);
            }
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

pub(super) fn blend(a: f64, b: f64, forward: [f64; 4], reverse: [f64; 4]) -> [f64; 4] {
    if a == b {
        return core::array::from_fn(|i| (forward[i] + reverse[i]) * 0.5);
    }
    let (strong, weak) = if a > b {
        (forward, reverse)
    } else {
        (reverse, forward)
    };
    let weight = 1.0 / (1.0 + libm::exp(-(a - b).abs() / TAU));
    core::array::from_fn(|i| weight * strong[i] + (1.0 - weight) * weak[i])
}

pub(super) fn extract<K: UltraKernels>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    parallel: bool,
) -> [[Features; 3]; 5] {
    match variant {
        Variant::UltraFast2MomS4 => {
            return super::ultrafast::extract_u1_2mom::<_, false, false>(math, a, b, parallel)
                .features;
        }
        Variant::FastRefHaarS01 => {
            return super::ultrafast::extract_u2_haar_s01_3m::<_, false, false>(
                math, a, b, parallel,
            )
            .features;
        }
        Variant::UltraFastRefUnifiedS4 => {
            return super::ultrafast::extract_u3_ultra_unified::<_, false, false>(
                math, a, b, parallel,
            )
            .features;
        }
        Variant::Moments2S4 => {
            return super::ultrafast::extract_moments2_sym_input::<_, false, false>(
                math,
                super::PixelInput::Rgb8(a),
                super::PixelInput::Rgb8(b),
                parallel,
            )
            .features;
        }
        Variant::UltraFastHaarChromaS4 => {
            return super::ultrafast::extract_u4_haar_chroma_all::<_, false, false>(
                math, a, b, parallel,
            )
            .features;
        }
        _ => {}
    }
    if variant.fast_ref() {
        return extract_fast_ref::<_, false, false, false, false>(math, a, b, 0.0, parallel)
            .features;
    }
    if variant.fast_ref_haar() {
        return extract_fast_ref::<_, false, false, true, false>(math, a, b, 0.0, parallel)
            .features;
    }
    if variant.fast_ref_unified() {
        return extract_fast_ref::<_, false, false, true, true>(
            math,
            a,
            b,
            super::DEFAULT_HAAR_LUMA_MASK_K,
            parallel,
        )
        .features;
    }
    if variant.fast_ref_3ch() {
        return extract_fast_ref_3ch::<_, false, false>(math, a, b, parallel).features;
    }
    let s = variant.scales();
    match (variant.hybrid(), variant.directed_ref()) {
        (true, _) => extract_mode::<_, true, false, false, false>(math, a, b, s, parallel).features,
        (false, true) => {
            extract_mode::<_, false, true, false, false>(math, a, b, s, parallel).features
        }
        (false, false) => {
            extract_mode::<_, false, false, false, false>(math, a, b, s, parallel).features
        }
    }
}

pub(super) fn extract_fx2<K: UltraKernels>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    match (variant, target) {
        (Variant::UltraFast2MomS4, IntensityTarget::Nits255) => {
            return super::ultrafast::extract_u1_2mom::<_, false, true>(math, a, b, parallel);
        }
        (Variant::UltraFast2MomS4, IntensityTarget::Nits500) => {
            return super::ultrafast::extract_u1_2mom::<_, true, true>(math, a, b, parallel);
        }
        (Variant::FastRefHaarS01, IntensityTarget::Nits255) => {
            return super::ultrafast::extract_u2_haar_s01_3m::<_, false, true>(
                math, a, b, parallel,
            );
        }
        (Variant::FastRefHaarS01, IntensityTarget::Nits500) => {
            return super::ultrafast::extract_u2_haar_s01_3m::<_, true, true>(math, a, b, parallel);
        }
        (Variant::UltraFastRefUnifiedS4, IntensityTarget::Nits255) => {
            return super::ultrafast::extract_u3_ultra_unified::<_, false, true>(
                math, a, b, parallel,
            );
        }
        (Variant::UltraFastRefUnifiedS4, IntensityTarget::Nits500) => {
            return super::ultrafast::extract_u3_ultra_unified::<_, true, true>(
                math, a, b, parallel,
            );
        }
        (Variant::Moments2S4, IntensityTarget::Nits255) => {
            return super::ultrafast::extract_moments2_sym_input::<_, false, true>(
                math,
                super::PixelInput::Rgb8(a),
                super::PixelInput::Rgb8(b),
                parallel,
            );
        }
        (Variant::Moments2S4, IntensityTarget::Nits500) => {
            return super::ultrafast::extract_moments2_sym_input::<_, true, true>(
                math,
                super::PixelInput::Rgb8(a),
                super::PixelInput::Rgb8(b),
                parallel,
            );
        }
        (Variant::UltraFastHaarChromaS4, IntensityTarget::Nits255) => {
            return super::ultrafast::extract_u4_haar_chroma_all::<_, false, true>(
                math, a, b, parallel,
            );
        }
        (Variant::UltraFastHaarChromaS4, IntensityTarget::Nits500) => {
            return super::ultrafast::extract_u4_haar_chroma_all::<_, true, true>(
                math, a, b, parallel,
            );
        }
        _ => {}
    }
    if variant.fast_ref() {
        return match target {
            IntensityTarget::Nits255 => {
                extract_fast_ref::<_, false, true, false, false>(math, a, b, 0.0, parallel)
            }
            IntensityTarget::Nits500 => {
                extract_fast_ref::<_, true, true, false, false>(math, a, b, 0.0, parallel)
            }
        };
    }
    if variant.fast_ref_haar() {
        return match target {
            IntensityTarget::Nits255 => {
                extract_fast_ref::<_, false, true, true, false>(math, a, b, 0.0, parallel)
            }
            IntensityTarget::Nits500 => {
                extract_fast_ref::<_, true, true, true, false>(math, a, b, 0.0, parallel)
            }
        };
    }
    if variant.fast_ref_unified() {
        return extract_fx2_unified_ky(
            math,
            a,
            b,
            target,
            super::DEFAULT_HAAR_LUMA_MASK_K,
            parallel,
        );
    }
    if variant.fast_ref_3ch() {
        return match target {
            IntensityTarget::Nits255 => {
                extract_fast_ref_3ch::<_, false, true>(math, a, b, parallel)
            }
            IntensityTarget::Nits500 => extract_fast_ref_3ch::<_, true, true>(math, a, b, parallel),
        };
    }
    let s = variant.scales();
    match (variant.hybrid(), variant.directed_ref(), target) {
        (true, _, IntensityTarget::Nits255) => {
            extract_mode::<_, true, false, false, true>(math, a, b, s, parallel)
        }
        (true, _, IntensityTarget::Nits500) => {
            extract_mode::<_, true, false, true, true>(math, a, b, s, parallel)
        }
        (false, true, IntensityTarget::Nits255) => {
            extract_mode::<_, false, true, false, true>(math, a, b, s, parallel)
        }
        (false, true, IntensityTarget::Nits500) => {
            extract_mode::<_, false, true, true, true>(math, a, b, s, parallel)
        }
        (false, false, IntensityTarget::Nits255) => {
            extract_mode::<_, false, false, false, true>(math, a, b, s, parallel)
        }
        (false, false, IntensityTarget::Nits500) => {
            extract_mode::<_, false, false, true, true>(math, a, b, s, parallel)
        }
    }
}

// ---------------------------------------------------------------------------
// Whole-walk-reoptimized `FastRefS4` streaming pyramid:
//   - Scale 0: luma `Y` ONLY in 11-row pixel + 3-moment blur ring; `X` and `B`
//     live in a 2-row downsample pair buffer (`0` scale-0 chroma blurs/detectors!).
//   - Scales 1..3: `X, Y, B` in 11-row pixel + 3-moment `[ac, bc, ac²]` blur ring.
// ---------------------------------------------------------------------------

pub(super) fn mirror_plane(plane: &mut [f32], width: usize) {
    let right_end = RADIUS + width + 2 * RADIUS;
    if width > RADIUS {
        for k in 0..RADIUS {
            plane[k] = plane[RADIUS + (RADIUS - k)];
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
            plane[x] = plane[RADIUS + reflect_101(x as isize - RADIUS as isize, width)];
        }
    }
}

struct FastBaseLevel {
    geometry: Geometry,
    padded: usize,
    /// `Y` channel only (`[Ya, Yb]`) across the 11-row rolling ring.
    y_pixels: Vec<[Vec<f32>; 2]>,
    /// 2-row (`y & 1`) scratch for `color` output (`[Xa, Ya, Ba, Xb, Yb, Bb]`) feeding `Y` copy + `scale 1` `2×2` downsample!
    pair_pixels: [PixelRow; 2],
    /// `Y` channel 3-moment (`[ac, bc, ac²]`) horizontal sums across the 11-row ring.
    y_blurred: Vec<FastMoments>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl FastBaseLevel {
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
        }
        self.next_output = output.start;
        self.output = output;
    }

    fn load_and_push_y<K: RowKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        y: usize,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        y_total: &mut RowTotals,
    ) {
        let Geometry { width, height } = self.geometry;
        let p_slot = y & 1;
        {
            let row = &mut self.pair_pixels[p_slot];
            let (a_ch, b_ch) = row.split_at_mut(3);
            math.color::<NITS500>(a.row(y), a_ch);
            math.color::<NITS500>(b.row(y), b_ch);
        }

        if y < self.output.start.saturating_sub(RADIUS) || y >= self.output.end + RADIUS {
            return;
        }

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
                super::kernels::channel_center(1),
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
}

struct FastSubLevel {
    geometry: Geometry,
    padded: usize,
    pixels: Vec<PixelRow>,
    blurred: Vec<[FastMoments; 3]>,
    input: Range<usize>,
    output: Range<usize>,
    next_output: usize,
}

impl FastSubLevel {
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

    fn load_base<K: RowKernels, const NITS500: bool>(
        &mut self,
        math: K,
        y: usize,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
    ) {
        let slot = y % self.pixels.len();
        let row = &mut self.pixels[slot];
        let (a_channels, b_channels) = row.split_at_mut(3);
        math.color::<NITS500>(a.row(y), a_channels);
        math.color::<NITS500>(b.row(y), b_channels);
    }

    fn downsample_from_base<K: RowKernels>(&mut self, math: K, base: &FastBaseLevel, y: usize) {
        let width = self.geometry.width;
        let parent_width = base.geometry.width;
        let top = (2 * y) & 1;
        let bottom = (2 * y + 1).min(base.geometry.height - 1) & 1;
        let slot = y % self.pixels.len();
        let out = &mut self.pixels[slot];
        for (channel, plane) in out.iter_mut().enumerate() {
            let a = &base.pair_pixels[top][channel][RADIUS..RADIUS + parent_width];
            let b = &base.pair_pixels[bottom][channel][RADIUS..RADIUS + parent_width];
            let row = &mut plane[RADIUS..RADIUS + width];
            math.downsample_row(a, b, row);
        }
    }

    fn downsample_from_base_haar<K: RowKernels, const NEED_FRAG: bool, const LUMA_MASK: bool>(
        &mut self,
        math: K,
        base: &FastBaseLevel,
        y: usize,
        k_y: f32,
        s0_totals: &mut [RowTotals; 3],
    ) {
        let width = self.geometry.width;
        let parent_width = base.geometry.width;
        let top = (2 * y) & 1;
        let bottom = (2 * y + 1).min(base.geometry.height - 1) & 1;
        let slot = y % self.pixels.len();
        let (out_ref_planes, out_dst_planes) = self.pixels[slot].split_at_mut(3);

        let ref_y_top = &base.pair_pixels[top][1][RADIUS..RADIUS + parent_width];
        let ref_y_bot = &base.pair_pixels[bottom][1][RADIUS..RADIUS + parent_width];

        // Luma Y (`c = 1`): plain 2×2 box downsample (scale 0 Y already runs 11×11 FastMoments).
        math.downsample_row(
            ref_y_top,
            ref_y_bot,
            &mut out_ref_planes[1][RADIUS..RADIUS + width],
        );
        math.downsample_row(
            &base.pair_pixels[top][4][RADIUS..RADIUS + parent_width],
            &base.pair_pixels[bottom][4][RADIUS..RADIUS + parent_width],
            &mut out_dst_planes[1][RADIUS..RADIUS + width],
        );

        // Chroma X (`c = 0`) and B (`c = 2`): fused 2×2 box downsample + zero-ring 2×2 Haar (HV, D).
        for c in [0usize, 2usize] {
            math.downsample_haar_chroma_row::<NEED_FRAG, LUMA_MASK>(
                &base.pair_pixels[top][c][RADIUS..RADIUS + parent_width],
                &base.pair_pixels[bottom][c][RADIUS..RADIUS + parent_width],
                &base.pair_pixels[top][c + 3][RADIUS..RADIUS + parent_width],
                &base.pair_pixels[bottom][c + 3][RADIUS..RADIUS + parent_width],
                ref_y_top,
                ref_y_bot,
                k_y,
                &mut out_ref_planes[c][RADIUS..RADIUS + width],
                &mut out_dst_planes[c][RADIUS..RADIUS + width],
                &mut s0_totals[c],
            );
        }
    }

    fn downsample_from_sub<K: RowKernels>(&mut self, math: K, parent: &Self, y: usize) {
        let width = self.geometry.width;
        let parent_width = parent.geometry.width;
        let top = (2 * y) % parent.pixels.len();
        let bottom = (2 * y + 1).min(parent.geometry.height - 1) % parent.pixels.len();
        let slot = y % self.pixels.len();
        let out = &mut self.pixels[slot];
        for (channel, plane) in out.iter_mut().enumerate() {
            let a = &parent.pixels[top][channel][RADIUS..RADIUS + parent_width];
            let b = &parent.pixels[bottom][channel][RADIUS..RADIUS + parent_width];
            let row = &mut plane[RADIUS..RADIUS + width];
            math.downsample_row(a, b, row);
        }
    }

    fn push<K: RowKernels, const NEED_FRAG: bool>(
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
                super::kernels::channel_center(c),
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

struct FastStrip {
    base: FastBaseLevel,
    subs: [FastSubLevel; 3],
}

impl FastStrip {
    fn new(geometry: &[Geometry; 4]) -> Self {
        Self {
            base: FastBaseLevel::new(geometry[0]),
            subs: [
                FastSubLevel::new(geometry[1]),
                FastSubLevel::new(geometry[2]),
                FastSubLevel::new(geometry[3]),
            ],
        }
    }

    fn scan<
        K: RowKernels,
        const NITS500: bool,
        const NEED_FRAG: bool,
        const HAAR_CHROMA: bool,
        const LUMA_MASK: bool,
    >(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        k_y: f32,
        rows: Range<usize>,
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
            self.base
                .load_and_push_y::<_, NITS500, NEED_FRAG>(math, y, a, b, &mut totals[0][1]);
            let pair_complete = y % 2 == 1 || y == self.base.geometry.height - 1;
            if !pair_complete || !self.subs[0].input.contains(&(y / 2)) {
                continue;
            }
            let mut row = y / 2;
            if HAAR_CHROMA && self.subs[0].output.contains(&row) {
                self.subs[0].downsample_from_base_haar::<_, NEED_FRAG, LUMA_MASK>(
                    math,
                    &self.base,
                    row,
                    k_y,
                    &mut totals[0],
                );
            } else {
                self.subs[0].downsample_from_base(math, &self.base, row);
            }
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
        debug_assert_eq!(self.base.next_output, self.base.output.end);
        debug_assert!(self.subs.iter().all(|s| s.next_output == s.output.end));
        totals
    }
}

pub(super) fn extract_fx2_unified_ky<K: RowKernels>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    match target {
        IntensityTarget::Nits255 => {
            extract_fast_ref::<_, false, true, true, true>(math, a, b, k_y, parallel)
        }
        IntensityTarget::Nits500 => {
            extract_fast_ref::<_, true, true, true, true>(math, a, b, k_y, parallel)
        }
    }
}

fn extract_fast_ref<
    K: RowKernels,
    const NITS500: bool,
    const NEED_FRAG: bool,
    const HAAR_CHROMA: bool,
    const LUMA_MASK: bool,
>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    let g0 = Geometry {
        width: a.width,
        height: a.height,
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    let geometry = [g0, g1, g2, g3];

    let use_strips = a.width * a.height >= PARALLEL_PIXELS;
    let step = if use_strips {
        a.height.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        a.height
    };
    let ranges = (0..a.height)
        .step_by(step)
        .map(|start| start..(start + step).min(a.height))
        .collect::<Vec<_>>();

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
            .map_init(
                || FastStrip::new(&geometry),
                |strip, rows| {
                    strip.scan::<_, NITS500, NEED_FRAG, HAAR_CHROMA, LUMA_MASK>(
                        math, a, b, k_y, rows,
                    )
                },
            )
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(&mut merge);
    } else {
        let mut strip = FastStrip::new(&geometry);
        for rows in ranges {
            merge(
                strip.scan::<_, NITS500, NEED_FRAG, HAAR_CHROMA, LUMA_MASK>(math, a, b, k_y, rows),
            );
        }
    }

    let mut scale_fragility = [[0.0; 3]; 5];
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
            if NEED_FRAG {
                let mean_g = group.grad_sum * inv_n;
                scale_fragility[s][c] = C_FRAG / (mean_g + C_FRAG);
            }
        }
    }
    if HAAR_CHROMA {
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
            if NEED_FRAG {
                let mean_g = group.grad_sum * inv_cells;
                scale_fragility[0][c] = C_FRAG / (mean_g + C_FRAG);
            }
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

struct Fast3ChStrip {
    levels: [FastSubLevel; 4],
}

impl Fast3ChStrip {
    fn new(geometry: &[Geometry; 4]) -> Self {
        Self {
            levels: core::array::from_fn(|i| FastSubLevel::new(geometry[i])),
        }
    }

    fn scan<K: RowKernels, const NITS500: bool, const NEED_FRAG: bool>(
        &mut self,
        math: K,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        rows: Range<usize>,
    ) -> StripTotals {
        let mut child: Option<Range<usize>> = None;
        for (s, level) in self.levels.iter_mut().enumerate().rev() {
            let output = (rows.start >> s)..rows.end.div_ceil(1 << s);
            level.reset(output, child.as_ref());
            child = Some(level.input.clone());
        }

        let mut totals = StripTotals::default();
        for y in self.levels[0].input.clone() {
            self.levels[0].load_base::<_, NITS500>(math, y, a, b);
            let mut row = y;
            for (s, total) in totals[..4].iter_mut().enumerate() {
                let (processed, rest) = self.levels.split_at_mut(s + 1);
                let level = &mut processed[s];
                level.push::<_, NEED_FRAG>(math, row, total);
                let Some(child_sub) = rest.first_mut() else {
                    break;
                };
                let pair_complete = row % 2 == 1 || row == level.geometry.height - 1;
                if !pair_complete || !child_sub.input.contains(&(row / 2)) {
                    break;
                }
                row /= 2;
                child_sub.downsample_from_sub(math, level, row);
            }
        }
        debug_assert!(self.levels.iter().all(|l| l.next_output == l.output.end));
        totals
    }
}

fn extract_fast_ref_3ch<K: RowKernels, const NITS500: bool, const NEED_FRAG: bool>(
    math: K,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    parallel: bool,
) -> Fx2Extraction {
    let g0 = Geometry {
        width: a.width,
        height: a.height,
    };
    let g1 = g0.next();
    let g2 = g1.next();
    let g3 = g2.next();
    let geometry = [g0, g1, g2, g3];

    let use_strips = a.width * a.height >= PARALLEL_PIXELS;
    let step = if use_strips {
        a.height.div_ceil(20).next_multiple_of(32).max(32)
    } else {
        a.height
    };
    let ranges = (0..a.height)
        .step_by(step)
        .map(|start| start..(start + step).min(a.height))
        .collect::<Vec<_>>();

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
            .map_init(
                || Fast3ChStrip::new(&geometry),
                |strip, rows| strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, rows),
            )
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(&mut merge);
    } else {
        let mut strip = Fast3ChStrip::new(&geometry);
        for rows in ranges {
            merge(strip.scan::<_, NITS500, NEED_FRAG>(math, a, b, rows));
        }
    }

    let mut scale_fragility = [[0.0; 3]; 5];
    for (s, shape) in geometry.iter().enumerate() {
        let n_f = (shape.width * shape.height) as f64;
        let inv_n = 1.0 / n_f;
        for c in 0..3 {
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
            if NEED_FRAG {
                let mean_g = group.grad_sum * inv_n;
                scale_fragility[s][c] = C_FRAG / (mean_g + C_FRAG);
            }
        }
    }
    Fx2Extraction {
        features: pooled.map(|scale| scale.map(|group| group.features)),
        scale_fragility,
    }
}

#[cfg(test)]
pub(super) fn diagnostic(a: RgbRows<'_>, b: RgbRows<'_>) -> RowTotals {
    let geometry = [Geometry {
        width: a.width,
        height: a.height,
    }];
    let mut strip = Strip::new(&geometry);
    let row = strip.scan::<_, true, false, false, false>(
        super::kernels::RowMath4(archmage::ScalarToken),
        a,
        b,
        0..a.height,
    )[0][1];
    let n = (a.width * a.height) as f64;
    RowTotals {
        features: row.features.map(|v| v / n),
        orientation: row.orientation.map(|v| v / n),
        orientation_parts: row.orientation_parts.map(|parts| parts.map(|v| v / n)),
        mean_fragility: row.mean_fragility / n,
        ..RowTotals::default()
    }
}

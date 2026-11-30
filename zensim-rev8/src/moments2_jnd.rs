//! Directed RefMoments2 and symmetric Moments2 scorers with caller-supplied calibration.
//! (`288` non-negative `LinearPooling` weights + 4-parameter `SoftplusRemap`, `0.0` JND at identity).

use super::rev9::{Rev9JndScorer, Rev9Result, eval_softplus_jnd};
use super::warm::PixelInput;
use super::{
    Fx2Extraction, IntensityTarget, RgbRows, Variant, extract_fx2, extract_fx2_moments2_input,
};

/// Canonical alias for directed `RefMoments2` JND-calibrated scorer (`Variant::REF_MOMENTS2_S4`).
pub type RefMoments2JndScorer = Rev9JndScorer;

/// Output of [`Moments2JndScorer`] (`jnd` in JND units, `0.0` = identical, lower = better).
pub type Moments2Result = Rev9Result;

/// Self-contained `no_std` JND-calibrated symmetric `Moments2` scorer (`288` non-negative
/// `LinearPooling` weights + 4-parameter `SoftplusRemap` over [`Variant::Moments2S4`]).
#[derive(Clone, Debug)]
pub struct Moments2JndScorer {
    weights: [f32; 288],
    softplus_abcd: [f64; 4],
    target: IntensityTarget,
}

impl Moments2JndScorer {
    /// Construct from explicit non-negative `288`-element weights (`w_i >= 0`, `sum > 0`)
    /// and positive `SoftplusRemap` parameters `(a > 0, b > 0, c, d > 0)`.
    pub fn from_params(
        weights: [f32; 288],
        softplus_abcd: [f64; 4],
        target: IntensityTarget,
    ) -> Option<Self> {
        let mut sum = 0.0_f64;
        for &w in &weights {
            if !w.is_finite() || w < 0.0 {
                return None;
            }
            sum += f64::from(w);
        }
        let [a, b, c, d] = softplus_abcd;
        if !(sum > 0.0
            && a.is_finite()
            && a > 0.0
            && b.is_finite()
            && b > 0.0
            && c.is_finite()
            && d.is_finite()
            && d > 0.0)
        {
            return None;
        }
        Some(Self {
            weights,
            softplus_abcd,
            target,
        })
    }

    pub const fn target(&self) -> IntensityTarget {
        self.target
    }

    pub const fn weights(&self) -> &[f32; 288] {
        &self.weights
    }

    pub const fn softplus_abcd(&self) -> [f64; 4] {
        self.softplus_abcd
    }

    /// Score a pre-extracted `288`-element [`Variant::Moments2S4`] `fx2` vector, returning `(jnd, raw)`.
    pub fn score_fx2_f32(&self, inputs: &[f32]) -> Option<(f64, f64)> {
        if inputs.len() != 288 {
            return None;
        }
        if inputs.iter().all(|&v| v == 0.0) {
            return Some((0.0, 0.0));
        }
        let mut raw = 0.0_f64;
        for (&x, &w) in inputs.iter().zip(&self.weights) {
            if !x.is_finite() {
                return None;
            }
            raw += f64::from(x) * f64::from(w);
        }
        let raw_pos = raw.max(0.0);
        let jnd = if raw_pos == 0.0 {
            0.0
        } else {
            eval_softplus_jnd(raw_pos, self.softplus_abcd)
        };
        Some((jnd, raw_pos))
    }

    pub(crate) fn score_extraction(&self, ext: &Fx2Extraction) -> Option<(f64, f64)> {
        let raw64 = ext.ultra_fast_s01_fx2_inputs();
        if raw64.iter().all(|&v| v == 0.0) {
            return Some((0.0, 0.0));
        }
        let f32s: [f32; 288] = core::array::from_fn(|i| raw64[i] as f32);
        self.score_fx2_f32(&f32s)
    }

    /// Extract [`Variant::Moments2S4`] features and compute `0`-ULP swap-symmetric `(jnd, raw)` in one pass.
    pub fn compute(
        &self,
        a: RgbRows<'_>,
        b: RgbRows<'_>,
        parallel: bool,
    ) -> Option<Moments2Result> {
        let ext = extract_fx2(a, b, Variant::Moments2S4, self.target, parallel)?;
        let (jnd, raw) = self.score_extraction(&ext)?;
        Some(Moments2Result {
            jnd,
            raw,
            features: ext.features,
        })
    }

    /// Extract [`Variant::Moments2S4`] features and compute `(jnd, raw)` across any strided [`PixelInput`].
    pub fn compute_input(
        &self,
        a: PixelInput<'_>,
        b: PixelInput<'_>,
        parallel: bool,
    ) -> Option<Moments2Result> {
        let ext = extract_fx2_moments2_input(a, b, self.target, parallel)?;
        let (jnd, raw) = self.score_extraction(&ext)?;
        Some(Moments2Result {
            jnd,
            raw,
            features: ext.features,
        })
    }
}

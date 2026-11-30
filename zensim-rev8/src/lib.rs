//! Optimized streaming `Rev8` (symmetric `AlgS4`/`AlgS5`/`HybridS5`) and
//! `RefRev8` (directed full-reference `RefS4`) feature extractor and ZNPR scorer.
//!
//! Ported from RIQA `a1c58abaa05a9f5a42f350e738fdebfd42224df5`.
//! The original prototype is `zensim/src/rev8/` at `dbd89fd72`.
//! Callers supply the fitted parameters or ZNPR bytes for their study.
//!
//! The later implementation adds:
//! - Native-width SIMD per ISA tier (`f32x16`/`f64x8` on AVX-512 `v4`/`v4x`,
//!   `f32x8`/`f64x4` on AVX2 `v3`, `f32x4`/`f64x2` on NEON and WASM128)
//! - L1-resident 256-pixel panel horizontal moment sums (zero heap scratch planes)
//! - Fused `vertical + terms` pass (zero `vertical_bank` memory round-trips)
//! - Native SIMD `f64` power accumulation (`vcvtps2pd` / `fcvtl`, zero `.to_array()` spills)
//! - Single shared reciprocal in `visibility(low)` (bit-identical to three calls)
//! - Vectorized `srgb_u8 → XYB` LUT/byte-plane conversion and SIMD `2×2` downsampling
//! - Directed full-reference `Variant::RefS4` (`RefRev8`) adding 12 reference-anchored
//!   detail-loss, artifact-peak, HF/gradient loss/gain, and blocking/ringing excess
//!   features plus reference-only gradient fragility on the same single rolling-ring pass.

#![cfg_attr(not(feature = "std"), no_std)]
extern crate alloc;

mod kernels;
mod moments2_jnd;
mod rev9;
mod stream;
#[cfg(test)]
mod tests;
mod ultrafast;
mod warm;

use alloc::vec;
use alloc::vec::Vec;
pub use moments2_jnd::{Moments2JndScorer, Moments2Result, RefMoments2JndScorer};
pub use rev9::{Rev9JndScorer, Rev9Result, eval_softplus_jnd};
pub use ultrafast::WarmUltraFastRef;
pub use warm::{BlockMap, LinearRgbF32Rows, PixelInput, Rgb16Rows, WarmFastRef};
use zenpredict::{Model, Predictor};

/// XYB white-luminance assumption used during perceptual conversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IntensityTarget {
    /// JPEG XL / Rev7 SDR white at 255 cd/m^2.
    #[default]
    Nits255,
    /// Metric-tuned 500 cd/m^2 target rescaled to match at black and white.
    Nits500,
}

/// Geometry and feature recipe for `Rev8` and `RefRev8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Four dyadic scales and algebraic swap symmetry (`240` base + `240` `fx2` = `480` inputs).
    AlgS4,
    /// Five dyadic scales and algebraic swap symmetry.
    AlgS5,
    /// Five scales with softly oriented detail and artifact features.
    HybridS5,
    /// Four dyadic scales with full-reference directed `RefRev8` features alongside
    /// the symmetric base (`456` base + `456` reference-fragility `fx2` = `912` inputs).
    RefS4,
    /// Whole-walk-reoptimized full-reference `FastRefRev8`: 3-moment `[ac, bc, ac²]` blurs,
    /// luma `Y`-only at full resolution (`scale 0`) + `XYB` at `scales 1..3` (`10` groups × `15`
    /// register-resident slots = `150` base + `150` reference-fragility `fx2` = `300` inputs).
    FastRefS4,
    /// Whole-walk-reoptimized full-reference `FastRefRev8-3ch`: same 3-moment `[ac, bc, ac²]`
    /// blurs and `15` register-resident slots as [`Self::FastRefS4`], keeping all 3 `XYB` channels
    /// active at full resolution (`scale 0..3`, `12` groups × `15` = `180` base + `180` `fx2` = `360` inputs).
    FastRef3ChS4,
    /// Whole-walk-reoptimized full-reference `FastRefRev8-Haar`: luma `Y`-only in the `scale 0`
    /// 11-row blur ring + zero-ring `2×2` Haar `(HV, D)` chroma subband features on `scale 0` `X, B`
    /// piggybacked onto `downsample_from_base` + `XYB` at `scales 1..3` (`150 + 12 = 162` base +
    /// `162` reference-fragility `fx2` = `324` inputs, or `312` inputs in 3-slot pooled mode).
    FastRefHaarS4,
    /// Unified full-reference `FastRefRev8-Unified`: adds cross-channel reference `scale 0` luma `Y`
    /// edge masking (`y_edge = max(|Hy_ref|, |Vy_ref|, |Dy_ref|)`) and signed-phase-sensitive Haar
    /// PJND to [`Self::FastRefHaarS4`], suppressing `4:2:0` chroma-siting shifts on strong luma steps
    /// while preserving `100%` of iso-luminance `4:2:2` & `2×2` Nyquist chroma sensitivity (`324` or `312` inputs).
    FastRefUnifiedS4,
    /// `U1` (`324` inputs, `3.97` blurs/px, `0` `sqrt`): drops `m2 = ac²` & `va.sqrt()` across all
    /// `10` moment groups (`s0.Y` + `s1..3.XYB`), replacing `sa` with symmetric register-resident
    /// `sa_proxy = 0.5 * (|a - mean_a| + 0.25 * (hx_a + px_a + hy_a + py_a))`, plus `s0` luma-masked Haar chroma.
    UltraFast2MomS4,
    /// `U2` (`288` inputs, `4.45` blurs/px, `3` moments): extends luma-masked `2×2` Haar `(HV, D)`
    /// chroma to **both `scale 0` and `scale 1`** (`Y`-only in `s0` & `s1` 11-row rings + `XYB` in `s2..3`).
    FastRefHaarS01,
    /// `U3` / `RefMoments2` (`288` inputs, `2.97` blurs/px = `−50.1%` blurs, `0` `sqrt`,
    /// `WarmUltraFastRef` `1.48` `bc` blurs/px): combines `2`-moment `[ac, bc]` (`0` `sqrt`) with
    /// luma-masked `2×2` Haar `(HV, D)` chroma on `s0` & `s1` and `11×11` `XYB` moments on `s2..3`.
    UltraFastRefUnifiedS4,
    /// Symmetric `Moments2` (`288` inputs, `2.97` blurs/px, `0` `sqrt`, `0`-ULP swap-symmetric
    /// `f(A, B) == f(B, A)`): same multirate `s0..1` `Y` 2-moment + `s0..1` `X, B` `2×2` Haar + `s2..3`
    /// `XYB` 2-moment pyramid as [`Self::UltraFastRefUnifiedS4`], with symmetric `max(ym_a, ym_b)`
    /// luma masking and symmetric `0.5 * (g_a + g_b)` gradient fragility.
    Moments2S4,
    /// `U4` (`204` inputs, `2.66` blurs/px = `−55.4%` blurs, `0` `sqrt`, `0` `11×11` chroma blurs):
    /// `Y`-only `2`-moment `[ac, bc]` across `s0..3` + luma-masked `2×2` Haar `(HV, D)` chroma across `s0..2`
    /// + zero-blur `s3` `X, B` DC/MAE/PJND.
    UltraFastHaarChromaS4,
}

impl Variant {
    /// Canonical alias for directed `RefMoments2` (`zensim-b`, `288` inputs).
    pub const REF_MOMENTS2_S4: Self = Self::UltraFastRefUnifiedS4;
}

/// Default cross-channel luma-on-chroma masking gain `k_y` for [`Variant::FastRefUnifiedS4`],
/// selected deterministically by preregistered `DEV/CV`-only objective `J_human_dev = 0.92593`.
pub const DEFAULT_HAAR_LUMA_MASK_K: f32 = 2.0;

impl Variant {
    /// Number of active dyadic pyramid scales (`4` for `*S4`, `5` for `*S5`).
    pub const fn scales(self) -> usize {
        match self {
            Self::AlgS4
            | Self::RefS4
            | Self::FastRefS4
            | Self::FastRef3ChS4
            | Self::FastRefHaarS4
            | Self::FastRefUnifiedS4
            | Self::UltraFast2MomS4
            | Self::FastRefHaarS01
            | Self::UltraFastRefUnifiedS4
            | Self::Moments2S4
            | Self::UltraFastHaarChromaS4 => 4,
            Self::AlgS5 | Self::HybridS5 => 5,
        }
    }

    pub(crate) const fn hybrid(self) -> bool {
        matches!(self, Self::HybridS5)
    }

    pub(crate) const fn directed_ref(self) -> bool {
        matches!(
            self,
            Self::RefS4
                | Self::FastRefS4
                | Self::FastRef3ChS4
                | Self::FastRefHaarS4
                | Self::FastRefUnifiedS4
                | Self::UltraFast2MomS4
                | Self::FastRefHaarS01
                | Self::UltraFastRefUnifiedS4
                | Self::UltraFastHaarChromaS4
        )
    }

    pub(crate) const fn fast_ref(self) -> bool {
        matches!(self, Self::FastRefS4)
    }

    pub(crate) const fn fast_ref_3ch(self) -> bool {
        matches!(self, Self::FastRef3ChS4)
    }

    pub(crate) const fn fast_ref_haar(self) -> bool {
        matches!(self, Self::FastRefHaarS4)
    }

    pub(crate) const fn fast_ref_unified(self) -> bool {
        matches!(self, Self::FastRefUnifiedS4)
    }
}

/// A borrowed sRGB8 image. Stride is in RGB pixels.
#[derive(Clone, Copy, Debug)]
pub struct RgbRows<'a> {
    pixels: &'a [[u8; 3]],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> RgbRows<'a> {
    /// Validates nonempty dimensions and backing extent, including the last row.
    pub fn new(pixels: &'a [[u8; 3]], width: usize, height: usize, stride: usize) -> Option<Self> {
        let end = height
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(width)?;
        if width == 0 || stride < width || end > pixels.len() || end > isize::MAX as usize / 4 {
            return None;
        }
        Some(Self {
            pixels,
            width,
            height,
            stride,
        })
    }

    /// Image width in pixels.
    pub const fn width(self) -> usize {
        self.width
    }

    /// Image height in pixels.
    pub const fn height(self) -> usize {
        self.height
    }

    fn row(self, y: usize) -> &'a [[u8; 3]] {
        let start = y * self.stride;
        &self.pixels[start..start + self.width]
    }
}

/// Number of symmetric base features per `(scale, XYB channel)`.
pub const COMMON: usize = 20;
/// Start slot of `HybridS5` oriented features (`20..24`).
pub const HYBRID_START: usize = 20;
/// Start slot of `RefS4` (`RefRev8`) directed full-reference features (`24..42`).
pub const REF_START: usize = 24;
/// Number of `RefS4` (`RefRev8`) directed features per `(scale, XYB channel)`.
pub const REF_COUNT: usize = 18;
/// Start slot of `FastRefHaarS4` zero-ring `2×2` Haar subband features (`42..48`).
pub const HAAR_START: usize = 42;
/// Number of `FastRefHaarS4` zero-ring `2×2` Haar subband features per `scale 0` chroma channel.
pub const HAAR_COUNT: usize = 6;
/// Total feature slots per `(scale, XYB channel)`.
pub const FEATURE_COUNT: usize = 48;
/// Active 15 feature slots per group in [`Variant::FastRefS4`].
pub const FAST_REF_SLOTS: [usize; 15] = [
    0,  // L1
    7,  // MAE
    12, // RG
    27, // ref_v1_det_mean
    28, // ref_v1_det_l2
    29, // ref_v1_det_l4
    32, // ref_v1_art_l4
    33, // ref_v2_det_soft_peak
    34, // ref_v2_art_soft_peak
    35, // ref_v2_hf_loss
    37, // ref_v2_hf_mag_loss
    38, // ref_v1_var_loss
    39, // ref_v1_tex_loss
    40, // ref_pjnd
    41, // ref_block_excess
];

/// Feature order within one `(scale, XYB channel)` group.
pub const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    // 0..20: Symmetric base features (AlgS4 / AlgS5 / RefS4 base)
    "L1",
    "L2",
    "L4",
    "D21",
    "D42",
    "SD2",
    "SD4",
    "MAE",
    "MSE",
    "GMS",
    "edge_width",
    "BK",
    "RG",
    "Md",
    "Me",
    "Mf",
    "ART",
    "DET",
    "fragility",
    "SD8",
    // 20..24: HybridS5 oriented features
    "oriented_DET",
    "oriented_ART",
    "oriented_HL",
    "oriented_HG",
    // 24..42: RefS4 (RefRev8) full-reference directed & rooted damage features
    "ref_damage_l2",
    "ref_damage_l4",
    "ref_ssim_soft_peak",
    "ref_v1_det_mean",
    "ref_v1_det_l2",
    "ref_v1_det_l4",
    "ref_v1_art_mean",
    "ref_v1_art_l2",
    "ref_v1_art_l4",
    "ref_v2_det_soft_peak",
    "ref_v2_art_soft_peak",
    "ref_v2_hf_loss",
    "ref_v2_hf_gain",
    "ref_v2_hf_mag_loss",
    "ref_v1_var_loss",
    "ref_v1_tex_loss",
    "ref_pjnd",
    "ref_block_excess",
    // 42..48: FastRefHaarS4 scale-0 2×2 Haar (HV, D) subband chroma features
    "haar_hv_mae",
    "haar_d_mae",
    "haar_hv_det_l2",
    "haar_d_det_l2",
    "haar_hv_art_l4",
    "haar_d_art_l4",
];

/// Feature array for one `(scale, XYB channel)` group.
pub type Features = [f64; FEATURE_COUNT];

/// A 0–100 dial score and the scalar features that feed it.
#[derive(Clone, Debug)]
pub struct Result {
    /// Perceptual quality score with exact identity at `100.0`.
    pub score: f64,
    /// Means indexed by scale, then X/Y/B, then [`FEATURE_NAMES`].
    /// Inactive scales and variant-inactive slots are zero.
    pub features: [[Features; 3]; 5],
}

/// Scalar features plus per-`(scale, channel)` gradient fragility factors.
#[derive(Clone, Debug)]
pub struct Fx2Extraction {
    /// Means indexed by scale, then X/Y/B, then [`FEATURE_NAMES`].
    pub features: [[Features; 3]; 5],
    /// Gradient fragility `0.02 / (mean_grad + 0.02)` per `(scale, channel)`.
    /// Symmetric `mean(0.5*(ga+gb))` for `Alg*`/`Hybrid*`; reference `mean(ga)` for `RefS4`.
    pub scale_fragility: [[f64; 3]; 5],
}

impl Fx2Extraction {
    /// Pack the 240 [`Variant::AlgS4`] damage features followed by their 240
    /// `damage * scale_fragility` products (`480` inputs).
    pub fn alg_s4_fx2_inputs(&self) -> [f64; 480] {
        let mut out = [0.0; 480];
        let mut idx = 0;
        for s in 0..4 {
            for c in 0..3 {
                let frag = self.scale_fragility[s][c];
                for k in 0..COMMON {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[240 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        out
    }

    /// Pack the 456 [`Variant::RefS4`] (`RefRev8`) damage features (20 symmetric base
    /// plus 18 reference-directed per `(scale, channel)`) followed by their 456
    /// `damage * ref_scale_fragility` products (`912` inputs).
    pub fn ref_s4_fx2_inputs(&self) -> [f64; 912] {
        let mut out = [0.0; 912];
        let mut idx = 0;
        for s in 0..4 {
            for c in 0..3 {
                let frag = self.scale_fragility[s][c];
                for k in 0..COMMON {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[456 + idx] = d * frag;
                    idx += 1;
                }
                for k in REF_START..(REF_START + REF_COUNT) {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[456 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        out
    }

    /// Pack the 150 [`Variant::FastRefS4`] (`FastRefRev8`) damage features (`Y` at `scale 0` +
    /// `X, Y, B` at `scales 1..3`, `15` slots per group) followed by their 150
    /// `damage * ref_scale_fragility` products (`300` inputs).
    pub fn fast_ref_s4_fx2_inputs(&self) -> [f64; 300] {
        let mut out = [0.0; 300];
        let mut idx = 0;
        for s in 0..4 {
            let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
            for &c in chans {
                let frag = self.scale_fragility[s][c];
                for k in FAST_REF_SLOTS {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[150 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        out
    }

    /// Pack the 180 [`Variant::FastRef3ChS4`] (`FastRefRev8-3ch`) damage features (`X, Y, B`
    /// across all `scales 0..3`, `15` slots per group) followed by their 180
    /// `damage * ref_scale_fragility` products (`360` inputs).
    pub fn fast_ref_3ch_s4_fx2_inputs(&self) -> [f64; 360] {
        let mut out = [0.0; 360];
        let mut idx = 0;
        for s in 0..4 {
            for c in 0..3 {
                let frag = self.scale_fragility[s][c];
                for k in FAST_REF_SLOTS {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[180 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        out
    }

    /// Pack the 162 [`Variant::FastRefHaarS4`] (`FastRefRev8-Haar`) damage features
    /// (`150` [`Variant::FastRefS4`] slots + `6` `2×2` Haar `(HV, D)` slots on `scale 0` `X` and `B`)
    /// followed by their 162 `damage * ref_scale_fragility` products (`324` inputs).
    pub fn fast_ref_haar_s4_fx2_inputs(&self) -> [f64; 324] {
        let mut out = [0.0; 324];
        let mut idx = 0;
        for s in 0..4 {
            let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
            for &c in chans {
                let frag = self.scale_fragility[s][c];
                for k in FAST_REF_SLOTS {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[162 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        for c in [0usize, 2usize] {
            let frag = self.scale_fragility[0][c];
            for k in HAAR_START..(HAAR_START + HAAR_COUNT) {
                let d = self.features[0][c][k];
                out[idx] = d;
                out[162 + idx] = d * frag;
                idx += 1;
            }
        }
        out
    }

    /// Pack the 3-slot-per-channel (`mae`, `det_l2`, `art_l4` pooled over `HV` + `D`) subset of
    /// [`Variant::FastRefHaarS4`] (`150 + 6 = 156` base + `156` `fx2` = `312` inputs).
    pub fn fast_ref_haar3_s4_fx2_inputs(&self) -> [f64; 312] {
        let mut out = [0.0; 312];
        let mut idx = 0;
        for s in 0..4 {
            let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
            for &c in chans {
                let frag = self.scale_fragility[s][c];
                for k in FAST_REF_SLOTS {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[156 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        for c in [0usize, 2usize] {
            let frag = self.scale_fragility[0][c];
            let f = &self.features[0][c];
            let mae = 0.5 * (f[HAAR_START] + f[HAAR_START + 1]);
            let det_l2 = libm::sqrt(
                0.5 * (f[HAAR_START + 2] * f[HAAR_START + 2]
                    + f[HAAR_START + 3] * f[HAAR_START + 3]),
            );
            let art_hv2 = f[HAAR_START + 4] * f[HAAR_START + 4];
            let art_d2 = f[HAAR_START + 5] * f[HAAR_START + 5];
            let art_l4 = libm::sqrt(libm::sqrt(0.5 * (art_hv2 * art_hv2 + art_d2 * art_d2)));
            for d in [mae, det_l2, art_l4] {
                out[idx] = d;
                out[156 + idx] = d * frag;
                idx += 1;
            }
        }
        out
    }

    /// Pack the 144 [`Variant::FastRefHaarS01`] / [`Variant::UltraFastRefUnifiedS4`] damage features
    /// (`8` moment groups `s0.Y, s1.Y, s2.XYB, s3.XYB` × `15` slots = `120` + `4` Haar groups
    /// `s0.XB, s1.XB` × `6` slots = `24`, `144` base + `144` `fx2` = `288` inputs).
    pub fn ultra_fast_s01_fx2_inputs(&self) -> [f64; 288] {
        let mut out = [0.0; 288];
        let mut idx = 0;
        for s in 0..4 {
            let chans: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
            for &c in chans {
                let frag = self.scale_fragility[s][c];
                for k in FAST_REF_SLOTS {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[144 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        for s in 0..2 {
            for c in [0usize, 2usize] {
                let frag = self.scale_fragility[s][c];
                for k in HAAR_START..(HAAR_START + HAAR_COUNT) {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[144 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        debug_assert_eq!(idx, 144);
        out
    }

    /// Pack the 102 [`Variant::UltraFastHaarChromaS4`] (`U4`) damage features
    /// (`s0..3.Y` × `15` = `60` + `s0..2.{X,B}` × `6` = `36` + `s3.{X,B}` × `3` `[0, 7, 40]` = `6`,
    /// `102` base + `102` `fx2` = `204` inputs).
    pub fn ultra_fast_haar_chroma_s4_fx2_inputs(&self) -> [f64; 204] {
        let mut out = [0.0; 204];
        let mut idx = 0;
        for s in 0..4 {
            let frag = self.scale_fragility[s][1];
            for k in FAST_REF_SLOTS {
                let d = self.features[s][1][k];
                out[idx] = d;
                out[102 + idx] = d * frag;
                idx += 1;
            }
        }
        for s in 0..3 {
            for c in [0usize, 2usize] {
                let frag = self.scale_fragility[s][c];
                for k in HAAR_START..(HAAR_START + HAAR_COUNT) {
                    let d = self.features[s][c][k];
                    out[idx] = d;
                    out[102 + idx] = d * frag;
                    idx += 1;
                }
            }
        }
        for c in [0usize, 2usize] {
            let frag = self.scale_fragility[3][c];
            for k in [0usize, 7usize, REF_START + 16] {
                let d = self.features[3][c][k];
                out[idx] = d;
                out[102 + idx] = d * frag;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 102);
        out
    }
}

/// Compute a synthetic-head score matching `zensimx::rev8::compute` on `AlgS4`/`AlgS5`/`HybridS5`,
/// and extending naturally to `RefS4`. Returns `None` for mismatched geometry.
pub fn compute(a: RgbRows<'_>, b: RgbRows<'_>, variant: Variant, parallel: bool) -> Option<Result> {
    if (a.width, a.height) != (b.width, b.height) {
        return None;
    }
    let features = kernels::extract(a, b, variant, parallel);
    Some(Result {
        score: score_synthetic(&features, variant),
        features,
    })
}

/// Extract features and `scale_fragility` at an explicit XYB [`IntensityTarget`].
pub fn extract_fx2(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Option<Fx2Extraction> {
    if (a.width, a.height) != (b.width, b.height) {
        return None;
    }
    Some(kernels::extract_fx2(a, b, variant, target, parallel))
}

/// Extract [`Variant::FastRefUnifiedS4`] features across any strided [`PixelInput`] (`u8` sRGB,
/// `u16` sRGB, `linear f32`, or [`zenpixels::PixelSlice`]).
pub fn extract_fx2_input(
    a: PixelInput<'_>,
    b: PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Option<Fx2Extraction> {
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return None;
    }
    let warm = WarmFastRef::new_input(a, target, parallel);
    warm.extract_fx2_input(b, parallel)
}

/// Extract [`Variant::UltraFastRefUnifiedS4`] (`RefMoments2`) features across any strided
/// [`PixelInput`] (`u8` sRGB, `u16` sRGB, `linear f32`, or [`zenpixels::PixelSlice`]).
pub fn extract_fx2_ultrafast_input(
    a: PixelInput<'_>,
    b: PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Option<Fx2Extraction> {
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return None;
    }
    let warm = WarmUltraFastRef::new_input(a, target, parallel);
    warm.extract_fx2_input(b, parallel)
}

/// Extract algebraically `0`-ULP swap-symmetric [`Variant::Moments2S4`] (`Moments2`) features
/// across any strided [`PixelInput`] (`u8` sRGB, `u16` sRGB, `linear f32`, or [`zenpixels::PixelSlice`]).
pub fn extract_fx2_moments2_input(
    a: PixelInput<'_>,
    b: PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Option<Fx2Extraction> {
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return None;
    }
    Some(kernels::moments2_extract_input(a, b, target, parallel))
}

/// Explicit opt-in: extract [`Variant::FastRefUnifiedS4`] features AND an `8×8` [`BlockMap`]
/// for `zenpsy` encoder AQ/RDO steering.
pub fn extract_fx2_with_block_map(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Option<(Fx2Extraction, BlockMap)> {
    if (a.width, a.height) != (b.width, b.height) {
        return None;
    }
    let warm = WarmFastRef::new(a, target, parallel);
    warm.extract_fx2_with_block_map(b, parallel)
}

/// Extract [`Variant::FastRefUnifiedS4`] features with an explicit cross-channel luma masking gain `k_y`
/// (used only for the preregistered 3-value `DEV`-only sweep before freezing [`DEFAULT_HAAR_LUMA_MASK_K`]).
#[doc(hidden)]
pub fn extract_fx2_unified_ky(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Option<Fx2Extraction> {
    if (a.width, a.height) != (b.width, b.height) {
        return None;
    }
    Some(kernels::extract_fx2_unified_ky(a, b, target, k_y, parallel))
}

/// Name the active runtime SIMD dispatch tier.
pub fn tier() -> &'static str {
    kernels::tier()
}

/// Calibrated ZNPR v3 model + PCHIP output spline for `AlgS4` (`480` inputs) or `RefS4` (`912` or legacy `768` inputs).
pub struct BakedRev8Scorer {
    model: Model,
    spline_xs: Vec<f64>,
    spline_ys: Vec<f64>,
    spline_derivs: Vec<f64>,
    variant: Variant,
    target: IntensityTarget,
}

const SPLINE_KEY: &str = "zentrain.output_calibration_spline";

impl BakedRev8Scorer {
    /// Load a calibrated ZNPR bake (`.bin`) with embedded `zentrain.output_calibration_spline`.
    pub fn from_bytes(
        bytes: &[u8],
        variant: Variant,
        target: IntensityTarget,
    ) -> core::result::Result<Self, &'static str> {
        let model = Model::from_bytes(bytes).map_err(|_| "invalid zenpredict model bytes")?;
        let in_dim = model.layer(0).in_dim;
        let ok_dim = match variant {
            Variant::AlgS4 => in_dim == 480,
            Variant::RefS4 => in_dim == 912,
            Variant::FastRefS4 => in_dim == 300,
            Variant::FastRef3ChS4 => in_dim == 360,
            Variant::FastRefHaarS4 | Variant::FastRefUnifiedS4 | Variant::UltraFast2MomS4 => {
                in_dim == 324 || in_dim == 312
            }
            Variant::FastRefHaarS01 | Variant::UltraFastRefUnifiedS4 | Variant::Moments2S4 => {
                in_dim == 288
            }
            Variant::UltraFastHaarChromaS4 => in_dim == 204,
            _ => {
                return Err(
                    "BakedRev8Scorer supports AlgS4 (480), RefS4 (912), FastRefS4 (300), FastRef3ChS4 (360), FastRefHaar/Unified/Ultra2Mom (324/312), UltraFastRefUnifiedS4 (288), or UltraFastHaarChromaS4 (204)",
                );
            }
        };
        if !ok_dim {
            return Err("bake input feature count does not match variant");
        }
        let md = model.metadata();
        let sp_entry = md
            .get(SPLINE_KEY)
            .ok_or("missing zentrain.output_calibration_spline metadata")?;
        let (spline_xs, spline_ys) = parse_spline_payload(sp_entry.value)
            .ok_or("malformed output_calibration_spline payload")?;
        let spline_derivs = pchip_derivs(&spline_xs, &spline_ys);
        Ok(Self {
            model,
            spline_xs,
            spline_ys,
            spline_derivs,
            variant,
            target,
        })
    }

    /// Variant this scorer expects.
    pub const fn variant(&self) -> Variant {
        self.variant
    }

    /// Intensity target (`Nits255` or `Nits500`) this scorer expects.
    pub const fn target(&self) -> IntensityTarget {
        self.target
    }

    /// Score a pre-extracted `fx2` slice (`480`, `912`, `300`, `360`, `324`, `312`, `288`, or `204` `f32`s).
    pub fn score_fx2_f32(&self, inputs: &[f32]) -> Option<f64> {
        self.score_raw_and_cal_fx2_f32(inputs).map(|(_, cal)| cal)
    }

    /// Score a pre-extracted `fx2` slice, returning `(raw_sim, calibrated_sim)`.
    pub fn score_raw_and_cal_fx2_f32(&self, inputs: &[f32]) -> Option<(f64, f64)> {
        if inputs.iter().all(|&v| v == 0.0) {
            return Some((100.0, 100.0));
        }
        let mut pred = Predictor::new(&self.model);
        let y = pred.predict(inputs).ok()?;
        let raw = f64::from(y[0]);
        let cal = pchip_eval_capped(raw, &self.spline_xs, &self.spline_ys, &self.spline_derivs);
        Some((raw, cal))
    }

    pub(crate) fn score_raw_and_cal_extraction(&self, ext: &Fx2Extraction) -> Option<(f64, f64)> {
        match self.variant {
            Variant::FastRefHaarS01 | Variant::UltraFastRefUnifiedS4 | Variant::Moments2S4 => {
                let raw = ext.ultra_fast_s01_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some((100.0, 100.0))
                } else {
                    let f32s: [f32; 288] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_raw_and_cal_fx2_f32(&f32s)
                }
            }
            _ => self.score_extraction(ext).map(|c| (c, c)),
        }
    }

    /// Extract features and compute `(raw_sim, calibrated_sim)` across any strided [`PixelInput`].
    pub fn compute_raw_and_cal_input(
        &self,
        a: PixelInput<'_>,
        b: PixelInput<'_>,
        parallel: bool,
    ) -> Option<(f64, f64)> {
        let ext = match self.variant {
            Variant::FastRefUnifiedS4 | Variant::FastRefS4 => {
                extract_fx2_input(a, b, self.target, parallel)?
            }
            Variant::UltraFastRefUnifiedS4 => {
                extract_fx2_ultrafast_input(a, b, self.target, parallel)?
            }
            Variant::Moments2S4 => extract_fx2_moments2_input(a, b, self.target, parallel)?,
            _ => return None,
        };
        self.score_raw_and_cal_extraction(&ext)
    }

    pub(crate) fn score_extraction(&self, ext: &Fx2Extraction) -> Option<f64> {
        match self.variant {
            Variant::AlgS4 => {
                let raw = ext.alg_s4_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 480] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            Variant::RefS4 => {
                let raw = ext.ref_s4_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 912] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            Variant::FastRefS4 => {
                let raw = ext.fast_ref_s4_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 300] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            Variant::FastRef3ChS4 => {
                let raw = ext.fast_ref_3ch_s4_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 360] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            Variant::FastRefHaarS4 | Variant::FastRefUnifiedS4 | Variant::UltraFast2MomS4 => {
                if self.model.layer(0).in_dim == 312 {
                    let raw = ext.fast_ref_haar3_s4_fx2_inputs();
                    if raw.iter().all(|&v| v == 0.0) {
                        Some(100.0)
                    } else {
                        let f32s: [f32; 312] = core::array::from_fn(|i| raw[i] as f32);
                        self.score_fx2_f32(&f32s)
                    }
                } else {
                    let raw = ext.fast_ref_haar_s4_fx2_inputs();
                    if raw.iter().all(|&v| v == 0.0) {
                        Some(100.0)
                    } else {
                        let f32s: [f32; 324] = core::array::from_fn(|i| raw[i] as f32);
                        self.score_fx2_f32(&f32s)
                    }
                }
            }
            Variant::FastRefHaarS01 | Variant::UltraFastRefUnifiedS4 | Variant::Moments2S4 => {
                let raw = ext.ultra_fast_s01_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 288] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            Variant::UltraFastHaarChromaS4 => {
                let raw = ext.ultra_fast_haar_chroma_s4_fx2_inputs();
                if raw.iter().all(|&v| v == 0.0) {
                    Some(100.0)
                } else {
                    let f32s: [f32; 204] = core::array::from_fn(|i| raw[i] as f32);
                    self.score_fx2_f32(&f32s)
                }
            }
            _ => None,
        }
    }

    /// Extract features and compute calibrated score in one pass.
    pub fn compute(&self, a: RgbRows<'_>, b: RgbRows<'_>, parallel: bool) -> Option<Result> {
        let ext = extract_fx2(a, b, self.variant, self.target, parallel)?;
        let score = self.score_extraction(&ext)?;
        Some(Result {
            score,
            features: ext.features,
        })
    }

    /// Extract [`Variant::FastRefUnifiedS4`], [`Variant::UltraFastRefUnifiedS4`], or [`Variant::FastRefS4`]
    /// features and compute calibrated score across any strided [`PixelInput`].
    pub fn compute_input(
        &self,
        a: PixelInput<'_>,
        b: PixelInput<'_>,
        parallel: bool,
    ) -> Option<Result> {
        let ext = match self.variant {
            Variant::FastRefUnifiedS4 | Variant::FastRefS4 => {
                extract_fx2_input(a, b, self.target, parallel)?
            }
            Variant::UltraFastRefUnifiedS4 => {
                extract_fx2_ultrafast_input(a, b, self.target, parallel)?
            }
            Variant::Moments2S4 => extract_fx2_moments2_input(a, b, self.target, parallel)?,
            _ => return None,
        };
        let score = self.score_extraction(&ext)?;
        Some(Result {
            score,
            features: ext.features,
        })
    }
}

/// Parse binary PCHIP spline payload (`u32 n_knots LE`, `n_knots × (f32 x LE, f32 y LE)`),
/// matching `zensim::bake_metadata::parse_output_calibration_spline` byte-for-byte.
pub fn parse_spline_payload(bytes: &[u8]) -> Option<(Vec<f64>, Vec<f64>)> {
    if bytes.len() < 4 {
        return None;
    }
    let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if n < 2 || bytes.len() != 4usize.checked_add(n.checked_mul(8)?)? {
        return None;
    }
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let off = 4 + i * 8;
        let x = f64::from(f32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
        let y = f64::from(f32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?));
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        xs.push(x);
        ys.push(y);
    }
    for i in 1..n {
        if xs[i] <= xs[i - 1] {
            return None;
        }
    }
    Some((xs, ys))
}

/// Encode binary PCHIP spline payload (`u32 n_knots LE`, `n_knots × (f32 x LE, f32 y LE)`).
pub fn encode_spline_payload(xs: &[f64], ys: &[f64]) -> Vec<u8> {
    assert_eq!(xs.len(), ys.len());
    assert!(xs.len() >= 2 && xs.len() <= u32::MAX as usize);
    let mut out = Vec::with_capacity(4 + xs.len() * 8);
    out.extend_from_slice(&(xs.len() as u32).to_le_bytes());
    for (&x, &y) in xs.iter().zip(ys) {
        out.extend_from_slice(&(x as f32).to_le_bytes());
        out.extend_from_slice(&(y as f32).to_le_bytes());
    }
    out
}

/// Fritsch–Carlson monotone-preserving derivatives at each knot (`zensim::score_math::pchip_derivs`).
pub fn pchip_derivs(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    assert_eq!(ys.len(), n);
    assert!(n >= 2);
    if n == 2 {
        let s = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        return vec![s, s];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut s = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let hk = xs[k + 1] - xs[k];
        h.push(hk);
        s.push((ys[k + 1] - ys[k]) / hk);
    }
    let mut d = vec![0.0_f64; n];
    for k in 1..n - 1 {
        if s[k - 1] * s[k] <= 0.0 {
            d[k] = 0.0;
        } else {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            d[k] = (w1 + w2) / (w1 / s[k - 1] + w2 / s[k]);
        }
    }
    d[0] = pchip_endpoint(h[0], h[1], s[0], s[1]);
    d[n - 1] = pchip_endpoint(h[n - 2], h[n - 3], s[n - 2], s[n - 3]);
    d
}

fn pchip_endpoint(h0: f64, h1: f64, s0: f64, s1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
    if d * s0 <= 0.0 {
        0.0
    } else if s0 * s1 <= 0.0 && d.abs() > 3.0 * s0.abs() {
        3.0 * s0
    } else {
        d
    }
}

/// Evaluate output-calibration PCHIP spline capped at `100.0` (`zensim::score_math::pchip_eval_capped`).
pub fn pchip_eval_capped(x: f64, xs: &[f64], ys: &[f64], derivs: &[f64]) -> f64 {
    let n = xs.len();
    assert!(n >= 2 && ys.len() == n && derivs.len() == n);
    if !x.is_finite() {
        return x;
    }
    if x <= xs[0] {
        let floor = ys[0] - (ys[n - 1] - ys[0]);
        return (ys[0] + derivs[0] * (x - xs[0])).max(floor);
    }
    if x >= xs[n - 1] {
        return (ys[n - 1] + derivs[n - 1] * (x - xs[n - 1])).min(100.0);
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h = xs[hi] - xs[lo];
    let t = (x - xs[lo]) / h;
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let t2 = t * t;
    let h00 = (1.0 + 2.0 * t) * omt2;
    let h10 = t * omt2;
    let h01 = t2 * (3.0 - 2.0 * t);
    let h11 = t2 * (t - 1.0);
    (h00 * ys[lo] + h10 * h * derivs[lo] + h01 * ys[hi] + h11 * h * derivs[hi]).min(100.0)
}

fn score_synthetic(features: &[[Features; 3]; 5], variant: Variant) -> f64 {
    let mut units = [0.0; 4];
    for (s, scale) in features[..variant.scales()].iter().enumerate() {
        for (c, f) in scale.iter().enumerate() {
            let w = [0.85, 1.0, 0.65][c] * [1.0, 0.85, 0.7, 0.55, 0.4][s];
            units[0] += w * (f[0] + f[3] + 0.5 * f[13] + f[17] + f[27] + f[35] + f[38] + f[44]);
            units[1] += w * (f[5] + f[9] + f[14] + f[18] + f[25] + f[37] + f[39] + f[45]);
            units[2] += w
                * (f[7]
                    + f[10]
                    + f[11]
                    + f[12]
                    + f[15]
                    + f[16]
                    + f[30]
                    + f[36]
                    + f[41]
                    + f[42]
                    + f[43]);
            units[3] += w
                * (f[4]
                    + f[6]
                    + f[8]
                    + f[19]
                    + f[20]
                    + f[21]
                    + f[22]
                    + f[23]
                    + f[26]
                    + f[29]
                    + f[32]
                    + f[33]
                    + f[34]
                    + f[40]
                    + f[46]
                    + f[47]);
        }
    }
    let damage = units[0].max(units[1]) + units[2].max(units[3]);
    const X: [f64; 4] = [0.0, 0.125, 0.5, 1.5];
    const Y: [f64; 4] = [100.0, 90.0, 55.0, 0.0];
    const D: [f64; 4] = [
        -230.0 / 3.0,
        -6720.0 / 79.0,
        -101640.0 / 1411.0,
        -895.0 / 33.0,
    ];
    pchip_eval_capped(damage, &X, &Y, &D).clamp(0.0, 100.0)
}

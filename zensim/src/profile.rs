//! Named metric profiles.
//!
//! Each [`ZensimProfile`] variant selects a named model slot. [`ZensimProfile::latest`]
//! returns the general-purpose default ([`ZensimProfile::A`], `zensim-a`) and
//! [`ZensimProfile::codec_target`] selects the fast codec-tuning profile
//! ([`ZensimProfile::B`], `zensim-b`). Pin the crate version and bake hash for
//! reproducibility; a profile name alone does not freeze its coefficients or
//! calibration.

/// Named metric profile. Pin the crate revision and bake hash to freeze scores. Variants may be removed in future
/// major (or minor-for-0.x) version bumps.
// `PartialEq`/`Eq`/`Hash` are hand-written below (not derived): the
// `Custom` variant holds `&'static ProfileParams`, and `ProfileParams`
// contains `f64` fields (not `Eq`) plus fn-pointer bake slots, so a
// derive would not compile. The manual impls compare named variants by
// discriminant and `Custom` profiles by `(params-pointer, name)` identity.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum ZensimProfile {
    /// **`A` — general-purpose profile (`zensim-a`), returned by [`Self::latest`]
    /// and [`Self::latest_preview`].** Adopted on 2026-11-04 (research name `mixF3`).
    ///
    /// A monotone ZNPR v3 H128 MLP with full-resolution chroma signals over 492
    /// revision-7 damage features and 492 fragility products (`fx2`), every damage
    /// input entering with non-negative weight, calibrated via a monotone PCHIP
    /// output spline (`identity = 100.0`).
    A,
    /// Preview v0.1 — linear-weights profile (no MLP). 344k synthetic
    /// pairs, 5-fold CV SROCC = 0.9936. Uses the [`WEIGHTS_PREVIEW_V0_1`]
    /// coefficients with the classic `100 − 18·d^0.7` score mapping.
    ///
    /// Retained for backwards-compatibility: this variant shipped in the
    /// published zensim 0.1.x / 0.2.x line with the same weights and
    /// mapping. Scores match those releases closely but not bit-exactly:
    /// kernel-fusion and summation-order changes since 0.2.7 shift
    /// ≥ 64px scores by ~1e-3..1.5e-2 units (measured, synthetic probes),
    /// and sub-64px inputs now reflect-pad (substantially different — and
    /// better-behaved — scores below 64px). For new code prefer
    /// [`Self::A`] (general) or [`Self::B`] (codec target).
    PreviewV0_1,
    /// Preview v0.2. Concordance-filtered 218k pairs, Nelder-Mead SROCC=0.9960.
    /// Linear-weights profile, no MLP forward pass. The historical
    /// stable default — `latest()` returned this through zensim 0.2.x.
    PreviewV0_2,
    /// **`B` — fast codec-tuning profile (`zensim-b`), returned by
    /// [`Self::codec_target`].**
    ///
    /// A certified-monotone ZNPR v3 MLP + calibrated PCHIP output spline over
    /// 288 `RefMoments2` features (144 base + 144 gradient-fragility `fx2`
    /// products): 2-moment `11×11` luma (`Y`) box-ring features at scales 0–1
    /// paired with zero-ring cross-channel luma-masked `2×2` Haar chroma on
    /// `X, B`, plus 3-channel `XYB` 2-moment features at scales 2–3 (`0` `x²`
    /// blurs, `0` per-pixel `sqrt`, `1.484` `bc` blurs/px in warm reference-cached
    /// encoder loops). Scores both SDR and HDR (`Zensim::compute_hdr` at 203 cd/m²
    /// BT.2408 reference white).
    B,
    /// **`C` — generation-C SDR profile (external name `zensim-c`), the
    /// SOTA-944 campaign's wave-11 candidate. The September 7 dense bake
    /// declares 667 feature IDs from the folded/append/append2 families.
    /// It preserves the trained function; extraction uses the canonical
    /// training activity variant. Earlier pixel scores used a different
    /// BANDVIS variant; see `benchmarks/feature_plan_cleanup_2026-09-07.md`.
    ///
    /// Headline panel (bake_verdict `--regime 944`, committed verdict):
    /// CID22 0.8867, KonJND |0.4988|, LIVE 0.9604, CSIQ 0.9331, nonphoto
    /// 0.9251, imazen26 0.9215, HF-NL per-ref 0.7334, dial monotonicity
    /// 99.32% / 0.0% tied **in dial units** (the first packaged 944 cell
    /// to hold the ≥93% dial bar), M3a coherence 0.862 (GOLD ≥0.85),
    /// corruption via the *companion head* `corrhead944_s13` (pass_q20
    /// 0.793 — the 944 dial's own corruption ordering is broken by
    /// design; the head is the owner). Balanced-profile floors 7/8 (the
    /// miss: CID22 B9 band tail 0.139 vs ≥0.15). vs [`Self::B`]: `C`
    /// takes CID22/nonphoto/LIVE/dial-mono/M3a and carries the
    /// corruption head; `B` keeps KonJND (0.519 vs 0.499) and HF-NL
    /// per-ref (0.825 vs 0.733). **`B` remains the default /
    /// [`Self::codec_target`].** Known honest caveat: G-RANGE FAILs on
    /// the CID22-val anchor domain (4.50% above-knot raw mass; near-top
    /// saturation — anchor-densification lever registered, untested).
    ///
    /// **Scoring contract.** [`Zensim::compute`](crate::Zensim::compute)
    /// derives extraction from the bake's declared IDs. Cached identity-layout
    /// rows can be scored with [`crate::score_features_with_profile`]. Both
    /// paths execute the same head and calibration. The candidate profile
    /// enables `feature-regime-v2` automatically.
    /// **SDR model.** HDR (absolute-luminance) content fed through the
    /// PU-linear entries ([`Zensim::compute_pu_linear`](crate::Zensim::compute_pu_linear),
    /// its planar variant and descriptor-HDR `compute`) routes to the
    /// [`Self::CHdr`] weights automatically (since 2026-10-11): one profile,
    /// two domains, results tagged `C`. Before
    /// that, those entries scored HDR input with C's own SDR bake, outside its
    /// training domain.
    ///
    /// Full provenance, training data shas, exact reproduction chain
    /// and verification gates: `docs/PROFILE_C_REPRODUCTION_2026-08-05.md`
    /// and the mapping table in `docs/CODEC_TARGET_METRIC.md`.
    #[cfg(feature = "candidate-profiles")]
    C,
    /// **`CHdr` — generation-C HDR profile (external name `zensim-c-hdr`),
    /// FROZEN 2026-08-29.** Internal `HDR944_L1T1_s4005_hfpack`
    /// ("aurora-anchor"), the HDR-lane freeze battery winner (route-panel
    /// judged; records: `benchmarks/hdr944_retrain_wave_2026-08-28.md`
    /// FREEZE EXECUTED). The September 7 dense bake declares 697 IDs.
    /// HDR feature extraction uses the same ID-derived plan; **HDR
    /// content only** — SDR content routes to [`Self::C`], and `C` fed
    /// nits through the PU-linear entries scores with these weights.
    /// `CHdr` is the PU21 HDR candidate-of-record.
    #[cfg(feature = "candidate-profiles")]
    CHdr,
    /// **`D` — the FAST SDR profile (external name `zensim-d`).** A
    /// linear bake with 28 declared feature IDs from the basic family.
    /// The serving planner skips unread families and retains the Peaks
    /// scratch policy, whose working set is smaller than raw Off mode.
    /// Historical raw-extraction speed measurements in
    /// `benchmarks/era2_fast_profile_subset_2026-08-31.md` are not timings of
    /// today's complete scoring call. Current controls are recorded in
    /// `benchmarks/feature_plan_cleanup_2026-09-07.md`.
    ///
    /// **Quality: within 0.019 CID22 of [`Self::B`]** (0.8634 vs 0.8821),
    /// and **beats `B` on within-image ranking on 6 of 8 canonical
    /// corpora** — including HF near-lossless, where `B` ranks 21 % of
    /// reference ladders backwards and `D` ranks 0 %. KonJND
    /// |SROCC| is **0.5332** on the JPEG-504 ruler (the registry-correct
    /// one; a diluted 1,008-ref file some tooling defaults to reads 0.4462
    /// and inverts this comparison — see
    /// `benchmarks/add156_ship_audit_2026-08-31.md` D2). Dial panel is
    /// fully green (monotonicity 98.5 %, 0 % tied, G-DYN 85.5 vs `B`'s
    /// 86.1) and its near-lossless ceiling reaches *higher* than `B`'s
    /// (dial 90.96 vs 85.29 at q100 on a real jpeg ladder).
    ///
    /// **Honest gaps, none of them silently patched:**
    /// - **No comprehensive OOD guard.** Ships with the free, rank-exact
    ///   spline-TOP extension only (fixes the 100 %-above-knot
    ///   HF-near-lossless failure for zero rank cost); it does **not**
    ///   carry the winsor feature-bounds guard `B` has, so
    ///   `bake_dial_refit gate` (G-RANGE) still fails on out-of-distribution
    ///   corpora (PIPAL, imazen26, nonphoto, LIVE, CSIQ, KADID, TID — 6 of
    ///   14 corpora at the time of the audit). Adding the winsor guard
    ///   trades away real rank (LIVE/KADID/TID) and is a **user-gated**
    ///   decision this profile deliberately does not make for you — see
    ///   `benchmarks/add156_d7_ood_guard_2026-08-31.pointer.md`.
    /// - **The 28 coefficients are a 400-sweep solver truncation**, not the
    ///   lasso optimum at convergence (26 coefficients; `max|w_conv −
    ///   w_400|` ≈ 55 % of the largest coefficient). *(The companion gap —
    ///   no embedded `zentrain.repro` — was CLOSED by the 2026-09-05 dial
    ///   flip: this bake carries one, and `benchmarks/d_id100_2026-09-04.md`
    ///   §1 byte-reproduces both steps of the chain.)*
    /// - **No companion corruption head** — the corruption-ordering gate is
    ///   `ABSENT` for this profile, not measured-and-passing.
    /// - **SDR content only** — structurally, like [`Self::C`]; route HDR
    ///   content via [`Zensim::compute_hdr`](crate::Zensim::compute_hdr) on [`Self::A`] or [`Self::B`].
    ///
    /// **Default-build behaviour: `feature-regime-v2` is default-on since
    /// 2026-09-01** (`benchmarks/profile_d_notax_2026-09-01.md`, the gating-
    /// tax removal), so a plain `cargo add zensim` build reaches the fold's
    /// `156`-class speed for `D` with no extra feature flag —
    /// `Zensim::new(ZensimProfile::D)` sets `Zensim::with_engine` /
    /// `Zensim::with_unread_feature_skipping` (both still `#[doc(hidden)]`,
    /// internal knobs) automatically. Only a build compiled with
    /// `--no-default-features` (and no explicit re-add of
    /// `feature-regime-v2`) falls back: `D` still scores correctly via the
    /// ordinary buffered walk, at the SAME per-pixel cost as `B` (it still
    /// extracts the full 372-feature vector; only the forward pass is
    /// smaller) — a `B`-class dial with `D`'s ranking properties, not the
    /// `156`-class speed. Both cases MEASURED in
    /// `benchmarks/profile_d_and_published_speed_2026-09-01.md` and
    /// `benchmarks/profile_d_notax_2026-09-01.md`.
    ///
    /// **DIAL ERA v2 — user-decided default flip, 2026-09-05.** `D`'s bake
    /// changed from `d_sdr_add156_dense_dial_2026-08-31.bin` to
    /// `d_sdr_add156_id100_negrich_dial_2026-09-05.bin`. **The forward pass
    /// is byte-identical** (both strip to the same weight bytes, sha256
    /// `330d8c09…`), so RANK and SPEED do not move: bit-identical pooled
    /// SROCC on 11 of 14 canonical corpora and within a monotone remap's
    /// tie-make/break residue on the other three (`kadid` −1.3e-7, `live`
    /// +5.8e-7, `tid` +7.9e-6). Only the output-calibration spline differs,
    /// and **absolute dial values shift at both ends**:
    ///
    /// | | era-1 | era-2 (this bake) |
    /// |---|--:|--:|
    /// | identity (a perfect copy) | 96.1157 | **100.0000** |
    /// | dial-grid max / p95 | 96.049 / 95.284 | 99.380 / 95.518 |
    /// | dial-grid min / p5 | −12.204 / 9.517 | −57.172 / 8.833 |
    /// | reach (max − min) | 108.252 | 156.552 |
    /// | deepest negative-probe row | −100.000 | −213.149 |
    /// | grid cells above identity | 0 | 0 |
    /// | monotonicity / tied | 0.9847 / 0.0000 | 0.9847 / 0.0000 |
    ///
    /// So **every stored `zensim-d` dial number predates this change and is
    /// on the era-1 dial** — re-read, do not rescale (the remap is a PCHIP
    /// spline, not an affine). Rankings and orderings computed from `D` are
    /// unaffected. On the addressability gate
    /// (`benchmarks/dial_addressability_gate_2026-09-04.md`) this takes `D`
    /// from CONTRACT 5/6 (failing C5, identity) to **6/6**, and from
    /// REGRESSION 2/9 to **7/9** against the `peer_ssim2` bars; `A7` and
    /// `A9` still fail for structural reasons derived in
    /// `benchmarks/d_id100_2026-09-04.md` §7.1, not for want of tuning.
    /// This bake also carries an embedded `zentrain.repro` block, which the
    /// era-1 one did not — closing the `freeze_check` byte-repro row.
    ///
    /// Full audit, corrections, and reproduction:
    /// `benchmarks/add156_ship_audit_2026-08-31.md`,
    /// `benchmarks/era2_fast_profile_subset_2026-08-31.md`,
    /// `benchmarks/d_id100_2026-09-04.md`,
    /// `benchmarks/d_ship_flip_2026-09-05.md`, and the mapping table in
    /// `docs/CODEC_TARGET_METRIC.md`.
    #[cfg(feature = "candidate-profiles")]
    D,
    /// **Externally-defined profile** — an escape hatch for profiles
    /// constructed outside this crate (for example the unpublished
    /// `zensim-experimental` crate, which preserves the historical
    /// research bakes off the published download). Build the parameters
    /// with [`ProfileParams::builder`] from a bake's bytes, promote them
    /// to `'static` (e.g. via a `OnceLock`), then wrap them here.
    ///
    /// `params` drives the full scoring runtime exactly as a built-in
    /// variant's does — every head / spline / per-codec-calibration
    /// behaviour lives in the bake bytes, so a `Custom` profile is
    /// bit-identical to the equivalent built-in. `name` is the display
    /// string returned by [`Self::name`] / [`Display`](core::fmt::Display).
    ///
    /// Gated behind the non-default `custom-profiles` feature — the
    /// `zensim-experimental` crate enables it; default builds don't carry
    /// this variant (or the [`ProfileParams::builder`] machinery).
    #[cfg(feature = "custom-profiles")]
    Custom {
        /// Profile parameters: weights, bake bytes, and dispositions.
        params: &'static ProfileParams,
        /// Display name, e.g. `"zensim-experimental-tuner-v4"`.
        name: &'static str,
    },
    /// **INTERNAL — legacy 228-weight linear scoring, no MLP head.**
    /// Tags results from the doc-hidden research/feature-extraction entry
    /// points `compute_zensim_with_config` and
    /// `compute_zensim_with_ref_and_config`, which score via a plain
    /// `dot(features, WEIGHTS_PREVIEW_V0_2)` distance (the caller-supplied
    /// [`crate::ZensimConfig`] drives blur/scale/masking knobs directly) and
    /// never run an MLP forward pass. This is **not** the same pipeline as
    /// [`Self::A`] (MLP-scored) — the tag exists purely so
    /// `ZensimResult::profile()` never claims an MLP-scored result for a
    /// linear-only computation. Gated behind the same `training`/`test` cfg
    /// as the two functions above; default builds never construct or
    /// observe this variant.
    ///
    /// Declared LAST (after `Custom`) so enabling this variant's cfg
    /// (`training`/`test`) never shifts `Custom`'s discriminant when
    /// `custom-profiles` is also enabled — see
    /// `enum_no_repr_variant_discriminant_changed` in
    /// `cargo semver-checks`.
    #[cfg(any(feature = "training", test))]
    #[doc(hidden)]
    LegacyLinearV0_2,
}

impl ZensimProfile {
    /// Current general-purpose default profile: [`Self::A`] (`zensim-a`).
    /// Pin the crate version and bake hash when reproducing exact scores.
    pub const fn latest_preview() -> Self {
        Self::A
    }

    /// Latest recommended general-purpose profile: [`Self::A`] (`zensim-a`).
    pub fn latest() -> Self {
        Self::A
    }

    /// Canonical codec-target profile: [`Self::B`] (`zensim-b`).
    /// Codec callers use this alias so owner-approved model rotations flow
    /// through without changing their profile selection.
    pub const fn codec_target() -> Self {
        Self::B
    }

    /// The profile's declared JND side output, if calibrated to its current bake.
    ///
    /// ```
    /// use zensim::ZensimProfile;
    /// assert!(ZensimProfile::B.jnd_map().is_none());
    /// ```
    pub fn jnd_map(&self) -> Option<crate::JndMap> {
        None
    }

    /// Canonical name string, e.g. `"zensim-a"` or `"zensim-b"`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::A => "zensim-a",
            Self::PreviewV0_1 => "zensim-preview-v0.1",
            Self::PreviewV0_2 => "zensim-preview-v0.2",
            Self::B => "zensim-b",
            #[cfg(feature = "candidate-profiles")]
            Self::C => "zensim-c",
            #[cfg(feature = "candidate-profiles")]
            Self::CHdr => "zensim-c-hdr",
            #[cfg(feature = "candidate-profiles")]
            Self::D => "zensim-d",
            #[cfg(any(feature = "training", test))]
            Self::LegacyLinearV0_2 => "zensim-legacy-linear-v0.2",
            #[cfg(feature = "custom-profiles")]
            Self::Custom { name, .. } => name,
        }
    }

    /// Internal parameters for the ABSOLUTE-LUMINANCE (PU-linear) entry points.
    /// [`ZensimProfile::C`] fed nits scores with the `CHdr` weights, bit for
    /// bit what `CHdr` returns through the same entry, while the result keeps
    /// the `C` tag.
    pub(crate) fn params_pu_linear(&self) -> &'static ProfileParams {
        match self {
            #[cfg(feature = "candidate-profiles")]
            Self::C => &PROFILE_C_HDR,
            _ => self.params(),
        }
    }

    /// Internal parameters for this profile.
    pub(crate) fn params(&self) -> &'static ProfileParams {
        match self {
            Self::A => &PROFILE_A,
            Self::PreviewV0_1 => &PROFILE_PREVIEW_V0_1,
            Self::PreviewV0_2 => &PROFILE_PREVIEW_V0_2,
            Self::B => &PROFILE_B,
            #[cfg(feature = "candidate-profiles")]
            Self::C => &PROFILE_C,
            #[cfg(feature = "candidate-profiles")]
            Self::CHdr => &PROFILE_C_HDR,
            #[cfg(feature = "candidate-profiles")]
            Self::D => &PROFILE_D,
            #[cfg(any(feature = "training", test))]
            Self::LegacyLinearV0_2 => &PROFILE_LEGACY_LINEAR_V0_2,
            #[cfg(feature = "custom-profiles")]
            Self::Custom { params, .. } => params,
        }
    }
}

impl core::str::FromStr for ZensimProfile {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "zensim-a" => Ok(Self::A),
            "zensim-b" => Ok(Self::B),
            "zensim-preview-v0.1" => Ok(Self::PreviewV0_1),
            "zensim-preview-v0.2" => Ok(Self::PreviewV0_2),
            #[cfg(feature = "candidate-profiles")]
            "zensim-c" => Ok(Self::C),
            #[cfg(feature = "candidate-profiles")]
            "zensim-c-hdr" => Ok(Self::CHdr),
            #[cfg(feature = "candidate-profiles")]
            "zensim-d" => Ok(Self::D),
            #[cfg(any(feature = "training", test))]
            "zensim-legacy-linear-v0.2" => Ok(Self::LegacyLinearV0_2),
            _ => Err("unknown zensim profile"),
        }
    }
}

impl ProfileParams {
    /// Every bake whose forward pass consumes the v1-layout feature vector:
    /// the primary, the optional D2 secondary, and the optional ensemble
    /// classifier. Used by the fold engine's per-profile weight-skipping to
    /// take the UNION of what the profile actually reads — missing one would
    /// silently skip a family a live consumer still looks at.
    #[cfg_attr(not(feature = "feature-regime-v2"), allow(dead_code))]
    pub(crate) fn scoring_bake_bytes(&self) -> impl Iterator<Item = &'static [u8]> + '_ {
        [
            self.mlp_bytes,
            self.mlp_bytes_b3,
            self.ensemble_classifier_bytes,
        ]
        .into_iter()
        .flatten()
        .map(|f| f())
    }
}

impl core::fmt::Display for ZensimProfile {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

// Hand-written equality/hashing (see the note on the enum). Named
// (fieldless) variants compare by discriminant; a `Custom` profile is
// equal only to another `Custom` with the same `params` pointer AND the
// same `name`, and is never equal to a named variant.
impl PartialEq for ZensimProfile {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            #[cfg(feature = "custom-profiles")]
            (
                ZensimProfile::Custom {
                    params: a,
                    name: na,
                },
                ZensimProfile::Custom {
                    params: b,
                    name: nb,
                },
            ) => core::ptr::eq(*a, *b) && na == nb,
            #[cfg(feature = "custom-profiles")]
            (ZensimProfile::Custom { .. }, _) | (_, ZensimProfile::Custom { .. }) => false,
            _ => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }
}

impl Eq for ZensimProfile {}

impl core::hash::Hash for ZensimProfile {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        #[cfg(feature = "custom-profiles")]
        if let ZensimProfile::Custom { params, name } = self {
            (*params as *const ProfileParams as usize).hash(state);
            name.hash(state);
        }
    }
}

/// Internal struct holding everything needed to compute scores for a profile.
///
/// Each parameter's effect on computation path and performance is documented
/// on the corresponding field of `ZensimConfig` in `metric.rs`.
#[cfg_attr(not(feature = "training"), allow(dead_code))]
#[derive(Debug)]
#[non_exhaustive]
pub struct ProfileParams {
    /// Scoring weights (one per feature, length = `FEATURES_PER_SCALE * num_scales`).
    /// Empty `&[]` for MLP-scored profiles (the bake bytes live in a
    /// crate-private `mlp_bytes` field accessed via the profile API).
    pub weights: &'static [f64],
    /// Box blur radius at scale 0 (kernel width = `2 * radius + 1`).
    pub blur_radius: usize,
    /// Number of iterated box blur passes (1 = rectangular, 3 ≈ Gaussian).
    pub blur_passes: u8,
    /// Number of pyramid scales (typically 4).
    pub num_scales: usize,
    /// Score mapping coefficient A in `100 - A × d^B`. **Ignored when
    /// [`Self::skip_score_mapping`] is `true` (the bake is already
    /// MCOS-calibrated).**
    pub score_mapping_a: f64,
    /// Score mapping exponent B in `100 - A × d^B`. **Ignored when
    /// [`Self::skip_score_mapping`] is `true`.**
    pub score_mapping_b: f64,
    /// When `true`, the MLP bake's raw output is returned **directly**
    /// as the final score (no `100 − A·d^B` transform). This is correct
    /// for V0_5+ bakes, which are affine-calibrated to the
    /// MCOS-aligned 0–100 scale during baking. Set `false` for V0_1 /
    /// V0_2 linear profiles whose raw output is a distance.
    pub skip_score_mapping: bool,
    /// MLP scorer for non-linear profiles. When `Some`, the scoring
    /// path replaces the linear `dot(features, weights)` with a forward
    /// pass through the MLP loaded from these bytes (`ZNPK` v1 format).
    /// `None` for V0_1 / V0_2 — they keep the classic linear path.
    ///
    /// Stored as a function pointer rather than `&'static [u8]` so the
    /// bytes can be lazily baked at first use (V0_4 placeholder is built
    /// at runtime from `WEIGHTS_PREVIEW_V0_2`; trained bakes will move
    /// to a `static` byte array once the training pipeline lands).
    pub(crate) mlp_bytes: Option<fn() -> &'static [u8]>,

    /// Optional **secondary** MLP bake for D2-style multi-output ensembles
    /// (V_20 input-shaping B3 specialist). When `Some`, the runtime forwards
    /// both `mlp_bytes` and `mlp_bytes_b3` and mixes their RAW outputs at
    /// `mlp_primary_mix` weight before the score-mapping step. The secondary
    /// bake MUST be affine-calibrated to the primary's output scale (use
    /// `zensim-validate/bin/affine_calibrate`). Both bakes MUST share
    /// `n_inputs` — their forward path runs over the same 228-feature
    /// vector; `feature_transforms` metadata is per-bake so the primary
    /// can be untransformed while the secondary applies V_20-style
    /// per-feature shaping.
    ///
    /// `None` (default for V_18 ship and earlier) keeps the single-bake
    /// path with zero overhead.
    pub(crate) mlp_bytes_b3: Option<fn() -> &'static [u8]>,

    /// Mix weight on the **primary** bake (`mlp_bytes`). The secondary
    /// gets `1.0 - mlp_primary_mix`. Only used when `mlp_bytes_b3` is
    /// `Some`. Per the D2 design doc, α = 0.7 gives CID22 B3 +0.080
    /// at aggregate −0.004 vs V_18 ship alone. α = 0.8 gives B3 +0.052
    /// at aggregate match.
    pub(crate) mlp_primary_mix: f32,

    /// When `true`, the runtime computes the **extended-features**
    /// block (228 → 300 features — adds 72 masked features) per pair
    /// via `Zensim::compute_extended_features`. Required when the
    /// profile's MLP bake has `n_inputs > 228`. Default `false` keeps
    /// the V_18 / V_20 IS 228-feature fast path.
    ///
    /// The masking pass reuses the already-computed flatness map, so
    /// extended-features overhead is moderate (~10–30 % per-pair compute
    /// vs standard). Distinct from `compute_iw_features` which adds
    /// a separate weighted pool (more expensive).
    ///
    /// Added 2026-05-15 to enable V_20 extended-shaping profile
    /// (PreviewV0_5_Extended at 300-feat input) after the V_20a IW
    /// (372-feat) path was falsified for CID22 transfer.
    pub extended_features: bool,

    /// When `true`, the runtime also computes the **IW pool** block
    /// (300 → 372 features — adds 72 IW-weighted features per Wang &
    /// Li 2011). Implies `extended_features = true` for the standard
    /// IW layout. Default `false`.
    ///
    /// **Note**: setting this for a shipping profile is currently
    /// discouraged — V_20a IW bakes catastrophically failed CID22
    /// transfer (Z-RMSE 0.869 vs V_18's 0.455 at k=1; near-random at
    /// k=8). Reserved for research bakes that need full 372-input
    /// scoring through the standard runtime.
    pub compute_iw_features: bool,

    /// When `true`, the final score is wrapped through a logistic
    /// soft-clamp `100 / (1 + exp(-(raw - 50) / 20))` instead of the
    /// hard `raw.clamp(0, 100)`. Preserves rank ordering at the
    /// extremes (no ties → SROCC stays defined when V_20+ multi-bake
    /// mixes extrapolate below 0 or above 100).
    ///
    /// The soft-clamp is a no-op in the `[5, 95]` range (output differs
    /// from input by less than 1.5 units at the band centers); it only
    /// reshapes the tails. Cost: one `exp` per score (~1 ns).
    ///
    /// Use on profiles that mix bakes of different shapes or that
    /// extrapolate outside training distribution. PreviewV0_4 (V_18 +
    /// V_20 IS multi-bake) ships with this `true` — the V_20 IS B3
    /// specialist's raw output extends past 100 on some pairs after
    /// the linear mix, and the hard clamp was creating tie blocks
    /// that collapsed SROCC to 0 on TID B0/B1 pairs.
    ///
    /// Default `false` keeps the hard-clamp legacy semantics for
    /// the V_18 ship lineage and earlier profiles.
    ///
    /// Added 2026-05-16 (T3.2). See zensim/CLAUDE.md `V_20 input-shaping
    /// learnings > Soft-clamp the multi-bake output` for the design rationale.
    pub soft_clamp_score: bool,

    /// EXP-CROSS-CODEC-V10 (2026-05-20): when `true`, the final score
    /// is returned **without clamping or soft-clamping** — the
    /// PCHIP spline's linear extrapolation past the knot endpoints
    /// flows through to the user. V10 profiles set this so the
    /// score-space dial can dip below 0 for "pathological /
    /// unreasonable" codec output (worst codec at q=0, butter > 12)
    /// rather than collapsing into a tie block at 0.
    ///
    /// When set, `soft_clamp_score` is ignored. Default `false`
    /// preserves legacy [0, 100] semantics for V9 and earlier
    /// profiles whose splines/anchors only span [0, 100].
    pub extrapolate_score: bool,

    /// **Correct-by-construction bounded squash** for *linear*
    /// (`mlp_bytes == None`) profiles. When `true`, the final score is
    /// `100 · exp(−(a/100) · d^b)` of the non-negative-weight feature
    /// distance `d = Σ wᵢ fᵢ` (with `a = score_mapping_a`, `b =
    /// score_mapping_b`), instead of the legacy `100 − a·d^b`.
    ///
    /// Because every feature is a non-negative dissimilarity
    /// (`fᵢ ≥ 0`, `= 0` iff locally identical) and the V0_2 weights are
    /// all non-negative, `d ≥ 0` with `d = 0` iff identical. The squash
    /// `S(d) = exp(−k·d^b)` is strictly decreasing on `[0, ∞)`,
    /// `S(0) = 1`, `S → 0`. Composing them gives a score that is
    /// **bounded `[0, 100]`, equal to 100 iff identical (its unique
    /// global maximum), and monotone non-increasing in every error
    /// feature — all by construction, on the entire input domain**
    /// (including content far off the training manifold). It is a
    /// strictly-monotone transform of `d`, so SROCC is identical to the
    /// legacy `100 − a·d^b` mapping; only the unbounded-below tail and
    /// mid-range scale differ. See
    /// `docs/METRIC_INVARIANTS_MECHANISM_AND_REDESIGN_2026-05-26.md` §4.
    ///
    /// Ignored on MLP profiles (`mlp_bytes.is_some()`), whose
    /// correct-by-construction form requires a monotone architecture
    /// (the larger follow-on in §5 of that doc). Default `false`.
    pub bounded_squash: bool,

    /// **Ensemble routing classifier** — when `Some`, the runtime
    /// loads the classifier bake, forwards the feature vector through
    /// it, and routes to either `mlp_bytes` (the balanced/primary
    /// bake) or `mlp_bytes_compression` (the alternative bake) based
    /// on the classifier's sign.
    ///
    /// The classifier is a small (372 → 64 → 1 or 300 → 64 → 1) MLP
    /// trained to predict `is_compression_corpus` on the canonical
    /// 5-corpus held-out set. Its output is a pre-sigmoid logit;
    /// `logit > 0` (i.e. `sigmoid(logit) > 0.5`) routes the pair to
    /// the compression bake.
    ///
    /// `None` (default) keeps the single-bake (`mlp_bytes`) forward
    /// path; `mlp_bytes_compression` is ignored.
    ///
    /// Added 2026-05-18 for PreviewV0_5Ensemble. The ensemble bake +
    /// classifier together produce per-corpus SROCC at or near
    /// `max(balanced, compression)` on every canonical corpus while
    /// staying within the compression-trail § A.10 gate's −0.10
    /// synthetic tolerance vs the balanced ship. See
    /// `benchmarks/exp_ensemble_v05_eval_2026-05-18.md`.
    pub(crate) ensemble_classifier_bytes: Option<fn() -> &'static [u8]>,

    /// Alternative MLP bake routed to when the classifier (see
    /// `ensemble_classifier_bytes`) outputs a positive logit. The
    /// "compression-trail" bake in the production setup; called
    /// secondary here to avoid name conflicts with the existing
    /// `mlp_bytes_b3` D2-style ensemble slot (which mixes RAW
    /// outputs linearly rather than routing).
    ///
    /// Ignored when `ensemble_classifier_bytes` is `None`. Both
    /// bakes MUST accept the same input-feature shape (typically
    /// 300 features in the V0_5 generation).
    ///
    /// Added 2026-05-18.
    pub(crate) mlp_bytes_compression: Option<fn() -> &'static [u8]>,
}

#[cfg(feature = "training")]
impl ProfileParams {
    /// Create custom params for weight training/exploration.
    ///
    /// MLP scoring is disabled (`mlp_bytes = None`) for custom params;
    /// research-side MLP exploration goes through `zensim-validate`'s
    /// `--algorithm mlp` arm instead.
    pub fn custom(
        weights: &'static [f64],
        blur_radius: usize,
        blur_passes: u8,
        num_scales: usize,
        score_mapping_a: f64,
        score_mapping_b: f64,
    ) -> Self {
        Self {
            weights,
            blur_radius,
            blur_passes,
            num_scales,
            score_mapping_a,
            score_mapping_b,
            // Custom training params get the legacy distance-to-score mapping
            // (V0_2 semantics). V0_8+ pre-calibrated bakes set the flag in
            // their static `ProfileParams` definitions.
            skip_score_mapping: false,
            mlp_bytes: None,
            mlp_bytes_b3: None,
            mlp_primary_mix: 1.0,
            extended_features: false,
            compute_iw_features: false,
            soft_clamp_score: false,
            extrapolate_score: false,
            bounded_squash: false,
            ensemble_classifier_bytes: None,
            mlp_bytes_compression: None,
        }
    }
}

#[cfg(feature = "custom-profiles")]
impl ProfileParams {
    /// Start building a custom [`ProfileParams`] for use with
    /// [`ZensimProfile::Custom`].
    ///
    /// This is the supported extension point for profiles defined outside
    /// this crate (e.g. the unpublished `zensim-experimental` crate, which
    /// preserves the historical research bakes). Defaults match the linear
    /// baseline backed by [`WEIGHTS_PREVIEW_V0_2`] (`blur_radius = 5`,
    /// `blur_passes = 1`, `num_scales = 4`, score mapping `100 − 18·d^0.7`,
    /// all dispositions off, no MLP). Override only what differs:
    ///
    /// ```
    /// use zensim::profile::ProfileParams;
    /// fn my_bake() -> &'static [u8] { include_bytes!("../weights/rev7_mix_h128_2026-11-03.bin") }
    /// let params = ProfileParams::builder()
    ///     .mlp(my_bake)
    ///     .extended_features(true)
    ///     .compute_iw_features(true)
    ///     .skip_score_mapping(true)
    ///     .extrapolate_score(true)
    ///     .build();
    /// # let _ = params;
    /// ```
    pub fn builder() -> ProfileParamsBuilder {
        ProfileParamsBuilder {
            inner: ProfileParams {
                weights: &WEIGHTS_PREVIEW_V0_2,
                blur_radius: 5,
                blur_passes: 1,
                num_scales: 4,
                bounded_squash: false,
                score_mapping_a: 18.0,
                score_mapping_b: 0.7,
                skip_score_mapping: false,
                mlp_bytes: None,
                mlp_bytes_b3: None,
                mlp_primary_mix: 1.0,
                extended_features: false,
                compute_iw_features: false,
                soft_clamp_score: false,
                extrapolate_score: false,
                ensemble_classifier_bytes: None,
                mlp_bytes_compression: None,
            },
        }
    }
}

/// Builder for a custom [`ProfileParams`]. See [`ProfileParams::builder`].
///
/// Every method takes and returns `self` for chaining; finish with
/// [`build`](Self::build). The bake slots take a `fn() -> &'static [u8]`
/// (typically a tiny wrapper around `include_bytes!`) so the bytes can be
/// embedded by the defining crate and resolved lazily.
#[cfg(feature = "custom-profiles")]
#[derive(Debug)]
pub struct ProfileParamsBuilder {
    inner: ProfileParams,
}

#[cfg(feature = "custom-profiles")]
impl ProfileParamsBuilder {
    /// Linear scoring weights (one per feature). Defaults to the
    /// [`WEIGHTS_PREVIEW_V0_2`] vector; unused on the MLP path but kept
    /// sensible for callers that introspect `params.weights`.
    pub fn weights(mut self, weights: &'static [f64]) -> Self {
        self.inner.weights = weights;
        self
    }

    /// Box-blur radius at scale 0 and the number of iterated passes
    /// (1 = rectangular, 3 ≈ Gaussian). Defaults to `(5, 1)`.
    pub fn blur(mut self, radius: usize, passes: u8) -> Self {
        self.inner.blur_radius = radius;
        self.inner.blur_passes = passes;
        self
    }

    /// Number of pyramid scales. Defaults to 4.
    pub fn num_scales(mut self, num_scales: usize) -> Self {
        self.inner.num_scales = num_scales;
        self
    }

    /// Score-mapping coefficients `A`, `B` in `100 − A·d^B`. Ignored when
    /// [`skip_score_mapping`](Self::skip_score_mapping) is set. Defaults to
    /// `(18.0, 0.7)`.
    pub fn score_mapping(mut self, a: f64, b: f64) -> Self {
        self.inner.score_mapping_a = a;
        self.inner.score_mapping_b = b;
        self
    }

    /// Return the bake's raw (already-calibrated) output directly instead
    /// of applying `100 − A·d^B`. Correct for MCOS/spline-calibrated bakes.
    ///
    /// **Defaults to `false`, and every modern bake needs `true`.** Any bake
    /// carrying a `zentrain.output_calibration_spline` already emits a
    /// calibrated 0–100 score; leaving this `false` composes the legacy
    /// *distance* mapping on top of that spline and drives essentially every
    /// score to exactly `0.0` after the clamp. That combination is
    /// **refused** at scoring time with a
    /// [`ModelForwardFailed`](crate::ZensimError::ModelForwardFailed) naming
    /// this setting, rather than returning the zero (ADD156 ship audit
    /// 2026-08-31, defect D9). Pair it with
    /// [`extrapolate_score(true)`](Self::extrapolate_score) to keep the
    /// negative tail the product contract requires.
    pub fn skip_score_mapping(mut self, v: bool) -> Self {
        self.inner.skip_score_mapping = v;
        self
    }

    /// Use the bounded saturating squash `100·exp(−(A/100)·d^B)` for a
    /// linear (non-MLP) profile. Ignored when an MLP bake is set.
    pub fn bounded_squash(mut self, v: bool) -> Self {
        self.inner.bounded_squash = v;
        self
    }

    /// Primary MLP bake. Switches scoring from the linear dot-product to a
    /// forward pass through the loaded network.
    pub fn mlp(mut self, bytes: fn() -> &'static [u8]) -> Self {
        self.inner.mlp_bytes = Some(bytes);
        self
    }

    /// Secondary (D2-style) MLP bake mixed with the primary at
    /// `primary_mix` weight in raw-output space before score mapping.
    pub fn mlp_secondary(mut self, bytes: fn() -> &'static [u8], primary_mix: f32) -> Self {
        self.inner.mlp_bytes_b3 = Some(bytes);
        self.inner.mlp_primary_mix = primary_mix;
        self
    }

    /// Ensemble routing: a classifier bake whose sign selects between the
    /// primary [`mlp`](Self::mlp) bake (negative logit) and the
    /// `compression` bake (positive logit).
    pub fn ensemble(
        mut self,
        classifier: fn() -> &'static [u8],
        compression: fn() -> &'static [u8],
    ) -> Self {
        self.inner.ensemble_classifier_bytes = Some(classifier);
        self.inner.mlp_bytes_compression = Some(compression);
        self
    }

    /// Compute the extended (228 → 300) masked-feature block. Required for
    /// any bake whose input width exceeds 228.
    pub fn extended_features(mut self, v: bool) -> Self {
        self.inner.extended_features = v;
        self
    }

    /// Compute the IW-pool (300 → 372) feature block (implies extended).
    pub fn compute_iw_features(mut self, v: bool) -> Self {
        self.inner.compute_iw_features = v;
        self
    }

    /// Wrap the final score in a logistic soft-clamp instead of a hard
    /// `clamp(0, 100)` (preserves rank order at the extremes).
    pub fn soft_clamp_score(mut self, v: bool) -> Self {
        self.inner.soft_clamp_score = v;
        self
    }

    /// Return the (spline-extrapolated) score without any clamp, allowing
    /// values below 0 / above 100. Overrides `soft_clamp_score`.
    ///
    /// **Defaults to `false`, which silently deletes the negative tail.**
    /// Inputs worse than the worst codec output are contracted to score
    /// below 0; the default hard clamp pins them all to `0.0` and collapses
    /// their rank into one tie block. Every spline-carrying profile in this
    /// crate sets this `true`.
    pub fn extrapolate_score(mut self, v: bool) -> Self {
        self.inner.extrapolate_score = v;
        self
    }

    /// Finish building.
    pub fn build(self) -> ProfileParams {
        self.inner
    }
}

// --- Profile definitions ---

// `PreviewV0_1` is the linear V0.1 profile published through zensim
// 0.1.x / 0.2.x. Identical to `PROFILE_PREVIEW_V0_2` except for the
// weight vector, so scores match those releases bit-for-bit.
static PROFILE_PREVIEW_V0_1: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_1,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: false,
    mlp_bytes: None,
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: false,
    compute_iw_features: false,
    soft_clamp_score: false,
    extrapolate_score: false,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// `ZensimProfile::PreviewV0_2` params — the plain 228-weight linear V0_2
/// scoring path (no MLP head), published through zensim 0.1.x / 0.2.x.
/// Byte-identical to `PROFILE_LEGACY_LINEAR_V0_2` and to
/// [`ProfileParams::builder`]'s defaults; kept as its own ungated static so
/// the always-available `PreviewV0_2` variant can dispatch to it in every
/// build.
static PROFILE_PREVIEW_V0_2: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_2,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: false,
    mlp_bytes: None,
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: false,
    compute_iw_features: false,
    soft_clamp_score: false,
    extrapolate_score: false,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// `ZensimProfile::A` bake: adopted general-purpose H128 monotone ZNPR v3 MLP
/// (`rev7_mix_h128_2026-11-03.bin`, 24,504 B, sha256 `d5e2a56d…`).
pub(crate) fn mlp_bake_a_general() -> &'static [u8] {
    include_bytes!("../weights/rev7_mix_h128_2026-11-03.bin")
}

/// Generation-A profile params (`ZensimProfile::A`).
static PROFILE_A: ProfileParams = ProfileParams {
    weights: &A_MAP_WEIGHTS,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: true,
    mlp_bytes: Some(mlp_bake_a_general),
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: false,
    compute_iw_features: false,
    soft_clamp_score: false,
    extrapolate_score: true,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// `ZensimProfile::LegacyLinearV0_2` params — the plain 228-weight linear
/// V0_2 scoring path (no MLP head), matching [`ProfileParams::builder`]'s
/// defaults byte-for-byte.
#[cfg(any(feature = "training", test))]
static PROFILE_LEGACY_LINEAR_V0_2: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_2,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: false,
    mlp_bytes: None,
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: false,
    compute_iw_features: false,
    soft_clamp_score: false,
    extrapolate_score: false,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// `ZensimProfile::B` bake: 288-input `RefMoments2` (`UltraFastRefUnifiedS4`)
/// certified-monotone ZNPR v3 MLP + PCHIP output calibration spline
/// (`zensim_b_d1_2026-11-28.bin`, 8,293 B, sha256 `f3af0b7b…`).
pub(crate) fn mlp_bake_b_codec() -> &'static [u8] {
    include_bytes!("../weights/zensim_b_d1_2026-11-28.bin")
}

/// Fast codec-tuning profile params (`ZensimProfile::B`).
static PROFILE_B: ProfileParams = ProfileParams {
    weights: &A_MAP_WEIGHTS,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: true,
    mlp_bytes: Some(mlp_bake_b_codec),
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: false,
    compute_iw_features: false,
    soft_clamp_score: false,
    extrapolate_score: true,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

pub(crate) static A_MAP_WEIGHTS: [f64; 156] = [
    0.0000000000,
    0.0374713114,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0002534408,
    0.0022940503,
    64.5319059554,
    0.0025568180,
    0.0024655971,
    0.0001182877,
    5.0947987726,
    0.6253588192,
    0.0036665038,
    0.0012089836,
    15.7983738285,
    0.0005742272,
    0.0000000000,
    0.5175522882,
    0.0017844759,
    0.0000000000,
    1.3480049939,
    1.4246254310,
    0.0302900947,
    0.0000000000,
    0.0030975336,
    0.0021003750,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0025534968,
    69.2987507117,
    0.0000000000,
    0.0000000000,
    0.0020508776,
    0.0006647708,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0001735594,
    0.0001311405,
    0.0022817212,
    0.0000000000,
    0.0024169014,
    16.1367160769,
    0.0028778096,
    0.0000000000,
    0.0001602903,
    94.6093105684,
    14.2170395553,
    35.3539050513,
    1.3630743451,
    68.1526923123,
    0.0008809755,
    0.0000000000,
    0.2013576637,
    0.0000000000,
    0.0000000000,
    0.1249634554,
    0.0035217432,
    0.0498144992,
    0.2131147170,
    1.7331839707,
    0.0000000000,
    61.9252606811,
    0.0217888369,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0011283888,
    69.6715917151,
    0.0000000000,
    0.0000000000,
    0.0030681356,
    0.0508113272,
    0.0000000000,
    0.0022822823,
    0.0000000000,
    1.0470138384,
    0.0030747304,
    0.0031241737,
    0.0026097417,
    0.0035396334,
    64.5861323041,
    0.0025540825,
    0.0000000000,
    0.0000861748,
    21.9866716620,
    1.6042001813,
    1.6650862341,
    177.6428823130,
    8.8094144980,
    74.3890350730,
    0.0000000000,
    2.4416214848,
    0.0000000000,
    0.0000000000,
    7.6251827816,
    2.3284049327,
    0.0254137606,
    0.1682704477,
    0.0000000000,
    0.0000000000,
    2.1893370574,
    1.3307404051,
    0.3266457358,
    1.9962771956,
    2.5501952064,
    0.0000000000,
    61.8997311172,
    0.0000000000,
    0.0013826336,
    0.0000029596,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    31.5515340494,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0006549325,
    0.0000000000,
    64.6916010441,
    0.0023106921,
    0.0407007643,
    0.0000418198,
    117.9545428313,
    8.0998531896,
    0.0015372472,
    771.7280930717,
    6.7617998299,
    277.1059304530,
    396.4838353042,
    0.0000000000,
    0.0000000000,
    13.9788488769,
    4.8576545185,
    8.6129380883,
    0.0182069151,
    27.1648870672,
    3.0652861197,
    0.8003146330,
    315.2451919583,
    43.9295462389,
    0.0023695407,
    0.0000000000,
    0.0022416240,
    0.0000000000,
    72.4855222582,
    0.0024129895,
    0.1189369864,
    0.0014196010,
];

/// Fixed 372-feature v1 fixture for internal unit tests of the legacy attribution walk.
#[cfg(all(test, feature = "custom-profiles"))]
pub(crate) fn historical_b_for_test() -> ZensimProfile {
    static PARAMS: std::sync::OnceLock<ProfileParams> = std::sync::OnceLock::new();
    ZensimProfile::Custom {
        name: "legacy-full-372",
        params: PARAMS.get_or_init(|| {
            ProfileParams::builder()
                .extended_features(true)
                .compute_iw_features(true)
                .build()
        }),
    }
}

/// C SDR candidate bake, with explicit feature IDs (September 7, 2026).
/// Weights/spline are retained from the August 29 artifact; its original bytes
/// and recipe manifest remain in `weights`. Serving now uses the canonical
/// training activity variant (`append2_dst_activity = false`). This deliberately
/// corrects the old train/serve skew; no consumer is calibrated to these values.
/// See `benchmarks/feature_plan_cleanup_2026-09-07.md` for scores and provenance.
#[cfg(feature = "candidate-profiles")]
pub(crate) fn mlp_bake_c_purity944() -> &'static [u8] {
    include_bytes!("../weights/c_sdr_purity944_byid_2026-09-07.bin")
}

/// C SDR profile params: 667 declared IDs from the folded/append/append2
/// feature families. The scoring planner derives extraction from these IDs.
#[cfg(feature = "candidate-profiles")]
static PROFILE_C: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_2,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    // The bake carries its own monotone PCHIP dial spline
    // (`zentrain.output_calibration_spline`, refit on the packed net);
    // raw output is dial-honest after the spline applies.
    skip_score_mapping: true,
    mlp_bytes: Some(mlp_bake_c_purity944),
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: true,
    compute_iw_features: true,
    soft_clamp_score: false,
    // Negative dial tail is part of the contract (pack --neg-tail):
    // worse-than-worst-codec inputs score below 0 instead of tying at 0.
    extrapolate_score: true,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// CHdr candidate bake, with explicit feature IDs (September 7, 2026).
/// Weights/spline are retained from the August 29 artifact; its original bytes
/// and recipe manifest remain in `weights`. Serving now uses the canonical
/// training activity variant (`append2_dst_activity = false`). This deliberately
/// corrects the old train/serve skew; no consumer is calibrated to these values.
/// See `benchmarks/feature_plan_cleanup_2026-09-07.md` for scores and provenance.
#[cfg(feature = "candidate-profiles")]
pub(crate) fn mlp_bake_chdr_l1t1944() -> &'static [u8] {
    include_bytes!("../weights/c_hdr_l1t1944_byid_2026-09-07.bin")
}

/// Generation-C HDR profile params — the PROFILE_C shape (folded-944
/// contract, bake-carried dial spline, negative tail) over the
/// aurora-anchor bytes. HDR input scores through the PU-linear entries, which
/// run the bake's planned `HdrEncoding::Linear` fold (`tests/chdr_pu.rs`).
#[cfg(feature = "candidate-profiles")]
static PROFILE_C_HDR: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_2,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: true,
    mlp_bytes: Some(mlp_bake_chdr_l1t1944),
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: true,
    compute_iw_features: true,
    soft_clamp_score: false,
    extrapolate_score: true,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

/// `ZensimProfile::D` bake bytes — internal `ADD156`
/// (`ens-safesyn-only-raw-lasso`) carrying the **id100+negrich dial**:
/// `d_sdr_add156_id100_negrich_dial_2026-09-05.bin`, 4,222 B, sha256
/// `921a8f677a225b01dd1030f805f8429e6e6100325e50e87d2c56bfd32a1acad1`.
/// **Landed 2026-09-05** (user decision) from
/// `benchmarks/d_id100_2026-09-04.md`; install record + gates:
/// `benchmarks/d_ship_flip_2026-09-05.md`.
///
/// **Only the output spline changed.** The forward pass is BYTE-IDENTICAL to
/// the predecessor `d_sdr_add156_dense_dial_2026-08-31.bin` (3,671 B, sha256
/// `4481c2d4…`, still in `zensim/weights/` as the era-1 dial artifact):
/// stripping `zentrain.output_calibration_spline` — and, from this bake,
/// `zentrain.repro` — from both yields the same sha256 `330d8c09…`. Same 372
/// declared inputs, same 28 nonzero coefficients over `f0..156`, same f16
/// dtype, same absent feature transforms. So rank, speed and the compute set
/// `D` skips are unchanged by construction; only the monotone raw→dial remap
/// moves. A 372-declared-width dense bake (NOT dead-column-pruned — packing
/// erases the spline fix, so it ships unpacked, exactly like `B`).
#[cfg(feature = "candidate-profiles")]
pub(crate) fn mlp_bake_d_add156() -> &'static [u8] {
    include_bytes!("../weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin")
}

/// Generation-D fast profile params — the same runtime shape as `B`
/// (372-declared width, spline-calibrated, negative tail) over the ADD156
/// bytes. `skip_score_mapping` / `extrapolate_score` both `true`: per audit
/// finding D9, a spline-carrying bake with either `false` silently scores
/// every distortion `0.000000` (the legacy distance mapping fights the
/// bake's own spline) — both are set here, not left to a caller's default.
#[cfg(feature = "candidate-profiles")]
static PROFILE_D: ProfileParams = ProfileParams {
    weights: &WEIGHTS_PREVIEW_V0_2,
    blur_radius: 5,
    blur_passes: 1,
    num_scales: 4,
    bounded_squash: false,
    score_mapping_a: 18.0,
    score_mapping_b: 0.7,
    skip_score_mapping: true,
    mlp_bytes: Some(mlp_bake_d_add156),
    mlp_bytes_b3: None,
    mlp_primary_mix: 1.0,
    extended_features: true,
    compute_iw_features: true,
    soft_clamp_score: false,
    extrapolate_score: true,
    ensemble_classifier_bytes: None,
    mlp_bytes_compression: None,
};

// --- Weight arrays ---

/// Preview v0.1 linear weights (344k synthetic pairs, 5-fold CV SROCC=0.9936).
/// 228 entries = 4 scales × 3 channels × 19 features. The canonical V0.1
/// coefficient vector backing [`ZensimProfile::PreviewV0_1`].
pub static WEIGHTS_PREVIEW_V0_1: [f64; 228] = [
    // --- Basic features (13/ch × 3ch × 4 scales = 156) ---
    0.0000000000,
    0.1391674808,
    0.0000000000,
    0.0055172171,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0010650645,
    0.0071194723,
    69.6110793540,
    0.0106660235,
    0.0076379521,
    0.0051069220, // Scale 0 Channel X
    17.8445125125,
    1.9157888513,
    0.0109886875,
    0.0048996910,
    0.0000000000,
    0.0018418193,
    0.0000000000,
    1.5940983560,
    0.0072914879,
    0.0000000000,
    0.2695940535,
    0.5232582347,
    0.1101639205, // Scale 0 Channel Y
    0.0000000000,
    0.0097680540,
    0.0075408094,
    4.2314204599,
    0.0082993863,
    0.0060063585,
    0.0000000000,
    0.0000000000,
    0.0076442067,
    0.4127212154,
    0.0000000000,
    0.0000000000,
    0.0061137647, // Scale 0 Channel B
    0.0027028659,
    0.1421516497,
    0.0000000000,
    0.0000000000,
    0.0006394302,
    0.0004174259,
    0.0084670378,
    0.0000000000,
    0.0102579245,
    0.0000000000,
    0.0097535151,
    0.0000000000,
    0.0000000091, // Scale 1 Channel X
    22.0713261440,
    52.8548074123,
    87.4350424152,
    5.5343470971,
    8.5458130239,
    0.0026243365,
    0.0000000000,
    0.6444438326,
    0.0000000000,
    0.0000000000,
    0.4690274655,
    0.0111775837,
    0.0000000000, // Scale 1 Channel Y
    0.7853068895,
    0.5804301701,
    0.0000000000,
    241.7223774962,
    0.0852474584,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0046043128,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0092126667, // Scale 1 Channel B
    0.1907664071,
    1.1388072940,
    0.0069950673,
    0.0000000000,
    3.2949756637,
    0.0097480604,
    0.0114461871,
    0.0101092121,
    0.0120198795,
    0.0000000000,
    0.0102984460,
    0.0000000000,
    0.0003411392, // Scale 2 Channel X
    77.8638757528,
    4.9774136371,
    5.7998312546,
    0.0000000000,
    32.6107435348,
    0.0000000000,
    0.0000000000,
    7.3147158634,
    0.0000000000,
    112.3320506295,
    6.5803001760,
    0.9144713387,
    0.0800661074, // Scale 2 Channel Y
    0.6380873029,
    3.4344996615,
    0.0000000000,
    7.9969790535,
    4.0547889928,
    1.2673476404,
    7.9809497222,
    8.8252344733,
    0.0000000000,
    190.1707930678,
    0.0000000000,
    0.0042434316,
    0.0000117426, // Scale 2 Channel B
    42.4928921475,
    1.8499402382,
    18.0908263404,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0022710707,
    0.0000000000,
    0.0000000000,
    0.0068807271,
    0.1494089476,
    0.0001752242, // Scale 3 Channel X
    396.2394144642,
    33.6112684912,
    0.0053195470,
    331.9368790619,
    437.6418006190,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    15.5115983050,
    0.0052803584,
    0.0703659816, // Scale 3 Channel Y
    112.4036508580,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0073096632,
    0.0000000000,
    0.0091600012,
    0.0000000000,
    0.0000000000,
    0.0072861510,
    0.0493312705,
    0.0049937361, // Scale 3 Channel B
    // --- Peak features (6/ch × 3ch × 4 scales = 72) ---
    1.6405231709,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 0 Channel X
    1.8173590152,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    28.5681479205, // Scale 0 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 0 Channel B
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 1 Channel X
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    1.7833707251,
    0.0000000000, // Scale 1 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    17.5252532711,
    0.0000000000, // Scale 1 Channel B
    0.0000000000,
    31.1123311855,
    0.0000000000,
    0.0000000000,
    3.4969161675,
    0.0000000000, // Scale 2 Channel X
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 2 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    3.4593661665,
    0.0000000000, // Scale 2 Channel B
    56.7768222287,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    5.3758924006,
    0.0000000000, // Scale 3 Channel X
    0.0000000000,
    1.6125342576,
    47.2133536610,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 3 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 3 Channel B
];

/// Preview v0.2 weights (concordance-filtered 218k synthetic pairs, Nelder-Mead).
/// SROCC = 0.9942 on full 344k synthetic dataset.
/// Raw distance SROCC: TID2013=0.8427, KADIK10k=0.8192, CID22=0.8676.
/// Layout: 4 scales × 3 channels × (13 basic + 6 peak) features = 228.
pub static WEIGHTS_PREVIEW_V0_2: [f64; 228] = [
    // --- Basic features (13/ch × 3ch × 4 scales = 156) ---
    0.0000000000,
    0.0374713114,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0002534408,
    0.0022940503,
    64.5319059554,
    0.0025568180,
    0.0024655971,
    0.0001182877, // Scale 0 Channel X
    5.0947987726,
    0.6253588192,
    0.0036665038,
    0.0012089836,
    15.7983738285,
    0.0005742272,
    0.0000000000,
    0.5175522882,
    0.0017844759,
    0.0000000000,
    1.3480049939,
    1.4246254310,
    0.0302900947, // Scale 0 Channel Y
    0.0000000000,
    0.0030975336,
    0.0021003750,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0025534968,
    69.2987507117,
    0.0000000000,
    0.0000000000,
    0.0020508776, // Scale 0 Channel B
    0.0006647708,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0001735594,
    0.0001311405,
    0.0022817212,
    0.0000000000,
    0.0024169014,
    16.1367160769,
    0.0028778096,
    0.0000000000,
    0.0001602903, // Scale 1 Channel X
    94.6093105684,
    14.2170395553,
    35.3539050513,
    1.3630743451,
    68.1526923123,
    0.0008809755,
    0.0000000000,
    0.2013576637,
    0.0000000000,
    0.0000000000,
    0.1249634554,
    0.0035217432,
    0.0498144992, // Scale 1 Channel Y
    0.2131147170,
    1.7331839707,
    0.0000000000,
    61.9252606811,
    0.0217888369,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0011283888,
    69.6715917151,
    0.0000000000,
    0.0000000000,
    0.0030681356, // Scale 1 Channel B
    0.0508113272,
    0.0000000000,
    0.0022822823,
    0.0000000000,
    1.0470138384,
    0.0030747304,
    0.0031241737,
    0.0026097417,
    0.0035396334,
    64.5861323041,
    0.0025540825,
    0.0000000000,
    0.0000861748, // Scale 2 Channel X
    21.9866716620,
    1.6042001813,
    1.6650862341,
    177.6428823130,
    8.8094144980,
    74.3890350730,
    0.0000000000,
    2.4416214848,
    0.0000000000,
    0.0000000000,
    7.6251827816,
    2.3284049327,
    0.0254137606, // Scale 2 Channel Y
    0.1682704477,
    0.0000000000,
    0.0000000000,
    2.1893370574,
    1.3307404051,
    0.3266457358,
    1.9962771956,
    2.5501952064,
    0.0000000000,
    61.8997311172,
    0.0000000000,
    0.0013826336,
    0.0000029596, // Scale 2 Channel B
    0.0000000000,
    0.0000000000,
    0.0000000000,
    31.5515340494,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0006549325,
    0.0000000000,
    64.6916010441,
    0.0023106921,
    0.0407007643,
    0.0000418198, // Scale 3 Channel X
    117.9545428313,
    8.0998531896,
    0.0015372472,
    771.7280930717,
    6.7617998299,
    277.1059304530,
    396.4838353042,
    0.0000000000,
    0.0000000000,
    13.9788488769,
    4.8576545185,
    8.6129380883,
    0.0182069151, // Scale 3 Channel Y
    27.1648870672,
    3.0652861197,
    0.8003146330,
    315.2451919583,
    43.9295462389,
    0.0023695407,
    0.0000000000,
    0.0022416240,
    0.0000000000,
    72.4855222582,
    0.0024129895,
    0.1189369864,
    0.0014196010, // Scale 3 Channel B
    // --- Peak features (6/ch × 3ch × 4 scales = 72) ---
    0.4487279165,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 0 Channel X
    0.4482423487,
    1.7175745862,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    8.3046937974, // Scale 0 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 0 Channel B
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000, // Scale 1 Channel X
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.5506673335,
    0.0000000000, // Scale 1 Channel Y
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    5.5320293663,
    0.0000000000, // Scale 1 Channel B
    0.0000000000,
    8.0037734436,
    0.0000000000,
    0.0000000000,
    1.0761444814,
    0.0000000000, // Scale 2 Channel X
    1.5371198008,
    0.0000000000,
    0.0000000000,
    2.8277784618,
    0.0000000000,
    0.0000000000, // Scale 2 Channel Y
    1.6209056242,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.9606478120,
    0.0000000000, // Scale 2 Channel B
    13.6786977377,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    1.7799580769,
    0.0000000000, // Scale 3 Channel X
    1.6034688535,
    0.4040027990,
    13.5194607333,
    2.6215292388,
    0.0000000000,
    0.0000000000, // Scale 3 Channel Y
    1.6611285265,
    6.9307627972,
    0.0000000000,
    0.7474376328,
    12.8104312758,
    0.0000000000, // Scale 3 Channel B
];

// --- Canonical aliases ---
//
// Preferred name going forward — the explicit `LINEAR_` prefix
// disambiguates from V0_4's MLP weights, which ship as packed ZNPR v2
// bytes rather than a flat coefficient array. The unprefixed
// `WEIGHTS_PREVIEW_V0_X` names are kept indefinitely for source
// compatibility with code written against zensim 0.2.x and earlier.

/// Alias for [`WEIGHTS_PREVIEW_V0_1`]. Linear V0.1 coefficients (228).
/// The `LINEAR_` prefix disambiguates these linear coefficients from
/// MLP bake bytes.
pub use self::WEIGHTS_PREVIEW_V0_1 as LINEAR_WEIGHTS_PREVIEW_V0_1;

/// Alias for [`WEIGHTS_PREVIEW_V0_2`]. Linear scoring weights (228). The
/// `LINEAR_` prefix disambiguates these linear coefficients from MLP bake
/// bytes. Kept indefinitely for source compatibility with code written
/// against zensim 0.2.x and earlier.
pub use self::WEIGHTS_PREVIEW_V0_2 as LINEAR_WEIGHTS_PREVIEW_V0_2;

#[cfg(test)]
mod profile_b_tests {
    use super::*;
    use crate::{PixelFormat, StridedBytes, Zensim};

    fn synth(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut px = vec![0u8; w * h * 3];
        for (i, v) in px.iter_mut().enumerate() {
            *v = (((i as u32).wrapping_mul(2654435761).wrapping_add(seed)) >> 24) as u8;
        }
        px
    }

    #[test]
    fn profile_a_and_b_load_score_and_hold_identity() {
        let (w, h) = (64usize, 64usize);
        let refe = synth(w, h, 7);
        let mut dist = refe.clone();
        for v in dist.iter_mut().step_by(5) {
            *v = v.saturating_sub(20);
        }
        for profile in [ZensimProfile::A, ZensimProfile::B] {
            let z = Zensim::new(profile);
            let src = StridedBytes::try_new(&refe, w, h, w * 3, PixelFormat::Srgb8Rgb).unwrap();
            let dst = StridedBytes::try_new(&dist, w, h, w * 3, PixelFormat::Srgb8Rgb).unwrap();
            let ident = z.compute(&src, &src).unwrap().score();
            assert!(
                (ident - 100.0).abs() < 1e-9,
                "{profile}: identity must be 100, got {ident}"
            );
            let s = z.compute(&src, &dst).unwrap().score();
            assert!(
                s.is_finite() && s < ident && s > -50.0,
                "{profile}: distorted score sane+below identity, got {s}"
            );
        }
        assert_eq!(ZensimProfile::A.name(), "zensim-a");
        assert_eq!(ZensimProfile::B.name(), "zensim-b");
        assert_eq!(ZensimProfile::latest(), ZensimProfile::A);
        assert_eq!(ZensimProfile::latest_preview(), ZensimProfile::A);
        assert_eq!(ZensimProfile::codec_target(), ZensimProfile::B);
        assert_eq!("zensim-a".parse::<ZensimProfile>(), Ok(ZensimProfile::A));
        assert_eq!("zensim-b".parse::<ZensimProfile>(), Ok(ZensimProfile::B));
        assert!("zensim-b-hdr".parse::<ZensimProfile>().is_err());
    }

    #[test]
    fn shipped_a_and_b_sha256_pinned() {
        use sha2::{Digest, Sha256};
        let sha = |bytes: &[u8]| -> String {
            let mut hasher = Sha256::new();
            hasher.update(bytes);
            hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        let a = mlp_bake_a_general();
        assert_eq!(a.len(), 24_504, "A weight byte length changed");
        assert_eq!(
            sha(a),
            "d5e2a56db35c32620d9f9d9c19ba3bc78bd8fea2b8cd933cde8447428d85e62a",
            "A weight bytes do not match pinned rev7_mix_h128_2026-11-03.bin"
        );
        let b = mlp_bake_b_codec();
        assert_eq!(b.len(), 8_293, "B weight byte length changed");
        assert_eq!(
            sha(b),
            "f3af0b7bc11a8e10773a32ff8de553ea8495398f94ef4c50ca4b2acde8369af6",
            "B weight bytes do not match pinned zensim_b_d1_2026-11-28.bin"
        );
    }
}

#[cfg(test)]
mod profile_b_routing_tests {
    use super::*;
    use crate::{HdrEncoding, PixelFormat, StridedBytes, Zensim};

    #[test]
    fn b_routes_nits_path_to_compute_hdr() {
        let (w, h) = (64usize, 64usize);
        let mut refe = vec![0.0f32; w * h * 3];
        let mut refe_rgba = vec![0.0f32; w * h * 4];
        for i in 0..w * h {
            for c in 0..3 {
                let v = 1.0 + 180.0 * (((i * 3 + c) % 97) as f32 / 97.0);
                refe[i * 3 + c] = v;
                refe_rgba[i * 4 + c] = v;
            }
            refe_rgba[i * 4 + 3] = 1.0;
        }
        let mut dist = refe.clone();
        let mut dist_rgba = refe_rgba.clone();
        for i in 0..w * h {
            for c in 0..3 {
                if (i * 3 + c) % 4 == 1 {
                    dist[i * 3 + c] *= 0.7;
                    dist_rgba[i * 4 + c] *= 0.7;
                }
            }
        }
        let sb = Zensim::new(ZensimProfile::B)
            .compute_pu_linear(&refe, &dist, w, h, w * 3, w * 3)
            .unwrap()
            .score();
        let src_hdr = StridedBytes::with_alpha_mode(
            bytemuck::cast_slice(&refe_rgba),
            w,
            h,
            w * 16,
            PixelFormat::LinearF32Rgba,
            crate::AlphaMode::Opaque,
        );
        let dst_hdr = StridedBytes::with_alpha_mode(
            bytemuck::cast_slice(&dist_rgba),
            w,
            h,
            w * 16,
            PixelFormat::LinearF32Rgba,
            crate::AlphaMode::Opaque,
        );
        let sh = Zensim::new(ZensimProfile::B)
            .compute_hdr(&src_hdr, &dst_hdr, HdrEncoding::Linear)
            .unwrap()
            .score();
        assert_eq!(
            sb.to_bits(),
            sh.to_bits(),
            "B on nits must equal B compute_hdr"
        );
        let ident = Zensim::new(ZensimProfile::B)
            .compute_pu_linear(&refe, &refe, w, h, w * 3, w * 3)
            .unwrap()
            .score();
        assert!((ident - 100.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod descriptor_hdr_routing_tests {
    use super::*;
    use crate::Zensim;
    use crate::source::{AlphaMode, ImageSource, PixelFormat};

    struct NitsSource {
        rgba: Vec<f32>,
        w: usize,
        h: usize,
    }
    impl ImageSource for NitsSource {
        fn width(&self) -> usize {
            self.w
        }
        fn height(&self) -> usize {
            self.h
        }
        fn pixel_format(&self) -> PixelFormat {
            PixelFormat::LinearF32Rgba
        }
        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }
        fn is_hdr(&self) -> bool {
            true
        }
        fn row_bytes(&self, y: usize) -> &[u8] {
            bytemuck::cast_slice(&self.rgba[y * self.w * 4..(y + 1) * self.w * 4])
        }
    }

    fn nits_pair(w: usize, h: usize) -> (NitsSource, NitsSource, Vec<f32>, Vec<f32>) {
        let mut r = vec![0.0f32; w * h * 4];
        for (i, v) in r.iter_mut().enumerate() {
            *v = if i % 4 == 3 {
                1.0
            } else {
                0.5 + 400.0 * ((i % 89) as f32 / 89.0)
            };
        }
        let mut d = r.clone();
        for v in d.iter_mut().step_by(9) {
            *v *= 0.8;
        }
        let rgb = |px: &[f32]| -> Vec<f32> {
            px.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| c[..3].to_vec())
                .collect()
        };
        let (rr, dd) = (rgb(&r), rgb(&d));
        (
            NitsSource { rgba: r, w, h },
            NitsSource { rgba: d, w, h },
            rr,
            dd,
        )
    }

    #[test]
    fn compute_routes_descriptor_flagged_hdr_to_pu_linear() {
        let (w, h) = (64usize, 64usize);
        let (src, dst, r_rgb, d_rgb) = nits_pair(w, h);
        for profile in [ZensimProfile::A, ZensimProfile::B] {
            let z = Zensim::new(profile);
            let via_compute = z.compute(&src, &dst).unwrap().score();
            let via_pu = z
                .compute_pu_linear(&r_rgb, &d_rgb, w, h, w * 3, w * 3)
                .unwrap()
                .score();
            assert_eq!(
                via_compute.to_bits(),
                via_pu.to_bits(),
                "{profile}: compute() must route to pu_linear: {via_compute} vs {via_pu}"
            );
        }
    }
}

#[cfg(test)]
mod linearf32_sdr_not_hdr_tests {
    use super::*;
    use crate::Zensim;
    use crate::source::{AlphaMode, ImageSource, PixelFormat};

    /// LinearF32Rgba is a CONTAINER, not an HDR signal — SDR content ships
    /// in it too (display-relative [0,1] linear). Only `is_hdr()` routes.
    struct F32Source {
        rgba: Vec<f32>,
        w: usize,
        h: usize,
        hdr: bool,
    }
    impl ImageSource for F32Source {
        fn width(&self) -> usize {
            self.w
        }
        fn height(&self) -> usize {
            self.h
        }
        fn pixel_format(&self) -> PixelFormat {
            PixelFormat::LinearF32Rgba
        }
        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }
        fn is_hdr(&self) -> bool {
            self.hdr
        }
        fn row_bytes(&self, y: usize) -> &[u8] {
            bytemuck::cast_slice(&self.rgba[y * self.w * 4..(y + 1) * self.w * 4])
        }
    }

    #[test]
    fn flag_not_format_decides_the_pipeline() {
        let (w, h) = (64usize, 64usize);
        let mut r = vec![0.0f32; w * h * 4];
        for (i, v) in r.iter_mut().enumerate() {
            *v = if i % 4 == 3 {
                1.0
            } else {
                0.05 + 0.9 * ((i % 83) as f32 / 83.0)
            };
        }
        let mut d = r.clone();
        for v in d.iter_mut().step_by(7) {
            *v *= 0.75;
        }
        let z = Zensim::new(ZensimProfile::B);
        let mk = |rgba: &Vec<f32>, hdr: bool| F32Source {
            rgba: rgba.clone(),
            w,
            h,
            hdr,
        };
        // SDR-flagged linear f32: flows the SDR pipeline (no refusal, no PU).
        let sdr = z.compute(&mk(&r, false), &mk(&d, false)).unwrap().score();
        // Same bytes HDR-flagged: routed to the PU-linear pipeline.
        let hdr = z.compute(&mk(&r, true), &mk(&d, true)).unwrap().score();
        assert!(sdr.is_finite() && hdr.is_finite());
        assert!(
            (sdr - hdr).abs() > 1e-6,
            "identical bytes must take DIFFERENT pipelines when only the \
             descriptor flag differs (sdr={sdr}, hdr={hdr}); equality would \
             mean the format, not the flag, was routing"
        );
        // Identity contract holds through both pipelines.
        for hdrflag in [false, true] {
            let s = z
                .compute(&mk(&r, hdrflag), &mk(&r, hdrflag))
                .unwrap()
                .score();
            assert!((s - 100.0).abs() < 1e-9);
        }
    }
}

#[cfg(all(test, feature = "candidate-profiles"))]
mod profile_c_tests {
    use super::*;
    use crate::source::RgbSlice;
    use crate::{Zensim, ZensimError};

    /// Deterministic SDR test pair: a structured gradient+texture image
    /// and a distorted copy (every 7th byte attenuated). Same shape as
    /// the sibling profile test fixtures.
    fn sdr_pair(w: usize, h: usize) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
        let mut src = vec![[0u8; 3]; w * h];
        for (i, px) in src.iter_mut().enumerate() {
            let x = i % w;
            let y = i / w;
            px[0] = ((x * 255) / w.max(1)) as u8;
            px[1] = ((y * 255) / h.max(1)) as u8;
            px[2] = (((x ^ y) * 7) % 256) as u8;
        }
        let mut dst = src.clone();
        for (i, px) in dst.iter_mut().enumerate() {
            if i % 7 == 0 {
                px[0] = (px[0] as u16 * 3 / 4) as u8;
                px[1] = px[1].saturating_add(9);
            }
        }
        (src, dst)
    }

    /// Pin the September 7 declared-ID conversion. Its manifest records
    /// the preserved August 29 source and exact cached-prediction gate.
    #[test]
    fn weight_sha256_pinned() {
        use sha2::{Digest, Sha256};
        let bytes = mlp_bake_c_purity944();
        assert_eq!(bytes.len(), 151785, "C weight byte length changed");
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let digest = hasher.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex, "996dfbb16ee0abf1a4d7faeaeab7e390fdc20277bbcaa46c4f3b89b2604041f7",
            "C weight bytes do not match the pinned north-anchor W10L9PH_s4004_packed sha256"
        );
    }

    /// C declares 667 consumed feature IDs; its layer-0 width is also 667.
    #[test]
    fn bake_declares_667_ids() {
        let model = crate::mlp::Model::from_bytes(mlp_bake_c_purity944())
            .expect("shipped C bake must parse");
        assert_eq!(model.caller_input_width(), 667, "caller-facing width");
        assert_eq!(model.n_inputs(), 667, "internal (pruned) layer-0 width");
        assert_eq!(model.n_outputs(), 1);
        assert_eq!(model.n_layers(), 2);
    }

    /// CHdr freeze pin (aurora-anchor bytes, 2026-08-29).
    #[test]
    fn chdr_weight_sha256_pinned() {
        use sha2::{Digest, Sha256};
        let bytes = mlp_bake_chdr_l1t1944();
        assert_eq!(bytes.len(), 182826, "CHdr weight byte length changed");
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let digest = hasher.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex, "3ea640d3299632eae189bedb6ec47911e2c0dbf5ef8bce81a36815a83d20411a",
            "CHdr weight bytes do not match the pinned aurora-anchor sha256"
        );
    }

    /// CHdr declares 697 consumed feature IDs.
    #[test]
    fn chdr_bake_declares_697_ids() {
        let model = crate::mlp::Model::from_bytes(mlp_bake_chdr_l1t1944())
            .expect("shipped CHdr bake must parse");
        assert_eq!(model.caller_input_width(), 697, "caller-facing width");
        assert_eq!(model.n_inputs(), 697, "internal (pruned) layer-0 width");
        assert_eq!(model.n_outputs(), 1);
        assert_eq!(model.n_layers(), 2);
    }

    /// Standard identity fixture: byte-identical inputs score exactly
    /// 100 through the `is_identical` short-circuit (profile-independent
    /// contract; mirrors the B/BHdr identity tests).
    #[test]
    fn identity_fixture_scores_100() {
        let (src, _) = sdr_pair(64, 64);
        let z = Zensim::new(ZensimProfile::C);
        let score = z
            .compute(&RgbSlice::new(&src, 64, 64), &RgbSlice::new(&src, 64, 64))
            .expect("identity compute")
            .score();
        assert!(
            (score - 100.0).abs() < 1e-9,
            "identity must score 100, got {score}"
        );
    }

    /// **The limitation this used to pin is GONE, and the concern behind it
    /// is not.**
    ///
    /// This test read `compute_on_non_identical_pair_fails_loud` and asserted
    /// `ModelForwardFailed`, with the message *"372-wide extraction must not
    /// silently feed a 944 bake"*. That concern was exactly right and is
    /// preserved below; what changed is that the runtime no longer HAS to
    /// choose between refusing and truncating, because it now asks for the
    /// width the bake declares (`fold_engine::score_plan` →
    /// `feature_plan::Plan`). `C` is a shipped profile whose bake could not be
    /// served by its own crate's primary entry point; "trains fine, cannot be
    /// served" is the class the feature-system contract exists to abolish.
    ///
    /// So the assertion is INVERTED, not relaxed, and it is strictly stronger:
    /// the pair scores, the emitted vector is the bake's full declared width
    /// (never a truncated prefix), and the score is finite and in range.
    #[test]
    fn compute_on_non_identical_pair_serves_at_the_declared_width() {
        let (src, dst) = sdr_pair(64, 64);
        let z = Zensim::new(ZensimProfile::C);
        let r = z
            .compute(&RgbSlice::new(&src, 64, 64), &RgbSlice::new(&dst, 64, 64))
            .expect("a 944-declared bake must be servable by compute()");
        let bake = (ZensimProfile::C.params().mlp_bytes.expect("C has a bake"))();
        let model = crate::mlp::Model::from_bytes(bake).expect("C's bake parses");
        let ids = crate::declared_feature_ids(&model).expect("C declares IDs");
        let want = usize::from(*ids.iter().max().unwrap()) + 1;
        assert_eq!(
            r.features().len(),
            want,
            "the identity row must reach every declared ID"
        );
        assert!(
            r.score().is_finite() && r.score() <= 100.0,
            "score must be finite and capped, got {}",
            r.score()
        );
    }

    /// The refusal side of the same contract: a vector NARROWER than the bake
    /// declares must still fail loud rather than being scored as a prefix.
    /// This is the original test's concern, kept as its own assertion now
    /// that serving and truncating are no longer the same decision.
    #[test]
    fn a_narrow_vector_still_fails_loud_against_a_wide_bake() {
        let features = vec![0.0f64; 372];
        let err = crate::score_features_with_profile(ZensimProfile::C, &features, 64, 64)
            .expect_err("a 372-wide vector must not feed a 944 bake");
        assert!(
            matches!(err, ZensimError::ModelForwardFailed { .. }),
            "expected ModelForwardFailed, got {err:?}"
        );
    }

    /// Default-build forward smoke over the real shipped bytes: a
    /// caller-width (944) vector loads, transforms (winsor / signed-cbrt
    /// / 277 Drop lines), standardizes, forwards, and lands on the dial
    /// spline — finite output, capped at ≤100 by the product runtime.
    #[test]
    fn forward_zero_vector_is_finite() {
        let features = vec![0.0f64; 944];
        let score = crate::score_features_with_profile(ZensimProfile::C, &features, 64, 64)
            .expect("caller-width vector must forward");
        assert!(score.is_finite(), "got {score}");
        assert!(score <= 100.0 + 1e-9, "runtime caps at 100, got {score}");
    }

    /// End-to-end 944-regime sanity on the real extraction: identical
    /// pair scores high (>= 90) and strictly above a visibly distorted
    /// pair. This is the profile's actual scoring contract (folded-944
    /// features -> score_features_with_profile), the same call shape
    /// bake_verdict / the jxl loop use.
    #[cfg(feature = "feature-regime-v2")]
    #[test]
    fn folded944_end_to_end_scores_sanely() {
        let (src, dst) = sdr_pair(128, 128);
        let z = Zensim::new(ZensimProfile::C);
        let same = RgbSlice::new(&src, 128, 128);
        let iden = z
            .compute_folded720_append2_features(&same, &same)
            .expect("folded-944 extraction (identical)");
        assert_eq!(iden.features().len(), 944);
        let s_iden =
            crate::score_features_with_profile(ZensimProfile::C, iden.features(), 128, 128)
                .expect("forward identical");
        let distorted = RgbSlice::new(&dst, 128, 128);
        let dist = z
            .compute_folded720_append2_features(&same, &distorted)
            .expect("folded-944 extraction (distorted)");
        let s_dist =
            crate::score_features_with_profile(ZensimProfile::C, dist.features(), 128, 128)
                .expect("forward distorted");
        assert!(s_iden.is_finite() && s_dist.is_finite());
        // The folded-944 regime carries REFERENCE-ONLY conditioner slots
        // (content descriptors), so an identical pair is NOT the zero
        // vector and the MLP reads content-conditioned quality: on this
        // deliberately off-manifold synthetic xor-texture the identical
        // pair measures 87.87 (real-content identity sits near the dial
        // top; dial p95 = 96.7 on the 944 dial grid). The floor below is
        // a sanity bound against sign flips / garbage forwards, not a
        // calibration claim.
        assert!(
            (80.0..=100.0 + 1e-9).contains(&s_iden),
            "identical-pair 944 features must land in the sane high band, got {s_iden}"
        );
        assert!(
            s_dist < s_iden,
            "distorted must score below identical ({s_dist} !< {s_iden})"
        );
    }

    // --- ZensimProfile::D ---

    /// The shipped `D` weight file is pinned by sha256 — a silent byte
    /// swap of `d_sdr_add156_id100_negrich_dial_2026-09-05.bin` fails this
    /// test loudly. Expected digest = the committed ADD156 bytes carrying
    /// the id100+negrich dial (identity pinned at 100, unclamped negative
    /// tail; forward pass byte-identical to the era-1 predecessor — see
    /// `benchmarks/d_id100_2026-09-04.md` and
    /// `benchmarks/d_ship_flip_2026-09-05.md`).
    ///
    /// **Re-pinned 2026-09-06** to the DENSE form of the same weights
    /// (`d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin`, 1,420 B). The
    /// wide predecessor's digest is pinned too, in the same test, because the
    /// dense-flip gate scores against those exact bytes — so a silent swap of
    /// EITHER file fails here rather than quietly weakening that gate.
    #[test]
    fn d_weight_sha256_pinned() {
        use sha2::{Digest, Sha256};
        let sha = |bytes: &[u8]| -> String {
            let mut hasher = Sha256::new();
            hasher.update(bytes);
            hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        let bytes = mlp_bake_d_add156();
        assert_eq!(bytes.len(), 1_420, "D weight byte length changed");
        assert_eq!(
            sha(bytes),
            "cd1098b450ef6941b6925b24bcbd129715b6f07c4fe84838a92e13ab364ddea6",
            "D weight bytes do not match the pinned dense ADD156 id100+negrich-dial sha256"
        );
        // The RETIRED wide bytes the flip gate compares against.
        let wide: &[u8] =
            include_bytes!("../weights/d_sdr_add156_id100_negrich_dial_2026-09-05.bin");
        assert_eq!(wide.len(), 4_222, "retired wide D byte length changed");
        assert_eq!(
            sha(wide),
            "921a8f677a225b01dd1030f805f8429e6e6100325e50e87d2c56bfd32a1acad1",
            "the retired wide D bytes moved — the dense-flip identity gate compares against them"
        );
    }

    /// `D` declares the 28 feature ids it reads and asks for exactly that many
    /// caller inputs — the dense contract.
    ///
    /// Until 2026-09-06 this test was `d_bake_loads_caller_width_372_dense`
    /// and pinned `caller_input_width() == n_inputs() == 372`, where "dense"
    /// meant *"not dead-column-pruned"* — a 372-wide layer 0 of which 344 rows
    /// were exactly zero. That is the shape the user ruling names: the runtime
    /// had to emit 372 positions so the bake could ignore 344 of them, and a
    /// consumer could not tell those zeros from measured ones. "Dense" now
    /// means what it says.
    #[test]
    fn d_bake_declares_its_28_ids_and_asks_for_exactly_those() {
        let model =
            crate::mlp::Model::from_bytes(mlp_bake_d_add156()).expect("shipped D bake must parse");
        let ids = crate::declared_feature_ids(&model).expect("D declares its feature ids");
        assert_eq!(ids.len(), 28, "ADD156 reads 28 lines of the basic block");
        assert_eq!((ids[0], ids[27]), (6, 155), "ids span f6..f155");
        assert!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "the declaration is strictly ascending"
        );
        assert_eq!(
            model.caller_input_width(),
            28,
            "caller-facing width == |ids|"
        );
        assert_eq!(
            model.n_inputs(),
            28,
            "no Drop columns: the two widths are one number"
        );
        assert_eq!(model.n_outputs(), 1);
    }

    /// Identity fixture: byte-identical inputs score exactly 100 through
    /// the `is_identical` short-circuit (profile-independent contract).
    #[test]
    fn d_identity_fixture_scores_100() {
        let (src, _) = sdr_pair(64, 64);
        let z = Zensim::new(ZensimProfile::D);
        let score = z
            .compute(&RgbSlice::new(&src, 64, 64), &RgbSlice::new(&src, 64, 64))
            .expect("identity compute")
            .score();
        assert!(
            (score - 100.0).abs() < 1e-9,
            "identity must score 100, got {score}"
        );
    }

    /// **The default-build (W7) proof.** Unlike `C`/`CHdr`, `D`'s bake is
    /// 372-declared-width, so it fits the STANDARD `Zensim::compute`
    /// pipeline directly — no `feature-regime-v2`, no folded-944 extraction,
    /// no special entry point. A non-identical pair scores normally (Ok,
    /// finite, strictly below the identical-pair score), through the exact
    /// same default build a plain `cargo add zensim` gets. This is the
    /// property the whole task exists to ship: `D` reachable with zero
    /// extra features, not just `bake_verdict`-only like the audit found it.
    #[test]
    fn d_compute_on_non_identical_pair_scores_normally() {
        let (src, dst) = sdr_pair(64, 64);
        let z = Zensim::new(ZensimProfile::D);
        let s_iden = z
            .compute(&RgbSlice::new(&src, 64, 64), &RgbSlice::new(&src, 64, 64))
            .expect("identical pair")
            .score();
        let s_dist = z
            .compute(&RgbSlice::new(&src, 64, 64), &RgbSlice::new(&dst, 64, 64))
            .expect("D must score a non-identical pair through the plain 372-wide pipeline")
            .score();
        assert!(s_iden.is_finite() && s_dist.is_finite());
        assert!(
            s_dist < s_iden,
            "distorted must score below identical ({s_dist} !< {s_iden})"
        );
    }

    /// A short real-ish quality ladder (increasingly distorted copies of the
    /// same source) must be monotone non-increasing and stay bounded — the
    /// same shape the ship audit's `profile_api_audit` example checked
    /// manually, pinned here as a regression gate.
    #[test]
    fn d_ladder_is_monotone_and_bounded() {
        let (src, _) = sdr_pair(96, 96);
        let z = Zensim::new(ZensimProfile::D);
        let source = RgbSlice::new(&src, 96, 96);
        let mut prev = f64::INFINITY;
        for step in 1..=5 {
            let mut distorted = src.clone();
            for (i, px) in distorted.iter_mut().enumerate() {
                if i % (7 - step.min(6)) == 0 {
                    px[0] = px[0].saturating_sub((step * 12) as u8);
                    px[1] = px[1].saturating_sub((step * 8) as u8);
                }
            }
            let score = z
                .compute(&source, &RgbSlice::new(&distorted, 96, 96))
                .unwrap_or_else(|e| panic!("step {step}: {e}"))
                .score();
            assert!(score.is_finite(), "step {step}: got {score}");
            assert!(
                score <= 100.0 + 1e-9,
                "step {step}: runtime caps at 100, got {score}"
            );
            assert!(
                score <= prev + 1e-9,
                "step {step}: ladder must be monotone non-increasing, got {score} after {prev}"
            );
            prev = score;
        }
    }
}

/// **The dense-bake flip gate** — increment 2A of the cruft purge
/// ([`docs/PLAN_CRUFT_PURGE_2026-09-06.md`], gates B.2 / B.3 / B.5).
///
/// USER RULING (2026-09-06): *"a 372 layout where the bake skips features and
/// features aren't computed is a bad contract"*. Four shipped bakes — `A`,
/// `B`, `BHdr` and the default `D` — now declare the feature IDS they read
/// (`zentrain.feature_ids`) instead of a 372-wide layout most of whose
/// positions they discard. The retired wide bytes stay committed beside them,
/// which is what lets this module hold the flip to a BIT-IDENTICAL score
/// rather than to a printed number.
///
/// Each test is two halves and neither alone would be worth having:
///
/// * a **negative control** — the shipped profile's bake bytes must NOT equal
///   the retired wide bytes. Without it the identity assertion passes
///   vacuously the moment someone reverts a path, and a green suite would be
///   reporting that a flip which did not happen was safe.
/// * the **identity assertion** — the shipped profile and a twin built from
///   the same [`ProfileParams`] over the WIDE bytes must return bit-identical
///   `score`, `raw_distance` and `mean_offset` on the whole
///   `tests/common/parity_cells.rs` geometry matrix.
///
/// C and CHdr have the same dense-versus-wide prediction contract after the
/// September 7 activity correction. Their earlier pixel scores were skewed
/// from training and are recorded separately; this gate does not preserve that
/// defect. The original artifacts remain available for the comparison.
#[cfg(all(test, feature = "custom-profiles", feature = "feature-regime-v2"))]
mod dense_bake_flip_gate {
    use crate::{RgbSlice, Zensim, ZensimProfile};

    use super::ProfileParams;

    // ONE owner for the geometry matrix and for the pixel generators: the
    // files under `tests/common/` already own both, and `include!` reuses
    // those exact bytes. A second hand-typed geometry list is precisely the
    // drift `parity_cells.rs` was extracted to stop — two suites both claiming
    // "every geometry" while the union of what they cover silently shrinks.
    use crate::{test_generators as gens, test_parity_cells as cells};

    /// The RETIRED wide bytes for each flipped profile, still committed.
    /// `include_bytes!` rather than a filesystem read so the gate cannot be
    /// disarmed by a missing file at test time.
    #[cfg(feature = "candidate-profiles")]
    const WIDE_D: &[u8] =
        include_bytes!("../weights/d_sdr_add156_id100_negrich_dial_2026-09-05.bin");

    #[cfg(feature = "candidate-profiles")]
    fn wide_d() -> &'static [u8] {
        WIDE_D
    }

    /// `base` with a different bake. Every field is listed explicitly rather
    /// than reached with `..`, so adding a `ProfileParams` field is a compile
    /// error here instead of a silently un-mirrored twin.
    fn with_bake(base: &ProfileParams, mlp: fn() -> &'static [u8]) -> ProfileParams {
        ProfileParams {
            weights: base.weights,
            blur_radius: base.blur_radius,
            blur_passes: base.blur_passes,
            num_scales: base.num_scales,
            bounded_squash: base.bounded_squash,
            score_mapping_a: base.score_mapping_a,
            score_mapping_b: base.score_mapping_b,
            skip_score_mapping: base.skip_score_mapping,
            mlp_bytes: Some(mlp),
            mlp_bytes_b3: base.mlp_bytes_b3,
            mlp_primary_mix: base.mlp_primary_mix,
            extended_features: base.extended_features,
            compute_iw_features: base.compute_iw_features,
            soft_clamp_score: base.soft_clamp_score,
            extrapolate_score: base.extrapolate_score,
            ensemble_classifier_bytes: base.ensemble_classifier_bytes,
            mlp_bytes_compression: base.mlp_bytes_compression,
        }
    }

    /// One geometry: score both arms and compare the three shipped scalars at
    /// `to_bits()`. `mean_offset` is included because it is the one scalar a
    /// gather could move without moving the score.
    ///
    /// Holds `archmage::testing::lock_token_testing()` for the whole matrix:
    /// token-permutation tests in this binary disable SIMD tiers process-wide,
    /// and an unlocked run can score the two arms (or one call) at different
    /// tiers. Per-tier scores legitimately differ; mixed-tier pairs then fail
    /// here without any scoring defect (CI run 38104576912, macOS arm64).
    /// [`dense_and_wide_agree_at_every_dispatch_tier`] covers the tiers.
    fn assert_same_on_cells(shipped: ZensimProfile, wide: ZensimProfile, label: &str) {
        let _tiers = archmage::testing::lock_token_testing();
        for &(w, h) in cells::CELLS {
            assert_same_on_cell(shipped, wide, w, h, label);
        }
    }

    fn assert_same_on_cell(
        shipped: ZensimProfile,
        wide: ZensimProfile,
        w: usize,
        h: usize,
        label: &str,
    ) {
        let zs = Zensim::new(shipped);
        let zw = Zensim::new(wide);
        let r = gens::gen_value_noise(w, h, 0xC0FFEE);
        let d = gens::distort_block_artifacts(&r, w, h);
        let rs = RgbSlice::new(&r, w, h);
        let ds = RgbSlice::new(&d, w, h);
        let a = zs
            .compute(&rs, &ds)
            .unwrap_or_else(|e| panic!("{label} dense {w}x{h}: {e}"));
        let b = zw
            .compute(&rs, &ds)
            .unwrap_or_else(|e| panic!("{label} wide {w}x{h}: {e}"));
        assert_eq!(
            a.score().to_bits(),
            b.score().to_bits(),
            "{label} {w}x{h}: score {} (dense) != {} (wide)",
            a.score(),
            b.score()
        );
        assert_eq!(
            a.raw_distance().to_bits(),
            b.raw_distance().to_bits(),
            "{label} {w}x{h}: raw_distance {} != {}",
            a.raw_distance(),
            b.raw_distance()
        );
        assert_eq!(
            a.mean_offset().map(f64::to_bits),
            b.mean_offset().map(f64::to_bits),
            "{label} {w}x{h}: mean_offset {:?} != {:?}",
            a.mean_offset(),
            b.mean_offset()
        );
    }

    /// A real declaration change is required; disk size need not shrink
    /// because an explicit ID list can exceed the compressed Drop metadata.
    fn assert_flipped(shipped: &ProfileParams, wide: &'static [u8], label: &str) {
        let dense = shipped.mlp_bytes.expect("bake")();
        assert_ne!(dense, wide, "{label}: source artifact is still selected");
        let dm = crate::mlp::Model::from_bytes(dense).unwrap();
        let wm = crate::mlp::Model::from_bytes(wide).unwrap();
        assert!(crate::declared_feature_ids(&dm).is_some());
        assert!(
            dm.caller_input_width() < wm.caller_input_width(),
            "{label}: declaration did not narrow"
        );
    }

    #[test]
    #[cfg(feature = "candidate-profiles")]
    fn profile_d_dense_bake_scores_bit_identically_to_its_retired_wide_bake() {
        assert_flipped(&super::PROFILE_D, WIDE_D, "D");
        let twin: &'static ProfileParams =
            Box::leak(Box::new(with_bake(&super::PROFILE_D, wide_d)));
        assert_same_on_cells(
            ZensimProfile::D,
            ZensimProfile::Custom {
                name: "D-wide-twin",
                params: twin,
            },
            "D",
        );
    }

    #[test]
    #[cfg(feature = "candidate-profiles")]
    fn c_pair_dense_bakes_match_corrected_wide_twins() {
        fn wide_c() -> &'static [u8] {
            include_bytes!("../weights/c_sdr_purity944_2026-08-29.bin")
        }
        fn wide_chdr() -> &'static [u8] {
            include_bytes!("../weights/c_hdr_l1t1944_2026-08-29.bin")
        }
        for (p, wide, label) in [
            (ZensimProfile::C, wide_c as fn() -> &'static [u8], "C"),
            (
                ZensimProfile::CHdr,
                wide_chdr as fn() -> &'static [u8],
                "CHdr",
            ),
        ] {
            assert_flipped(p.params(), wide(), label);
            let twin = Box::leak(Box::new(with_bake(p.params(), wide)));
            assert_same_on_cells(
                p,
                ZensimProfile::Custom {
                    name: label,
                    params: twin,
                },
                label,
            );
        }
    }

    #[test]
    #[cfg(feature = "candidate-profiles")]
    fn dense_and_wide_agree_at_every_dispatch_tier() {
        if !crate::ssim_form::run_in_own_process(
            "profile::dense_bake_flip_gate::dense_and_wide_agree_at_every_dispatch_tier",
            "DENSE_WIDE_EVERY_TIER_OK",
            None,
        ) {
            return;
        }
        fn wide_c() -> &'static [u8] {
            include_bytes!("../weights/c_sdr_purity944_2026-08-29.bin")
        }
        fn wide_chdr() -> &'static [u8] {
            include_bytes!("../weights/c_hdr_l1t1944_2026-08-29.bin")
        }
        let pairs: Vec<(ZensimProfile, ZensimProfile, &str)> = [
            (ZensimProfile::C, wide_c as fn() -> &'static [u8], "C"),
            (ZensimProfile::CHdr, wide_chdr, "CHdr"),
            (ZensimProfile::D, wide_d, "D"),
        ]
        .into_iter()
        .map(|(p, wide, label)| {
            let twin: &'static ProfileParams = Box::leak(Box::new(with_bake(p.params(), wide)));
            (
                p,
                ZensimProfile::Custom {
                    name: label,
                    params: twin,
                },
                label,
            )
        })
        .collect();
        let report = archmage::testing::for_each_token_permutation(
            archmage::testing::CompileTimePolicy::Warn,
            |perm| {
                for &(w, h) in &[(1153usize, 72usize), (200, 150), (126, 93), (577, 80)] {
                    for &(shipped, wide, label) in &pairs {
                        assert_same_on_cell(shipped, wide, w, h, &format!("{label} [{perm}]"));
                    }
                }
            },
        );
        assert!(report.permutations_run >= 1);
        println!("DENSE_WIDE_EVERY_TIER_OK");
    }

    /// Every shipped `feature_v2` scoring bake declares its consumed input IDs,
    /// while `ZensimProfile::B` carries its 288 `RefMoments2` inputs positionally.
    #[test]
    #[cfg(feature = "candidate-profiles")]
    fn all_shipped_bakes_declare_exactly_the_ids_they_read() {
        let dense: [(&str, &ProfileParams); 4] = [
            ("A", &super::PROFILE_A),
            ("D", &super::PROFILE_D),
            ("C", &super::PROFILE_C),
            ("CHdr", &super::PROFILE_C_HDR),
        ];
        for (label, p) in dense {
            let bytes = p.mlp_bytes.expect("bake")();
            let m = crate::mlp::Model::from_bytes(bytes)
                .unwrap_or_else(|e| panic!("{label}: parse: {e:?}"));
            let ids = crate::declared_feature_ids(&m)
                .unwrap_or_else(|| panic!("{label}: shipped bake declares no feature ids"));
            let derived = crate::derived_inputs::from_model(&m).unwrap();
            let declared_width = derived.as_ref().map_or(m.n_inputs(), |d| {
                assert_eq!(d.model_width(), m.caller_input_width());
                d.gather_width()
            });
            assert_eq!(
                ids.len(),
                declared_width,
                "{label}: declares {} ids for {} inputs",
                ids.len(),
                m.n_inputs()
            );
            assert_eq!(
                m.caller_input_width(),
                m.n_inputs(),
                "{label}: caller width {} != n_inputs {} — a dense bake asks for exactly what \
                 it reads",
                m.caller_input_width(),
                m.n_inputs()
            );
        }
        let b_model = crate::mlp::Model::from_bytes(super::PROFILE_B.mlp_bytes.unwrap()()).unwrap();
        assert_eq!(b_model.caller_input_width(), 288);
        assert_eq!(b_model.n_inputs(), 288);
        assert!(crate::declared_feature_ids(&b_model).is_none());
    }
}

use alloc::vec;
use alloc::vec::Vec;
use archmage::{
    ScalarToken,
    testing::{CompileTimePolicy, for_each_token_permutation},
};
use magetypes::simd::generic::f32x4;

use super::kernels::RowKernels;
use super::{
    COMMON, FEATURE_NAMES, HAAR_START, IntensityTarget, REF_START, RgbRows, Variant, compute,
    extract_fx2, extract_fx2_unified_ky, kernels, pchip_derivs, stream,
};

const SYM_VARIANTS: [Variant; 3] = [Variant::AlgS4, Variant::AlgS5, Variant::HybridS5];
const ALL_VARIANTS: [Variant; 13] = [
    Variant::AlgS4,
    Variant::AlgS5,
    Variant::HybridS5,
    Variant::RefS4,
    Variant::FastRefS4,
    Variant::FastRef3ChS4,
    Variant::FastRefHaarS4,
    Variant::FastRefUnifiedS4,
    Variant::UltraFast2MomS4,
    Variant::FastRefHaarS01,
    Variant::UltraFastRefUnifiedS4,
    Variant::Moments2S4,
    Variant::UltraFastHaarChromaS4,
];

fn view(pixels: &[[u8; 3]], w: usize, h: usize) -> RgbRows<'_> {
    RgbRows::new(pixels, w, h, w).unwrap()
}

fn gray(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> u8) -> Vec<[u8; 3]> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| [f(x, y); 3])
        .collect()
}

fn pair(w: usize, h: usize, recipe: usize) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let mut state = (w as u32) ^ (h as u32).rotate_left(7) ^ (recipe as u32 + 1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 24) as u8
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let pa = match recipe {
                0 => [0; 3],
                1 => [255; 3],
                2 => [128; 3],
                3 => [if (x + y) % 2 == 0 { 16 } else { 240 }; 3],
                4 => [next(), next(), next()],
                5 => [(x * 4) as u8, (y * 3) as u8, ((x + y) * 2) as u8],
                6 => [((x / 8 + y / 8) * 31) as u8; 3],
                _ => [0, if (x + y) % 2 == 0 { 255 } else { 64 }, 255],
            };
            let pb = match recipe {
                0 => [u8::from(x == w / 2 && y == h / 2); 3],
                1 => [254; 3],
                2 => [129; 3],
                3 => [116; 3],
                4 => pa.map(|v| v.saturating_add(next() & 15)),
                5 => pa.map(|v| v / 7 * 7),
                6 => [(pa[0] as i16 + (x % 5) as i16 * 6 - 12).clamp(0, 255) as u8; 3],
                _ => [0, pa[1], 252],
            };
            a.push(pa);
            b.push(pb);
        }
    }
    (a, b)
}

fn checked_values(result: &super::Result) -> Vec<f64> {
    assert!(result.score.is_finite() && (0.0..=100.0).contains(&result.score));
    let mut values = vec![result.score];
    for group in result.features.iter().flatten() {
        for (value, name) in group.iter().zip(FEATURE_NAMES) {
            assert!(value.is_finite() && *value >= 0.0, "{name}={value}");
            values.push(*value);
        }
    }
    values
}

fn assert_bits(a: &super::Result, b: &super::Result) {
    assert_eq!(a.score.to_bits(), b.score.to_bits());
    for (a, b) in a.features.iter().flatten().zip(b.features.iter().flatten()) {
        for ((a, b), name) in a.iter().zip(b).zip(FEATURE_NAMES) {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: {a} vs {b}");
        }
    }
}

fn cases() -> impl Iterator<Item = (usize, usize, usize)> {
    [
        (1, 1),
        (3, 3),
        (17, 13),
        (64, 64),
        (65, 65),
        (256, 256),
        (256, 191),
        (840, 944),
    ]
    .into_iter()
    .flat_map(|(w, h)| (0..if h == 944 { 2 } else { 8 }).map(move |recipe| (w, h, recipe)))
}

#[test]
fn exact_symmetry_identity_and_thread_trees() {
    #[cfg(feature = "threads")]
    let pools = [1, 2, 4, 8, 16].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    let mut pairs = 0;
    for (w, h, recipe) in cases() {
        let (a, b) = pair(w, h, recipe);
        let a = view(&a, w, h);
        let b = view(&b, w, h);
        for variant in ALL_VARIANTS {
            let ab = compute(a, b, variant, false).unwrap();
            let _ = checked_values(&ab);
            if !variant.directed_ref() {
                let ba = compute(b, a, variant, false).unwrap();
                assert_bits(&ab, &ba);
            }
            let aa = compute(a, a, variant, false).unwrap();
            assert_eq!(aa.score.to_bits(), 100.0_f64.to_bits());
            assert!(
                aa.features
                    .iter()
                    .flatten()
                    .flatten()
                    .all(|v| v.to_bits() == 0)
            );
            #[cfg(feature = "threads")]
            if matches!(
                (w, h, recipe),
                (256, 256, 4) | (256, 191, 3) | (840, 944, 1)
            ) {
                for pool in &pools {
                    let parallel = pool.install(|| compute(a, b, variant, true).unwrap());
                    assert_bits(&ab, &parallel);
                    if !variant.directed_ref() {
                        let parallel_reverse =
                            pool.install(|| compute(b, a, variant, true).unwrap());
                        assert_bits(&ab, &parallel_reverse);
                    }
                }
            }
            if recipe == 2 || recipe == 1 {
                let damaged = if (variant.directed_ref() && variant != Variant::RefS4)
                    || variant == Variant::Moments2S4
                {
                    ab.features[0][1][7] > 0.0
                } else {
                    ab.features[0][1][8] > 0.0
                };
                assert!(ab.score < 100.0 && damaged, "{w}x{h} {recipe}");
            }
        }
        pairs += 1;
    }
    assert!(pairs >= 50);
}

#[test]
fn ref_s4_separates_detail_loss_from_artifact_appearance() {
    let (w, h) = (64, 64);
    let textured = gray(w, h, |x, y| if (x + y) % 2 == 0 { 64 } else { 192 });
    let flat = gray(w, h, |_, _| 128);
    let ringing_blocks = gray(w, h, |x, y| {
        let blk = ((x / 8 + y / 8) % 2) as i16 * 28 - 14;
        let rng = [10i16, -12, 6, 0, 0, 0, 0, 0][x % 8];
        (128 + blk + rng).clamp(0, 255) as u8
    });

    // Case 1: Reference is textured, distorted is blurred flat -> pure detail loss, zero smooth-ref artifact!
    let blur_ext = extract_fx2(
        view(&textured, w, h),
        view(&flat, w, h),
        Variant::RefS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let sym_blur_art = blur_ext.features[0][1][16]; // Symmetric ART hallucinated smooth artifact!
    let ref_blur_det = blur_ext.features[0][1][REF_START + 3]; // ref_v1_det_mean
    let ref_blur_det_l4 = blur_ext.features[0][1][REF_START + 5]; // ref_v1_det_l4
    let ref_blur_hf_loss = blur_ext.features[0][1][REF_START + 11]; // ref_v2_hf_loss
    let ref_blur_art = blur_ext.features[0][1][REF_START + 6]; // ref_v1_art_mean
    let ref_blur_art_pk = blur_ext.features[0][1][REF_START + 10]; // ref_v2_art_soft_peak
    assert!(
        sym_blur_art > 0.0,
        "symmetric ART fires on texture->flat blur"
    );
    assert!(
        ref_blur_det > 0.1 && ref_blur_det_l4 > 0.1 && ref_blur_hf_loss > 0.5,
        "RefS4 detail/HF loss must fire strongly on blur: det={ref_blur_det} l4={ref_blur_det_l4} hfl={ref_blur_hf_loss}"
    );
    assert_eq!(
        ref_blur_art, 0.0,
        "ref_v1_art_mean must stay 0 on pure detail loss"
    );
    assert_eq!(
        ref_blur_art_pk, 0.0,
        "ref_v2_art_soft_peak must stay 0 on pure detail loss"
    );

    // Case 2: Reference is flat, distorted adds 8x8 blocks + ringing -> pure artifact + block excess!
    let art_ext = extract_fx2(
        view(&flat, w, h),
        view(&ringing_blocks, w, h),
        Variant::RefS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let ref_art_det = art_ext.features[0][1][REF_START + 3]; // ref_v1_det_mean
    let ref_art_det_pk = art_ext.features[0][1][REF_START + 9]; // ref_v2_det_soft_peak
    let ref_art_gain = art_ext.features[0][1][REF_START + 6]; // ref_v1_art_mean
    let ref_art_l4 = art_ext.features[0][1][REF_START + 8]; // ref_v1_art_l4
    let ref_art_pk = art_ext.features[0][1][REF_START + 10]; // ref_v2_art_soft_peak
    let ref_blk_exc = art_ext.features[0][1][REF_START + 17]; // ref_block_excess
    assert_eq!(
        ref_art_det, 0.0,
        "ref_v1_det_mean must stay 0 when flat ref gains artifacts"
    );
    assert_eq!(
        ref_art_det_pk, 0.0,
        "ref_v2_det_soft_peak must stay 0 when flat ref gains artifacts"
    );
    assert!(ref_art_gain > 0.0 && ref_art_l4 > 0.0 && ref_art_pk > 0.0);
    assert!(ref_blk_exc > 0.0);

    // Case 3: Identity on RefS4 produces exact 0 across all 912 fx2 inputs.
    let id_ext = extract_fx2(
        view(&textured, w, h),
        view(&textured, w, h),
        Variant::RefS4,
        IntensityTarget::Nits500,
        false,
    )
    .unwrap();
    assert!(id_ext.ref_s4_fx2_inputs().iter().all(|v| v.to_bits() == 0));
}

#[test]
fn stride_validation_and_reflect_singletons() {
    let (a, b) = pair(17, 13, 4);
    let stride = 23;
    let mut pad = vec![[0, 255, 12]; 12 * stride + 17];
    for (i, row) in a.as_chunks::<17>().0.iter().enumerate() {
        pad[i * stride..i * stride + 17].copy_from_slice(row);
    }
    assert!(RgbRows::new(&pad, 17, 13, 16).is_none());
    assert!(RgbRows::new(&pad[..pad.len() - 1], 17, 13, stride).is_none());
    assert!(RgbRows::new(&pad, 17, 0, stride).is_none());
    assert!(RgbRows::new(&pad, 1, usize::MAX, usize::MAX).is_none());
    assert!(compute(view(&a, 17, 13), view(&b, 13, 17), Variant::AlgS5, false).is_none());
    for variant in ALL_VARIANTS {
        let wide = compute(
            RgbRows::new(&pad, 17, 13, stride).unwrap(),
            view(&b, 17, 13),
            variant,
            false,
        )
        .unwrap();
        let tight = compute(view(&a, 17, 13), view(&b, 17, 13), variant, false).unwrap();
        assert_bits(&wide, &tight);
        for (w, h) in [(1, 3), (11, 1), (1, 41), (41, 1)] {
            let flat = vec![[17, 208, 53]; w * h];
            let result = compute(view(&flat, w, h), view(&flat, w, h), variant, false).unwrap();
            assert_eq!(result.score, 100.0);
        }
    }
}

#[test]
fn reciprocal_cube_root_exp_mask_and_negative_variance_rails() {
    let math = kernels::RowMath4(ScalarToken);
    let splat = |v| f32x4::splat_t(ScalarToken, v);
    let eval = |v: f32x4<ScalarToken>| v.to_array()[0];
    for x in [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1e-12,
        0.0009,
        0.25,
        1.0,
        17.0,
        1e20,
    ] {
        let got = eval(math.rcp_nr1(splat(x), 1e-12));
        let expected = 1.0 / x.max(1e-12);
        assert!(
            (got - expected).abs() <= 3.0 * f32::EPSILON * expected,
            "rcp {x}: {got} != {expected}"
        );
    }
    assert_eq!(eval(math.rcp_nr1(splat(f32::INFINITY), 1e-12)).to_bits(), 0);
    for x in [-1.0f32, -0.003_793_073_4, -0.0, 0.0, 0.003_793_073_4, 1.0] {
        let actual = eval(math.cube_root_and_add(splat(x), 0.0));
        if x == 0.0 {
            assert_eq!(actual.to_bits(), x.to_bits());
        } else {
            assert!(
                (actual - x.cbrt()).abs() <= 4.0 * f32::EPSILON,
                "{x}: {actual}"
            );
        }
    }
    let mut black = [vec![0.0; 32], vec![0.0; 32], vec![0.0; 32]];
    math.color::<false>(&[[0; 3]], &mut black);
    assert_eq!(black.map(|channel| channel[5]), [0.42, 0.01, 0.55]);

    let mut black500 = [vec![0.0; 32], vec![0.0; 32], vec![0.0; 32]];
    math.color::<true>(&[[0; 3]], &mut black500);
    assert_eq!(black500.map(|channel| channel[5]), [0.42, 0.01, 0.55]);

    let mut white255 = [vec![0.0; 32], vec![0.0; 32], vec![0.0; 32]];
    let mut white500 = [vec![0.0; 32], vec![0.0; 32], vec![0.0; 32]];
    math.color::<false>(&[[255; 3]], &mut white255);
    math.color::<true>(&[[255; 3]], &mut white500);
    for c in 0..3 {
        assert!(
            (white255[c][5] - white500[c][5]).abs() <= 2e-7,
            "white ch {c}"
        );
    }

    let exp = |x| eval(math.negative_exp(splat(x)));
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(exp(f32::NEG_INFINITY).to_bits(), 0);
    assert_eq!(exp(kernels::EXP_CUTOFF).to_bits(), 0);
    assert!(exp(kernels::EXP_CUTOFF.next_up()) > 0.0);
    assert!(exp(f32::NAN).is_nan() && exp(0.1).is_nan());
    let mut last = 0.0;
    for i in (-3200..=0).map(|i| i as f32 / 100.0) {
        let actual = exp(i);
        assert!(actual >= last, "{i}: {last} > {actual}");
        assert!((actual - i.exp()).abs() <= 4e-7);
        last = actual;
    }
    let flat = 0.7f32;
    assert_eq!(
        eval(math.moment_variance(
            splat(flat * 121.0),
            splat(((flat * flat) * 121.0).next_down().next_down().next_down())
        )),
        0.0
    );
    for sigma in [0.0, 1e-12, 0.029, 0.03, 0.04, 0.05, 0.07, 0.1, 0.6] {
        let weights = math.visibility(splat(sigma)).map(eval);
        for ((w, a), p) in weights
            .into_iter()
            .zip([0.03, 0.0025, 0.0001])
            .zip([1, 2, 4])
        {
            let expected = (a / sigma.max(1e-12).powi(p)).min(1.0);
            assert!(w.is_finite() && (w - expected).abs() <= 4e-7);
        }
    }
}

#[test]
fn window_rebase_preserves_entering_tail() {
    let math = kernels::RowMath4(ScalarToken);
    let source = |v| core::array::from_fn(|_| vec![v; stream::MAX_LANES]);
    let big: stream::Moments = source(1.0);
    let small = source(1e-8);
    let zero = source(0.0);
    let mut output = source(0.0);
    let mut taps = [&big; 11];
    math.vertical_only(&taps, &mut output, stream::MAX_LANES);
    assert_eq!(output[0][0], 11.0);
    taps = [&zero; 11];
    taps[10] = &small;
    math.vertical_only(&taps, &mut output, stream::MAX_LANES);
    assert_eq!(output[0][0].to_bits(), 1e-8_f32.to_bits());
}

#[test]
fn exact_orientation_ties_and_huge_gaps() {
    let f = [0.01, 0.1, 1.0, 10.0];
    let r = [3.0, 2.0, 1.0, 0.4];
    for (a, b) in [
        (0.0, -0.0),
        (0.01, 0.01_f64.next_up()),
        (0.015, 0.016),
        (1.0, -1.0),
        (f64::MAX, f64::MIN),
    ] {
        let forward = stream::blend(a, b, f, r);
        let reverse = stream::blend(b, a, r, f);
        assert_eq!(forward.map(f64::to_bits), reverse.map(f64::to_bits));
        assert!(forward.into_iter().all(f64::is_finite));
    }
    assert_eq!(
        stream::blend(0.4, 0.4, f, r),
        core::array::from_fn(|i| (f[i] + r[i]) * 0.5)
    );
}

#[test]
fn spatial_diagnostics_for_fragility_and_discount() {
    let (w, h) = (64, 64);
    let flat = gray(w, h, |_, _| 128);
    let transition = gray(w, h, |x, y| {
        if x < 32 {
            128
        } else {
            96 + ((x + y) % 2) as u8 * 64
        }
    });
    let periodic = gray(w, h, |x, y| {
        [103, 108, 121, 135, 149, 153, 149, 135, 121, 108][(x + y) % 10]
    });
    let blur = gray(w, h, |x, y| {
        ([(x + 63) % w, x, (x + 1) % w]
            .into_iter()
            .map(|x| u16::from(periodic[y * w + x][0]))
            .sum::<u16>()
            / 3) as u8
    });
    let grain = gray(w, h, |x, y| {
        let n = ((x * 157 + y * 131 + x * y * 31) % 29) as i16 - 14;
        (i16::from(periodic[y * w + x][0]) + n) as u8
    });
    let blocks = gray(w, h, |x, _| 112 + 32 * ((x / 8) % 2) as u8);
    let rephased = gray(w, h, |x, _| 112 + 32 * (((x + 3) / 8) % 2) as u8);
    let non_grid = gray(w, h, |x, _| 112 + 32 * (((x + 2) / 7) % 2) as u8);
    let ringing = gray(w, h, |x, _| [108, 144, 121, 128, 128, 128, 128, 128][x % 8]);
    for (name, a, b) in [
        ("flat-texture", &flat, &transition),
        ("blur-grain", &blur, &grain),
        ("grid-rephase", &blocks, &rephased),
        ("off-grid", &blocks, &non_grid),
        ("ringing", &flat, &ringing),
        ("tie", &flat, &flat),
    ] {
        let witness = stream::diagnostic(view(a, w, h), view(b, w, h));
        let [a, b] = witness.orientation_parts;
        for (phi, [activity, bk, rg]) in witness.orientation.into_iter().zip([a, b]) {
            assert!(
                (phi - (activity - f64::from(kernels::ALPHA) * bk - f64::from(kernels::BETA) * rg))
                    .abs()
                    < 1e-7
            );
        }
        let max = witness.features[18];
        let mean = witness.mean_fragility;
        assert!(max >= mean);
        if matches!(name, "flat-texture" | "blur-grain") {
            assert!(max > mean && mean > 0.0);
        }
        if name == "grid-rephase" {
            assert!(a[1] > 0.0 && b[1] == 0.0);
        }
        if name == "off-grid" {
            assert!(a[1] > b[1] && b[1] > 0.0);
        }
        if name == "ringing" {
            assert!(a[2] == 0.0 && b[2] > 0.0);
        }
    }
}

#[test]
fn tier_permutations_measure_drift_and_require_exact_swap() {
    const ISOLATED: &str = "ZENSIM_REV8_TIER_CHILD";
    if std::env::var_os(ISOLATED).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::tier_permutations_measure_drift_and_require_exact_swap",
                "--nocapture",
            ])
            .env(ISOLATED, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let mut baseline = None;
    let mut seen = std::collections::BTreeSet::new();
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |_permutation| {
        let tier = super::tier();
        if !seen.insert(tier) {
            return;
        }
        let mut values = Vec::new();
        for (w, h, recipe) in cases() {
            let (a, b) = pair(w, h, recipe);
            let a = view(&a, w, h);
            let b = view(&b, w, h);
            for variant in ALL_VARIANTS {
                let ab = compute(a, b, variant, false).unwrap();
                if !variant.directed_ref() {
                    assert_bits(&ab, &compute(b, a, variant, false).unwrap());
                }
                values.extend(checked_values(&ab));
            }
        }
        if let Some((_reference_tier, reference)) = &baseline {
            let mut max_abs = 0.0_f64;
            for (&a, &b) in values.iter().zip(reference as &Vec<f64>) {
                max_abs = max_abs.max((a - b).abs());
            }
            assert!(max_abs < 1e-4, "{tier}: {max_abs}");
        } else {
            baseline = Some((tier, values));
        }
    });
    assert!(report.permutations_run >= seen.len() && !seen.is_empty());
}

#[test]
fn fixture_pchip_slopes_match_canonical_owner() {
    let xs = [0.0, 0.125, 0.5, 1.5];
    let ys = [100.0, 90.0, 55.0, 0.0];
    let expected = pchip_derivs(&xs, &ys);
    for (a, b) in [
        (-230.0 / 3.0),
        (-6720.0 / 79.0),
        (-101640.0 / 1411.0),
        (-895.0 / 33.0),
    ]
    .into_iter()
    .zip(expected)
    {
        assert!((a - b).abs() < 2e-14);
    }
}

#[test]
fn streamed_moments_track_direct_f64_windows() {
    const K_M02: f64 = 0.078;
    const K_M00: f64 = 0.30;
    const K_M01: f64 = 1.0 - K_M02 - K_M00;
    const K_M12: f64 = 0.078;
    const K_M10: f64 = 0.23;
    const K_M11: f64 = 1.0 - K_M12 - K_M10;
    const K_M20: f64 = 0.243_422_69;
    const K_M21: f64 = 0.204_767_45;
    const K_M22: f64 = 1.0 - K_M20 - K_M21;
    const K_B0: f64 = 0.003_793_073_4;

    let xy = |p: [u8; 3]| {
        let [r, g, b] = p.map(|x| {
            let v = f64::from(x) / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                libm::pow((v + 0.055) / 1.055, 2.4)
            }
        });
        let sample = |a: f64, d: f64, c: f64| (r * a + g * d + b * c + K_B0).cbrt();
        let l = sample(K_M00, K_M01, K_M02) - K_B0.cbrt();
        let m = sample(K_M10, K_M11, K_M12) - K_B0.cbrt();
        let s = sample(K_M20, K_M21, K_M22) - K_B0.cbrt();
        let y = (l + m) * 0.5;
        [(l - m) * 7.0 + 0.42, y + 0.01, s - y + 0.55]
    };
    let reflect = |mut x: isize, n: usize| {
        if n == 1 {
            return 0;
        }
        let high = n as isize - 1;
        while x < 0 || x > high {
            x = if x < 0 { -x } else { 2 * high - x };
        }
        x as usize
    };
    for (w, h, recipe) in [(1, 3, 2), (3, 1, 5), (17, 13, 4), (31, 23, 3), (33, 17, 7)] {
        let (a, b) = pair(w, h, recipe);
        let result = compute(view(&a, w, h), view(&b, w, h), Variant::AlgS5, false).unwrap();
        let mut images = [
            a.into_iter().map(xy).collect::<Vec<_>>(),
            b.into_iter().map(xy).collect(),
        ];
        let (mut w, mut h) = (w, h);
        for (s, scale) in result.features.iter().enumerate() {
            for (c, terms) in scale.iter().enumerate() {
                let mut expect = [0.0; 3];
                for y in 0..h {
                    for x in 0..w {
                        let mut a = [0.0; 121];
                        let mut b = [0.0; 121];
                        for (i, (dy, dx)) in (-5..=5)
                            .flat_map(|dy| (-5..=5).map(move |dx| (dy, dx)))
                            .enumerate()
                        {
                            let ixy = reflect(y as isize + dy, h) * w + reflect(x as isize + dx, w);
                            a[i] = images[0][ixy][c];
                            b[i] = images[1][ixy][c];
                        }
                        let error: [f64; 121] = core::array::from_fn(|i| a[i] - b[i]);
                        let mean = |v: &[f64; 121]| v.iter().sum::<f64>() / 121.0;
                        let variance = |v: &[f64; 121]| {
                            let m = mean(v);
                            v.iter().map(|v| (v - m).powi(2)).sum::<f64>() / 121.0
                        };
                        expect[0] +=
                            mean(&error).powi(2) / (mean(&a).powi(2) + mean(&b).powi(2) + 0.0009);
                        expect[1] += variance(&error) / (variance(&a) + variance(&b) + 0.0009);
                        expect[2] += (images[0][y * w + x][c] - images[1][y * w + x][c]).powi(2);
                    }
                }
                for (i, idx) in [0, 3, 8].into_iter().enumerate() {
                    let expected = expect[i] / (w * h) as f64;
                    let actual = terms[idx];
                    let abs = (actual - expected).abs();
                    assert!(
                        abs < 2e-5,
                        "{w}x{h} scale {s} channel {c} feature {idx}: {actual} vs {expected}"
                    );
                }
            }
            let downsample = |image: Vec<[f64; 3]>| {
                let mut out = Vec::new();
                for y in (0..h).step_by(2) {
                    for x in (0..w).step_by(2) {
                        let right = (x + 1).min(w - 1);
                        let down = (y + 1).min(h - 1);
                        out.push(core::array::from_fn(|c| {
                            (image[y * w + x][c]
                                + image[y * w + right][c]
                                + image[down * w + x][c]
                                + image[down * w + right][c])
                                / 4.0
                        }));
                    }
                }
                out
            };
            images = images.map(downsample);
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
    }
}

#[test]
fn fx2_and_500nit_symmetry_identity_and_thread_parity() {
    #[cfg(feature = "threads")]
    let pools = [1, 2, 4, 8, 16].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    for (w, h, recipe) in [(1, 1, 4), (17, 13, 4), (64, 64, 5), (256, 191, 3)] {
        let (a, b) = pair(w, h, recipe);
        let a_view = view(&a, w, h);
        let b_view = view(&b, w, h);

        for variant in SYM_VARIANTS {
            if variant != Variant::AlgS4 {
                continue;
            }
            let base = compute(a_view, b_view, Variant::AlgS4, false).unwrap();
            let fx255_ab = extract_fx2(
                a_view,
                b_view,
                Variant::AlgS4,
                IntensityTarget::Nits255,
                false,
            )
            .unwrap();
            let fx255_ba = extract_fx2(
                b_view,
                a_view,
                Variant::AlgS4,
                IntensityTarget::Nits255,
                false,
            )
            .unwrap();
            for s in 0..4 {
                for c in 0..3 {
                    for k in 0..COMMON {
                        assert_eq!(
                            base.features[s][c][k].to_bits(),
                            fx255_ab.features[s][c][k].to_bits(),
                            "Nits255 feature mismatch at s={s} c={c} k={k}"
                        );
                    }
                    assert_eq!(
                        fx255_ab.scale_fragility[s][c].to_bits(),
                        fx255_ba.scale_fragility[s][c].to_bits(),
                    );
                    let f = fx255_ab.scale_fragility[s][c];
                    assert!(f.is_finite() && f > 0.0 && f <= 1.0, "frag={f}");
                }
            }
            assert_eq!(
                fx255_ab.alg_s4_fx2_inputs().map(f64::to_bits),
                fx255_ba.alg_s4_fx2_inputs().map(f64::to_bits),
            );
        }

        #[cfg(feature = "threads")]
        if (w, h) == (256, 191) {
            for pool in &pools {
                for target in [IntensityTarget::Nits255, IntensityTarget::Nits500] {
                    let expected_ref =
                        extract_fx2(a_view, b_view, Variant::RefS4, target, false).unwrap();
                    let par_ref = pool
                        .install(|| extract_fx2(a_view, b_view, Variant::RefS4, target, true))
                        .unwrap();
                    assert_eq!(
                        expected_ref.ref_s4_fx2_inputs().map(f64::to_bits),
                        par_ref.ref_s4_fx2_inputs().map(f64::to_bits),
                    );
                    let expected_fast =
                        extract_fx2(a_view, b_view, Variant::FastRefS4, target, false).unwrap();
                    let par_fast = pool
                        .install(|| extract_fx2(a_view, b_view, Variant::FastRefS4, target, true))
                        .unwrap();
                    assert_eq!(
                        expected_fast.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                        par_fast.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                    );
                    let expected_3ch =
                        extract_fx2(a_view, b_view, Variant::FastRef3ChS4, target, false).unwrap();
                    let par_3ch = pool
                        .install(|| {
                            extract_fx2(a_view, b_view, Variant::FastRef3ChS4, target, true)
                        })
                        .unwrap();
                    assert_eq!(
                        expected_3ch.fast_ref_3ch_s4_fx2_inputs().map(f64::to_bits),
                        par_3ch.fast_ref_3ch_s4_fx2_inputs().map(f64::to_bits),
                    );
                    let expected_haar =
                        extract_fx2(a_view, b_view, Variant::FastRefHaarS4, target, false).unwrap();
                    let par_haar = pool
                        .install(|| {
                            extract_fx2(a_view, b_view, Variant::FastRefHaarS4, target, true)
                        })
                        .unwrap();
                    assert_eq!(
                        expected_haar
                            .fast_ref_haar_s4_fx2_inputs()
                            .map(f64::to_bits),
                        par_haar.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                    );
                    assert_eq!(
                        expected_fast.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                        expected_haar.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                    );
                    let expected_unified =
                        extract_fx2(a_view, b_view, Variant::FastRefUnifiedS4, target, false)
                            .unwrap();
                    let par_unified = pool
                        .install(|| {
                            extract_fx2(a_view, b_view, Variant::FastRefUnifiedS4, target, true)
                        })
                        .unwrap();
                    assert_eq!(
                        expected_unified
                            .fast_ref_haar_s4_fx2_inputs()
                            .map(f64::to_bits),
                        par_unified.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                    );
                    assert_eq!(
                        expected_fast.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                        expected_unified.fast_ref_s4_fx2_inputs().map(f64::to_bits),
                    );
                    // Also verify FastRefS4 matches FastRef3ChS4 bit-for-bit on Y at scale 0 and X,Y,B at scales 1..3!
                    for s in 0..4 {
                        let chans: &[usize] = if s == 0 { &[1] } else { &[0, 1, 2] };
                        for &c in chans {
                            assert_eq!(
                                expected_fast.features[s][c].map(f64::to_bits),
                                expected_3ch.features[s][c].map(f64::to_bits),
                            );
                            assert_eq!(
                                expected_fast.scale_fragility[s][c].to_bits(),
                                expected_3ch.scale_fragility[s][c].to_bits(),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn spline_payload_roundtrip_and_monotone_pchip() {
    let xs = [-2.5_f64, -1.0, -0.25, 0.0];
    let ys = [15.0_f64, 58.5, 89.25, 100.0];
    let enc = super::encode_spline_payload(&xs, &ys);
    let (dec_x, dec_y) = super::parse_spline_payload(&enc).expect("valid spline payload");
    assert_eq!(dec_x, xs);
    assert_eq!(dec_y, ys);
    let derivs = pchip_derivs(&dec_x, &dec_y);
    let mut prev = f64::NEG_INFINITY;
    for step in -30..=5 {
        let x = step as f64 * 0.1;
        let v = super::pchip_eval_capped(x, &dec_x, &dec_y, &derivs);
        assert!(v.is_finite() && v <= 100.0);
        assert!(v >= prev - 1e-12, "non-monotone at x={x}: {v} < {prev}");
        prev = v;
    }
    assert_eq!(
        super::pchip_eval_capped(0.0, &dec_x, &dec_y, &derivs),
        100.0
    );

    for (env_key, variant, dim) in [
        ("RIQA_VERIFY_REFREV8_DIR", Variant::RefS4, 912usize),
        ("RIQA_VERIFY_FASTREFREV8_DIR", Variant::FastRefS4, 300usize),
        (
            "RIQA_VERIFY_FASTREF3CH_DIR",
            Variant::FastRef3ChS4,
            360usize,
        ),
        (
            "RIQA_VERIFY_FASTREFHAAR_DIR",
            Variant::FastRefHaarS4,
            324usize,
        ),
        (
            "RIQA_VERIFY_FASTREFHAAR312_DIR",
            Variant::FastRefHaarS4,
            312usize,
        ),
    ] {
        if let Some(dir) = std::env::var_os(env_key) {
            let root = std::path::PathBuf::from(dir);
            let bake_bytes =
                std::fs::read(root.join("runs/stageB/refrev8_255/s0/calibrated_bake.bin")).unwrap();
            let scorer =
                super::BakedRev8Scorer::from_bytes(&bake_bytes, variant, IntensityTarget::Nits255)
                    .unwrap();
            let (a_px, _) = pair(64, 64, 4);
            let id_res = scorer
                .compute(view(&a_px, 64, 64), view(&a_px, 64, 64), false)
                .unwrap();
            assert_eq!(id_res.score, 100.0);

            let feat_raw =
                std::fs::read(root.join("splits/tid2013_dev/refrev8_nits255_f32.bin")).unwrap();
            let feats: Vec<f32> = feat_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let res_json: serde_json::Value = serde_json::from_slice(
                &std::fs::read(root.join("runs/stageB/refrev8_255/s0/result.json")).unwrap(),
            )
            .unwrap();
            let preds = res_json["evals"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == "tid2013_dev")
                .unwrap()["preds_cal"]
                .as_array()
                .unwrap();
            assert_eq!(preds.len() * dim, feats.len());
            let mut max_abs_diff = 0.0_f64;
            for (i, pv) in preds.iter().enumerate() {
                let expected = pv.as_f64().unwrap();
                let got = scorer
                    .score_fx2_f32(&feats[i * dim..(i + 1) * dim])
                    .unwrap();
                max_abs_diff = max_abs_diff.max((got - expected).abs());
            }
            assert!(
                max_abs_diff < 1e-5,
                "{env_key} BakedRev8Scorer vs trainer preds_cal max_abs_diff={max_abs_diff}"
            );
        }
    }
}

#[test]
fn fast_ref_haar_s4_nyquist_subsampling_and_transpose_invariance() {
    let (w, h) = (64usize, 64usize);
    let base = vec![[148u8, 148, 148]; w * h];
    let mut prev_d_art = 0.0_f64;
    let mut prev_d_mae = 0.0_f64;

    // 1. Pure scale-0 zero-mean 2x2 Nyquist chroma checkerboard (`[+d, -d; -d, +d]`):
    //    `FastRefS4` is blind on chroma, whereas `FastRefHaarS4` fires strictly monotonically on `D`!
    for step in [4i16, 12, 24, 40] {
        let mut dist = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let s = if ((x & 1) ^ (y & 1)) == 0 {
                    step
                } else {
                    -step
                };
                // Keep green roughly compensating red+blue so 2x2 average is identical to [148,148,148].
                dist.push([
                    (148 + s).clamp(0, 255) as u8,
                    (148 - s / 2).clamp(0, 255) as u8,
                    (148 + s / 2).clamp(0, 255) as u8,
                ]);
            }
        }
        let ext = extract_fx2(
            view(&base, w, h),
            view(&dist, w, h),
            Variant::FastRefHaarS4,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();
        let fx = &ext.features[0][0];
        assert_eq!(
            fx[HAAR_START], 0.0,
            "HV mae must stay 0 on pure D checkerboard"
        );
        assert_eq!(
            fx[HAAR_START + 2],
            0.0,
            "HV det_l2 must stay 0 on pure D checkerboard"
        );
        assert_eq!(
            fx[HAAR_START + 3],
            0.0,
            "D det_l2 must stay 0 when flat ref gains checkerboard"
        );
        assert_eq!(
            fx[HAAR_START + 4],
            0.0,
            "HV art_l4 must stay 0 on pure D checkerboard"
        );
        assert!(fx[HAAR_START + 1] > prev_d_mae);
        assert!(fx[HAAR_START + 5] > prev_d_art);
        prev_d_mae = fx[HAAR_START + 1];
        prev_d_art = fx[HAAR_START + 5];
    }

    // 2. 4:4:4 -> 4:2:2 horizontal chroma subsampling & exact transpose invariance on Haar slots!
    let mut stripes_v = Vec::with_capacity(w * h);
    let mut stripes_v_422 = Vec::with_capacity(w * h);
    for _y in 0..h {
        for x in 0..w {
            stripes_v.push(if x % 2 == 0 {
                [210, 80, 90]
            } else {
                [80, 145, 210]
            });
            stripes_v_422.push([156, 117, 161]);
        }
    }
    let transpose = |img: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                out[x * h + y] = img[y * w + x];
            }
        }
        out
    };
    let stripes_h = transpose(&stripes_v);
    let stripes_h_244 = transpose(&stripes_v_422);

    let ext_v = extract_fx2(
        view(&stripes_v, w, h),
        view(&stripes_v_422, w, h),
        Variant::FastRefHaarS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let ext_h = extract_fx2(
        view(&stripes_h, w, h),
        view(&stripes_h_244, w, h),
        Variant::FastRefHaarS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    for c in [0usize, 2usize] {
        assert!(ext_v.features[0][c][HAAR_START + 2] > 0.05);
        assert_eq!(ext_v.features[0][c][HAAR_START + 4], 0.0);
        for k in HAAR_START..(HAAR_START + 6) {
            assert!(
                (ext_v.features[0][c][k] - ext_h.features[0][c][k]).abs() < 1e-6,
                "transpose mismatch ch={c} slot={k}: {} vs {}",
                ext_v.features[0][c][k],
                ext_h.features[0][c][k]
            );
        }
        assert!((ext_v.scale_fragility[0][c] - ext_h.scale_fragility[0][c]).abs() < 1e-6);
    }
}

#[test]
fn fast_ref_unified_s4_masks_luma_edge_siting_while_keeping_nyquist_phase_and_transpose() {
    let (w, h) = (64usize, 64usize);

    // 1. Sharp vertical achromatic luma step (`[30,30,30] -> [225,225,225]`) with a 0.5px 4:2:0
    //    chroma-siting shift at the edge (`x == 31, 32`, placed inside separate 2x2 cells `30..32`
    //    and `32..34`? Even better: place the luma step inside a 2x2 cell `x == 30 vs x >= 31`!).
    let mut edge_ref = Vec::with_capacity(w * h);
    let mut edge_sited = Vec::with_capacity(w * h);
    for _y in 0..h {
        for x in 0..w {
            let v = if x < 31 { 30u8 } else { 225u8 };
            edge_ref.push([v, v, v]);
            if x == 30 {
                edge_sited.push([42, 26, 42]);
            } else if x == 31 {
                edge_sited.push([213, 229, 213]);
            } else {
                edge_sited.push([v, v, v]);
            }
        }
    }
    let unmasked = extract_fx2(
        view(&edge_ref, w, h),
        view(&edge_sited, w, h),
        Variant::FastRefHaarS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let unified = extract_fx2(
        view(&edge_ref, w, h),
        view(&edge_sited, w, h),
        Variant::FastRefUnifiedS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    for c in [0usize, 2usize] {
        let art_unmasked = unmasked.features[0][c][HAAR_START + 4];
        let art_unified = unified.features[0][c][HAAR_START + 4];
        assert!(
            art_unmasked > 0.005 && art_unified * 2.0 < art_unmasked,
            "luma-edge siting art_l4 should be suppressed >2.0x at k_y=2.0 on ch={c}: unmasked={art_unmasked} unified={art_unified}"
        );
    }

    // 2. k_y == 0.0 matches FastRefHaarS4 bit-closely on det_l2 / art_l4 (`slots 44..47`) and scale_fragility!
    let ky0 = extract_fx2_unified_ky(
        view(&edge_ref, w, h),
        view(&edge_sited, w, h),
        IntensityTarget::Nits255,
        0.0,
        false,
    )
    .unwrap();
    for c in [0usize, 2usize] {
        for k in (HAAR_START + 2)..(HAAR_START + 6) {
            assert!(
                (ky0.features[0][c][k] - unmasked.features[0][c][k]).abs() < 1e-7,
                "k_y=0 mismatch ch={c} slot={k}"
            );
        }
        assert!((ky0.scale_fragility[0][c] - unmasked.scale_fragility[0][c]).abs() < 1e-7);
    }

    // 3. Pure 2x2 chroma phase inversion (`ha = +c` -> `hb = -c` with `|hb| == |ha|`):
    //    `det_l2 == 0` and `art_l4 == 0`, yet signed-phase-sensitive `haar_hv_pjnd` (`HAAR_START`) fires!
    let mut phase_ref = Vec::with_capacity(w * h);
    let mut phase_flip = Vec::with_capacity(w * h);
    for _y in 0..h {
        for x in 0..w {
            let a = [190, 120, 90];
            let b = [90, 154, 190];
            if x % 2 == 0 {
                phase_ref.push(a);
                phase_flip.push(b);
            } else {
                phase_ref.push(b);
                phase_flip.push(a);
            }
        }
    }
    let flip_ext = extract_fx2(
        view(&phase_ref, w, h),
        view(&phase_flip, w, h),
        Variant::FastRefUnifiedS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    for c in [0usize, 2usize] {
        assert_eq!(flip_ext.features[0][c][HAAR_START + 2], 0.0);
        assert_eq!(flip_ext.features[0][c][HAAR_START + 4], 0.0);
        assert!(
            flip_ext.features[0][c][HAAR_START] > 0.15,
            "signed-phase PJND must catch 180-deg 2x2 chroma phase flip on ch={c}: {}",
            flip_ext.features[0][c][HAAR_START]
        );
    }

    // 4. Strictly monotone on 2x2 Nyquist checkerboard and transpose-invariant!
    let base = vec![[148u8, 148, 148]; w * h];
    let mut prev_pjnd = 0.0_f64;
    let mut prev_art = 0.0_f64;
    for step in [4i16, 12, 24, 40] {
        let mut dist = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let s = if ((x & 1) ^ (y & 1)) == 0 {
                    step
                } else {
                    -step
                };
                dist.push([
                    (148 + s).clamp(0, 255) as u8,
                    (148 - s / 2).clamp(0, 255) as u8,
                    (148 + s / 2).clamp(0, 255) as u8,
                ]);
            }
        }
        let ext = extract_fx2(
            view(&base, w, h),
            view(&dist, w, h),
            Variant::FastRefUnifiedS4,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();
        let fx = &ext.features[0][0];
        assert!(fx[HAAR_START + 1] > prev_pjnd);
        assert!(fx[HAAR_START + 5] > prev_art);
        prev_pjnd = fx[HAAR_START + 1];
        prev_art = fx[HAAR_START + 5];
    }

    let transpose = |img: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                out[x * h + y] = img[y * w + x];
            }
        }
        out
    };
    let edge_ref_t = transpose(&edge_ref);
    let edge_sited_t = transpose(&edge_sited);
    let unified_t = extract_fx2(
        view(&edge_ref_t, w, h),
        view(&edge_sited_t, w, h),
        Variant::FastRefUnifiedS4,
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    for c in [0usize, 2usize] {
        for k in HAAR_START..(HAAR_START + 6) {
            assert!(
                (unified.features[0][c][k] - unified_t.features[0][c][k]).abs() < 1e-6,
                "unified transpose mismatch ch={c} slot={k}: {} vs {}",
                unified.features[0][c][k],
                unified_t.features[0][c][k]
            );
        }
    }
}

#[test]
fn warm_fast_ref_zero_ulp_parity_block_map_and_multi_bit_depth_inputs() {
    use super::{LinearRgbF32Rows, PixelInput, Rgb16Rows, WarmFastRef, extract_fx2_with_block_map};
    use zenpixels::{PixelDescriptor, PixelSlice};

    #[cfg(feature = "threads")]
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();

    // 1. 0-ULP bit-exact parity of WarmFastRef vs one-shot FastRefUnifiedS4 across sizes, targets, & threads!
    for (w, h, recipe) in [(1, 3, 2), (17, 13, 4), (64, 64, 5), (256, 191, 3)] {
        let (a, b) = pair(w, h, recipe);
        let va = view(&a, w, h);
        let vb = view(&b, w, h);
        for target in [IntensityTarget::Nits255, IntensityTarget::Nits500] {
            let one_shot = extract_fx2(va, vb, Variant::FastRefUnifiedS4, target, false).unwrap();
            let warm = WarmFastRef::new(va, target, false);
            let warm_ext = warm.extract_fx2(vb, false).unwrap();
            assert_eq!(
                one_shot.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                warm_ext.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                "WarmFastRef 1T bit mismatch at {w}x{h} {target:?}"
            );
            let (map_ext, bmap) = extract_fx2_with_block_map(va, vb, target, false).unwrap();
            assert_eq!(
                one_shot.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                map_ext.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                "BlockMap path altered scalar features at {w}x{h}"
            );
            assert_eq!(bmap.blocks_w, w.div_ceil(8));
            assert_eq!(bmap.blocks_h, h.div_ceil(8));
            assert!(bmap.jnd.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(bmap.masking.iter().all(|v| v.is_finite() && *v >= 1.0));

            #[cfg(feature = "threads")]
            if (w, h) == (256, 191) {
                let (par_ext, par_map) = pool
                    .install(|| warm.extract_fx2_with_block_map(vb, true))
                    .unwrap();
                assert_eq!(
                    one_shot.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                    par_ext.fast_ref_haar_s4_fx2_inputs().map(f64::to_bits),
                    "WarmFastRef 8T bit mismatch"
                );
                for (m1, m8) in bmap.jnd.iter().zip(&par_map.jnd) {
                    assert_eq!(m1.to_bits(), m8.to_bits(), "BlockMap 1T vs 8T bit mismatch");
                }
            }
        }
    }

    // 2. BlockMap spatial localization: localized 16x16 blur vs localized 16x16 ringing/Nyquist!
    let (w, h) = (64usize, 64usize);
    let mut ref_tex = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            // Textured background in top-left quadrant (0..32, 0..32), flat in bottom-right (32..64, 32..64)
            let v = if x < 32 && y < 32 {
                if (x + y) % 2 == 0 { 92 } else { 164 }
            } else {
                128
            };
            ref_tex.push([v, v, v]);
        }
    }
    let mut dist_loc = ref_tex.clone();
    for y in 0..32 {
        for x in 0..32 {
            // Blur top-left quadrant (0..32, 0..32) to flat 128 -> pure detail_loss at interior tile (1, 1)!
            dist_loc[y * w + x] = [128, 128, 128];
        }
    }
    for y in 36..60 {
        for x in 36..60 {
            // Add checkerboard artifact in flat blocks (5..7, 5..7) -> pure artifact_gain!
            let s = if ((x & 1) ^ (y & 1)) == 0 {
                26i16
            } else {
                -26i16
            };
            dist_loc[y * w + x] = [(128 + s) as u8, (128 - s / 2) as u8, (128 + s / 2) as u8];
        }
    }
    let (_, bmap) = extract_fx2_with_block_map(
        view(&ref_tex, w, h),
        view(&dist_loc, w, h),
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let blur_tile = bmap.at(1, 1); // interior of blurred textured region (far from step edge at 32)
    let art_tile = bmap.at(5, 5); // interior of ringing flat region
    let clean_tile = bmap.at(6, 1); // untouched flat region
    assert!(
        blur_tile[1] > 0.1 && blur_tile[1] > 5.0 * blur_tile[2],
        "blurred tile must be detail_loss dominated: {blur_tile:?}"
    );
    assert!(
        art_tile[2] > 0.1 && art_tile[2] > 5.0 * art_tile[1],
        "artifact tile must be artifact_gain dominated: {art_tile:?}"
    );
    assert_eq!(clean_tile[0], 0.0, "untouched block must have 0.0 jnd");
    let ref_mask = WarmFastRef::new(view(&ref_tex, w, h), IntensityTarget::Nits255, false)
        .reference_masking_map();
    assert!(
        ref_mask.at(2, 2)[3] > ref_mask.at(6, 6)[3] + 0.15,
        "textured region must have higher reference masking than flat region"
    );

    // 3. Multi-bit-depth parity: u8 * 257 == Rgb16Rows, srgb_u8_to_linear == LinearRgbF32Rows, and strided PixelSlice!
    let (a8, b8) = pair(33, 19, 4);
    let expected = super::extract_fx2_input(
        PixelInput::from(view(&a8, 33, 19)),
        PixelInput::from(view(&b8, 33, 19)),
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();

    let a16: Vec<[u16; 3]> = a8.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
    let b16: Vec<[u16; 3]> = b8.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
    let got16 = super::extract_fx2_input(
        PixelInput::from(Rgb16Rows::new(&a16, 33, 19, 33).unwrap()),
        PixelInput::from(Rgb16Rows::new(&b16, 33, 19, 33).unwrap()),
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();
    let af32: Vec<[f32; 3]> = a8
        .iter()
        .map(|p| p.map(linear_srgb::default::srgb_u8_to_linear))
        .collect();
    let bf32: Vec<[f32; 3]> = b8
        .iter()
        .map(|p| p.map(linear_srgb::default::srgb_u8_to_linear))
        .collect();
    let gotf32 = super::extract_fx2_input(
        PixelInput::from(LinearRgbF32Rows::new(&af32, 33, 19, 33).unwrap()),
        PixelInput::from(LinearRgbF32Rows::new(&bf32, 33, 19, 33).unwrap()),
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();

    // Non-packed RGBA16 PixelSlice (stride = 35 * 8 = 280 bytes, strips alpha) +
    // odd-pixel-padded RGB16 PixelSlice (stride = 34 * 6 = 204 bytes, 204 % 8 == 4 -> unaligned!)
    let rgba_stride = 35 * 8;
    let rgb_stride = 34 * 6;
    let mut raw_a = vec![0u8; 19 * rgba_stride];
    let mut raw_b = vec![0u8; 19 * rgb_stride];
    for y in 0..19 {
        for x in 0..33 {
            let pa = a16[y * 33 + x];
            let pb = b16[y * 33 + x];
            let off_a = y * rgba_stride + x * 8;
            raw_a[off_a..off_a + 2].copy_from_slice(&pa[0].to_ne_bytes());
            raw_a[off_a + 2..off_a + 4].copy_from_slice(&pa[1].to_ne_bytes());
            raw_a[off_a + 4..off_a + 6].copy_from_slice(&pa[2].to_ne_bytes());
            raw_a[off_a + 6..off_a + 8].copy_from_slice(&65535u16.to_ne_bytes());
            let off_b = y * rgb_stride + x * 6;
            raw_b[off_b..off_b + 2].copy_from_slice(&pb[0].to_ne_bytes());
            raw_b[off_b + 2..off_b + 4].copy_from_slice(&pb[1].to_ne_bytes());
            raw_b[off_b + 4..off_b + 6].copy_from_slice(&pb[2].to_ne_bytes());
        }
    }
    let ps_a = PixelSlice::new(&raw_a, 33, 19, rgba_stride, PixelDescriptor::RGBA16_SRGB).unwrap();
    let ps_b = PixelSlice::new(&raw_b, 33, 19, rgb_stride, PixelDescriptor::RGB16_SRGB).unwrap();
    let got_ps = super::extract_fx2_input(
        PixelInput::from_pixel_slice(ps_a).unwrap(),
        PixelInput::from_pixel_slice(ps_b).unwrap(),
        IntensityTarget::Nits255,
        false,
    )
    .unwrap();

    for (&e, (&g16, (&gf, &gp))) in expected.fast_ref_haar_s4_fx2_inputs().iter().zip(
        got16.fast_ref_haar_s4_fx2_inputs().iter().zip(
            gotf32
                .fast_ref_haar_s4_fx2_inputs()
                .iter()
                .zip(got_ps.fast_ref_haar_s4_fx2_inputs().iter()),
        ),
    ) {
        assert!(
            (e - g16).abs() < 5e-6,
            "u8*257 vs u16 mismatch: {e} vs {g16}"
        );
        assert_eq!(e.to_bits(), gf.to_bits(), "u8 vs linear f32 bit mismatch");
        assert_eq!(
            g16.to_bits(),
            gp.to_bits(),
            "u16 vs odd-strided RGBA16 PixelSlice bit mismatch"
        );
    }
}

#[test]
fn ultrafast_variants_symmetry_nyquist_siting_and_warm_zero_ulp() {
    use super::WarmUltraFastRef;

    #[cfg(feature = "threads")]
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();

    // 1. 0-ULP bit-exact parity of WarmUltraFastRef vs one-shot UltraFastRefUnifiedS4 across odd/tiny/strip dims!
    for (w, h, recipe) in [
        (1, 3, 2),
        (17, 13, 4),
        (64, 64, 5),
        (256, 191, 3),
        (840, 944, 1),
    ] {
        let (a, b) = pair(w, h, recipe);
        let va = view(&a, w, h);
        let vb = view(&b, w, h);
        for target in [IntensityTarget::Nits255, IntensityTarget::Nits500] {
            let one_shot =
                extract_fx2(va, vb, Variant::UltraFastRefUnifiedS4, target, false).unwrap();
            let warm = WarmUltraFastRef::new(va, target, false);
            let warm_ext = warm.extract_fx2(vb, false).unwrap();
            assert_eq!(
                one_shot.ultra_fast_s01_fx2_inputs().map(f64::to_bits),
                warm_ext.ultra_fast_s01_fx2_inputs().map(f64::to_bits),
                "WarmUltraFastRef 1T bit mismatch at {w}x{h} {target:?}"
            );
            #[cfg(feature = "threads")]
            if matches!((w, h), (256, 191) | (840, 944)) {
                let par_ext = pool.install(|| warm.extract_fx2(vb, true)).unwrap();
                assert_eq!(
                    one_shot.ultra_fast_s01_fx2_inputs().map(f64::to_bits),
                    par_ext.ultra_fast_s01_fx2_inputs().map(f64::to_bits),
                    "WarmUltraFastRef 8T bit mismatch at {w}x{h} {target:?}"
                );
            }
        }
    }

    // 2. Transpose & 180-deg flip invariance of Haar + sa_proxy + s3_chroma_dc across U1..U4!
    let (w, h) = (64usize, 64usize);
    let (a, b) = pair(w, h, 4);
    let transpose = |img: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                out[x * h + y] = img[y * w + x];
            }
        }
        out
    };
    let flip180 = |img: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![[0u8; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                out[(h - 1 - y) * w + (w - 1 - x)] = img[y * w + x];
            }
        }
        out
    };
    let at = transpose(&a);
    let bt = transpose(&b);
    let af = flip180(&a);
    let bf = flip180(&b);

    for variant in [
        Variant::UltraFast2MomS4,
        Variant::FastRefHaarS01,
        Variant::UltraFastRefUnifiedS4,
        Variant::UltraFastHaarChromaS4,
    ] {
        let ext = extract_fx2(
            view(&a, w, h),
            view(&b, w, h),
            variant,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();
        let ext_t = extract_fx2(
            view(&at, w, h),
            view(&bt, w, h),
            variant,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();
        let ext_f = extract_fx2(
            view(&af, w, h),
            view(&bf, w, h),
            variant,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();

        // Check all non-block_excess slots (slot 41 = REF_START + 17 uses 8x8 phase x%8==7, y%8==7;
        // every other slot including sa_proxy pjnd, Haar s0..2, and s3_chroma_dc is transpose- & 180-deg-flip-invariant!)
        for s in 0..4 {
            for c in 0..3 {
                assert!(
                    (ext.scale_fragility[s][c] - ext_t.scale_fragility[s][c]).abs() < 2e-6,
                    "{variant:?} transpose fragility s={s} c={c}: {} vs {}",
                    ext.scale_fragility[s][c],
                    ext_t.scale_fragility[s][c]
                );
                if variant != Variant::FastRefHaarS01 {
                    assert!(
                        (ext.scale_fragility[s][c] - ext_f.scale_fragility[s][c]).abs() < 2e-6,
                        "{variant:?} flip180 fragility s={s} c={c}: {} vs {}",
                        ext.scale_fragility[s][c],
                        ext_f.scale_fragility[s][c]
                    );
                }
                for (k, (&v, (&vt, &vf))) in ext.features[s][c]
                    .iter()
                    .zip(ext_t.features[s][c].iter().zip(&ext_f.features[s][c]))
                    .enumerate()
                {
                    if k == REF_START + 17 {
                        continue;
                    }
                    assert!(
                        (v - vt).abs() < 2e-5,
                        "{variant:?} transpose s={s} c={c} slot={k} ({}): {v} vs {vt}",
                        FEATURE_NAMES[k]
                    );
                    assert!(
                        (v - vf).abs() < 2e-5,
                        "{variant:?} flip180 s={s} c={c} slot={k} ({}): {v} vs {vf}",
                        FEATURE_NAMES[k]
                    );
                }
            }
        }
    }

    // 3. Strict 2x2 Nyquist chroma monotonicity across U1..U4!
    let base = vec![[148u8, 148, 148]; w * h];
    for variant in [
        Variant::UltraFast2MomS4,
        Variant::FastRefHaarS01,
        Variant::UltraFastRefUnifiedS4,
        Variant::UltraFastHaarChromaS4,
    ] {
        let mut prev_score = 100.0_f64;
        for step in [4i16, 12, 24, 40] {
            let mut dist = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    let s = if ((x & 1) ^ (y & 1)) == 0 {
                        step
                    } else {
                        -step
                    };
                    dist.push([
                        (148 + s).clamp(0, 255) as u8,
                        (148 - s / 2).clamp(0, 255) as u8,
                        (148 + s / 2).clamp(0, 255) as u8,
                    ]);
                }
            }
            let res = compute(view(&base, w, h), view(&dist, w, h), variant, false).unwrap();
            assert!(
                res.score < prev_score,
                "{variant:?} failed 2x2 Nyquist monotonicity at step={step}: {} >= {prev_score}",
                res.score
            );
            prev_score = res.score;
        }
    }
}

#[test]
fn rev9_jnd_scorer_identity_monotonicity_and_warm_bit_exact() {
    use super::{
        IntensityTarget, PixelInput, Rev9JndScorer, Rgb16Rows, WarmUltraFastRef, eval_softplus_jnd,
    };

    let weights = [1.0 / 288.0; 288];
    let calibration = [1.0, 1.0, 0.0, 1.0];
    let scorer =
        Rev9JndScorer::from_params(weights, calibration, IntensityTarget::Nits255).unwrap();
    assert_eq!(eval_softplus_jnd(0.0, calibration), 0.0);
    for raw in [0.001, 0.01, 0.1, 1.0, 10.0] {
        assert!((eval_softplus_jnd(raw, calibration) - libm::log1p(raw)).abs() < 1e-13);
    }

    // 2. Identity == 0.0 JND and 0-ULP WarmUltraFastRef vs one-shot parity across 1T/8T & u16 strided!
    let w = 97usize;
    let h = 65usize;
    let (a, b) = pair(w, h, 5);
    let id = scorer
        .compute(view(&a, w, h), view(&a, w, h), true)
        .unwrap();
    assert_eq!(id.jnd, 0.0);
    assert_eq!(id.raw, 0.0);

    let one_1t = scorer
        .compute(view(&a, w, h), view(&b, w, h), false)
        .unwrap();
    let one_mt = scorer
        .compute(view(&a, w, h), view(&b, w, h), true)
        .unwrap();
    let warm = WarmUltraFastRef::new(view(&a, w, h), IntensityTarget::Nits255, true);
    let warm_1t = warm.score_rev9(view(&b, w, h), &scorer, false).unwrap();
    let warm_mt = warm.score_rev9(view(&b, w, h), &scorer, true).unwrap();
    assert_eq!(one_1t.jnd.to_bits(), one_mt.jnd.to_bits());
    assert_eq!(one_1t.jnd.to_bits(), warm_1t.jnd.to_bits());
    assert_eq!(one_1t.jnd.to_bits(), warm_mt.jnd.to_bits());
    assert_eq!(one_1t.raw.to_bits(), warm_mt.raw.to_bits());

    // Strided 16-bit sRGB input parity
    let stride16 = w + 5;
    let mut a16 = vec![[0u16; 3]; stride16 * h];
    let mut b16 = vec![[0u16; 3]; stride16 * h];
    for y in 0..h {
        for x in 0..w {
            a16[y * stride16 + x] = a[y * w + x].map(|v| u16::from(v) * 257);
            b16[y * stride16 + x] = b[y * w + x].map(|v| u16::from(v) * 257);
        }
    }
    let ra16 = PixelInput::Rgb16(Rgb16Rows::new(&a16, w, h, stride16).unwrap());
    let rb16 = PixelInput::Rgb16(Rgb16Rows::new(&b16, w, h, stride16).unwrap());
    let u16_one = scorer.compute_input(ra16, rb16, true).unwrap();
    let u16_warm = WarmUltraFastRef::new_input(ra16, IntensityTarget::Nits255, true)
        .score_rev9_input(rb16, &scorer, true)
        .unwrap();
    assert_eq!(u16_one.jnd.to_bits(), u16_warm.jnd.to_bits());
    assert!((u16_one.jnd - one_mt.jnd).abs() < 1e-4);

    // 3. Strict 2x2 Nyquist chroma monotonicity in JND (increasing distortion -> strictly higher JND)
    let base = vec![[148u8, 148, 148]; 64 * 64];
    let mut prev_jnd = 0.0_f64;
    for step in [4i16, 12, 24, 40] {
        let mut dist = Vec::with_capacity(64 * 64);
        for y in 0..64usize {
            for x in 0..64usize {
                let s = if ((x & 1) ^ (y & 1)) == 0 {
                    step
                } else {
                    -step
                };
                dist.push([
                    (148 + s).clamp(0, 255) as u8,
                    (148 - s / 2).clamp(0, 255) as u8,
                    (148 + s / 2).clamp(0, 255) as u8,
                ]);
            }
        }
        let res = scorer
            .compute(view(&base, 64, 64), view(&dist, 64, 64), false)
            .unwrap();
        assert!(
            res.jnd > prev_jnd,
            "Rev9 failed 2x2 Nyquist monotonicity at step={step}: {} <= {prev_jnd}",
            res.jnd
        );
        prev_jnd = res.jnd;
    }
}

#[test]
fn moments2_exact_zero_ulp_swap_symmetry_identity_and_nyquist_chroma() {
    for (w, h) in [
        (1usize, 1usize),
        (7, 5),
        (13, 19),
        (63, 47),
        (129, 97),
        (521, 389),
    ] {
        let mut a = Vec::with_capacity(w * h);
        let mut b = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let p = (x * 73 + y * 131 + (x ^ y) * 19) as u8;
                let q = (x * 41 + y * 97 + ((x + 3) ^ (y + 5)) * 29) as u8;
                a.push([p, p.wrapping_mul(3), p.wrapping_add(77)]);
                b.push([q.wrapping_add(11), q, q.wrapping_mul(5)]);
            }
        }
        let va = view(&a, w, h);
        let vb = view(&b, w, h);

        for target in [IntensityTarget::Nits255, IntensityTarget::Nits500] {
            // 1. Exact 0.0 on identity
            let id = extract_fx2(va, va, Variant::Moments2S4, target, true)
                .unwrap()
                .ultra_fast_s01_fx2_inputs();
            assert!(
                id.iter().all(|&v| v == 0.0 && !v.is_sign_negative()),
                "Moments2 identity nonzero at {w}x{h} {target:?}"
            );

            // 2. Exact 0-ULP swap symmetry & 1T vs MT determinism
            let ab_1t = extract_fx2(va, vb, Variant::Moments2S4, target, false)
                .unwrap()
                .ultra_fast_s01_fx2_inputs();
            let ba_1t = extract_fx2(vb, va, Variant::Moments2S4, target, false)
                .unwrap()
                .ultra_fast_s01_fx2_inputs();
            let ab_mt = extract_fx2(va, vb, Variant::Moments2S4, target, true)
                .unwrap()
                .ultra_fast_s01_fx2_inputs();
            let ba_mt = extract_fx2(vb, va, Variant::Moments2S4, target, true)
                .unwrap()
                .ultra_fast_s01_fx2_inputs();
            for k in 0..288 {
                assert_eq!(
                    ab_1t[k].to_bits(),
                    ba_1t[k].to_bits(),
                    "Moments2 1T swap ULP diff at {w}x{h} {target:?} feat {k}: {} vs {}",
                    ab_1t[k],
                    ba_1t[k]
                );
                assert_eq!(
                    ab_1t[k].to_bits(),
                    ab_mt[k].to_bits(),
                    "Moments2 1T vs MT diff at {w}x{h} {target:?} feat {k}"
                );
                assert_eq!(
                    ab_mt[k].to_bits(),
                    ba_mt[k].to_bits(),
                    "Moments2 MT swap ULP diff at {w}x{h} {target:?} feat {k}"
                );
            }
            if w * h > 16 {
                assert!(ab_1t.iter().any(|&v| v > 0.0));
            }
        }
    }

    // 3. LinearRgbF32 HDR (> 1.0 highlights up to 49.26 = 10,000 cd/m^2 / 203) 0-ULP swap symmetry
    let (hw, hh) = (73usize, 59usize);
    let mut ha = Vec::with_capacity(hw * hh);
    let mut hb = Vec::with_capacity(hw * hh);
    for i in 0..(hw * hh) {
        let t = (i as f32) / ((hw * hh) as f32);
        ha.push([t * 35.0, (t * 17.0).sin().abs() * 12.0, t * t * 48.0]);
        hb.push([t * 33.5 + 0.02, (t * 17.0).sin().abs() * 11.4, t * t * 46.0]);
    }
    let pa =
        crate::PixelInput::LinearRgbF32(crate::LinearRgbF32Rows::new(&ha, hw, hh, hw).unwrap());
    let pb =
        crate::PixelInput::LinearRgbF32(crate::LinearRgbF32Rows::new(&hb, hw, hh, hw).unwrap());
    let hdr_ab = crate::extract_fx2_moments2_input(pa, pb, IntensityTarget::Nits255, true)
        .unwrap()
        .ultra_fast_s01_fx2_inputs();
    let hdr_ba = crate::extract_fx2_moments2_input(pb, pa, IntensityTarget::Nits255, true)
        .unwrap()
        .ultra_fast_s01_fx2_inputs();
    for k in 0..288 {
        assert_eq!(
            hdr_ab[k].to_bits(),
            hdr_ba[k].to_bits(),
            "HDR swap diff at feat {k}"
        );
    }

    // 4. Strict 2x2 Nyquist chroma checkerboard monotonicity on Haar D PJND & MagL4
    let base = vec![[148u8, 148, 148]; 64 * 64];
    let mut prev_pjnd = 0.0_f64;
    let mut prev_mag4 = 0.0_f64;
    for step in [4i16, 12, 24, 40] {
        let mut dist = Vec::with_capacity(64 * 64);
        for y in 0..64usize {
            for x in 0..64usize {
                let s = if ((x & 1) ^ (y & 1)) == 0 {
                    step
                } else {
                    -step
                };
                dist.push([
                    (148 + s).clamp(0, 255) as u8,
                    (148 - s / 2).clamp(0, 255) as u8,
                    (148 + s / 2).clamp(0, 255) as u8,
                ]);
            }
        }
        let ext = extract_fx2(
            view(&base, 64, 64),
            view(&dist, 64, 64),
            Variant::Moments2S4,
            IntensityTarget::Nits255,
            false,
        )
        .unwrap();
        let fx = &ext.features[0][0];
        assert!(fx[HAAR_START + 1] > prev_pjnd);
        assert!(fx[HAAR_START + 5] > prev_mag4);
        prev_pjnd = fx[HAAR_START + 1];
        prev_mag4 = fx[HAAR_START + 5];
    }

    // 5. Moments2JndScorer & RefMoments2JndScorer: 0.0 identity, 0-ULP swap symmetry, monotonicity
    let (a64, b64) = pair(64, 64, 4);
    let va = view(&a64, 64, 64);
    let vb = view(&b64, 64, 64);
    for scorer in [
        crate::Moments2JndScorer::from_params(
            [1.0 / 288.0; 288],
            [1.0, 1.0, 0.0, 1.0],
            IntensityTarget::Nits255,
        )
        .unwrap(),
        crate::Moments2JndScorer::from_params(
            [1.0 / 576.0; 288],
            [1.0, 1.0, 0.0, 1.0],
            IntensityTarget::Nits255,
        )
        .unwrap(),
    ] {
        let id = scorer.compute(va, va, false).unwrap();
        assert_eq!(id.jnd.to_bits(), 0.0_f64.to_bits());
        assert_eq!(id.raw.to_bits(), 0.0_f64.to_bits());
        let ab = scorer.compute(va, vb, false).unwrap();
        let ba = scorer.compute(vb, va, false).unwrap();
        assert_eq!(ab.jnd.to_bits(), ba.jnd.to_bits());
        assert_eq!(ab.raw.to_bits(), ba.raw.to_bits());
        assert!(ab.jnd > 0.0 && ab.jnd.is_finite());
    }
    for ref_scorer in [
        crate::RefMoments2JndScorer::from_params(
            [1.0 / 288.0; 288],
            [1.0, 1.0, 0.0, 1.0],
            IntensityTarget::Nits255,
        )
        .unwrap(),
        crate::RefMoments2JndScorer::from_params(
            [1.0 / 576.0; 288],
            [1.0, 1.0, 0.0, 1.0],
            IntensityTarget::Nits255,
        )
        .unwrap(),
    ] {
        let id = ref_scorer.compute(va, va, false).unwrap();
        assert_eq!(id.jnd.to_bits(), 0.0_f64.to_bits());
        let ab = ref_scorer.compute(va, vb, false).unwrap();
        assert!(ab.jnd > 0.0 && ab.jnd.is_finite());
    }
}

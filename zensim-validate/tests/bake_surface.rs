//! Candidate serving/evaluation contract, including independent expected-value
//! fixtures and comparison with the pre-migration evaluator.
use serde_json::json;
use zenpredict::{Model, Predictor};
use zensim::{BakeScorer, RgbSlice, Zensim, ZensimProfile};
use zensim_validate::{bake_runtime as old, output_calibration_spline as spline};

fn linear(metadata: serde_json::Value) -> Model {
    linear_bias(metadata, -5.)
}

fn linear_bias(metadata: serde_json::Value, bias: f32) -> Model {
    let recipe = json!({
        "schema_hash": 1,
        "scaler_mean": [0.,0.], "scaler_scale": [1.,1.],
        "metadata": metadata,
        "layers": [{"in_dim":2, "out_dim":1,"activation":"identity",
                    "dtype":"f32", "weights":[2.,3.], "biases":[bias]}]
    });
    Model::from_bytes(&zenpredict_bake::bake_from_json_str(&recipe.to_string()).unwrap()).unwrap()
}

#[test]
fn declared_ids_are_gathered_and_short_or_malformed_rows_refuse() {
    let m = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":"1 3"}]));
    let mut s = BakeScorer::new(&m).unwrap();
    assert_eq!(
        s.score_features(&[99., 2., 99., 7.], 64, 64, None).unwrap(),
        20.
    );
    assert_eq!(
        s.score_features(&[99., -2., 99., -7.], 64, 64, None)
            .unwrap(),
        -30.
    );
    assert!(s.score_features(&[99., 2.], 64, 64, None).is_err());
    for ids in ["1 1", "3 1", "1", "bad", "1 65535"] {
        let m = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":ids}]));
        assert!(BakeScorer::new(&m).is_err(), "accepted {ids}");
    }
}

#[test]
fn cached_pair_identity_matches_pixels_without_treating_zero_rows_as_proof() {
    let metadata = json!([{"key":"zentrain.feature_ids","type":"utf8","text":"0 1"}]);
    let model = linear_bias(metadata.clone(), 80.);
    let head = linear_bias(metadata, -5.);
    let mut scorer = BakeScorer::new(&model)
        .unwrap()
        .with_linear_corruption_head(&head, 10.)
        .unwrap();
    let pixels = vec![[17, 35, 80]; 64];
    let image = RgbSlice::new(&pixels, 8, 8);
    let pixel = scorer.compute(&image, &image, None).unwrap();
    assert_eq!(pixel.score(), 100.);
    assert_eq!(
        scorer
            .score_features_with_identity(pixel.features(), 8, 8, None, true)
            .unwrap(),
        pixel.score()
    );
    // The same raw zero features without identity proof must still fire the
    // companion (head score -5 < deadband 10 => min(80, -5)). An inferred
    // "zero = identity" shortcut would fail this.
    assert_eq!(scorer.score_features(&[0., 0.], 8, 8, None).unwrap(), -5.);
    assert_eq!(
        scorer
            .score_features_with_identity(&[0., 0.], 8, 8, None, false)
            .unwrap(),
        -5.
    );
    // Head -155 is below the base's -70: the gate keeps the lower score.
    assert_eq!(
        scorer
            .score_features_with_identity(&[-30., -30.], 8, 8, None, false)
            .unwrap(),
        -155.
    );
    assert!(
        scorer
            .score_features_with_identity(&[], 8, 8, None, false)
            .is_err()
    );
}

fn assert_gradient(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        // Predictor arithmetic is f32; the finite probe is performed in f64.
        assert!((got - want).abs() < 0.002, "gradient[{i}]: {got} vs {want}");
    }
}

#[test]
fn candidate_sensitivities_preserve_feature_ids_and_negative_scores() {
    let model = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":"1 3"}]));
    let mut scorer = BakeScorer::new(&model).unwrap();
    for row in [[99., 2., 99., 7.], [99., -2., 99., -7.]] {
        let gradient = scorer
            .score_features_fd_gradient(&row, 64, 64, None)
            .unwrap();
        assert_gradient(&gradient, &[0., 2., 0., 3.]);
    }
    assert!(
        scorer
            .score_features_fd_gradient(&[1., 2.], 64, 64, None)
            .is_err()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        // Also reject nonfinite values in an unconsumed slot, rather than
        // manufacturing a sensitivity from undefined inputs/probes.
        assert!(
            scorer
                .score_features_fd_gradient(&[bad, 2., 99., 7.], 64, 64, None)
                .is_err()
        );
    }
    assert_gradient(
        &scorer
            .score_features_fd_gradient(&[99., 2., 99., 7.], 64, 64, None)
            .unwrap(),
        &[0., 2., 0., 3.],
    );
}

#[test]
fn candidate_sensitivities_include_ensemble_and_corruption_discontinuities() {
    let models = [linear(json!([])), linear_bias(json!([]), 5.)];
    let mut weighted = BakeScorer::ensemble(&models, Some(&[0.25, 0.75])).unwrap();
    assert_gradient(
        &weighted
            .score_features_fd_gradient(&[5., 5.], 64, 64, None)
            .unwrap(),
        &[2., 3.],
    );
    let mut gated = BakeScorer::ensemble(&models, None)
        .unwrap()
        .with_linear_corruption_head(&models[0], 20.)
        .unwrap();
    // Head score 15 < 20 and below the ensemble's 20: the head's slope.
    assert_gradient(
        &gated
            .score_features_fd_gradient(&[4., 4.], 64, 64, None)
            .unwrap(),
        &[2., 3.],
    );
    assert_gradient(
        &gated
            .score_features_fd_gradient(&[-2., -7.], 64, 64, None)
            .unwrap(),
        &[2., 3.],
    );
    // At the deadband the exact derivative follows the inactive companion
    // branch. A finite secant straddles the jump and is a different quantity.
    let crossing = gated
        .score_features_fd_gradient(&[5., 5.], 64, 64, None)
        .unwrap();
    assert_eq!(crossing, [2., 3.]);
    // Keep the independent score-jump checks: the derivative must not hide
    // or change the served forward's corruption boundary.
    for (axis, expected_secant) in [(0, 502.), (1, 503.)] {
        let mut up = [5., 5.];
        let mut down = up;
        up[axis] += 0.005;
        down[axis] -= 0.005;
        let secant = (gated.score_features(&up, 64, 64, None).unwrap()
            - gated.score_features(&down, 64, 64, None).unwrap())
            / 0.01;
        assert!((secant - expected_secant).abs() < 0.002);
    }
}

#[test]
fn malformed_present_metadata_is_not_treated_as_absent() {
    assert!(BakeScorer::new(&linear(json!([]))).is_ok());
    for key in [
        "zentrain.per_sample_alpha_head",
        "zentrain.hybrid_head",
        "zentrain.minmax_monotone_head",
        "zentrain.tanh_output_head",
        "zentrain.output_calibration_spline",
        "zentrain.per_codec_calibration",
    ] {
        let m = linear(json!([{"key":key,"type":"bytes","hex":"00"}]));
        assert!(BakeScorer::new(&m).is_err(), "accepted malformed {key}");
    }
}

#[test]
fn ensemble_and_corruption_composition_are_returned_by_the_surface() {
    let models = [linear(json!([])), linear_bias(json!([]), 5.)];
    let mut mean = BakeScorer::ensemble(&models, None).unwrap();
    assert_eq!(mean.score_features(&[5., 5.], 64, 64, None).unwrap(), 25.);
    let mut weighted = BakeScorer::ensemble(&models, Some(&[0.25, 0.75])).unwrap();
    assert_eq!(
        weighted.score_features(&[5., 5.], 64, 64, None).unwrap(),
        27.5
    );
    assert!(BakeScorer::ensemble(&models, Some(&[0.25, 0.25])).is_err());
    assert!(BakeScorer::ensemble(&[], None).is_err());
    let mut inactive = BakeScorer::ensemble(&models, None)
        .unwrap()
        .with_linear_corruption_head(&models[0], 20.)
        .unwrap();
    assert_eq!(
        inactive.score_features(&[5., 5.], 64, 64, None).unwrap(),
        25.
    );
    let mut active = BakeScorer::ensemble(&models, None)
        .unwrap()
        .with_linear_corruption_head(&models[0], 20.0001)
        .unwrap();
    // Head 20 < 20.0001 activates: min(perceptual 25, head 20).
    assert_eq!(active.score_features(&[5., 5.], 64, 64, None).unwrap(), 20.);
    // Head -10 is below the ensemble's -5, so the lower head score is kept.
    assert_eq!(
        active.score_features(&[-1., -1.], 64, 64, None).unwrap(),
        -10.
    );
}

#[test]
fn spline_endpoints_negative_tail_and_upper_cap_use_the_runtime_contract() {
    let mut payload = 2u32.to_le_bytes().to_vec();
    for v in [0.0f32, 0., 10., 100.] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let hex: String = payload.iter().map(|b| format!("{b:02x}")).collect();
    let model =
        linear(json!([{"key":"zentrain.output_calibration_spline","type":"bytes","hex":hex}]));
    let mut s = BakeScorer::new(&model).unwrap();
    // Network is 2*x + 3*y - 5; spline maps [0,10] to [0,100].
    for (x, expected) in [(0., -50.), (2.5, 0.), (5., 50.), (7.5, 100.), (10., 100.)] {
        assert_eq!(s.score_features(&[x, 0.], 64, 64, None).unwrap(), expected);
    }
    for (row, expected) in [
        ([-1., 1.], [20., 30.]),
        ([5., 1.], [20., 30.]),
        ([10., 10.], [0., 0.]),
    ] {
        assert_gradient(
            &s.score_features_fd_gradient(&row, 64, 64, None).unwrap(),
            &expected,
        );
    }
}

#[test]
fn shipped_bakes_match_explicit_forward_composition_on_full_feature_rows() {
    let bakes: &[&[u8]] = &[
        include_bytes!("../../zensim/weights/c_sdr_purity944_byid_2026-09-07.bin"),
        include_bytes!("../../zensim/weights/c_hdr_l1t1944_byid_2026-09-07.bin"),
        include_bytes!("../../zensim/weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin"),
    ];
    for bytes in bakes {
        let m = Model::from_bytes(bytes).unwrap();
        let mut surface = BakeScorer::new(&m).unwrap();
        let mut predictor = Predictor::new(&m);
        let alpha = old::extract_per_sample_alpha_head(&m);
        let hybrid = old::extract_hybrid_head(&m);
        let pin = old::extract_tanh_output_head_scale(&m);
        let spl = spline::extract(&m);
        let gather = old::CallerGather::for_model(&m);
        let mut scratch = vec![0.; m.caller_input_width()];
        let ids = zensim::declared_feature_ids(&m).unwrap();
        for i in 0..256 {
            let mut row = vec![0.; 944];
            for (j, id) in ids.iter().enumerate() {
                let u = ((i * 47 + j * 13) % 101) as f64 / 25. - 2.;
                row[*id as usize] =
                    f64::from(m.scaler_mean()[j]) + u * f64::from(m.scaler_scale()[j]);
            }
            gather.fill(&mut scratch, &row);
            let out = if m.has_nontrivial_feature_transforms() {
                predictor.predict_transformed(&scratch)
            } else {
                predictor.predict(&scratch)
            }
            .unwrap();
            let form = zensim::det_math::active_pow_form();
            let raw = if let Some((wa, ba, rw, rb, red, b, p)) = &alpha {
                zensim::score_math::per_sample_alpha_head(
                    out,
                    &zensim::score_math::PerSampleAlphaParams {
                        w_alpha: wa,
                        b_alpha: *ba,
                        rank_w: rw,
                        rank_b: *rb,
                        reducer_w: *red,
                        reducer_b: *b,
                        p_norm: *p,
                    },
                    form,
                )
            } else if let Some((rw, rb, a, red, b, p)) = &hybrid {
                zensim::score_math::hybrid_head(
                    out,
                    &zensim::score_math::HybridHeadParams {
                        rank_w: rw,
                        rank_b: *rb,
                        alpha_logit: *a,
                        reducer_w: *red,
                        reducer_b: *b,
                        p_norm: *p,
                    },
                    form,
                )
            } else {
                out[0] as f64
            };
            let pinned = pin.map_or(raw, |p| zensim::score_math::tanh_output_pin(raw, p, form));
            let expected = spl.as_ref().map_or(pinned, |s| spline::apply(pinned, s));
            let got = surface.score_features(&row, 64, 64, None).unwrap();
            assert_eq!(got.to_bits(), expected.to_bits(), "row {i}");
        }
    }
}

#[test]
fn pixel_and_cached_feature_surfaces_match_named_profile() {
    let profile = ZensimProfile::D;
    let bytes =
        include_bytes!("../../zensim/weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin");
    let model = Model::from_bytes(bytes).unwrap();
    let mut surface = BakeScorer::new(&model).unwrap();
    let src: Vec<[u8; 3]> = (0..96 * 80)
        .map(|i| {
            [
                (i % 239) as u8,
                ((i * 7) % 251) as u8,
                ((i * 13) % 253) as u8,
            ]
        })
        .collect();
    let dst: Vec<[u8; 3]> = src.iter().map(|p| [p[0] / 2, p[1], p[2]]).collect();
    let r = RgbSlice::new(&src, 96, 80);
    let d = RgbSlice::new(&dst, 96, 80);
    let expected = Zensim::new(profile).compute(&r, &d).unwrap();
    assert_eq!(
        surface.compute(&r, &d, None).unwrap().score().to_bits(),
        expected.score().to_bits()
    );
    assert_eq!(
        surface
            .score_features(expected.features(), 96, 80, None)
            .unwrap()
            .to_bits(),
        expected.score().to_bits()
    );
    assert_eq!(surface.compute(&r, &r, None).unwrap().score(), 100.);
    // An arbitrary zero feature row must still run the model, not claim identity.
    let linear = linear(json!([]));
    assert_eq!(
        BakeScorer::new(&linear)
            .unwrap()
            .score_features(&[0., 0.], 96, 80, None)
            .unwrap(),
        -5.
    );
}

#[test]
fn formula_revision_is_selected_per_bake_and_unknown_or_mixed_revisions_refuse() {
    let one = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":"1"}]));
    let two = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":"2"}]));
    assert!(BakeScorer::ensemble(&[one, two], None).is_err());
    for bad in ["", "999", "rev0", "second"] {
        let model = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":bad}]));
        assert!(BakeScorer::new(&model).is_err(), "{bad:?} must be unknown");
    }
    // Revision 4 became a KNOWN revision with REV4CANON (`FormulaRevision::Rev4`,
    // research-only): the eval surface must load Rev4 research bakes (the V3 dial
    // gate scores them); the served product entries refuse Rev4 separately.
    let four = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":"4"}]));
    assert!(
        BakeScorer::new(&four).is_ok(),
        "\"4\" is a known (research) revision"
    );
    // Rev5 is known under the registered local-window arithmetic contract.
    let five = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":"5"}]));
    assert!(BakeScorer::new(&five).is_ok(), "revision 5 is known");
    // Revision 3 is a KNOWN revision (issue #61): a bake declaring it loads,
    // and scoring its own feature rows is legitimate in any process. A NARROW
    // (basic/peak) bake also serves its PIXELS at its declared revision in
    // any process (CLAUDE.md Known Bugs 2026-09-18; the plan carries the
    // arithmetic). Only wide-family kernels, which still use the process
    // default, refuse a mismatch instead of pricing revision-3 coefficients
    // against revision-1 pixels.
    let three = linear(json!([{"key":"zentrain.formula_revision","type":"utf8","text":"3"}]));
    let mut surface = BakeScorer::new(&three).unwrap();
    assert_eq!(
        surface.score_features(&[0., 0.], 64, 64, None).unwrap(),
        -5.
    );
    let src: Vec<[u8; 3]> = (0..64 * 64)
        .map(|i| [(i % 251) as u8, (i % 13) as u8, 7])
        .collect();
    let dst: Vec<[u8; 3]> = src.iter().map(|p| [p[0] / 2, p[1], p[2]]).collect();
    let (r, d) = (RgbSlice::new(&src, 64, 64), RgbSlice::new(&dst, 64, 64));
    assert!(surface.compute(&r, &d, None).unwrap().score().is_finite());
    let wide = linear(json!([
        {"key":"zentrain.formula_revision","type":"utf8","text":"3"},
        {"key":"zentrain.feature_ids","type":"utf8","text":"1 300"}
    ]));
    let mut wide_surface = BakeScorer::new(&wide).unwrap();
    let err = wide_surface.compute(&r, &d, None).unwrap_err();
    assert!(
        matches!(err, zensim::ZensimError::ModelLoadFailed { reason } if reason.contains("formula revision")),
        "{err}"
    );
}

#[test]
fn dense_minmax_head_uses_transform_clamp_pin_and_spline_in_order() {
    let mut payload = Vec::new();
    for v in [2u32, 2, 2] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for v in [2f32, 1., -1., 3., 1., -1., 4., 0., 1., -2., 4., -3.] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let hex: String = payload.iter().map(|b| format!("{b:02x}")).collect();
    let model = linear(json!([
        {"key":"zentrain.feature_ids","type":"utf8","text":"1 3"},
        {"key":"zentrain.minmax_monotone_head","type":"bytes","hex":hex},
        {"key":"zentrain.tanh_output_head","type":"bytes","hex":"00002041"}
    ]));
    let mut scorer = BakeScorer::new(&model).unwrap();
    for (x, y, raw) in [
        (0., 0., 1.),
        (1., 2., 3.),
        (100., 0., 17.),
        (-100., 0., -4.),
    ] {
        let got = scorer
            .score_features(&[99., x, 99., y], 0, 0, None)
            .unwrap();
        let expected =
            zensim::score_math::tanh_output_pin(raw, 10., zensim::det_math::active_pow_form());
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    // Here the active min-max piece is x-y+4. The independent pin
    // derivative checks that sensitivities follow the replacement head,
    // rather than the unused MLP's [2, 3] weights.
    let logistic = 1. / (1. + (-3.0_f64 / 10.).exp());
    let pin_slope = 10. * logistic * (1. - logistic);
    assert_gradient(
        &scorer
            .score_features_fd_gradient(&[99., 1., 99., 2.], 0, 0, None)
            .unwrap(),
        &[0., pin_slope, 0., -pin_slope],
    );
}

#[test]
fn hdr_pixel_surface_matches_the_canonical_pu_features() {
    use zensim::feature_v2::{HdrEncoding, V1PoolsMode, V2NewFeatureToggles, V2Scratch};
    use zensim::{AlphaMode, PixelFormat, StridedBytes};
    let bytes = |gain: f32| -> Vec<u8> {
        (0..64 * 64)
            .flat_map(|i| {
                let v = (i % 53) as f32 * 3. + 0.1;
                [v * gain, v * 0.8 * gain, v * 1.2 * gain, 1.]
                    .into_iter()
                    .flat_map(f32::to_ne_bytes)
            })
            .collect()
    };
    let a = bytes(1.);
    let b = bytes(0.8);
    let r = StridedBytes::with_alpha_mode(
        &a,
        64,
        64,
        64 * 16,
        PixelFormat::LinearF32Rgba,
        AlphaMode::Opaque,
    );
    let d = StridedBytes::with_alpha_mode(
        &b,
        64,
        64,
        64 * 16,
        PixelFormat::LinearF32Rgba,
        AlphaMode::Opaque,
    );
    let model = linear(json!([]));
    let mut scorer = BakeScorer::new(&model).unwrap();
    let extracted = Zensim::new(ZensimProfile::B)
        .compute_folded720_features_hdr(
            &r,
            &d,
            HdrEncoding::Linear,
            V2NewFeatureToggles {
                v1_only: true,
                v1_pools: V1PoolsMode::Peaks,
                ..Default::default()
            },
            &mut V2Scratch::new(),
        )
        .unwrap();
    let expected = scorer
        .score_features(extracted.features(), 64, 64, None)
        .unwrap();
    assert_eq!(
        scorer
            .compute_hdr(&r, &d, HdrEncoding::Linear, None)
            .unwrap()
            .to_bits(),
        expected.to_bits()
    );
    assert_eq!(
        scorer
            .compute_hdr(&r, &r, HdrEncoding::Linear, None)
            .unwrap(),
        100.
    );
    // Wide and dense C bakes consume the same canonical PU features.
    let canonical = Zensim::new(ZensimProfile::B)
        .compute_folded720_features_hdr(
            &r,
            &d,
            HdrEncoding::Linear,
            V2NewFeatureToggles {
                v1_pools: V1PoolsMode::Full,
                append_block: true,
                append2_block: true,
                csfw_block: true,
                ..Default::default()
            },
            &mut V2Scratch::new(),
        )
        .unwrap();
    for (wide, dense) in [
        (
            include_bytes!("../../zensim/weights/c_sdr_purity944_2026-08-29.bin").as_slice(),
            include_bytes!("../../zensim/weights/c_sdr_purity944_byid_2026-09-07.bin").as_slice(),
        ),
        (
            include_bytes!("../../zensim/weights/c_hdr_l1t1944_2026-08-29.bin").as_slice(),
            include_bytes!("../../zensim/weights/c_hdr_l1t1944_byid_2026-09-07.bin").as_slice(),
        ),
    ] {
        let models = [
            Model::from_bytes(wide).unwrap(),
            Model::from_bytes(dense).unwrap(),
        ];
        let mut values = Vec::new();
        for m in &models {
            let mut scorer = BakeScorer::new(m).unwrap();
            let pixel = scorer
                .compute_hdr(&r, &d, HdrEncoding::Linear, None)
                .unwrap();
            let cached = scorer
                .score_features(canonical.features(), 64, 64, None)
                .unwrap();
            assert_eq!(pixel.to_bits(), cached.to_bits());
            values.push(pixel);
        }
        assert_eq!(values[0].to_bits(), values[1].to_bits());
    }
    let srgb = vec![[123u8; 3]; 64 * 64];
    let wrong = RgbSlice::new(&srgb, 64, 64);
    assert!(
        scorer
            .compute_hdr(&wrong, &wrong, HdrEncoding::Linear, None)
            .is_err()
    );
}

#[test]
fn codec_affine_and_final_disposition_are_part_of_the_returned_score() {
    let mut payload = 1u32.to_le_bytes().to_vec();
    payload.extend_from_slice(&4u32.to_le_bytes());
    payload.extend_from_slice(b"jpeg");
    payload.extend_from_slice(&5f32.to_le_bytes());
    payload.extend_from_slice(&2f32.to_le_bytes());
    let hex: String = payload.iter().map(|x| format!("{x:02x}")).collect();
    let model = linear(json!([{"key":"zentrain.per_codec_calibration","type":"bytes","hex":hex}]));
    let mut scorer = BakeScorer::new(&model).unwrap();
    assert_eq!(
        scorer
            .score_features(&[5., 5.], 0, 0, Some("mozjpeg"))
            .unwrap(),
        45.
    );
    assert_eq!(
        scorer
            .score_features(&[5., 5.], 0, 0, Some("unknown"))
            .unwrap(),
        20.
    );
    assert_eq!(
        scorer
            .score_features(&[-2., -7.], 0, 0, Some("JPEG"))
            .unwrap(),
        -55.
    );
    assert_gradient(
        &scorer
            .score_features_fd_gradient(&[-2., -7.], 0, 0, Some("JPEG"))
            .unwrap(),
        &[4., 6.],
    );
    assert_gradient(
        &scorer
            .score_features_fd_gradient(&[-2., -7.], 0, 0, Some("unknown"))
            .unwrap(),
        &[2., 3.],
    );
    let params = zensim_validate::bake_runtime::post_mode_params("clamp").unwrap();
    let mut clamped = scorer.with_score_disposition(&params).unwrap();
    assert_eq!(
        clamped
            .score_features(&[-2., -7.], 0, 0, Some("jpg"))
            .unwrap(),
        0.
    );
    assert_gradient(
        &clamped
            .score_features_fd_gradient(&[-2., -7.], 0, 0, Some("jpg"))
            .unwrap(),
        &[0., 0.],
    );
    assert!(zensim_validate::bake_runtime::post_mode_params("clmap").is_err());
}

fn spatial_pair(w: usize, h: usize) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let src: Vec<_> = (1..=w * h)
        .map(|i| {
            [
                (i % 239) as u8,
                ((i * 7) % 251) as u8,
                ((i * 13) % 253) as u8,
            ]
        })
        .collect();
    let dst = src
        .iter()
        .enumerate()
        .map(|(i, p)| [p[0] / 2, p[1].saturating_add((i % 17) as u8), p[2]])
        .collect();
    (src, dst)
}

#[test]
fn candidate_attribution_matches_served_features_scores_and_reuses_sessions() {
    let bakes: &[&[u8]] = &[
        include_bytes!("../../zensim/weights/c_sdr_purity944_byid_2026-09-07.bin"),
        include_bytes!("../../zensim-experimental/weights/f_nonneg32_4004_byid_2026-09-08.bin"),
        include_bytes!("../../zensim/weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin"),
    ];
    // Reuse across candidates and geometries, including C -> peaks F -> basic D.
    let (mut finite_cases, mut singular_cases) = (0, 0);
    let mut session = zensim::Fused944Session::new();
    for (w, h) in [(96, 80), (71, 65), (31, 47), (1, 1)] {
        let (src, dst) = spatial_pair(w, h);
        let rs = RgbSlice::new(&src, w, h);
        let ds = RgbSlice::new(&dst, w, h);
        for (i, bytes) in bakes.iter().enumerate() {
            let model = Model::from_bytes(bytes).unwrap();
            let mut scorer = BakeScorer::new(&model).unwrap();
            let expected = scorer.compute(&rs, &ds, Some("jpeg")).unwrap();
            let pre = scorer.precompute_reference(&rs).unwrap();
            let full = scorer.compute_with_ref_and_attribution(
                &rs,
                &pre,
                &ds,
                Some("jpeg"),
                &mut session,
                1,
            );
            let binned = scorer.compute_with_ref_and_attribution(
                &rs,
                &pre,
                &ds,
                Some("jpeg"),
                &mut session,
                8,
            );
            // Owner-approved exact-derivative contract: this frozen real-bake
            // row contains an active singular root transform at zero.
            if matches!((i, w, h), (1, 1, 1)) {
                singular_cases += 1;
                fn assert_singular<T>(result: Result<T, zensim::ZensimError>) {
                    match result {
                        Err(zensim::ZensimError::ModelForwardFailed { reason }) => {
                            assert_eq!(reason, "exact sensitivity is nonfinite at this input");
                        }
                        Err(e) => panic!("unexpected singular-case refusal: {e:?}"),
                        Ok(_) => panic!("singular exact derivative must refuse"),
                    }
                }
                assert_singular(scorer.score_features_fd_gradient(
                    expected.features(),
                    w as u32,
                    h as u32,
                    Some("jpeg"),
                ));
                assert_singular(full);
                assert_singular(binned);
                assert_singular(scorer.compute_with_ref_and_attribution(
                    &rs,
                    &pre,
                    &ds,
                    Some("jpeg"),
                    &mut session,
                    8,
                ));
            } else {
                finite_cases += 1;
                let full = full.unwrap_or_else(|e| panic!("bake {i}, {w}x{h}: {e:?}"));
                let binned = binned.unwrap();
                for result in [&full, &binned] {
                    assert_eq!(
                        result.result().score().to_bits(),
                        expected.score().to_bits(),
                        "bake {i}, {w}x{h}"
                    );
                    assert_eq!(
                        result.result().features(),
                        expected.features(),
                        "bake {i}, {w}x{h}"
                    );
                    assert_eq!(
                        result.result().raw_distance().to_bits(),
                        expected.raw_distance().to_bits()
                    );
                    assert!(!result.has_corruption_gate());
                    assert!(
                        result.unsupported_refinement_feature_ids().is_empty(),
                        "bake {i}: {:?}",
                        result.unsupported_refinement_feature_ids()
                    );
                    if i == 0 || i == 2 {
                        assert!(
                            result.unsupported_feature_ids().is_empty(),
                            "bake {i}: {:?}",
                            result.unsupported_feature_ids()
                        );
                    }
                    assert!(
                        result
                            .unsupported_feature_ids()
                            .iter()
                            .all(|id| { !(156..228).contains(id) || (id - 156) % 6 < 3 })
                    );
                    if i == 1 {
                        let expected: Vec<usize> = (156..228)
                            .filter(|id| (id - 156) % 6 < 3 && result.sensitivities()[*id] != 0.0)
                            .collect();
                        assert_eq!(result.unsupported_feature_ids(), expected);
                    }
                    assert!(result.attribution().density().iter().all(|x| x.is_finite()));
                }
                for y in (0..h).step_by(8) {
                    for x in (0..w).step_by(8) {
                        let a = full
                            .attribution()
                            .query_rect(x, y, (x + 8).min(w), (y + 8).min(h));
                        let qfull = full.refinement_gain(x, y, (x + 8).min(w), (y + 8).min(h));
                        let qbin = binned.refinement_gain(x, y, (x + 8).min(w), (y + 8).min(h));
                        assert!((qfull - qbin).abs() <= 1e-5 * a.abs().max(1e-6));
                        let b =
                            binned
                                .attribution()
                                .query_rect(x, y, (x + 8).min(w), (y + 8).min(h));
                        assert!(
                            (a - b).abs() <= 1e-5 * a.abs().max(1e-6),
                            "bake {i}, {w}x{h} bin {x},{y}: {a} vs {b}"
                        );
                    }
                }
                let repeat = scorer
                    .compute_with_ref_and_attribution(&rs, &pre, &ds, Some("jpeg"), &mut session, 8)
                    .unwrap();
                assert_eq!(
                    repeat.attribution().density(),
                    binned.attribution().density()
                );
                assert_eq!(repeat.sensitivities(), binned.sensitivities());
                assert_eq!(
                    repeat.refinement_gain(0, 0, w, h),
                    binned.refinement_gain(0, 0, w, h)
                );
                assert_eq!(
                    repeat.unsupported_refinement_feature_ids(),
                    binned.unsupported_refinement_feature_ids()
                );
            }
            let after = scorer.compute(&rs, &ds, Some("jpeg")).unwrap();
            assert_eq!(after.score().to_bits(), expected.score().to_bits());
            assert_eq!(after.features(), expected.features());
            let identity = scorer
                .compute_with_ref_and_attribution(&rs, &pre, &rs, None, &mut session, 8)
                .unwrap();
            assert_eq!(identity.result().score(), 100.);
            assert_eq!(identity.refinement_gain(0, 0, w, h), 0.0);
            assert!(identity.unsupported_refinement_feature_ids().is_empty());
            assert_eq!(identity.result().raw_distance(), 0.);
            assert!(identity.result().features().iter().all(|x| *x == 0.));
            assert!(identity.attribution().density().iter().all(|x| *x == 0.));
            assert!(identity.sensitivities().iter().all(|x| *x == 0.));
        }
    }
    assert_eq!((finite_cases, singular_cases), (11, 1));
    // Also exercise adopted Rev7 Profile A through the same attribution surface.
    let model_a = Model::from_bytes(include_bytes!(
        "../../zensim/weights/rev7_mix_h128_2026-11-03.bin"
    ))
    .unwrap();
    let (src, dst) = spatial_pair(96, 80);
    let (rs, ds) = (RgbSlice::new(&src, 96, 80), RgbSlice::new(&dst, 96, 80));
    let mut scorer_a = BakeScorer::new(&model_a).unwrap();
    let expected_a = scorer_a.compute(&rs, &ds, None).unwrap();
    let pre_a = scorer_a.precompute_reference(&rs).unwrap();
    let att_a = scorer_a
        .compute_with_ref_and_attribution(&rs, &pre_a, &ds, None, &mut session, 8)
        .unwrap();
    assert_eq!(
        att_a.result().score().to_bits(),
        expected_a.score().to_bits()
    );
    assert!(att_a.attribution().density().iter().all(|x| x.is_finite()));
    let id_a = scorer_a
        .compute_with_ref_and_attribution(&rs, &pre_a, &rs, None, &mut session, 8)
        .unwrap();
    assert_eq!(id_a.result().score(), 100.0);
}

#[test]
fn candidate_attribution_reports_unsupported_terms_and_complete_gating() {
    let (src, dst) = spatial_pair(96, 80);
    let rs = RgbSlice::new(&src, 96, 80);
    let ds = RgbSlice::new(&dst, 96, 80);
    let mut session = zensim::Fused944Session::new();
    let model = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":"3 156"}]));
    let mut scorer = BakeScorer::new(&model).unwrap();
    let pre = scorer.precompute_reference(&rs).unwrap();
    let scored = scorer
        .compute_with_ref_and_attribution(&rs, &pre, &ds, None, &mut session, 8)
        .unwrap();
    assert_eq!(scored.unsupported_feature_ids(), &[156]);
    assert!(scored.unsupported_refinement_feature_ids().is_empty());
    assert!(scored.result().score() < 0.);
    assert_eq!(
        scored.result().score(),
        scorer.compute(&rs, &ds, None).unwrap().score()
    );

    // Reference-only luma and an HDR-gated SDR zero have exactly zero
    // distorted-image contributions, even though the model reads them.
    let refs = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":"926 927"}]));
    let mut ref_scorer = BakeScorer::new(&refs).unwrap();
    let scored = ref_scorer
        .compute_with_ref_and_attribution(&rs, &pre, &ds, None, &mut session, 8)
        .unwrap();
    assert!(scored.unsupported_feature_ids().is_empty());
    assert!(scored.attribution().density().iter().all(|x| *x == 0.));

    let models = [linear_bias(json!([]), 5.), linear_bias(json!([]), 15.)];
    let mut gated = BakeScorer::ensemble(&models, Some(&[0.25, 0.75]))
        .unwrap()
        .with_linear_corruption_head(&model, 20.)
        .unwrap();
    let scored = gated
        .compute_with_ref_and_attribution(&rs, &pre, &ds, None, &mut session, 8)
        .unwrap();
    assert!(scored.has_corruption_gate());
    // The head (scored above through its own surface) is below the deadband
    // 20 and below the ensemble: the gate returns min(perceptual, head).
    let ensemble_score = BakeScorer::ensemble(&models, Some(&[0.25, 0.75]))
        .unwrap()
        .compute(&rs, &ds, None)
        .unwrap()
        .score();
    let head_score = scorer.compute(&rs, &ds, None).unwrap().score();
    assert!(head_score < 20.);
    assert_eq!(scored.result().score(), ensemble_score.min(head_score));
    assert_eq!(
        scored.result().score(),
        gated.compute(&rs, &ds, None).unwrap().score()
    );
    // The gated score now follows the head (2*f3 + 3*f156 - 5), so the served
    // sensitivities are the head's slopes on its ids and the spatial density
    // is no longer identically zero; f156 has no spatial map.
    // f32 predictor arithmetic on a real (small) feature value: the central
    // probe's step is ~1e-3 of it, so allow 0.01 rather than the 0.002 used
    // for the round-number rows above (measured: 2.0027 and 3.0002).
    assert!((scored.sensitivities()[3] - 2.).abs() < 0.01);
    assert!((scored.sensitivities()[156] - 3.).abs() < 0.01);
    assert_eq!(scored.unsupported_feature_ids(), &[156]);
    assert!(scored.attribution().density().iter().any(|x| *x != 0.));
    assert!(
        gated
            .compute_with_ref_and_attribution(&rs, &pre, &ds, None, &mut session, 0)
            .is_err()
    );
}

#[test]
fn exact_candidate_sensitivities_are_thread_invariant_and_follow_composition() {
    let models = [
        Model::from_bytes(include_bytes!(
            "../../zensim/weights/c_sdr_purity944_byid_2026-09-07.bin"
        ))
        .unwrap(),
        Model::from_bytes(include_bytes!(
            "../../zensim/weights/d_sdr_add156_id100_negrich_dial_byid_2026-09-06.bin"
        ))
        .unwrap(),
    ];
    let (src, dst) = spatial_pair(96, 80);
    let mut scorer = BakeScorer::ensemble(&models, Some(&[0.75, 0.25])).unwrap();
    let row = scorer
        .compute(
            &RgbSlice::new(&src, 96, 80),
            &RgbSlice::new(&dst, 96, 80),
            Some("jpeg"),
        )
        .unwrap()
        .features()
        .to_vec();
    fn check(scorer: &mut BakeScorer<'_>, row: &[f64], expected: &[f64]) {
        assert_eq!(expected.len(), row.len());
        let before = scorer
            .score_features(row, 96, 80, Some("jpeg"))
            .unwrap()
            .to_bits();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool
                .install(|| scorer.score_features_fd_gradient(row, 96, 80, Some("jpeg")))
                .unwrap();
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "thread count {threads}, feature {i}"
                );
            }
            assert_eq!(
                scorer
                    .score_features(row, 96, 80, Some("jpeg"))
                    .unwrap()
                    .to_bits(),
                before,
                "gradient evaluation changed the score"
            );
        }
    }
    // Real loaded C/D bakes retain whole-vector bit identity across threads.
    // Independent closed-form composition checks below exercise the numeric
    // contract; rounded f32 score secants are not an exact-derivative oracle.
    let expected = scorer
        .score_features_fd_gradient(&row, 96, 80, Some("jpeg"))
        .unwrap();
    check(&mut scorer, &row, &expected);
    let head = linear(json!([]));
    let mut gated = scorer.with_linear_corruption_head(&head, 20.).unwrap();
    let expected = gated
        .score_features_fd_gradient(&row, 96, 80, Some("jpeg"))
        .unwrap();
    check(&mut gated, &row, &expected);

    // y = 3*relu(2*x-1) - 4*relu(1-y) + 5, mixed 3:1 with
    // the linear 2*x+3*y-5. Both active sets have exact dyadic derivatives.
    let spec = json!({
        "schema_hash": 1,
        "scaler_mean": [0., 0.], "scaler_scale": [1., 1.],
        "layers": [
            {"in_dim":2,"out_dim":2,"activation":"relu","dtype":"f32",
             "weights":[2.,0.,0.,-1.],"biases":[-1.,1.]},
            {"in_dim":2,"out_dim":1,"activation":"identity","dtype":"f32",
             "weights":[3.,-4.],"biases":[5.]}
        ]
    });
    let nonlinear =
        Model::from_bytes(&zenpredict_bake::bake_from_json_str(&spec.to_string()).unwrap())
            .unwrap();
    let models = [nonlinear, linear(json!([]))];
    let mut composed = BakeScorer::ensemble(&models, Some(&[0.75, 0.25])).unwrap();
    check(&mut composed, &[2., 3., 99.], &[5., 0.75, 0.]);
    check(&mut composed, &[0., 0., 99.], &[0.5, 3.75, 0.]);
    let mut composed = composed.with_linear_corruption_head(&head, 0.).unwrap();
    check(&mut composed, &[2., 3., 99.], &[5., 0.75, 0.]);
    check(&mut composed, &[0., 0., 99.], &[2., 3., 0.]);
}

#[test]
fn a_narrow_base_carries_a_companion_that_reads_later_slots() {
    // The base reads only f0/f1 (a local-only basic plan); the companion reads
    // f3 and f156. The extraction must be the union of both plans, not a
    // refusal because the base plan alone does not populate f156.
    let base = linear_bias(json!([]), 5.);
    let head = linear(json!([{"key":"zentrain.feature_ids","type":"utf8","text":"3 156"}]));
    let mut scorer = BakeScorer::new(&base)
        .unwrap()
        .with_linear_corruption_head(&head, 20.)
        .unwrap();
    let mut row = vec![0.0; 372];
    (row[0], row[1]) = (5., 5.);
    // Head 2*1 + 3*1 - 5 = 0 < 20: active, min(perceptual 30, head 0).
    (row[3], row[156]) = (1., 1.);
    assert_eq!(scorer.score_features(&row, 64, 64, None).unwrap(), 0.);
    // Head 2*10 + 3*10 - 5 = 45 >= 20: inactive, perceptual unchanged.
    (row[3], row[156]) = (10., 10.);
    assert_eq!(scorer.score_features(&row, 64, 64, None).unwrap(), 30.);
}

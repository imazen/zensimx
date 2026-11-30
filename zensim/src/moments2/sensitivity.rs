//! Local loss attribution for the frozen B scorer. Pool-level derivatives
//! are evaluated on the full candidate, then painted from each cell's terms.

use super::{Geometry, RowTotals, StripAcc, WarmRefMoments2, pack_288_warm};
use crate::error::ZensimError;
use crate::metric::{BakeScorer, cached_profile_model};
use crate::profile::ZensimProfile;

pub(super) struct PoolSensitivity {
    pub(super) moments: [[[f32; 19]; 3]; 4],
    pub(super) haar: [[[f32; 6]; 2]; 2],
}

impl PoolSensitivity {
    pub(super) fn for_candidate(
        totals: &StripAcc,
        reference: &WarmRefMoments2,
    ) -> Result<Self, ZensimError> {
        let g = reference.geometry;
        let features = pack_288_warm(totals, &g, &reference.scale_fragility);
        let params = ZensimProfile::B.params();
        let load = params.mlp_bytes.ok_or(ZensimError::ModelLoadFailed {
            reason: "profile B has no score model",
        })?;
        let model = cached_profile_model(load())?;
        let mut scorer = BakeScorer::new(&model)?.with_score_disposition(params)?;
        let score_gradient = scorer.score_features_fd_gradient(
            &features,
            g[0].width as u32,
            g[0].height as u32,
            None,
        )?;
        let score_gradient: [f64; 288] =
            score_gradient
                .try_into()
                .map_err(|_| ZensimError::ModelForwardFailed {
                    reason: "profile B sensitivity requires exactly 288 feature derivatives",
                })?;
        Self::from_loss_gradient(totals, reference, score_gradient.map(|v| -v))
    }

    pub(super) fn from_loss_gradient(
        totals: &StripAcc,
        reference: &WarmRefMoments2,
        gradient: [f64; 288],
    ) -> Result<Self, ZensimError> {
        let g = reference.geometry;
        let fragility = &reference.scale_fragility;
        if gradient.iter().any(|value| !value.is_finite()) {
            return Err(ZensimError::ModelForwardFailed {
                reason: "profile B requires finite feature derivatives",
            });
        }
        let mut next = 0;
        let mut loss_gradient = |frag: f64| {
            let i = next;
            next += 1;
            gradient[i] + frag * gradient[144 + i]
        };
        let mut moments = [[[0.0; 19]; 3]; 4];
        for (s, &shape) in g.iter().enumerate() {
            let channels: &[usize] = if s <= 1 { &[1] } else { &[0, 1, 2] };
            for &c in channels {
                let weights = core::array::from_fn(|_| loss_gradient(fragility[s][c]));
                moments[s][c] =
                    moment_gradient(&totals.groups[s][c], shape, weights).map(|v| v as f32);
            }
        }
        let mut haar = [[[0.0; 6]; 2]; 2];
        for s in 0..2 {
            for (index, c) in [0, 2].into_iter().enumerate() {
                let weights = core::array::from_fn(|_| loss_gradient(fragility[s][c]));
                haar[s][index] =
                    haar_gradient(&totals.groups[s][c], g[s + 1], weights).map(|v| v as f32);
            }
        }
        debug_assert_eq!(next, 144);
        if moments
            .iter()
            .flatten()
            .flatten()
            .chain(haar.iter().flatten().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(ZensimError::ModelForwardFailed {
                reason: "profile B has a nonfinite pool derivative",
            });
        }
        Ok(Self { moments, haar })
    }
}

fn mean_root_slope(total: f64, n: f64, order: u8) -> f64 {
    if total <= 0.0 {
        return 0.0;
    }
    let root2 = libm::sqrt(total / n);
    match order {
        2 => 1.0 / (2.0 * n * root2),
        4 => 1.0 / (4.0 * n * root2 * libm::sqrt(root2)),
        _ => unreachable!("B pools use RMS and fourth roots"),
    }
}

fn moment_gradient(row: &RowTotals, shape: Geometry, w: [f64; 15]) -> [f64; 19] {
    let n = (shape.width * shape.height) as f64;
    let inv_n = n.recip();
    let m = &row.mom_acc;
    let mut gradient = [0.0; 19];
    for i in 0..4 {
        gradient[i] = w[i] * inv_n;
    }
    for (i, order) in [(4, 2), (5, 4), (6, 4)] {
        gradient[i] = w[i] * mean_root_slope(m[i], n, order);
    }
    for (pool, feature) in [(7, 7), (9, 8)] {
        let denom = m[pool + 1] + 1e-4 * n;
        gradient[pool] = w[feature] / denom;
        gradient[pool + 1] = -gradient[pool] * (m[pool] / denom);
    }
    gradient[11] = w[9] * inv_n;
    gradient[12] = w[10] * inv_n;
    // The reference is fixed. Paint the variable terms as dst - src so
    // undamaged structure contributes zero even while the global loss is active.
    if m[13] > m[14] {
        gradient[14] = -w[11] / (m[13] + 1e-5 * n);
    }
    if m[15] > m[16] {
        gradient[16] = -w[12] / (m[15] + 1e-4 * n);
    }
    gradient[17] = w[13] * inv_n;
    gradient[18] = w[14] * inv_n;
    gradient
}

fn haar_gradient(row: &RowTotals, shape: Geometry, w: [f64; 6]) -> [f64; 6] {
    let n = (shape.width * shape.height) as f64;
    core::array::from_fn(|i| {
        let slope = match i {
            0 | 1 => n.recip(),
            2 | 3 => mean_root_slope(row.haar_acc[i], n, 2),
            _ => mean_root_slope(row.haar_acc[i], n, 4),
        };
        w[i] * slope
    })
}

/// A coarse value already includes its pool's global normalization. Spread
/// that cell's contribution across its visible pixels, including clipped edges.
pub(super) fn distribute_cells(
    plane: &[f32],
    plane_width: usize,
    dst: &mut [f32],
    width: usize,
    height: usize,
    factor: usize,
) {
    for (cell_y, y) in (0..height).step_by(factor).enumerate() {
        let rows = factor.min(height - y);
        for (cell_x, x) in (0..width).step_by(factor).enumerate() {
            let cols = factor.min(width - x);
            let contribution = plane[cell_y * plane_width + cell_x] / (rows * cols) as f32;
            for row in y..y + rows {
                let start = row * width + x;
                for value in &mut dst[start..start + cols] {
                    *value += contribution;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moments2::{finalize_haar_6, finalize_moment_15};

    #[test]
    fn pool_derivatives_match_feature_finalization() {
        let shape = Geometry {
            width: 23,
            height: 19,
        };
        let mut row = RowTotals {
            mom_acc: core::array::from_fn(|i| 0.9 + i as f64 * 0.11),
            haar_acc: [1.2, 2.3, 3.4, 1.1, 2.1, 3.1],
            grad_sum: 0.0,
        };
        row.mom_acc[13] += 1.5;
        row.mom_acc[15] += 2.5;
        let weights = core::array::from_fn(|i| 0.1 * (i as f64 - 4.0));
        let expected = moment_gradient(&row, shape, weights);
        let apply = |v: &RowTotals| -> f64 {
            finalize_moment_15(v, shape)
                .0
                .into_iter()
                .zip(weights)
                .map(|(a, b)| a * b)
                .sum()
        };
        for (i, slope) in expected.into_iter().enumerate() {
            if i == 13 || i == 15 {
                continue; // These are reference-only pools.
            }
            let mut a = row;
            let mut b = row;
            a.mom_acc[i] += 1e-5;
            b.mom_acc[i] -= 1e-5;
            let fd = (apply(&a) - apply(&b)) / 2e-5;
            assert!(
                (slope - fd).abs() < 1e-9,
                "moment pool {i}: {slope} vs {fd}"
            );
        }
        let weights = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6];
        let expected = haar_gradient(&row, shape, weights);
        let apply = |v: &RowTotals| -> f64 {
            finalize_haar_6(v, shape)
                .0
                .into_iter()
                .zip(weights)
                .map(|(a, b)| a * b)
                .sum()
        };
        for (i, slope) in expected.into_iter().enumerate() {
            let mut a = row;
            let mut b = row;
            a.haar_acc[i] += 1e-5;
            b.haar_acc[i] -= 1e-5;
            let fd = (apply(&a) - apply(&b)) / 2e-5;
            assert!((slope - fd).abs() < 1e-9, "Haar pool {i}: {slope} vs {fd}");
        }
    }

    #[test]
    fn clipped_cells_preserve_the_signed_total() {
        let mut dst = [0.0; 9];
        distribute_cells(&[4.0, -2.0, 6.0, -8.0], 2, &mut dst, 3, 3, 2);
        assert_eq!(dst, [1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 3.0, 3.0, -8.0]);
    }
}

#[cfg(test)]
mod comparison_tests {
    use crate::{DiffmapWeighting, RgbSlice, Zensim, ZensimProfile};

    #[test]
    fn comparison_preserves_b_score_and_localizes_damage() {
        let (w, h) = (213, 197);
        let source: Vec<[u8; 3]> = (0..w * h)
            .map(|i| [64 + (i % 27) as u8, 91, 120 + (i % 53) as u8])
            .collect();
        let mut candidate = source.clone();
        for row in candidate.chunks_exact_mut(w).skip(72).take(25) {
            for pixel in &mut row[74..101] {
                pixel[2] += 41;
            }
        }
        let source = RgbSlice::new(&source, w, h);
        let candidate = RgbSlice::new(&candidate, w, h);
        let scorer = Zensim::new(ZensimProfile::B).with_parallel(false);
        let reference = scorer.precompute_reference(&source).unwrap();
        let stock = scorer.compute(&source, &candidate).unwrap();
        let map = |z: &Zensim| {
            z.compute_with_ref_and_diffmap(
                &reference,
                &candidate,
                DiffmapWeighting::BScoreSensitivity,
            )
            .unwrap()
        };
        let serial = map(&scorer);
        let threaded = map(&scorer.clone().with_parallel(true));
        assert_eq!(serial.score().to_bits(), stock.score().to_bits());
        assert_eq!(threaded.score().to_bits(), stock.score().to_bits());
        assert_eq!(serial.result().features(), stock.features());
        assert_eq!(serial.diffmap(), threaded.diffmap());
        assert!(serial.diffmap().iter().all(|v| v.is_finite()));
        let edited: f64 = serial
            .diffmap()
            .chunks_exact(w)
            .skip(72)
            .take(25)
            .flat_map(|row| &row[74..101])
            .map(|&value| f64::from(value))
            .sum();
        let corner: f64 = serial
            .diffmap()
            .chunks_exact(w)
            .take(25)
            .flat_map(|row| &row[..27])
            .map(|&value| f64::from(value))
            .sum();
        assert!(edited > 0.0, "edited rectangle contributes {edited} points");
        assert_eq!(corner, 0.0);
        for weighting in [
            DiffmapWeighting::BScoreSensitivity,
            DiffmapWeighting::BLinearLossSensitivity(&[1.0; 288]),
        ] {
            let identity = scorer
                .compute_with_ref_and_diffmap(&reference, &source, weighting)
                .unwrap();
            assert_eq!(identity.score().to_bits(), 100.0_f64.to_bits());
            assert!(identity.diffmap().iter().all(|&v| v == 0.0));
        }
    }
}

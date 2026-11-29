pub mod distortions;
pub mod generators;
pub mod parity_cells;

/// Fixed 372-feature fixture, independent of future default-model rotations.
#[allow(dead_code)]
pub fn legacy_full_profile() -> zensim::ZensimProfile {
    #[cfg(feature = "custom-profiles")]
    {
        static PARAMS: std::sync::OnceLock<zensim::profile::ProfileParams> =
            std::sync::OnceLock::new();
        zensim::ZensimProfile::Custom {
            name: "legacy-full-372",
            params: PARAMS.get_or_init(|| {
                zensim::profile::ProfileParams::builder()
                    .extended_features(true)
                    .compute_iw_features(true)
                    .build()
            }),
        }
    }
    #[cfg(all(not(feature = "custom-profiles"), feature = "candidate-profiles"))]
    {
        zensim::ZensimProfile::D
    }
    #[cfg(not(any(feature = "custom-profiles", feature = "candidate-profiles")))]
    {
        zensim::ZensimProfile::PreviewV0_2
    }
}

# Moments2 research implementations

This workspace crate carries the native-width SIMD extractors imported from
RIQA revision `a1c58abaa05a9f5a42f350e738fdebfd42224df5`. It provides symmetric
`Moments2S4`, directed `UltraFastRefUnifiedS4` (RefMoments2), and the earlier
Rev8 controls. Both Moments2 families expose the 288-input `fx2` feature layout.
The `WarmFastRef` and `WarmUltraFastRef` APIs cache reference work for repeat
comparisons. Their scorers accept strided RGB8, sRGB16 and linear RGB inputs.

For a linear JND head, pass the experiment's weights and softplus parameters to
`Moments2JndScorer::from_params` or `RefMoments2JndScorer::from_params`. For a
ZNPR bake, use `BakedRev8Scorer::from_bytes` with its matching variant and
intensity target. The named `ZensimProfile::A` and `B` serving implementations
are in the `zensim` crate.

Run the synthetic feature, symmetry, stride and cached-reference tests with
`cargo test -p zensim-rev8`.

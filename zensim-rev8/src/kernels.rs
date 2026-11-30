use alloc::vec::Vec;
use archmage::ScalarToken;
use archmage::prelude::*;
use magetypes::simd::backends::{F32x4Convert, F64x2Backend};
#[cfg(target_arch = "x86_64")]
use magetypes::simd::backends::{F32x8Convert, F64x4Backend};
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use magetypes::simd::backends::{F32x16Convert, F64x8Backend};
use magetypes::simd::generic::{f32x4, f64x2};
#[cfg(target_arch = "x86_64")]
use magetypes::simd::generic::{f32x8, f64x4};
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use magetypes::simd::generic::{f32x16, f64x8};

use super::{
    Features, Fx2Extraction, HAAR_START, IntensityTarget, REF_START, RgbRows, Variant, stream,
};
use stream::{
    FastMoments, MOMENTS, MOMENTS_FAST, MOMENTS_ULTRA, Moments, PLANES, PixelStencil, RADIUS, TAPS,
    UltraMoments,
};

const K_M02: f32 = 0.078;
const K_M00: f32 = 0.30;
const K_M01: f32 = 1.0 - K_M02 - K_M00;
const K_M12: f32 = 0.078;
const K_M10: f32 = 0.23;
const K_M11: f32 = 1.0 - K_M12 - K_M10;
const K_M20: f32 = 0.243_422_69;
const K_M21: f32 = 0.204_767_45;
const K_M22: f32 = 1.0 - K_M20 - K_M21;
const K_B0: f32 = 0.003_793_073_4;
const CBRT_NEWTON_MAGIC: i32 = 0x54a2_fa8c;

const C2: f32 = 0.0009;
const EPS: f32 = 1e-12;
pub(super) const EXP_CUTOFF: f32 = -32.0;
pub(super) const ALPHA: f32 = 0.5;
pub(super) const BETA: f32 = 0.35;
const MEAN: f32 = 1.0 / 121.0;
const CBRT_BIAS: f32 = 0.155_954_2;
const OFFSETS: [f32; 3] = [0.42, 0.45, 0.55];
const MUL_500: f64 = 500.0 / 255.0;
const SCALE_500: f32 = 0.770_926_36;

const PANEL: usize = 256;
const PANEL_RAW: usize = PANEL + 16;

#[inline(always)]
fn srgb_u8_to_linear(v: u8) -> f32 {
    linear_srgb::default::srgb_u8_to_linear(v)
}

#[inline(always)]
fn srgb_u16_to_linear(v: u16) -> f32 {
    linear_srgb::default::srgb_u16_to_linear(v)
}

pub(super) fn channel_center(channel: usize) -> f32 {
    OFFSETS[channel]
}

const _: () = assert!(PLANES == 6);

pub(super) trait WidenF64<V, DV>: Copy {
    fn widen_f64(self, v: V) -> (DV, DV);
}

impl WidenF64<f32x4<ScalarToken>, f64x2<ScalarToken>> for ScalarToken {
    #[inline(always)]
    fn widen_f64(self, v: f32x4<ScalarToken>) -> (f64x2<ScalarToken>, f64x2<ScalarToken>) {
        let a = v.to_array();
        (
            f64x2::from_array_t(self, [f64::from(a[0]), f64::from(a[1])]),
            f64x2::from_array_t(self, [f64::from(a[2]), f64::from(a[3])]),
        )
    }
}

#[cfg(target_arch = "wasm32")]
impl WidenF64<f32x4<archmage::Wasm128Token>, f64x2<archmage::Wasm128Token>>
    for archmage::Wasm128Token
{
    #[inline(always)]
    fn widen_f64(
        self,
        v: f32x4<archmage::Wasm128Token>,
    ) -> (f64x2<archmage::Wasm128Token>, f64x2<archmage::Wasm128Token>) {
        let a = v.to_array();
        (
            f64x2::from_array_t(self, [f64::from(a[0]), f64::from(a[1])]),
            f64x2::from_array_t(self, [f64::from(a[2]), f64::from(a[3])]),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[attune(wrap, import_intrinsics)]
fn widen_f64_neon(
    token: archmage::NeonToken,
    v: f32x4<archmage::NeonToken>,
) -> (f64x2<archmage::NeonToken>, f64x2<archmage::NeonToken>) {
    let raw = v.raw();
    (
        f64x2::from_raw_t(token, vcvt_f64_f32(vget_low_f32(raw))),
        f64x2::from_raw_t(token, vcvt_high_f64_f32(raw)),
    )
}

#[cfg(target_arch = "aarch64")]
impl WidenF64<f32x4<archmage::NeonToken>, f64x2<archmage::NeonToken>> for archmage::NeonToken {
    #[inline(always)]
    fn widen_f64(
        self,
        v: f32x4<archmage::NeonToken>,
    ) -> (f64x2<archmage::NeonToken>, f64x2<archmage::NeonToken>) {
        widen_f64_neon(self, v)
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn widen_f64_v3(
    token: archmage::X64V3Token,
    v: f32x8<archmage::X64V3Token>,
) -> (f64x4<archmage::X64V3Token>, f64x4<archmage::X64V3Token>) {
    let raw = v.raw();
    (
        f64x4::from_raw_t(token, _mm256_cvtps_pd(_mm256_castps256_ps128(raw))),
        f64x4::from_raw_t(token, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(raw))),
    )
}

#[cfg(target_arch = "x86_64")]
impl WidenF64<f32x8<archmage::X64V3Token>, f64x4<archmage::X64V3Token>> for archmage::X64V3Token {
    #[inline(always)]
    fn widen_f64(
        self,
        v: f32x8<archmage::X64V3Token>,
    ) -> (f64x4<archmage::X64V3Token>, f64x4<archmage::X64V3Token>) {
        widen_f64_v3(self, v)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap, import_intrinsics)]
fn widen_f64_v4(
    token: archmage::X64V4Token,
    v: f32x16<archmage::X64V4Token>,
) -> (f64x8<archmage::X64V4Token>, f64x8<archmage::X64V4Token>) {
    let raw = v.raw();
    (
        f64x8::<archmage::X64V4Token>::from_raw_t(
            token,
            _mm512_cvtps_pd(_mm512_castps512_ps256(raw)),
        ),
        f64x8::<archmage::X64V4Token>::from_raw_t(
            token,
            _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(raw)),
        ),
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl WidenF64<f32x16<archmage::X64V4Token>, f64x8<archmage::X64V4Token>> for archmage::X64V4Token {
    #[inline(always)]
    fn widen_f64(
        self,
        v: f32x16<archmage::X64V4Token>,
    ) -> (f64x8<archmage::X64V4Token>, f64x8<archmage::X64V4Token>) {
        widen_f64_v4(self, v)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap, import_intrinsics)]
fn widen_f64_v4x(
    token: archmage::X64V4xToken,
    v: f32x16<archmage::X64V4xToken>,
) -> (f64x8<archmage::X64V4xToken>, f64x8<archmage::X64V4xToken>) {
    let raw = v.raw();
    (
        f64x8::<archmage::X64V4xToken>::from_raw_t(
            token,
            _mm512_cvtps_pd(_mm512_castps512_ps256(raw)),
        ),
        f64x8::<archmage::X64V4xToken>::from_raw_t(
            token,
            _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(raw)),
        ),
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl WidenF64<f32x16<archmage::X64V4xToken>, f64x8<archmage::X64V4xToken>>
    for archmage::X64V4xToken
{
    #[inline(always)]
    fn widen_f64(
        self,
        v: f32x16<archmage::X64V4xToken>,
    ) -> (f64x8<archmage::X64V4xToken>, f64x8<archmage::X64V4xToken>) {
        widen_f64_v4x(self, v)
    }
}

pub(super) trait PairSumDiff<V>: Copy {
    fn load_pair_sum_diff(self, src: &[f32], base: usize) -> (V, V);
}

impl PairSumDiff<f32x4<ScalarToken>> for ScalarToken {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x4<ScalarToken>, f32x4<ScalarToken>) {
        let s = &src[base..base + 8];
        let even = f32x4::from_array_t(self, [s[0], s[2], s[4], s[6]]);
        let odd = f32x4::from_array_t(self, [s[1], s[3], s[5], s[7]]);
        (even + odd, even - odd)
    }
}

#[cfg(target_arch = "wasm32")]
impl PairSumDiff<f32x4<archmage::Wasm128Token>> for archmage::Wasm128Token {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x4<archmage::Wasm128Token>, f32x4<archmage::Wasm128Token>) {
        let s = &src[base..base + 8];
        let even = f32x4::from_array_t(self, [s[0], s[2], s[4], s[6]]);
        let odd = f32x4::from_array_t(self, [s[1], s[3], s[5], s[7]]);
        (even + odd, even - odd)
    }
}

#[cfg(target_arch = "aarch64")]
#[attune(wrap, import_intrinsics)]
fn pair_sum_diff_neon(
    token: archmage::NeonToken,
    src: &[f32],
    base: usize,
) -> (f32x4<archmage::NeonToken>, f32x4<archmage::NeonToken>) {
    let v0 = vld1q_f32(src[base..base + 4].try_into().unwrap());
    let v1 = vld1q_f32(src[base + 4..base + 8].try_into().unwrap());
    let even = f32x4::from_raw_t(token, vuzp1q_f32(v0, v1));
    let odd = f32x4::from_raw_t(token, vuzp2q_f32(v0, v1));
    (even + odd, even - odd)
}

#[cfg(target_arch = "aarch64")]
impl PairSumDiff<f32x4<archmage::NeonToken>> for archmage::NeonToken {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x4<archmage::NeonToken>, f32x4<archmage::NeonToken>) {
        pair_sum_diff_neon(self, src, base)
    }
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn pair_sum_diff_v3(
    token: archmage::X64V3Token,
    src: &[f32],
    base: usize,
) -> (f32x8<archmage::X64V3Token>, f32x8<archmage::X64V3Token>) {
    let v0 = _mm256_loadu_ps(src[base..base + 8].try_into().unwrap());
    let v1 = _mm256_loadu_ps(src[base + 8..base + 16].try_into().unwrap());
    let u0 = _mm256_permute2f128_ps::<0x20>(v0, v1);
    let u1 = _mm256_permute2f128_ps::<0x31>(v0, v1);
    let even = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0x88>(u0, u1));
    let odd = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0xDD>(u0, u1));
    (even + odd, even - odd)
}

#[cfg(target_arch = "x86_64")]
impl PairSumDiff<f32x8<archmage::X64V3Token>> for archmage::X64V3Token {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x8<archmage::X64V3Token>, f32x8<archmage::X64V3Token>) {
        pair_sum_diff_v3(self, src, base)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap, import_intrinsics)]
fn pair_sum_diff_v4(
    token: archmage::X64V4Token,
    src: &[f32],
    base: usize,
) -> (f32x16<archmage::X64V4Token>, f32x16<archmage::X64V4Token>) {
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
    let v1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
    let even =
        f32x16::<archmage::X64V4Token>::from_raw_t(token, _mm512_permutex2var_ps(v0, even_idx, v1));
    let odd =
        f32x16::<archmage::X64V4Token>::from_raw_t(token, _mm512_permutex2var_ps(v0, odd_idx, v1));
    (even + odd, even - odd)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl PairSumDiff<f32x16<archmage::X64V4Token>> for archmage::X64V4Token {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x16<archmage::X64V4Token>, f32x16<archmage::X64V4Token>) {
        pair_sum_diff_v4(self, src, base)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap, import_intrinsics)]
fn pair_sum_diff_v4x(
    token: archmage::X64V4xToken,
    src: &[f32],
    base: usize,
) -> (f32x16<archmage::X64V4xToken>, f32x16<archmage::X64V4xToken>) {
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
    let v1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
    let even = f32x16::<archmage::X64V4xToken>::from_raw_t(
        token,
        _mm512_permutex2var_ps(v0, even_idx, v1),
    );
    let odd =
        f32x16::<archmage::X64V4xToken>::from_raw_t(token, _mm512_permutex2var_ps(v0, odd_idx, v1));
    (even + odd, even - odd)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl PairSumDiff<f32x16<archmage::X64V4xToken>> for archmage::X64V4xToken {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x16<archmage::X64V4xToken>, f32x16<archmage::X64V4xToken>) {
        pair_sum_diff_v4x(self, src, base)
    }
}

// ---------------------------------------------------------------------------
// Fast AVX-512 VBMI (`v4x`) 64-pixel RGB8 -> linear LUT byte-plane helpers
// (adapted from `imazen/zensim/zensim/src/color.rs`, 100% safe intrinsics)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const DEINTERLEAVE_RGB16: [u8; 64] = {
    let mut p = [0u8; 64];
    let mut k = 0;
    while k < 16 {
        p[k] = (3 * k) as u8;
        p[16 + k] = (3 * k + 1) as u8;
        p[32 + k] = (3 * k + 2) as u8;
        k += 1;
    }
    p
};

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const fn deinterleave_rgb64(c: usize) -> ([u8; 64], [u8; 64], u64) {
    let mut lo = [0u8; 64];
    let mut hi = [0u8; 64];
    let mut mask = 0u64;
    let mut p = 0;
    while p < 64 {
        let q = 16 * ((p % 16) / 4) + 4 * (p / 16) + p % 4;
        let s = 3 * q + c;
        if s < 128 {
            lo[p] = s as u8;
        } else {
            hi[p] = (s - 64) as u8;
            mask |= 1u64 << p;
        }
        p += 1;
    }
    (lo, hi, mask)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const DEINTERLEAVE_RGB64: [([u8; 64], [u8; 64], u64); 3] = [
    deinterleave_rgb64(0),
    deinterleave_rgb64(1),
    deinterleave_rgb64(2),
];

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn srgb_lut_byte_planes_v4x() -> [[core::arch::x86_64::__m512i; 4]; 4] {
    let lut: [f32; 256] = core::array::from_fn(|i| srgb_u8_to_linear(i as u8));
    core::array::from_fn(|k| {
        let plane: [u8; 256] = core::array::from_fn(|i| lut[i].to_bits().to_le_bytes()[k]);
        core::array::from_fn(|q| {
            let b: &[u8; 64] = plane[64 * q..64 * q + 64].try_into().unwrap();
            _mm512_loadu_si512(b)
        })
    })
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn srgb64_channel_v4x<const C: usize>(
    lut: &[[core::arch::x86_64::__m512i; 4]; 4],
    v: &[core::arch::x86_64::__m512i; 3],
) -> [core::arch::x86_64::__m512; 4] {
    let (lo, hi, mask) = &DEINTERLEAVE_RGB64[C];
    let a = _mm512_permutex2var_epi8(v[0], _mm512_loadu_si512(lo), v[1]);
    let b = _mm512_permutex2var_epi8(v[1], _mm512_loadu_si512(hi), v[2]);
    let idx = _mm512_mask_blend_epi8(*mask, a, b);
    let upper = _mm512_movepi8_mask(idx);
    let planes: [core::arch::x86_64::__m512i; 4] = core::array::from_fn(|k| {
        let low = _mm512_permutex2var_epi8(lut[k][0], idx, lut[k][1]);
        let high = _mm512_permutex2var_epi8(lut[k][2], idx, lut[k][3]);
        _mm512_mask_blend_epi8(upper, low, high)
    });
    let lo01 = _mm512_unpacklo_epi8(planes[0], planes[1]);
    let hi01 = _mm512_unpackhi_epi8(planes[0], planes[1]);
    let lo23 = _mm512_unpacklo_epi8(planes[2], planes[3]);
    let hi23 = _mm512_unpackhi_epi8(planes[2], planes[3]);
    [
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(lo01, lo23)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(lo01, lo23)),
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(hi01, hi23)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(hi01, hi23)),
    ]
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn srgb_lut_regs_v4x() -> [core::arch::x86_64::__m512; 16] {
    let lut: [f32; 256] = core::array::from_fn(|i| srgb_u8_to_linear(i as u8));
    core::array::from_fn(|k| _mm512_loadu_ps(lut[k * 16..k * 16 + 16].try_into().unwrap()))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn lut256_v4x(
    lut: &[core::arch::x86_64::__m512; 16],
    idx: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512 {
    let g: [core::arch::x86_64::__m512; 8] =
        core::array::from_fn(|k| _mm512_permutex2var_ps(lut[2 * k], idx, lut[2 * k + 1]));
    let b5 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    let b6 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(64));
    let b7 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(128));
    let s01 = _mm512_mask_blend_ps(b5, g[0], g[1]);
    let s23 = _mm512_mask_blend_ps(b5, g[2], g[3]);
    let s45 = _mm512_mask_blend_ps(b5, g[4], g[5]);
    let s67 = _mm512_mask_blend_ps(b5, g[6], g[7]);
    let s03 = _mm512_mask_blend_ps(b6, s01, s23);
    let s47 = _mm512_mask_blend_ps(b6, s45, s67);
    _mm512_mask_blend_ps(b7, s03, s47)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn srgb_lanes_v4x(
    lut: &[core::arch::x86_64::__m512; 16],
    px: &[[u8; 3]; 16],
) -> (
    core::arch::x86_64::__m512,
    core::arch::x86_64::__m512,
    core::arch::x86_64::__m512,
) {
    let bytes = px.as_flattened();
    let lo: &[u8; 32] = bytes[..32].try_into().unwrap();
    let hi: &[u8; 16] = bytes[32..48].try_into().unwrap();
    let v = _mm512_inserti32x4::<2>(
        _mm512_castsi256_si512(_mm256_loadu_si256(lo)),
        _mm_loadu_si128(hi),
    );
    let d = _mm512_permutexvar_epi8(_mm512_loadu_si512(&DEINTERLEAVE_RGB16), v);
    let r = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(d));
    let g = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(d));
    let b = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(d));
    (lut256_v4x(lut, r), lut256_v4x(lut, g), lut256_v4x(lut, b))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(v4x, cfg(avx512), import_intrinsics)]
fn color_row_v4x_fast<const NITS500: bool>(
    token: archmage::X64V4xToken,
    rgb: &[[u8; 3]],
    out: &mut [Vec<f32>],
) {
    let math = RowMath16(token);
    let lut_bytes = srgb_lut_byte_planes_v4x();
    let lut_regs = srgb_lut_regs_v4x();
    let n = rgb.len();
    let groups = n / 64;
    for g in 0..groups {
        let base = g * 64;
        let px: &[[u8; 3]; 64] = rgb[base..base + 64].try_into().unwrap();
        let bytes = px.as_flattened();
        let v: [core::arch::x86_64::__m512i; 3] = core::array::from_fn(|q| {
            let b: &[u8; 64] = bytes[64 * q..64 * q + 64].try_into().unwrap();
            _mm512_loadu_si512(b)
        });
        let r = srgb64_channel_v4x::<0>(&lut_bytes, &v);
        let gr = srgb64_channel_v4x::<1>(&lut_bytes, &v);
        let b = srgb64_channel_v4x::<2>(&lut_bytes, &v);
        for m in 0..4 {
            math.opsin_store::<NITS500>(
                f32x16::<archmage::X64V4xToken>::from_raw_t(token, r[m]),
                f32x16::<archmage::X64V4xToken>::from_raw_t(token, gr[m]),
                f32x16::<archmage::X64V4xToken>::from_raw_t(token, b[m]),
                out,
                base + 16 * m + RADIUS,
            );
        }
    }
    let chunks = n / 16;
    for c in (groups * 4)..chunks {
        let base = c * 16;
        let px: &[[u8; 3]; 16] = rgb[base..base + 16].try_into().unwrap();
        let (r, g, b) = srgb_lanes_v4x(&lut_regs, px);
        math.opsin_store::<NITS500>(
            f32x16::<archmage::X64V4xToken>::from_raw_t(token, r),
            f32x16::<archmage::X64V4xToken>::from_raw_t(token, g),
            f32x16::<archmage::X64V4xToken>::from_raw_t(token, b),
            out,
            base + RADIUS,
        );
    }
    let tail = chunks * 16;
    if tail < n {
        let rem = n - tail;
        let r = f32x16::from_array_t(
            token,
            core::array::from_fn(|i| {
                if i < rem {
                    srgb_u8_to_linear(rgb[tail + i][0])
                } else {
                    0.0
                }
            }),
        );
        let g = f32x16::from_array_t(
            token,
            core::array::from_fn(|i| {
                if i < rem {
                    srgb_u8_to_linear(rgb[tail + i][1])
                } else {
                    0.0
                }
            }),
        );
        let b = f32x16::from_array_t(
            token,
            core::array::from_fn(|i| {
                if i < rem {
                    srgb_u8_to_linear(rgb[tail + i][2])
                } else {
                    0.0
                }
            }),
        );
        math.opsin_store::<NITS500>(r, g, b, out, tail + RADIUS);
    }
}

// ---------------------------------------------------------------------------
// Native-width SIMD row kernel generator (`W = 4`, `8`, `16`)
// ---------------------------------------------------------------------------

macro_rules! define_row_math {
    ($struct_name:ident, $W:literal, $V:ident, $DV:ident, $f32_trait:ident, $f64_trait:ident) => {
        #[derive(Clone, Copy)]
        pub(super) struct $struct_name<T>(pub(super) T);

        impl<T: $f32_trait + $f64_trait + WidenF64<$V<T>, $DV<T>> + PairSumDiff<$V<T>>>
            $struct_name<T>
        {
            #[inline(always)]
            pub(super) fn splat(self, x: f32) -> $V<T> {
                $V::splat_t(self.0, x)
            }

            #[inline(always)]
            fn load(self, x: &[f32], start: usize) -> $V<T> {
                $V::load_t(self.0, x[start..start + $W].try_into().unwrap())
            }

            #[inline(always)]
            fn store(self, v: $V<T>, x: &mut [f32], start: usize) {
                v.store((&mut x[start..start + $W]).try_into().unwrap());
            }

            #[inline(always)]
            fn fma(self, a: $V<T>, b: $V<T>, c: $V<T>) -> $V<T> {
                let _ = self;
                a.mul_add_fused(b, c)
            }

            #[inline(always)]
            pub(super) fn rcp_nr1(self, input: $V<T>, floor: f32) -> $V<T> {
                let normal = input.max(self.splat(floor));
                let finite = normal.simd_lt(self.splat(f32::INFINITY));
                let x = $V::blend(finite, normal, self.splat(1.0));
                let native = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
                    && core::any::TypeId::of::<T>() != core::any::TypeId::of::<ScalarToken>();
                let one = self.splat(1.0);
                let refine = |r: $V<T>| self.fma(r, self.fma(-x, r, one), r);
                let r = if native {
                    x.rcp_approx()
                } else {
                    refine(x.rcp_approx_portable())
                };
                $V::blend(finite, refine(r), self.splat(0.0))
            }

            #[inline(always)]
            pub(super) fn negative_exp(self, x: $V<T>) -> $V<T> {
                let zero = self.splat(0.0);
                let cutoff = self.splat(EXP_CUTOFF);
                let exp =
                    (x.max(cutoff).min(zero) * self.splat(core::f32::consts::LOG2_E)).exp2_midp();
                let exp = $V::blend(x.simd_le(cutoff), zero, exp);
                $V::blend(x.simd_le(zero), exp, self.splat(f32::NAN))
            }

            #[inline(always)]
            pub(super) fn cube_root_and_add(self, x: $V<T>, add: f32) -> $V<T> {
                let a = x.abs().max(self.splat(1e-30));
                let third = self.splat(1.0 / 3.0);
                let one = self.splat(1.0);
                let q = ($V::from_i32_t(self.0, a.bitcast_to_i32()) * third).to_i32();
                let magic = self.splat(f32::from_bits(CBRT_NEWTON_MAGIC as u32));
                let r = $V::from_i32_bitcast_t(self.0, magic.bitcast_to_i32() - q);
                let t = a * r;
                let e = self.fma(-t, r * r, one);
                let r = self.fma(r * e, third, r);
                let y = (a * r) * r;
                let y2 = y * y;
                let residual = self.fma(-y2, y, a);
                let result = self.fma(
                    y,
                    residual * self.rcp_nr1(self.fma(y2 + y2, y, a), 1e-30),
                    y,
                );
                let sign = x & self.splat(-0.0);
                let root = $V::blend(x.simd_eq(self.splat(0.0)), x, result | sign);
                if add == 0.0 {
                    root
                } else {
                    root + self.splat(add)
                }
            }

            #[inline(always)]
            pub(super) fn opsin_store<const NITS500: bool>(
                self,
                r: $V<T>,
                g: $V<T>,
                b: $V<T>,
                out: &mut [Vec<f32>],
                dst_idx: usize,
            ) {
                let mul = |w: f32| {
                    if NITS500 {
                        (f64::from(w) * MUL_500) as f32
                    } else {
                        w
                    }
                };
                let mix = |m0, m1, m2| {
                    self.fma(
                        self.splat(mul(m0)),
                        r,
                        self.fma(
                            self.splat(mul(m1)),
                            g,
                            self.fma(self.splat(mul(m2)), b, self.splat(K_B0)),
                        ),
                    )
                };
                let mut c0 = self.cube_root_and_add(mix(K_M00, K_M01, K_M02), -CBRT_BIAS);
                let mut c1 = self.cube_root_and_add(mix(K_M10, K_M11, K_M12), -CBRT_BIAS);
                let mut c2 = self.cube_root_and_add(mix(K_M20, K_M21, K_M22), -CBRT_BIAS);
                if NITS500 {
                    let scale = self.splat(SCALE_500);
                    c0 *= scale;
                    c1 *= scale;
                    c2 *= scale;
                }
                let black = (r + g + b).simd_eq(self.splat(0.0));
                let y = (c0 + c1) * self.splat(0.5);
                self.store(
                    self.fma(c0 - c1, self.splat(7.0), self.splat(0.42)),
                    &mut out[0],
                    dst_idx,
                );
                self.store(
                    $V::blend(black, self.splat(0.01), y + self.splat(0.01)),
                    &mut out[1],
                    dst_idx,
                );
                self.store(
                    $V::blend(black, self.splat(0.55), c2 - y + self.splat(0.55)),
                    &mut out[2],
                    dst_idx,
                );
            }

            #[inline(always)]
            pub(super) fn color_math<const NITS500: bool>(
                self,
                rgb: &[[u8; 3]],
                out: &mut [Vec<f32>],
            ) {
                let n = rgb.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let px: &[[u8; 3]; $W] = rgb[chunk..chunk + $W].try_into().unwrap();
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u8_to_linear(px[i][0])),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u8_to_linear(px[i][1])),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u8_to_linear(px[i][2])),
                    );
                    self.opsin_store::<NITS500>(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u8_to_linear(rgb[tail + i][0])
                            } else {
                                0.0
                            }
                        }),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u8_to_linear(rgb[tail + i][1])
                            } else {
                                0.0
                            }
                        }),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u8_to_linear(rgb[tail + i][2])
                            } else {
                                0.0
                            }
                        }),
                    );
                    self.opsin_store::<NITS500>(r, g, b, out, tail + RADIUS);
                }
            }

            #[inline(always)]
            pub(super) fn color_u16_math<const NITS500: bool>(
                self,
                rgb: &[[u16; 3]],
                out: &mut [Vec<f32>],
            ) {
                let n = rgb.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let px: &[[u16; 3]; $W] = rgb[chunk..chunk + $W].try_into().unwrap();
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u16_to_linear(px[i][0])),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u16_to_linear(px[i][1])),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| srgb_u16_to_linear(px[i][2])),
                    );
                    self.opsin_store::<NITS500>(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u16_to_linear(rgb[tail + i][0])
                            } else {
                                0.0
                            }
                        }),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u16_to_linear(rgb[tail + i][1])
                            } else {
                                0.0
                            }
                        }),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| {
                            if i < rem {
                                srgb_u16_to_linear(rgb[tail + i][2])
                            } else {
                                0.0
                            }
                        }),
                    );
                    self.opsin_store::<NITS500>(r, g, b, out, tail + RADIUS);
                }
            }

            #[inline(always)]
            pub(super) fn color_linear_f32_math<const NITS500: bool>(
                self,
                rgb: &[[f32; 3]],
                out: &mut [Vec<f32>],
            ) {
                let zero = self.splat(0.0);
                let n = rgb.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let px: &[[f32; 3]; $W] = rgb[chunk..chunk + $W].try_into().unwrap();
                    let r = $V::from_array_t(self.0, core::array::from_fn(|i| px[i][0])).max(zero);
                    let g = $V::from_array_t(self.0, core::array::from_fn(|i| px[i][1])).max(zero);
                    let b = $V::from_array_t(self.0, core::array::from_fn(|i| px[i][2])).max(zero);
                    self.opsin_store::<NITS500>(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { rgb[tail + i][0] } else { 0.0 }),
                    )
                    .max(zero);
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { rgb[tail + i][1] } else { 0.0 }),
                    )
                    .max(zero);
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { rgb[tail + i][2] } else { 0.0 }),
                    )
                    .max(zero);
                    self.opsin_store::<NITS500>(r, g, b, out, tail + RADIUS);
                }
            }

            /// L1-resident 256-pixel panel horizontal 11-tap moment sums (zero heap scratch).
            #[inline(always)]
            pub(super) fn horizontal_math(
                self,
                a: &[f32],
                b: &[f32],
                center: f32,
                out: &mut Moments,
                padded: usize,
            ) {
                let center = self.splat(center);
                let mut scratch = [[0.0_f32; PANEL_RAW]; MOMENTS];
                for panel_x in (0..padded).step_by(PANEL) {
                    let panel_w = (padded - panel_x).min(PANEL);
                    let raw_w = panel_w + 16;
                    for dx in (0..raw_w).step_by($W) {
                        let va = self.load(a, panel_x + dx);
                        let vb = self.load(b, panel_x + dx);
                        let e = va - vb;
                        let ac = va - center;
                        let bc = vb - center;
                        let vals = [ac, bc, e, ac * ac, bc * bc, e * e];
                        for m in 0..MOMENTS {
                            self.store(vals[m], &mut scratch[m], dx);
                        }
                    }
                    for (ph, raw) in out.iter_mut().zip(&scratch) {
                        for dx in (0..panel_w).step_by($W) {
                            let load = |k: usize| self.load(raw, dx + k);
                            let lo = ((load(0) + load(1)) + (load(2) + load(3)))
                                + ((load(4) + load(5)) + (load(6) + load(7)));
                            let hi = (load(8) + load(9)) + load(10);
                            self.store(lo + hi, ph, panel_x + dx);
                        }
                    }
                }
            }

            /// L1-resident 256-pixel panel horizontal 3-moment `[ac, bc, ac²]` sums (`FastRefS4`).
            #[inline(always)]
            pub(super) fn horizontal_fast_math(
                self,
                a: &[f32],
                b: &[f32],
                center: f32,
                out: &mut FastMoments,
                padded: usize,
            ) {
                let center = self.splat(center);
                let mut scratch = [[0.0_f32; PANEL_RAW]; MOMENTS_FAST];
                for panel_x in (0..padded).step_by(PANEL) {
                    let panel_w = (padded - panel_x).min(PANEL);
                    let raw_w = panel_w + 16;
                    for dx in (0..raw_w).step_by($W) {
                        let va = self.load(a, panel_x + dx);
                        let vb = self.load(b, panel_x + dx);
                        let ac = va - center;
                        let bc = vb - center;
                        self.store(ac, &mut scratch[0], dx);
                        self.store(bc, &mut scratch[1], dx);
                        self.store(ac * ac, &mut scratch[2], dx);
                    }
                    for (ph, raw) in out.iter_mut().zip(&scratch) {
                        for dx in (0..panel_w).step_by($W) {
                            let load = |k: usize| self.load(raw, dx + k);
                            let lo = ((load(0) + load(1)) + (load(2) + load(3)))
                                + ((load(4) + load(5)) + (load(6) + load(7)));
                            let hi = (load(8) + load(9)) + load(10);
                            self.store(lo + hi, ph, panel_x + dx);
                        }
                    }
                }
            }

            #[inline(always)]
            fn vertical_fast_moment_vec(
                self,
                taps: &[&FastMoments; TAPS],
                m: usize,
                x: usize,
            ) -> $V<T> {
                let load = |k: usize| self.load(&taps[k][m], x);
                (((load(0) + load(1)) + (load(2) + load(3)))
                    + ((load(4) + load(5)) + (load(6) + load(7))))
                    + ((load(8) + load(9)) + load(10))
            }

            #[inline(always)]
            fn spatial_fast_side(
                self,
                pixels: &PixelStencil<'_>,
                side: usize,
                x: usize,
                block_x: $V<T>,
                block_y: bool,
            ) -> ($V<T>, $V<T>, $V<T>, $V<T>, $V<T>) {
                let zero = self.splat(0.0);
                let i = x + RADIUS;
                let center = self.load(pixels.center[side], i);
                let dx = self.load(pixels.center[side], i + 1) - center;
                let dy = self.load(pixels.after[side], i) - center;
                let back_x = center - self.load(pixels.center[side], i - 1);
                let back_y = center - self.load(pixels.before[side], i);
                let hx = dx.abs();
                let hy = dy.abs();
                let px = back_x.abs();
                let py = back_y.abs();
                let boundary_y = if block_y { (hy - py).max(zero) } else { zero };
                let block = block_x * (hx - px).max(zero) + boundary_y;
                let ring = ((hx + px - (dx + back_x).abs()).max(zero)
                    + (hy + py - (dy + back_y).abs()).max(zero))
                    * self.splat(0.5);
                (center, hx, hy, block, ring)
            }

            /// Whole-walk-reoptimized vertical 3-moment + 15-slot `FastRefS4` evaluator
            /// (`0` `exp2`, `1` `sqrt`, `0` inner-loop `f64` widening, `20` `f32` row accumulators).
            #[inline(always)]
            pub(super) fn vertical_and_terms_fast_math<const NEED_FRAG: bool>(
                self,
                taps: &[&FastMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                let zero = self.splat(0.0);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let c_hf = self.splat(1e-4);
                let c_peak = self.splat(0.05);
                let oct_k = self.splat(0.414_213_56);

                let mut acc = [zero; 20];
                let width = pixels.width;
                let offset = self.splat(OFFSETS[channel]);
                let phase_y = pixels.y % 8 == 7 && pixels.y + 1 < pixels.height;

                let block_mask_even =
                    $V::from_array_t(self.0, core::array::from_fn(|i| f32::from(i % 8 == 7)));
                let block_mask_odd4 = $V::from_array_t(
                    self.0,
                    core::array::from_fn(|i| f32::from((4 + i) % 8 == 7)),
                );
                let safe_end = width.saturating_sub(1) / $W * $W;

                macro_rules! eval_fast_chunk {
                    ($x:expr, $block_x:expr, $masked:expr, $live:expr) => {{
                        let x = $x;
                        let block_x = $block_x;
                        let m0 = self.vertical_fast_moment_vec(taps, 0, x);
                        let m1 = self.vertical_fast_moment_vec(taps, 1, x);
                        let m2 = self.vertical_fast_moment_vec(taps, 2, x);

                        let mean_a = m0 * self.splat(MEAN) + offset;
                        let mean_b = m1 * self.splat(MEAN) + offset;
                        let mean_e = mean_a - mean_b;
                        let va = self.moment_variance(m0, m2);
                        let l = (mean_e
                            * mean_e
                            * self.rcp_nr1(mean_a * mean_a + mean_b * mean_b + c2, C2))
                        .min(one);

                        let (a, hx_a, hy_a, ba, ra) =
                            self.spatial_fast_side(&pixels, 0, x, block_x, phase_y);
                        let (b, _, _, bb, rb) =
                            self.spatial_fast_side(&pixels, 1, x, block_x, phase_y);

                        let rae = (a - b).abs();
                        let rg = (ra - rb).abs();

                        let hf_src = a - mean_a;
                        let hf_dst = b - mean_b;
                        let diff_src = hf_src.abs();
                        let diff_dst = hf_dst.abs();
                        let ed = (diff_dst - diff_src) * self.rcp_nr1(one + diff_src, 1.0);
                        let v1_det = (-ed).max(zero);
                        let v1_art = ed.max(zero);
                        let v1_det2 = v1_det * v1_det;
                        let v1_det4 = v1_det2 * v1_det2;
                        let v1_art2 = v1_art * v1_art;
                        let v1_art4 = v1_art2 * v1_art2;

                        let hs2 = hf_src * hf_src;
                        let hd2 = hf_dst * hf_dst;
                        let inv_hf2 = self.rcp_nr1(hs2 + hd2 + c_hf, 1e-4);
                        let v2_hf_loss = (hs2 - hd2).max(zero) * inv_hf2;
                        let v2_hf_mag_loss = (diff_src - diff_dst).max(zero)
                            * self.rcp_nr1(diff_src + diff_dst + c_hf, 1e-4);

                        let ed_diff = diff_src - diff_dst;
                        let edge_dissim = ed_diff * ed_diff * inv_hf2;
                        let det_v2 = $V::blend(diff_dst.simd_lt(diff_src), edge_dissim, zero);
                        let art_v2 = $V::blend(diff_src.simd_lt(diff_dst), edge_dissim, zero);
                        let sal_det = det_v2 * self.rcp_nr1(det_v2 + c_peak, 0.05);
                        let sal_art = art_v2 * self.rcp_nr1(art_v2 + c_peak, 0.05);

                        let sa = va.sqrt();
                        let pjnd = rae
                            * self
                                .rcp_nr1(rae + self.splat(0.1) * (one + self.splat(4.0) * sa), 0.1);
                        let blk_exc =
                            (bb - ba).max(zero) * self.rcp_nr1(ba + bb + self.splat(1e-3), 1e-3);
                        let ga_oct = if NEED_FRAG {
                            hx_a.max(hy_a) + oct_k * hx_a.min(hy_a)
                        } else {
                            zero
                        };

                        let vals = [
                            l,
                            rae,
                            rg,
                            v1_det,
                            v1_det2,
                            v1_det4,
                            v1_art4,
                            sal_det * det_v2,
                            sal_det,
                            sal_art * art_v2,
                            sal_art,
                            v2_hf_loss,
                            v2_hf_mag_loss,
                            hs2,
                            hd2,
                            diff_src,
                            diff_dst,
                            pjnd,
                            blk_exc,
                            ga_oct,
                        ];
                        if $masked {
                            let live = $live;
                            for k in 0..20 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..20 {
                                acc[k] += vals[k];
                            }
                        }
                    }};
                }

                for x in (0..safe_end).step_by($W) {
                    let bx = if $W == 4 && (x & 4) != 0 {
                        block_mask_odd4
                    } else {
                        block_mask_even
                    };
                    eval_fast_chunk!(x, bx, false, one);
                }
                for x in (safe_end..width).step_by($W) {
                    let bx = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| f32::from((x + i) % 8 == 7 && x + i + 1 < width)),
                    );
                    if width - x >= $W {
                        eval_fast_chunk!(x, bx, false, one);
                    } else {
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|i| f32::from(x + i < width)),
                        );
                        eval_fast_chunk!(x, bx, true, live);
                    }
                }

                rows.features[0] += f64::from(acc[0].reduce_add()); // L1
                rows.features[7] += f64::from(acc[1].reduce_add()); // MAE
                rows.features[12] += f64::from(acc[2].reduce_add()); // RG
                rows.features[REF_START + 3] += f64::from(acc[3].reduce_add()); // 27: ref_v1_det_mean
                rows.ref_aux[6] += f64::from(acc[4].reduce_add()); // v1_det2 -> 28
                rows.ref_aux[7] += f64::from(acc[5].reduce_add()); // v1_det4 -> 29
                rows.ref_aux[9] += f64::from(acc[6].reduce_add()); // v1_art4 -> 32
                rows.ref_aux[2] += f64::from(acc[7].reduce_add()); // ws_det_num -> 33
                rows.ref_aux[3] += f64::from(acc[8].reduce_add()); // ws_det_den -> 33
                rows.ref_aux[4] += f64::from(acc[9].reduce_add()); // ws_art_num -> 34
                rows.ref_aux[5] += f64::from(acc[10].reduce_add()); // ws_art_den -> 34
                rows.features[REF_START + 11] += f64::from(acc[11].reduce_add()); // 35: ref_v2_hf_loss
                rows.features[REF_START + 13] += f64::from(acc[12].reduce_add()); // 37: ref_v2_hf_mag_loss
                rows.ref_aux[10] += f64::from(acc[13].reduce_add()); // hs2 -> 38
                rows.ref_aux[11] += f64::from(acc[14].reduce_add()); // hd2 -> 38
                rows.ref_aux[12] += f64::from(acc[15].reduce_add()); // diff_src -> 39
                rows.ref_aux[13] += f64::from(acc[16].reduce_add()); // diff_dst -> 39
                rows.features[REF_START + 16] += f64::from(acc[17].reduce_add()); // 40: ref_pjnd
                rows.features[REF_START + 17] += f64::from(acc[18].reduce_add()); // 41: ref_block_excess
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[19].reduce_add());
                }
            }

            /// L1-resident 256-pixel panel horizontal 2-moment `[ac, bc]` sums (`0` `ac²` moment!).
            #[inline(always)]
            pub(super) fn horizontal_ultra_math(
                self,
                a: &[f32],
                b: &[f32],
                center: f32,
                out: &mut UltraMoments,
                padded: usize,
            ) {
                const _: () = assert!(MOMENTS_ULTRA == 2);
                let center = self.splat(center);
                let mut scratch = [[0.0_f32; PANEL_RAW]; MOMENTS_ULTRA];
                for panel_x in (0..padded).step_by(PANEL) {
                    let panel_w = (padded - panel_x).min(PANEL);
                    let raw_w = panel_w + 16;
                    for dx in (0..raw_w).step_by($W) {
                        let va = self.load(a, panel_x + dx);
                        let vb = self.load(b, panel_x + dx);
                        self.store(va - center, &mut scratch[0], dx);
                        self.store(vb - center, &mut scratch[1], dx);
                    }
                    for (ph, raw) in out.iter_mut().zip(&scratch) {
                        for dx in (0..panel_w).step_by($W) {
                            let load = |k: usize| self.load(raw, dx + k);
                            let lo = ((load(0) + load(1)) + (load(2) + load(3)))
                                + ((load(4) + load(5)) + (load(6) + load(7)));
                            let hi = (load(8) + load(9)) + load(10);
                            self.store(lo + hi, ph, panel_x + dx);
                        }
                    }
                }
            }

            #[inline(always)]
            fn vertical_ultra_moment_vec(
                self,
                taps: &[&UltraMoments; TAPS],
                m: usize,
                x: usize,
            ) -> $V<T> {
                let load = |k: usize| self.load(&taps[k][m], x);
                (((load(0) + load(1)) + (load(2) + load(3)))
                    + ((load(4) + load(5)) + (load(6) + load(7))))
                    + ((load(8) + load(9)) + load(10))
            }

            /// Symmetric 5-point spatial stencil on plane `side` (`0` = A, `1` = B) returning
            /// `(center, sym_grad, block, ring)`, where
            /// `sym_grad = 0.25 * ((|dx| + |back_x|) + (|dy| + |back_y|))` is exact under both
            /// transpose and `180°` flip!
            #[inline(always)]
            fn spatial_ultra_side(
                self,
                pixels: &PixelStencil<'_>,
                side: usize,
                x: usize,
                block_x: $V<T>,
                block_y: bool,
            ) -> ($V<T>, $V<T>, $V<T>, $V<T>) {
                let zero = self.splat(0.0);
                let i = x + RADIUS;
                let center = self.load(pixels.center[side], i);
                let dx = self.load(pixels.center[side], i + 1) - center;
                let dy = self.load(pixels.after[side], i) - center;
                let back_x = center - self.load(pixels.center[side], i - 1);
                let back_y = center - self.load(pixels.before[side], i);
                let hx = dx.abs();
                let hy = dy.abs();
                let px = back_x.abs();
                let py = back_y.abs();
                let boundary_y = if block_y { (hy - py).max(zero) } else { zero };
                let block = block_x * (hx - px).max(zero) + boundary_y;
                let ring = ((hx + px - (dx + back_x).abs()).max(zero)
                    + (hy + py - (dy + back_y).abs()).max(zero))
                    * self.splat(0.5);
                let sym_g = ((hx + px) + (hy + py)) * self.splat(0.25);
                (center, sym_g, block, ring)
            }

            #[inline(always)]
            fn spatial_ultra_ref_side(
                self,
                pixels: &PixelStencil<'_>,
                x: usize,
                block_x: $V<T>,
                block_y: bool,
            ) -> ($V<T>, $V<T>, $V<T>, $V<T>) {
                self.spatial_ultra_side(pixels, 0, x, block_x, block_y)
            }

            /// `UltraFast` 2-moment `[ac, bc]` vertical + 15-slot evaluator (`0` `ac²` blur, `0` `sqrt`!).
            #[inline(always)]
            pub(super) fn vertical_and_terms_ultra_math<const NEED_FRAG: bool>(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                let zero = self.splat(0.0);
                let half = self.splat(0.5);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let c_hf = self.splat(1e-4);
                let c_peak = self.splat(0.05);

                let mut acc = [zero; 20];
                let width = pixels.width;
                let offset = self.splat(OFFSETS[channel]);
                let phase_y = pixels.y % 8 == 7 && pixels.y + 1 < pixels.height;

                let block_mask_even =
                    $V::from_array_t(self.0, core::array::from_fn(|i| f32::from(i % 8 == 7)));
                let block_mask_odd4 = $V::from_array_t(
                    self.0,
                    core::array::from_fn(|i| f32::from((4 + i) % 8 == 7)),
                );
                let safe_end = width.saturating_sub(1) / $W * $W;

                macro_rules! eval_ultra_chunk {
                    ($x:expr, $block_x:expr, $masked:expr, $live:expr) => {{
                        let x = $x;
                        let block_x = $block_x;
                        let m0 = self.vertical_ultra_moment_vec(taps, 0, x);
                        let m1 = self.vertical_ultra_moment_vec(taps, 1, x);

                        let mean_a = m0 * self.splat(MEAN) + offset;
                        let mean_b = m1 * self.splat(MEAN) + offset;
                        let mean_e = mean_a - mean_b;
                        let l = (mean_e
                            * mean_e
                            * self.rcp_nr1(mean_a * mean_a + mean_b * mean_b + c2, C2))
                        .min(one);

                        let (a, sym_g_a, ba, ra) =
                            self.spatial_ultra_ref_side(&pixels, x, block_x, phase_y);
                        let (b, _, _, bb, rb) =
                            self.spatial_fast_side(&pixels, 1, x, block_x, phase_y);

                        let rae = (a - b).abs();
                        let rg = (ra - rb).abs();

                        let hf_src = a - mean_a;
                        let hf_dst = b - mean_b;
                        let diff_src = hf_src.abs();
                        let diff_dst = hf_dst.abs();
                        let ed = (diff_dst - diff_src) * self.rcp_nr1(one + diff_src, 1.0);
                        let v1_det = (-ed).max(zero);
                        let v1_art = ed.max(zero);
                        let v1_det2 = v1_det * v1_det;
                        let v1_det4 = v1_det2 * v1_det2;
                        let v1_art2 = v1_art * v1_art;
                        let v1_art4 = v1_art2 * v1_art2;

                        let hs2 = hf_src * hf_src;
                        let hd2 = hf_dst * hf_dst;
                        let inv_hf2 = self.rcp_nr1(hs2 + hd2 + c_hf, 1e-4);
                        let v2_hf_loss = (hs2 - hd2).max(zero) * inv_hf2;
                        let v2_hf_mag_loss = (diff_src - diff_dst).max(zero)
                            * self.rcp_nr1(diff_src + diff_dst + c_hf, 1e-4);

                        let ed_diff = diff_src - diff_dst;
                        let edge_dissim = ed_diff * ed_diff * inv_hf2;
                        let det_v2 = $V::blend(diff_dst.simd_lt(diff_src), edge_dissim, zero);
                        let art_v2 = $V::blend(diff_src.simd_lt(diff_dst), edge_dissim, zero);
                        let sal_det = det_v2 * self.rcp_nr1(det_v2 + c_peak, 0.05);
                        let sal_art = art_v2 * self.rcp_nr1(art_v2 + c_peak, 0.05);

                        let sa_proxy = (diff_src + sym_g_a) * half;
                        let pjnd = rae * self.rcp_nr1(
                            rae + self.splat(0.1) * (one + self.splat(4.0) * sa_proxy),
                            0.1,
                        );
                        let blk_exc =
                            (bb - ba).max(zero) * self.rcp_nr1(ba + bb + self.splat(1e-3), 1e-3);
                        let ga = if NEED_FRAG { sym_g_a } else { zero };

                        let vals = [
                            l,
                            rae,
                            rg,
                            v1_det,
                            v1_det2,
                            v1_det4,
                            v1_art4,
                            sal_det * det_v2,
                            sal_det,
                            sal_art * art_v2,
                            sal_art,
                            v2_hf_loss,
                            v2_hf_mag_loss,
                            hs2,
                            hd2,
                            diff_src,
                            diff_dst,
                            pjnd,
                            blk_exc,
                            ga,
                        ];
                        if $masked {
                            let live = $live;
                            for k in 0..20 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..20 {
                                acc[k] += vals[k];
                            }
                        }
                    }};
                }

                for x in (0..safe_end).step_by($W) {
                    let bx = if $W == 4 && (x & 4) != 0 {
                        block_mask_odd4
                    } else {
                        block_mask_even
                    };
                    eval_ultra_chunk!(x, bx, false, one);
                }
                for x in (safe_end..width).step_by($W) {
                    let bx = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| f32::from((x + i) % 8 == 7 && x + i + 1 < width)),
                    );
                    if width - x >= $W {
                        eval_ultra_chunk!(x, bx, false, one);
                    } else {
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|i| f32::from(x + i < width)),
                        );
                        eval_ultra_chunk!(x, bx, true, live);
                    }
                }

                rows.features[0] += f64::from(acc[0].reduce_add());
                rows.features[7] += f64::from(acc[1].reduce_add());
                rows.features[12] += f64::from(acc[2].reduce_add());
                rows.features[REF_START + 3] += f64::from(acc[3].reduce_add());
                rows.ref_aux[6] += f64::from(acc[4].reduce_add());
                rows.ref_aux[7] += f64::from(acc[5].reduce_add());
                rows.ref_aux[9] += f64::from(acc[6].reduce_add());
                rows.ref_aux[2] += f64::from(acc[7].reduce_add());
                rows.ref_aux[3] += f64::from(acc[8].reduce_add());
                rows.ref_aux[4] += f64::from(acc[9].reduce_add());
                rows.ref_aux[5] += f64::from(acc[10].reduce_add());
                rows.features[REF_START + 11] += f64::from(acc[11].reduce_add());
                rows.features[REF_START + 13] += f64::from(acc[12].reduce_add());
                rows.ref_aux[10] += f64::from(acc[13].reduce_add());
                rows.ref_aux[11] += f64::from(acc[14].reduce_add());
                rows.ref_aux[12] += f64::from(acc[15].reduce_add());
                rows.ref_aux[13] += f64::from(acc[16].reduce_add());
                rows.features[REF_START + 16] += f64::from(acc[17].reduce_add());
                rows.features[REF_START + 17] += f64::from(acc[18].reduce_add());
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[19].reduce_add());
                }
            }

            /// Algebraically `0`-ULP swap-symmetric `Moments2` (`Variant::Moments2S4`) 2-moment `[ac, bc]`
            /// evaluator (`f(A, B) == f(B, A)` bit-for-bit across all SIMD tiers and thread counts).
            #[inline(always)]
            pub(super) fn vertical_and_terms_moments2_sym_math<const NEED_FRAG: bool>(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                let zero = self.splat(0.0);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let c_hf = self.splat(1e-4);
                let c_peak = self.splat(0.05);

                let mut acc = [zero; 20];
                let width = pixels.width;
                let offset = self.splat(OFFSETS[channel]);
                let phase_y = pixels.y % 8 == 7 && pixels.y + 1 < pixels.height;

                let block_mask_even =
                    $V::from_array_t(self.0, core::array::from_fn(|i| f32::from(i % 8 == 7)));
                let block_mask_odd4 = $V::from_array_t(
                    self.0,
                    core::array::from_fn(|i| f32::from((4 + i) % 8 == 7)),
                );
                let safe_end = width.saturating_sub(1) / $W * $W;

                macro_rules! eval_moments2_sym_chunk {
                    ($x:expr, $block_x:expr, $masked:expr, $live:expr) => {{
                        let x = $x;
                        let block_x = $block_x;
                        let m0 = self.vertical_ultra_moment_vec(taps, 0, x);
                        let m1 = self.vertical_ultra_moment_vec(taps, 1, x);

                        let mean_a = m0 * self.splat(MEAN) + offset;
                        let mean_b = m1 * self.splat(MEAN) + offset;
                        let mean_e = mean_a - mean_b;
                        let ma2_mb2 = (mean_a * mean_a) + (mean_b * mean_b);
                        let l = (mean_e * mean_e * self.rcp_nr1(ma2_mb2 + c2, C2)).min(one);

                        let (a, sym_g_a, ba, ra) =
                            self.spatial_ultra_side(&pixels, 0, x, block_x, phase_y);
                        let (b, sym_g_b, bb, rb) =
                            self.spatial_ultra_side(&pixels, 1, x, block_x, phase_y);

                        let rae = (a - b).abs();
                        let rg = (ra - rb).abs();

                        let hf_a = a - mean_a;
                        let hf_b = b - mean_b;
                        let diff_a = hf_a.abs();
                        let diff_b = hf_b.abs();
                        let diff_sum = diff_a + diff_b;
                        let ed_abs = (diff_a - diff_b).abs();
                        let ed_sym = ed_abs * self.rcp_nr1(one + half * diff_sum, 1.0);
                        let ed_sym2 = ed_sym * ed_sym;
                        let ed_sym4 = ed_sym2 * ed_sym2;

                        let gd_abs = (sym_g_a - sym_g_b).abs();
                        let g_sum = sym_g_a + sym_g_b;
                        let gd = gd_abs * self.rcp_nr1(g_sum + c_hf, 1e-4);
                        let gd2 = gd * gd;
                        let gd4 = gd2 * gd2;

                        let ha2 = hf_a * hf_a;
                        let hb2 = hf_b * hf_b;
                        let h2_sum = ha2 + hb2;
                        let inv_hf2 = self.rcp_nr1(h2_sum + c_hf, 1e-4);
                        let v2_hf_diff = (ha2 - hb2).abs() * inv_hf2;
                        let v2_hf_mag_diff = ed_abs * self.rcp_nr1(diff_sum + c_hf, 1e-4);

                        let edge_dissim = ed_abs * ed_abs * inv_hf2;
                        let sal_e = edge_dissim * self.rcp_nr1(edge_dissim + c_peak, 0.05);

                        let ga2 = sym_g_a * sym_g_a;
                        let gb2 = sym_g_b * sym_g_b;
                        let g2_sum = ga2 + gb2;
                        let grad_dissim =
                            gd_abs * gd_abs * self.rcp_nr1(g2_sum + c_hf, 1e-4);
                        let sal_g = grad_dissim * self.rcp_nr1(grad_dissim + c_peak, 0.05);

                        let sym_proxy = ((diff_a + sym_g_a) + (diff_b + sym_g_b)) * quarter;
                        let pjnd = rae * self.rcp_nr1(
                            rae + self.splat(0.1) * (one + self.splat(4.0) * sym_proxy),
                            0.1,
                        );
                        let blk_diff = (ba - bb).abs()
                            * self.rcp_nr1((ba + bb) + self.splat(1e-3), 1e-3);
                        let g_sym = if NEED_FRAG { g_sum * half } else { zero };

                        let vals = [
                            l,
                            rae,
                            rg,
                            ed_sym,
                            ed_sym2,
                            ed_sym4,
                            gd4,
                            sal_e * edge_dissim,
                            sal_e,
                            sal_g * grad_dissim,
                            sal_g,
                            v2_hf_diff,
                            v2_hf_mag_diff,
                            ha2,
                            hb2,
                            diff_a,
                            diff_b,
                            pjnd,
                            blk_diff,
                            g_sym,
                        ];
                        if $masked {
                            let live = $live;
                            for k in 0..20 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..20 {
                                acc[k] += vals[k];
                            }
                        }
                    }};
                }

                for x in (0..safe_end).step_by($W) {
                    let bx = if $W == 4 && (x & 4) != 0 {
                        block_mask_odd4
                    } else {
                        block_mask_even
                    };
                    eval_moments2_sym_chunk!(x, bx, false, one);
                }
                for x in (safe_end..width).step_by($W) {
                    let bx = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| f32::from((x + i) % 8 == 7 && x + i + 1 < width)),
                    );
                    if width - x >= $W {
                        eval_moments2_sym_chunk!(x, bx, false, one);
                    } else {
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|i| f32::from(x + i < width)),
                        );
                        eval_moments2_sym_chunk!(x, bx, true, live);
                    }
                }

                rows.features[0] += f64::from(acc[0].reduce_add());
                rows.features[7] += f64::from(acc[1].reduce_add());
                rows.features[12] += f64::from(acc[2].reduce_add());
                rows.features[REF_START + 3] += f64::from(acc[3].reduce_add());
                rows.ref_aux[6] += f64::from(acc[4].reduce_add());
                rows.ref_aux[7] += f64::from(acc[5].reduce_add());
                rows.ref_aux[9] += f64::from(acc[6].reduce_add());
                rows.ref_aux[2] += f64::from(acc[7].reduce_add());
                rows.ref_aux[3] += f64::from(acc[8].reduce_add());
                rows.ref_aux[4] += f64::from(acc[9].reduce_add());
                rows.ref_aux[5] += f64::from(acc[10].reduce_add());
                rows.features[REF_START + 11] += f64::from(acc[11].reduce_add());
                rows.features[REF_START + 13] += f64::from(acc[12].reduce_add());
                rows.ref_aux[10] += f64::from(acc[13].reduce_add());
                rows.ref_aux[11] += f64::from(acc[14].reduce_add());
                rows.ref_aux[12] += f64::from(acc[15].reduce_add());
                rows.ref_aux[13] += f64::from(acc[16].reduce_add());
                rows.features[REF_START + 16] += f64::from(acc[17].reduce_add());
                rows.features[REF_START + 17] += f64::from(acc[18].reduce_add());
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[19].reduce_add());
                }
            }

            /// Algebraically `0`-ULP swap-symmetric `2×2` Haar chroma downsampler + feature accumulator
            /// for `Moments2` (`Variant::Moments2S4`), masking chroma subbands with
            /// `y_mask = k_y * max(max(|Hy_a|, |Vy_a|, |Dy_a|), max(|Hy_b|, |Vy_b|, |Dy_b|))`.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_chroma_sym_math<const NEED_FRAG: bool>(
                self,
                a_top: &[f32],
                a_bot: &[f32],
                b_top: &[f32],
                b_bot: &[f32],
                a_y_top: &[f32],
                a_y_bot: &[f32],
                b_y_top: &[f32],
                b_y_bot: &[f32],
                k_y: f32,
                out_a: &mut [f32],
                out_b: &mut [f32],
                rows: &mut stream::RowTotals,
            ) {
                let w0 = a_top.len();
                let out_len = out_a.len();
                let pairs = w0 / 2;
                let chunks = pairs / $W;
                let zero = self.splat(0.0);
                let tenth = self.splat(0.1);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let one = self.splat(1.0);
                let four = self.splat(4.0);
                let oct_k = self.splat(0.414_213_56);
                let ky_v = self.splat(k_y);

                let mut acc = [zero; 7];

                macro_rules! eval_haar_sym_vec {
                    ($sa_t:expr, $da_t:expr, $sa_b:expr, $da_b:expr, $sb_t:expr, $db_t:expr, $sb_b:expr, $db_b:expr, $ymask:expr, $masked:expr, $live:expr) => {{
                        let avg_a = ($sa_t + $sa_b) * quarter;
                        let avg_b = ($sb_t + $sb_b) * quarter;
                        let ha = ($da_t + $da_b) * half;
                        let va = ($sa_t - $sa_b) * half;
                        let da = ($da_t - $da_b) * half;
                        let hb = ($db_t + $db_b) * half;
                        let vb = ($sb_t - $sb_b) * half;
                        let db = ($db_t - $db_b) * half;

                        let err_h = (ha - hb).abs();
                        let err_v = (va - vb).abs();
                        let err_d = (da - db).abs();

                        let aha = ha.abs();
                        let ava = va.abs();
                        let ada = da.abs();
                        let ahb = hb.abs();
                        let avb = vb.abs();
                        let adb = db.abs();

                        let ah_sym = (aha + ahb) * half;
                        let av_sym = (ava + avb) * half;
                        let ad_sym = (ada + adb) * half;

                        let y_mask = $ymask;
                        let jnd_h = tenth * ((one + four * ah_sym) + y_mask);
                        let jnd_v = tenth * ((one + four * av_sym) + y_mask);
                        let jnd_d = tenth * ((one + four * ad_sym) + y_mask);
                        let pjnd_h = err_h * self.rcp_nr1(err_h + jnd_h, 1e-12);
                        let pjnd_v = err_v * self.rcp_nr1(err_v + jnd_v, 1e-12);
                        let pjnd_d = err_d * self.rcp_nr1(err_d + jnd_d, 1e-12);
                        let hv_slot0 = (pjnd_h + pjnd_v) * half;
                        let d_slot1 = pjnd_d;

                        let ed_h = (aha - ahb).abs() * self.rcp_nr1((one + ah_sym) + y_mask, 1.0);
                        let ed_v = (ava - avb).abs() * self.rcp_nr1((one + av_sym) + y_mask, 1.0);
                        let ed_d = (ada - adb).abs() * self.rcp_nr1((one + ad_sym) + y_mask, 1.0);

                        let ed_h2 = ed_h * ed_h;
                        let ed_v2 = ed_v * ed_v;
                        let ed_d2 = ed_d * ed_d;
                        let hv_mag2 = (ed_h2 + ed_v2) * half;
                        let d_mag2 = ed_d2;
                        let hv_mag4 = ((ed_h2 * ed_h2) + (ed_v2 * ed_v2)) * half;
                        let d_mag4 = ed_d2 * ed_d2;

                        let g_haar_sym = if NEED_FRAG {
                            let ga_h = (aha.max(ava) + oct_k * aha.min(ava)) + half * ada;
                            let gb_h = (ahb.max(avb) + oct_k * ahb.min(avb)) + half * adb;
                            (ga_h + gb_h) * half
                        } else {
                            zero
                        };

                        let vals = [hv_slot0, d_slot1, hv_mag2, d_mag2, hv_mag4, d_mag4, g_haar_sym];
                        if $masked {
                            let live = $live;
                            for k in 0..7 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..7 {
                                acc[k] += vals[k];
                            }
                        }
                        (avg_a, avg_b)
                    }};
                }

                for c in 0..chunks {
                    let base_in = c * (2 * $W);
                    let base_out = c * $W;
                    let (sa_t, da_t) = self.0.load_pair_sum_diff(a_top, base_in);
                    let (sa_b, da_b) = self.0.load_pair_sum_diff(a_bot, base_in);
                    let (sb_t, db_t) = self.0.load_pair_sum_diff(b_top, base_in);
                    let (sb_b, db_b) = self.0.load_pair_sum_diff(b_bot, base_in);
                    let (sya_t, dya_t) = self.0.load_pair_sum_diff(a_y_top, base_in);
                    let (sya_b, dya_b) = self.0.load_pair_sum_diff(a_y_bot, base_in);
                    let (syb_t, dyb_t) = self.0.load_pair_sum_diff(b_y_top, base_in);
                    let (syb_b, dyb_b) = self.0.load_pair_sum_diff(b_y_bot, base_in);
                    let hya = ((dya_t + dya_b) * half).abs();
                    let vya = ((sya_t - sya_b) * half).abs();
                    let dya = ((dya_t - dya_b) * half).abs();
                    let hyb = ((dyb_t + dyb_b) * half).abs();
                    let vyb = ((syb_t - syb_b) * half).abs();
                    let dyb = ((dyb_t - dyb_b) * half).abs();
                    let ym_a = ky_v * hya.max(vya).max(dya);
                    let ym_b = ky_v * hyb.max(vyb).max(dyb);
                    let ymask = ym_a.max(ym_b);
                    let (avg_a, avg_b) = eval_haar_sym_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, false, one
                    );
                    self.store(avg_a, out_a, base_out);
                    self.store(avg_b, out_b, base_out);
                }

                let done_cells = chunks * $W;
                if done_cells < out_len {
                    let rem = out_len - done_cells;
                    debug_assert!(rem <= $W);
                    let pair_sd = |row: &[f32]| {
                        let mut s = [0.0_f32; $W];
                        let mut d = [0.0_f32; $W];
                        for k in 0..rem {
                            let x0 = 2 * (done_cells + k);
                            let x1 = (x0 + 1).min(w0 - 1);
                            let p0 = row[x0];
                            let p1 = row[x1];
                            s[k] = p0 + p1;
                            d[k] = p0 - p1;
                        }
                        (
                            $V::from_array_t(self.0, s),
                            $V::from_array_t(self.0, d),
                        )
                    };
                    let (sa_t, da_t) = pair_sd(a_top);
                    let (sa_b, da_b) = pair_sd(a_bot);
                    let (sb_t, db_t) = pair_sd(b_top);
                    let (sb_b, db_b) = pair_sd(b_bot);
                    let (sya_t, dya_t) = pair_sd(a_y_top);
                    let (sya_b, dya_b) = pair_sd(a_y_bot);
                    let (syb_t, dyb_t) = pair_sd(b_y_top);
                    let (syb_b, dyb_b) = pair_sd(b_y_bot);
                    let hya = ((dya_t + dya_b) * half).abs();
                    let vya = ((sya_t - sya_b) * half).abs();
                    let dya = ((dya_t - dya_b) * half).abs();
                    let hyb = ((dyb_t + dyb_b) * half).abs();
                    let vyb = ((syb_t - syb_b) * half).abs();
                    let dyb = ((dyb_t - dyb_b) * half).abs();
                    let ym_a = ky_v * hya.max(vya).max(dya);
                    let ym_b = ky_v * hyb.max(vyb).max(dyb);
                    let ymask = ym_a.max(ym_b);
                    let live = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|k| f32::from(k < rem)),
                    );
                    let (avg_a, avg_b) = eval_haar_sym_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, true, live
                    );
                    let arr_a = avg_a.to_array();
                    let arr_b = avg_b.to_array();
                    out_a[done_cells..done_cells + rem].copy_from_slice(&arr_a[..rem]);
                    out_b[done_cells..done_cells + rem].copy_from_slice(&arr_b[..rem]);
                }

                rows.features[HAAR_START] += f64::from(acc[0].reduce_add());
                rows.features[HAAR_START + 1] += f64::from(acc[1].reduce_add());
                rows.haar_aux[0] += f64::from(acc[2].reduce_add());
                rows.haar_aux[1] += f64::from(acc[3].reduce_add());
                rows.haar_aux[2] += f64::from(acc[4].reduce_add());
                rows.haar_aux[3] += f64::from(acc[5].reduce_add());
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[6].reduce_add());
                }
            }

            /// Zero-blur `scale 3` (`1/8`-res) chroma DC/MAE/PJND evaluator for `U4` (`UltraFastHaarChromaS4`).
            #[inline(always)]
            pub(super) fn s3_chroma_dc_math<const NEED_FRAG: bool>(
                self,
                pixels: PixelStencil<'_>,
                _channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                let zero = self.splat(0.0);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let quarter = self.splat(0.25);
                let width = pixels.width;
                let mut acc = [zero; 4];

                for x in (0..width).step_by($W) {
                    let i = x + RADIUS;
                    let a = self.load(pixels.center[0], i);
                    let b = self.load(pixels.center[1], i);
                    let hx = (self.load(pixels.center[0], i + 1) - a).abs();
                    let px = (a - self.load(pixels.center[0], i - 1)).abs();
                    let hy = (self.load(pixels.after[0], i) - a).abs();
                    let py = (a - self.load(pixels.before[0], i)).abs();
                    let sym_g = ((hx + px) + (hy + py)) * quarter;
                    let err = a - b;
                    let rae = err.abs();
                    let l1 = (err * err * self.rcp_nr1(a * a + b * b + c2, C2)).min(one);
                    let pjnd = rae
                        * self.rcp_nr1(
                            rae + self.splat(0.1) * (one + self.splat(4.0) * sym_g),
                            0.1,
                        );
                    let ga = if NEED_FRAG { sym_g } else { zero };
                    let vals = [l1, rae, pjnd, ga];
                    if width - x >= $W {
                        for k in 0..4 {
                            acc[k] += vals[k];
                        }
                    } else {
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|k| f32::from(x + k < width)),
                        );
                        for k in 0..4 {
                            acc[k] += vals[k] * live;
                        }
                    }
                }
                rows.features[0] += f64::from(acc[0].reduce_add());
                rows.features[7] += f64::from(acc[1].reduce_add());
                rows.features[REF_START + 16] += f64::from(acc[2].reduce_add());
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[3].reduce_add());
                }
            }

            /// Precompute reference `(mean_a, sa_proxy)` (`0` `ac²` blur, `0` `sqrt`!) for `WarmUltraFastRef`.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn vertical_ultra_ref_precompute_math(
                self,
                taps_m0: &[&[f32]; TAPS],
                ref_before: &[f32],
                ref_center: &[f32],
                ref_after: &[f32],
                width: usize,
                padded: usize,
                channel: usize,
                out_mean_a: &mut [f32],
                out_sa_proxy: &mut [f32],
            ) -> f64 {
                let zero = self.splat(0.0);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let offset = self.splat(OFFSETS[channel]);
                let mut acc_ga = zero;

                for x in (0..padded).step_by($W) {
                    let m0 = self.vertical_slice_sum(taps_m0, x);
                    let mean_a = m0 * self.splat(MEAN) + offset;
                    self.store(mean_a, out_mean_a, x);

                    if x < width {
                        let i = x + RADIUS;
                        let a = self.load(ref_center, i);
                        let hx = (self.load(ref_center, i + 1) - a).abs();
                        let px = (a - self.load(ref_center, i - 1)).abs();
                        let hy = (self.load(ref_after, i) - a).abs();
                        let py = (a - self.load(ref_before, i)).abs();
                        let sym_g = ((hx + px) + (hy + py)) * quarter;
                        let diff_src = (a - mean_a).abs();
                        let sa_proxy = (diff_src + sym_g) * half;
                        self.store(sa_proxy, out_sa_proxy, x);
                        if width - x >= $W {
                            acc_ga += sym_g;
                        } else {
                            let live = $V::from_array_t(
                                self.0,
                                core::array::from_fn(|k| f32::from(x + k < width)),
                            );
                            acc_ga += sym_g * live;
                        }
                    } else {
                        self.store(zero, out_sa_proxy, x);
                    }
                }
                f64::from(acc_ga.reduce_add())
            }

            /// Fused `2×2` box downsample (`((a0+a1)+(b0+b1))*0.25`, bit-identical to `downsample_row`)
            /// + zero-ring `2×2` Walsh-Hadamard / Haar `(HV, D)` subband chroma evaluator.
            ///
            /// - `LUMA_MASK == false` (`Variant::FastRefHaarS4`): unmasked `1 + |C_ref|` denominator +
            ///   linear `(hv_mae, d_mae)` in `slots 42..43` (bit-exact with archived `FastRefHaarS4` bakes).
            /// - `LUMA_MASK == true` (`Variant::FastRefUnifiedS4`): isotropic reference luma contrast
            ///   `y_mask = k_y * max(|Hy_ref|, |Vy_ref|, |Dy_ref|)` masks `4:2:0` chroma-siting shifts on
            ///   strong luma edges (`y_mask == 0` on iso-luminance `4:2:2` / `2×2` Nyquist patterns), and
            ///   `slots 42..43` emit bounded signed-phase-sensitive PJND (`err / (err + 0.1*(1 + 4*|C_ref| + y_mask))`).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_chroma_math<const NEED_FRAG: bool, const LUMA_MASK: bool>(
                self,
                ref_top: &[f32],
                ref_bot: &[f32],
                dst_top: &[f32],
                dst_bot: &[f32],
                ref_y_top: &[f32],
                ref_y_bot: &[f32],
                k_y: f32,
                out_ref: &mut [f32],
                out_dst: &mut [f32],
                rows: &mut stream::RowTotals,
            ) {
                let w0 = ref_top.len();
                let out_len = out_ref.len();
                let pairs = w0 / 2;
                let chunks = pairs / $W;
                let zero = self.splat(0.0);
                let tenth = self.splat(0.1);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let one = self.splat(1.0);
                let four = self.splat(4.0);
                let oct_k = self.splat(0.414_213_56);
                let ky_v = self.splat(k_y);

                let mut acc = [zero; 7];

                macro_rules! eval_haar_vec {
                    ($sa_t:expr, $da_t:expr, $sa_b:expr, $da_b:expr, $sb_t:expr, $db_t:expr, $sb_b:expr, $db_b:expr, $ymask:expr, $masked:expr, $live:expr) => {{
                        let out_a = ($sa_t + $sa_b) * quarter;
                        let out_b = ($sb_t + $sb_b) * quarter;
                        let ha = ($da_t + $da_b) * half;
                        let va = ($sa_t - $sa_b) * half;
                        let da = ($da_t - $da_b) * half;
                        let hb = ($db_t + $db_b) * half;
                        let vb = ($sb_t - $sb_b) * half;
                        let db = ($db_t - $db_b) * half;

                        let err_h = (ha - hb).abs();
                        let err_v = (va - vb).abs();
                        let err_d = (da - db).abs();

                        let aha = ha.abs();
                        let ava = va.abs();
                        let ada = da.abs();
                        let ahb = hb.abs();
                        let avb = vb.abs();
                        let adb = db.abs();

                        let y_mask = $ymask;
                        let (hv_slot0, d_slot1, denom_h, denom_v, denom_d) = if LUMA_MASK {
                            let jnd_h = tenth * (one + four * aha + y_mask);
                            let jnd_v = tenth * (one + four * ava + y_mask);
                            let jnd_d = tenth * (one + four * ada + y_mask);
                            let pjnd_h = err_h * self.rcp_nr1(err_h + jnd_h, 1e-12);
                            let pjnd_v = err_v * self.rcp_nr1(err_v + jnd_v, 1e-12);
                            let pjnd_d = err_d * self.rcp_nr1(err_d + jnd_d, 1e-12);
                            (
                                (pjnd_h + pjnd_v) * half,
                                pjnd_d,
                                one + aha + y_mask,
                                one + ava + y_mask,
                                one + ada + y_mask,
                            )
                        } else {
                            (
                                (err_h + err_v) * half,
                                err_d,
                                one + aha,
                                one + ava,
                                one + ada,
                            )
                        };

                        let ed_h = (ahb - aha) * self.rcp_nr1(denom_h, 1.0);
                        let ed_v = (avb - ava) * self.rcp_nr1(denom_v, 1.0);
                        let ed_d = (adb - ada) * self.rcp_nr1(denom_d, 1.0);

                        let det_h = (-ed_h).max(zero);
                        let det_v = (-ed_v).max(zero);
                        let det_d = (-ed_d).max(zero);
                        let art_h = ed_h.max(zero);
                        let art_v = ed_v.max(zero);
                        let art_d = ed_d.max(zero);

                        let hv_det2 = (det_h * det_h + det_v * det_v) * half;
                        let d_det2 = det_d * det_d;
                        let art_h2 = art_h * art_h;
                        let art_v2 = art_v * art_v;
                        let art_d2 = art_d * art_d;
                        let hv_art4 = (art_h2 * art_h2 + art_v2 * art_v2) * half;
                        let d_art4 = art_d2 * art_d2;

                        let ga_haar = if NEED_FRAG {
                            aha.max(ava) + oct_k * aha.min(ava) + half * ada
                        } else {
                            zero
                        };

                        let vals = [hv_slot0, d_slot1, hv_det2, d_det2, hv_art4, d_art4, ga_haar];
                        if $masked {
                            let live = $live;
                            for k in 0..7 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..7 {
                                acc[k] += vals[k];
                            }
                        }
                        (out_a, out_b)
                    }};
                }

                for c in 0..chunks {
                    let base_in = c * (2 * $W);
                    let base_out = c * $W;
                    let (sa_t, da_t) = self.0.load_pair_sum_diff(ref_top, base_in);
                    let (sa_b, da_b) = self.0.load_pair_sum_diff(ref_bot, base_in);
                    let (sb_t, db_t) = self.0.load_pair_sum_diff(dst_top, base_in);
                    let (sb_b, db_b) = self.0.load_pair_sum_diff(dst_bot, base_in);
                    let ymask = if LUMA_MASK {
                        let (sy_t, dy_t) = self.0.load_pair_sum_diff(ref_y_top, base_in);
                        let (sy_b, dy_b) = self.0.load_pair_sum_diff(ref_y_bot, base_in);
                        let hy = (dy_t + dy_b) * half;
                        let vy = (sy_t - sy_b) * half;
                        let dy = (dy_t - dy_b) * half;
                        ky_v * hy.abs().max(vy.abs()).max(dy.abs())
                    } else {
                        zero
                    };
                    let (out_a, out_b) = eval_haar_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, false, one
                    );
                    self.store(out_a, out_ref, base_out);
                    self.store(out_b, out_dst, base_out);
                }

                let done_cells = chunks * $W;
                if done_cells < out_len {
                    let rem = out_len - done_cells;
                    debug_assert!(rem <= $W);
                    let pair_sd = |row: &[f32]| {
                        let mut s = [0.0_f32; $W];
                        let mut d = [0.0_f32; $W];
                        for k in 0..rem {
                            let x0 = 2 * (done_cells + k);
                            let x1 = (x0 + 1).min(w0 - 1);
                            let p0 = row[x0];
                            let p1 = row[x1];
                            s[k] = p0 + p1;
                            d[k] = p0 - p1;
                        }
                        (
                            $V::from_array_t(self.0, s),
                            $V::from_array_t(self.0, d),
                        )
                    };
                    let (sa_t, da_t) = pair_sd(ref_top);
                    let (sa_b, da_b) = pair_sd(ref_bot);
                    let (sb_t, db_t) = pair_sd(dst_top);
                    let (sb_b, db_b) = pair_sd(dst_bot);
                    let ymask = if LUMA_MASK {
                        let (sy_t, dy_t) = pair_sd(ref_y_top);
                        let (sy_b, dy_b) = pair_sd(ref_y_bot);
                        let hy = (dy_t + dy_b) * half;
                        let vy = (sy_t - sy_b) * half;
                        let dy = (dy_t - dy_b) * half;
                        ky_v * hy.abs().max(vy.abs()).max(dy.abs())
                    } else {
                        zero
                    };
                    let live = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|k| f32::from(k < rem)),
                    );
                    let (out_a, out_b) = eval_haar_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, true, live
                    );
                    let arr_a = out_a.to_array();
                    let arr_b = out_b.to_array();
                    out_ref[done_cells..done_cells + rem].copy_from_slice(&arr_a[..rem]);
                    out_dst[done_cells..done_cells + rem].copy_from_slice(&arr_b[..rem]);
                }

                rows.features[HAAR_START] += f64::from(acc[0].reduce_add());
                rows.features[HAAR_START + 1] += f64::from(acc[1].reduce_add());
                rows.haar_aux[0] += f64::from(acc[2].reduce_add());
                rows.haar_aux[1] += f64::from(acc[3].reduce_add());
                rows.haar_aux[2] += f64::from(acc[4].reduce_add());
                rows.haar_aux[3] += f64::from(acc[5].reduce_add());
                if NEED_FRAG {
                    rows.grad_sum += f64::from(acc[6].reduce_add());
                }
            }

            /// L1-resident 256-pixel panel horizontal 2-moment `[ac, ac²]` sums (`WarmFastRef::new`).
            #[inline(always)]
            pub(super) fn horizontal_ref_2m_math(
                self,
                a: &[f32],
                center: f32,
                out_m0: &mut [f32],
                out_m2: &mut [f32],
                padded: usize,
            ) {
                let center = self.splat(center);
                let mut scratch = [[0.0_f32; PANEL_RAW]; 2];
                for panel_x in (0..padded).step_by(PANEL) {
                    let panel_w = (padded - panel_x).min(PANEL);
                    let raw_w = panel_w + 16;
                    for dx in (0..raw_w).step_by($W) {
                        let va = self.load(a, panel_x + dx);
                        let ac = va - center;
                        self.store(ac, &mut scratch[0], dx);
                        self.store(ac * ac, &mut scratch[1], dx);
                    }
                    for (ph, raw) in [out_m0 as &mut [f32], out_m2 as &mut [f32]]
                        .into_iter()
                        .zip(&scratch)
                    {
                        for dx in (0..panel_w).step_by($W) {
                            let load = |k: usize| self.load(raw, dx + k);
                            let lo = ((load(0) + load(1)) + (load(2) + load(3)))
                                + ((load(4) + load(5)) + (load(6) + load(7)));
                            let hi = (load(8) + load(9)) + load(10);
                            self.store(lo + hi, ph, panel_x + dx);
                        }
                    }
                }
            }

            /// L1-resident 256-pixel panel horizontal 1-moment `bc` sum (`WarmFastRef` candidate pass).
            #[inline(always)]
            pub(super) fn horizontal_dist_1m_math(
                self,
                b: &[f32],
                center: f32,
                out_m1: &mut [f32],
                padded: usize,
            ) {
                let center = self.splat(center);
                let mut scratch = [0.0_f32; PANEL_RAW];
                for panel_x in (0..padded).step_by(PANEL) {
                    let panel_w = (padded - panel_x).min(PANEL);
                    let raw_w = panel_w + 16;
                    for dx in (0..raw_w).step_by($W) {
                        let vb = self.load(b, panel_x + dx);
                        self.store(vb - center, &mut scratch, dx);
                    }
                    for dx in (0..panel_w).step_by($W) {
                        let load = |k: usize| self.load(&scratch, dx + k);
                        let lo = ((load(0) + load(1)) + (load(2) + load(3)))
                            + ((load(4) + load(5)) + (load(6) + load(7)));
                        let hi = (load(8) + load(9)) + load(10);
                        self.store(lo + hi, out_m1, panel_x + dx);
                    }
                }
            }

            #[inline(always)]
            fn vertical_slice_sum(self, taps: &[&[f32]; TAPS], x: usize) -> $V<T> {
                let load = |k: usize| self.load(taps[k], x);
                (((load(0) + load(1)) + (load(2) + load(3)))
                    + ((load(4) + load(5)) + (load(6) + load(7))))
                    + ((load(8) + load(9)) + load(10))
            }

            /// Precompute reference `(mean_a, sa = va.sqrt())` and accumulate `grad_sum` (`WarmFastRef::new`).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn vertical_ref_precompute_math(
                self,
                taps_m0: &[&[f32]; TAPS],
                taps_m2: &[&[f32]; TAPS],
                ref_center: &[f32],
                ref_after: &[f32],
                width: usize,
                padded: usize,
                channel: usize,
                out_mean_a: &mut [f32],
                out_sa: &mut [f32],
            ) -> f64 {
                let zero = self.splat(0.0);
                let offset = self.splat(OFFSETS[channel]);
                let oct_k = self.splat(0.414_213_56);
                let mut acc_ga = zero;

                for x in (0..padded).step_by($W) {
                    let m0 = self.vertical_slice_sum(taps_m0, x);
                    let m2 = self.vertical_slice_sum(taps_m2, x);
                    let mean_a = m0 * self.splat(MEAN) + offset;
                    let sa = self.moment_variance(m0, m2).sqrt();
                    self.store(mean_a, out_mean_a, x);
                    self.store(sa, out_sa, x);

                    if x < width {
                        let i = x + RADIUS;
                        let center = self.load(ref_center, i);
                        let hx_a = (self.load(ref_center, i + 1) - center).abs();
                        let hy_a = (self.load(ref_after, i) - center).abs();
                        let ga_oct = hx_a.max(hy_a) + oct_k * hx_a.min(hy_a);
                        if width - x >= $W {
                            acc_ga += ga_oct;
                        } else {
                            let live = $V::from_array_t(
                                self.0,
                                core::array::from_fn(|k| f32::from(x + k < width)),
                            );
                            acc_ga += ga_oct * live;
                        }
                    }
                }
                f64::from(acc_ga.reduce_add())
            }

            /// Precompute `2×2` box-downsampled reference plane + `scale 0` Haar `(ha, va, da, ymask)` (`WarmFastRef::new`).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_ref_precompute_math(
                self,
                ref_top: &[f32],
                ref_bot: &[f32],
                ref_y_top: &[f32],
                ref_y_bot: &[f32],
                k_y: f32,
                out_ref: &mut [f32],
                out_ha: &mut [f32],
                out_va: &mut [f32],
                out_da: &mut [f32],
                out_ymask: &mut [f32],
                write_ymask: bool,
            ) -> f64 {
                let w0 = ref_top.len();
                let out_len = out_ref.len();
                let pairs = w0 / 2;
                let chunks = pairs / $W;
                let zero = self.splat(0.0);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let oct_k = self.splat(0.414_213_56);
                let ky_v = self.splat(k_y);
                let mut acc_ga = zero;

                for c in 0..chunks {
                    let base_in = c * (2 * $W);
                    let base_out = c * $W;
                    let (sa_t, da_t) = self.0.load_pair_sum_diff(ref_top, base_in);
                    let (sa_b, da_b) = self.0.load_pair_sum_diff(ref_bot, base_in);
                    let out_a = (sa_t + sa_b) * quarter;
                    let ha = (da_t + da_b) * half;
                    let va = (sa_t - sa_b) * half;
                    let da = (da_t - da_b) * half;
                    let aha = ha.abs();
                    let ava = va.abs();
                    let ada = da.abs();
                    acc_ga += aha.max(ava) + oct_k * aha.min(ava) + half * ada;
                    self.store(out_a, out_ref, base_out);
                    self.store(ha, out_ha, base_out);
                    self.store(va, out_va, base_out);
                    self.store(da, out_da, base_out);
                    if write_ymask {
                        let (sy_t, dy_t) = self.0.load_pair_sum_diff(ref_y_top, base_in);
                        let (sy_b, dy_b) = self.0.load_pair_sum_diff(ref_y_bot, base_in);
                        let hy = (dy_t + dy_b) * half;
                        let vy = (sy_t - sy_b) * half;
                        let dy = (dy_t - dy_b) * half;
                        self.store(ky_v * hy.abs().max(vy.abs()).max(dy.abs()), out_ymask, base_out);
                    }
                }

                let done_cells = chunks * $W;
                if done_cells < out_len {
                    let rem = out_len - done_cells;
                    let pair_sd = |row: &[f32]| {
                        let mut s = [0.0_f32; $W];
                        let mut d = [0.0_f32; $W];
                        for k in 0..rem {
                            let x0 = 2 * (done_cells + k);
                            let x1 = (x0 + 1).min(w0 - 1);
                            let p0 = row[x0];
                            let p1 = row[x1];
                            s[k] = p0 + p1;
                            d[k] = p0 - p1;
                        }
                        ($V::from_array_t(self.0, s), $V::from_array_t(self.0, d))
                    };
                    let (sa_t, da_t) = pair_sd(ref_top);
                    let (sa_b, da_b) = pair_sd(ref_bot);
                    let out_a = (sa_t + sa_b) * quarter;
                    let ha = (da_t + da_b) * half;
                    let va = (sa_t - sa_b) * half;
                    let da = (da_t - da_b) * half;
                    let aha = ha.abs();
                    let ava = va.abs();
                    let ada = da.abs();
                    let live = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|k| f32::from(k < rem)),
                    );
                    acc_ga += (aha.max(ava) + oct_k * aha.min(ava) + half * ada) * live;
                    out_ref[done_cells..done_cells + rem]
                        .copy_from_slice(&out_a.to_array()[..rem]);
                    out_ha[done_cells..done_cells + rem].copy_from_slice(&ha.to_array()[..rem]);
                    out_va[done_cells..done_cells + rem].copy_from_slice(&va.to_array()[..rem]);
                    out_da[done_cells..done_cells + rem].copy_from_slice(&da.to_array()[..rem]);
                    if write_ymask {
                        let (sy_t, dy_t) = pair_sd(ref_y_top);
                        let (sy_b, dy_b) = pair_sd(ref_y_bot);
                        let hy = (dy_t + dy_b) * half;
                        let vy = (sy_t - sy_b) * half;
                        let dy = (dy_t - dy_b) * half;
                        let ym = ky_v * hy.abs().max(vy.abs()).max(dy.abs());
                        out_ymask[done_cells..done_cells + rem]
                            .copy_from_slice(&ym.to_array()[..rem]);
                    }
                }
                f64::from(acc_ga.reduce_add())
            }

            /// Warm distorted `2×2` chroma downsample + luma-masked Haar evaluator (`0-ULP` bit-exact!).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_warm_math<const EMIT_MAP: bool>(
                self,
                ha_ref: &[f32],
                va_ref: &[f32],
                da_ref: &[f32],
                ymask_ref: &[f32],
                dst_top: &[f32],
                dst_bot: &[f32],
                out_dst: &mut [f32],
                channel: usize,
                y_cell: usize,
                rows: &mut stream::RowTotals,
                map_blocks: &mut [[f32; 4]],
                blocks_w: usize,
            ) {
                let w0 = dst_top.len();
                let out_len = out_dst.len();
                let pairs = w0 / 2;
                let chunks = pairs / $W;
                let zero = self.splat(0.0);
                let tenth = self.splat(0.1);
                let quarter = self.splat(0.25);
                let half = self.splat(0.5);
                let one = self.splat(1.0);
                let four = self.splat(4.0);
                let ch_w = if channel == 0 { 0.55_f32 } else { 0.35_f32 };

                let mut acc = [zero; 6];

                macro_rules! eval_warm_haar {
                    ($ha:expr, $va:expr, $da:expr, $ym:expr, $sb_t:expr, $db_t:expr, $sb_b:expr, $db_b:expr, $base_out:expr, $n_valid:expr, $masked:expr, $live:expr) => {{
                        let ha = $ha;
                        let va = $va;
                        let da = $da;
                        let y_mask = $ym;
                        let out_b = ($sb_t + $sb_b) * quarter;
                        let hb = ($db_t + $db_b) * half;
                        let vb = ($sb_t - $sb_b) * half;
                        let db = ($db_t - $db_b) * half;

                        let err_h = (ha - hb).abs();
                        let err_v = (va - vb).abs();
                        let err_d = (da - db).abs();

                        let aha = ha.abs();
                        let ava = va.abs();
                        let ada = da.abs();
                        let ahb = hb.abs();
                        let avb = vb.abs();
                        let adb = db.abs();

                        let jnd_h = tenth * (one + four * aha + y_mask);
                        let jnd_v = tenth * (one + four * ava + y_mask);
                        let jnd_d = tenth * (one + four * ada + y_mask);
                        let pjnd_h = err_h * self.rcp_nr1(err_h + jnd_h, 1e-12);
                        let pjnd_v = err_v * self.rcp_nr1(err_v + jnd_v, 1e-12);
                        let pjnd_d = err_d * self.rcp_nr1(err_d + jnd_d, 1e-12);
                        let hv_slot0 = (pjnd_h + pjnd_v) * half;
                        let d_slot1 = pjnd_d;

                        let ed_h = (ahb - aha) * self.rcp_nr1(one + aha + y_mask, 1.0);
                        let ed_v = (avb - ava) * self.rcp_nr1(one + ava + y_mask, 1.0);
                        let ed_d = (adb - ada) * self.rcp_nr1(one + ada + y_mask, 1.0);

                        let det_h = (-ed_h).max(zero);
                        let det_v = (-ed_v).max(zero);
                        let det_d = (-ed_d).max(zero);
                        let art_h = ed_h.max(zero);
                        let art_v = ed_v.max(zero);
                        let art_d = ed_d.max(zero);

                        let hv_det2 = (det_h * det_h + det_v * det_v) * half;
                        let d_det2 = det_d * det_d;
                        let art_h2 = art_h * art_h;
                        let art_v2 = art_v * art_v;
                        let art_d2 = art_d * art_d;
                        let hv_art4 = (art_h2 * art_h2 + art_v2 * art_v2) * half;
                        let d_art4 = art_d2 * art_d2;

                        let vals = [hv_slot0, d_slot1, hv_det2, d_det2, hv_art4, d_art4];
                        if $masked {
                            let live = $live;
                            for k in 0..6 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..6 {
                                acc[k] += vals[k];
                            }
                        }

                        if EMIT_MAP {
                            let det_sum = ((det_h + det_v) * half + det_d).to_array();
                            let art_sum = ((art_h + art_v) * half + art_d).to_array();
                            let pjnd_sum = (hv_slot0 + d_slot1).to_array();
                            let ym_arr = y_mask.to_array();
                            let by = y_cell >> 2;
                            for lane in 0..$n_valid {
                                let bx = ($base_out + lane) >> 2;
                                let tile = &mut map_blocks[by * blocks_w + bx];
                                let d_v = ch_w * det_sum[lane];
                                let a_v = ch_w * art_sum[lane];
                                let j_v = ch_w * (0.5 * pjnd_sum[lane] + d_v + a_v);
                                // Scale by 4.0 because each 2x2 cell covers 4 base pixels!
                                tile[0] += 4.0 * j_v;
                                tile[1] += 4.0 * d_v;
                                tile[2] += 4.0 * a_v;
                                if channel == 0 {
                                    tile[3] += 4.0 * 0.25 * ym_arr[lane];
                                }
                            }
                        }
                        out_b
                    }};
                }

                for c in 0..chunks {
                    let base_in = c * (2 * $W);
                    let base_out = c * $W;
                    let ha = self.load(ha_ref, base_out);
                    let va = self.load(va_ref, base_out);
                    let da = self.load(da_ref, base_out);
                    let ym = self.load(ymask_ref, base_out);
                    let (sb_t, db_t) = self.0.load_pair_sum_diff(dst_top, base_in);
                    let (sb_b, db_b) = self.0.load_pair_sum_diff(dst_bot, base_in);
                    let out_b = eval_warm_haar!(
                        ha, va, da, ym, sb_t, db_t, sb_b, db_b, base_out, $W, false, one
                    );
                    self.store(out_b, out_dst, base_out);
                }

                let done_cells = chunks * $W;
                if done_cells < out_len {
                    let rem = out_len - done_cells;
                    let load_rem = |src: &[f32]| {
                        $V::from_array_t(
                            self.0,
                            core::array::from_fn(|k| {
                                if k < rem { src[done_cells + k] } else { 0.0 }
                            }),
                        )
                    };
                    let pair_sd = |row: &[f32]| {
                        let mut s = [0.0_f32; $W];
                        let mut d = [0.0_f32; $W];
                        for k in 0..rem {
                            let x0 = 2 * (done_cells + k);
                            let x1 = (x0 + 1).min(w0 - 1);
                            let p0 = row[x0];
                            let p1 = row[x1];
                            s[k] = p0 + p1;
                            d[k] = p0 - p1;
                        }
                        ($V::from_array_t(self.0, s), $V::from_array_t(self.0, d))
                    };
                    let ha = load_rem(ha_ref);
                    let va = load_rem(va_ref);
                    let da = load_rem(da_ref);
                    let ym = load_rem(ymask_ref);
                    let (sb_t, db_t) = pair_sd(dst_top);
                    let (sb_b, db_b) = pair_sd(dst_bot);
                    let live = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|k| f32::from(k < rem)),
                    );
                    let out_b = eval_warm_haar!(
                        ha, va, da, ym, sb_t, db_t, sb_b, db_b, done_cells, rem, true, live
                    );
                    out_dst[done_cells..done_cells + rem]
                        .copy_from_slice(&out_b.to_array()[..rem]);
                }

                rows.features[HAAR_START] += f64::from(acc[0].reduce_add());
                rows.features[HAAR_START + 1] += f64::from(acc[1].reduce_add());
                rows.haar_aux[0] += f64::from(acc[2].reduce_add());
                rows.haar_aux[1] += f64::from(acc[3].reduce_add());
                rows.haar_aux[2] += f64::from(acc[4].reduce_add());
                rows.haar_aux[3] += f64::from(acc[5].reduce_add());
            }

            /// Warm vertical 1-moment `bc` + precomputed `(mean_a, sa)` evaluator (`0-ULP` bit-exact!).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn vertical_and_terms_warm_math<const EMIT_MAP: bool>(
                self,
                taps_bc: &[&[f32]; TAPS],
                mean_a_row: &[f32],
                sa_row: &[f32],
                pixels: PixelStencil<'_>,
                channel: usize,
                scale: usize,
                rows: &mut stream::RowTotals,
                map_blocks: &mut [[f32; 4]],
                blocks_w: usize,
            ) {
                let zero = self.splat(0.0);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let c_hf = self.splat(1e-4);
                let c_peak = self.splat(0.05);

                let mut acc = [zero; 19];
                let width = pixels.width;
                let offset = self.splat(OFFSETS[channel]);
                let phase_y = pixels.y % 8 == 7 && pixels.y + 1 < pixels.height;

                let block_mask_even =
                    $V::from_array_t(self.0, core::array::from_fn(|i| f32::from(i % 8 == 7)));
                let block_mask_odd4 = $V::from_array_t(
                    self.0,
                    core::array::from_fn(|i| f32::from((4 + i) % 8 == 7)),
                );
                let safe_end = width.saturating_sub(1) / $W * $W;

                macro_rules! eval_warm_chunk {
                    ($x:expr, $block_x:expr, $n_valid:expr, $masked:expr, $live:expr) => {{
                        let x = $x;
                        let block_x = $block_x;
                        let mean_a = self.load(mean_a_row, x);
                        let sa = self.load(sa_row, x);
                        let m1 = self.vertical_slice_sum(taps_bc, x);
                        let mean_b = m1 * self.splat(MEAN) + offset;
                        let mean_e = mean_a - mean_b;
                        let l = (mean_e
                            * mean_e
                            * self.rcp_nr1(mean_a * mean_a + mean_b * mean_b + c2, C2))
                        .min(one);

                        let (a, _, _, ba, ra) =
                            self.spatial_fast_side(&pixels, 0, x, block_x, phase_y);
                        let (b, _, _, bb, rb) =
                            self.spatial_fast_side(&pixels, 1, x, block_x, phase_y);

                        let rae = (a - b).abs();
                        let rg = (ra - rb).abs();

                        let hf_src = a - mean_a;
                        let hf_dst = b - mean_b;
                        let diff_src = hf_src.abs();
                        let diff_dst = hf_dst.abs();
                        let ed = (diff_dst - diff_src) * self.rcp_nr1(one + diff_src, 1.0);
                        let v1_det = (-ed).max(zero);
                        let v1_art = ed.max(zero);
                        let v1_det2 = v1_det * v1_det;
                        let v1_det4 = v1_det2 * v1_det2;
                        let v1_art2 = v1_art * v1_art;
                        let v1_art4 = v1_art2 * v1_art2;

                        let hs2 = hf_src * hf_src;
                        let hd2 = hf_dst * hf_dst;
                        let inv_hf2 = self.rcp_nr1(hs2 + hd2 + c_hf, 1e-4);
                        let v2_hf_loss = (hs2 - hd2).max(zero) * inv_hf2;
                        let v2_hf_mag_loss = (diff_src - diff_dst).max(zero)
                            * self.rcp_nr1(diff_src + diff_dst + c_hf, 1e-4);

                        let ed_diff = diff_src - diff_dst;
                        let edge_dissim = ed_diff * ed_diff * inv_hf2;
                        let det_v2 = $V::blend(diff_dst.simd_lt(diff_src), edge_dissim, zero);
                        let art_v2 = $V::blend(diff_src.simd_lt(diff_dst), edge_dissim, zero);
                        let sal_det = det_v2 * self.rcp_nr1(det_v2 + c_peak, 0.05);
                        let sal_art = art_v2 * self.rcp_nr1(art_v2 + c_peak, 0.05);

                        let pjnd = rae
                            * self
                                .rcp_nr1(rae + self.splat(0.1) * (one + self.splat(4.0) * sa), 0.1);
                        let blk_exc =
                            (bb - ba).max(zero) * self.rcp_nr1(ba + bb + self.splat(1e-3), 1e-3);

                        let vals = [
                            l,
                            rae,
                            rg,
                            v1_det,
                            v1_det2,
                            v1_det4,
                            v1_art4,
                            sal_det * det_v2,
                            sal_det,
                            sal_art * art_v2,
                            sal_art,
                            v2_hf_loss,
                            v2_hf_mag_loss,
                            hs2,
                            hd2,
                            diff_src,
                            diff_dst,
                            pjnd,
                            blk_exc,
                        ];
                        if $masked {
                            let live = $live;
                            for k in 0..19 {
                                acc[k] += vals[k] * live;
                            }
                        } else {
                            for k in 0..19 {
                                acc[k] += vals[k];
                            }
                        }

                        if EMIT_MAP && scale <= 1 {
                            let shift = 3 - scale;
                            let cell_px = if scale == 0 { 1.0_f32 } else { 4.0_f32 };
                            let w_ch = if scale == 0 {
                                1.0_f32
                            } else {
                                [0.35_f32, 0.40_f32, 0.25_f32][channel]
                            };
                            let det_arr = (v1_det + self.splat(0.35) * v2_hf_loss).to_array();
                            let rg_exc = (rb - ra).max(zero);
                            let art_arr = (v1_art
                                + sal_art * art_v2
                                + self.splat(0.5) * blk_exc
                                + self.splat(0.5) * rg_exc)
                                .to_array();
                            let pjnd_arr = (pjnd + self.splat(0.5) * l).to_array();
                            let sa_arr = sa.to_array();
                            let by = pixels.y >> shift;
                            for lane in 0..$n_valid {
                                let bx = (x + lane) >> shift;
                                let tile = &mut map_blocks[by * blocks_w + bx];
                                let d_v = w_ch * det_arr[lane];
                                let a_v = w_ch * art_arr[lane];
                                let j_v = w_ch * (0.65 * pjnd_arr[lane] + 0.5 * (d_v + a_v));
                                tile[0] += cell_px * j_v;
                                tile[1] += cell_px * d_v;
                                tile[2] += cell_px * a_v;
                                if scale == 0 {
                                    tile[3] += 1.0 + 4.0 * sa_arr[lane];
                                }
                            }
                        }
                    }};
                }

                for x in (0..safe_end).step_by($W) {
                    let bx = if $W == 4 && (x & 4) != 0 {
                        block_mask_odd4
                    } else {
                        block_mask_even
                    };
                    eval_warm_chunk!(x, bx, $W, false, one);
                }
                for x in (safe_end..width).step_by($W) {
                    let bx = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| f32::from((x + i) % 8 == 7 && x + i + 1 < width)),
                    );
                    if width - x >= $W {
                        eval_warm_chunk!(x, bx, $W, false, one);
                    } else {
                        let rem = width - x;
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|i| f32::from(i < rem)),
                        );
                        eval_warm_chunk!(x, bx, rem, true, live);
                    }
                }

                rows.features[0] += f64::from(acc[0].reduce_add());
                rows.features[7] += f64::from(acc[1].reduce_add());
                rows.features[12] += f64::from(acc[2].reduce_add());
                rows.features[REF_START + 3] += f64::from(acc[3].reduce_add());
                rows.ref_aux[6] += f64::from(acc[4].reduce_add());
                rows.ref_aux[7] += f64::from(acc[5].reduce_add());
                rows.ref_aux[9] += f64::from(acc[6].reduce_add());
                rows.ref_aux[2] += f64::from(acc[7].reduce_add());
                rows.ref_aux[3] += f64::from(acc[8].reduce_add());
                rows.ref_aux[4] += f64::from(acc[9].reduce_add());
                rows.ref_aux[5] += f64::from(acc[10].reduce_add());
                rows.features[REF_START + 11] += f64::from(acc[11].reduce_add());
                rows.features[REF_START + 13] += f64::from(acc[12].reduce_add());
                rows.ref_aux[10] += f64::from(acc[13].reduce_add());
                rows.ref_aux[11] += f64::from(acc[14].reduce_add());
                rows.ref_aux[12] += f64::from(acc[15].reduce_add());
                rows.ref_aux[13] += f64::from(acc[16].reduce_add());
                rows.features[REF_START + 16] += f64::from(acc[17].reduce_add());
                rows.features[REF_START + 17] += f64::from(acc[18].reduce_add());
            }

            #[inline(always)]
            pub(super) fn moment_variance(self, sum: $V<T>, sum_sq: $V<T>) -> $V<T> {
                let mean = sum * self.splat(MEAN);
                (sum_sq * self.splat(MEAN) - mean * mean).max(self.splat(0.0))
            }

            /// Single shared reciprocal `visibility(low)` — bit-identical to three `rcp_nr1` calls
            /// because `0.03 < 0.05 < 0.10` implies `sigma > 0.05 => sigma > 0.03`!
            #[inline(always)]
            pub(super) fn visibility(self, sigma: $V<T>) -> [$V<T>; 3] {
                let one = self.splat(1.0);
                let full_03 = sigma.simd_le(self.splat(0.03));
                let full_05 = sigma.simd_le(self.splat(0.05));
                let full_10 = sigma.simd_le(self.splat(0.10));
                let inv = self.rcp_nr1($V::blend(full_03, one, sigma), 0.03);
                let inv2 = inv * inv;
                let inv4 = inv2 * inv2;
                [
                    $V::blend(full_03, one, (self.splat(0.03) * inv).min(one)),
                    $V::blend(full_05, one, (self.splat(0.0025) * inv2).min(one)),
                    $V::blend(full_10, one, (self.splat(0.0001) * inv4).min(one)),
                ]
            }

            #[inline(always)]
            fn spatial_terms<const HYBRID: bool>(
                self,
                pixels: &PixelStencil<'_>,
                side: usize,
                x: usize,
                block_x: $V<T>,
                block_y: bool,
            ) -> [$V<T>; 6] {
                let zero = self.splat(0.0);
                let i = x + RADIUS;
                let center = self.load(pixels.center[side], i);
                let dx = self.load(pixels.center[side], i + 1) - center;
                let dy = self.load(pixels.after[side], i) - center;
                let back_x = center - self.load(pixels.center[side], i - 1);
                let back_y = center - self.load(pixels.before[side], i);
                let g = (dx * dx + dy * dy).sqrt();
                let curvature = (dx - back_x).abs() + (dy - back_y).abs();
                let hx = dx.abs();
                let hy = dy.abs();
                let px = back_x.abs();
                let py = back_y.abs();
                let boundary_y = if block_y { (hy - py).max(zero) } else { zero };
                let block = block_x * (hx - px).max(zero) + boundary_y;
                let ring = ((hx + px - (dx + back_x).abs()).max(zero)
                    + (hy + py - (dy + back_y).abs()).max(zero))
                    * self.splat(0.5);
                let interior = if HYBRID {
                    hx * (self.splat(1.0) - block_x) + if block_y { zero } else { hy }
                } else {
                    zero
                };
                [center, g, curvature, block, ring, interior]
            }

            #[inline(always)]
            fn directed_terms(
                self,
                source: $V<T>,
                dest: $V<T>,
                high_src: $V<T>,
                high_dst: $V<T>,
                high_norm: $V<T>,
            ) -> [$V<T>; 4] {
                let zero = self.splat(0.0);
                let loss = (source - dest).max(zero);
                let gain = (dest - source).max(zero);
                let texture = self.splat(1.0) - self.negative_exp(source * self.splat(-1.0 / 0.08));
                [
                    loss * self.rcp_nr1(source + self.splat(EPS), EPS) * texture,
                    gain * self.negative_exp(source * self.splat(-1.0 / 0.045)),
                    (high_src - high_dst).max(zero) * high_norm,
                    (high_dst - high_src).max(zero) * high_norm,
                ]
            }

            #[inline(always)]
            fn vertical_moment_vec(self, taps: &[&Moments; TAPS], m: usize, x: usize) -> $V<T> {
                let load = |k: usize| self.load(&taps[k][m], x);
                (((load(0) + load(1)) + (load(2) + load(3)))
                    + ((load(4) + load(5)) + (load(6) + load(7))))
                    + ((load(8) + load(9)) + load(10))
            }

            #[cfg(test)]
            #[allow(dead_code)]
            pub(super) fn vertical_only(
                self,
                taps: &[&Moments; TAPS],
                out: &mut Moments,
                padded: usize,
            ) {
                for (m, plane) in out.iter_mut().enumerate() {
                    for x in (0..padded).step_by($W) {
                        let v = self.vertical_moment_vec(taps, m, x);
                        self.store(v, plane, x);
                    }
                }
            }

            /// Fused vertical 11-tap moment evaluation + dense symmetric & `RefRev8` terms
            /// + native SIMD `f64` power accumulation (`0` `vertical_bank` stores/reloads).
            #[inline(always)]
            pub(super) fn vertical_and_terms_math<
                const HYBRID: bool,
                const REF_MODE: bool,
                const NEED_FRAG: bool,
            >(
                self,
                taps: &[&Moments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                let zero = self.splat(0.0);
                let one = self.splat(1.0);
                let c2 = self.splat(C2);
                let eps = self.splat(EPS);
                let dzero = $DV::zero_t(self.0);

                let mut totals = [zero; 13];
                let mut ref_means = [zero; 7];
                let mut ref_ws = [zero; 6];
                let mut orientation = [zero; 2];
                let mut grad_acc = zero;
                let mut powers_lo = [dzero; 7];
                let mut powers_hi = [dzero; 7];
                let mut ref_powers_lo = [dzero; 8];
                let mut ref_powers_hi = [dzero; 8];
                #[cfg(test)]
                let mut orientation_parts = [[zero; 3]; 2];
                #[cfg(test)]
                let mut mean_fragility = zero;
                let mut forward = [zero; 4];
                let mut reverse = [zero; 4];

                let width = pixels.width;
                let offset = self.splat(OFFSETS[channel]);
                let phase_y = pixels.y % 8 == 7 && pixels.y + 1 < pixels.height;

                // Precomputed constant 8-px block masks for interior chunks (`x + W < width`).
                let block_mask_even =
                    $V::from_array_t(self.0, core::array::from_fn(|i| f32::from(i % 8 == 7)));
                let block_mask_odd4 = $V::from_array_t(
                    self.0,
                    core::array::from_fn(|i| f32::from((4 + i) % 8 == 7)),
                );

                let safe_end = width.saturating_sub(1) / $W * $W;

                macro_rules! eval_chunk {
                    ($x:expr, $block_x:expr, $masked:expr, $live:expr) => {{
                        let x = $x;
                        let block_x = $block_x;
                        let m0 = self.vertical_moment_vec(taps, 0, x);
                        let m1 = self.vertical_moment_vec(taps, 1, x);
                        let m2 = self.vertical_moment_vec(taps, 2, x);
                        let m3 = self.vertical_moment_vec(taps, 3, x);
                        let m4 = self.vertical_moment_vec(taps, 4, x);
                        let m5 = self.vertical_moment_vec(taps, 5, x);

                        let mean_a = m0 * self.splat(MEAN) + offset;
                        let mean_b = m1 * self.splat(MEAN) + offset;
                        let mean_e = m2 * self.splat(MEAN);
                        let va = self.moment_variance(m0, m3);
                        let vb = self.moment_variance(m1, m4);
                        let ve = self.moment_variance(m2, m5);
                        let l = (mean_e
                            * mean_e
                            * self.rcp_nr1(mean_a * mean_a + mean_b * mean_b + c2, C2))
                        .min(one);
                        let structure = (ve * self.rcp_nr1(va + vb + c2, C2)).min(self.splat(2.0));
                        let damage = (l + (one - l) * structure).max(zero);

                        let [a, ga, ca, ba, ra, ia] =
                            self.spatial_terms::<HYBRID>(&pixels, 0, x, block_x, phase_y);
                        let [b, gb, cb, bb, rb, ib] =
                            self.spatial_terms::<HYBRID>(&pixels, 1, x, block_x, phase_y);
                        let e = a - b;
                        let g_delta = ga - gb;
                        let gms = g_delta * g_delta * self.rcp_nr1(ga * ga + gb * gb + c2, C2);
                        let wa = ca * self.rcp_nr1(ca + ga + c2, C2);
                        let wb = cb * self.rcp_nr1(cb + gb + c2, C2);
                        let edge = (wa - wb).abs();

                        let low = va.min(vb).sqrt();
                        let high = va.max(vb).sqrt();
                        let delta = high - low;
                        let [md, me, mf] = self.visibility(low);
                        let smooth = self.negative_exp(low * self.splat(-1.0 / 0.045));
                        let textured = one - self.negative_exp(low * self.splat(-1.0 / 0.08));
                        let art = delta * smooth;
                        let det = delta * self.rcp_nr1(high + eps, EPS) * textured;
                        let frag_a = ra * self.rcp_nr1(ga + ra + c2, C2);
                        let frag_b = rb * self.rcp_nr1(gb + rb + c2, C2);
                        let fragility = frag_a.max(frag_b) * damage;

                        let sym_vals = [
                            l,
                            structure,
                            e.abs(),
                            gms,
                            edge,
                            (ba - bb).abs(),
                            (ra - rb).abs(),
                            damage * md,
                            damage * me,
                            damage * mf,
                            art,
                            det,
                            fragility,
                        ];
                        if $masked {
                            let live = $live;
                            for k in 0..13 {
                                totals[k] += sym_vals[k] * live;
                            }
                            if NEED_FRAG {
                                let g_term = if REF_MODE {
                                    ga
                                } else {
                                    (ga + gb) * self.splat(0.5)
                                };
                                grad_acc += g_term * live;
                            }
                        } else {
                            for k in 0..13 {
                                totals[k] += sym_vals[k];
                            }
                            if NEED_FRAG {
                                let g_term = if REF_MODE {
                                    ga
                                } else {
                                    (ga + gb) * self.splat(0.5)
                                };
                                grad_acc += g_term;
                            }
                        }

                        let lm = if $masked { l * $live } else { l };
                        let sm = if $masked {
                            structure.max(zero) * $live
                        } else {
                            structure.max(zero)
                        };
                        let dm = if $masked { damage * $live } else { damage };
                        let em = if $masked { e * $live } else { e };

                        let (l_lo, l_hi) = self.0.widen_f64(lm);
                        let (s_lo, s_hi) = self.0.widen_f64(sm);
                        let (d_lo, d_hi) = self.0.widen_f64(dm);
                        let (e_lo, e_hi) = self.0.widen_f64(em);

                        let l2_lo = l_lo * l_lo;
                        let l2_hi = l_hi * l_hi;
                        let d2_lo = d_lo * d_lo;
                        let d2_hi = d_hi * d_hi;
                        let d4_lo = d2_lo * d2_lo;
                        let d4_hi = d2_hi * d2_hi;

                        powers_lo[0] += l2_lo;
                        powers_hi[0] += l2_hi;
                        powers_lo[1] += l2_lo * l2_lo;
                        powers_hi[1] += l2_hi * l2_hi;
                        powers_lo[2] += s_lo * s_lo;
                        powers_hi[2] += s_hi * s_hi;
                        powers_lo[3] += d2_lo;
                        powers_hi[3] += d2_hi;
                        powers_lo[4] += d4_lo;
                        powers_hi[4] += d4_hi;
                        powers_lo[5] += e_lo * e_lo;
                        powers_hi[5] += e_hi * e_hi;
                        powers_lo[6] += d4_lo * d4_lo;
                        powers_hi[6] += d4_hi * d4_hi;

                        if REF_MODE {
                            let hf_src = a - mean_a;
                            let hf_dst = b - mean_b;
                            let diff_src = hf_src.abs();
                            let diff_dst = hf_dst.abs();
                            let ed = (diff_dst - diff_src) * self.rcp_nr1(one + diff_src, 1.0);
                            let v1_det = (-ed).max(zero);
                            let v1_art = ed.max(zero);

                            let hs2 = hf_src * hf_src;
                            let hd2 = hf_dst * hf_dst;
                            let c_hf = self.splat(1e-4);
                            let inv_hf2 = self.rcp_nr1(hs2 + hd2 + c_hf, 1e-4);
                            let v2_hf_loss = (hs2 - hd2).max(zero) * inv_hf2;
                            let v2_hf_gain = (hd2 - hs2).max(zero) * inv_hf2;
                            let v2_hf_mag_loss = (diff_src - diff_dst).max(zero)
                                * self.rcp_nr1(diff_src + diff_dst + c_hf, 1e-4);

                            let ed_diff = diff_src - diff_dst;
                            let edge_dissim = ed_diff * ed_diff * inv_hf2;
                            let det_v2 = $V::blend(diff_dst.simd_lt(diff_src), edge_dissim, zero);
                            let art_v2 = $V::blend(diff_src.simd_lt(diff_dst), edge_dissim, zero);

                            let c_peak = self.splat(0.05);
                            let sal_d = damage * self.rcp_nr1(damage + c_peak, 0.05);
                            let sal_det = det_v2 * self.rcp_nr1(det_v2 + c_peak, 0.05);
                            let sal_art = art_v2 * self.rcp_nr1(art_v2 + c_peak, 0.05);

                            let sa = va.sqrt();
                            let rae = e.abs();
                            let pjnd = rae
                                * self.rcp_nr1(
                                    rae + self.splat(0.1) * (one + self.splat(4.0) * sa),
                                    0.1,
                                );
                            let blk_exc = (bb - ba).max(zero)
                                * self.rcp_nr1(ba + bb + self.splat(1e-3), 1e-3);

                            let rmeans = [
                                v1_det,
                                v1_art,
                                v2_hf_loss,
                                v2_hf_gain,
                                v2_hf_mag_loss,
                                pjnd,
                                blk_exc,
                            ];
                            let rws = [
                                sal_d * damage,
                                sal_d,
                                sal_det * det_v2,
                                sal_det,
                                sal_art * art_v2,
                                sal_art,
                            ];
                            if $masked {
                                let live = $live;
                                for k in 0..7 {
                                    ref_means[k] += rmeans[k] * live;
                                }
                                for k in 0..6 {
                                    ref_ws[k] += rws[k] * live;
                                }
                            } else {
                                for k in 0..7 {
                                    ref_means[k] += rmeans[k];
                                }
                                for k in 0..6 {
                                    ref_ws[k] += rws[k];
                                }
                            }

                            let det_m = if $masked { v1_det * $live } else { v1_det };
                            let art_m = if $masked { v1_art * $live } else { v1_art };
                            let hs2_m = if $masked { hs2 * $live } else { hs2 };
                            let hd2_m = if $masked { hd2 * $live } else { hd2 };
                            let ds_m = if $masked { diff_src * $live } else { diff_src };
                            let dd_m = if $masked { diff_dst * $live } else { diff_dst };

                            let (vd_lo, vd_hi) = self.0.widen_f64(det_m);
                            let (va_lo, va_hi) = self.0.widen_f64(art_m);
                            let vd2_lo = vd_lo * vd_lo;
                            let vd2_hi = vd_hi * vd_hi;
                            let va2_lo = va_lo * va_lo;
                            let va2_hi = va_hi * va_hi;
                            ref_powers_lo[0] += vd2_lo;
                            ref_powers_hi[0] += vd2_hi;
                            ref_powers_lo[1] += vd2_lo * vd2_lo;
                            ref_powers_hi[1] += vd2_hi * vd2_hi;
                            ref_powers_lo[2] += va2_lo;
                            ref_powers_hi[2] += va2_hi;
                            ref_powers_lo[3] += va2_lo * va2_lo;
                            ref_powers_hi[3] += va2_hi * va2_hi;

                            let (hs_lo, hs_hi) = self.0.widen_f64(hs2_m);
                            let (hd_lo, hd_hi) = self.0.widen_f64(hd2_m);
                            let (ms_lo, ms_hi) = self.0.widen_f64(ds_m);
                            let (md_lo, md_hi) = self.0.widen_f64(dd_m);
                            ref_powers_lo[4] += hs_lo;
                            ref_powers_hi[4] += hs_hi;
                            ref_powers_lo[5] += hd_lo;
                            ref_powers_hi[5] += hd_hi;
                            ref_powers_lo[6] += ms_lo;
                            ref_powers_hi[6] += ms_hi;
                            ref_powers_lo[7] += md_lo;
                            ref_powers_hi[7] += md_hi;
                        }

                        #[cfg(test)]
                        {
                            let mf_term = (frag_a + frag_b) * self.splat(0.5) * damage;
                            mean_fragility += if $masked { mf_term * $live } else { mf_term };
                        }

                        if HYBRID {
                            let sa = va.sqrt();
                            let sb = vb.sqrt();
                            let high_norm = self.rcp_nr1(ca + cb + c2, C2);
                            for (total, term) in forward
                                .iter_mut()
                                .zip(self.directed_terms(sa, sb, ca, cb, high_norm))
                            {
                                *total += if $masked { term * $live } else { term };
                            }
                            for (total, term) in reverse
                                .iter_mut()
                                .zip(self.directed_terms(sb, sa, cb, ca, high_norm))
                            {
                                *total += if $masked { term * $live } else { term };
                            }
                            let spatial = [(ia, ba, ra), (ib, bb, rb)];
                            for (side, (total, (interior, bk, rg))) in
                                orientation.iter_mut().zip(spatial).enumerate()
                            {
                                let activity =
                                    interior * self.rcp_nr1(interior + self.splat(0.05), 0.05);
                                let o_term =
                                    activity - self.splat(ALPHA) * bk - self.splat(BETA) * rg;
                                *total += if $masked { o_term * $live } else { o_term };
                                #[cfg(test)]
                                for (part, value) in
                                    orientation_parts[side].iter_mut().zip([activity, bk, rg])
                                {
                                    *part += if $masked { value * $live } else { value };
                                }
                                #[cfg(not(test))]
                                let _ = side;
                            }
                        }
                    }};
                }

                for x in (0..safe_end).step_by($W) {
                    let bx = if $W == 4 && (x & 4) != 0 {
                        block_mask_odd4
                    } else {
                        block_mask_even
                    };
                    eval_chunk!(x, bx, false, one);
                }

                for x in (safe_end..width).step_by($W) {
                    let bx = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| f32::from((x + i) % 8 == 7 && x + i + 1 < width)),
                    );
                    if width - x >= $W {
                        eval_chunk!(x, bx, false, one);
                    } else {
                        let live = $V::from_array_t(
                            self.0,
                            core::array::from_fn(|i| f32::from(x + i < width)),
                        );
                        eval_chunk!(x, bx, true, live);
                    }
                }

                const SYM_SLOTS: [usize; 13] = [0, 3, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
                for (slot, lanes) in SYM_SLOTS.into_iter().zip(totals) {
                    rows.features[slot] += f64::from(lanes.reduce_add());
                }
                const POW_SLOTS: [usize; 7] = [1, 2, 4, 5, 6, 8, 19];
                for (k, slot) in POW_SLOTS.into_iter().enumerate() {
                    rows.features[slot] += (powers_lo[k] + powers_hi[k]).reduce_add();
                }

                if REF_MODE {
                    const REF_MEAN_SLOTS: [usize; 7] = [
                        REF_START + 3,  // 27: ref_v1_det_mean
                        REF_START + 6,  // 30: ref_v1_art_mean
                        REF_START + 11, // 35: ref_v2_hf_loss
                        REF_START + 12, // 36: ref_v2_hf_gain
                        REF_START + 13, // 37: ref_v2_hf_mag_loss
                        REF_START + 16, // 40: ref_pjnd
                        REF_START + 17, // 41: ref_block_excess
                    ];
                    for (slot, lanes) in REF_MEAN_SLOTS.into_iter().zip(ref_means) {
                        rows.features[slot] += f64::from(lanes.reduce_add());
                    }
                    for k in 0..6 {
                        rows.ref_aux[k] += f64::from(ref_ws[k].reduce_add());
                    }
                    for k in 0..8 {
                        rows.ref_aux[6 + k] += (ref_powers_lo[k] + ref_powers_hi[k]).reduce_add();
                    }
                }

                if NEED_FRAG {
                    rows.grad_sum += f64::from(grad_acc.reduce_add());
                }
                #[cfg(test)]
                {
                    rows.mean_fragility += f64::from(mean_fragility.reduce_add());
                    for (parts, vectors) in rows.orientation_parts.iter_mut().zip(orientation_parts)
                    {
                        for (total, lanes) in parts.iter_mut().zip(vectors) {
                            *total += f64::from(lanes.reduce_add());
                        }
                    }
                }
                if HYBRID {
                    for (total, lanes) in rows.orientation.iter_mut().zip(orientation) {
                        *total += f64::from(lanes.reduce_add());
                    }
                    for (total, lanes) in rows.forward.iter_mut().zip(forward) {
                        *total += f64::from(lanes.reduce_add());
                    }
                    for (total, lanes) in rows.reverse.iter_mut().zip(reverse) {
                        *total += f64::from(lanes.reduce_add());
                    }
                }
            }
        }
    };
}

define_row_math!(RowMath4, 4, f32x4, f64x2, F32x4Convert, F64x2Backend);
#[cfg(target_arch = "x86_64")]
define_row_math!(RowMath8, 8, f32x8, f64x4, F32x8Convert, F64x4Backend);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
define_row_math!(RowMath16, 16, f32x16, f64x8, F32x16Convert, F64x8Backend);

// ---------------------------------------------------------------------------
// SIMD 2x2 downsampling per tier (100% IEEE bit-identical to scalar pairs)
// ---------------------------------------------------------------------------

#[inline(always)]
fn downsample_scalar_tail(a: &[f32], b: &[f32], out: &mut [f32], done_pairs: usize) {
    let (pairs_a, tail_a) = a.as_chunks::<2>();
    let (pairs_b, tail_b) = b.as_chunks::<2>();
    for i in done_pairs..pairs_a.len() {
        let [a0, a1] = pairs_a[i];
        let [b0, b1] = pairs_b[i];
        out[i] = ((a0 + a1) + (b0 + b1)) * 0.25;
    }
    if let ([la], [lb]) = (tail_a, tail_b) {
        out[out.len() - 1] = ((*la + *la) + (*lb + *lb)) * 0.25;
    }
}

#[cfg(target_arch = "aarch64")]
#[attune(wrap, import_intrinsics)]
fn downsample_neon_t(token: archmage::NeonToken, a: &[f32], b: &[f32], out: &mut [f32]) {
    let _ = token;
    let pairs = a.len() / 2;
    let chunks = pairs / 4;
    let q = vdupq_n_f32(0.25);
    for c in 0..chunks {
        let base_in = c * 8;
        let base_out = c * 4;
        let a0 = vld1q_f32(a[base_in..base_in + 4].try_into().unwrap());
        let a1 = vld1q_f32(a[base_in + 4..base_in + 8].try_into().unwrap());
        let b0 = vld1q_f32(b[base_in..base_in + 4].try_into().unwrap());
        let b1 = vld1q_f32(b[base_in + 4..base_in + 8].try_into().unwrap());
        let sa = vpaddq_f32(a0, a1);
        let sb = vpaddq_f32(b0, b1);
        let avg = vmulq_f32(vaddq_f32(sa, sb), q);
        vst1q_f32((&mut out[base_out..base_out + 4]).try_into().unwrap(), avg);
    }
    downsample_scalar_tail(a, b, out, chunks * 4);
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn downsample_v3_t(token: archmage::X64V3Token, a: &[f32], b: &[f32], out: &mut [f32]) {
    let _ = token;
    let pairs = a.len() / 2;
    let chunks = pairs / 8;
    let q = _mm256_set1_ps(0.25);
    for c in 0..chunks {
        let base_in = c * 16;
        let base_out = c * 8;
        let a0 = _mm256_loadu_ps(a[base_in..base_in + 8].try_into().unwrap());
        let a1 = _mm256_loadu_ps(a[base_in + 8..base_in + 16].try_into().unwrap());
        let b0 = _mm256_loadu_ps(b[base_in..base_in + 8].try_into().unwrap());
        let b1 = _mm256_loadu_ps(b[base_in + 8..base_in + 16].try_into().unwrap());
        let sa = _mm256_hadd_ps(a0, a1);
        let sb = _mm256_hadd_ps(b0, b1);
        let sum = _mm256_mul_ps(_mm256_add_ps(sa, sb), q);
        let ordered = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(sum)));
        _mm256_storeu_ps(
            (&mut out[base_out..base_out + 8]).try_into().unwrap(),
            ordered,
        );
    }
    downsample_scalar_tail(a, b, out, chunks * 8);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap, import_intrinsics)]
fn downsample_v4_t(token: archmage::X64V4Token, a: &[f32], b: &[f32], out: &mut [f32]) {
    let _ = token;
    let pairs = a.len() / 2;
    let chunks = pairs / 16;
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let q = _mm512_set1_ps(0.25);
    for c in 0..chunks {
        let base_in = c * 32;
        let base_out = c * 16;
        let a0 = _mm512_loadu_ps(a[base_in..base_in + 16].try_into().unwrap());
        let a1 = _mm512_loadu_ps(a[base_in + 16..base_in + 32].try_into().unwrap());
        let b0 = _mm512_loadu_ps(b[base_in..base_in + 16].try_into().unwrap());
        let b1 = _mm512_loadu_ps(b[base_in + 16..base_in + 32].try_into().unwrap());
        let sa = _mm512_add_ps(
            _mm512_permutex2var_ps(a0, even_idx, a1),
            _mm512_permutex2var_ps(a0, odd_idx, a1),
        );
        let sb = _mm512_add_ps(
            _mm512_permutex2var_ps(b0, even_idx, b1),
            _mm512_permutex2var_ps(b0, odd_idx, b1),
        );
        let avg = _mm512_mul_ps(_mm512_add_ps(sa, sb), q);
        _mm512_storeu_ps((&mut out[base_out..base_out + 16]).try_into().unwrap(), avg);
    }
    downsample_scalar_tail(a, b, out, chunks * 16);
}

// ---------------------------------------------------------------------------
// Per-tier proof-gated row boundaries (`RowKernels`)
// ---------------------------------------------------------------------------

pub(super) trait RowKernels: Copy + Send + Sync {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]);
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]);
    #[allow(clippy::too_many_arguments)]
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    );
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize);
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    );
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    );
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    );
}

// --- 4-lane tiers (`scalar`, `wasm128`, `neon`) ---

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn color_row4<const NITS500: bool>(token: Token, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
    RowMath4(token).color_math::<NITS500>(rgb, out);
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn horizontal_row4(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut Moments,
    padded: usize,
) {
    RowMath4(token).horizontal_math(a, b, center, out, padded);
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn horizontal_fast_row4(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut FastMoments,
    padded: usize,
) {
    RowMath4(token).horizontal_fast_math(a, b, center, out, padded);
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn vertical_and_terms_row4<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
    token: Token,
    taps: &[&Moments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath4(token)
        .vertical_and_terms_math::<HYBRID, REF_MODE, NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn vertical_and_terms_fast_row4<const NEED_FRAG: bool>(
    token: Token,
    taps: &[&FastMoments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath4(token).vertical_and_terms_fast_math::<NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
#[allow(clippy::too_many_arguments)]
fn downsample_haar_chroma_row4<const NEED_FRAG: bool, const LUMA_MASK: bool>(
    token: Token,
    ref_top: &[f32],
    ref_bot: &[f32],
    dst_top: &[f32],
    dst_bot: &[f32],
    ref_y_top: &[f32],
    ref_y_bot: &[f32],
    k_y: f32,
    out_ref: &mut [f32],
    out_dst: &mut [f32],
    totals: &mut stream::RowTotals,
) {
    RowMath4(token).downsample_haar_chroma_math::<NEED_FRAG, LUMA_MASK>(
        ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref, out_dst, totals,
    );
}

// --- 8-lane tier (`v3` AVX2) ---

#[attune(_v3_t)]
fn color_row8<const NITS500: bool>(token: Token, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
    RowMath8(token).color_math::<NITS500>(rgb, out);
}

#[attune(_v3_t)]
fn horizontal_row8(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut Moments,
    padded: usize,
) {
    RowMath8(token).horizontal_math(a, b, center, out, padded);
}

#[attune(_v3_t)]
fn horizontal_fast_row8(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut FastMoments,
    padded: usize,
) {
    RowMath8(token).horizontal_fast_math(a, b, center, out, padded);
}

#[attune(_v3_t)]
fn vertical_and_terms_row8<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
    token: Token,
    taps: &[&Moments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath8(token)
        .vertical_and_terms_math::<HYBRID, REF_MODE, NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_v3_t)]
fn vertical_and_terms_fast_row8<const NEED_FRAG: bool>(
    token: Token,
    taps: &[&FastMoments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath8(token).vertical_and_terms_fast_math::<NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_v3_t)]
#[allow(clippy::too_many_arguments)]
fn downsample_haar_chroma_row8<const NEED_FRAG: bool, const LUMA_MASK: bool>(
    token: Token,
    ref_top: &[f32],
    ref_bot: &[f32],
    dst_top: &[f32],
    dst_bot: &[f32],
    ref_y_top: &[f32],
    ref_y_bot: &[f32],
    k_y: f32,
    out_ref: &mut [f32],
    out_dst: &mut [f32],
    totals: &mut stream::RowTotals,
) {
    RowMath8(token).downsample_haar_chroma_math::<NEED_FRAG, LUMA_MASK>(
        ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref, out_dst, totals,
    );
}

// --- 16-lane tiers (`v4`, `v4x` AVX-512) ---

#[attune(_v4_t(cfg(avx512)))]
fn color_row16<const NITS500: bool>(token: Token, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
    RowMath16(token).color_math::<NITS500>(rgb, out);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[attune(wrap)]
fn color_row16_v4x_t<const NITS500: bool>(
    token: archmage::X64V4xToken,
    rgb: &[[u8; 3]],
    out: &mut [Vec<f32>],
) {
    color_row_v4x_fast::<NITS500>(token, rgb, out);
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn horizontal_row16(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut Moments,
    padded: usize,
) {
    RowMath16(token).horizontal_math(a, b, center, out, padded);
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn horizontal_fast_row16(
    token: Token,
    a: &[f32],
    b: &[f32],
    center: f32,
    out: &mut FastMoments,
    padded: usize,
) {
    RowMath16(token).horizontal_fast_math(a, b, center, out, padded);
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn vertical_and_terms_row16<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
    token: Token,
    taps: &[&Moments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath16(token)
        .vertical_and_terms_math::<HYBRID, REF_MODE, NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn vertical_and_terms_fast_row16<const NEED_FRAG: bool>(
    token: Token,
    taps: &[&FastMoments; TAPS],
    pixels: PixelStencil<'_>,
    channel: usize,
    totals: &mut stream::RowTotals,
) {
    RowMath16(token).vertical_and_terms_fast_math::<NEED_FRAG>(taps, pixels, channel, totals);
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn downsample_haar_chroma_row16<const NEED_FRAG: bool, const LUMA_MASK: bool>(
    token: Token,
    ref_top: &[f32],
    ref_bot: &[f32],
    dst_top: &[f32],
    dst_bot: &[f32],
    ref_y_top: &[f32],
    ref_y_bot: &[f32],
    k_y: f32,
    out_ref: &mut [f32],
    out_dst: &mut [f32],
    totals: &mut stream::RowTotals,
) {
    RowMath16(token).downsample_haar_chroma_math::<NEED_FRAG, LUMA_MASK>(
        ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref, out_dst, totals,
    );
}

impl RowKernels for RowMath4<ScalarToken> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row4_scalar_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_scalar_tail(a, b, out, 0);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row4_scalar_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row4_scalar_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row4_scalar_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row4_scalar_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row4_scalar_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

#[cfg(target_arch = "wasm32")]
impl RowKernels for RowMath4<archmage::Wasm128Token> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row4_wasm128_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_scalar_tail(a, b, out, 0);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row4_wasm128_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row4_wasm128_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row4_wasm128_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row4_wasm128_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row4_wasm128_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

#[cfg(target_arch = "aarch64")]
impl RowKernels for RowMath4<archmage::NeonToken> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row4_neon_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_neon_t(self.0, a, b, out);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row4_neon_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row4_neon_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row4_neon_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row4_neon_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row4_neon_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

#[cfg(target_arch = "x86_64")]
impl RowKernels for RowMath8<archmage::X64V3Token> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row8_v3_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_v3_t(self.0, a, b, out);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row8_v3_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row8_v3_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row8_v3_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row8_v3_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row8_v3_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl RowKernels for RowMath16<archmage::X64V4Token> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row16_v4_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_v4_t(self.0, a, b, out);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row16_v4_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row16_v4_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row16_v4_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row16_v4_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row16_v4_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl RowKernels for RowMath16<archmage::X64V4xToken> {
    fn color<const NITS500: bool>(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>]) {
        color_row16_v4x_t::<NITS500>(self.0, rgb, out);
    }
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
        downsample_v4_t(self.0.v4(), a, b, out);
    }
    fn downsample_haar_chroma_row<const NEED_FRAG: bool, const LUMA_MASK: bool>(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_dst: &mut [f32],
        totals: &mut stream::RowTotals,
    ) {
        downsample_haar_chroma_row16_v4x_t::<NEED_FRAG, LUMA_MASK>(
            self.0, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
            out_dst, totals,
        );
    }
    fn horizontal(self, a: &[f32], b: &[f32], center: f32, out: &mut Moments, padded: usize) {
        horizontal_row16_v4x_t(self.0, a, b, center, out, padded);
    }
    fn horizontal_fast(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut FastMoments,
        padded: usize,
    ) {
        horizontal_fast_row16_v4x_t(self.0, a, b, center, out, padded);
    }
    fn vertical_and_terms<const HYBRID: bool, const REF_MODE: bool, const NEED_FRAG: bool>(
        self,
        taps: &[&Moments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_row16_v4x_t::<HYBRID, REF_MODE, NEED_FRAG>(
            self.0, taps, pixels, channel, totals,
        );
    }
    fn vertical_and_terms_fast<const NEED_FRAG: bool>(
        self,
        taps: &[&FastMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        totals: &mut stream::RowTotals,
    ) {
        vertical_and_terms_fast_row16_v4x_t::<NEED_FRAG>(self.0, taps, pixels, channel, totals);
    }
}

// ---------------------------------------------------------------------------
// Top-level runtime dispatchers (`extract`, `extract_fx2`, `tier`)
// ---------------------------------------------------------------------------

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn scan(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    parallel: bool,
) -> [[Features; 3]; 5] {
    stream::extract(RowMath4(token), a, b, variant, parallel)
}

#[attune(_v3_t)]
fn scan(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    parallel: bool,
) -> [[Features; 3]; 5] {
    stream::extract(RowMath8(token), a, b, variant, parallel)
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn scan(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    parallel: bool,
) -> [[Features; 3]; 5] {
    stream::extract(RowMath16(token), a, b, variant, parallel)
}

pub(super) fn extract(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    parallel: bool,
) -> [[Features; 3]; 5] {
    attuned!(
        scan(a, b, variant, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn scan_fx2(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2(RowMath4(token), a, b, variant, target, parallel)
}

#[attune(_v3_t)]
fn scan_fx2(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2(RowMath8(token), a, b, variant, target, parallel)
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn scan_fx2(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2(RowMath16(token), a, b, variant, target, parallel)
}

pub(super) fn extract_fx2(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    variant: Variant,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    attuned!(
        scan_fx2(a, b, variant, target, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn scan_fx2_unified_ky(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2_unified_ky(RowMath4(token), a, b, target, k_y, parallel)
}

#[attune(_v3_t)]
fn scan_fx2_unified_ky(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2_unified_ky(RowMath8(token), a, b, target, k_y, parallel)
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn scan_fx2_unified_ky(
    token: Token,
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    stream::extract_fx2_unified_ky(RowMath16(token), a, b, target, k_y, parallel)
}

pub(super) fn extract_fx2_unified_ky(
    a: RgbRows<'_>,
    b: RgbRows<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> Fx2Extraction {
    attuned!(
        scan_fx2_unified_ky(a, b, target, k_y, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

// ---------------------------------------------------------------------------
// Warm reference pyramid + multi-bit-depth + BlockMap kernels (`WarmKernels`)
// ---------------------------------------------------------------------------

pub(super) trait WarmKernels: RowKernels {
    fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]);
    fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]);
    fn horizontal_ref_2m_row(
        self,
        a: &[f32],
        center: f32,
        out_m0: &mut [f32],
        out_m2: &mut [f32],
        padded: usize,
    );
    fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize);
    #[allow(clippy::too_many_arguments)]
    fn vertical_ref_precompute_row(
        self,
        taps_m0: &[&[f32]; TAPS],
        taps_m2: &[&[f32]; TAPS],
        ref_center: &[f32],
        ref_after: &[f32],
        width: usize,
        padded: usize,
        channel: usize,
        out_mean_a: &mut [f32],
        out_sa: &mut [f32],
    ) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn downsample_haar_ref_precompute_row(
        self,
        ref_top: &[f32],
        ref_bot: &[f32],
        ref_y_top: &[f32],
        ref_y_bot: &[f32],
        k_y: f32,
        out_ref: &mut [f32],
        out_ha: &mut [f32],
        out_va: &mut [f32],
        out_da: &mut [f32],
        out_ymask: &mut [f32],
        write_ymask: bool,
    ) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn downsample_haar_warm_row<const EMIT_MAP: bool>(
        self,
        ha_ref: &[f32],
        va_ref: &[f32],
        da_ref: &[f32],
        ymask_ref: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        out_dst: &mut [f32],
        channel: usize,
        y_cell: usize,
        totals: &mut stream::RowTotals,
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    );
    #[allow(clippy::too_many_arguments)]
    fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
        self,
        taps_bc: &[&[f32]; TAPS],
        mean_a_row: &[f32],
        sa_row: &[f32],
        pixels: PixelStencil<'_>,
        channel: usize,
        scale: usize,
        totals: &mut stream::RowTotals,
        map_blocks: &mut [[f32; 4]],
        blocks_w: usize,
    );
}

macro_rules! impl_warm_tier {
    ($attr:meta, $sfx:ident, $math:ident, $(($tok_ty:ty, $fn_sfx:ident)),+) => {
        #[$attr]
        fn color_u16_row<const NITS500: bool>(
            token: Token,
            rgb: &[[u16; 3]],
            out: &mut [Vec<f32>],
        ) {
            $math(token).color_u16_math::<NITS500>(rgb, out);
        }
        #[$attr]
        fn color_lf32_row<const NITS500: bool>(
            token: Token,
            rgb: &[[f32; 3]],
            out: &mut [Vec<f32>],
        ) {
            $math(token).color_linear_f32_math::<NITS500>(rgb, out);
        }
        #[$attr]
        fn horiz_ref2_row(
            token: Token,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            $math(token).horizontal_ref_2m_math(a, center, out_m0, out_m2, padded);
        }
        #[$attr]
        fn horiz_dist1_row(
            token: Token,
            b: &[f32],
            center: f32,
            out_m1: &mut [f32],
            padded: usize,
        ) {
            $math(token).horizontal_dist_1m_math(b, center, out_m1, padded);
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn vert_ref_pre_row(
            token: Token,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            $math(token).vertical_ref_precompute_math(
                taps_m0, taps_m2, ref_center, ref_after, width, padded, channel, out_mean_a, out_sa,
            )
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn ds_haar_ref_pre_row(
            token: Token,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            $math(token).downsample_haar_ref_precompute_math(
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn ds_haar_warm_row<const EMIT_MAP: bool>(
            token: Token,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            $math(token).downsample_haar_warm_math::<EMIT_MAP>(
                ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel, y_cell,
                totals, map_blocks, blocks_w,
            );
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn vert_warm_row<const EMIT_MAP: bool>(
            token: Token,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            $math(token).vertical_and_terms_warm_math::<EMIT_MAP>(
                taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks, blocks_w,
            );
        }
    };
}

mod warm4 {
    use super::*;
    impl_warm_tier!(
        attune(_scalar_t, _wasm128_t, _neon_t),
        w4,
        RowMath4,
        (ScalarToken, _scalar_t)
    );

    impl WarmKernels for RowMath4<ScalarToken> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_scalar_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_scalar_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_scalar_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_scalar_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_scalar_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_scalar_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_scalar_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_scalar_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }

    #[cfg(target_arch = "wasm32")]
    impl WarmKernels for RowMath4<archmage::Wasm128Token> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_wasm128_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_wasm128_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_wasm128_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_wasm128_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_wasm128_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_wasm128_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_wasm128_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_wasm128_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    impl WarmKernels for RowMath4<archmage::NeonToken> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_neon_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_neon_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_neon_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_neon_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_neon_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_neon_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_neon_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_neon_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod warm8 {
    use super::*;
    impl_warm_tier!(attune(_v3_t), w8, RowMath8, (archmage::X64V3Token, _v3_t));

    impl WarmKernels for RowMath8<archmage::X64V3Token> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_v3_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_v3_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_v3_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_v3_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_v3_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_v3_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_v3_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_v3_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod warm16 {
    use super::*;
    impl_warm_tier!(
        attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512))),
        w16,
        RowMath16,
        (archmage::X64V4Token, _v4_t)
    );

    impl WarmKernels for RowMath16<archmage::X64V4Token> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_v4_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_v4_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_v4_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_v4_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_v4_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_v4_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_v4_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_v4_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }

    impl WarmKernels for RowMath16<archmage::X64V4xToken> {
        fn color_u16<const NITS500: bool>(self, rgb: &[[u16; 3]], out: &mut [Vec<f32>]) {
            color_u16_row_v4x_t::<NITS500>(self.0, rgb, out);
        }
        fn color_linear_f32<const NITS500: bool>(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>]) {
            color_lf32_row_v4x_t::<NITS500>(self.0, rgb, out);
        }
        fn horizontal_ref_2m_row(
            self,
            a: &[f32],
            center: f32,
            out_m0: &mut [f32],
            out_m2: &mut [f32],
            padded: usize,
        ) {
            horiz_ref2_row_v4x_t(self.0, a, center, out_m0, out_m2, padded);
        }
        fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
            horiz_dist1_row_v4x_t(self.0, b, center, out_m1, padded);
        }
        fn vertical_ref_precompute_row(
            self,
            taps_m0: &[&[f32]; TAPS],
            taps_m2: &[&[f32]; TAPS],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa: &mut [f32],
        ) -> f64 {
            vert_ref_pre_row_v4x_t(
                self.0, taps_m0, taps_m2, ref_center, ref_after, width, padded, channel,
                out_mean_a, out_sa,
            )
        }
        fn downsample_haar_ref_precompute_row(
            self,
            ref_top: &[f32],
            ref_bot: &[f32],
            ref_y_top: &[f32],
            ref_y_bot: &[f32],
            k_y: f32,
            out_ref: &mut [f32],
            out_ha: &mut [f32],
            out_va: &mut [f32],
            out_da: &mut [f32],
            out_ymask: &mut [f32],
            write_ymask: bool,
        ) -> f64 {
            ds_haar_ref_pre_row_v4x_t(
                self.0,
                ref_top,
                ref_bot,
                ref_y_top,
                ref_y_bot,
                k_y,
                out_ref,
                out_ha,
                out_va,
                out_da,
                out_ymask,
                write_ymask,
            )
        }
        fn downsample_haar_warm_row<const EMIT_MAP: bool>(
            self,
            ha_ref: &[f32],
            va_ref: &[f32],
            da_ref: &[f32],
            ymask_ref: &[f32],
            dst_top: &[f32],
            dst_bot: &[f32],
            out_dst: &mut [f32],
            channel: usize,
            y_cell: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            ds_haar_warm_row_v4x_t::<EMIT_MAP>(
                self.0, ha_ref, va_ref, da_ref, ymask_ref, dst_top, dst_bot, out_dst, channel,
                y_cell, totals, map_blocks, blocks_w,
            );
        }
        fn vertical_and_terms_warm_row<const EMIT_MAP: bool>(
            self,
            taps_bc: &[&[f32]; TAPS],
            mean_a_row: &[f32],
            sa_row: &[f32],
            pixels: PixelStencil<'_>,
            channel: usize,
            scale: usize,
            totals: &mut stream::RowTotals,
            map_blocks: &mut [[f32; 4]],
            blocks_w: usize,
        ) {
            vert_warm_row_v4x_t::<EMIT_MAP>(
                self.0, taps_bc, mean_a_row, sa_row, pixels, channel, scale, totals, map_blocks,
                blocks_w,
            );
        }
    }
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn run_warm_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmFastRef {
    match target {
        IntensityTarget::Nits255 => {
            super::warm::prepare_warm_impl::<_, false>(RowMath4(token), a, target, k_y, parallel)
        }
        IntensityTarget::Nits500 => {
            super::warm::prepare_warm_impl::<_, true>(RowMath4(token), a, target, k_y, parallel)
        }
    }
}

#[attune(_v3_t)]
fn run_warm_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmFastRef {
    match target {
        IntensityTarget::Nits255 => {
            super::warm::prepare_warm_impl::<_, false>(RowMath8(token), a, target, k_y, parallel)
        }
        IntensityTarget::Nits500 => {
            super::warm::prepare_warm_impl::<_, true>(RowMath8(token), a, target, k_y, parallel)
        }
    }
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn run_warm_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmFastRef {
    match target {
        IntensityTarget::Nits255 => {
            super::warm::prepare_warm_impl::<_, false>(RowMath16(token), a, target, k_y, parallel)
        }
        IntensityTarget::Nits500 => {
            super::warm::prepare_warm_impl::<_, true>(RowMath16(token), a, target, k_y, parallel)
        }
    }
}

pub(super) fn warm_prepare(
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmFastRef {
    attuned!(
        run_warm_prepare(a, target, k_y, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn run_warm_extract<const EMIT_MAP: bool>(
    token: Token,
    warm: &super::WarmFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> (Fx2Extraction, Option<super::BlockMap>) {
    match warm.target() {
        IntensityTarget::Nits255 => {
            super::warm::extract_warm_impl::<_, false, EMIT_MAP>(RowMath4(token), warm, b, parallel)
        }
        IntensityTarget::Nits500 => {
            super::warm::extract_warm_impl::<_, true, EMIT_MAP>(RowMath4(token), warm, b, parallel)
        }
    }
}

#[attune(_v3_t)]
fn run_warm_extract<const EMIT_MAP: bool>(
    token: Token,
    warm: &super::WarmFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> (Fx2Extraction, Option<super::BlockMap>) {
    match warm.target() {
        IntensityTarget::Nits255 => {
            super::warm::extract_warm_impl::<_, false, EMIT_MAP>(RowMath8(token), warm, b, parallel)
        }
        IntensityTarget::Nits500 => {
            super::warm::extract_warm_impl::<_, true, EMIT_MAP>(RowMath8(token), warm, b, parallel)
        }
    }
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn run_warm_extract<const EMIT_MAP: bool>(
    token: Token,
    warm: &super::WarmFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> (Fx2Extraction, Option<super::BlockMap>) {
    match warm.target() {
        IntensityTarget::Nits255 => super::warm::extract_warm_impl::<_, false, EMIT_MAP>(
            RowMath16(token),
            warm,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => {
            super::warm::extract_warm_impl::<_, true, EMIT_MAP>(RowMath16(token), warm, b, parallel)
        }
    }
}

pub(super) fn warm_extract<const EMIT_MAP: bool>(
    warm: &super::WarmFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> (Fx2Extraction, Option<super::BlockMap>) {
    attuned!(
        run_warm_extract::<EMIT_MAP>(warm, b, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_*_t, +v4(cfg(avx512)), +v4x(cfg(avx512)))]
fn tier_name(token: Token) -> &'static str {
    core::any::type_name_of_val(&token)
}

pub(super) fn tier() -> &'static str {
    attuned!(
        tier_name(),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
    .rsplit("::")
    .next()
    .unwrap()
}

// ---------------------------------------------------------------------------
// `UltraKernels` (`U1..U4` + `WarmUltraFastRef`, `0` `sqrt`, `2`-moment `[ac, bc]`)
// ---------------------------------------------------------------------------

pub(super) trait UltraKernels: WarmKernels {
    fn horizontal_ultra(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut UltraMoments,
        padded: usize,
    );
    fn vertical_and_terms_ultra<const NEED_FRAG: bool>(
        self,
        taps: &[&UltraMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        rows: &mut stream::RowTotals,
    );
    fn vertical_and_terms_moments2_sym<const NEED_FRAG: bool>(
        self,
        taps: &[&UltraMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        rows: &mut stream::RowTotals,
    );
    #[allow(clippy::too_many_arguments)]
    fn downsample_haar_chroma_sym_row<const NEED_FRAG: bool>(
        self,
        a_top: &[f32],
        a_bot: &[f32],
        b_top: &[f32],
        b_bot: &[f32],
        a_y_top: &[f32],
        a_y_bot: &[f32],
        b_y_top: &[f32],
        b_y_bot: &[f32],
        k_y: f32,
        out_a: &mut [f32],
        out_b: &mut [f32],
        rows: &mut stream::RowTotals,
    );
    fn s3_chroma_dc_row<const NEED_FRAG: bool>(
        self,
        pixels: PixelStencil<'_>,
        channel: usize,
        rows: &mut stream::RowTotals,
    );
    #[allow(clippy::too_many_arguments)]
    fn vertical_ultra_ref_precompute_row(
        self,
        taps_m0: &[&[f32]; TAPS],
        ref_before: &[f32],
        ref_center: &[f32],
        ref_after: &[f32],
        width: usize,
        padded: usize,
        channel: usize,
        out_mean_a: &mut [f32],
        out_sa_proxy: &mut [f32],
    ) -> f64;
}

macro_rules! impl_ultra_fns {
    ($attr:meta, $math:ident) => {
        #[$attr]
        fn horiz_ultra_row(
            token: Token,
            a: &[f32],
            b: &[f32],
            center: f32,
            out: &mut UltraMoments,
            padded: usize,
        ) {
            $math(token).horizontal_ultra_math(a, b, center, out, padded);
        }
        #[$attr]
        fn vert_ultra_row<const NEED_FRAG: bool>(
            token: Token,
            taps: &[&UltraMoments; TAPS],
            pixels: PixelStencil<'_>,
            channel: usize,
            rows: &mut stream::RowTotals,
        ) {
            $math(token).vertical_and_terms_ultra_math::<NEED_FRAG>(taps, pixels, channel, rows);
        }
        #[$attr]
        fn vert_moments2_sym_row<const NEED_FRAG: bool>(
            token: Token,
            taps: &[&UltraMoments; TAPS],
            pixels: PixelStencil<'_>,
            channel: usize,
            rows: &mut stream::RowTotals,
        ) {
            $math(token)
                .vertical_and_terms_moments2_sym_math::<NEED_FRAG>(taps, pixels, channel, rows);
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn ds_haar_sym_row<const NEED_FRAG: bool>(
            token: Token,
            a_top: &[f32],
            a_bot: &[f32],
            b_top: &[f32],
            b_bot: &[f32],
            a_y_top: &[f32],
            a_y_bot: &[f32],
            b_y_top: &[f32],
            b_y_bot: &[f32],
            k_y: f32,
            out_a: &mut [f32],
            out_b: &mut [f32],
            rows: &mut stream::RowTotals,
        ) {
            $math(token).downsample_haar_chroma_sym_math::<NEED_FRAG>(
                a_top, a_bot, b_top, b_bot, a_y_top, a_y_bot, b_y_top, b_y_bot, k_y, out_a, out_b,
                rows,
            );
        }
        #[$attr]
        fn s3_dc_row<const NEED_FRAG: bool>(
            token: Token,
            pixels: PixelStencil<'_>,
            channel: usize,
            rows: &mut stream::RowTotals,
        ) {
            $math(token).s3_chroma_dc_math::<NEED_FRAG>(pixels, channel, rows);
        }
        #[$attr]
        #[allow(clippy::too_many_arguments)]
        fn vert_ultra_ref_pre_row(
            token: Token,
            taps_m0: &[&[f32]; TAPS],
            ref_before: &[f32],
            ref_center: &[f32],
            ref_after: &[f32],
            width: usize,
            padded: usize,
            channel: usize,
            out_mean_a: &mut [f32],
            out_sa_proxy: &mut [f32],
        ) -> f64 {
            $math(token).vertical_ultra_ref_precompute_math(
                taps_m0,
                ref_before,
                ref_center,
                ref_after,
                width,
                padded,
                channel,
                out_mean_a,
                out_sa_proxy,
            )
        }
    };
}

macro_rules! impl_ultra_trait {
    ($math:ident, $tok:ty, $h:ident, $v:ident, $vs:ident, $dsh:ident, $dc:ident, $pre:ident) => {
        impl UltraKernels for $math<$tok> {
            fn horizontal_ultra(
                self,
                a: &[f32],
                b: &[f32],
                center: f32,
                out: &mut UltraMoments,
                padded: usize,
            ) {
                $h(self.0, a, b, center, out, padded);
            }
            fn vertical_and_terms_ultra<const NEED_FRAG: bool>(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                $v::<NEED_FRAG>(self.0, taps, pixels, channel, rows);
            }
            fn vertical_and_terms_moments2_sym<const NEED_FRAG: bool>(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                $vs::<NEED_FRAG>(self.0, taps, pixels, channel, rows);
            }
            fn downsample_haar_chroma_sym_row<const NEED_FRAG: bool>(
                self,
                a_top: &[f32],
                a_bot: &[f32],
                b_top: &[f32],
                b_bot: &[f32],
                a_y_top: &[f32],
                a_y_bot: &[f32],
                b_y_top: &[f32],
                b_y_bot: &[f32],
                k_y: f32,
                out_a: &mut [f32],
                out_b: &mut [f32],
                rows: &mut stream::RowTotals,
            ) {
                $dsh::<NEED_FRAG>(
                    self.0, a_top, a_bot, b_top, b_bot, a_y_top, a_y_bot, b_y_top, b_y_bot, k_y,
                    out_a, out_b, rows,
                );
            }
            fn s3_chroma_dc_row<const NEED_FRAG: bool>(
                self,
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut stream::RowTotals,
            ) {
                $dc::<NEED_FRAG>(self.0, pixels, channel, rows);
            }
            fn vertical_ultra_ref_precompute_row(
                self,
                taps_m0: &[&[f32]; TAPS],
                ref_before: &[f32],
                ref_center: &[f32],
                ref_after: &[f32],
                width: usize,
                padded: usize,
                channel: usize,
                out_mean_a: &mut [f32],
                out_sa_proxy: &mut [f32],
            ) -> f64 {
                $pre(
                    self.0,
                    taps_m0,
                    ref_before,
                    ref_center,
                    ref_after,
                    width,
                    padded,
                    channel,
                    out_mean_a,
                    out_sa_proxy,
                )
            }
        }
    };
}

mod ultra4 {
    use super::*;
    impl_ultra_fns!(attune(_scalar_t, _wasm128_t, _neon_t), RowMath4);
    impl_ultra_trait!(
        RowMath4,
        ScalarToken,
        horiz_ultra_row_scalar_t,
        vert_ultra_row_scalar_t,
        vert_moments2_sym_row_scalar_t,
        ds_haar_sym_row_scalar_t,
        s3_dc_row_scalar_t,
        vert_ultra_ref_pre_row_scalar_t
    );
    #[cfg(target_arch = "wasm32")]
    impl_ultra_trait!(
        RowMath4,
        archmage::Wasm128Token,
        horiz_ultra_row_wasm128_t,
        vert_ultra_row_wasm128_t,
        vert_moments2_sym_row_wasm128_t,
        ds_haar_sym_row_wasm128_t,
        s3_dc_row_wasm128_t,
        vert_ultra_ref_pre_row_wasm128_t
    );
    #[cfg(target_arch = "aarch64")]
    impl_ultra_trait!(
        RowMath4,
        archmage::NeonToken,
        horiz_ultra_row_neon_t,
        vert_ultra_row_neon_t,
        vert_moments2_sym_row_neon_t,
        ds_haar_sym_row_neon_t,
        s3_dc_row_neon_t,
        vert_ultra_ref_pre_row_neon_t
    );
}

#[cfg(target_arch = "x86_64")]
mod ultra8 {
    use super::*;
    impl_ultra_fns!(attune(_v3_t), RowMath8);
    impl_ultra_trait!(
        RowMath8,
        archmage::X64V3Token,
        horiz_ultra_row_v3_t,
        vert_ultra_row_v3_t,
        vert_moments2_sym_row_v3_t,
        ds_haar_sym_row_v3_t,
        s3_dc_row_v3_t,
        vert_ultra_ref_pre_row_v3_t
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod ultra16 {
    use super::*;
    impl_ultra_fns!(attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512))), RowMath16);
    impl_ultra_trait!(
        RowMath16,
        archmage::X64V4Token,
        horiz_ultra_row_v4_t,
        vert_ultra_row_v4_t,
        vert_moments2_sym_row_v4_t,
        ds_haar_sym_row_v4_t,
        s3_dc_row_v4_t,
        vert_ultra_ref_pre_row_v4_t
    );
    impl_ultra_trait!(
        RowMath16,
        archmage::X64V4xToken,
        horiz_ultra_row_v4x_t,
        vert_ultra_row_v4x_t,
        vert_moments2_sym_row_v4x_t,
        ds_haar_sym_row_v4x_t,
        s3_dc_row_v4x_t,
        vert_ultra_ref_pre_row_v4x_t
    );
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn run_moments2_extract_input(
    token: Token,
    a: super::PixelInput<'_>,
    b: super::PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::extract_moments2_sym_input::<_, false, true>(
            RowMath4(token),
            a,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::extract_moments2_sym_input::<_, true, true>(
            RowMath4(token),
            a,
            b,
            parallel,
        ),
    }
}

#[attune(_v3_t)]
fn run_moments2_extract_input(
    token: Token,
    a: super::PixelInput<'_>,
    b: super::PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::extract_moments2_sym_input::<_, false, true>(
            RowMath8(token),
            a,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::extract_moments2_sym_input::<_, true, true>(
            RowMath8(token),
            a,
            b,
            parallel,
        ),
    }
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn run_moments2_extract_input(
    token: Token,
    a: super::PixelInput<'_>,
    b: super::PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::extract_moments2_sym_input::<_, false, true>(
            RowMath16(token),
            a,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::extract_moments2_sym_input::<_, true, true>(
            RowMath16(token),
            a,
            b,
            parallel,
        ),
    }
}

pub(super) fn moments2_extract_input(
    a: super::PixelInput<'_>,
    b: super::PixelInput<'_>,
    target: IntensityTarget,
    parallel: bool,
) -> Fx2Extraction {
    attuned!(
        run_moments2_extract_input(a, b, target, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn run_warm_ultra_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmUltraFastRef {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::prepare_warm_ultra_impl::<_, false>(
            RowMath4(token),
            a,
            target,
            k_y,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::prepare_warm_ultra_impl::<_, true>(
            RowMath4(token),
            a,
            target,
            k_y,
            parallel,
        ),
    }
}

#[attune(_v3_t)]
fn run_warm_ultra_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmUltraFastRef {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::prepare_warm_ultra_impl::<_, false>(
            RowMath8(token),
            a,
            target,
            k_y,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::prepare_warm_ultra_impl::<_, true>(
            RowMath8(token),
            a,
            target,
            k_y,
            parallel,
        ),
    }
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn run_warm_ultra_prepare(
    token: Token,
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmUltraFastRef {
    match target {
        IntensityTarget::Nits255 => super::ultrafast::prepare_warm_ultra_impl::<_, false>(
            RowMath16(token),
            a,
            target,
            k_y,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::prepare_warm_ultra_impl::<_, true>(
            RowMath16(token),
            a,
            target,
            k_y,
            parallel,
        ),
    }
}

pub(super) fn warm_ultra_prepare(
    a: super::PixelInput<'_>,
    target: IntensityTarget,
    k_y: f32,
    parallel: bool,
) -> super::WarmUltraFastRef {
    attuned!(
        run_warm_ultra_prepare(a, target, k_y, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

#[attune(_scalar_t, _wasm128_t, _neon_t)]
fn run_warm_ultra_extract(
    token: Token,
    warm: &super::WarmUltraFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    match warm.target() {
        IntensityTarget::Nits255 => super::ultrafast::extract_warm_ultra_impl::<_, false>(
            RowMath4(token),
            warm,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => {
            super::ultrafast::extract_warm_ultra_impl::<_, true>(RowMath4(token), warm, b, parallel)
        }
    }
}

#[attune(_v3_t)]
fn run_warm_ultra_extract(
    token: Token,
    warm: &super::WarmUltraFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    match warm.target() {
        IntensityTarget::Nits255 => super::ultrafast::extract_warm_ultra_impl::<_, false>(
            RowMath8(token),
            warm,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => {
            super::ultrafast::extract_warm_ultra_impl::<_, true>(RowMath8(token), warm, b, parallel)
        }
    }
}

#[attune(_v4_t(cfg(avx512)), _v4x_t(cfg(avx512)))]
fn run_warm_ultra_extract(
    token: Token,
    warm: &super::WarmUltraFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    match warm.target() {
        IntensityTarget::Nits255 => super::ultrafast::extract_warm_ultra_impl::<_, false>(
            RowMath16(token),
            warm,
            b,
            parallel,
        ),
        IntensityTarget::Nits500 => super::ultrafast::extract_warm_ultra_impl::<_, true>(
            RowMath16(token),
            warm,
            b,
            parallel,
        ),
    }
}

pub(super) fn warm_ultra_extract(
    warm: &super::WarmUltraFastRef,
    b: super::PixelInput<'_>,
    parallel: bool,
) -> Fx2Extraction {
    attuned!(
        run_warm_ultra_extract(warm, b, parallel),
        [
            _v4x(cfg(avx512)),
            _v4(cfg(avx512)),
            _v3,
            _neon,
            _wasm128,
            _scalar
        ]
    )
}

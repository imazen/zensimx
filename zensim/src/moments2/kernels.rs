//! SIMD row kernels (`v4x`/`v4` AVX-512, `v3` AVX2, `neon` ARM64, `wasm128`, `scalar`)
//! for `ZensimProfile::B` (`RefMoments2` / `UltraFastRefUnifiedS4`, 288 features).

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
use archmage::NeonToken;
#[cfg(target_arch = "wasm32")]
use archmage::Wasm128Token;
#[cfg(target_arch = "x86_64")]
use archmage::X64V3Token;
use archmage::{ScalarToken, arcane};
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use archmage::{X64V4Token, X64V4xToken};
use magetypes::simd::{
    backends::{F32x4Backend, F32x4Convert, I32x4Backend},
    generic::f32x4,
};
#[cfg(target_arch = "x86_64")]
use magetypes::simd::{
    backends::{F32x8Backend, F32x8Convert, I32x8Backend},
    generic::f32x8,
};
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
use magetypes::simd::{
    backends::{F32x16Backend, F32x16Convert, I32x16Backend},
    generic::f32x16,
};

use super::{
    C_FRAG, DEFAULT_HAAR_LUMA_MASK_K, HaarMapWeights, MAX_LANES, MOMENTS_ULTRA, MapRowWeights,
    MomentMapWeights, PANEL, PANEL_RAW, PixelStencil, RADIUS, RowTotals, TAPS, UltraMoments,
};

const K_M00: f32 = 0.30;
const K_M02: f32 = 0.078;
const K_M01: f32 = 1.0 - K_M02 - K_M00;
const K_M10: f32 = 0.23;
const K_M12: f32 = 0.078;
const K_M11: f32 = 1.0 - K_M12 - K_M10;
const K_M20: f32 = 0.243_422_69;
const K_M21: f32 = 0.204_767_45;
const K_M22: f32 = 1.0 - K_M20 - K_M21;
const K_B0: f32 = 0.003_793_073_4;
const CBRT_BIAS: f32 = 0.155_954_2;
const CBRT_NEWTON_MAGIC: i32 = 0x54a2_fa8c;

pub(super) const OFFSETS: [f32; 3] = [0.42, 0.45, 0.55];
const C2: f32 = 0.000_9;
const MEAN: f32 = 1.0 / (TAPS * TAPS) as f32;

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[inline(always)]
fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| core::array::from_fn(|i| linear_srgb::default::srgb_u8_to_linear(i as u8)))
}

#[inline(always)]
pub(super) fn srgb_u8_to_linear(v: u8) -> f32 {
    linear_srgb::default::srgb_u8_to_linear(v)
}

// ---------------------------------------------------------------------------
// Adjacent pair sum/difference (`2x2` box downsample & Walsh-Hadamard / Haar)
// ---------------------------------------------------------------------------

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
#[arcane(import_intrinsics)]
fn pair_sum_diff_neon(
    token: NeonToken,
    src: &[f32],
    base: usize,
) -> (f32x4<NeonToken>, f32x4<NeonToken>) {
    let v0 = vld1q_f32(src[base..base + 4].try_into().unwrap());
    let v1 = vld1q_f32(src[base + 4..base + 8].try_into().unwrap());
    let even = f32x4::from_raw_t(token, vuzp1q_f32(v0, v1));
    let odd = f32x4::from_raw_t(token, vuzp2q_f32(v0, v1));
    (even + odd, even - odd)
}

#[cfg(target_arch = "aarch64")]
impl PairSumDiff<f32x4<NeonToken>> for NeonToken {
    #[inline(always)]
    fn load_pair_sum_diff(self, src: &[f32], base: usize) -> (f32x4<NeonToken>, f32x4<NeonToken>) {
        pair_sum_diff_neon(self, src, base)
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn pair_sum_diff_v3(
    token: X64V3Token,
    src: &[f32],
    base: usize,
) -> (f32x8<X64V3Token>, f32x8<X64V3Token>) {
    let v0 = _mm256_loadu_ps(src[base..base + 8].try_into().unwrap());
    let v1 = _mm256_loadu_ps(src[base + 8..base + 16].try_into().unwrap());
    let u0 = _mm256_permute2f128_ps::<0x20>(v0, v1);
    let u1 = _mm256_permute2f128_ps::<0x31>(v0, v1);
    let even = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0x88>(u0, u1));
    let odd = f32x8::from_raw_t(token, _mm256_shuffle_ps::<0xDD>(u0, u1));
    (even + odd, even - odd)
}

#[cfg(target_arch = "x86_64")]
impl PairSumDiff<f32x8<X64V3Token>> for X64V3Token {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x8<X64V3Token>, f32x8<X64V3Token>) {
        pair_sum_diff_v3(self, src, base)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane(import_intrinsics)]
fn pair_sum_diff_v4(
    token: X64V4Token,
    src: &[f32],
    base: usize,
) -> (f32x16<X64V4Token>, f32x16<X64V4Token>) {
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
    let v1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
    let even = f32x16::<X64V4Token>::from_raw_t(token, _mm512_permutex2var_ps(v0, even_idx, v1));
    let odd = f32x16::<X64V4Token>::from_raw_t(token, _mm512_permutex2var_ps(v0, odd_idx, v1));
    (even + odd, even - odd)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl PairSumDiff<f32x16<X64V4Token>> for X64V4Token {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x16<X64V4Token>, f32x16<X64V4Token>) {
        pair_sum_diff_v4(self, src, base)
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane(import_intrinsics)]
fn pair_sum_diff_v4x(
    token: X64V4xToken,
    src: &[f32],
    base: usize,
) -> (f32x16<X64V4xToken>, f32x16<X64V4xToken>) {
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
    let v1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
    let even = f32x16::<X64V4xToken>::from_raw_t(token, _mm512_permutex2var_ps(v0, even_idx, v1));
    let odd = f32x16::<X64V4xToken>::from_raw_t(token, _mm512_permutex2var_ps(v0, odd_idx, v1));
    (even + odd, even - odd)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl PairSumDiff<f32x16<X64V4xToken>> for X64V4xToken {
    #[inline(always)]
    fn load_pair_sum_diff(
        self,
        src: &[f32],
        base: usize,
    ) -> (f32x16<X64V4xToken>, f32x16<X64V4xToken>) {
        pair_sum_diff_v4x(self, src, base)
    }
}

// ---------------------------------------------------------------------------
// Fast AVX-512 VBMI (`v4x`) 64-pixel RGB8 -> linear LUT byte-plane helpers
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
#[archmage::rite(v4x, import_intrinsics)]
fn srgb_lut_byte_planes_v4x() -> [[core::arch::x86_64::__m512i; 4]; 4] {
    let lut = srgb_lut();
    core::array::from_fn(|k| {
        let plane: [u8; 256] = core::array::from_fn(|i| lut[i].to_bits().to_le_bytes()[k]);
        core::array::from_fn(|q| {
            let b: &[u8; 64] = plane[64 * q..64 * q + 64].try_into().unwrap();
            _mm512_loadu_si512(b)
        })
    })
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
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
#[archmage::rite(v4x, import_intrinsics)]
fn srgb_lut_regs_v4x() -> [core::arch::x86_64::__m512; 16] {
    let lut = srgb_lut();
    core::array::from_fn(|k| _mm512_loadu_ps(lut[k * 16..k * 16 + 16].try_into().unwrap()))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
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
#[archmage::rite(v4x, import_intrinsics)]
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
#[arcane(import_intrinsics)]
fn color_row_v4x_fast(token: X64V4xToken, rgb: &[[u8; 3]], out: &mut [Vec<f32>; 3]) {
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
            math.opsin_store(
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
        math.opsin_store(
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
        math.opsin_store(r, g, b, out, tail + RADIUS);
    }
}

// ---------------------------------------------------------------------------
// Native-width SIMD row kernel generator (`W = 4`, `8`, `16`)
// ---------------------------------------------------------------------------

macro_rules! define_row_math {
    ($struct_name:ident, $W:literal, $V:ident, $f32_trait:ident, $conv_trait:ident, $i32_trait:ident) => {
        #[derive(Clone, Copy)]
        pub(super) struct $struct_name<T>(pub(super) T);

        impl<T: $f32_trait + $conv_trait + $i32_trait + PairSumDiff<$V<T>>> $struct_name<T> {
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
            pub(super) fn opsin_store(
                self,
                r: $V<T>,
                g: $V<T>,
                b: $V<T>,
                out: &mut [Vec<f32>; 3],
                dst_idx: usize,
            ) {
                let zero = self.splat(0.0);
                let mix = |m0, m1, m2| {
                    self.fma(
                        self.splat(m0),
                        r,
                        self.fma(
                            self.splat(m1),
                            g,
                            self.fma(self.splat(m2), b, self.splat(K_B0)),
                        ),
                    )
                    .max(zero)
                };
                let c0 = self.cube_root_and_add(mix(K_M00, K_M01, K_M02), -CBRT_BIAS);
                let c1 = self.cube_root_and_add(mix(K_M10, K_M11, K_M12), -CBRT_BIAS);
                let c2 = self.cube_root_and_add(mix(K_M20, K_M21, K_M22), -CBRT_BIAS);
                let black = (r + g + b).simd_eq(zero)
                    & r.simd_eq(zero)
                    & g.simd_eq(zero)
                    & b.simd_eq(zero);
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
            pub(super) fn color_rgb8_math(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>; 3]) {
                let n = rgb.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let px: &[[u8; 3]; $W] = rgb[chunk..chunk + $W].try_into().unwrap();
                    let r = $V::from_array_t(self.0, core::array::from_fn(|i| srgb_u8_to_linear(px[i][0])));
                    let g = $V::from_array_t(self.0, core::array::from_fn(|i| srgb_u8_to_linear(px[i][1])));
                    let b = $V::from_array_t(self.0, core::array::from_fn(|i| srgb_u8_to_linear(px[i][2])));
                    self.opsin_store(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { srgb_u8_to_linear(rgb[tail + i][0]) } else { 0.0 }),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { srgb_u8_to_linear(rgb[tail + i][1]) } else { 0.0 }),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { srgb_u8_to_linear(rgb[tail + i][2]) } else { 0.0 }),
                    );
                    self.opsin_store(r, g, b, out, tail + RADIUS);
                }
            }

            /// Sanitize non-finite inputs to `0.0` while preserving signed out-of-gamut linear sRGB
            /// (clamping LMS cone excitation `>= 0.0` inside `opsin_store`).
            #[inline(always)]
            pub(super) fn color_linear_f32_math(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>; 3]) {
                let sanitize = |v: f32| if v.is_finite() { v } else { 0.0 };
                let n = rgb.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let px: &[[f32; 3]; $W] = rgb[chunk..chunk + $W].try_into().unwrap();
                    let r = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(px[i][0])));
                    let g = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(px[i][1])));
                    let b = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(px[i][2])));
                    self.opsin_store(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(rgb[tail + i][0]) } else { 0.0 }),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(rgb[tail + i][1]) } else { 0.0 }),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(rgb[tail + i][2]) } else { 0.0 }),
                    );
                    self.opsin_store(r, g, b, out, tail + RADIUS);
                }
            }

            #[inline(always)]
            pub(super) fn color_linear_planar_math(
                self,
                r_row: &[f32],
                g_row: &[f32],
                b_row: &[f32],
                out: &mut [Vec<f32>; 3],
            ) {
                let sanitize = |v: f32| if v.is_finite() { v } else { 0.0 };
                let n = r_row.len();
                let full_chunks = n / $W;
                for c_idx in 0..full_chunks {
                    let chunk = c_idx * $W;
                    let r = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(r_row[chunk + i])));
                    let g = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(g_row[chunk + i])));
                    let b = $V::from_array_t(self.0, core::array::from_fn(|i| sanitize(b_row[chunk + i])));
                    self.opsin_store(r, g, b, out, chunk + RADIUS);
                }
                let tail = full_chunks * $W;
                if tail < n {
                    let rem = n - tail;
                    let r = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(r_row[tail + i]) } else { 0.0 }),
                    );
                    let g = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(g_row[tail + i]) } else { 0.0 }),
                    );
                    let b = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|i| if i < rem { sanitize(b_row[tail + i]) } else { 0.0 }),
                    );
                    self.opsin_store(r, g, b, out, tail + RADIUS);
                }
            }

            #[inline(always)]
            pub(super) fn sum_plane_math(self, plane: &[f32]) -> f64 {
                let n = plane.len();
                let chunks = n / $W;
                let mut acc = self.splat(0.0);
                for c in 0..chunks {
                    acc += self.load(plane, c * $W);
                }
                let mut total = f64::from(acc.reduce_add());
                for &v in &plane[chunks * $W..n] {
                    total += f64::from(v);
                }
                total
            }

            #[inline(always)]
            pub(super) fn downsample_math(self, a: &[f32], b: &[f32], out: &mut [f32]) {
                let w0 = a.len();
                let out_len = out.len();
                let chunks = (w0 / 2) / $W;
                let quarter = self.splat(0.25);
                for c in 0..chunks {
                    let (sa, _) = self.0.load_pair_sum_diff(a, c * (2 * $W));
                    let (sb, _) = self.0.load_pair_sum_diff(b, c * (2 * $W));
                    self.store((sa + sb) * quarter, out, c * $W);
                }
                for i in (chunks * $W)..out_len {
                    let x0 = 2 * i;
                    let x1 = (x0 + 1).min(w0 - 1);
                    out[i] = ((a[x0] + a[x1]) + (b[x0] + b[x1])) * 0.25;
                }
            }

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

            #[inline(always)]
            fn vertical_slice_sum(self, taps: &[&[f32]; TAPS], x: usize) -> $V<T> {
                let load = |k: usize| self.load(taps[k], x);
                (((load(0) + load(1)) + (load(2) + load(3)))
                    + ((load(4) + load(5)) + (load(6) + load(7))))
                    + ((load(8) + load(9)) + load(10))
            }

            #[inline(always)]
            fn spatial_ultra_side(
                self,
                pixels: &PixelStencil<'_>,
                side: usize,
                x: usize,
                block_x: $V<T>,
                block_y: bool,
                need_sym_g: bool,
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
                let sym_g = if need_sym_g {
                    ((hx + px) + (hy + py)) * self.splat(0.25)
                } else {
                    zero
                };
                (center, sym_g, block, ring)
            }

            #[inline(always)]
            pub(super) fn vertical_and_terms_ultra_math(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut RowTotals,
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
                            self.spatial_ultra_side(&pixels, 0, x, block_x, phase_y, true);
                        let (b, _, bb, rb) =
                            self.spatial_ultra_side(&pixels, 1, x, block_x, phase_y, false);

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
                            sym_g_a,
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

                for k in 0..19 {
                    rows.mom_acc[k] += f64::from(acc[k].reduce_add());
                }
                rows.grad_sum += f64::from(acc[19].reduce_add());
            }

            #[inline(always)]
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

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn vertical_and_terms_warm_math<const EMIT_DIFFMAP: bool>(
                self,
                taps_bc: &[&[f32]; TAPS],
                mean_a_row: &[f32],
                sa_row: &[f32],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut RowTotals,
                dm_row: &mut [f32],
                dm_weights: MomentMapWeights<'_>,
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

                        let (a, _, ba, ra) =
                            self.spatial_ultra_side(&pixels, 0, x, block_x, phase_y, false);
                        let (b, _, bb, rb) =
                            self.spatial_ultra_side(&pixels, 1, x, block_x, phase_y, false);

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

                        if EMIT_DIFFMAP {
                            let pix = match dm_weights {
                                MapRowWeights::Legacy(w) => {
                                    let base_err = l + self.splat(0.5) * pjnd;
                                    let edge_err = v1_det + v1_art + self.splat(0.5) * (blk_exc + rg);
                                    let mse_err = rae * rae;
                                    let hf_err = v2_hf_loss + self.splat(0.5) * v2_hf_mag_loss;
                                    self.splat(w[0]) * base_err + self.splat(w[1]) * edge_err
                                        + self.splat(w[2]) * mse_err + self.splat(w[3]) * hf_err
                                }
                                MapRowWeights::Sensitivity(w) => {
                                    let mut terms = vals;
                                    terms[14] = hd2 - hs2;
                                    terms[16] = diff_dst - diff_src;
                                    terms.into_iter().zip(w).fold(zero, |sum, (value, &weight)| {
                                        sum + value * self.splat(weight)
                                    })
                                }
                            };
                            let arr = pix.to_array();
                            for lane in 0..$n_valid {
                                dm_row[x + lane] += arr[lane];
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

                for k in 0..19 {
                    rows.mom_acc[k] += f64::from(acc[k].reduce_add());
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_chroma_math(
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
                rows: &mut RowTotals,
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

                        let ga_haar = aha.max(ava) + oct_k * aha.min(ava) + half * ada;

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
                    let (sy_t, dy_t) = self.0.load_pair_sum_diff(ref_y_top, base_in);
                    let (sy_b, dy_b) = self.0.load_pair_sum_diff(ref_y_bot, base_in);
                    let hy = (dy_t + dy_b) * half;
                    let vy = (sy_t - sy_b) * half;
                    let dy = (dy_t - dy_b) * half;
                    let ymask = ky_v * hy.abs().max(vy.abs()).max(dy.abs());
                    let (out_a, out_b) = eval_haar_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, false, one
                    );
                    self.store(out_a, out_ref, base_out);
                    self.store(out_b, out_dst, base_out);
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
                    let (sb_t, db_t) = pair_sd(dst_top);
                    let (sb_b, db_b) = pair_sd(dst_bot);
                    let (sy_t, dy_t) = pair_sd(ref_y_top);
                    let (sy_b, dy_b) = pair_sd(ref_y_bot);
                    let hy = (dy_t + dy_b) * half;
                    let vy = (sy_t - sy_b) * half;
                    let dy = (dy_t - dy_b) * half;
                    let ymask = ky_v * hy.abs().max(vy.abs()).max(dy.abs());
                    let live = $V::from_array_t(
                        self.0,
                        core::array::from_fn(|k| f32::from(k < rem)),
                    );
                    let (out_a, out_b) = eval_haar_vec!(
                        sa_t, da_t, sa_b, da_b, sb_t, db_t, sb_b, db_b, ymask, true, live
                    );
                    out_ref[done_cells..done_cells + rem]
                        .copy_from_slice(&out_a.to_array()[..rem]);
                    out_dst[done_cells..done_cells + rem]
                        .copy_from_slice(&out_b.to_array()[..rem]);
                }

                for k in 0..6 {
                    rows.haar_acc[k] += f64::from(acc[k].reduce_add());
                }
                rows.grad_sum += f64::from(acc[6].reduce_add());
            }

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

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn downsample_haar_warm_math<const EMIT_DIFFMAP: bool>(
                self,
                ha_ref: &[f32],
                va_ref: &[f32],
                da_ref: &[f32],
                ymask_ref: &[f32],
                dst_top: &[f32],
                dst_bot: &[f32],
                out_dst: &mut [f32],
                rows: &mut RowTotals,
                dm_cell_row: &mut [f32],
                dm_weights: HaarMapWeights<'_>,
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

                        if EMIT_DIFFMAP {
                            let cell_err = match dm_weights {
                                MapRowWeights::Legacy(weight) => self.splat(weight)
                                    * (self.splat(0.5) * (hv_slot0 + d_slot1)
                                        + (det_h + det_v + art_h + art_v) * half
                                        + det_d + art_d),
                                MapRowWeights::Sensitivity(w) => {
                                    vals.into_iter().zip(w).fold(zero, |sum, (value, &weight)| {
                                        sum + value * self.splat(weight)
                                    })
                                }
                            };
                            let arr = cell_err.to_array();
                            for lane in 0..$n_valid {
                                dm_cell_row[$base_out + lane] += arr[lane];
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
                            core::array::from_fn(|k| if k < rem { src[done_cells + k] } else { 0.0 }),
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

                for k in 0..6 {
                    rows.haar_acc[k] += f64::from(acc[k].reduce_add());
                }
            }
        }
    };
}

define_row_math!(RowMath4, 4, f32x4, F32x4Backend, F32x4Convert, I32x4Backend);
#[cfg(target_arch = "x86_64")]
define_row_math!(RowMath8, 8, f32x8, F32x8Backend, F32x8Convert, I32x8Backend);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
define_row_math!(
    RowMath16,
    16,
    f32x16,
    F32x16Backend,
    F32x16Convert,
    I32x16Backend
);

// ---------------------------------------------------------------------------
// Dispatched `Moments2Kernels` trait across all hardware SIMD tiers
// ---------------------------------------------------------------------------

pub(super) trait Moments2Kernels: Copy + Send + Sync {
    fn color_rgb8_row(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>; 3]);
    fn color_linear_f32_row(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>; 3]);
    fn color_linear_planar_row(
        self,
        r_row: &[f32],
        g_row: &[f32],
        b_row: &[f32],
        out: &mut [Vec<f32>; 3],
    );
    fn sum_plane_row(self, plane: &[f32]) -> f64;
    fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]);
    fn horizontal_ultra_row(
        self,
        a: &[f32],
        b: &[f32],
        center: f32,
        out: &mut UltraMoments,
        padded: usize,
    );
    fn horizontal_dist_1m_row(self, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize);
    fn vertical_and_terms_ultra_row(
        self,
        taps: &[&UltraMoments; TAPS],
        pixels: PixelStencil<'_>,
        channel: usize,
        rows: &mut RowTotals,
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
    #[allow(clippy::too_many_arguments)]
    fn vertical_and_terms_warm_row<const EMIT_DIFFMAP: bool>(
        self,
        taps_bc: &[&[f32]; TAPS],
        mean_a_row: &[f32],
        sa_row: &[f32],
        pixels: PixelStencil<'_>,
        channel: usize,
        rows: &mut RowTotals,
        dm_row: &mut [f32],
        dm_weights: MomentMapWeights<'_>,
    );
    #[allow(clippy::too_many_arguments)]
    fn downsample_haar_chroma_row(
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
        rows: &mut RowTotals,
    );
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
    fn downsample_haar_warm_row<const EMIT_DIFFMAP: bool>(
        self,
        ha_ref: &[f32],
        va_ref: &[f32],
        da_ref: &[f32],
        ymask_ref: &[f32],
        dst_top: &[f32],
        dst_bot: &[f32],
        out_dst: &mut [f32],
        rows: &mut RowTotals,
        dm_cell_row: &mut [f32],
        dm_weights: HaarMapWeights<'_>,
    );
}

macro_rules! impl_moments2_kernels {
    ($tok:ident, $math:ident, $is_v4x:expr $(, $attr:meta)?) => {
        impl Moments2Kernels for $tok {
            fn color_rgb8_row(self, rgb: &[[u8; 3]], out: &mut [Vec<f32>; 3]) {
                $(#[$attr])?
                fn inner(token: $tok, rgb: &[[u8; 3]], out: &mut [Vec<f32>; 3]) {
                    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                    if $is_v4x
                        && core::any::TypeId::of::<$tok>()
                            == core::any::TypeId::of::<archmage::X64V4xToken>()
                    {
                        if let Some(t4x) = <archmage::X64V4xToken as archmage::SimdToken>::summon()
                        {
                            color_row_v4x_fast(t4x, rgb, out);
                            return;
                        }
                    }
                    $math(token).color_rgb8_math(rgb, out);
                }
                inner(self, rgb, out);
            }

            fn color_linear_f32_row(self, rgb: &[[f32; 3]], out: &mut [Vec<f32>; 3]) {
                $(#[$attr])?
                fn inner(token: $tok, rgb: &[[f32; 3]], out: &mut [Vec<f32>; 3]) {
                    $math(token).color_linear_f32_math(rgb, out);
                }
                inner(self, rgb, out);
            }

            fn color_linear_planar_row(
                self,
                r_row: &[f32],
                g_row: &[f32],
                b_row: &[f32],
                out: &mut [Vec<f32>; 3],
            ) {
                $(#[$attr])?
                fn inner(
                    token: $tok,
                    r_row: &[f32],
                    g_row: &[f32],
                    b_row: &[f32],
                    out: &mut [Vec<f32>; 3],
                ) {
                    $math(token).color_linear_planar_math(r_row, g_row, b_row, out);
                }
                inner(self, r_row, g_row, b_row, out);
            }

            fn sum_plane_row(self, plane: &[f32]) -> f64 {
                $(#[$attr])?
                fn inner(token: $tok, plane: &[f32]) -> f64 {
                    $math(token).sum_plane_math(plane)
                }
                inner(self, plane)
            }

            fn downsample_row(self, a: &[f32], b: &[f32], out: &mut [f32]) {
                $(#[$attr])?
                fn inner(token: $tok, a: &[f32], b: &[f32], out: &mut [f32]) {
                    $math(token).downsample_math(a, b, out);
                }
                inner(self, a, b, out);
            }

            fn horizontal_ultra_row(
                self,
                a: &[f32],
                b: &[f32],
                center: f32,
                out: &mut UltraMoments,
                padded: usize,
            ) {
                $(#[$attr])?
                fn inner(
                    token: $tok,
                    a: &[f32],
                    b: &[f32],
                    center: f32,
                    out: &mut UltraMoments,
                    padded: usize,
                ) {
                    $math(token).horizontal_ultra_math(a, b, center, out, padded);
                }
                inner(self, a, b, center, out, padded);
            }

            fn horizontal_dist_1m_row(
                self,
                b: &[f32],
                center: f32,
                out_m1: &mut [f32],
                padded: usize,
            ) {
                $(#[$attr])?
                fn inner(token: $tok, b: &[f32], center: f32, out_m1: &mut [f32], padded: usize) {
                    $math(token).horizontal_dist_1m_math(b, center, out_m1, padded);
                }
                inner(self, b, center, out_m1, padded);
            }

            fn vertical_and_terms_ultra_row(
                self,
                taps: &[&UltraMoments; TAPS],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut RowTotals,
            ) {
                $(#[$attr])?
                fn inner(
                    token: $tok,
                    taps: &[&UltraMoments; TAPS],
                    pixels: PixelStencil<'_>,
                    channel: usize,
                    rows: &mut RowTotals,
                ) {
                    $math(token).vertical_and_terms_ultra_math(taps, pixels, channel, rows);
                }
                inner(self, taps, pixels, channel, rows);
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
                $(#[$attr])?
                fn inner(
                    token: $tok,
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
                inner(
                    self,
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

            fn vertical_and_terms_warm_row<const EMIT_DIFFMAP: bool>(
                self,
                taps_bc: &[&[f32]; TAPS],
                mean_a_row: &[f32],
                sa_row: &[f32],
                pixels: PixelStencil<'_>,
                channel: usize,
                rows: &mut RowTotals,
                dm_row: &mut [f32],
                dm_weights: MomentMapWeights<'_>,
            ) {
                $(#[$attr])?
                fn inner<const EMIT_DIFFMAP: bool>(
                    token: $tok,
                    taps_bc: &[&[f32]; TAPS],
                    mean_a_row: &[f32],
                    sa_row: &[f32],
                    pixels: PixelStencil<'_>,
                    channel: usize,
                    rows: &mut RowTotals,
                    dm_row: &mut [f32],
                    dm_weights: MomentMapWeights<'_>,
                ) {
                    $math(token).vertical_and_terms_warm_math::<EMIT_DIFFMAP>(
                        taps_bc,
                        mean_a_row,
                        sa_row,
                        pixels,
                        channel,
                        rows,
                        dm_row,
                        dm_weights,
                    );
                }
                inner::<EMIT_DIFFMAP>(
                    self, taps_bc, mean_a_row, sa_row, pixels, channel, rows, dm_row, dm_weights,
                );
            }

            fn downsample_haar_chroma_row(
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
                rows: &mut RowTotals,
            ) {
                $(#[$attr])?
                fn inner(
                    token: $tok,
                    ref_top: &[f32],
                    ref_bot: &[f32],
                    dst_top: &[f32],
                    dst_bot: &[f32],
                    ref_y_top: &[f32],
                    ref_y_bot: &[f32],
                    k_y: f32,
                    out_ref: &mut [f32],
                    out_dst: &mut [f32],
                    rows: &mut RowTotals,
                ) {
                    $math(token).downsample_haar_chroma_math(
                        ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
                        out_dst, rows,
                    );
                }
                inner(
                    self, ref_top, ref_bot, dst_top, dst_bot, ref_y_top, ref_y_bot, k_y, out_ref,
                    out_dst, rows,
                );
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
                $(#[$attr])?
                fn inner(
                    token: $tok,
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
                inner(
                    self,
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

            fn downsample_haar_warm_row<const EMIT_DIFFMAP: bool>(
                self,
                ha_ref: &[f32],
                va_ref: &[f32],
                da_ref: &[f32],
                ymask_ref: &[f32],
                dst_top: &[f32],
                dst_bot: &[f32],
                out_dst: &mut [f32],
                rows: &mut RowTotals,
                dm_cell_row: &mut [f32],
                dm_weights: HaarMapWeights<'_>,
            ) {
                $(#[$attr])?
                fn inner<const EMIT_DIFFMAP: bool>(
                    token: $tok,
                    ha_ref: &[f32],
                    va_ref: &[f32],
                    da_ref: &[f32],
                    ymask_ref: &[f32],
                    dst_top: &[f32],
                    dst_bot: &[f32],
                    out_dst: &mut [f32],
                    rows: &mut RowTotals,
                    dm_cell_row: &mut [f32],
                    dm_weights: HaarMapWeights<'_>,
                ) {
                    $math(token).downsample_haar_warm_math::<EMIT_DIFFMAP>(
                        ha_ref,
                        va_ref,
                        da_ref,
                        ymask_ref,
                        dst_top,
                        dst_bot,
                        out_dst,
                        rows,
                        dm_cell_row,
                        dm_weights,
                    );
                }
                inner::<EMIT_DIFFMAP>(
                    self,
                    ha_ref,
                    va_ref,
                    da_ref,
                    ymask_ref,
                    dst_top,
                    dst_bot,
                    out_dst,
                    rows,
                    dm_cell_row,
                    dm_weights,
                );
            }
        }
    };
}

impl_moments2_kernels!(ScalarToken, RowMath4, false);
#[cfg(target_arch = "wasm32")]
impl_moments2_kernels!(Wasm128Token, RowMath4, false, arcane);
#[cfg(target_arch = "aarch64")]
impl_moments2_kernels!(NeonToken, RowMath4, false, arcane);
#[cfg(target_arch = "x86_64")]
impl_moments2_kernels!(X64V3Token, RowMath8, false, arcane);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl_moments2_kernels!(X64V4Token, RowMath16, false, arcane);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
impl_moments2_kernels!(X64V4xToken, RowMath16, true, arcane);

pub(super) trait KernelCall<R> {
    fn call<K: Moments2Kernels>(&mut self, math: K) -> R;
}

pub(super) fn dispatch_with_kernels<R, C: KernelCall<R>>(mut call: C) -> R {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = <X64V4xToken as archmage::SimdToken>::summon() {
        return call.call(t);
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = <X64V4Token as archmage::SimdToken>::summon() {
        return call.call(t);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = <X64V3Token as archmage::SimdToken>::summon() {
        return call.call(t);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = <NeonToken as archmage::SimdToken>::summon() {
        return call.call(t);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = <Wasm128Token as archmage::SimdToken>::summon() {
        return call.call(t);
    }
    call.call(ScalarToken)
}

#[allow(dead_code)]
pub(super) const fn _unused_constants_guard() -> (f64, f32) {
    (C_FRAG, DEFAULT_HAAR_LUMA_MASK_K)
}

const _: () = assert!(MAX_LANES == 16);

#pragma once
/**
 * AVX-512 (BW) fixed-point uint8 bilinear resize, both spatial axes resized.
 *
 * Integrated from the research benchmark `pytorch_resize_all4` (V2), where it
 * was validated byte-for-byte against the AVX2 convolution implementation
 * (80 fixed + ~300 randomized layout/shape parity cases, ASan/UBSan clean)
 * and kept inside the classic fixed-point rounding tolerance of the AVX2
 * kernel (the weights are produced by the same `HelperInterpLinear` int16
 * generator, so the two kernels are bit-identical).
 *
 * Two fully vectorized passes:
 *  - channels-last (HWC) rows: 16 output pixels per iteration. Each 64-bit
 *    gather (VPGATHERDQ data form, AVX512F) fetches two adjacent source
 *    bytes; a per-pixel byte shift aligns them inside the 64-bit lane so a
 *    single VPMADDWD per channel covers both interpolation taps.
 *  - contiguous (CHW) planar: one channel plane at a time, 16-byte chunks,
 *    32-bit gathers.
 * Both terminate in the same broadcast two-tap VPMADDWD vertical
 * convolution over the (at most) two horizontally resized input rows,
 * mirroring the AVX2 convolution on zmm registers.
 *
 * [Include context] Include-bare implementation fragment: pull this in at
 * namespace scope inside the anonymous namespace of UpSampleKernel.cpp,
 * after the HelperInterp* struct definitions. Function symbols keep
 * internal linkage (required because UpSampleKernel.cpp is compiled once
 * per CPU capability variant). The including TU must already provide
 * <immintrin.h>, <algorithm>, <cstdint>, <cstring>, `at::empty` and
 * `at::parallel_for`.
 */

// Runtime AVX-512BW detection. The code is only compiled in the
// CPU_CAPABILITY_AVX512 translation unit, but the library is also linked for
// CPUs without the feature, so the dispatcher re-checks at runtime.
static inline bool upsample_cpu_has_avx512bw() {
#if defined(_MSC_VER)
#if defined(_M_X64)
  int eax = 0, ebx = 0, ecx = 0, edx = 0;
  __cpuidex(&eax, &ebx, &ecx, &edx, 7, 0);
  return (ebx & (1 << 30)) != 0;
#else
  return false;
#endif
#else
#if defined(__x86_64__) || defined(__i386__)
  return __builtin_cpu_supports("avx512bw");
#else
  return false;
#endif
#endif
}

// Scalar fallback with the same fixed-point rounding/saturation as the
// vectorized dots; used for output tails.
static inline uint8_t upsample_u8dot2_scalar(
    uint8_t a, uint8_t b, int16_t k0, int16_t k1, unsigned precision) {
  const int v = (int(a) * k0 + int(b) * k1 + (1 << (precision - 1))) >> precision;
  return (uint8_t)std::clamp(v, 0, 255);
}

// Interleave 16 (row0[j], row1[j]) pairs into a zmm of 16 int16 lanes.
static inline __m512i upsample_512_load16_pairs(const uint8_t* row0, const uint8_t* row1) {
  __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0));
  __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1));
  __m256i a = _mm256_cvtepu8_epi16(x), b = _mm256_cvtepu8_epi16(y);
  __m256i lo = _mm256_unpacklo_epi16(a, b);
  __m256i hi = _mm256_unpackhi_epi16(a, b);
  __m256i first = _mm256_permute2x128_si256(lo, hi, 0x20);
  __m256i second = _mm256_permute2x128_si256(lo, hi, 0x31);
  __m512i result = _mm512_castsi256_si512(first);
  return _mm512_inserti64x4(result, second, 1);
}

// Vertical 2-tap convolution of one 16-byte chunk with broadcast weights.
static inline void upsample_512_vertical16(
    const uint8_t* row0, const uint8_t* row1, uint8_t* dst, int16_t k0, int16_t k1, unsigned precision) {
  const __m512i pairs = upsample_512_load16_pairs(row0, row1);
  const int32_t packed = (int32_t)(uint16_t)k0 | ((uint32_t)(uint16_t)k1 << 16);
  __m512i sum = _mm512_set1_epi32(1 << (precision - 1));
  sum = _mm512_add_epi32(sum, _mm512_madd_epi16(pairs, _mm512_set1_epi32(packed)));
  sum = _mm512_sra_epi32(sum, _mm_cvtsi32_si128((int)precision));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm512_cvtusepi32_epi8(sum));
}

// Per-16-output-pixels gather table entry, built once per call.
struct upsample_512_hw_block {
  int32_t index[16];
  int32_t shift[16];
  int32_t weights[16];
};

// One batch element of a channels-last input/output pair. Thread-safe:
// temporaries are allocated per call.
static inline void upsample_512bw_hwc_batch(
    const at::Tensor& input,
    const at::Tensor& output,
    int64_t bn,
    const std::vector<at::Tensor>& wx,
    int kx,
    unsigned px,
    const std::vector<at::Tensor>& wy,
    int ky,
    unsigned py) {
  const int c = (int)input.size(1);
  const int iw = (int)input.size(3);
  const int oh = (int)output.size(2);
  const int ow = (int)output.size(3);
  const int inbytes = iw * c;
  const int rowbytes = ow * c;

  const int64_t* xmin = wx[0].const_data_ptr<int64_t>();
  const int64_t* xcount = wx[1].const_data_ptr<int64_t>();
  const int16_t* xw = (const int16_t*)(wx[3].const_data_ptr<double>());
  const int64_t* ymin = wy[0].const_data_ptr<int64_t>();
  const int64_t* ycount = wy[1].const_data_ptr<int64_t>();
  const int16_t* yw = (const int16_t*)(wy[3].const_data_ptr<double>());

  std::vector<upsample_512_hw_block> blocks((ow + 15) / 16);
  for (int x = 0; x < ow; ++x) {
    auto& block = blocks[x / 16];
    const int lane = x % 16;
    const int offset0 = (int)xmin[x];
    block.index[lane] = std::min(offset0, inbytes - 8);
    block.shift[lane] = (offset0 - block.index[lane]) * 8;
    block.weights[lane] =
        (int32_t)(uint16_t)xw[x * kx] |
        ((uint32_t)(uint16_t)(xcount[x] > 1 ? xw[x * kx + 1] : 0) << 16);
  }

  // Byte shuffle laying the 64 de-interleaved output bytes (16 pixels * c
  // bytes) into four quarter-zmm 16-byte windows.
  static const __m512i pack_shuffle = _mm512_setr_epi32(
      0x04020100, 0x09080605, 0x0E0D0C0A, 0x80808080,
      0x04020100, 0x09080605, 0x0E0D0C0A, 0x80808080,
      0x04020100, 0x09080605, 0x0E0D0C0A, 0x80808080,
      0x04020100, 0x09080605, 0x0E0D0C0A, 0x80808080);

  at::Tensor rowbuf = at::empty({2 * (int64_t)rowbytes}, input.options());
  uint8_t* row_buffer = rowbuf.data_ptr<uint8_t>();
  int cached[2] = {-1, -1};
  const uint8_t* src = input.const_data_ptr<uint8_t>() + bn * input.stride(0);
  uint8_t* dst = output.mutable_data_ptr<uint8_t>() + bn * output.stride(0);

  const auto horizontal = [&](int y) {
    const int slot = y % 2;
    if (cached[slot] == y) {
      return;
    }
    const uint8_t* row = src + (size_t)y * inbytes;
    uint8_t* outrow = row_buffer + (size_t)slot * rowbytes;
    for (int x = 0; x < ow; x += 16) {
      const auto& block = blocks[x / 16];
      __m512i first[2], second[2];
      for (int half = 0; half < 2; ++half) {
        // One 64-bit word per output column carries the two adjacent source
        // bytes; the lane-internal shift aligns them for the c-channel
        // de-interleave below.
        __m512i pixels = _mm512_i32gather_epi64(
            _mm256_loadu_si256((const __m256i*)(block.index + half * 8)), row, 1);
        pixels = _mm512_srlv_epi64(
          pixels, _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                (const __m256i*)(block.shift + half * 8))));
        first[half] = pixels;
        second[half] = (c == 3) ? _mm512_srli_epi64(pixels, 24) : _mm512_srli_epi64(pixels, 32);
      }
      __m512i a = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm512_cvtepi64_epi32(first[0])),
          _mm512_cvtepi64_epi32(first[1]), 1);
      __m512i b = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm512_cvtepi64_epi32(second[0])),
          _mm512_cvtepi64_epi32(second[1]), 1);
      const __m512i mask255 = _mm512_set1_epi32(255);
      const __m512i weights = _mm512_loadu_si512(block.weights);
      __m512i result = _mm512_setzero_si512();
      for (int ch = 0; ch < c; ++ch) {
        const __m512i pair = _mm512_or_si512(
            _mm512_and_si512(a, mask255),
            _mm512_slli_epi32(_mm512_and_si512(b, mask255), 16));
        __m512i sum = _mm512_add_epi32(
            _mm512_madd_epi16(pair, weights), _mm512_set1_epi32(1 << (px - 1)));
        sum = _mm512_min_epu32(
            _mm512_sra_epi32(sum, _mm_cvtsi32_si128((int)px)), _mm512_set1_epi32(255));
        result = _mm512_or_si512(result, _mm512_sllv_epi32(sum, _mm512_set1_epi32(ch * 8)));
        a = _mm512_srli_epi32(a, 8);
        b = _mm512_srli_epi32(b, 8);
      }
      if (c == 4) {
        _mm512_mask_storeu_epi32(
            outrow + (size_t)x * c, __mmask16((1u << std::min(16, ow - x)) - 1), result);
      } else {
        alignas(64) uint8_t packed[64];
        _mm512_store_si512(packed, _mm512_shuffle_epi8(result, pack_shuffle));
        if (x + 16 <= ow) {
          for (int g = 0; g < 4; ++g) {
            std::memcpy(
                outrow + (size_t)(x + g * 4) * c, packed + (size_t)g * 16, (size_t)4 * c);
          }
        } else {
          for (int lane = 0; lane < ow - x; lane += 4) {
            std::memcpy(
                outrow + (size_t)(x + lane) * c, packed + (size_t)(lane / 4) * 16,
                (size_t)std::min(4, ow - x - lane) * c);
          }
        }
      }
    }
    cached[slot] = y;
  };

  for (int y = 0; y < oh; ++y) {
    int y0 = (int)(ymin[y] / rowbytes);
    int y1 = y0 + (ycount[y] > 1 ? 1 : 0);
    horizontal(y0);
    horizontal(y1);
    const uint8_t* a = row_buffer + (size_t)(y0 % 2) * rowbytes;
    const uint8_t* b = row_buffer + (size_t)(y1 % 2) * rowbytes;
    const int16_t k0 = yw[y * ky];
    const int16_t k1 = ycount[y] > 1 ? yw[y * ky + 1] : (int16_t)0;
    uint8_t* dstrow = dst + (size_t)y * rowbytes;
    int j = 0;
    for (; j + 16 <= rowbytes; j += 16) {
      upsample_512_vertical16(a + j, b + j, dstrow + j, k0, k1, py);
    }
    for (; j < rowbytes; ++j) {
      dstrow[j] = upsample_u8dot2_scalar(a[j], b[j], k0, k1, py);
    }
  }
}

// One (batch, channel) plane of a contiguous input/output pair. Thread-safe:
// temporaries are allocated per call.
static inline void upsample_512bw_chw_batch(
    const at::Tensor& input,
    const at::Tensor& output,
    int64_t id,
    const std::vector<at::Tensor>& wx,
    int kx,
    unsigned px,
    const std::vector<at::Tensor>& wy,
    int ky,
    unsigned py) {
  const int c = (int)input.size(1);
  const int iw = (int)input.size(3);
  const int oh = (int)output.size(2);
  const int ow = (int)output.size(3);
  const int64_t bn = id / c;
  const int ch = (int)(id % c);

  const int64_t* xmin = wx[0].const_data_ptr<int64_t>();
  const int64_t* xcount = wx[1].const_data_ptr<int64_t>();
  const int16_t* xw = (const int16_t*)(wx[3].const_data_ptr<double>());
  const int64_t* ymin = wy[0].const_data_ptr<int64_t>();
  const int64_t* ycount = wy[1].const_data_ptr<int64_t>();
  const int16_t* yw = (const int16_t*)(wy[3].const_data_ptr<double>());

  std::vector<upsample_512_hw_block> blocks((ow + 15) / 16);
  for (int x = 0; x < ow; ++x) {
    auto& block = blocks[x / 16];
    const int lane = x % 16;
    const int m = (int)xmin[x];
    block.index[lane] = std::min(m, iw - 4);
    block.shift[lane] = (m - block.index[lane]) * 8;
    block.weights[lane] =
        (int32_t)(uint16_t)xw[x * kx] |
        ((uint32_t)(uint16_t)(xcount[x] > 1 ? xw[x * kx + 1] : 0) << 16);
  }

  at::Tensor rowbuf = at::empty({2 * (int64_t)ow}, input.options());
  uint8_t* row_buffer = rowbuf.data_ptr<uint8_t>();
  int cached[2] = {-1, -1};
  const uint8_t* src =
      input.const_data_ptr<uint8_t>() + bn * input.stride(0) + (size_t)ch * input.stride(1);
  uint8_t* dst =
      output.mutable_data_ptr<uint8_t>() + bn * output.stride(0) + (size_t)ch * output.stride(1);

  const auto horizontal = [&](int y) {
    const int slot = y % 2;
    if (cached[slot] == y) {
      return;
    }
    const uint8_t* row = src + (size_t)y * iw;
    uint8_t* outrow = row_buffer + (size_t)slot * ow;
    for (int x = 0; x < ow; x += 16) {
      const auto& block = blocks[x / 16];
      // 32-bit gather of (s0 << 8 | s1) byte pairs; one VPMADDWD per 16 columns.
      __m512i pixels = _mm512_i32gather_epi32(_mm512_loadu_si512(block.index), row, 1);
      pixels = _mm512_srlv_epi32(pixels, _mm512_loadu_si512(block.shift));
      const __m512i mask255 = _mm512_set1_epi32(255);
      const __m512i pair = _mm512_or_si512(
          _mm512_and_si512(pixels, mask255),
          _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(pixels, 8), mask255), 16));
      __m512i sum = _mm512_add_epi32(
          _mm512_madd_epi16(pair, _mm512_loadu_si512(block.weights)),
          _mm512_set1_epi32(1 << (px - 1)));
      _mm512_mask_cvtusepi32_storeu_epi8(
          outrow + x, __mmask16((1u << std::min(16, ow - x)) - 1),
          _mm512_sra_epi32(sum, _mm_cvtsi32_si128((int)px)));
    }
    cached[slot] = y;
  };

  for (int y = 0; y < oh; ++y) {
    int y0 = (int)(ymin[y] / ow);
    int y1 = y0 + (ycount[y] > 1 ? 1 : 0);
    horizontal(y0);
    horizontal(y1);
    const uint8_t* a = row_buffer + (size_t)(y0 % 2) * ow;
    const uint8_t* b = row_buffer + (size_t)(y1 % 2) * ow;
    const int16_t k0 = yw[y * ky];
    const int16_t k1 = ycount[y] > 1 ? yw[y * ky + 1] : (int16_t)0;
    uint8_t* dstrow = dst + (size_t)y * ow;
    int x = 0;
    for (; x + 16 <= ow; x += 16) {
      upsample_512_vertical16(a + x, b + x, dstrow + x, k0, k1, py);
    }
    for (; x < ow; ++x) {
      dstrow[x] = upsample_u8dot2_scalar(a[x], b[x], k0, k1, py);
    }
  }
}

// Entry point invoked from upsample_bilinear2d_kernel_impl. Runs the
// AVX-512BW two-pass resize; returns true when it fully handled it (callers
// pre-check all preconditions and may simply return afterwards). `hx`/`hy`
// are `HelperInterpLinear::compute_index_ranges_int16_weights` results
// precomputed by the caller (see the call site for the exact strides):
// horizontal with reshape_dim=3, vertical with reshape_dim=2, both
// antialias=false and align_i32=true.
static inline bool upsample_avx512bw_bilinear_uint8(
    const at::Tensor& input,
    const at::Tensor& output,
    bool hwc,
    const std::tuple<std::vector<at::Tensor>, int, unsigned>& hx,
    const std::tuple<std::vector<at::Tensor>, int, unsigned>& hy) {
  const std::vector<at::Tensor>& wx = std::get<0>(hx);
  const std::vector<at::Tensor>& wy = std::get<0>(hy);
  const int kx = std::get<1>(hx);
  const unsigned px = std::get<2>(hx);
  const int ky = std::get<1>(hy);
  const unsigned py = std::get<2>(hy);

  if (hwc) {
    at::parallel_for(
        0, input.size(0), 256, [&](int64_t begin, int64_t end) {
          for (int64_t bn = begin; bn < end; ++bn) {
            upsample_512bw_hwc_batch(input, output, bn, wx, kx, px, wy, ky, py);
          }
        });
  } else {
    at::parallel_for(
        0, input.size(0) * input.size(1), 64, [&](int64_t begin, int64_t end) {
          for (int64_t id_ = begin; id_ < end; ++id_) {
            upsample_512bw_chw_batch(input, output, id_, wx, kx, px, wy, ky, py);
          }
        });
  }
  return true;
}

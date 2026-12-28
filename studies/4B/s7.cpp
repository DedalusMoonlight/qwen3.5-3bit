// Seven header bits and 48 data bits for each set of sixteen coefficients.
// Each 256-wide block stores fourteen header bytes followed by 96 bytes of
// 3-bit codes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
using U8 = uint8_t;
using U64 = uint64_t;
struct Job {
  const float *x, *h, *sc, *v;
  U8 *b;
  float *out;
  int rows, threads, center;
};
static inline int closest(float u) {
  // Split points for [-4.125,-2.875,-1.75,-.8125,0,.875,1.875,3.125].
  return (u > -3.5f) + (u > -2.3125f) + (u > -1.28125f) + (u > -.40625f) +
         (u > .4375f) + (u > 1.375f) + (u > 2.5f);
}
static void worker(void *input, size_t rank) {
  const Job &p = *static_cast<Job *>(input);
  const int first = p.rows * rank / p.threads;
  const int end = p.rows * (rank + 1) / p.threads;
  for (int row = first; row < end; row++) {
    auto x = p.x + row * 16;
    auto dst = p.b + row * 7;
    auto y = p.out + row * 16;
    float peak = 0.f;
    for (int i = 0; i < 16; i++)
      if (std::abs(x[i]) > std::abs(peak))
        peak = x[i];
    if (std::abs(peak) < 1e-14f) {
      std::memset(dst, 0, 7);
      std::memset(y, 0, 64);
      continue;
    }
    float logpeak =
        std::log2(std::abs(peak) * .25f) - float(p.center - 109) / 9.f;
    int best_tag = 0;
    U64 best_bits = 0;
    float best = 1.e30f;
    const int sign = peak > 0 ? 64 : 0;
    for (int k = 0; k < 3; k++) {
      const int mid = k == 0 ? 16 : (k == 1 ? 40 : 56);
      const float loc = k == 0 ? 0.f : (k == 1 ? .33333333f : -.33333333f);
      float a = logpeak * 5.f - loc;
      if (k == 0 && a > 10.f)
        a = 10.f + (a - 10.f) / 3.f;
      if (k == 0 && a < -10.f)
        a = -10.f + (a + 10.f) / 3.f;
      const int base = mid + int(std::floor(a + .5f));
      const int lo = k == 0 ? 1 : mid - 8, hi = k == 0 ? 31 : mid + 7;
      if (k && (base < lo - 2 || base > hi + 2))
        continue;
      int last = -1;
      for (int j : {0, 1, -1, 2, 3}) {
        const int pos = std::min(hi, std::max(lo, base + j));
        int tag = pos + (j >= 2 ? (sign ^ 64) : sign);
        if (last == tag)
          continue;
        last = tag;
        const float scale = p.sc[tag], inv = 1.f / scale;
        const float *tab = p.v + tag * 128;
        U64 bits = 0;
        float err = 0.f;
        float residual[16];
        for (int l = 0; l < 16; l++) {
          const float *h = p.h + 16 * l;
          float target = x[l];
          for (int i = 0; i < l; i++)
            target += residual[i] * h[i];
          int id = closest(target * inv - tab[l * 8 + 4]);
          float value = scale * tab[l * 8 + id];
          residual[l] = x[l] - value;
          float dif = target - value;
          err += dif * dif * h[l];
          bits |= U64(id) << (3 * l);
          if (err >= best)
            break;
        }
        if (err < best) {
          best = err;
          best_bits = bits;
          best_tag = tag;
        }
      }
    }
    dst[0] = best_tag;
    std::memcpy(dst + 1, &best_bits, 6);
    for (int j = 0; j < 16; j++)
      y[j] = p.sc[best_tag] *
             p.v[best_tag * 128 + j * 8 + ((best_bits >> (3 * j)) & 7)];
  }
}
extern "C" void s7_encode(const float *x, const float *h, const float *sc,
                          const float *v, U8 *b, float *y, int rows,
                          int threads, int center) {
  Job j{x, h, sc, v, b, y, rows, threads, center};
  dispatch_apply_f(threads, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), &j,
                   worker);
}
static inline int tagat(const U8 *src, int j) {
  int u = 7 * j;
  int p = u >> 3;
  return ((src[p] | (src[p + 1] << 8)) >> (u & 7)) & 127;
}
extern "C" void s7_read(const U8 *src, const float *sc, const float *v,
                        float *y, int n) {
  for (int row = 0; row < n; row++, src += 110) {
    for (int j = 0; j < 16; j++) {
      const int tag = tagat(src, j);
      const float *t = v + tag * 128;
      U64 bits = 0;
      std::memcpy(&bits, src + 14 + 6 * j, 6);
      for (int i = 0; i < 16; i++)
        *y++ = sc[tag] * t[8 * i + ((bits >> (3 * i)) & 7)];
    }
  }
}

/* One moving scene seen by a frame camera and by an event camera.  gcc -O3 -march=native
   -ffast-math -shared -fPIC src: S x S reflectance (1 = mean ground).  The view (PX x PX) moves,
   rotates and zooms over the source during the window. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#define PX 64
typedef struct {
  uint64_t s;
} rng;
static inline float U(rng *r) {
  r->s ^= r->s << 13;
  r->s ^= r->s >> 7;
  r->s ^= r->s << 17;
  return (r->s >> 40) * (1.0f / 16777216.0f);
}
static inline float N(rng *r) {
  float a = U(r) + 1e-7f, b = U(r);
  return sqrtf(-2 * logf(a)) * cosf(6.2831853f * b);
}
static inline float bil(const float *d, int n, float u, float v) {
  if (u < 0)
    u = 0;
  if (v < 0)
    v = 0;
  if (u > n - 1.001f)
    u = n - 1.001f;
  if (v > n - 1.001f)
    v = n - 1.001f;
  int i = (int)v, j = (int)u;
  float a = v - i, b = u - j;
  const float *p = d + i * n + j;
  return (1 - a) * ((1 - b) * p[0] + b * p[1]) + a * ((1 - b) * p[n] + b * p[n + 1]);
}
/* m: cx,cy (view centre in source px at the END), vx,vy [view px/s], rot0, rotrate [rad/s], scale,
   zoomrate [1/s];  E: illumination (1 = full Sun) par: window [s], steps, bins, theta, theta_sd, fc
   at E=1, fc max, noise rate at full Sun [Hz], max exposure [s], electrons/s at E=1, read noise [e]
 */
void sense(const float *src, int S, const float *m, float E, const float *par, uint64_t seed,
           uint8_t *ev, float *frame, float *tex_out) {
  rng r = {seed * 0x9E3779B97F4A7C15ULL + 88172645463325252ULL};
  for (int i = 0; i < 9; i++)
    U(&r);
  float Tw = par[0];
  int n = (int)par[1], B = (int)par[2];
  float dt = Tw / n;
  static __thread float mem[PX * PX], lp[PX * PX], th[PX * PX], acc[PX * PX];
  memset(ev, 0, B * 2 * PX * PX);
  memset(acc, 0, sizeof acc);
  for (int i = 0; i < PX * PX; i++)
    th[i] = fmaxf(par[3] + par[4] * N(&r), .05f);
  float fc = fminf(par[5] * E, par[6]), al0 = 1 - expf(-6.2831853f * fc * dt),
        noise = par[7] * (1 + 3 * fminf(1, 1e-3f / E)) * dt;
  float rate = par[9] * E, texp = fminf(par[8], 6000.f / rate);
  int n0 = n - (int)ceilf(texp / dt);
  if (n0 < 0)
    n0 = 0;
  float I_dark = 2e-6f / E;
  for (int k = 0; k <= n; k++) {
    float t = k * dt - Tw, s = m[6] * (1 + m[7] * t), a = m[4] + m[5] * t, c = cosf(a) * s,
          q = sinf(a) * s, cx = m[0] + (m[2] * cosf(m[4]) - m[3] * sinf(m[4])) * t * m[6],
          cy = m[1] + (m[2] * sinf(m[4]) + m[3] * cosf(m[4])) * t * m[6];
    int b = (k - 1) * B / n;
    if (b < 0)
      b = 0;
    for (int y = 0; y < PX; y++)
      for (int x = 0; x < PX; x++) {
        int i = y * PX + x;
        float u = x - (PX - 1) * .5f, v = y - (PX - 1) * .5f,
              I = bil(src, S, cx + c * u - q * v, cy + q * u + c * v), L = logf(I + I_dark + 1e-3f);
        if (k == 0) {
          lp[i] = L;
          mem[i] = L + th[i] * (U(&r) - .5f) * 1.6f;
          continue;
        }
        if (k > n0)
          acc[i] += I;
        lp[i] += al0 * (L - lp[i]);
        float d = lp[i] - mem[i];
        if (d > th[i]) {
          int z = (int)(d / th[i]);
          mem[i] += z * th[i];
          if (z > 2)
            z = 2;
          ev[(b * 2) * PX * PX + i] += z;
        } else if (d < -th[i]) {
          int z = (int)(-d / th[i]);
          mem[i] -= z * th[i];
          if (z > 2)
            z = 2;
          ev[(b * 2 + 1) * PX * PX + i] += z;
        }
        if (U(&r) < noise)
          ev[(b * 2 + (U(&r) < .5f)) * PX * PX + i] += 1;
      }
  }
  int cnt = n - n0;
  for (int i = 0; i < PX * PX; i++) {
    float e = acc[i] / cnt * rate * texp;
    e += sqrtf(e) * N(&r) + par[10] * N(&r);
    e /= rate * texp;
    frame[i] = e;
  }
  *tex_out = texp;
}

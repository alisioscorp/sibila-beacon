/* Sibila® Beacon - independent recomputation of the slow hash. Copyright (c) 2026 Alisios Corporation. Licensed under the Apache License, Version 2.0. See LICENSE-APACHE.
   Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
   Contact: angel.g.munoz@alisioscorporation.com
   Own SHA-256 from FIPS 180-4: no OpenSSL and no code shared with beacon_slowhash.c. Uses the processor's SHA instructions if it has
   them; if not, it recomputes eight segments at once on each core.
   test HEX N                       prints SHA-256 applied N times to the 32 bytes HEX
   bench                            prints ns per step and the method
   verify FILE LOG2N SEGMENTS THREADS   recomputes every segment; prints OK or the first bad segment
   Build: gcc -O3 -pthread beacon_recheck_hash.c -o beacon_recheck_hash */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static const uint32_t K[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static const uint32_t H0[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
#define R(x, n) ((x) >> (n) | (x) << (32 - (n)))
static void plain(uint32_t *v, uint64_t n) {
  while (n--) { uint32_t w[64], s[8]; memcpy(w, v, 32); w[8] = 0x80000000u; memset(w + 9, 0, 24); w[15] = 256; memcpy(s, H0, 32);
    for (int i = 16; i < 64; i++) w[i] = w[i-16] + (R(w[i-15],7) ^ R(w[i-15],18) ^ w[i-15] >> 3) + w[i-7] + (R(w[i-2],17) ^ R(w[i-2],19) ^ w[i-2] >> 10);
    for (int i = 0; i < 64; i++) { uint32_t t = s[7] + (R(s[4],6) ^ R(s[4],11) ^ R(s[4],25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i], u = (R(s[0],2) ^ R(s[0],13) ^ R(s[0],22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
      s[7] = s[6]; s[6] = s[5]; s[5] = s[4]; s[4] = s[3] + t; s[3] = s[2]; s[2] = s[1]; s[1] = s[0]; s[0] = t + u; }
    for (int i = 0; i < 8; i++) v[i] = s[i] + H0[i]; } }
#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
__attribute__((target("sha,sse4.1"))) static void fast(uint32_t *v, uint64_t n) {
  const __m128i A0 = _mm_set_epi32(H0[0], H0[1], H0[4], H0[5]), C0 = _mm_set_epi32(H0[2], H0[3], H0[6], H0[7]), P2 = _mm_set_epi32(0, 0, 0, 0x80000000), P3 = _mm_set_epi32(256, 0, 0, 0);
  __m128i x = _mm_loadu_si128((void *)v), y = _mm_loadu_si128((void *)(v + 4));
  while (n--) { __m128i m[4] = {x, y, P2, P3}, a = A0, c = C0, k;
    for (int i = 0; i < 16; i++) { if (i > 3) { __m128i t = _mm_add_epi32(_mm_sha256msg1_epu32(m[i & 3], m[(i + 1) & 3]), _mm_alignr_epi8(m[(i + 3) & 3], m[(i + 2) & 3], 4)); m[i & 3] = _mm_sha256msg2_epu32(t, m[(i + 3) & 3]); }
      k = _mm_add_epi32(m[i & 3], _mm_loadu_si128((void *)(K + 4 * i))); c = _mm_sha256rnds2_epu32(c, a, k); a = _mm_sha256rnds2_epu32(a, c, _mm_shuffle_epi32(k, 0x0E)); }
    a = _mm_add_epi32(a, A0); c = _mm_add_epi32(c, C0);          /* a = F E B A, c = H G D C, from the lowest word */
    x = _mm_shuffle_epi32(_mm_unpackhi_epi64(c, a), 0x1B); y = _mm_shuffle_epi32(_mm_unpacklo_epi64(c, a), 0x1B); }
  _mm_storeu_si128((void *)v, x); _mm_storeu_si128((void *)(v + 4), y); }
static int has(void) { unsigned a, b, c, d; return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b >> 29 & 1); }
#else
static void fast(uint32_t *v, uint64_t n) { plain(v, n); }
static int has(void) { return 0; }
#endif
static int F; static void chain(uint32_t *v, uint64_t n) { F ? fast(v, n) : plain(v, n); }
/* eight independent chains at once, for processors without SHA instructions */
typedef uint32_t V __attribute__((vector_size(32)));
#define BODY(name, attr) attr static void name(V *v, uint64_t n) { V w[16], a, b, c, d, e, f, g, h; const V z = {0}; \
  while (n--) { for (int i = 0; i < 8; i++) w[i] = v[i]; w[8] = z + 0x80000000u; for (int i = 9; i < 15; i++) w[i] = z; w[15] = z + 256; \
    a = z + H0[0]; b = z + H0[1]; c = z + H0[2]; d = z + H0[3]; e = z + H0[4]; f = z + H0[5]; g = z + H0[6]; h = z + H0[7]; \
    for (int i = 0; i < 64; i++) { if (i > 15) { V p = w[(i + 1) & 15], q = w[(i + 14) & 15]; w[i & 15] += (R(p, 7) ^ R(p, 18) ^ p >> 3) + w[(i + 9) & 15] + (R(q, 17) ^ R(q, 19) ^ q >> 10); } \
      V t = h + (R(e, 6) ^ R(e, 11) ^ R(e, 25)) + (g ^ (e & (f ^ g))) + K[i] + w[i & 15], u = (R(a, 2) ^ R(a, 13) ^ R(a, 22)) + ((a & b) | (c & (a | b))); h = g; g = f; f = e; e = d + t; d = c; c = b; b = a; a = t + u; } \
    v[0] = a + H0[0]; v[1] = b + H0[1]; v[2] = c + H0[2]; v[3] = d + H0[3]; v[4] = e + H0[4]; v[5] = f + H0[5]; v[6] = g + H0[6]; v[7] = h + H0[7]; } }
BODY(wide_any, )
#if defined(__x86_64__)
BODY(wide_avx2, __attribute__((target("avx2"))))
static int avx2(void) { return __builtin_cpu_supports("avx2") && !getenv("NOAVX2"); }
#else
#define wide_avx2 wide_any
static int avx2(void) { return 0; }
#endif
static void eight(uint32_t (*v)[8], uint64_t n) { V x[8]; for (int i = 0; i < 8; i++) for (int l = 0; l < 8; l++) x[i][l] = v[l][i]; if (avx2()) wide_avx2(x, n); else wide_any(x, n); for (int i = 0; i < 8; i++) for (int l = 0; l < 8; l++) v[l][i] = x[i][l]; }
static int rd(const char *s, uint32_t *v) { for (int i = 0; i < 8; i++) if (sscanf(s + 8 * i, "%8x", v + i) != 1) return 0; return 1; }
static uint32_t (*P)[8]; static uint64_t STEP; static int S, NX, BAD = -1; static pthread_mutex_t M = PTHREAD_MUTEX_INITIALIZER;
static void *work(void *z) { for (;;) { pthread_mutex_lock(&M); int k = NX; NX += 8; pthread_mutex_unlock(&M); if (k >= S) return 0; int m = S - k < 8 ? S - k : 8; uint32_t v[8][8] = {{0}}; memcpy(v, P[k], 32 * m);
  if (F) for (int l = 0; l < m; l++) chain(v[l], STEP); else eight(v, STEP);
  for (int l = 0; l < m; l++) if (memcmp(v[l], P[k + l + 1], 32)) { pthread_mutex_lock(&M); if (BAD < 0 || k + l < BAD) BAD = k + l; pthread_mutex_unlock(&M); } } }
int main(int c, char **a) {
  F = has(); if (getenv("PLAIN")) F = 0; uint32_t v[8];
  if (c == 4 && !strcmp(a[1], "test") && rd(a[2], v)) { uint32_t y[8][8]; for (int l = 0; l < 8; l++) memcpy(y[l], v, 32); if (F) chain(v, strtoull(a[3], 0, 10)); else { eight(y, strtoull(a[3], 0, 10)); for (int l = 1; l < 8; l++) if (memcmp(y[l], y[0], 32)) return 3; memcpy(v, y[0], 32); } for (int i = 0; i < 8; i++) printf("%08x", v[i]); puts(""); return 0; }
  if (c == 2 && !strcmp(a[1], "bench")) { memcpy(v, H0, 32); struct timespec s, e; long n = 16000000; uint32_t y[8][8] = {{1}, {2}}; clock_gettime(CLOCK_MONOTONIC, &s); if (F) chain(v, n); else { eight(y, n / 8); v[0] ^= y[0][0]; } clock_gettime(CLOCK_MONOTONIC, &e); printf("%.1f %s\n", ((e.tv_sec - s.tv_sec) * 1e9 + e.tv_nsec - s.tv_nsec) / n, F ? "SHA instructions" : avx2() ? "eight chains at once, AVX2" : "eight chains at once, SSE2"); return v[0] == 1; }
  if (c != 6 || strcmp(a[1], "verify")) { fputs("usage: test HEX N | bench | verify FILE LOG2N SEGMENTS THREADS\n", stderr); return 2; }
  int g = atoi(a[3]), t = atoi(a[5]); S = atoi(a[4]); if (g < 1 || g > 50 || S < 1 || t < 1 || t > 64 || (1ULL << g) % S) return 2; STEP = (1ULL << g) / S; P = calloc(S + 1, 32); FILE *h = fopen(a[2], "r"); char l[99]; int n = 0; if (!h) return 2;
  while (fgets(l, sizeof l, h)) { if (n > S || strlen(l) != 65 || !rd(l, P[n])) { puts("BAD: file"); return 1; } n++; } if (n != S + 1) { puts("BAD: file"); return 1; }
  pthread_t T[64]; for (int i = 0; i < t; i++) pthread_create(T + i, 0, work, 0); for (int i = 0; i < t; i++) pthread_join(T[i], 0); if (BAD >= 0) { printf("BAD: segment %d\n", BAD); return 1; } puts("OK"); return 0; }

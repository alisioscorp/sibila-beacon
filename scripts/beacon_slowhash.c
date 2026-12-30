/* Sibila® Beacon - slow hash: SHA-256 applied to its own 32-byte output, in sequence, with checkpoints.
   Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
   Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
   Contact: angel.g.munoz@alisioscorporation.com
   run    FILE LOG2N SEGMENTS          FILE holds line 0 (start, hex); appends one line per segment; resumes a cut run
   verify FILE LOG2N SEGMENTS THREADS  recomputes every segment, split over threads; prints OK or the first bad segment
   bench                               checks against the library's SHA-256 and prints ns per step
   Build: cc -O2 -w beacon_slowhash.c -o beacon_slowhash -lcrypto -lpthread */
#include <openssl/sha.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static void chain(unsigned char *x, unsigned long long n) {
  SHA256_CTX i, c; unsigned char b[64] = {0}; SHA256_Init(&i); memcpy(b, x, 32); b[32] = 0x80; b[62] = 1;
  for (unsigned long long k = 0; k < n; k++) { c = i; SHA256_Transform(&c, b); for (int j = 0; j < 8; j++) { unsigned v = __builtin_bswap32(c.h[j]); memcpy(b + 4 * j, &v, 4); } }
  memcpy(x, b, 32);
}
static int unhex(const char *s, unsigned char *x) { for (int j = 0; j < 32; j++) { unsigned v; if (sscanf(s + 2 * j, "%2x", &v) != 1) return 0; x[j] = v; } return 1; }
static unsigned char (*P)[32]; static unsigned long long STEP; static int S, NEXT = 0, BAD = -1; static pthread_mutex_t M = PTHREAD_MUTEX_INITIALIZER;
static void *work(void *a) { for (;;) { pthread_mutex_lock(&M); int k = NEXT++; pthread_mutex_unlock(&M); if (k >= S) return 0; unsigned char x[32]; memcpy(x, P[k], 32); chain(x, STEP);
  if (memcmp(x, P[k + 1], 32)) { pthread_mutex_lock(&M); if (BAD < 0 || k < BAD) BAD = k; pthread_mutex_unlock(&M); } } }
static int load(const char *f) { FILE *h = fopen(f, "r"); char l[256]; int n = 0; if (!h) return -1; while (n <= S && fgets(l, sizeof l, h)) { if (strlen(l) != 65 || !unhex(l, P[n])) break; n++; } fclose(h); return n; }
int main(int c, char **v) {
  if (c == 2 && !strcmp(v[1], "bench")) { unsigned char p[32] = {7}, q[32], o[32]; memcpy(q, p, 32); for (int k = 0; k < 1000; k++) { SHA256(p, 32, o); memcpy(p, o, 32); } chain(q, 1000);
    if (memcmp(p, q, 32)) { puts("STOP: wrong result"); return 1; } struct timespec a, z; long n = 60000000; clock_gettime(CLOCK_MONOTONIC, &a); chain(q, n); clock_gettime(CLOCK_MONOTONIC, &z);
    printf("%.1f\n", ((z.tv_sec - a.tv_sec) * 1e9 + z.tv_nsec - a.tv_nsec) / n); return q[0] > 255; }
  if (c < 5) { fputs("usage: run FILE LOG2N SEGMENTS | verify FILE LOG2N SEGMENTS THREADS | bench\n", stderr); return 2; }
  int g = atoi(v[3]); S = atoi(v[4]); if (g < 1 || g > 50 || S < 1 || (1ULL << g) % S) { fputs("bad size\n", stderr); return 2; }
  STEP = (1ULL << g) / S; P = calloc(S + 1, 32); int n = load(v[2]); if (n < 1) { fputs("no start line\n", stderr); return 2; }
  if (!strcmp(v[1], "run")) { if (truncate(v[2], 65L * n)) return 2; FILE *h = fopen(v[2], "a"); unsigned char x[32]; memcpy(x, P[n - 1], 32);
    for (int k = n; k <= S; k++) { chain(x, STEP); for (int j = 0; j < 32; j++) fprintf(h, "%02x", x[j]); fputc('\n', h); fflush(h); } fclose(h); puts("DONE"); return 0; }
  if (n != S + 1) { printf("BAD: %d of %d lines\n", n, S + 1); return 1; } int t = c > 5 ? atoi(v[5]) : 1; pthread_t *T = calloc(t, sizeof *T); for (int k = 0; k < t; k++) pthread_create(T + k, 0, work, 0); for (int k = 0; k < t; k++) pthread_join(T[k], 0);
  if (BAD >= 0) { printf("BAD: segment %d\n", BAD); return 1; } puts("OK"); return 0; }

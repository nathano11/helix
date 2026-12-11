/*
 * taurus_bpe_cli.c - batch driver for the parity harness (scripts/bpe_parity.py).
 *
 *   taurus_bpe_cli <model_dir> info
 *   taurus_bpe_cli <model_dir> encode <in.bin> <out.bin> [--special] [--nfc]
 *   taurus_bpe_cli <model_dir> decode <in.bin> <out.bin> [--skip-special]
 *   taurus_bpe_cli <model_dir> nfc    <in.bin> <out.bin>          (UTF-8 records -> NFC UTF-8 records)
 *   taurus_bpe_cli <model_dir> bench  <in.bin> <iters> [--special] [--nfc]
 *
 * Record formats (little-endian u32 prefix):
 *   encode in : u32 nbytes + bytes           out: u32 nids   + nids x u32
 *   decode in : u32 nids   + nids x u32      out: u32 nbytes + bytes
 * bench prints one JSON line: {"bytes":N,"tokens":M,"seconds":S}
 */
#ifndef __USE_MINGW_ANSI_STDIO
#define __USE_MINGW_ANSI_STDIO 1 /* %zu / %lld under old mingw */
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "taurus_bpe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

static void put32(FILE *f, uint32_t v)
{
    unsigned char b[4] = { (unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24) };
    fwrite(b, 1, 4, f);
}

static int get32(FILE *f, uint32_t *v)
{
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

static double now_s(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int has_flag(int argc, char **argv, const char *f)
{
    for (int i = 4; i < argc; i++)
        if (strcmp(argv[i], f) == 0) return 1;
    return 0;
}

/* grow-on-demand encode */
static int enc_dyn(const taurus_bpe *t, const char *s, size_t n, uint32_t **buf, size_t *cap, size_t *nids, int sp)
{
    int rc = taurus_bpe_encode(t, s, n, *buf, *cap, nids, sp);
    if (rc == TAURUS_BPE_E_CAP) {
        size_t nc = *nids;
        uint32_t *nb = (uint32_t *)realloc(*buf, (nc ? nc : 1) * sizeof(uint32_t));
        if (!nb) return TAURUS_BPE_E_NOMEM;
        *buf = nb;
        *cap = nc;
        rc = taurus_bpe_encode(t, s, n, *buf, *cap, nids, sp);
    }
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> info|encode|decode|nfc|bench ...\n", argv[0]);
        return 2;
    }
    const char *cmd = argv[2];
    unsigned lf = has_flag(argc, argv, "--nfc") ? TAURUS_BPE_LOAD_NFC : 0;
    int err = 0;
    taurus_bpe *t = taurus_bpe_load_ex(argv[1], lf, &err);
    if (!t) {
        fprintf(stderr, "load failed: %s\n", taurus_bpe_strerror(err));
        return 3;
    }
    int rc = 0;
    if (strcmp(cmd, "info") == 0) {
        printf("{\"n_vocab\":%u,\"n_base\":%u,\"im_start\":%lld,\"im_end\":%lld}\n", taurus_bpe_n_vocab(t), taurus_bpe_n_base(t),
               (long long)taurus_bpe_special_id(t, "<|im_start|>"), (long long)taurus_bpe_special_id(t, "<|im_end|>"));
    } else if (strcmp(cmd, "bench") == 0 && argc >= 5) {
        FILE *in = fopen(argv[3], "rb");
        int iters = atoi(argv[4]);
        if (!in || iters < 1) { fprintf(stderr, "bad bench args\n"); taurus_bpe_free(t); return 2; }
        size_t cap_recs = 1024, nrec = 0;
        char **recs = (char **)malloc(cap_recs * sizeof(char *));
        size_t *lens = (size_t *)malloc(cap_recs * sizeof(size_t));
        uint32_t L;
        size_t total = 0;
        while (get32(in, &L)) {
            if (nrec == cap_recs) {
                cap_recs *= 2;
                recs = (char **)realloc(recs, cap_recs * sizeof(char *));
                lens = (size_t *)realloc(lens, cap_recs * sizeof(size_t));
            }
            recs[nrec] = (char *)malloc(L ? L : 1);
            if (L && fread(recs[nrec], 1, L, in) != L) break;
            lens[nrec++] = L;
            total += L;
        }
        fclose(in);
        int sp = has_flag(argc, argv, "--special") ? TAURUS_BPE_PARSE_SPECIAL : 0;
        uint32_t *buf = NULL;
        size_t cap = 0, ntok = 0;
        double t0 = now_s();
        for (int it = 0; it < iters; it++) {
            ntok = 0;
            for (size_t r = 0; r < nrec; r++) {
                size_t k = 0;
                if (enc_dyn(t, recs[r], lens[r], &buf, &cap, &k, sp)) { fprintf(stderr, "encode error\n"); return 4; }
                ntok += k;
            }
        }
        double dt = now_s() - t0;
        printf("{\"bytes\":%zu,\"tokens\":%zu,\"seconds\":%.6f}\n", total * (size_t)iters, ntok * (size_t)iters, dt);
        for (size_t r = 0; r < nrec; r++) free(recs[r]);
        free(recs); free(lens); free(buf);
    } else if ((strcmp(cmd, "encode") == 0 || strcmp(cmd, "decode") == 0 || strcmp(cmd, "nfc") == 0) && argc >= 5) {
        FILE *in = fopen(argv[3], "rb"), *out = fopen(argv[4], "wb");
        if (!in || !out) { fprintf(stderr, "cannot open files\n"); taurus_bpe_free(t); return 2; }
        int sp = has_flag(argc, argv, "--special") ? TAURUS_BPE_PARSE_SPECIAL : 0;
        int skip = has_flag(argc, argv, "--skip-special") ? TAURUS_BPE_SKIP_SPECIAL : 0;
        uint32_t L;
        char *buf = NULL, *obuf = NULL;
        size_t bcap = 0, ocap = 0;
        uint32_t *ids = NULL;
        size_t icap = 0;
        int is_enc = strcmp(cmd, "encode") == 0, is_dec = strcmp(cmd, "decode") == 0;
        while (get32(in, &L)) {
            size_t need = is_dec ? (size_t)L * 4 : (size_t)L;
            if (need > bcap) {
                free(buf);
                bcap = need * 2 + 16;
                buf = (char *)malloc(bcap);
                if (!buf) { rc = 5; break; }
            }
            if (need && fread(buf, 1, need, in) != need) { fprintf(stderr, "truncated input\n"); rc = 5; break; }
            if (is_enc) {
                size_t k = 0;
                int r = enc_dyn(t, buf, L, &ids, &icap, &k, sp);
                if (r) { fprintf(stderr, "encode rc=%d\n", r); rc = 4; break; }
                put32(out, (uint32_t)k);
                for (size_t i = 0; i < k; i++) put32(out, ids[i]);
            } else if (is_dec) {
                if (L > icap) { free(ids); icap = L * 2 + 16; ids = (uint32_t *)malloc(icap * sizeof(uint32_t)); if (!ids) { rc = 5; break; } }
                for (uint32_t i = 0; i < L; i++) {
                    unsigned char *p = (unsigned char *)buf + 4 * (size_t)i;
                    ids[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                }
                size_t k = 0;
                int r = taurus_bpe_decode(t, ids, L, obuf, ocap, &k, skip);
                if (r == TAURUS_BPE_E_CAP) {
                    free(obuf);
                    ocap = k + 16;
                    obuf = (char *)malloc(ocap);
                    if (!obuf) { rc = 5; break; }
                    r = taurus_bpe_decode(t, ids, L, obuf, ocap, &k, skip);
                }
                if (r) { fprintf(stderr, "decode rc=%d\n", r); rc = 4; break; }
                put32(out, (uint32_t)k);
                if (k) fwrite(obuf, 1, k, out);
            } else {
                size_t k = 0;
                int r = taurus_bpe_nfc(buf, L, obuf, ocap, &k);
                if (r == TAURUS_BPE_E_CAP) {
                    free(obuf);
                    ocap = k + 16;
                    obuf = (char *)malloc(ocap);
                    if (!obuf) { rc = 5; break; }
                    r = taurus_bpe_nfc(buf, L, obuf, ocap, &k);
                }
                if (r) { fprintf(stderr, "nfc rc=%d\n", r); rc = 4; break; }
                put32(out, (uint32_t)k);
                if (k) fwrite(obuf, 1, k, out);
            }
        }
        fclose(in);
        if (fclose(out) != 0) rc = rc ? rc : 6;
        free(buf); free(obuf); free(ids);
    } else {
        fprintf(stderr, "bad command/arguments\n");
        rc = 2;
    }
    taurus_bpe_free(t);
    return rc;
}

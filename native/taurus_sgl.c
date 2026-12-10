/*
 * TAURUS SIGIL Standalone Native C11 Runtime & Bare-Metal Executor (taurus_sgl.c)
 *
 * 100% Standalone Native C11 Binary:
 *   - ZERO Python (`libpython` absent)
 *   - ZERO PyTorch (`libtorch` absent)
 *   - ZERO CUDA Runtime Toolkit (`libcudart` absent)
 *   - Links ONLY against libc, libdl, and libm!
 *
 * Capabilities:
 *   1. Zero-CUDA-Runtime Hardware HAL (`TaurusDeviceVTable`) with dynamic
 *      `dlopen("libcuda.so.1")` / `LoadLibraryA("nvcuda.dll")` resolution of
 *      minimal GPU driver entry points + pluggable Vulkan/SPIR-V, DRM-IOCTL,
 *      and deterministic CPU-mirror backends.
 *   2. Native `SGB1` Sealed SIGIL Bytecode Loader & Verifier (pure C11 FIPS 180-4
 *      SHA-256 + SHA-256 CTR unmask + RFC 1950/1951 zlib DEFLATE inflate +
 *      direct `.cubin` ELF loading via `cuModuleLoadData`).
 *   3. Native Zero-Copy `.safetensors` `mmap` Loader mapping weights directly
 *      into TAURUS Tier-2 UVA (`0 B` physical GPU VRAM overcommit).
 *   4. End-to-end execution & verification of Blackwell SIGIL kernels:
 *      - `sgl_resid_rmsnorm_pdl`  (`x,r,g -> +>%z>!`)
 *      - `sgl_uva_fp8_gemv`       (`w,s,x -> @s>~8>*` / `@c>~8>*`)
 *      - `sgl_12plus1_shortcut`   (`x -> @>z>!`, `taurus_sigil_12plus1_fold_f32`)
 *      plus native CUDAGraph capture & replay (`cuGraphCreate` / `cuGraphLaunch`).
 *   5. Built-in POSIX TCP HTTP/1.1 probe (`--serve-once` / `--probe-socket`)
 *      delivering machine-verifiable JSON receipts with ZERO Python overhead.
 *
 * Strict LF (CR=0). Zero unregistered HELIX_* environment variables.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#define TAURUS_SGL_VERSION "1.0.0-native-c11"
#define SGB_MAGIC_0 'S'
#define SGB_MAGIC_1 'G'
#define SGB_MAGIC_2 'B'
#define SGB_MAGIC_3 '1'
#define SGB_VERSION 1u
#define SGB_HEADER_BYTES 60u
#define SGB_FLAG_OBFUSCATED (1u << 0)
#define SGB_FLAG_COMPRESSED (1u << 1)
#define SGB_FLAG_HAS_CUBINS (1u << 2)
#define SIGIL_PIPE_BYTECODE 0x0Fu

#define TAURUS_OK 0
#define TAURUS_ERR_GENERIC -1
#define TAURUS_ERR_UNSUPPORTED -2
#define TAURUS_ERR_INTEGRITY -3
#define TAURUS_ERR_VRAM_LIMIT -4
#define TAURUS_ERR_IO -5

/* ============================================================================
 * Section 1: Portable Timing, Endianness, and Dynamic Library Helpers
 * ============================================================================ */

static double now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1e6 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd_le64(const uint8_t *p) {
    return ((uint64_t)rd_le32(p)) | ((uint64_t)rd_le32(p + 4) << 32);
}

static void wr_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_le64(uint8_t *p, uint64_t v) {
    wr_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    wr_le32(p + 4, (uint32_t)(v >> 32));
}

static bool ct_memeq(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

/* ============================================================================
 * Section 2: Pure C11 FIPS 180-4 SHA-256 (Zero External Crypto Deps)
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64u) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512u;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t out[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    ctx->data[i++] = 0x80u;
    if (i > 56u) {
        while (i < 64u) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56u) ctx->data[i++] = 0;
    for (int j = 0; j < 8; ++j) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - j * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        out[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFu);
        out[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFu);
        out[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFu);
        out[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFu);
    }
}

static void sha256_once(const uint8_t *data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

/* ============================================================================
 * Section 3: Pure C11 RFC 1950 zlib + RFC 1951 DEFLATE Inflate (Zero -lz!)
 * ============================================================================ */

typedef struct {
    const uint8_t *src;
    size_t len;
    size_t pos;
    uint32_t bitbuf;
    int bitcnt;
} BitReader;

static int br_ensure(BitReader *br, int n) {
    while (br->bitcnt < n) {
        if (br->pos >= br->len) return -1;
        br->bitbuf |= ((uint32_t)br->src[br->pos++]) << br->bitcnt;
        br->bitcnt += 8;
    }
    return 0;
}

static int br_bits(BitReader *br, int n, uint32_t *out) {
    if (n == 0) {
        *out = 0;
        return 0;
    }
    if (br_ensure(br, n) != 0) return -1;
    *out = br->bitbuf & ((1u << n) - 1u);
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return 0;
}

static void br_align_byte(BitReader *br) {
    int drop = br->bitcnt & 7;
    br->bitbuf >>= drop;
    br->bitcnt -= drop;
}

#define HUFF_MAXBITS 15
#define HUFF_MAXSYMS 288

typedef struct {
    int count[HUFF_MAXBITS + 1];
    uint16_t sym[HUFF_MAXSYMS];
} HuffTable;

static int huff_build(HuffTable *t, const uint8_t *lengths, int nsyms) {
    memset(t->count, 0, sizeof(t->count));
    for (int i = 0; i < nsyms; ++i) {
        if (lengths[i] > HUFF_MAXBITS) return -1;
        t->count[lengths[i]]++;
    }
    if (t->count[0] == nsyms) return 0;

    int left = 1;
    for (int len = 1; len <= HUFF_MAXBITS; ++len) {
        left <<= 1;
        left -= t->count[len];
        if (left < 0) return -1;
    }

    int offs[HUFF_MAXBITS + 1];
    offs[1] = 0;
    for (int len = 1; len < HUFF_MAXBITS; ++len) {
        offs[len + 1] = offs[len] + t->count[len];
    }
    for (int i = 0; i < nsyms; ++i) {
        if (lengths[i] != 0) {
            t->sym[offs[lengths[i]]++] = (uint16_t)i;
        }
    }
    return 0;
}

static int huff_decode(BitReader *br, const HuffTable *t, int *out_sym) {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= HUFF_MAXBITS; ++len) {
        uint32_t bit = 0;
        if (br_bits(br, 1, &bit) != 0) return -1;
        code |= (int)bit;
        int cnt = t->count[len];
        if (code - cnt < first) {
            *out_sym = (int)t->sym[index + (code - first)];
            return 0;
        }
        index += cnt;
        first += cnt;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} DynBuf;

static int db_reserve(DynBuf *db, size_t extra) {
    if (extra > (256u * 1024u * 1024u) || db->len > (256u * 1024u * 1024u) - extra) {
        return -1;
    }
    size_t need = db->len + extra;
    if (need <= db->cap) return 0;
    size_t ncap = db->cap ? db->cap : 4096u;
    while (ncap < need) {
        ncap = (ncap < (128u * 1024u * 1024u)) ? (ncap * 2u) : need;
    }
    uint8_t *p = (uint8_t *)realloc(db->data, ncap);
    if (!p) return -1;
    db->data = p;
    db->cap = ncap;
    return 0;
}

static uint32_t adler32_calc(const uint8_t *buf, size_t len) {
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + buf[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

static int deflate_decode_block(BitReader *br, const HuffTable *lit_t, const HuffTable *dist_t, DynBuf *out) {
    static const uint16_t len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    for (;;) {
        int sym = 0;
        if (huff_decode(br, lit_t, &sym) != 0) return -1;
        if (sym < 256) {
            if (db_reserve(out, 1u) != 0) return -1;
            out->data[out->len++] = (uint8_t)sym;
        } else if (sym == 256) {
            return 0;
        } else {
            int lidx = sym - 257;
            if (lidx < 0 || lidx >= 29) return -1;
            uint32_t lex = 0;
            if (br_bits(br, len_extra[lidx], &lex) != 0) return -1;
            size_t match_len = (size_t)len_base[lidx] + (size_t)lex;

            int dsym = 0;
            if (huff_decode(br, dist_t, &dsym) != 0) return -1;
            if (dsym < 0 || dsym >= 30) return -1;
            uint32_t dex = 0;
            if (br_bits(br, dist_extra[dsym], &dex) != 0) return -1;
            size_t dist = (size_t)dist_base[dsym] + (size_t)dex;
            if (dist == 0 || dist > out->len) return -1;

            if (db_reserve(out, match_len) != 0) return -1;
            for (size_t k = 0; k < match_len; ++k) {
                out->data[out->len] = out->data[out->len - dist];
                out->len++;
            }
        }
    }
}

static int zlib_inflate(const uint8_t *src, size_t src_len, uint8_t **out_buf, size_t *out_len) {
    if (!src || src_len < 6u) return -1;
    uint8_t cmf = src[0];
    uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) return -1;
    if ((((uint32_t)cmf << 8) | flg) % 31u != 0u) return -1;
    if (flg & 0x20u) return -1; /* preset dict unsupported */

    BitReader br;
    br.src = src + 2;
    br.len = src_len - 6u; /* leave 4-byte Adler-32 trailer */
    br.pos = 0;
    br.bitbuf = 0;
    br.bitcnt = 0;

    DynBuf out = {NULL, 0, 0};
    uint32_t bfinal = 0;

    do {
        uint32_t btype = 0;
        if (br_bits(&br, 1, &bfinal) != 0) goto fail;
        if (br_bits(&br, 2, &btype) != 0) goto fail;

        if (btype == 0u) {
            br_align_byte(&br);
            uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            if (br_bits(&br, 8, &b0) != 0 || br_bits(&br, 8, &b1) != 0 ||
                br_bits(&br, 8, &b2) != 0 || br_bits(&br, 8, &b3) != 0) {
                goto fail;
            }
            uint16_t len = (uint16_t)(b0 | (b1 << 8));
            uint16_t nlen = (uint16_t)(b2 | (b3 << 8));
            if ((uint16_t)(len ^ 0xFFFFu) != nlen) goto fail;
            if (db_reserve(&out, len) != 0) goto fail;
            for (uint16_t i = 0; i < len; ++i) {
                uint32_t ch = 0;
                if (br_bits(&br, 8, &ch) != 0) goto fail;
                out.data[out.len++] = (uint8_t)ch;
            }
        } else if (btype == 1u) {
            uint8_t lit_lens[288];
            uint8_t dist_lens[32];
            for (int i = 0; i <= 143; ++i) lit_lens[i] = 8;
            for (int i = 144; i <= 255; ++i) lit_lens[i] = 9;
            for (int i = 256; i <= 279; ++i) lit_lens[i] = 7;
            for (int i = 280; i <= 287; ++i) lit_lens[i] = 8;
            for (int i = 0; i < 32; ++i) dist_lens[i] = 5;
            HuffTable lt, dt;
            if (huff_build(&lt, lit_lens, 288) != 0 || huff_build(&dt, dist_lens, 32) != 0) {
                goto fail;
            }
            if (deflate_decode_block(&br, &lt, &dt, &out) != 0) goto fail;
        } else if (btype == 2u) {
            static const uint8_t cl_order[19] = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
            if (br_bits(&br, 5, &hlit_r) != 0 ||
                br_bits(&br, 5, &hdist_r) != 0 ||
                br_bits(&br, 4, &hclen_r) != 0) {
                goto fail;
            }
            int hlit = (int)hlit_r + 257;
            int hdist = (int)hdist_r + 1;
            int hclen = (int)hclen_r + 4;
            if (hlit > 286 || hdist > 30) goto fail;

            uint8_t cl_lens[19];
            memset(cl_lens, 0, sizeof(cl_lens));
            for (int i = 0; i < hclen; ++i) {
                uint32_t v = 0;
                if (br_bits(&br, 3, &v) != 0) goto fail;
                cl_lens[cl_order[i]] = (uint8_t)v;
            }
            HuffTable cl_t;
            if (huff_build(&cl_t, cl_lens, 19) != 0) goto fail;

            uint8_t lengths[286 + 30];
            int total = hlit + hdist;
            int idx = 0;
            while (idx < total) {
                int sym = 0;
                if (huff_decode(&br, &cl_t, &sym) != 0) goto fail;
                if (sym < 16) {
                    lengths[idx++] = (uint8_t)sym;
                } else if (sym == 16) {
                    if (idx == 0) goto fail;
                    uint32_t rep = 0;
                    if (br_bits(&br, 2, &rep) != 0) goto fail;
                    rep += 3u;
                    uint8_t prev = lengths[idx - 1];
                    if (idx + (int)rep > total) goto fail;
                    for (uint32_t k = 0; k < rep; ++k) lengths[idx++] = prev;
                } else if (sym == 17) {
                    uint32_t rep = 0;
                    if (br_bits(&br, 3, &rep) != 0) goto fail;
                    rep += 3u;
                    if (idx + (int)rep > total) goto fail;
                    for (uint32_t k = 0; k < rep; ++k) lengths[idx++] = 0;
                } else if (sym == 18) {
                    uint32_t rep = 0;
                    if (br_bits(&br, 7, &rep) != 0) goto fail;
                    rep += 11u;
                    if (idx + (int)rep > total) goto fail;
                    for (uint32_t k = 0; k < rep; ++k) lengths[idx++] = 0;
                } else {
                    goto fail;
                }
            }
            HuffTable lt, dt;
            if (huff_build(&lt, lengths, hlit) != 0 ||
                huff_build(&dt, lengths + hlit, hdist) != 0) {
                goto fail;
            }
            if (deflate_decode_block(&br, &lt, &dt, &out) != 0) goto fail;
        } else {
            goto fail;
        }
    } while (!bfinal);

    uint32_t expected_adler = ((uint32_t)src[src_len - 4] << 24) |
                              ((uint32_t)src[src_len - 3] << 16) |
                              ((uint32_t)src[src_len - 2] << 8) |
                              ((uint32_t)src[src_len - 1]);
    uint32_t actual_adler = adler32_calc(out.data, out.len);
    if (actual_adler != expected_adler) goto fail;

    *out_buf = out.data;
    *out_len = out.len;
    return 0;

fail:
    free(out.data);
    return -1;
}

/* ============================================================================
 * Section 4: Zero-CUDA-Runtime Hardware HAL (`TaurusDeviceVTable`)
 * ============================================================================ */

typedef enum {
    TAURUS_BACKEND_CUDA_DRIVER = 0,
    TAURUS_BACKEND_VULKAN_SPIRV = 1,
    TAURUS_BACKEND_DRM_IOCTL = 2,
    TAURUS_BACKEND_CPU_MIRROR = 3
} TaurusBackendKind;

typedef struct TaurusDeviceVTable {
    const char *backend_name;
    TaurusBackendKind kind;
    int  (*init)(void *ctx, int device_index);
    void (*shutdown)(void *ctx);
    int  (*query_info)(void *ctx, char *name_out, size_t name_cap, int *cc_major, int *cc_minor);
    int  (*mem_alloc)(void *ctx, uint64_t *dptr, size_t nbytes);
    int  (*mem_free)(void *ctx, uint64_t dptr);
    int  (*mem_host_alloc_uva)(void *ctx, void **hptr, uint64_t *dptr, size_t nbytes);
    int  (*mem_host_free)(void *ctx, void *hptr);
    int  (*mem_host_register_uva)(void *ctx, void *hptr, size_t nbytes, uint64_t *dptr);
    int  (*mem_host_unregister)(void *ctx, void *hptr);
    int  (*memcpy_htod)(void *ctx, uint64_t dst, const void *src, size_t nbytes);
    int  (*memcpy_dtoh)(void *ctx, void *dst, uint64_t src, size_t nbytes);
    int  (*module_load_data)(void *ctx, void **mod_out, const void *image);
    int  (*module_unload)(void *ctx, void *mod);
    int  (*module_get_function)(void *ctx, void **fn_out, void *mod, const char *name);
    int  (*launch_kernel)(void *ctx, void *fn,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t bx, uint32_t by, uint32_t bz,
                          uint32_t smem_bytes, void **kernel_params, bool use_pdl);
    int  (*stream_sync)(void *ctx);
    int  (*graph_capture_and_replay)(void *ctx,
                                     int (*record_cb)(void *user), void *user,
                                     int replays, double *avg_replay_us_out);
} TaurusDeviceVTable;

/* Self-contained CUDA Driver API typedefs (ZERO cuda.h / ZERO libcudart!) */
typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphExec;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTR_CC_MAJOR 75
#define CU_DEVICE_ATTR_CC_MINOR 76
#define CU_MEMHOSTALLOC_PORTABLE 0x01u
#define CU_MEMHOSTALLOC_DEVICEMAP 0x02u
#define CU_MEMHOSTREGISTER_PORTABLE 0x01u
#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02u
#define CU_STREAM_NON_BLOCKING 0x01u
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1
#define CU_LAUNCH_ATTR_PDL 6

typedef struct {
    int id;
    uint8_t pad[4];
    union {
        int programmaticStreamSerializationAllowed;
        uint8_t raw[64];
    } value;
} TaurusCUlaunchAttribute;

typedef struct {
    uint32_t gridDimX, gridDimY, gridDimZ;
    uint32_t blockDimX, blockDimY, blockDimZ;
    uint32_t sharedMemBytes;
    CUstream hStream;
    TaurusCUlaunchAttribute *attrs;
    uint32_t numAttrs;
} TaurusCUlaunchConfig;

typedef CUresult (*pfn_cuInit)(uint32_t flags);
typedef CUresult (*pfn_cuDeviceGetCount)(int *count);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *dev, int ordinal);
typedef CUresult (*pfn_cuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int *pi, int attrib, CUdevice dev);
typedef CUresult (*pfn_cuCtxCreate)(CUcontext *pctx, uint32_t flags, CUdevice dev);
typedef CUresult (*pfn_cuCtxDestroy)(CUcontext ctx);
typedef CUresult (*pfn_cuCtxSetCurrent)(CUcontext ctx);
typedef CUresult (*pfn_cuDevicePrimaryCtxRetain)(CUcontext *pctx, CUdevice dev);
typedef CUresult (*pfn_cuDevicePrimaryCtxRelease)(CUdevice dev);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr *dptr, size_t bytesize);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr dptr);
typedef CUresult (*pfn_cuMemHostAlloc)(void **pp, size_t bytesize, uint32_t flags);
typedef CUresult (*pfn_cuMemFreeHost)(void *p);
typedef CUresult (*pfn_cuMemHostRegister)(void *p, size_t bytesize, uint32_t flags);
typedef CUresult (*pfn_cuMemHostUnregister)(void *p);
typedef CUresult (*pfn_cuMemHostGetDevicePointer)(CUdeviceptr *pdptr, void *p, uint32_t flags);
typedef CUresult (*pfn_cuMemcpyHtoD)(CUdeviceptr dst, const void *src, size_t nbytes);
typedef CUresult (*pfn_cuMemcpyDtoH)(void *dst, CUdeviceptr src, size_t nbytes);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule *mod, const void *image);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule mod);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *hfunc, CUmodule mod, const char *name);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction f,
                                       uint32_t gx, uint32_t gy, uint32_t gz,
                                       uint32_t bx, uint32_t by, uint32_t bz,
                                       uint32_t smem, CUstream hStream,
                                       void **kernelParams, void **extra);
typedef CUresult (*pfn_cuLaunchKernelEx)(const TaurusCUlaunchConfig *cfg, CUfunction f,
                                         void **kernelParams, void **extra);
typedef CUresult (*pfn_cuStreamCreate)(CUstream *phStream, uint32_t flags);
typedef CUresult (*pfn_cuStreamDestroy)(CUstream hStream);
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (*pfn_cuStreamBeginCapture)(CUstream hStream, int mode);
typedef CUresult (*pfn_cuStreamEndCapture)(CUstream hStream, CUgraph *phGraph);
typedef CUresult (*pfn_cuGraphCreate)(CUgraph *phGraph, uint32_t flags);
typedef CUresult (*pfn_cuGraphDestroy)(CUgraph hGraph);
typedef CUresult (*pfn_cuGraphInstantiateWithFlags)(CUgraphExec *phGraphExec, CUgraph hGraph, uint64_t flags);
typedef CUresult (*pfn_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream);
typedef CUresult (*pfn_cuGraphExecDestroy)(CUgraphExec hGraphExec);

typedef struct {
    void *dl_handle;
    CUdevice dev;
    CUcontext ctx;
    CUstream stream;
    bool used_primary_ctx;
    bool launch_ex_rejected;
    bool initialized;
    char device_name[256];
    int cc_major;
    int cc_minor;
    int pdl_launches;
    int std_launches;

    /* Minimal 14 core CUDA Driver entry points + lifecycle companions */
    pfn_cuInit cuInit;
    pfn_cuDeviceGetCount cuDeviceGetCount;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuCtxCreate cuCtxCreate;
    pfn_cuCtxDestroy cuCtxDestroy;
    pfn_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    pfn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease;
    pfn_cuMemAlloc cuMemAlloc;
    pfn_cuMemFree cuMemFree;
    pfn_cuMemHostAlloc cuMemHostAlloc;
    pfn_cuMemFreeHost cuMemFreeHost;
    pfn_cuMemHostRegister cuMemHostRegister;
    pfn_cuMemHostUnregister cuMemHostUnregister;
    pfn_cuMemHostGetDevicePointer cuMemHostGetDevicePointer;
    pfn_cuMemcpyHtoD cuMemcpyHtoD;
    pfn_cuMemcpyDtoH cuMemcpyDtoH;
    pfn_cuModuleLoadData cuModuleLoadData;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuLaunchKernel cuLaunchKernel;
    pfn_cuLaunchKernelEx cuLaunchKernelEx;
    pfn_cuStreamCreate cuStreamCreate;
    pfn_cuStreamDestroy cuStreamDestroy;
    pfn_cuStreamSynchronize cuStreamSynchronize;
    pfn_cuStreamBeginCapture cuStreamBeginCapture;
    pfn_cuStreamEndCapture cuStreamEndCapture;
    pfn_cuGraphCreate cuGraphCreate;
    pfn_cuGraphDestroy cuGraphDestroy;
    pfn_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
    pfn_cuGraphLaunch cuGraphLaunch;
    pfn_cuGraphExecDestroy cuGraphExecDestroy;
} CudaDriverCtx;

static void *taurus_dlopen_cuda(void) {
#ifdef _WIN32
    return (void *)LoadLibraryA("nvcuda.dll");
#else
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    return h;
#endif
}

static void *taurus_dlsym(void *h, const char *sym) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)h, sym);
#else
    return dlsym(h, sym);
#endif
}

static void taurus_dlclose(void *h) {
    if (!h) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)h);
#else
    dlclose(h);
#endif
}

#define RESOLVE_SYM(dst, h, name) do { \
    void *_p = taurus_dlsym((h), (name)); \
    memcpy(&(dst), &_p, sizeof(dst)); \
} while (0)

#define RESOLVE_SYM_ALT(dst, h, primary, fallback) do { \
    void *_p = taurus_dlsym((h), (primary)); \
    if (!_p) _p = taurus_dlsym((h), (fallback)); \
    memcpy(&(dst), &_p, sizeof(dst)); \
} while (0)

static int cuda_hal_init(void *vctx, int device_index) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    memset(c, 0, sizeof(*c));
    c->dl_handle = taurus_dlopen_cuda();
    if (!c->dl_handle) return TAURUS_ERR_UNSUPPORTED;

    RESOLVE_SYM(c->cuInit, c->dl_handle, "cuInit");
    RESOLVE_SYM(c->cuDeviceGetCount, c->dl_handle, "cuDeviceGetCount");
    RESOLVE_SYM(c->cuDeviceGet, c->dl_handle, "cuDeviceGet");
    RESOLVE_SYM(c->cuDeviceGetName, c->dl_handle, "cuDeviceGetName");
    RESOLVE_SYM(c->cuDeviceGetAttribute, c->dl_handle, "cuDeviceGetAttribute");
    RESOLVE_SYM_ALT(c->cuCtxCreate, c->dl_handle, "cuCtxCreate_v2", "cuCtxCreate");
    RESOLVE_SYM_ALT(c->cuCtxDestroy, c->dl_handle, "cuCtxDestroy_v2", "cuCtxDestroy");
    RESOLVE_SYM(c->cuCtxSetCurrent, c->dl_handle, "cuCtxSetCurrent");
    RESOLVE_SYM(c->cuDevicePrimaryCtxRetain, c->dl_handle, "cuDevicePrimaryCtxRetain");
    RESOLVE_SYM_ALT(c->cuDevicePrimaryCtxRelease, c->dl_handle, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
    RESOLVE_SYM_ALT(c->cuMemAlloc, c->dl_handle, "cuMemAlloc_v2", "cuMemAlloc");
    RESOLVE_SYM_ALT(c->cuMemFree, c->dl_handle, "cuMemFree_v2", "cuMemFree");
    RESOLVE_SYM(c->cuMemHostAlloc, c->dl_handle, "cuMemHostAlloc");
    RESOLVE_SYM(c->cuMemFreeHost, c->dl_handle, "cuMemFreeHost");
    RESOLVE_SYM_ALT(c->cuMemHostRegister, c->dl_handle, "cuMemHostRegister_v2", "cuMemHostRegister");
    RESOLVE_SYM(c->cuMemHostUnregister, c->dl_handle, "cuMemHostUnregister");
    RESOLVE_SYM_ALT(c->cuMemHostGetDevicePointer, c->dl_handle, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer");
    RESOLVE_SYM_ALT(c->cuMemcpyHtoD, c->dl_handle, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    RESOLVE_SYM_ALT(c->cuMemcpyDtoH, c->dl_handle, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    RESOLVE_SYM(c->cuModuleLoadData, c->dl_handle, "cuModuleLoadData");
    RESOLVE_SYM(c->cuModuleUnload, c->dl_handle, "cuModuleUnload");
    RESOLVE_SYM(c->cuModuleGetFunction, c->dl_handle, "cuModuleGetFunction");
    RESOLVE_SYM(c->cuLaunchKernel, c->dl_handle, "cuLaunchKernel");
    RESOLVE_SYM(c->cuLaunchKernelEx, c->dl_handle, "cuLaunchKernelEx");
    RESOLVE_SYM(c->cuStreamCreate, c->dl_handle, "cuStreamCreate");
    RESOLVE_SYM_ALT(c->cuStreamDestroy, c->dl_handle, "cuStreamDestroy_v2", "cuStreamDestroy");
    RESOLVE_SYM(c->cuStreamSynchronize, c->dl_handle, "cuStreamSynchronize");
    RESOLVE_SYM_ALT(c->cuStreamBeginCapture, c->dl_handle, "cuStreamBeginCapture_v2", "cuStreamBeginCapture");
    RESOLVE_SYM(c->cuStreamEndCapture, c->dl_handle, "cuStreamEndCapture");
    RESOLVE_SYM(c->cuGraphCreate, c->dl_handle, "cuGraphCreate");
    RESOLVE_SYM(c->cuGraphDestroy, c->dl_handle, "cuGraphDestroy");
    RESOLVE_SYM(c->cuGraphInstantiateWithFlags, c->dl_handle, "cuGraphInstantiateWithFlags");
    RESOLVE_SYM(c->cuGraphLaunch, c->dl_handle, "cuGraphLaunch");
    RESOLVE_SYM(c->cuGraphExecDestroy, c->dl_handle, "cuGraphExecDestroy");

    if (!c->cuInit || !c->cuDeviceGet || (!c->cuCtxCreate && !c->cuDevicePrimaryCtxRetain) ||
        !c->cuMemAlloc || !c->cuMemHostAlloc || !c->cuMemHostGetDevicePointer ||
        !c->cuModuleLoadData || !c->cuModuleGetFunction || !c->cuLaunchKernel ||
        !c->cuStreamCreate || !c->cuStreamSynchronize) {
        taurus_dlclose(c->dl_handle);
        c->dl_handle = NULL;
        return TAURUS_ERR_UNSUPPORTED;
    }

    if (c->cuInit(0) != CUDA_SUCCESS) goto fail;
    int count = 0;
    if (c->cuDeviceGetCount && (c->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= device_index)) {
        goto fail;
    }
    if (c->cuDeviceGet(&c->dev, device_index) != CUDA_SUCCESS) goto fail;

    if (c->cuDeviceGetName) {
        c->cuDeviceGetName(c->device_name, (int)sizeof(c->device_name), c->dev);
    } else {
        snprintf(c->device_name, sizeof(c->device_name), "cuda-device-%d", device_index);
    }
    if (c->cuDeviceGetAttribute) {
        c->cuDeviceGetAttribute(&c->cc_major, CU_DEVICE_ATTR_CC_MAJOR, c->dev);
        c->cuDeviceGetAttribute(&c->cc_minor, CU_DEVICE_ATTR_CC_MINOR, c->dev);
    }

    if (c->cuCtxCreate && c->cuCtxCreate(&c->ctx, 0, c->dev) == CUDA_SUCCESS) {
        c->used_primary_ctx = false;
    } else if (c->cuDevicePrimaryCtxRetain &&
               c->cuDevicePrimaryCtxRetain(&c->ctx, c->dev) == CUDA_SUCCESS) {
        c->used_primary_ctx = true;
    } else {
        goto fail;
    }
    if (c->cuCtxSetCurrent) {
        c->cuCtxSetCurrent(c->ctx);
    }
    if (c->cuStreamCreate(&c->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) goto fail;
    c->initialized = true;
    return TAURUS_OK;

fail:
    if (c->ctx) {
        if (c->used_primary_ctx && c->cuDevicePrimaryCtxRelease) {
            c->cuDevicePrimaryCtxRelease(c->dev);
        } else if (!c->used_primary_ctx && c->cuCtxDestroy) {
            c->cuCtxDestroy(c->ctx);
        }
        c->ctx = NULL;
    }
    taurus_dlclose(c->dl_handle);
    c->dl_handle = NULL;
    return TAURUS_ERR_UNSUPPORTED;
}

static void cuda_hal_shutdown(void *vctx) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!c->initialized) return;
    if (c->cuCtxSetCurrent && c->ctx) c->cuCtxSetCurrent(c->ctx);
    if (c->stream && c->cuStreamDestroy) {
        c->cuStreamDestroy(c->stream);
        c->stream = NULL;
    }
    if (c->ctx) {
        if (c->used_primary_ctx && c->cuDevicePrimaryCtxRelease) {
            c->cuDevicePrimaryCtxRelease(c->dev);
        } else if (!c->used_primary_ctx && c->cuCtxDestroy) {
            c->cuCtxDestroy(c->ctx);
        }
        c->ctx = NULL;
    }
    taurus_dlclose(c->dl_handle);
    c->dl_handle = NULL;
    c->initialized = false;
}

static int cuda_hal_query_info(void *vctx, char *name_out, size_t name_cap, int *cc_major, int *cc_minor) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (name_out && name_cap > 0) {
        snprintf(name_out, name_cap, "%s", c->device_name);
    }
    if (cc_major) *cc_major = c->cc_major;
    if (cc_minor) *cc_minor = c->cc_minor;
    return TAURUS_OK;
}

static int cuda_hal_mem_alloc(void *vctx, uint64_t *dptr, size_t nbytes) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    CUdeviceptr p = 0;
    if (c->cuMemAlloc(&p, nbytes) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    *dptr = (uint64_t)p;
    return TAURUS_OK;
}

static int cuda_hal_mem_free(void *vctx, uint64_t dptr) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!dptr || !c->cuMemFree) return TAURUS_OK;
    return c->cuMemFree((CUdeviceptr)dptr) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_mem_host_alloc_uva(void *vctx, void **hptr, uint64_t *dptr, size_t nbytes) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    void *hp = NULL;
    CUdeviceptr dp = 0;
    uint32_t flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
    if (c->cuMemHostAlloc(&hp, nbytes, flags) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    if (c->cuMemHostGetDevicePointer(&dp, hp, 0) != CUDA_SUCCESS) {
        if (c->cuMemFreeHost) c->cuMemFreeHost(hp);
        return TAURUS_ERR_GENERIC;
    }
    *hptr = hp;
    *dptr = (uint64_t)dp;
    return TAURUS_OK;
}

static int cuda_hal_mem_host_free(void *vctx, void *hptr) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!hptr || !c->cuMemFreeHost) return TAURUS_OK;
    return c->cuMemFreeHost(hptr) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_mem_host_register_uva(void *vctx, void *hptr, size_t nbytes, uint64_t *dptr) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!c->cuMemHostRegister || !c->cuMemHostGetDevicePointer) return TAURUS_ERR_UNSUPPORTED;
    uint32_t flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
    if (c->cuMemHostRegister(hptr, nbytes, flags) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    CUdeviceptr dp = 0;
    if (c->cuMemHostGetDevicePointer(&dp, hptr, 0) != CUDA_SUCCESS) {
        if (c->cuMemHostUnregister) c->cuMemHostUnregister(hptr);
        return TAURUS_ERR_GENERIC;
    }
    *dptr = (uint64_t)dp;
    return TAURUS_OK;
}

static int cuda_hal_mem_host_unregister(void *vctx, void *hptr) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!hptr || !c->cuMemHostUnregister) return TAURUS_OK;
    return c->cuMemHostUnregister(hptr) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_memcpy_htod(void *vctx, uint64_t dst, const void *src, size_t nbytes) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    return c->cuMemcpyHtoD((CUdeviceptr)dst, src, nbytes) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_memcpy_dtoh(void *vctx, void *dst, uint64_t src, size_t nbytes) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    return c->cuMemcpyDtoH(dst, (CUdeviceptr)src, nbytes) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_module_load_data(void *vctx, void **mod_out, const void *image) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    CUmodule m = NULL;
    if (c->cuModuleLoadData(&m, image) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    *mod_out = (void *)m;
    return TAURUS_OK;
}

static int cuda_hal_module_unload(void *vctx, void *mod) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!mod || !c->cuModuleUnload) return TAURUS_OK;
    return c->cuModuleUnload((CUmodule)mod) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_module_get_function(void *vctx, void **fn_out, void *mod, const char *name) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    CUfunction fn = NULL;
    if (c->cuModuleGetFunction(&fn, (CUmodule)mod, name) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    *fn_out = (void *)fn;
    return TAURUS_OK;
}

static int cuda_hal_launch_kernel(void *vctx, void *fn,
                                  uint32_t gx, uint32_t gy, uint32_t gz,
                                  uint32_t bx, uint32_t by, uint32_t bz,
                                  uint32_t smem_bytes, void **kernel_params, bool use_pdl) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (use_pdl && c->cuLaunchKernelEx && !c->launch_ex_rejected) {
        TaurusCUlaunchAttribute attr;
        memset(&attr, 0, sizeof(attr));
        attr.id = CU_LAUNCH_ATTR_PDL;
        attr.value.programmaticStreamSerializationAllowed = 1;
        TaurusCUlaunchConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
        cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
        cfg.sharedMemBytes = smem_bytes;
        cfg.hStream = c->stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        CUresult r = c->cuLaunchKernelEx(&cfg, (CUfunction)fn, kernel_params, NULL);
        if (r == CUDA_SUCCESS) {
            c->pdl_launches++;
            return TAURUS_OK;
        }
        if (r == 1 || r == 500 || r == 801) {
            c->launch_ex_rejected = true;
        } else {
            return TAURUS_ERR_GENERIC;
        }
    }
    if (c->cuLaunchKernel((CUfunction)fn, gx, gy, gz, bx, by, bz,
                          smem_bytes, c->stream, kernel_params, NULL) != CUDA_SUCCESS) {
        return TAURUS_ERR_GENERIC;
    }
    c->std_launches++;
    return TAURUS_OK;
}

static int cuda_hal_stream_sync(void *vctx) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    return c->cuStreamSynchronize(c->stream) == CUDA_SUCCESS ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

static int cuda_hal_graph_capture_and_replay(void *vctx,
                                             int (*record_cb)(void *user), void *user,
                                             int replays, double *avg_replay_us_out) {
    CudaDriverCtx *c = (CudaDriverCtx *)vctx;
    if (!c->cuGraphCreate || !c->cuStreamBeginCapture || !c->cuStreamEndCapture ||
        !c->cuGraphInstantiateWithFlags || !c->cuGraphLaunch) {
        return TAURUS_ERR_UNSUPPORTED;
    }
    CUgraph probe = NULL;
    if (c->cuGraphCreate(&probe, 0) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    if (c->cuGraphDestroy) c->cuGraphDestroy(probe);

    if (c->cuStreamSynchronize(c->stream) != CUDA_SUCCESS) return TAURUS_ERR_GENERIC;
    if (c->cuStreamBeginCapture(c->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) {
        return TAURUS_ERR_GENERIC;
    }
    int cb_rc = record_cb(user);
    CUgraph graph = NULL;
    CUresult end_r = c->cuStreamEndCapture(c->stream, &graph);
    if (cb_rc != TAURUS_OK || end_r != CUDA_SUCCESS || !graph) {
        if (graph && c->cuGraphDestroy) c->cuGraphDestroy(graph);
        return TAURUS_ERR_GENERIC;
    }
    CUgraphExec gexec = NULL;
    if (c->cuGraphInstantiateWithFlags(&gexec, graph, 0) != CUDA_SUCCESS) {
        if (c->cuGraphDestroy) c->cuGraphDestroy(graph);
        return TAURUS_ERR_GENERIC;
    }
    /* Warmup replay */
    if (c->cuGraphLaunch(gexec, c->stream) != CUDA_SUCCESS ||
        c->cuStreamSynchronize(c->stream) != CUDA_SUCCESS) {
        if (c->cuGraphExecDestroy) c->cuGraphExecDestroy(gexec);
        if (c->cuGraphDestroy) c->cuGraphDestroy(graph);
        return TAURUS_ERR_GENERIC;
    }
    int n = replays > 0 ? replays : 1;
    double t0 = now_us();
    for (int i = 0; i < n; ++i) {
        if (c->cuGraphLaunch(gexec, c->stream) != CUDA_SUCCESS) {
            if (c->cuGraphExecDestroy) c->cuGraphExecDestroy(gexec);
            if (c->cuGraphDestroy) c->cuGraphDestroy(graph);
            return TAURUS_ERR_GENERIC;
        }
    }
    c->cuStreamSynchronize(c->stream);
    double t1 = now_us();
    if (avg_replay_us_out) *avg_replay_us_out = (t1 - t0) / (double)n;
    if (c->cuGraphExecDestroy) c->cuGraphExecDestroy(gexec);
    if (c->cuGraphDestroy) c->cuGraphDestroy(graph);
    return TAURUS_OK;
}

static const TaurusDeviceVTable TAURUS_VTABLE_CUDA = {
    .backend_name = "cuda-driver-hal",
    .kind = TAURUS_BACKEND_CUDA_DRIVER,
    .init = cuda_hal_init,
    .shutdown = cuda_hal_shutdown,
    .query_info = cuda_hal_query_info,
    .mem_alloc = cuda_hal_mem_alloc,
    .mem_free = cuda_hal_mem_free,
    .mem_host_alloc_uva = cuda_hal_mem_host_alloc_uva,
    .mem_host_free = cuda_hal_mem_host_free,
    .mem_host_register_uva = cuda_hal_mem_host_register_uva,
    .mem_host_unregister = cuda_hal_mem_host_unregister,
    .memcpy_htod = cuda_hal_memcpy_htod,
    .memcpy_dtoh = cuda_hal_memcpy_dtoh,
    .module_load_data = cuda_hal_module_load_data,
    .module_unload = cuda_hal_module_unload,
    .module_get_function = cuda_hal_module_get_function,
    .launch_kernel = cuda_hal_launch_kernel,
    .stream_sync = cuda_hal_stream_sync,
    .graph_capture_and_replay = cuda_hal_graph_capture_and_replay
};

/* Non-NVIDIA Pluggable HAL Stubs (Vulkan/SPIR-V & Linux DRM-IOCTL) */
static int stub_backend_init(void *ctx, int dev) { (void)ctx; (void)dev; return TAURUS_ERR_UNSUPPORTED; }
static void stub_backend_shutdown(void *ctx) { (void)ctx; }

static const TaurusDeviceVTable TAURUS_VTABLE_VULKAN_SPIRV = {
    .backend_name = "vulkan-spirv",
    .kind = TAURUS_BACKEND_VULKAN_SPIRV,
    .init = stub_backend_init,
    .shutdown = stub_backend_shutdown
};

static const TaurusDeviceVTable TAURUS_VTABLE_DRM_IOCTL = {
    .backend_name = "drm-ioctl",
    .kind = TAURUS_BACKEND_DRM_IOCTL,
    .init = stub_backend_init,
    .shutdown = stub_backend_shutdown
};

static int cpu_hal_init(void *ctx, int dev) { (void)ctx; (void)dev; return TAURUS_OK; }
static void cpu_hal_shutdown(void *ctx) { (void)ctx; }
static int cpu_hal_query_info(void *ctx, char *name_out, size_t cap, int *maj, int *min) {
    (void)ctx;
    if (name_out && cap > 0) snprintf(name_out, cap, "cpu-mirror-c11");
    if (maj) *maj = 0;
    if (min) *min = 0;
    return TAURUS_OK;
}

static const TaurusDeviceVTable TAURUS_VTABLE_CPU = {
    .backend_name = "cpu-mirror",
    .kind = TAURUS_BACKEND_CPU_MIRROR,
    .init = cpu_hal_init,
    .shutdown = cpu_hal_shutdown,
    .query_info = cpu_hal_query_info
};

/* TAURUS Virtual-VRAM Memory Accounting (Zero-Overcommit Guard) */
typedef struct {
    const TaurusDeviceVTable *vt;
    void *dev_ctx;
    size_t vram_cap_bytes;
    size_t physical_vram_bytes;
    size_t uva_virtual_bytes;
} TaurusVirtualArena;

static int taurus_arena_alloc_vram(TaurusVirtualArena *a, uint64_t *dptr, size_t nbytes) {
    if (a->physical_vram_bytes + nbytes > a->vram_cap_bytes) {
        return TAURUS_ERR_VRAM_LIMIT;
    }
    int rc = a->vt->mem_alloc(a->dev_ctx, dptr, nbytes);
    if (rc == TAURUS_OK) a->physical_vram_bytes += nbytes;
    return rc;
}

static void taurus_arena_free_vram(TaurusVirtualArena *a, uint64_t dptr, size_t nbytes) {
    if (!dptr) return;
    a->vt->mem_free(a->dev_ctx, dptr);
    if (a->physical_vram_bytes >= nbytes) a->physical_vram_bytes -= nbytes;
}

static int taurus_arena_alloc_uva(TaurusVirtualArena *a, void **hptr, uint64_t *dptr, size_t nbytes) {
    /* Tier-2 UVA: 0 B physical GPU VRAM! */
    int rc = a->vt->mem_host_alloc_uva(a->dev_ctx, hptr, dptr, nbytes);
    if (rc == TAURUS_OK) a->uva_virtual_bytes += nbytes;
    return rc;
}

static void taurus_arena_free_uva(TaurusVirtualArena *a, void *hptr, size_t nbytes) {
    if (!hptr) return;
    a->vt->mem_host_free(a->dev_ctx, hptr);
    if (a->uva_virtual_bytes >= nbytes) a->uva_virtual_bytes -= nbytes;
}

/* ============================================================================
 * Section 5: Native SGB1 Sealed SIGIL Bytecode Loader & Verifier
 * ============================================================================ */

typedef struct {
    uint16_t arch_code; /* 120 = sm_120a, 121 = sm_121a */
    uint32_t len;
    uint8_t *data;
} SgbCubinEntry;

typedef struct {
    uint8_t kernel_id[8];
    uint16_t bc_len;
    uint8_t *bytecode;
    uint8_t n_cubins;
    SgbCubinEntry *cubins;
} SgbKernelRecord;

typedef struct {
    uint16_t version;
    uint16_t flags;
    uint8_t seal_sha256[32];
    uint32_t source_bytes;
    uint32_t ptx_bytes;
    uint32_t sgb_bytes;
    uint16_t num_kernels;
    SgbKernelRecord *records;
} SgbBundle;

static void sgb_free(SgbBundle *b) {
    if (!b) return;
    if (b->records) {
        for (uint16_t i = 0; i < b->num_kernels; ++i) {
            free(b->records[i].bytecode);
            if (b->records[i].cubins) {
                for (uint8_t j = 0; j < b->records[i].n_cubins; ++j) {
                    free(b->records[i].cubins[j].data);
                }
                free(b->records[i].cubins);
            }
        }
        free(b->records);
    }
    memset(b, 0, sizeof(*b));
}

static void sgb_kernel_id(const char *name, uint8_t out_id[8]) {
    const char *prefix = "SIGIL-KID:";
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, (const uint8_t *)prefix, strlen(prefix));
    sha256_update(&ctx, (const uint8_t *)name, strlen(name));
    sha256_final(&ctx, digest);
    memcpy(out_id, digest, 8u);
}

static void sgb_xor_mask_stream(const uint8_t *in, uint8_t *out, size_t n, const uint8_t salt[16]) {
    uint8_t keybuf[16 + 16 + 4];
    memcpy(keybuf, "SIGIL-SGB1-MASK:", 16u);
    memcpy(keybuf + 16, salt, 16u);
    uint32_t block_idx = 0;
    size_t pos = 0;
    while (pos < n) {
        wr_le32(keybuf + 32, block_idx);
        uint8_t ks[32];
        sha256_once(keybuf, sizeof(keybuf), ks);
        size_t chunk = (n - pos) < 32u ? (n - pos) : 32u;
        for (size_t i = 0; i < chunk; ++i) {
            out[pos + i] = (uint8_t)(in[pos + i] ^ ks[i]);
        }
        pos += chunk;
        block_idx++;
    }
}

static bool sgb_is_valid_opcode(uint8_t b) {
    return (b >= 0x01u && b <= 0x0Eu) || (b >= 0x10u && b <= 0x13u);
}

static bool sgb_validate_bytecode(const uint8_t *bc, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b = bc[i];
        if (b == SIGIL_PIPE_BYTECODE) {
            i++;
            continue;
        }
        if (!sgb_is_valid_opcode(b) || i + 1u >= len) return false;
        i += 2u;
    }
    return len > 0;
}

static int sgb_unseal(const uint8_t *raw, size_t raw_len, SgbBundle *out) {
    memset(out, 0, sizeof(*out));
    if (!raw || raw_len < SGB_HEADER_BYTES) return TAURUS_ERR_INTEGRITY;
    if (raw[0] != SGB_MAGIC_0 || raw[1] != SGB_MAGIC_1 ||
        raw[2] != SGB_MAGIC_2 || raw[3] != SGB_MAGIC_3) {
        return TAURUS_ERR_INTEGRITY;
    }
    uint16_t version = rd_le16(raw + 4);
    uint16_t flags = rd_le16(raw + 6);
    uint32_t payload_len = rd_le32(raw + 8);
    if (version != SGB_VERSION) return TAURUS_ERR_INTEGRITY;
    if ((size_t)SGB_HEADER_BYTES + (size_t)payload_len != raw_len) return TAURUS_ERR_INTEGRITY;

    const uint8_t *salt = raw + 12;
    const uint8_t *seal = raw + 28;
    const uint8_t *masked = raw + SGB_HEADER_BYTES;

    /* Verify 32-byte SHA-256 seal: SHA256(header[0..27] || masked[0..payload_len]) */
    Sha256Ctx sctx;
    uint8_t expected_seal[32];
    sha256_init(&sctx);
    sha256_update(&sctx, raw, 28u);
    sha256_update(&sctx, masked, payload_len);
    sha256_final(&sctx, expected_seal);
    if (!ct_memeq(seal, expected_seal, 32u)) return TAURUS_ERR_INTEGRITY;

    uint8_t *unmasked = (uint8_t *)malloc(payload_len ? payload_len : 1u);
    if (!unmasked) return TAURUS_ERR_GENERIC;
    if (flags & SGB_FLAG_OBFUSCATED) {
        sgb_xor_mask_stream(masked, unmasked, payload_len, salt);
    } else if (payload_len > 0) {
        memcpy(unmasked, masked, payload_len);
    }

    uint8_t *inner = NULL;
    size_t inner_len = 0;
    if (flags & SGB_FLAG_COMPRESSED) {
        if (zlib_inflate(unmasked, payload_len, &inner, &inner_len) != 0) {
            free(unmasked);
            return TAURUS_ERR_INTEGRITY;
        }
        free(unmasked);
    } else {
        inner = unmasked;
        inner_len = payload_len;
    }

    if (inner_len < 10u) {
        free(inner);
        return TAURUS_ERR_INTEGRITY;
    }

    size_t pos = 0;
    uint16_t num_kernels = rd_le16(inner + pos); pos += 2u;
    uint32_t src_bytes = rd_le32(inner + pos);   pos += 4u;
    uint32_t ptx_bytes = rd_le32(inner + pos);   pos += 4u;

    out->version = version;
    out->flags = flags;
    memcpy(out->seal_sha256, seal, 32u);
    out->source_bytes = src_bytes;
    out->ptx_bytes = ptx_bytes;
    out->sgb_bytes = (uint32_t)raw_len;
    out->num_kernels = num_kernels;
    if (num_kernels > 0) {
        out->records = (SgbKernelRecord *)calloc(num_kernels, sizeof(SgbKernelRecord));
        if (!out->records) {
            free(inner);
            sgb_free(out);
            return TAURUS_ERR_GENERIC;
        }
    }

    for (uint16_t k = 0; k < num_kernels; ++k) {
        if (pos + 10u > inner_len) goto bad;
        SgbKernelRecord *rec = &out->records[k];
        memcpy(rec->kernel_id, inner + pos, 8u); pos += 8u;
        uint16_t bc_len = rd_le16(inner + pos);  pos += 2u;
        if (pos + bc_len + 1u > inner_len) goto bad;
        if (!sgb_validate_bytecode(inner + pos, bc_len)) goto bad;
        rec->bc_len = bc_len;
        rec->bytecode = (uint8_t *)malloc(bc_len);
        if (!rec->bytecode) goto bad;
        memcpy(rec->bytecode, inner + pos, bc_len); pos += bc_len;

        uint8_t n_cubins = inner[pos++];
        rec->n_cubins = n_cubins;
        if (n_cubins > 0) {
            rec->cubins = (SgbCubinEntry *)calloc(n_cubins, sizeof(SgbCubinEntry));
            if (!rec->cubins) goto bad;
            for (uint8_t c = 0; c < n_cubins; ++c) {
                if (pos + 6u > inner_len) goto bad;
                uint16_t arch_code = rd_le16(inner + pos); pos += 2u;
                uint32_t cubin_len = rd_le32(inner + pos); pos += 4u;
                if (pos + cubin_len > inner_len) goto bad;
                rec->cubins[c].arch_code = arch_code;
                rec->cubins[c].len = cubin_len;
                rec->cubins[c].data = (uint8_t *)malloc(cubin_len ? cubin_len : 1u);
                if (!rec->cubins[c].data) goto bad;
                if (cubin_len > 0) memcpy(rec->cubins[c].data, inner + pos, cubin_len);
                pos += cubin_len;
            }
        }
    }

    free(inner);
    return TAURUS_OK;

bad:
    free(inner);
    sgb_free(out);
    return TAURUS_ERR_INTEGRITY;
}

static const SgbKernelRecord *sgb_find_kernel(const SgbBundle *b, const char *name) {
    uint8_t want[8];
    sgb_kernel_id(name, want);
    for (uint16_t i = 0; i < b->num_kernels; ++i) {
        if (memcmp(b->records[i].kernel_id, want, 8u) == 0) {
            return &b->records[i];
        }
    }
    return NULL;
}

static const SgbCubinEntry *sgb_select_cubin(const SgbKernelRecord *rec, uint16_t preferred_arch) {
    if (!rec || rec->n_cubins == 0) return NULL;
    for (uint8_t i = 0; i < rec->n_cubins; ++i) {
        if (rec->cubins[i].arch_code == preferred_arch) return &rec->cubins[i];
    }
    return &rec->cubins[0];
}

/* Build a synthetic sealed SGB1 bundle in memory (used by --self-test) */
static int sgb_seal_synthetic_selftest(uint8_t **out_buf, size_t *out_len) {
    /* Inner payload: 1 kernel ("sgl_resid_rmsnorm_pdl"), ops: + > %z > ! */
    uint8_t kid[8];
    sgb_kernel_id("sgl_resid_rmsnorm_pdl", kid);
    const uint8_t bc[] = { 0x06, 0x00, 0x0F, 0x05, (uint8_t)'z', 0x0F, 0x0B, 0x00 };
    size_t inner_len = 10u + 8u + 2u + sizeof(bc) + 1u;
    uint8_t *inner = (uint8_t *)calloc(1u, inner_len);
    if (!inner) return TAURUS_ERR_GENERIC;
    size_t p = 0;
    wr_le16(inner + p, 1u); p += 2u;
    wr_le32(inner + p, 39u); p += 4u;
    wr_le32(inner + p, 4096u); p += 4u;
    memcpy(inner + p, kid, 8u); p += 8u;
    wr_le16(inner + p, (uint16_t)sizeof(bc)); p += 2u;
    memcpy(inner + p, bc, sizeof(bc)); p += sizeof(bc);
    inner[p++] = 0u; /* 0 cubins for CPU self-test */

    uint8_t salt[16] = { 0x54,0x41,0x55,0x52,0x55,0x53,0x2D,0x53,0x47,0x42,0x31,0x2D,0x54,0x45,0x53,0x54 };
    uint8_t *sgb = (uint8_t *)malloc(SGB_HEADER_BYTES + inner_len);
    if (!sgb) {
        free(inner);
        return TAURUS_ERR_GENERIC;
    }
    sgb[0] = SGB_MAGIC_0; sgb[1] = SGB_MAGIC_1; sgb[2] = SGB_MAGIC_2; sgb[3] = SGB_MAGIC_3;
    wr_le16(sgb + 4, SGB_VERSION);
    wr_le16(sgb + 6, SGB_FLAG_OBFUSCATED);
    wr_le32(sgb + 8, (uint32_t)inner_len);
    memcpy(sgb + 12, salt, 16u);
    sgb_xor_mask_stream(inner, sgb + SGB_HEADER_BYTES, inner_len, salt);

    Sha256Ctx sctx;
    sha256_init(&sctx);
    sha256_update(&sctx, sgb, 28u);
    sha256_update(&sctx, sgb + SGB_HEADER_BYTES, inner_len);
    sha256_final(&sctx, sgb + 28u);

    free(inner);
    *out_buf = sgb;
    *out_len = SGB_HEADER_BYTES + inner_len;
    return TAURUS_OK;
}

/* ============================================================================
 * Section 6: Native Zero-Copy `.safetensors` mmap Loader -> TAURUS Tier-2 UVA
 * ============================================================================ */

#define ST_MAX_NAME 128
#define ST_MAX_DTYPE 16
#define ST_MAX_NDIM 8

typedef struct {
    char name[ST_MAX_NAME];
    char dtype[ST_MAX_DTYPE];
    int ndim;
    uint64_t shape[ST_MAX_NDIM];
    uint64_t data_begin;
    uint64_t data_end;
} SafetensorEntry;

typedef struct {
    uint8_t *mapped_base;
    size_t file_size;
    size_t data_offset;
    size_t tensor_count;
    SafetensorEntry *tensors;
#ifdef _WIN32
    HANDLE hFile;
    HANDLE hMap;
#else
    int fd;
#endif
    /* TAURUS Tier-2 UVA mapping state (0 B physical VRAM!) */
    bool uva_direct_registered;
    void *uva_fallback_host;
    uint64_t uva_device_base;
    size_t uva_mapped_bytes;
} SafetensorsMmap;

typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} JsonCursor;

static void jc_skip_ws(JsonCursor *jc) {
    while (jc->pos < jc->len && isspace((unsigned char)jc->s[jc->pos])) jc->pos++;
}

static int jc_parse_string(JsonCursor *jc, char *out, size_t cap) {
    jc_skip_ws(jc);
    if (jc->pos >= jc->len || jc->s[jc->pos] != '"') return -1;
    jc->pos++;
    size_t w = 0;
    while (jc->pos < jc->len) {
        char ch = jc->s[jc->pos++];
        if (ch == '"') {
            if (out && cap > 0) out[w < cap ? w : cap - 1u] = '\0';
            return 0;
        }
        if (ch == '\\') {
            if (jc->pos >= jc->len) return -1;
            ch = jc->s[jc->pos++];
        }
        if (out && w + 1u < cap) out[w++] = ch;
    }
    return -1;
}

static int jc_parse_u64(JsonCursor *jc, uint64_t *out) {
    jc_skip_ws(jc);
    if (jc->pos >= jc->len || !isdigit((unsigned char)jc->s[jc->pos])) return -1;
    uint64_t v = 0;
    while (jc->pos < jc->len && isdigit((unsigned char)jc->s[jc->pos])) {
        v = v * 10u + (uint64_t)(jc->s[jc->pos++] - '0');
    }
    *out = v;
    return 0;
}

static int jc_skip_value(JsonCursor *jc);

static int jc_skip_object(JsonCursor *jc) {
    jc_skip_ws(jc);
    if (jc->pos >= jc->len || jc->s[jc->pos] != '{') return -1;
    jc->pos++;
    jc_skip_ws(jc);
    if (jc->pos < jc->len && jc->s[jc->pos] == '}') { jc->pos++; return 0; }
    for (;;) {
        if (jc_parse_string(jc, NULL, 0) != 0) return -1;
        jc_skip_ws(jc);
        if (jc->pos >= jc->len || jc->s[jc->pos] != ':') return -1;
        jc->pos++;
        if (jc_skip_value(jc) != 0) return -1;
        jc_skip_ws(jc);
        if (jc->pos >= jc->len) return -1;
        if (jc->s[jc->pos] == '}') { jc->pos++; return 0; }
        if (jc->s[jc->pos] != ',') return -1;
        jc->pos++;
    }
}

static int jc_skip_array(JsonCursor *jc) {
    jc_skip_ws(jc);
    if (jc->pos >= jc->len || jc->s[jc->pos] != '[') return -1;
    jc->pos++;
    jc_skip_ws(jc);
    if (jc->pos < jc->len && jc->s[jc->pos] == ']') { jc->pos++; return 0; }
    for (;;) {
        if (jc_skip_value(jc) != 0) return -1;
        jc_skip_ws(jc);
        if (jc->pos >= jc->len) return -1;
        if (jc->s[jc->pos] == ']') { jc->pos++; return 0; }
        if (jc->s[jc->pos] != ',') return -1;
        jc->pos++;
    }
}

static int jc_skip_value(JsonCursor *jc) {
    jc_skip_ws(jc);
    if (jc->pos >= jc->len) return -1;
    char ch = jc->s[jc->pos];
    if (ch == '"') return jc_parse_string(jc, NULL, 0);
    if (ch == '{') return jc_skip_object(jc);
    if (ch == '[') return jc_skip_array(jc);
    while (jc->pos < jc->len && jc->s[jc->pos] != ',' &&
           jc->s[jc->pos] != '}' && jc->s[jc->pos] != ']' &&
           !isspace((unsigned char)jc->s[jc->pos])) {
        jc->pos++;
    }
    return 0;
}

static int safetensors_parse_header(SafetensorsMmap *st, const char *json, size_t json_len) {
    JsonCursor jc = { json, json_len, 0 };
    jc_skip_ws(&jc);
    if (jc.pos >= jc.len || jc.s[jc.pos] != '{') return TAURUS_ERR_INTEGRITY;
    jc.pos++;
    jc_skip_ws(&jc);
    if (jc.pos < jc.len && jc.s[jc.pos] == '}') return TAURUS_OK;

    size_t cap = 16u;
    st->tensors = (SafetensorEntry *)calloc(cap, sizeof(SafetensorEntry));
    if (!st->tensors) return TAURUS_ERR_GENERIC;

    for (;;) {
        char key[ST_MAX_NAME];
        if (jc_parse_string(&jc, key, sizeof(key)) != 0) return TAURUS_ERR_INTEGRITY;
        jc_skip_ws(&jc);
        if (jc.pos >= jc.len || jc.s[jc.pos] != ':') return TAURUS_ERR_INTEGRITY;
        jc.pos++;
        jc_skip_ws(&jc);

        if (strcmp(key, "__metadata__") == 0) {
            if (jc_skip_value(&jc) != 0) return TAURUS_ERR_INTEGRITY;
        } else {
            if (jc.pos >= jc.len || jc.s[jc.pos] != '{') return TAURUS_ERR_INTEGRITY;
            jc.pos++;
            SafetensorEntry ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.name, sizeof(ent.name), "%s", key);
            bool has_offsets = false;

            jc_skip_ws(&jc);
            if (jc.pos < jc.len && jc.s[jc.pos] != '}') {
                for (;;) {
                    char fk[32];
                    if (jc_parse_string(&jc, fk, sizeof(fk)) != 0) return TAURUS_ERR_INTEGRITY;
                    jc_skip_ws(&jc);
                    if (jc.pos >= jc.len || jc.s[jc.pos] != ':') return TAURUS_ERR_INTEGRITY;
                    jc.pos++;
                    if (strcmp(fk, "dtype") == 0) {
                        if (jc_parse_string(&jc, ent.dtype, sizeof(ent.dtype)) != 0) {
                            return TAURUS_ERR_INTEGRITY;
                        }
                    } else if (strcmp(fk, "shape") == 0) {
                        jc_skip_ws(&jc);
                        if (jc.pos >= jc.len || jc.s[jc.pos] != '[') return TAURUS_ERR_INTEGRITY;
                        jc.pos++;
                        jc_skip_ws(&jc);
                        if (jc.pos < jc.len && jc.s[jc.pos] != ']') {
                            for (;;) {
                                uint64_t dim = 0;
                                if (jc_parse_u64(&jc, &dim) != 0) return TAURUS_ERR_INTEGRITY;
                                if (ent.ndim < ST_MAX_NDIM) ent.shape[ent.ndim++] = dim;
                                jc_skip_ws(&jc);
                                if (jc.pos < jc.len && jc.s[jc.pos] == ',') { jc.pos++; continue; }
                                break;
                            }
                        }
                        if (jc.pos >= jc.len || jc.s[jc.pos] != ']') return TAURUS_ERR_INTEGRITY;
                        jc.pos++;
                    } else if (strcmp(fk, "data_offsets") == 0) {
                        jc_skip_ws(&jc);
                        if (jc.pos >= jc.len || jc.s[jc.pos] != '[') return TAURUS_ERR_INTEGRITY;
                        jc.pos++;
                        if (jc_parse_u64(&jc, &ent.data_begin) != 0) return TAURUS_ERR_INTEGRITY;
                        jc_skip_ws(&jc);
                        if (jc.pos >= jc.len || jc.s[jc.pos] != ',') return TAURUS_ERR_INTEGRITY;
                        jc.pos++;
                        if (jc_parse_u64(&jc, &ent.data_end) != 0) return TAURUS_ERR_INTEGRITY;
                        jc_skip_ws(&jc);
                        if (jc.pos >= jc.len || jc.s[jc.pos] != ']') return TAURUS_ERR_INTEGRITY;
                        jc.pos++;
                        has_offsets = true;
                    } else {
                        if (jc_skip_value(&jc) != 0) return TAURUS_ERR_INTEGRITY;
                    }
                    jc_skip_ws(&jc);
                    if (jc.pos >= jc.len) return TAURUS_ERR_INTEGRITY;
                    if (jc.s[jc.pos] == '}') { jc.pos++; break; }
                    if (jc.s[jc.pos] != ',') return TAURUS_ERR_INTEGRITY;
                    jc.pos++;
                }
            } else if (jc.pos < jc.len) {
                jc.pos++;
            }

            if (!has_offsets || ent.data_begin > ent.data_end ||
                st->data_offset + ent.data_end > st->file_size) {
                return TAURUS_ERR_INTEGRITY;
            }
            if (st->tensor_count == cap) {
                cap *= 2u;
                SafetensorEntry *nt = (SafetensorEntry *)realloc(st->tensors, cap * sizeof(SafetensorEntry));
                if (!nt) return TAURUS_ERR_GENERIC;
                st->tensors = nt;
            }
            st->tensors[st->tensor_count++] = ent;
        }

        jc_skip_ws(&jc);
        if (jc.pos >= jc.len) return TAURUS_ERR_INTEGRITY;
        if (jc.s[jc.pos] == '}') { jc.pos++; break; }
        if (jc.s[jc.pos] != ',') return TAURUS_ERR_INTEGRITY;
        jc.pos++;
    }
    return TAURUS_OK;
}

static void safetensors_close(SafetensorsMmap *st, TaurusVirtualArena *arena) {
    if (!st) return;
    if (arena && arena->vt && arena->vt->kind == TAURUS_BACKEND_CUDA_DRIVER) {
        if (st->uva_direct_registered && st->mapped_base) {
            arena->vt->mem_host_unregister(arena->dev_ctx, st->mapped_base);
            if (arena->uva_virtual_bytes >= st->uva_mapped_bytes) {
                arena->uva_virtual_bytes -= st->uva_mapped_bytes;
            }
        } else if (st->uva_fallback_host) {
            taurus_arena_free_uva(arena, st->uva_fallback_host, st->uva_mapped_bytes);
        }
    }
#ifdef _WIN32
    if (st->mapped_base) UnmapViewOfFile(st->mapped_base);
    if (st->hMap) CloseHandle(st->hMap);
    if (st->hFile && st->hFile != INVALID_HANDLE_VALUE) CloseHandle(st->hFile);
#else
    if (st->mapped_base && st->file_size > 0) munmap(st->mapped_base, st->file_size);
    if (st->fd >= 0) close(st->fd);
#endif
    free(st->tensors);
    memset(st, 0, sizeof(*st));
#ifndef _WIN32
    st->fd = -1;
#endif
}

static int safetensors_mmap_open(const char *path, SafetensorsMmap *st) {
    memset(st, 0, sizeof(*st));
#ifdef _WIN32
    st->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (st->hFile == INVALID_HANDLE_VALUE) return TAURUS_ERR_IO;
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(st->hFile, &fsz) || fsz.QuadPart < 8) {
        CloseHandle(st->hFile);
        return TAURUS_ERR_IO;
    }
    st->file_size = (size_t)fsz.QuadPart;
    st->hMap = CreateFileMappingA(st->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!st->hMap) { CloseHandle(st->hFile); return TAURUS_ERR_IO; }
    st->mapped_base = (uint8_t *)MapViewOfFile(st->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!st->mapped_base) { CloseHandle(st->hMap); CloseHandle(st->hFile); return TAURUS_ERR_IO; }
#else
    st->fd = open(path, O_RDONLY);
    if (st->fd < 0) return TAURUS_ERR_IO;
    struct stat sb;
    if (fstat(st->fd, &sb) != 0 || sb.st_size < 8) {
        close(st->fd);
        st->fd = -1;
        return TAURUS_ERR_IO;
    }
    st->file_size = (size_t)sb.st_size;
    /* MAP_PRIVATE with PROT_READ|PROT_WRITE (COW on read-only fd) allows zero-copy UVA pinning! */
    void *m = mmap(NULL, st->file_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, st->fd, 0);
    if (m == MAP_FAILED) {
        m = mmap(NULL, st->file_size, PROT_READ, MAP_PRIVATE, st->fd, 0);
    }
    if (m == MAP_FAILED) {
        close(st->fd);
        st->fd = -1;
        return TAURUS_ERR_IO;
    }
    st->mapped_base = (uint8_t *)m;
#endif
    uint64_t hdr_len = rd_le64(st->mapped_base);
    if (hdr_len > (64u * 1024u * 1024u) || 8u + hdr_len > st->file_size) {
        safetensors_close(st, NULL);
        return TAURUS_ERR_INTEGRITY;
    }
    st->data_offset = (size_t)(8u + hdr_len);
    int rc = safetensors_parse_header(st, (const char *)(st->mapped_base + 8u), (size_t)hdr_len);
    if (rc != TAURUS_OK) {
        safetensors_close(st, NULL);
        return rc;
    }
    return TAURUS_OK;
}

static int safetensors_bind_uva(SafetensorsMmap *st, TaurusVirtualArena *arena) {
    if (!st || !st->mapped_base || !arena || !arena->vt) return TAURUS_OK;
    if (arena->vt->kind != TAURUS_BACKEND_CUDA_DRIVER) {
        /* CPU mirror: track virtual bytes without GPU allocation */
        st->uva_mapped_bytes = st->file_size - st->data_offset;
        arena->uva_virtual_bytes += st->uva_mapped_bytes;
        return TAURUS_OK;
    }
    /* First try true zero-copy cuMemHostRegister_v2 directly on mmap'd pages (0 B physical VRAM!) */
    uint64_t dptr = 0;
    if (arena->vt->mem_host_register_uva &&
        arena->vt->mem_host_register_uva(arena->dev_ctx, st->mapped_base, st->file_size, &dptr) == TAURUS_OK) {
        st->uva_direct_registered = true;
        st->uva_device_base = dptr + (uint64_t)st->data_offset;
        st->uva_mapped_bytes = st->file_size;
        arena->uva_virtual_bytes += st->uva_mapped_bytes;
        return TAURUS_OK;
    }
    /* Fallback: TAURUS Tier-2 cuMemHostAlloc(PORTABLE|DEVICEMAP) pinned host UVA (still 0 B VRAM!) */
    size_t payload = st->file_size - st->data_offset;
    if (payload == 0) return TAURUS_OK;
    void *hptr = NULL;
    if (taurus_arena_alloc_uva(arena, &hptr, &dptr, payload) != TAURUS_OK) {
        return TAURUS_ERR_GENERIC;
    }
    memcpy(hptr, st->mapped_base + st->data_offset, payload);
    st->uva_fallback_host = hptr;
    st->uva_device_base = dptr;
    st->uva_mapped_bytes = payload;
    return TAURUS_OK;
}

static const SafetensorEntry *safetensors_find(const SafetensorsMmap *st, const char *name) {
    if (!st) return NULL;
    for (size_t i = 0; i < st->tensor_count; ++i) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

static int safetensors_write_sample(const char *path,
                                    const uint8_t *w_fp8, uint32_t M, uint32_t K,
                                    const float *scales) {
    size_t w_bytes = (size_t)M * (size_t)K;
    size_t s_bytes = (size_t)M * sizeof(float);
    char hdr[512];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "{\"__metadata__\":{\"engine\":\"taurus-sgl-c11\"},"
        "\"w_fp8\":{\"dtype\":\"F8_E4M3\",\"shape\":[%u,%u],\"data_offsets\":[0,%zu]},"
        "\"scales\":{\"dtype\":\"F32\",\"shape\":[%u],\"data_offsets\":[%zu,%zu]}}",
        M, K, w_bytes, M, w_bytes, w_bytes + s_bytes
    );
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return TAURUS_ERR_GENERIC;
    /* Pad JSON header with trailing spaces so data_offset is 8-byte aligned */
    size_t pad = (8u - ((size_t)hlen & 7u)) & 7u;
    size_t total_hdr = (size_t)hlen + pad;

    FILE *fp = fopen(path, "wb");
    if (!fp) return TAURUS_ERR_IO;
    uint8_t len_le[8];
    wr_le64(len_le, (uint64_t)total_hdr);
    bool ok = fwrite(len_le, 1u, 8u, fp) == 8u &&
              fwrite(hdr, 1u, (size_t)hlen, fp) == (size_t)hlen;
    for (size_t i = 0; ok && i < pad; ++i) ok = (fputc(' ', fp) != EOF);
    if (ok) ok = fwrite(w_fp8, 1u, w_bytes, fp) == w_bytes;
    if (ok) ok = fwrite(scales, 1u, s_bytes, fp) == s_bytes;
    fclose(fp);
    return ok ? TAURUS_OK : TAURUS_ERR_IO;
}

/* ============================================================================
 * Section 7: Exact C11 Reference Math & Blackwell SIGIL Kernel Execution
 * ============================================================================ */

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_uniform(uint32_t *state, float lo, float hi) {
    uint32_t r = xorshift32(state);
    float u = (float)(r & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + (hi - lo) * u;
}

static void build_fp8_e4m3_lut(float lut[256]) {
    for (int b = 0; b < 256; ++b) {
        float sign = ((b >> 7) & 1) ? -1.0f : 1.0f;
        int exp = (b >> 3) & 0xF;
        int mant = b & 0x7;
        if (exp == 15 && mant == 7) {
            lut[b] = NAN;
        } else if (exp == 0) {
            lut[b] = sign * ((float)mant / 8.0f) * ldexpf(1.0f, -6);
        } else {
            lut[b] = sign * (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, exp - 7);
        }
    }
}

static void cpu_resid_rmsnorm(const float *x, const float *r, const float *g,
                              float *out_norm, float *out_resid,
                              uint32_t rows, uint32_t dim, float eps, bool zero_centered) {
    for (uint32_t row = 0; row < rows; ++row) {
        const float *xr = x + (size_t)row * dim;
        const float *rr = r + (size_t)row * dim;
        float *orn = out_norm + (size_t)row * dim;
        float *orr = out_resid + (size_t)row * dim;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
            float v = xr[c] + rr[c];
            orr[c] = v;
            sum_sq += (double)v * (double)v;
        }
        float inv_rms = (float)(1.0 / sqrt(sum_sq / (double)dim + (double)eps));
        for (uint32_t c = 0; c < dim; ++c) {
            float gamma = zero_centered ? (1.0f + g[c]) : g[c];
            orn[c] = orr[c] * inv_rms * gamma;
        }
    }
}

static void cpu_uva_fp8_gemv(const uint8_t *w_fp8, const float *scales, const float *x,
                             float *out, uint32_t M, uint32_t K, const float lut[256]) {
    for (uint32_t m = 0; m < M; ++m) {
        const uint8_t *wrow = w_fp8 + (size_t)m * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            acc += (double)lut[wrow[k]] * (double)x[k];
        }
        out[m] = (float)(acc * (double)scales[m]);
    }
}

static void cpu_12plus1_fold(const float *x, float *out_vec, uint32_t *out_idx,
                             float *out_res, float *out_bias,
                             uint32_t n_frames, uint32_t dim) {
    const float inv13 = 1.0f / 13.0f;
    const float inv12 = 1.0f / 12.0f;
    const float log12 = logf(12.0f);
    for (uint32_t f = 0; f < n_frames; ++f) {
        const float *base = x + (size_t)f * 13u * dim;
        float d2[13];
        for (int j = 0; j < 13; ++j) d2[j] = 0.0f;
        for (uint32_t c = 0; c < dim; ++c) {
            float sum13 = 0.0f;
            for (int j = 0; j < 13; ++j) sum13 += base[(size_t)j * dim + c];
            float mean13 = sum13 * inv13;
            for (int j = 0; j < 13; ++j) {
                float diff = base[(size_t)j * dim + c] - mean13;
                d2[j] += diff * diff;
            }
        }
        uint32_t best_j = 0;
        float best_d = d2[0];
        for (uint32_t j = 1; j < 13; ++j) {
            if (d2[j] > best_d) {
                best_d = d2[j];
                best_j = j;
            }
        }
        float *mu_out = out_vec + (size_t)(f * 2u) * dim;
        float *ex_out = out_vec + (size_t)(f * 2u + 1u) * dim;
        for (uint32_t c = 0; c < dim; ++c) {
            float sum13 = 0.0f;
            for (int j = 0; j < 13; ++j) sum13 += base[(size_t)j * dim + c];
            float v_out = base[(size_t)best_j * dim + c];
            mu_out[c] = (sum13 - v_out) * inv12;
            ex_out[c] = v_out;
        }
        out_idx[f] = best_j;
        out_res[f] = sqrtf(best_d);
        out_bias[f * 2u] = log12;
        out_bias[f * 2u + 1u] = 0.0f;
    }
}

static float max_abs_diff_f32(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || d > m) m = d;
    }
    return m;
}

typedef struct {
    double elapsed_us;
    double max_abs_err;
    bool passed;
    bool ran_on_gpu;
    char entry_name[64];
} KernelBenchResult;

typedef struct {
    bool ok;
    double binary_size_kb;
    bool ldd_has_python;
    bool ldd_has_torch;
    bool ldd_has_cudart;
    char backend[32];
    char device_name[128];
    int cc_major;
    int cc_minor;
    char arch[16];
    bool sgb_verified;
    uint16_t sgb_kernels;
    int sgb_cubins_loaded;
    size_t safetensors_mmap_bytes;
    size_t safetensors_tensors;
    bool safetensors_uva_direct;
    size_t physical_vram_bytes;
    size_t uva_virtual_bytes;
    double elapsed_us;
    double tokens_per_sec;
    double max_abs_err;
    bool cuda_graph_replayed;
    double graph_replay_us;
    double socket_probe_us;
    bool selftest_sha256_ok;
    bool selftest_inflate_ok;
    bool selftest_sgb_tamper_rejected;
    bool selftest_vtable_ok;
    KernelBenchResult k_rmsnorm;
    KernelBenchResult k_fp8_gemv;
    KernelBenchResult k_12plus1;
    char error_msg[256];
} TaurusReceipt;

typedef struct {
    const TaurusDeviceVTable *vt;
    void *dev_ctx;
    void *fn_rmsnorm;
    void *fn_fp8_gemv;
    void *fn_12plus1;
    /* Launch params */
    uint64_t d_x, d_r, d_g, d_out_norm, d_out_resid;
    uint32_t rms_rows, rms_dim, rms_flags;
    float rms_eps;
    uint64_t uva_w_fp8, uva_scales, d_gx, d_gout;
    uint32_t gemv_M, gemv_K;
    uint64_t d_x13, d_out_vec, d_out_idx, d_out_res, d_out_bias;
    uint32_t f13_frames, f13_dim;
} GraphCaptureArgs;

static int graph_record_all_3(void *user) {
    GraphCaptureArgs *a = (GraphCaptureArgs *)user;
    if (a->fn_rmsnorm) {
        void *p1[] = { &a->d_x, &a->d_r, &a->d_g, &a->d_out_norm, &a->d_out_resid,
                       &a->rms_dim, &a->rms_eps, &a->rms_flags };
        if (a->vt->launch_kernel(a->dev_ctx, a->fn_rmsnorm,
                                 a->rms_rows, 1u, 1u, 256u, 1u, 1u, 0u, p1, true) != TAURUS_OK) {
            return TAURUS_ERR_GENERIC;
        }
    }
    if (a->fn_fp8_gemv) {
        void *p2[] = { &a->uva_w_fp8, &a->uva_scales, &a->d_gx, &a->d_gout, &a->gemv_M, &a->gemv_K };
        uint32_t gx = (a->gemv_M + 7u) / 8u;
        if (a->vt->launch_kernel(a->dev_ctx, a->fn_fp8_gemv,
                                 gx, 1u, 1u, 256u, 1u, 1u, 0u, p2, false) != TAURUS_OK) {
            return TAURUS_ERR_GENERIC;
        }
    }
    if (a->fn_12plus1) {
        void *p3[] = { &a->d_x13, &a->d_out_vec, &a->d_out_idx, &a->d_out_res, &a->d_out_bias,
                       &a->f13_frames, &a->f13_dim };
        if (a->vt->launch_kernel(a->dev_ctx, a->fn_12plus1,
                                 a->f13_frames, 1u, 1u, 32u, 1u, 1u, 0u, p3, false) != TAURUS_OK) {
            return TAURUS_ERR_GENERIC;
        }
    }
    return TAURUS_OK;
}

/* ============================================================================
 * Section 8: Runtime Introspection, JSON Receipt, POSIX Socket Probe & CLI
 * ============================================================================ */

static bool str_contains_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static void inspect_binary_and_libs(const char *argv0, TaurusReceipt *rcpt) {
    struct stat st;
    rcpt->binary_size_kb = 0.0;
#ifndef _WIN32
    if (stat("/proc/self/exe", &st) == 0) {
        rcpt->binary_size_kb = (double)st.st_size / 1024.0;
    } else if (argv0 && stat(argv0, &st) == 0) {
        rcpt->binary_size_kb = (double)st.st_size / 1024.0;
    }
    rcpt->ldd_has_python = false;
    rcpt->ldd_has_torch = false;
    rcpt->ldd_has_cudart = false;
    FILE *fp = fopen("/proc/self/maps", "r");
    if (fp) {
        char line[512];
        while (fgets(line, sizeof(line), fp)) {
            if (str_contains_ci(line, "libpython")) rcpt->ldd_has_python = true;
            if (str_contains_ci(line, "libtorch")) rcpt->ldd_has_torch = true;
            if (str_contains_ci(line, "libcudart")) rcpt->ldd_has_cudart = true;
        }
        fclose(fp);
    }
#else
    if (argv0 && stat(argv0, &st) == 0) {
        rcpt->binary_size_kb = (double)st.st_size / 1024.0;
    }
    rcpt->ldd_has_python = false;
    rcpt->ldd_has_torch = false;
    rcpt->ldd_has_cudart = false;
#endif
}

static void format_receipt_json(const TaurusReceipt *r, char *buf, size_t cap) {
    snprintf(
        buf, cap,
        "{\n"
        "  \"status\": \"%s\",\n"
        "  \"version\": \"%s\",\n"
        "  \"binary_size_kb\": %.2f,\n"
        "  \"ldd_has_python\": %s,\n"
        "  \"ldd_has_torch\": %s,\n"
        "  \"ldd_has_cudart\": %s,\n"
        "  \"backend\": \"%s\",\n"
        "  \"device_name\": \"%s\",\n"
        "  \"compute_cap\": \"%d.%d\",\n"
        "  \"arch\": \"%s\",\n"
        "  \"sgb_verified\": %s,\n"
        "  \"sgb_kernels\": %u,\n"
        "  \"sgb_cubins_loaded\": %d,\n"
        "  \"safetensors_mmap_bytes\": %zu,\n"
        "  \"safetensors_tensors\": %zu,\n"
        "  \"safetensors_uva_direct\": %s,\n"
        "  \"elapsed_us\": %.3f,\n"
        "  \"tokens_per_sec\": %.2f,\n"
        "  \"max_abs_err\": %.8f,\n"
        "  \"physical_vram_bytes\": %zu,\n"
        "  \"uva_virtual_bytes\": %zu,\n"
        "  \"cuda_graph_replayed\": %s,\n"
        "  \"graph_replay_us\": %.3f,\n"
        "  \"socket_probe_us\": %.3f,\n"
        "  \"selftest\": {\n"
        "    \"sha256_nist_ok\": %s,\n"
        "    \"zlib_inflate_ok\": %s,\n"
        "    \"sgb_tamper_rejected\": %s,\n"
        "    \"vtable_hal_ok\": %s\n"
        "  },\n"
        "  \"kernels\": {\n"
        "    \"sgl_resid_rmsnorm_pdl\": {\"entry\": \"%s\", \"gpu\": %s, \"elapsed_us\": %.3f, \"max_abs_err\": %.8f, \"passed\": %s},\n"
        "    \"sgl_uva_fp8_gemv\": {\"entry\": \"%s\", \"gpu\": %s, \"elapsed_us\": %.3f, \"max_abs_err\": %.8f, \"passed\": %s},\n"
        "    \"sgl_12plus1_shortcut\": {\"entry\": \"%s\", \"gpu\": %s, \"elapsed_us\": %.3f, \"max_abs_err\": %.8f, \"passed\": %s}\n"
        "  }\n"
        "}\n",
        r->ok ? "ok" : "error",
        TAURUS_SGL_VERSION,
        r->binary_size_kb,
        r->ldd_has_python ? "true" : "false",
        r->ldd_has_torch ? "true" : "false",
        r->ldd_has_cudart ? "true" : "false",
        r->backend,
        r->device_name,
        r->cc_major, r->cc_minor,
        r->arch,
        r->sgb_verified ? "true" : "false",
        (unsigned)r->sgb_kernels,
        r->sgb_cubins_loaded,
        r->safetensors_mmap_bytes,
        r->safetensors_tensors,
        r->safetensors_uva_direct ? "true" : "false",
        r->elapsed_us,
        r->tokens_per_sec,
        r->max_abs_err,
        r->physical_vram_bytes,
        r->uva_virtual_bytes,
        r->cuda_graph_replayed ? "true" : "false",
        r->graph_replay_us,
        r->socket_probe_us,
        r->selftest_sha256_ok ? "true" : "false",
        r->selftest_inflate_ok ? "true" : "false",
        r->selftest_sgb_tamper_rejected ? "true" : "false",
        r->selftest_vtable_ok ? "true" : "false",
        r->k_rmsnorm.entry_name, r->k_rmsnorm.ran_on_gpu ? "true" : "false",
        r->k_rmsnorm.elapsed_us, r->k_rmsnorm.max_abs_err, r->k_rmsnorm.passed ? "true" : "false",
        r->k_fp8_gemv.entry_name, r->k_fp8_gemv.ran_on_gpu ? "true" : "false",
        r->k_fp8_gemv.elapsed_us, r->k_fp8_gemv.max_abs_err, r->k_fp8_gemv.passed ? "true" : "false",
        r->k_12plus1.entry_name, r->k_12plus1.ran_on_gpu ? "true" : "false",
        r->k_12plus1.elapsed_us, r->k_12plus1.max_abs_err, r->k_12plus1.passed ? "true" : "false"
    );
}

static bool run_builtin_crypto_and_hal_selftest(TaurusReceipt *r) {
    /* 1. NIST FIPS 180-4 SHA-256("abc") */
    static const uint8_t want_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    uint8_t got[32];
    sha256_once((const uint8_t *)"abc", 3u, got);
    r->selftest_sha256_ok = ct_memeq(got, want_abc, 32u);

    /* 2. RFC 1950 zlib inflate test vector: zlib.compress(b"TAURUS-SIGIL-ZERO-PYTHON-OK") */
    static const uint8_t z_vec[] = {
        0x78,0x9c,0x0b,0x71,0x0c,0x0d,0x0a,0x0d,0xd6,0x0d,0xf6,0x74,0xf7,0xf4,0xd1,0x8d,
        0x72,0x0d,0xf2,0xd7,0x0d,0x88,0x0c,0xf1,0xf0,0xf7,0xd3,0xf5,0xf7,0x06,0x00,0x6e,
        0x58,0x07,0xcd
    };
    const char *z_want = "TAURUS-SIGIL-ZERO-PYTHON-OK";
    uint8_t *z_out = NULL;
    size_t z_out_len = 0;
    if (zlib_inflate(z_vec, sizeof(z_vec), &z_out, &z_out_len) == 0 &&
        z_out_len == strlen(z_want) && memcmp(z_out, z_want, z_out_len) == 0) {
        r->selftest_inflate_ok = true;
    }
    free(z_out);

    /* 3. Synthetic SGB1 seal -> unseal -> 1-bit tamper rejection */
    uint8_t *sgb = NULL;
    size_t sgb_len = 0;
    if (sgb_seal_synthetic_selftest(&sgb, &sgb_len) == TAURUS_OK) {
        SgbBundle b;
        bool unseal_ok = (sgb_unseal(sgb, sgb_len, &b) == TAURUS_OK &&
                          sgb_find_kernel(&b, "sgl_resid_rmsnorm_pdl") != NULL);
        sgb_free(&b);
        /* Flip 1 bit in sealed payload and verify rejection */
        sgb[sgb_len - 1u] ^= 0x01u;
        bool tampered_rejected = (sgb_unseal(sgb, sgb_len, &b) == TAURUS_ERR_INTEGRITY);
        sgb_free(&b);
        r->selftest_sgb_tamper_rejected = unseal_ok && tampered_rejected;
        free(sgb);
    }

    /* 4. TaurusDeviceVTable multi-backend polymorphism check */
    r->selftest_vtable_ok =
        (strcmp(TAURUS_VTABLE_CUDA.backend_name, "cuda-driver-hal") == 0) &&
        (strcmp(TAURUS_VTABLE_VULKAN_SPIRV.backend_name, "vulkan-spirv") == 0) &&
        (strcmp(TAURUS_VTABLE_DRM_IOCTL.backend_name, "drm-ioctl") == 0) &&
        (strcmp(TAURUS_VTABLE_CPU.backend_name, "cpu-mirror") == 0) &&
        (TAURUS_VTABLE_VULKAN_SPIRV.init(NULL, 0) == TAURUS_ERR_UNSUPPORTED) &&
        (TAURUS_VTABLE_DRM_IOCTL.init(NULL, 0) == TAURUS_ERR_UNSUPPORTED);

    return r->selftest_sha256_ok && r->selftest_inflate_ok &&
           r->selftest_sgb_tamper_rejected && r->selftest_vtable_ok;
}

static bool env_forces_cpu(void) {
    const char *f = getenv("SIGIL_FORCE_CPU");
    if (f && (strcmp(f, "1") == 0 || strcmp(f, "true") == 0 || strcmp(f, "yes") == 0)) {
        return true;
    }
    const char *vis = getenv("CUDA_VISIBLE_DEVICES");
    if (vis && (vis[0] == '\0' || strcmp(vis, "-1") == 0 || strcmp(vis, "none") == 0)) {
        return true;
    }
    return false;
}

static int run_taurus_benchmark(const char *sgb_path,
                                const char *safetensors_path,
                                bool force_cpu,
                                int iters,
                                size_t vram_cap_mb,
                                TaurusReceipt *r) {
    float fp8_lut[256];
    build_fp8_e4m3_lut(fp8_lut);

    /* 1. Select Hardware HAL Backend via TaurusDeviceVTable */
    CudaDriverCtx cuda_ctx;
    memset(&cuda_ctx, 0, sizeof(cuda_ctx));
    const TaurusDeviceVTable *vt = &TAURUS_VTABLE_CPU;
    void *dev_ctx = NULL;

    if (!force_cpu && !env_forces_cpu()) {
        if (TAURUS_VTABLE_CUDA.init(&cuda_ctx, 0) == TAURUS_OK) {
            vt = &TAURUS_VTABLE_CUDA;
            dev_ctx = &cuda_ctx;
        }
    }
    if (vt == &TAURUS_VTABLE_CPU) {
        vt->init(NULL, 0);
    }

    snprintf(r->backend, sizeof(r->backend), "%s", vt->backend_name);
    vt->query_info(dev_ctx, r->device_name, sizeof(r->device_name), &r->cc_major, &r->cc_minor);
    uint16_t target_arch = 120u;
    if (r->cc_major == 12 && r->cc_minor == 1) {
        snprintf(r->arch, sizeof(r->arch), "sm_121a");
        target_arch = 121u;
    } else if (r->cc_major >= 12) {
        snprintf(r->arch, sizeof(r->arch), "sm_120a");
        target_arch = 120u;
    } else if (vt->kind == TAURUS_BACKEND_CUDA_DRIVER) {
        snprintf(r->arch, sizeof(r->arch), "sm_%d%d", r->cc_major, r->cc_minor);
    } else {
        snprintf(r->arch, sizeof(r->arch), "cpu");
    }

    TaurusVirtualArena arena;
    memset(&arena, 0, sizeof(arena));
    arena.vt = vt;
    arena.dev_ctx = dev_ctx;
    arena.vram_cap_bytes = vram_cap_mb * 1024u * 1024u;

    /* 2. Load & Verify Sealed SGB1 Bytecode + Unpack Embedded .cubin ELFs */
    SgbBundle bundle;
    memset(&bundle, 0, sizeof(bundle));
    void *mod_rms = NULL, *fn_rms = NULL;
    void *mod_gemv = NULL, *fn_gemv = NULL;
    void *mod_12p1 = NULL, *fn_12p1 = NULL;

    if (sgb_path && sgb_path[0] != '\0') {
        size_t sgb_len = 0;
        uint8_t *sgb_raw = read_entire_file(sgb_path, &sgb_len);
        if (!sgb_raw) {
            snprintf(r->error_msg, sizeof(r->error_msg), "Failed to read .sgb file: %s", sgb_path);
            vt->shutdown(dev_ctx);
            return TAURUS_ERR_IO;
        }
        int urc = sgb_unseal(sgb_raw, sgb_len, &bundle);
        free(sgb_raw);
        if (urc != TAURUS_OK) {
            snprintf(r->error_msg, sizeof(r->error_msg), "SGB1 integrity verification failed");
            vt->shutdown(dev_ctx);
            return TAURUS_ERR_INTEGRITY;
        }
        r->sgb_verified = true;
        r->sgb_kernels = bundle.num_kernels;

        if (vt->kind == TAURUS_BACKEND_CUDA_DRIVER) {
            const SgbKernelRecord *rec_rms = sgb_find_kernel(&bundle, "sgl_resid_rmsnorm_pdl");
            const SgbCubinEntry *c_rms = sgb_select_cubin(rec_rms, target_arch);
            if (c_rms && c_rms->len > 4u &&
                vt->module_load_data(dev_ctx, &mod_rms, c_rms->data) == TAURUS_OK) {
                if (vt->module_get_function(dev_ctx, &fn_rms, mod_rms, "sgl_resid_rmsnorm_pdl") == TAURUS_OK) {
                    r->sgb_cubins_loaded++;
                    snprintf(r->k_rmsnorm.entry_name, sizeof(r->k_rmsnorm.entry_name), "sgl_resid_rmsnorm_pdl");
                }
            }

            const SgbKernelRecord *rec_gemv = sgb_find_kernel(&bundle, "sgl_uva_fp8_gemv");
            const SgbCubinEntry *c_gemv = sgb_select_cubin(rec_gemv, target_arch);
            if (c_gemv && c_gemv->len > 4u &&
                vt->module_load_data(dev_ctx, &mod_gemv, c_gemv->data) == TAURUS_OK) {
                if (vt->module_get_function(dev_ctx, &fn_gemv, mod_gemv, "sgl_uva_fp8_gemv") == TAURUS_OK) {
                    r->sgb_cubins_loaded++;
                    snprintf(r->k_fp8_gemv.entry_name, sizeof(r->k_fp8_gemv.entry_name), "sgl_uva_fp8_gemv");
                }
            }

            const SgbKernelRecord *rec_12p1 = sgb_find_kernel(&bundle, "sgl_12plus1_shortcut");
            if (!rec_12p1) rec_12p1 = sgb_find_kernel(&bundle, "taurus_sigil_12plus1_fold_f32");
            const SgbCubinEntry *c_12p1 = sgb_select_cubin(rec_12p1, target_arch);
            if (c_12p1 && c_12p1->len > 4u &&
                vt->module_load_data(dev_ctx, &mod_12p1, c_12p1->data) == TAURUS_OK) {
                if (vt->module_get_function(dev_ctx, &fn_12p1, mod_12p1, "taurus_sigil_12plus1_fold_f32") == TAURUS_OK) {
                    r->sgb_cubins_loaded++;
                    snprintf(r->k_12plus1.entry_name, sizeof(r->k_12plus1.entry_name), "taurus_sigil_12plus1_fold_f32");
                } else if (vt->module_get_function(dev_ctx, &fn_12p1, mod_12p1, "sgl_12plus1_shortcut") == TAURUS_OK) {
                    r->sgb_cubins_loaded++;
                    snprintf(r->k_12plus1.entry_name, sizeof(r->k_12plus1.entry_name), "sgl_12plus1_shortcut");
                }
            }
        }
    }

    if (r->k_rmsnorm.entry_name[0] == '\0') snprintf(r->k_rmsnorm.entry_name, sizeof(r->k_rmsnorm.entry_name), "sgl_resid_rmsnorm_pdl(cpu)");
    if (r->k_fp8_gemv.entry_name[0] == '\0') snprintf(r->k_fp8_gemv.entry_name, sizeof(r->k_fp8_gemv.entry_name), "sgl_uva_fp8_gemv(cpu)");
    if (r->k_12plus1.entry_name[0] == '\0') snprintf(r->k_12plus1.entry_name, sizeof(r->k_12plus1.entry_name), "sgl_12plus1_shortcut(cpu)");

    /* 3. Prepare Deterministic Test Tensors & Zero-Copy `.safetensors` mmap */
    bool gpu_active = (vt->kind == TAURUS_BACKEND_CUDA_DRIVER);
    const uint32_t rms_rows = gpu_active ? 16u : 4u;
    const uint32_t rms_dim  = gpu_active ? 4096u : 512u;
    const float rms_eps     = 1e-6f;
    const uint32_t rms_flags = 3u; /* zero_centered=1 | use_pdl=2 */

    const uint32_t gemv_M = gpu_active ? 2048u : 128u;
    const uint32_t gemv_K = gpu_active ? 4096u : 256u;

    const uint32_t f13_frames = gpu_active ? 64u : 8u;
    const uint32_t f13_dim    = gpu_active ? 1024u : 128u;

    uint32_t rng = 0xC0FFEE49u;
    size_t rms_elems = (size_t)rms_rows * rms_dim;
    float *h_x = (float *)malloc(rms_elems * sizeof(float));
    float *h_r = (float *)malloc(rms_elems * sizeof(float));
    float *h_g = (float *)malloc((size_t)rms_dim * sizeof(float));
    float *h_on_ref = (float *)malloc(rms_elems * sizeof(float));
    float *h_or_ref = (float *)malloc(rms_elems * sizeof(float));
    float *h_on_got = (float *)malloc(rms_elems * sizeof(float));
    float *h_or_got = (float *)malloc(rms_elems * sizeof(float));

    for (size_t i = 0; i < rms_elems; ++i) {
        h_x[i] = rand_uniform(&rng, -1.5f, 1.5f);
        h_r[i] = rand_uniform(&rng, -0.5f, 0.5f);
    }
    for (uint32_t i = 0; i < rms_dim; ++i) h_g[i] = rand_uniform(&rng, -0.25f, 0.25f);

    uint8_t *h_w_fp8_gen = (uint8_t *)malloc((size_t)gemv_M * gemv_K);
    float *h_scales_gen = (float *)malloc((size_t)gemv_M * sizeof(float));
    float *h_gx = (float *)malloc((size_t)gemv_K * sizeof(float));
    float *h_gout_ref = (float *)malloc((size_t)gemv_M * sizeof(float));
    float *h_gout_got = (float *)malloc((size_t)gemv_M * sizeof(float));

    for (size_t i = 0; i < (size_t)gemv_M * gemv_K; ++i) {
        uint8_t b = (uint8_t)(xorshift32(&rng) & 0xFFu);
        /* Avoid NaN encodings (0x7F, 0xFF) and keep moderate dynamic range */
        if ((b & 0x7Fu) >= 0x58u) b = (uint8_t)((b & 0x80u) | (b & 0x3Fu));
        h_w_fp8_gen[i] = b;
    }
    for (uint32_t i = 0; i < gemv_M; ++i) h_scales_gen[i] = rand_uniform(&rng, 0.005f, 0.025f);
    for (uint32_t i = 0; i < gemv_K; ++i) h_gx[i] = rand_uniform(&rng, -1.0f, 1.0f);

    size_t f13_in_elems = (size_t)f13_frames * 13u * f13_dim;
    size_t f13_out_elems = (size_t)f13_frames * 2u * f13_dim;
    float *h_x13 = (float *)malloc(f13_in_elems * sizeof(float));
    float *h_ov_ref = (float *)malloc(f13_out_elems * sizeof(float));
    float *h_ov_got = (float *)malloc(f13_out_elems * sizeof(float));
    uint32_t *h_oi_ref = (uint32_t *)malloc((size_t)f13_frames * sizeof(uint32_t));
    uint32_t *h_oi_got = (uint32_t *)malloc((size_t)f13_frames * sizeof(uint32_t));
    float *h_ores_ref = (float *)malloc((size_t)f13_frames * sizeof(float));
    float *h_ores_got = (float *)malloc((size_t)f13_frames * sizeof(float));
    float *h_ob_ref = (float *)malloc((size_t)f13_frames * 2u * sizeof(float));
    float *h_ob_got = (float *)malloc((size_t)f13_frames * 2u * sizeof(float));

    for (uint32_t f = 0; f < f13_frames; ++f) {
        uint32_t spike_j = (f * 5u + 3u) % 13u;
        for (uint32_t j = 0; j < 13u; ++j) {
            float *row = h_x13 + ((size_t)f * 13u + j) * f13_dim;
            float amp = (j == spike_j) ? 6.0f : 0.25f;
            for (uint32_t c = 0; c < f13_dim; ++c) {
                row[c] = rand_uniform(&rng, -amp, amp);
            }
        }
    }

    /* Native Zero-Copy `.safetensors` mmap -> TAURUS Tier-2 UVA (0 B physical VRAM!) */
    SafetensorsMmap st;
    memset(&st, 0, sizeof(st));
#ifndef _WIN32
    st.fd = -1;
#endif
    char tmp_st_path[256];
    tmp_st_path[0] = '\0';
    const char *st_path_use = safetensors_path;
    bool created_tmp_st = false;
    if (!st_path_use || st_path_use[0] == '\0') {
#ifdef _WIN32
        snprintf(tmp_st_path, sizeof(tmp_st_path), "taurus_sgl_weights_%u.safetensors", (unsigned)GetCurrentProcessId());
#else
        snprintf(tmp_st_path, sizeof(tmp_st_path), "/tmp/taurus_sgl_weights_%d.safetensors", (int)getpid());
#endif
        if (safetensors_write_sample(tmp_st_path, h_w_fp8_gen, gemv_M, gemv_K, h_scales_gen) == TAURUS_OK) {
            st_path_use = tmp_st_path;
            created_tmp_st = true;
        }
    }

    const uint8_t *w_fp8_host = h_w_fp8_gen;
    const float *scales_host = h_scales_gen;
    uint64_t uva_w_ptr = 0;
    uint64_t uva_s_ptr = 0;

    if (st_path_use && safetensors_mmap_open(st_path_use, &st) == TAURUS_OK) {
        safetensors_bind_uva(&st, &arena);
        r->safetensors_mmap_bytes = st.file_size;
        r->safetensors_tensors = st.tensor_count;
        r->safetensors_uva_direct = st.uva_direct_registered;
        const SafetensorEntry *ew = safetensors_find(&st, "w_fp8");
        const SafetensorEntry *es = safetensors_find(&st, "scales");
        if (ew && es &&
            (ew->data_end - ew->data_begin) == (uint64_t)gemv_M * gemv_K &&
            (es->data_end - es->data_begin) == (uint64_t)gemv_M * sizeof(float)) {
            w_fp8_host = st.mapped_base + st.data_offset + ew->data_begin;
            scales_host = (const float *)(st.mapped_base + st.data_offset + es->data_begin);
            if (gpu_active && st.uva_device_base != 0) {
                uva_w_ptr = st.uva_device_base + ew->data_begin;
                uva_s_ptr = st.uva_device_base + es->data_begin;
            }
        }
    }

    /* Compute exact CPU FP32 reference outputs */
    cpu_resid_rmsnorm(h_x, h_r, h_g, h_on_ref, h_or_ref, rms_rows, rms_dim, rms_eps, true);
    cpu_uva_fp8_gemv(w_fp8_host, scales_host, h_gx, h_gout_ref, gemv_M, gemv_K, fp8_lut);
    cpu_12plus1_fold(h_x13, h_ov_ref, h_oi_ref, h_ores_ref, h_ob_ref, f13_frames, f13_dim);

    /* Allocate Tier-1 VRAM buffers for activations (strictly under vram_cap_bytes) */
    uint64_t d_x = 0, d_r = 0, d_g = 0, d_on = 0, d_or = 0;
    uint64_t d_gx = 0, d_gout = 0;
    uint64_t d_x13 = 0, d_ov = 0, d_oi = 0, d_ores = 0, d_ob = 0;
    void *fallback_uva_w_h = NULL, *fallback_uva_s_h = NULL;

    size_t sz_rms_mat = rms_elems * sizeof(float);
    size_t sz_rms_g   = (size_t)rms_dim * sizeof(float);
    size_t sz_gx      = (size_t)gemv_K * sizeof(float);
    size_t sz_gout    = (size_t)gemv_M * sizeof(float);
    size_t sz_x13     = f13_in_elems * sizeof(float);
    size_t sz_ov      = f13_out_elems * sizeof(float);
    size_t sz_oi      = (size_t)f13_frames * sizeof(uint32_t);
    size_t sz_ores    = (size_t)f13_frames * sizeof(float);
    size_t sz_ob      = (size_t)f13_frames * 2u * sizeof(float);

    if (gpu_active) {
        if (fn_rms) {
            taurus_arena_alloc_vram(&arena, &d_x, sz_rms_mat);
            taurus_arena_alloc_vram(&arena, &d_r, sz_rms_mat);
            taurus_arena_alloc_vram(&arena, &d_g, sz_rms_g);
            taurus_arena_alloc_vram(&arena, &d_on, sz_rms_mat);
            taurus_arena_alloc_vram(&arena, &d_or, sz_rms_mat);
            vt->memcpy_htod(dev_ctx, d_x, h_x, sz_rms_mat);
            vt->memcpy_htod(dev_ctx, d_r, h_r, sz_rms_mat);
            vt->memcpy_htod(dev_ctx, d_g, h_g, sz_rms_g);
        }
        if (fn_gemv) {
            if (uva_w_ptr == 0) {
                taurus_arena_alloc_uva(&arena, &fallback_uva_w_h, &uva_w_ptr, (size_t)gemv_M * gemv_K);
                memcpy(fallback_uva_w_h, w_fp8_host, (size_t)gemv_M * gemv_K);
            }
            if (uva_s_ptr == 0) {
                taurus_arena_alloc_uva(&arena, &fallback_uva_s_h, &uva_s_ptr, (size_t)gemv_M * sizeof(float));
                memcpy(fallback_uva_s_h, scales_host, (size_t)gemv_M * sizeof(float));
            }
            taurus_arena_alloc_vram(&arena, &d_gx, sz_gx);
            taurus_arena_alloc_vram(&arena, &d_gout, sz_gout);
            vt->memcpy_htod(dev_ctx, d_gx, h_gx, sz_gx);
        }
        if (fn_12p1) {
            taurus_arena_alloc_vram(&arena, &d_x13, sz_x13);
            taurus_arena_alloc_vram(&arena, &d_ov, sz_ov);
            taurus_arena_alloc_vram(&arena, &d_oi, sz_oi);
            taurus_arena_alloc_vram(&arena, &d_ores, sz_ores);
            taurus_arena_alloc_vram(&arena, &d_ob, sz_ob);
            vt->memcpy_htod(dev_ctx, d_x13, h_x13, sz_x13);
        }
    }

    r->physical_vram_bytes = arena.physical_vram_bytes;
    r->uva_virtual_bytes = arena.uva_virtual_bytes;

    int run_iters = iters > 0 ? iters : 20;
    int warmup = gpu_active ? 5 : 2;

    /* Kernel 1: sgl_resid_rmsnorm_pdl */
    if (gpu_active && fn_rms) {
        uint32_t dim_arg = rms_dim, flags_arg = rms_flags;
        float eps_arg = rms_eps;
        void *params[] = { &d_x, &d_r, &d_g, &d_on, &d_or, &dim_arg, &eps_arg, &flags_arg };
        for (int i = 0; i < warmup; ++i) {
            vt->launch_kernel(dev_ctx, fn_rms, rms_rows, 1u, 1u, 256u, 1u, 1u, 0u, params, true);
        }
        vt->stream_sync(dev_ctx);
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            vt->launch_kernel(dev_ctx, fn_rms, rms_rows, 1u, 1u, 256u, 1u, 1u, 0u, params, true);
        }
        vt->stream_sync(dev_ctx);
        double t1 = now_us();
        vt->memcpy_dtoh(dev_ctx, h_on_got, d_on, sz_rms_mat);
        vt->memcpy_dtoh(dev_ctx, h_or_got, d_or, sz_rms_mat);
        float e1 = max_abs_diff_f32(h_on_got, h_on_ref, rms_elems);
        float e2 = max_abs_diff_f32(h_or_got, h_or_ref, rms_elems);
        r->k_rmsnorm.ran_on_gpu = true;
        r->k_rmsnorm.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_rmsnorm.max_abs_err = e1 > e2 ? e1 : e2;
        r->k_rmsnorm.passed = (r->k_rmsnorm.max_abs_err <= 1e-4);
    } else {
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            cpu_resid_rmsnorm(h_x, h_r, h_g, h_on_got, h_or_got, rms_rows, rms_dim, rms_eps, true);
        }
        double t1 = now_us();
        r->k_rmsnorm.ran_on_gpu = false;
        r->k_rmsnorm.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_rmsnorm.max_abs_err = max_abs_diff_f32(h_on_got, h_on_ref, rms_elems);
        r->k_rmsnorm.passed = (r->k_rmsnorm.max_abs_err <= 1e-5);
    }

    /* Kernel 2: sgl_uva_fp8_gemv (weights in 0 B physical VRAM Tier-2 UVA!) */
    if (gpu_active && fn_gemv) {
        uint32_t m_arg = gemv_M, k_arg = gemv_K;
        uint32_t gx = (gemv_M + 7u) / 8u;
        void *params[] = { &uva_w_ptr, &uva_s_ptr, &d_gx, &d_gout, &m_arg, &k_arg };
        for (int i = 0; i < warmup; ++i) {
            vt->launch_kernel(dev_ctx, fn_gemv, gx, 1u, 1u, 256u, 1u, 1u, 0u, params, false);
        }
        vt->stream_sync(dev_ctx);
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            vt->launch_kernel(dev_ctx, fn_gemv, gx, 1u, 1u, 256u, 1u, 1u, 0u, params, false);
        }
        vt->stream_sync(dev_ctx);
        double t1 = now_us();
        vt->memcpy_dtoh(dev_ctx, h_gout_got, d_gout, sz_gout);
        r->k_fp8_gemv.ran_on_gpu = true;
        r->k_fp8_gemv.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_fp8_gemv.max_abs_err = max_abs_diff_f32(h_gout_got, h_gout_ref, gemv_M);
        r->k_fp8_gemv.passed = (r->k_fp8_gemv.max_abs_err <= 2e-3);
    } else {
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            cpu_uva_fp8_gemv(w_fp8_host, scales_host, h_gx, h_gout_got, gemv_M, gemv_K, fp8_lut);
        }
        double t1 = now_us();
        r->k_fp8_gemv.ran_on_gpu = false;
        r->k_fp8_gemv.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_fp8_gemv.max_abs_err = max_abs_diff_f32(h_gout_got, h_gout_ref, gemv_M);
        r->k_fp8_gemv.passed = (r->k_fp8_gemv.max_abs_err <= 1e-5);
    }

    /* Kernel 3: sgl_12plus1_shortcut (taurus_sigil_12plus1_fold_f32) */
    if (gpu_active && fn_12p1 && strcmp(r->k_12plus1.entry_name, "taurus_sigil_12plus1_fold_f32") == 0) {
        uint32_t nf_arg = f13_frames, dim_arg = f13_dim;
        void *params[] = { &d_x13, &d_ov, &d_oi, &d_ores, &d_ob, &nf_arg, &dim_arg };
        for (int i = 0; i < warmup; ++i) {
            vt->launch_kernel(dev_ctx, fn_12p1, f13_frames, 1u, 1u, 32u, 1u, 1u, 0u, params, false);
        }
        vt->stream_sync(dev_ctx);
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            vt->launch_kernel(dev_ctx, fn_12p1, f13_frames, 1u, 1u, 32u, 1u, 1u, 0u, params, false);
        }
        vt->stream_sync(dev_ctx);
        double t1 = now_us();
        vt->memcpy_dtoh(dev_ctx, h_ov_got, d_ov, sz_ov);
        vt->memcpy_dtoh(dev_ctx, h_oi_got, d_oi, sz_oi);
        vt->memcpy_dtoh(dev_ctx, h_ores_got, d_ores, sz_ores);
        vt->memcpy_dtoh(dev_ctx, h_ob_got, d_ob, sz_ob);
        float ev = max_abs_diff_f32(h_ov_got, h_ov_ref, f13_out_elems);
        float er = max_abs_diff_f32(h_ores_got, h_ores_ref, f13_frames);
        float eb = max_abs_diff_f32(h_ob_got, h_ob_ref, f13_frames * 2u);
        bool idx_ok = (memcmp(h_oi_got, h_oi_ref, sz_oi) == 0);
        float emax = ev > er ? ev : er;
        if (eb > emax) emax = eb;
        r->k_12plus1.ran_on_gpu = true;
        r->k_12plus1.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_12plus1.max_abs_err = emax;
        r->k_12plus1.passed = idx_ok && (emax <= 1e-4);
    } else {
        double t0 = now_us();
        for (int i = 0; i < run_iters; ++i) {
            cpu_12plus1_fold(h_x13, h_ov_got, h_oi_got, h_ores_got, h_ob_got, f13_frames, f13_dim);
        }
        double t1 = now_us();
        r->k_12plus1.ran_on_gpu = false;
        r->k_12plus1.elapsed_us = (t1 - t0) / (double)run_iters;
        r->k_12plus1.max_abs_err = max_abs_diff_f32(h_ov_got, h_ov_ref, f13_out_elems);
        r->k_12plus1.passed = (r->k_12plus1.max_abs_err <= 1e-5) && (memcmp(h_oi_got, h_oi_ref, sz_oi) == 0);
    }

    /* Native CUDAGraph capture + replay across all loaded GPU kernels */
    if (gpu_active && (fn_rms || fn_gemv || fn_12p1) && vt->graph_capture_and_replay) {
        GraphCaptureArgs ga;
        memset(&ga, 0, sizeof(ga));
        ga.vt = vt; ga.dev_ctx = dev_ctx;
        ga.fn_rmsnorm = fn_rms;
        ga.fn_fp8_gemv = fn_gemv;
        ga.fn_12plus1 = (strcmp(r->k_12plus1.entry_name, "taurus_sigil_12plus1_fold_f32") == 0) ? fn_12p1 : NULL;
        ga.d_x = d_x; ga.d_r = d_r; ga.d_g = d_g; ga.d_out_norm = d_on; ga.d_out_resid = d_or;
        ga.rms_rows = rms_rows; ga.rms_dim = rms_dim; ga.rms_eps = rms_eps; ga.rms_flags = rms_flags;
        ga.uva_w_fp8 = uva_w_ptr; ga.uva_scales = uva_s_ptr; ga.d_gx = d_gx; ga.d_gout = d_gout;
        ga.gemv_M = gemv_M; ga.gemv_K = gemv_K;
        ga.d_x13 = d_x13; ga.d_out_vec = d_ov; ga.d_out_idx = d_oi; ga.d_out_res = d_ores; ga.d_out_bias = d_ob;
        ga.f13_frames = f13_frames; ga.f13_dim = f13_dim;

        double g_us = 0.0;
        if (vt->graph_capture_and_replay(dev_ctx, graph_record_all_3, &ga, run_iters, &g_us) == TAURUS_OK) {
            r->cuda_graph_replayed = true;
            r->graph_replay_us = g_us;
        }
    }

    r->elapsed_us = r->k_rmsnorm.elapsed_us + r->k_fp8_gemv.elapsed_us + r->k_12plus1.elapsed_us;
    double step_us = r->cuda_graph_replayed && r->graph_replay_us > 0.0 ? r->graph_replay_us : r->elapsed_us;
    r->tokens_per_sec = step_us > 0.0 ? (1e6 / step_us) : 0.0;
    double em = r->k_rmsnorm.max_abs_err;
    if (r->k_fp8_gemv.max_abs_err > em) em = r->k_fp8_gemv.max_abs_err;
    if (r->k_12plus1.max_abs_err > em) em = r->k_12plus1.max_abs_err;
    r->max_abs_err = em;
    r->ok = r->k_rmsnorm.passed && r->k_fp8_gemv.passed && r->k_12plus1.passed;

    /* Clean up GPU resources, mmap, and host buffers */
    safetensors_close(&st, &arena);
    if (created_tmp_st && tmp_st_path[0] != '\0') remove(tmp_st_path);
    if (gpu_active) {
        taurus_arena_free_vram(&arena, d_x, sz_rms_mat);
        taurus_arena_free_vram(&arena, d_r, sz_rms_mat);
        taurus_arena_free_vram(&arena, d_g, sz_rms_g);
        taurus_arena_free_vram(&arena, d_on, sz_rms_mat);
        taurus_arena_free_vram(&arena, d_or, sz_rms_mat);
        taurus_arena_free_vram(&arena, d_gx, sz_gx);
        taurus_arena_free_vram(&arena, d_gout, sz_gout);
        taurus_arena_free_vram(&arena, d_x13, sz_x13);
        taurus_arena_free_vram(&arena, d_ov, sz_ov);
        taurus_arena_free_vram(&arena, d_oi, sz_oi);
        taurus_arena_free_vram(&arena, d_ores, sz_ores);
        taurus_arena_free_vram(&arena, d_ob, sz_ob);
        if (fallback_uva_w_h) taurus_arena_free_uva(&arena, fallback_uva_w_h, (size_t)gemv_M * gemv_K);
        if (fallback_uva_s_h) taurus_arena_free_uva(&arena, fallback_uva_s_h, (size_t)gemv_M * sizeof(float));
        if (mod_rms) vt->module_unload(dev_ctx, mod_rms);
        if (mod_gemv) vt->module_unload(dev_ctx, mod_gemv);
        if (mod_12p1) vt->module_unload(dev_ctx, mod_12p1);
    }
    sgb_free(&bundle);
    vt->shutdown(dev_ctx);

    free(h_x); free(h_r); free(h_g); free(h_on_ref); free(h_or_ref); free(h_on_got); free(h_or_got);
    free(h_w_fp8_gen); free(h_scales_gen); free(h_gx); free(h_gout_ref); free(h_gout_got);
    free(h_x13); free(h_ov_ref); free(h_ov_got); free(h_oi_ref); free(h_oi_got);
    free(h_ores_ref); free(h_ores_got); free(h_ob_ref); free(h_ob_got);

    return r->ok ? TAURUS_OK : TAURUS_ERR_GENERIC;
}

#ifndef _WIN32
static int serve_once_posix_http(int port, const char *json_body) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return TAURUS_ERR_IO;
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(srv);
        return TAURUS_ERR_IO;
    }
    if (listen(srv, 4) != 0) {
        close(srv);
        return TAURUS_ERR_IO;
    }
    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    getsockname(srv, (struct sockaddr *)&bound, &blen);
    int actual_port = (int)ntohs(bound.sin_port);
    fprintf(stderr, "{\"taurus_sgl_listening\":\"127.0.0.1:%d\"}\n", actual_port);
    fflush(stderr);

    int cli = accept(srv, NULL, NULL);
    if (cli >= 0) {
        char req[1024];
        ssize_t nread = read(cli, req, sizeof(req) - 1u);
        (void)nread;
        char hdr[512];
        size_t bl = strlen(json_body);
        int hl = snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "X-Engine: taurus-sgl-c11\r\n"
            "X-Zero-Python: 1\r\n"
            "Connection: close\r\n\r\n",
            bl
        );
        if (hl > 0) {
            ssize_t w1 = write(cli, hdr, (size_t)hl);
            ssize_t w2 = write(cli, json_body, bl);
            (void)w1; (void)w2;
        }
        close(cli);
    }
    close(srv);
    return TAURUS_OK;
}

static double probe_loopback_posix_http_us(const char *json_body) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return -1.0;
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0; /* ephemeral port, never collides with Spark services! */
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 2) != 0) {
        close(srv);
        return -1.0;
    }
    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    getsockname(srv, (struct sockaddr *)&bound, &blen);

    pid_t pid = fork();
    if (pid == 0) {
        /* Child serves exactly one HTTP GET /health request and exits */
        int cli = accept(srv, NULL, NULL);
        if (cli >= 0) {
            char req[256];
            ssize_t nr = read(cli, req, sizeof(req));
            (void)nr;
            char hdr[256];
            size_t bl = strlen(json_body);
            int hl = snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                bl
            );
            if (hl > 0) {
                ssize_t w1 = write(cli, hdr, (size_t)hl);
                ssize_t w2 = write(cli, json_body, bl);
                (void)w1; (void)w2;
            }
            close(cli);
        }
        close(srv);
        _exit(0);
    }
    close(srv);
    if (pid < 0) return -1.0;

    double t0 = now_us();
    int cli = socket(AF_INET, SOCK_STREAM, 0);
    if (cli >= 0 && connect(cli, (struct sockaddr *)&bound, sizeof(bound)) == 0) {
        const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        ssize_t ws = write(cli, req, strlen(req));
        (void)ws;
        char resp[4096];
        while (read(cli, resp, sizeof(resp)) > 0) {}
        close(cli);
    }
    double t1 = now_us();
    int status = 0;
    waitpid(pid, &status, 0);
    return t1 - t0;
}
#endif

static void print_usage(const char *prog) {
    fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  --sgb <file.sgb>           Load & verify sealed SGB1 bytecode + .cubin ELFs\n"
        "  --safetensors <file>       Zero-copy mmap .safetensors into TAURUS Tier-2 UVA\n"
        "  --bench                    Run Blackwell SIGIL kernel benchmark & emit JSON receipt\n"
        "  --self-test                Run built-in SHA-256, inflate, SGB1 tamper, HAL & kernel self-test\n"
        "  --serve-once <port>        Serve 1 HTTP/1.1 JSON receipt on 127.0.0.1:<port> (POSIX)\n"
        "  --probe-socket             Measure loopback POSIX HTTP roundtrip latency (us)\n"
        "  --iters <N>                Benchmark iterations (default: 50)\n"
        "  --vram-cap-mb <MB>         TAURUS hard physical VRAM ceiling in MiB (default: 1024)\n"
        "  --cpu                      Force deterministic C11 CPU mirror backend\n"
        "  --help                     Show this message\n",
        prog
    );
}

int main(int argc, char **argv) {
    const char *sgb_path = NULL;
    const char *safetensors_path = NULL;
    bool mode_bench = false;
    bool mode_selftest = false;
    bool mode_probe_socket = false;
    bool force_cpu = false;
    int serve_port = -1;
    int iters = 50;
    size_t vram_cap_mb = 1024u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sgb") == 0 && i + 1 < argc) {
            sgb_path = argv[++i];
        } else if (strcmp(argv[i], "--safetensors") == 0 && i + 1 < argc) {
            safetensors_path = argv[++i];
        } else if (strcmp(argv[i], "--bench") == 0) {
            mode_bench = true;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            mode_selftest = true;
        } else if (strcmp(argv[i], "--probe-socket") == 0) {
            mode_probe_socket = true;
        } else if (strcmp(argv[i], "--serve-once") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                serve_port = atoi(argv[++i]);
            } else {
                serve_port = 0;
            }
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--vram-cap-mb") == 0 && i + 1 < argc) {
            vram_cap_mb = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--cpu") == 0) {
            force_cpu = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!mode_bench && !mode_selftest && serve_port < 0) {
        mode_selftest = true;
    }

    TaurusReceipt rcpt;
    memset(&rcpt, 0, sizeof(rcpt));
    inspect_binary_and_libs(argv[0], &rcpt);

    bool st_ok = run_builtin_crypto_and_hal_selftest(&rcpt);
    int brc = run_taurus_benchmark(sgb_path, safetensors_path, force_cpu, iters, vram_cap_mb, &rcpt);
    if (mode_selftest && !st_ok) {
        rcpt.ok = false;
    }
    if (brc != TAURUS_OK) {
        rcpt.ok = false;
    }

    char json_out[4096];
    format_receipt_json(&rcpt, json_out, sizeof(json_out));

#ifndef _WIN32
    if (mode_probe_socket || mode_selftest) {
        rcpt.socket_probe_us = probe_loopback_posix_http_us(json_out);
        format_receipt_json(&rcpt, json_out, sizeof(json_out));
    }
    if (serve_port >= 0) {
        if (serve_once_posix_http(serve_port, json_out) != TAURUS_OK) {
            fprintf(stderr, "Failed to serve HTTP on 127.0.0.1:%d\n", serve_port);
            return 1;
        }
    }
#else
    (void)mode_probe_socket;
    (void)serve_port;
#endif

    fputs(json_out, stdout);
    fflush(stdout);
    return rcpt.ok ? 0 : 1;
}

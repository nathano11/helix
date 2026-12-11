/*
 * taurus_bpe.c - zero-dependency C11 byte-level BPE tokenizer for Qwen4 (tiktoken family).
 *
 * Reference semantics reproduced (see state/compressed/Qwen4-35B-A3B-E8-IQHQ/tokenization_qwen4.py):
 *   1. special-token strings (if parse_special) are located leftmost-first (longest on a tie) and
 *      the text between them is encoded independently;
 *   2. each segment is split by the pre-tokenizer regex
 *        (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
 *        | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 *      implemented below as a hand-written matcher with the exact leftmost-first/backtracking
 *      semantics of fancy-regex (\s = Unicode White_Space; \p{L}/\p{M}/\p{N} = general categories);
 *   3. every piece is looked up whole in the vocabulary, else BPE-merged by lowest rank
 *      (ties -> leftmost), exactly like tiktoken's byte_pair_encode.
 * No NFC/normalization is applied unless TAURUS_BPE_LOAD_NFC is set.
 */
#include "taurus_bpe.h"
#include "taurus_bpe_tables.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NONE_RANK 0xFFFFFFFFu
#define NUM_RESERVED_DEFAULT 276u

/* ------------------------------------------------------------------------------------------ */
/* Handle                                                                                     */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    uint8_t ch;
    int32_t child, sib;
    int64_t tok; /* >=0 when a special token ends at this node */
} trie_node;

struct taurus_bpe {
    uint32_t n_base, n_vocab;
    uint8_t *blob;     /* concatenated token bytes (base then special) */
    uint32_t *offs;    /* n_vocab + 1 */
    uint32_t *htab;    /* open addressing over base tokens, stores id+1, 0 = empty */
    uint32_t hmask;
    trie_node *trie;
    uint32_t n_trie;
    uint8_t first_byte[256]; /* bytes that may start a special token */
    unsigned flags;
};

const char *taurus_bpe_strerror(int code)
{
    switch (code) {
    case TAURUS_BPE_OK: return "ok";
    case TAURUS_BPE_E_IO: return "i/o error (cannot open or read model file)";
    case TAURUS_BPE_E_FORMAT: return "malformed model file";
    case TAURUS_BPE_E_NOMEM: return "out of memory";
    case TAURUS_BPE_E_CAP: return "output buffer too small";
    case TAURUS_BPE_E_ARG: return "bad argument";
    default: return "unknown error";
    }
}

uint32_t taurus_bpe_n_vocab(const taurus_bpe *t) { return t ? t->n_vocab : 0; }
uint32_t taurus_bpe_n_base(const taurus_bpe *t) { return t ? t->n_base : 0; }

const uint8_t *taurus_bpe_token_bytes(const taurus_bpe *t, uint32_t id, size_t *len)
{
    if (!t || id >= t->n_vocab) return NULL;
    if (len) *len = t->offs[id + 1] - t->offs[id];
    return t->blob + t->offs[id];
}

/* ------------------------------------------------------------------------------------------ */
/* Hashing                                                                                    */
/* ------------------------------------------------------------------------------------------ */

static inline uint64_t rd64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline uint32_t hash_bytes(const uint8_t *p, size_t n)
{
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)n * 0xFF51AFD7ED558CCDULL);
    while (n >= 8) {
        h = (h ^ rd64(p)) * 0x9FB21C651E98DF25ULL;
        h ^= h >> 29;
        p += 8;
        n -= 8;
    }
    if (n) {
        uint64_t v = 0;
        memcpy(&v, p, n);
        h = (h ^ v) * 0x9FB21C651E98DF25ULL;
        h ^= h >> 29;
    }
    h *= 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 32;
    return (uint32_t)h;
}

/* returns rank (== id) of the exact byte string among base tokens or NONE_RANK */
static inline uint32_t vocab_lookup(const taurus_bpe *t, const uint8_t *p, size_t n)
{
    uint32_t i = hash_bytes(p, n) & t->hmask;
    for (;;) {
        uint32_t e = t->htab[i];
        if (!e) return NONE_RANK;
        uint32_t id = e - 1;
        uint32_t o = t->offs[id];
        if (t->offs[id + 1] - o == n && memcmp(t->blob + o, p, n) == 0) return id;
        i = (i + 1) & t->hmask;
    }
}

static void htab_insert(taurus_bpe *t, uint32_t id)
{
    uint32_t o = t->offs[id];
    size_t n = t->offs[id + 1] - o;
    uint32_t i = hash_bytes(t->blob + o, n) & t->hmask;
    while (t->htab[i]) i = (i + 1) & t->hmask;
    t->htab[i] = id + 1;
}

/* ------------------------------------------------------------------------------------------ */
/* Loading                                                                                    */
/* ------------------------------------------------------------------------------------------ */

static int read_file(const char *path, uint8_t **buf, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return TAURUS_BPE_E_IO;
    size_t cap = 1 << 16, n = 0;
    uint8_t *b = (uint8_t *)malloc(cap + 1);
    if (!b) { fclose(f); return TAURUS_BPE_E_NOMEM; }
    for (;;) {
        size_t r = fread(b + n, 1, cap - n, f);
        n += r;
        if (n < cap) break; /* short read: EOF or error */
        cap *= 2;
        uint8_t *nb = (uint8_t *)realloc(b, cap + 1);
        if (!nb) { free(b); fclose(f); return TAURUS_BPE_E_NOMEM; }
        b = nb;
    }
    int bad = ferror(f);
    fclose(f);
    if (bad) { free(b); return TAURUS_BPE_E_IO; }
    b[n] = 0;
    *buf = b;
    *len = n;
    return TAURUS_BPE_OK;
}

static int b64val(int c)
{
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

/* decode base64 [s,s+n) into out (cap >= n); returns bytes or -1 */
static long b64_decode(const uint8_t *s, size_t n, uint8_t *out)
{
    size_t o = 0;
    uint32_t acc = 0;
    int bits = 0;
    size_t i;
    for (i = 0; i < n; i++) {
        if (s[i] == '=') break;
        int v = b64val(s[i]);
        if (v < 0) return -1;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[o++] = (uint8_t)((acc >> bits) & 0xFF);
        }
    }
    return (long)o;
}

/* ---- minimal JSON reader: only what is needed for tokenizer_config.json ---- */

typedef struct { const char *p, *e; int bad; } jr;

static void jws(jr *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++; }

static int hex4(const char *p)
{
    int v = 0;
    for (int i = 0; i < 4; i++) {
        int c = (unsigned char)p[i], d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1;
        v = v * 16 + d;
    }
    return v;
}

static size_t put_utf8(uint32_t cp, char *o)
{
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* parse a JSON string at j->p (must be on the opening quote); malloc'd NUL-terminated result */
static char *jstring(jr *j, size_t *outlen)
{
    if (j->p >= j->e || *j->p != '"') { j->bad = 1; return NULL; }
    j->p++;
    size_t cap = 32, n = 0;
    char *b = (char *)malloc(cap);
    if (!b) { j->bad = 1; return NULL; }
    for (;;) {
        if (j->p >= j->e) { j->bad = 1; free(b); return NULL; }
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') break;
        if (n + 8 > cap) {
            cap *= 2;
            char *nb = (char *)realloc(b, cap);
            if (!nb) { free(b); j->bad = 1; return NULL; }
            b = nb;
        }
        if (c != '\\') { b[n++] = (char)c; continue; }
        if (j->p >= j->e) { j->bad = 1; free(b); return NULL; }
        c = (unsigned char)*j->p++;
        switch (c) {
        case '"': b[n++] = '"'; break;
        case '\\': b[n++] = '\\'; break;
        case '/': b[n++] = '/'; break;
        case 'b': b[n++] = '\b'; break;
        case 'f': b[n++] = '\f'; break;
        case 'n': b[n++] = '\n'; break;
        case 'r': b[n++] = '\r'; break;
        case 't': b[n++] = '\t'; break;
        case 'u': {
            if (j->e - j->p < 4) { j->bad = 1; free(b); return NULL; }
            int u = hex4(j->p);
            if (u < 0) { j->bad = 1; free(b); return NULL; }
            j->p += 4;
            uint32_t cp = (uint32_t)u;
            if (cp >= 0xD800 && cp < 0xDC00 && j->e - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                int lo = hex4(j->p + 2);
                if (lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + ((uint32_t)lo - 0xDC00);
                    j->p += 6;
                }
            }
            n += put_utf8(cp, b + n);
            break;
        }
        default: j->bad = 1; free(b); return NULL;
        }
    }
    b[n] = 0;
    if (outlen) *outlen = n;
    return b;
}

static void jskip(jr *j, int depth)
{
    if (depth > 64) { j->bad = 1; return; }
    jws(j);
    if (j->p >= j->e) { j->bad = 1; return; }
    char c = *j->p;
    if (c == '"') { free(jstring(j, NULL)); return; }
    if (c == '{' || c == '[') {
        char close = (c == '{') ? '}' : ']';
        j->p++;
        jws(j);
        if (j->p < j->e && *j->p == close) { j->p++; return; }
        for (;;) {
            if (c == '{') {
                jws(j);
                free(jstring(j, NULL));
                if (j->bad) return;
                jws(j);
                if (j->p >= j->e || *j->p != ':') { j->bad = 1; return; }
                j->p++;
            }
            jskip(j, depth + 1);
            if (j->bad) return;
            jws(j);
            if (j->p >= j->e) { j->bad = 1; return; }
            if (*j->p == ',') { j->p++; continue; }
            if (*j->p == close) { j->p++; return; }
            j->bad = 1;
            return;
        }
    }
    /* number / true / false / null */
    while (j->p < j->e && *j->p != ',' && *j->p != '}' && *j->p != ']' && *j->p != ' ' && *j->p != '\n' &&
           *j->p != '\r' && *j->p != '\t')
        j->p++;
}

typedef struct { char **name; size_t *nlen; uint32_t base, count; } special_names;

/* parse {"<id>": {"content": "...", ...}, ...} */
static void jadded(jr *j, special_names *sn)
{
    jws(j);
    if (j->p >= j->e || *j->p != '{') { jskip(j, 0); return; }
    j->p++;
    jws(j);
    if (j->p < j->e && *j->p == '}') { j->p++; return; }
    for (;;) {
        jws(j);
        char *key = jstring(j, NULL);
        if (j->bad) return;
        jws(j);
        if (j->p >= j->e || *j->p != ':') { free(key); j->bad = 1; return; }
        j->p++;
        jws(j);
        char *content = NULL;
        size_t clen = 0;
        if (j->p < j->e && *j->p == '{') {
            j->p++;
            jws(j);
            if (j->p < j->e && *j->p == '}') j->p++;
            else for (;;) {
                jws(j);
                char *k2 = jstring(j, NULL);
                if (j->bad) { free(key); return; }
                jws(j);
                if (j->p >= j->e || *j->p != ':') { free(k2); free(key); j->bad = 1; return; }
                j->p++;
                jws(j);
                if (strcmp(k2, "content") == 0 && j->p < j->e && *j->p == '"') {
                    free(content);
                    content = jstring(j, &clen);
                } else jskip(j, 1);
                free(k2);
                if (j->bad) { free(key); free(content); return; }
                jws(j);
                if (j->p < j->e && *j->p == ',') { j->p++; continue; }
                if (j->p < j->e && *j->p == '}') { j->p++; break; }
                j->bad = 1; free(key); free(content);
                return;
            }
        } else jskip(j, 1);
        if (j->bad) { free(key); free(content); return; }
        /* record */
        {
            char *endp = NULL;
            unsigned long long id = strtoull(key, &endp, 10);
            if (content && endp && *endp == 0 && key[0] && id >= sn->base && id < (unsigned long long)sn->base + sn->count) {
                size_t k = (size_t)(id - sn->base);
                free(sn->name[k]);
                sn->name[k] = content;
                sn->nlen[k] = clen;
                content = NULL;
            }
        }
        free(key);
        free(content);
        jws(j);
        if (j->p < j->e && *j->p == ',') { j->p++; continue; }
        if (j->p < j->e && *j->p == '}') { j->p++; return; }
        j->bad = 1;
        return;
    }
}

/* Find "added_tokens_decoder" at the top level and read names. count may need to grow:
   we do a first pass to get max id. */
static int json_scan_added(const char *buf, size_t n, special_names *sn, uint32_t *max_id_out)
{
    jr j = { buf, buf + n, 0 };
    jws(&j);
    if (j.p >= j.e || *j.p != '{') return TAURUS_BPE_E_FORMAT;
    j.p++;
    jws(&j);
    if (j.p < j.e && *j.p == '}') return TAURUS_BPE_OK;
    for (;;) {
        jws(&j);
        char *key = jstring(&j, NULL);
        if (j.bad) return TAURUS_BPE_E_FORMAT;
        jws(&j);
        if (j.p >= j.e || *j.p != ':') { free(key); return TAURUS_BPE_E_FORMAT; }
        j.p++;
        if (strcmp(key, "added_tokens_decoder") == 0) {
            if (max_id_out) {
                /* pass 1: determine max id */
                jr j2 = j;
                jws(&j2);
                if (j2.p < j2.e && *j2.p == '{') {
                    j2.p++;
                    for (;;) {
                        jws(&j2);
                        if (j2.p < j2.e && *j2.p == '}') break;
                        char *k = jstring(&j2, NULL);
                        if (j2.bad) break;
                        unsigned long long id = strtoull(k, NULL, 10);
                        if (id < 0x7FFFFFFFULL && id > *max_id_out) *max_id_out = (uint32_t)id;
                        free(k);
                        jws(&j2);
                        if (j2.p >= j2.e || *j2.p != ':') break;
                        j2.p++;
                        jskip(&j2, 1);
                        if (j2.bad) break;
                        jws(&j2);
                        if (j2.p < j2.e && *j2.p == ',') { j2.p++; continue; }
                        break;
                    }
                }
                free(key);
                return TAURUS_BPE_OK;
            }
            jadded(&j, sn);
        } else {
            jskip(&j, 0);
        }
        free(key);
        if (j.bad) return TAURUS_BPE_E_FORMAT;
        jws(&j);
        if (j.p < j.e && *j.p == ',') { j.p++; continue; }
        return TAURUS_BPE_OK;
    }
}

/* path -> directory string (malloc'd).  Accepts a directory or a file inside it. */
static char *model_dir_from_path(const char *path)
{
    size_t n = strlen(path);
    char *d = (char *)malloc(n + 2);
    if (!d) return NULL;
    memcpy(d, path, n + 1);
    /* strip trailing separators */
    while (n > 1 && (d[n - 1] == '/' || d[n - 1] == '\\')) d[--n] = 0;
    /* if the last component has a '.' extension of json/model treat as file */
    size_t k = n;
    while (k > 0 && d[k - 1] != '/' && d[k - 1] != '\\') k--;
    const char *base = d + k;
    size_t bl = strlen(base);
    int is_file = (bl > 5 && strcmp(base + bl - 5, ".json") == 0) || (bl > 6 && strcmp(base + bl - 6, ".model") == 0);
    if (is_file) {
        if (k == 0) { d[0] = '.'; d[1] = 0; }
        else { d[k - 1] = 0; if (k - 1 == 0) { d[0] = '/'; d[1] = 0; } }
    }
    return d;
}

static char *join_path(const char *dir, const char *name)
{
    size_t a = strlen(dir), b = strlen(name);
    char *p = (char *)malloc(a + b + 2);
    if (!p) return NULL;
    memcpy(p, dir, a);
    p[a] = '/';
    memcpy(p + a + 1, name, b + 1);
    return p;
}

void taurus_bpe_free(taurus_bpe *t)
{
    if (!t) return;
    free(t->blob);
    free(t->offs);
    free(t->htab);
    free(t->trie);
    free(t);
}

static int trie_add(taurus_bpe *t, uint32_t *cap, const uint8_t *s, size_t n, int64_t id)
{
    int32_t cur = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t c = t->trie[cur].child, found = -1;
        while (c >= 0) {
            if (t->trie[c].ch == s[i]) { found = c; break; }
            c = t->trie[c].sib;
        }
        if (found < 0) {
            if (t->n_trie == *cap) {
                uint32_t nc = *cap * 2;
                trie_node *nt = (trie_node *)realloc(t->trie, nc * sizeof(trie_node));
                if (!nt) return TAURUS_BPE_E_NOMEM;
                t->trie = nt;
                *cap = nc;
            }
            found = (int32_t)t->n_trie++;
            t->trie[found].ch = s[i];
            t->trie[found].child = -1;
            t->trie[found].sib = t->trie[cur].child;
            t->trie[found].tok = -1;
            t->trie[cur].child = found;
        }
        cur = found;
    }
    if (t->trie[cur].tok < 0) t->trie[cur].tok = id; /* first id wins on duplicates */
    return TAURUS_BPE_OK;
}

taurus_bpe *taurus_bpe_load_ex(const char *path, unsigned load_flags, int *err)
{
    int rc = TAURUS_BPE_OK;
    taurus_bpe *t = NULL;
    uint8_t *model = NULL, *cfg = NULL;
    size_t model_n = 0, cfg_n = 0;
    char *dir = NULL, *mp = NULL, *cp = NULL;
    special_names sn = { NULL, NULL, 0, 0 };
    uint32_t n_base = 0, cap_tok = 0;
    uint32_t *toff = NULL;

    if (!path) { rc = TAURUS_BPE_E_ARG; goto fail; }
    dir = model_dir_from_path(path);
    if (!dir) { rc = TAURUS_BPE_E_NOMEM; goto fail; }
    mp = join_path(dir, "tiktoken.model");
    cp = join_path(dir, "tokenizer_config.json");
    if (!mp || !cp) { rc = TAURUS_BPE_E_NOMEM; goto fail; }
    if ((rc = read_file(mp, &model, &model_n)) != 0) goto fail;

    t = (taurus_bpe *)calloc(1, sizeof *t);
    if (!t) { rc = TAURUS_BPE_E_NOMEM; goto fail; }
    t->flags = load_flags;

    /* pass 1: count lines */
    {
        size_t i;
        uint32_t lines = 0;
        for (i = 0; i < model_n; i++)
            if (model[i] == '\n') lines++;
        if (model_n && model[model_n - 1] != '\n') lines++;
        cap_tok = lines;
    }
    if (cap_tok == 0) { rc = TAURUS_BPE_E_FORMAT; goto fail; }

    /* optional config -> special names */
    uint32_t max_added = 0;
    int have_cfg = (read_file(cp, &cfg, &cfg_n) == TAURUS_BPE_OK);
    uint32_t n_special = NUM_RESERVED_DEFAULT;
    if (have_cfg) {
        special_names dummy = { NULL, NULL, 0, 0 };
        if (json_scan_added((const char *)cfg, cfg_n, &dummy, &max_added) != TAURUS_BPE_OK) { rc = TAURUS_BPE_E_FORMAT; goto fail; }
    }

    /* token bytes: base tokens go to blob in rank order; ranks must be 0..n-1 */
    toff = (uint32_t *)malloc((size_t)(cap_tok + 1) * sizeof(uint32_t));
    uint8_t *tmpblob = (uint8_t *)malloc(model_n + 16);
    if (!toff || !tmpblob) { free(tmpblob); rc = TAURUS_BPE_E_NOMEM; goto fail; }
    {
        /* rank-ordered placement: first parse into (offset,len) per rank */
        uint32_t *lens = (uint32_t *)calloc(cap_tok, sizeof(uint32_t));
        uint32_t *poff = (uint32_t *)calloc(cap_tok, sizeof(uint32_t));
        uint8_t *seen = (uint8_t *)calloc(cap_tok, 1);
        if (!lens || !poff || !seen) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_NOMEM; goto fail; }
        size_t pos = 0, used = 0;
        uint32_t cnt = 0;
        while (pos < model_n) {
            size_t ls = pos;
            while (pos < model_n && model[pos] != '\n') pos++;
            size_t le = pos;
            if (pos < model_n) pos++;
            while (le > ls && (model[le - 1] == '\r' || model[le - 1] == ' ')) le--;
            if (le == ls) continue;
            size_t sp = ls;
            while (sp < le && model[sp] != ' ') sp++;
            if (sp == le) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
            char *endp = NULL;
            char numbuf[24];
            size_t nl = le - sp - 1;
            if (nl == 0 || nl >= sizeof numbuf) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
            memcpy(numbuf, model + sp + 1, nl);
            numbuf[nl] = 0;
            unsigned long rk = strtoul(numbuf, &endp, 10);
            if (*endp != 0 || rk >= cap_tok || seen[rk]) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
            long bl = b64_decode(model + ls, sp - ls, tmpblob + used);
            if (bl < 0) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
            poff[rk] = (uint32_t)used;
            lens[rk] = (uint32_t)bl;
            seen[rk] = 1;
            used += (size_t)bl;
            cnt++;
        }
        for (uint32_t r = 0; r < cnt; r++)
            if (!seen[r]) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
        n_base = cnt;
        if (max_added >= n_base && max_added + 1 - n_base > n_special) n_special = max_added + 1 - n_base;

        /* special names */
        sn.base = n_base;
        sn.count = n_special;
        sn.name = (char **)calloc(n_special, sizeof(char *));
        sn.nlen = (size_t *)calloc(n_special, sizeof(size_t));
        if (!sn.name || !sn.nlen) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_NOMEM; goto fail; }
        if (have_cfg) {
            if (json_scan_added((const char *)cfg, cfg_n, &sn, NULL) != TAURUS_BPE_OK) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_FORMAT; goto fail; }
        }
        size_t spec_bytes = 0;
        for (uint32_t k = 0; k < n_special; k++) {
            if (!sn.name[k]) {
                char tmp[48];
                int l = snprintf(tmp, sizeof tmp, "<|reserved_token_%u|>", (unsigned)(n_base + k));
                sn.name[k] = (char *)malloc((size_t)l + 1);
                if (!sn.name[k]) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_NOMEM; goto fail; }
                memcpy(sn.name[k], tmp, (size_t)l + 1);
                sn.nlen[k] = (size_t)l;
            }
            spec_bytes += sn.nlen[k];
        }

        t->n_base = n_base;
        t->n_vocab = n_base + n_special;
        t->blob = (uint8_t *)malloc(used + spec_bytes + 1);
        t->offs = (uint32_t *)malloc(((size_t)t->n_vocab + 1) * sizeof(uint32_t));
        if (!t->blob || !t->offs) { free(lens); free(poff); free(seen); free(tmpblob); rc = TAURUS_BPE_E_NOMEM; goto fail; }
        size_t o = 0;
        for (uint32_t r = 0; r < n_base; r++) {
            t->offs[r] = (uint32_t)o;
            memcpy(t->blob + o, tmpblob + poff[r], lens[r]);
            o += lens[r];
        }
        for (uint32_t k = 0; k < n_special; k++) {
            t->offs[n_base + k] = (uint32_t)o;
            memcpy(t->blob + o, sn.name[k], sn.nlen[k]);
            o += sn.nlen[k];
        }
        t->offs[t->n_vocab] = (uint32_t)o;
        free(lens); free(poff); free(seen);
    }
    free(tmpblob);

    /* hash table over base tokens */
    {
        uint32_t sz = 1024;
        while (sz < t->n_base * 2u) sz <<= 1;
        t->htab = (uint32_t *)calloc(sz, sizeof(uint32_t));
        if (!t->htab) { rc = TAURUS_BPE_E_NOMEM; goto fail; }
        t->hmask = sz - 1;
        for (uint32_t r = 0; r < t->n_base; r++) htab_insert(t, r);
        /* every single byte must be a token, otherwise BPE cannot terminate */
        for (int b = 0; b < 256; b++) {
            uint8_t c = (uint8_t)b;
            if (vocab_lookup(t, &c, 1) == NONE_RANK) { rc = TAURUS_BPE_E_FORMAT; goto fail; }
        }
    }

    /* special trie */
    {
        uint32_t cap = 1024;
        t->trie = (trie_node *)malloc(cap * sizeof(trie_node));
        if (!t->trie) { rc = TAURUS_BPE_E_NOMEM; goto fail; }
        t->trie[0].ch = 0; t->trie[0].child = -1; t->trie[0].sib = -1; t->trie[0].tok = -1;
        t->n_trie = 1;
        for (uint32_t k = 0; k < n_special; k++) {
            if (sn.nlen[k] == 0) continue;
            t->first_byte[(uint8_t)sn.name[k][0]] = 1;
            if ((rc = trie_add(t, &cap, (const uint8_t *)sn.name[k], sn.nlen[k], (int64_t)(n_base + k))) != 0) goto fail;
        }
    }

    for (uint32_t k = 0; k < n_special; k++) free(sn.name[k]);
    free(sn.name); free(sn.nlen);
    free(toff); free(model); free(cfg); free(dir); free(mp); free(cp);
    if (err) *err = TAURUS_BPE_OK;
    return t;

fail:
    if (sn.name) for (uint32_t k = 0; k < sn.count; k++) free(sn.name[k]);
    free(sn.name); free(sn.nlen);
    free(toff); free(model); free(cfg); free(dir); free(mp); free(cp);
    taurus_bpe_free(t);
    if (err) *err = rc;
    return NULL;
}

taurus_bpe *taurus_bpe_load(const char *path) { return taurus_bpe_load_ex(path, 0, NULL); }

int64_t taurus_bpe_special_id(const taurus_bpe *t, const char *name)
{
    if (!t || !name) return -1;
    int32_t cur = 0;
    for (const uint8_t *s = (const uint8_t *)name; *s; s++) {
        int32_t c = t->trie[cur].child, found = -1;
        while (c >= 0) {
            if (t->trie[c].ch == *s) { found = c; break; }
            c = t->trie[c].sib;
        }
        if (found < 0) return -1;
        cur = found;
    }
    return t->trie[cur].tok;
}

/* ------------------------------------------------------------------------------------------ */
/* UTF-8 + Unicode classes                                                                    */
/* ------------------------------------------------------------------------------------------ */

/* strict decode of one code point at s[i] (i < n).  Invalid -> U+FFFD, length 1. */
static inline uint32_t dec_cp(const uint8_t *s, size_t i, size_t n, unsigned *len)
{
    uint32_t c = s[i];
    if (c < 0x80) { *len = 1; return c; }
    if (c >= 0xC2 && c <= 0xDF) {
        if (i + 1 < n && (s[i + 1] & 0xC0) == 0x80) { *len = 2; return ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); }
    } else if (c >= 0xE0 && c <= 0xEF) {
        if (i + 2 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80) {
            uint32_t cp = ((c & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) { *len = 3; return cp; }
        }
    } else if (c >= 0xF0 && c <= 0xF4) {
        if (i + 3 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80 && (s[i + 3] & 0xC0) == 0x80) {
            uint32_t cp = ((c & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) | ((uint32_t)(s[i + 2] & 0x3F) << 6) |
                          (s[i + 3] & 0x3F);
            if (cp >= 0x10000 && cp <= 0x10FFFF) { *len = 4; return cp; }
        }
    }
    *len = 1;
    return 0xFFFD;
}

static inline unsigned cls_of(uint32_t cp)
{
    if (cp > 0x10FFFF) return TAURUS_CLS_OTHER;
    return taurus_cls_stage2[taurus_cls_stage1[cp >> 8]][cp & 0xFF];
}

/* ------------------------------------------------------------------------------------------ */
/* Pre-tokenizer                                                                              */
/* ------------------------------------------------------------------------------------------ */

#define IS_LM(c) ((c) == TAURUS_CLS_L || (c) == TAURUS_CLS_M)

/* Returns end offset of the match starting at i (i < n).  Always > i. */
static size_t pretok_next(const uint8_t *s, size_t i, size_t n)
{
    unsigned l0;
    uint32_t c0 = dec_cp(s, i, n, &l0);
    unsigned k0 = cls_of(c0);
    size_t j;

    /* alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c0 == '\'' && i + 1 < n) {
        unsigned l1;
        uint32_t c1 = dec_cp(s, i + 1, n, &l1);
        uint32_t f = c1 | 0x20; /* ASCII fold; U+017F (long s) folds to 's' under (?i) */
        if (c1 < 0x80) {
            if (f == 's' || f == 't' || f == 'm' || f == 'd') return i + 2;
            if (i + 2 < n && (s[i + 2] < 0x80)) {
                uint32_t g = s[i + 2] | 0x20;
                if ((f == 'r' && g == 'e') || (f == 'v' && g == 'e') || (f == 'l' && g == 'l')) return i + 3;
            }
        } else if (c1 == 0x017F) {
            return i + 1 + l1;
        }
    }

    /* alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (IS_LM(k0)) {
        j = i + l0;
        goto letters;
    }
    if (c0 != '\r' && c0 != '\n' && k0 != TAURUS_CLS_N && i + l0 < n) {
        unsigned l1;
        uint32_t c1 = dec_cp(s, i + l0, n, &l1);
        if (IS_LM(cls_of(c1))) {
            j = i + l0 + l1;
            goto letters;
        }
    }

    /* alt 3: \p{N} */
    if (k0 == TAURUS_CLS_N) return i + l0;

    /* alt 4: ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t p = i;
        if (c0 == ' ') p++;
        size_t q = p;
        while (q < n) {
            unsigned l;
            uint32_t c = dec_cp(s, q, n, &l);
            if (cls_of(c) != TAURUS_CLS_OTHER) break;
            q += l;
        }
        if (q > p) {
            while (q < n && (s[q] == '\r' || s[q] == '\n')) q++;
            return q;
        }
    }

    /* alts 5-7: k0 must be whitespace here */
    {
        size_t q = i, last_nl_end = 0, last_start = i;
        size_t count = 0;
        while (q < n) {
            unsigned l;
            uint32_t c = dec_cp(s, q, n, &l);
            if (cls_of(c) != TAURUS_CLS_WS) break;
            last_start = q;
            q += l;
            count++;
            if (c == '\r' || c == '\n') last_nl_end = q;
        }
        if (last_nl_end) return last_nl_end;            /* \s*[\r\n]+ */
        if (q >= n) return q;                           /* \s+(?!\S) at end of text: whole run */
        if (count >= 2) return last_start;              /* \s+(?!\S): give back the last char */
        return q;                                       /* \s+ */
    }

letters:
    while (j < n) {
        unsigned l;
        uint32_t c = dec_cp(s, j, n, &l);
        if (!IS_LM(cls_of(c))) break;
        j += l;
    }
    return j;
}

/* ------------------------------------------------------------------------------------------ */
/* BPE                                                                                        */
/* ------------------------------------------------------------------------------------------ */

typedef struct { uint32_t rank, i, e; } hent;

typedef struct {
    const taurus_bpe *t;
    uint32_t *out;
    size_t cap, count;
    int err;
    /* scratch */
    size_t scap;
    uint32_t *nxt, *prv, *rank;
    hent *heap;
    size_t hcap;
    uint8_t *nfcbuf;
    size_t nfccap;
} enc_ctx;

static inline void emit(enc_ctx *c, uint32_t id)
{
    if (c->count < c->cap) c->out[c->count] = id;
    c->count++;
}

static int scratch_reserve(enc_ctx *c, size_t L, int need_heap)
{
    if (L + 1 > c->scap) {
        size_t nc = c->scap ? c->scap : 256;
        while (nc < L + 1) nc *= 2;
        uint32_t *a = (uint32_t *)realloc(c->nxt, nc * sizeof(uint32_t));
        if (!a) return -1;
        c->nxt = a;
        a = (uint32_t *)realloc(c->prv, nc * sizeof(uint32_t));
        if (!a) return -1;
        c->prv = a;
        a = (uint32_t *)realloc(c->rank, nc * sizeof(uint32_t));
        if (!a) return -1;
        c->rank = a;
        c->scap = nc;
    }
    if (need_heap && 3 * L + 4 > c->hcap) {
        size_t nh = c->hcap ? c->hcap : 1024;
        while (nh < 3 * L + 4) nh *= 2;
        hent *h = (hent *)realloc(c->heap, nh * sizeof(hent));
        if (!h) return -1;
        c->heap = h;
        c->hcap = nh;
    }
    return 0;
}

static inline int hless(const hent *a, const hent *b) { return a->rank < b->rank || (a->rank == b->rank && a->i < b->i); }

static void sift_up(hent *h, size_t k)
{
    hent x = h[k];
    while (k > 0) {
        size_t p = (k - 1) >> 1;
        if (!hless(&x, &h[p])) break;
        h[k] = h[p];
        k = p;
    }
    h[k] = x;
}

static void sift_down(hent *h, size_t n, size_t k)
{
    hent x = h[k];
    for (;;) {
        size_t l = 2 * k + 1;
        if (l >= n) break;
        size_t r = l + 1, m = (r < n && hless(&h[r], &h[l])) ? r : l;
        if (!hless(&h[m], &x)) break;
        h[k] = h[m];
        k = m;
    }
    h[k] = x;
}

#define SIMPLE_LIMIT 48

static void encode_piece(enc_ctx *c, const uint8_t *p, size_t L)
{
    const taurus_bpe *t = c->t;
    uint32_t r = vocab_lookup(t, p, L);
    if (r != NONE_RANK) { emit(c, r); return; }
    if (L < 2) { c->err = TAURUS_BPE_E_FORMAT; return; } /* unreachable: all single bytes validated at load */

    int use_heap = L > SIMPLE_LIMIT;
    if (scratch_reserve(c, L, use_heap)) { c->err = TAURUS_BPE_E_NOMEM; return; }
    uint32_t *nxt = c->nxt, *prv = c->prv, *rank = c->rank;
    size_t i;
    for (i = 0; i <= L; i++) {
        nxt[i] = (uint32_t)(i + 1);
        prv[i] = (uint32_t)(i ? i - 1 : 0);
    }
    nxt[L] = (uint32_t)L;
    for (i = 0; i + 1 < L; i++) rank[i] = vocab_lookup(t, p + i, 2);
    rank[L - 1] = NONE_RANK;
    rank[L] = NONE_RANK;

    if (!use_heap) {
        for (;;) {
            uint32_t best = NONE_RANK;
            size_t bi = L;
            for (i = 0; i < L; i = nxt[i])
                if (rank[i] < best) { best = rank[i]; bi = i; }
            if (bi == L) break;
            uint32_t j = nxt[bi], nj = nxt[j];
            nxt[bi] = nj;
            if (nj < L) prv[nj] = (uint32_t)bi;
            rank[bi] = (nj < L) ? vocab_lookup(t, p + bi, nxt[nj] - bi) : NONE_RANK;
            if (bi > 0) {
                uint32_t pi = prv[bi];
                rank[pi] = vocab_lookup(t, p + pi, nj - pi);
            }
        }
    } else {
        hent *h = c->heap;
        size_t hn = 0;
        for (i = 0; i + 1 < L; i++)
            if (rank[i] != NONE_RANK) { h[hn].rank = rank[i]; h[hn].i = (uint32_t)i; h[hn].e = (uint32_t)(i + 2); hn++; }
        for (size_t k = hn / 2; k-- > 0;) sift_down(h, hn, k);
        while (hn) {
            hent top = h[0];
            h[0] = h[--hn];
            if (hn) sift_down(h, hn, 0);
            uint32_t bi = top.i;
            /* validity: node alive, rank unchanged, span end unchanged */
            if (rank[bi] != top.rank || nxt[bi] == NONE_RANK) continue;
            uint32_t j = nxt[bi];
            if (j >= L || nxt[j] != top.e) continue;
            uint32_t nj = nxt[j];
            nxt[j] = NONE_RANK; /* dead */
            rank[j] = NONE_RANK;
            nxt[bi] = nj;
            if (nj < L) prv[nj] = bi;
            rank[bi] = (nj < L) ? vocab_lookup(t, p + bi, nxt[nj] - bi) : NONE_RANK;
            if (rank[bi] != NONE_RANK) {
                h[hn].rank = rank[bi]; h[hn].i = bi; h[hn].e = nxt[nj]; sift_up(h, hn); hn++;
            }
            if (bi > 0) {
                uint32_t pi = prv[bi];
                rank[pi] = vocab_lookup(t, p + pi, nj - pi);
                if (rank[pi] != NONE_RANK) {
                    h[hn].rank = rank[pi]; h[hn].i = pi; h[hn].e = nj; sift_up(h, hn); hn++;
                }
            }
        }
    }
    for (i = 0; i < L; i = nxt[i]) {
        uint32_t id = vocab_lookup(t, p + i, nxt[i] - i);
        if (id == NONE_RANK) { c->err = TAURUS_BPE_E_FORMAT; return; }
        emit(c, id);
    }
}

/* ------------------------------------------------------------------------------------------ */
/* NFC                                                                                        */
/* ------------------------------------------------------------------------------------------ */

typedef struct { uint32_t *v; size_t n, cap; int bad; } u32vec;

static void vpush(u32vec *x, uint32_t c)
{
    if (x->n == x->cap) {
        size_t nc = x->cap ? x->cap * 2 : 256;
        uint32_t *nv = (uint32_t *)realloc(x->v, nc * sizeof(uint32_t));
        if (!nv) { x->bad = 1; return; }
        x->v = nv;
        x->cap = nc;
    }
    x->v[x->n++] = c;
}

static unsigned ccc_of(uint32_t cp)
{
    if (cp < 0x300) return 0;
    uint32_t lo = 0, hi = taurus_ccc_ranges_n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (cp < taurus_ccc_ranges[mid].lo) hi = mid;
        else if (cp > taurus_ccc_ranges[mid].hi) lo = mid + 1;
        else return taurus_ccc_ranges[mid].ccc;
    }
    return 0;
}

static void decompose_cp(uint32_t cp, u32vec *out)
{
    if (cp >= TAURUS_HANGUL_SBASE && cp < TAURUS_HANGUL_SBASE + TAURUS_HANGUL_SCOUNT) {
        uint32_t si = cp - TAURUS_HANGUL_SBASE;
        vpush(out, TAURUS_HANGUL_LBASE + si / TAURUS_HANGUL_NCOUNT);
        vpush(out, TAURUS_HANGUL_VBASE + (si % TAURUS_HANGUL_NCOUNT) / TAURUS_HANGUL_TCOUNT);
        if (si % TAURUS_HANGUL_TCOUNT) vpush(out, TAURUS_HANGUL_TBASE + si % TAURUS_HANGUL_TCOUNT);
        return;
    }
    if (cp >= 0xA0) {
        uint32_t lo = 0, hi = taurus_decomp_n;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (cp < taurus_decomp[mid].cp) hi = mid;
            else if (cp > taurus_decomp[mid].cp) lo = mid + 1;
            else {
                for (uint32_t k = 0; k < taurus_decomp[mid].len; k++) vpush(out, taurus_decomp_pool[taurus_decomp[mid].off + k]);
                return;
            }
        }
    }
    vpush(out, cp);
}

static uint32_t compose_pair(uint32_t a, uint32_t b)
{
    if (a >= TAURUS_HANGUL_LBASE && a < TAURUS_HANGUL_LBASE + TAURUS_HANGUL_LCOUNT && b >= TAURUS_HANGUL_VBASE &&
        b < TAURUS_HANGUL_VBASE + TAURUS_HANGUL_VCOUNT)
        return TAURUS_HANGUL_SBASE + ((a - TAURUS_HANGUL_LBASE) * TAURUS_HANGUL_VCOUNT + (b - TAURUS_HANGUL_VBASE)) * TAURUS_HANGUL_TCOUNT;
    if (a >= TAURUS_HANGUL_SBASE && a < TAURUS_HANGUL_SBASE + TAURUS_HANGUL_SCOUNT &&
        (a - TAURUS_HANGUL_SBASE) % TAURUS_HANGUL_TCOUNT == 0 && b > TAURUS_HANGUL_TBASE &&
        b < TAURUS_HANGUL_TBASE + TAURUS_HANGUL_TCOUNT)
        return a + (b - TAURUS_HANGUL_TBASE);
    uint32_t lo = 0, hi = taurus_comp_n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        const taurus_comp_ent *e = &taurus_comp[mid];
        if (a < e->a || (a == e->a && b < e->b)) hi = mid;
        else if (a > e->a || b > e->b) lo = mid + 1;
        else return e->c;
    }
    return 0;
}

/* returns 0 ok / E_NOMEM; out: malloc'd UTF-8 */
static int nfc_core(const uint8_t *s, size_t n, uint8_t **out, size_t *outn)
{
    u32vec d = { NULL, 0, 0, 0 };
    size_t i = 0;
    while (i < n) {
        unsigned l;
        uint32_t cp = dec_cp(s, i, n, &l);
        decompose_cp(cp, &d);
        i += l;
    }
    if (d.bad) { free(d.v); return TAURUS_BPE_E_NOMEM; }
    /* canonical ordering: stable insertion sort of runs with ccc != 0 */
    for (i = 1; i < d.n; i++) {
        unsigned cc = ccc_of(d.v[i]);
        if (cc == 0) continue;
        size_t k = i;
        while (k > 0) {
            unsigned pc = ccc_of(d.v[k - 1]);
            if (pc <= cc) break;
            uint32_t tmp = d.v[k - 1]; d.v[k - 1] = d.v[k]; d.v[k] = tmp;
            k--;
        }
    }
    /* composition */
    if (d.n) {
        size_t starter_pos = 0, comp_pos = 1;
        uint32_t starter = d.v[0];
        unsigned last = ccc_of(starter);
        if (last != 0) last = 256;
        for (i = 1; i < d.n; i++) {
            uint32_t ch = d.v[i];
            unsigned cc = ccc_of(ch);
            uint32_t comp = compose_pair(starter, ch);
            if (comp && (last < cc || last == 0)) {
                d.v[starter_pos] = comp;
                starter = comp;
            } else {
                if (cc == 0) { starter_pos = comp_pos; starter = ch; }
                last = cc;
                d.v[comp_pos++] = ch;
            }
        }
        d.n = comp_pos;
    }
    uint8_t *o = (uint8_t *)malloc(d.n * 4 + 1);
    if (!o) { free(d.v); return TAURUS_BPE_E_NOMEM; }
    size_t k = 0;
    for (i = 0; i < d.n; i++) k += put_utf8(d.v[i], (char *)o + k);
    free(d.v);
    *out = o;
    *outn = k;
    return TAURUS_BPE_OK;
}

int taurus_bpe_nfc(const char *utf8, size_t len, char *out, size_t cap, size_t *n)
{
    uint8_t *o = NULL;
    size_t on = 0;
    int rc = nfc_core((const uint8_t *)utf8, len, &o, &on);
    if (rc) return rc;
    if (n) *n = on;
    if (on > cap) { free(o); return TAURUS_BPE_E_CAP; }
    if (on) memcpy(out, o, on);
    free(o);
    return TAURUS_BPE_OK;
}

/* ------------------------------------------------------------------------------------------ */
/* Encode / decode                                                                            */
/* ------------------------------------------------------------------------------------------ */

static void encode_segment(enc_ctx *c, const uint8_t *s, size_t n)
{
    if (n == 0) return;
    if (c->t->flags & TAURUS_BPE_LOAD_NFC) {
        size_t k;
        for (k = 0; k < n; k++)
            if (s[k] >= 0xCC) break; /* everything below U+0300 is NFC-stable */
        if (k < n) {
            uint8_t *o = NULL;
            size_t on = 0;
            int rc = nfc_core(s, n, &o, &on);
            if (rc) { c->err = rc; return; }
            free(c->nfcbuf);
            c->nfcbuf = o;
            c->nfccap = on;
            s = o;
            n = on;
        }
    }
    size_t i = 0;
    while (i < n) {
        size_t j = pretok_next(s, i, n);
        encode_piece(c, s + i, j - i);
        if (c->err) return;
        i = j;
    }
}

/* find the leftmost special token at or after `from`; longest on tie. */
static int find_special(const taurus_bpe *t, const uint8_t *s, size_t from, size_t n, size_t *pos, size_t *slen, uint32_t *id)
{
    for (size_t i = from; i < n; i++) {
        if (!t->first_byte[s[i]]) continue;
        int32_t cur = 0;
        int64_t best = -1;
        size_t best_len = 0, k = i;
        while (k < n) {
            int32_t c = t->trie[cur].child, found = -1;
            while (c >= 0) {
                if (t->trie[c].ch == s[k]) { found = c; break; }
                c = t->trie[c].sib;
            }
            if (found < 0) break;
            cur = found;
            k++;
            if (t->trie[cur].tok >= 0) { best = t->trie[cur].tok; best_len = k - i; }
        }
        if (best >= 0) { *pos = i; *slen = best_len; *id = (uint32_t)best; return 1; }
    }
    return 0;
}

int taurus_bpe_encode(const taurus_bpe *t, const char *utf8, size_t len, uint32_t *out_ids, size_t cap, size_t *n,
                      int add_special)
{
    if (!t || (!utf8 && len) || (!out_ids && cap)) return TAURUS_BPE_E_ARG;
    enc_ctx c;
    memset(&c, 0, sizeof c);
    c.t = t;
    c.out = out_ids;
    c.cap = cap;
    const uint8_t *s = (const uint8_t *)utf8;
    size_t pos = 0;
    while (pos < len || (pos == 0 && len == 0)) {
        size_t sp = len, sl = 0;
        uint32_t id = 0;
        int have = 0;
        if (add_special & TAURUS_BPE_PARSE_SPECIAL) have = find_special(t, s, pos, len, &sp, &sl, &id);
        encode_segment(&c, s + pos, sp - pos);
        if (c.err) break;
        if (!have) break;
        emit(&c, id);
        pos = sp + sl;
        if (pos >= len) break;
    }
    int rc = c.err;
    free(c.nxt); free(c.prv); free(c.rank); free(c.heap); free(c.nfcbuf);
    if (rc) return rc;
    if (n) *n = c.count;
    return c.count > cap ? TAURUS_BPE_E_CAP : TAURUS_BPE_OK;
}

int taurus_bpe_decode(const taurus_bpe *t, const uint32_t *ids, size_t n_ids, char *out, size_t cap, size_t *n, int flags)
{
    if (!t || (!ids && n_ids) || (!out && cap)) return TAURUS_BPE_E_ARG;
    size_t total = 0;
    for (size_t i = 0; i < n_ids; i++) {
        uint32_t id = ids[i];
        if (id >= t->n_vocab) return TAURUS_BPE_E_ARG;
        if ((flags & TAURUS_BPE_SKIP_SPECIAL) && id >= t->n_base) continue;
        size_t l = t->offs[id + 1] - t->offs[id];
        if (total + l <= cap && l) memcpy(out + total, t->blob + t->offs[id], l);
        total += l;
    }
    if (n) *n = total;
    return total > cap ? TAURUS_BPE_E_CAP : TAURUS_BPE_OK;
}

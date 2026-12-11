/*
 * taurus_bpe.h - zero-dependency C11 byte-level BPE tokenizer (Qwen4 / tiktoken family).
 *
 * Reproduces, bit-for-bit, the token IDs of the reference tokenizer used by the
 * Qwen4-35B-A3B server (tiktoken.model ranks + the Qwen4 pre-tokenizer regex
 * + special tokens matched before pre-tokenization).  See native/taurus_bpe.c
 * for the exact semantics and scripts/bpe_parity.py for the parity harness.
 *
 * Model files (the loader accepts the model DIRECTORY, or any file inside it
 * such as tokenizer.json / tokenizer_config.json / tiktoken.model):
 *   tiktoken.model          required: "<base64 token bytes> <rank>" per line
 *   tokenizer_config.json   optional: added_tokens_decoder names the special tokens
 *                           (ids n_base .. n_base+275; unnamed slots become
 *                           "<|reserved_token_N|>", exactly as Qwen4Tokenizer does)
 *
 * Thread safety: a loaded taurus_bpe is immutable; encode/decode may be called
 * concurrently from many threads on the same handle.
 */
#ifndef TAURUS_BPE_H
#define TAURUS_BPE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct taurus_bpe taurus_bpe;

/* Return codes (negative = error). */
#define TAURUS_BPE_OK       0
#define TAURUS_BPE_E_IO    (-1)  /* cannot open/read a model file          */
#define TAURUS_BPE_E_FORMAT (-2) /* malformed model file                   */
#define TAURUS_BPE_E_NOMEM (-3)
#define TAURUS_BPE_E_CAP   (-4)  /* output buffer too small; *n holds the required size */
#define TAURUS_BPE_E_ARG   (-5)  /* bad argument / token id out of range   */

/* Load flags. */
#define TAURUS_BPE_LOAD_NFC 1u   /* apply Unicode NFC to every text segment before
                                    pre-tokenization (HF `NFC` normalizer).  The Qwen4
                                    tiktoken pipeline has NO normalizer, so this is OFF
                                    by default; it exists for tokenizer.json variants
                                    that declare {"type":"NFC"}. */

/* Encode/decode flags (the `flags` / `add_special` argument). */
#define TAURUS_BPE_PARSE_SPECIAL 1 /* encode: recognise special-token strings such as
                                      "<|im_start|>" anywhere in the text and emit their id
                                      (== tiktoken allowed_special="all").  0 = treat them as
                                      ordinary text (== disallowed_special=()).
                                      NOTE: Qwen4 has bos_token=null and add_bos_token=false, so
                                      no BOS/EOS is ever added automatically. */
#define TAURUS_BPE_SKIP_SPECIAL  1 /* decode: drop special-token ids (id >= n_base) */

/* Load.  Returns NULL on failure (reason in *err when err != NULL). */
taurus_bpe *taurus_bpe_load_ex(const char *path, unsigned load_flags, int *err);
taurus_bpe *taurus_bpe_load(const char *path);          /* load_flags = 0 */
void        taurus_bpe_free(taurus_bpe *tok);           /* NULL-safe */
const char *taurus_bpe_strerror(int code);

/* Vocabulary info. */
uint32_t taurus_bpe_n_vocab(const taurus_bpe *tok);     /* base + special */
uint32_t taurus_bpe_n_base(const taurus_bpe *tok);      /* ordinary (mergeable) tokens */
/* id of an exact special-token string, or -1. */
int64_t  taurus_bpe_special_id(const taurus_bpe *tok, const char *name);
/* raw bytes of a token (valid for the lifetime of tok), NULL if id out of range. */
const uint8_t *taurus_bpe_token_bytes(const taurus_bpe *tok, uint32_t id, size_t *len);

/*
 * Encode UTF-8 text.  Invalid UTF-8 bytes are treated as U+FFFD for classification
 * but are still encoded as their raw bytes.
 * out_ids may be NULL when cap == 0 (count-only).  On success *n = number of ids.
 * If cap is too small, returns TAURUS_BPE_E_CAP and sets *n to the required count.
 */
int taurus_bpe_encode(const taurus_bpe *tok, const char *utf8, size_t len,
                      uint32_t *out_ids, size_t cap, size_t *n, int add_special);

/*
 * Decode ids to raw bytes (the exact concatenation of token bytes; call
 * bytes.decode("utf-8","replace") on it to match tiktoken/HF decode).
 * flags: 0 or TAURUS_BPE_SKIP_SPECIAL.  out may be NULL when cap == 0.
 * On TAURUS_BPE_E_CAP *n is the required size.  Out-of-range id => TAURUS_BPE_E_ARG.
 */
int taurus_bpe_decode(const taurus_bpe *tok, const uint32_t *ids, size_t n_ids,
                      char *out, size_t cap, size_t *n, int flags);

/* Unicode NFC of a UTF-8 buffer (exposed for testing).  Same cap/n convention. */
int taurus_bpe_nfc(const char *utf8, size_t len, char *out, size_t cap, size_t *n);

#ifdef __cplusplus
}
#endif

#endif /* TAURUS_BPE_H */

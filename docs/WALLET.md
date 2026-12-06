# WALLET — the opt-in, gated agent wallet

`qwen_learning/wallet.py` is a deliberately small Bitcoin P2WPKH wallet
surface for the harness: read an address, look up a balance, request a
spend, and (ask mode) return a signed transaction for the operator to
broadcast. It is a **library**, not a chat/tool capability: nothing in the
agent loop, the service API, or the harness tool schema can reach it yet.
That gap is intentional - money is the one surface that ships behind a
review step - and it is recorded under "Not wired in" below.

Status: opt-in only, testnet by default, 20 tests / 77 subtests green
(`python -m pytest tests/test_wallet.py -q`).

Dependencies: `ecdsa` (pure Python secp256k1) is declared in
`pyproject.toml` so it installs with the package; the wallet is the only
module that uses it. Nothing else in the harness needs it.

## Safety contract

| Door | Default | Meaning |
| --- | --- | --- |
| `HELIX_WALLET_ENABLED` | unset (off) | `on` arms the module; everything below is inert otherwise |
| `HELIX_WALLET_NETWORK` | `testnet` | only `mainnet` or `testnet`; mainnet must be explicit |
| `HELIX_WALLET_WIF` | empty | the private key, read once from the environment |
| `HELIX_WALLET_MAX_SATOSHIS` | `10000` | hard per-spend cap; values below 1 are clamped to 1 |
| `HELIX_WALLET_AUTO_SPEND` | unset (ask mode) | `on` permits the module to POST the signed tx itself |

- **The WIF never surfaces.** It is read once into a private key object and
  is never echoed, logged, serialized, written to the pending/audit files,
  or included in any result. A contract test asserts the WIF and its last
  20 characters appear nowhere in the address dict, pending file, or audit
  log.
- **Ask mode is the default.** `approve_spend` signs and returns
  `signed_hex` with status `signed_awaiting_operator`; the module does not
  broadcast. Only `HELIX_WALLET_AUTO_SPEND=on` posts the tx.
- **Every action is audited** to `<state>/wallet-audit.jsonl` (JSON lines,
  event + detail, never the key).
- **Amounts are integer satoshis**, bounded by dust (546 sat) and the cap;
  non-integers, floats, and booleans are rejected.
- **Network claims are honest.** `balance` only reports `satoshis` when the
  Blockstream API answered; on any error it returns `{"error": ...}` and no
  number. A failed UTXO fetch rejects the spend instead of inventing one.

## Keys and addresses

1. WIF is base58check-decoded and checked against the configured network
   prefix (mainnet `0x80`, testnet `0xEF`) and the compressed-key marker.
2. The key becomes a compressed secp256k1 public key (prefix `02`/`03`).
3. `HASH160` (RIPEMD160 of SHA256) of the public key is the witness
   program; the address is `bc1...`/`tb1...` (P2WPKH, BIP141).

Reference: private key 1 gives `bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4`,
the canonical BIP173 example that the tests pin.

## bech32 and bech32m (BIP173 / BIP350)

The codec has two layers:

- **Raw codec** - `_bech32_encode_generic(hrp, data5, const)` and
  `_bech32_decode_generic(address)`. These implement the BIP173/BIP350
  code itself: mixed case rejected, lowercased form checksummed, max 90
  characters, lowercase printable-ASCII HRP (33..126), last six symbols
  are the checksum, and the checksum constant selects bech32
  (`BECH32_CONST = 1`) or bech32m (`BECH32M_CONST = 0x2BC830A3`).
- **Wallet gate** - `bech32_encode(hrp, witver, witprog)` and
  `bech32_decode(address)` apply the segregated-witness rules on top:
  - witness v0 must use bech32 with a 20- or 32-byte program (BIP141),
  - witness v1-v16 must use bech32m with a 2-40-byte program (BIP350),
  - `_convertbits` is the BIP173 reference conversion and rejects invalid
    8-from-5 padding ("zero padding of more than 4 bits", "non-zero
    padding"),
  - only the Bitcoin HRPs `bc` (mainnet) and `tb` (testnet/signet) are
    accepted as spendable destinations.

### What was fixed

The module previously shipped with a broken `bech32_decode` and a test
file whose "expected program bytes" could not be produced by any correct
decode/encode pair: for the generic `abcdef1...` BIP173 string it expected
`bytes(range(32))` (the raw 5-bit symbols), and its split-vector program
bytes diverged from every possible conversion at byte 27. Since no codec
could satisfy decode-then-encode round trips for those values, the fix
implements the BIPs properly and replaces the fabricated vectors with the
authoritative ones.

The test suite now pins, directly from the BIP text (fetched while
fixing - not transcribed by hand):

- **BIP173 generic bech32**: 7 valid strings (decode + re-encode round
  trip, `abcdef1...` payload equals `[0..31]`) and 12 invalid strings
  (including out-of-range HRP characters, over-length, missing separator,
  empty HRP, bad checksum, uppercase-HRP checksum mismatch).
- **BIP350 generic bech32m**: 7 valid strings round-trip and 14 invalid
  strings are rejected; bech32 and bech32m are proven disjoint (exactly
  one checksum constant validates each string).
- **BIP350 native segwit vectors**: all 8 valid addresses decode to their
  real witness version/program, re-encode to the published address, and
  translate to the published `scriptPubKey` hex; all 15 invalid addresses
  are rejected (wrong HRP, bech32-vs-bech32m checksum, invalid witness
  version, 1-byte and 41-byte programs, v0 program length, mixed case,
  bad padding, empty data section).

## Transactions (BIP143)

The signing path is checked against Bitcoin's own reference material:

- The P2WPKH sighash builder reproduces the BIP143 reference digest
  `c37af311...78cb670` from the vector's parts.
- Signing that digest with the BIP's key reproduces Bitcoin Core's
  reference DER signature exactly, plus the `SIGHASH_ALL` byte. This
  pins deterministic RFC6979 nonces, low-S canonicalization, and the
  DER encoding to the reference implementation.
- The tx is a single-input segwit transaction: version 2, marker/flag,
  one P2WPKH input, the payment output, an optional change output back to
  the same key (dropped below dust), witness stack `[signature, pubkey]`.

## Spend flow

```
request_spend(to, satoshis, memo)
  -> validate network/dust/cap/destination (bech32_decode, v0, same HRP)
  -> persist {to, satoshis, memo, at, status:"pending"} to wallet-pending.json
  -> audit "spend_requested"
  -> {"status": "pending_approval", "request_id": ...}

approve_spend(request_id)
  -> load pending request (atomic rewrite via tempfile + os.replace)
  -> fetch UTXOs and a 1-block fee estimate
  -> pick the largest UTXO, sign BIP143, serialize the segwit tx
  -> ask mode: {"status":"signed_awaiting_operator", "signed_hex": ...}
  -> auto mode: POST /tx, {"status":"broadcast", "broadcast_result": ...}
  -> audit "spend_signed" / "spend_failed" / "broadcast_failed"
```

A request can only be approved once (`status` moves off `pending`). A
request whose broadcast fails in auto mode still returns the signed hex
and audits the failure - the signature is not re-made.

## Honest limits

- P2WPKH only: spend requests validate a v0 destination and pay to it;
  the change output is the wallet's own key. Taproot (bech32m) addresses
  decode correctly but are not spendable through this flow yet.
- Single largest UTXO, fixed 110-vbyte fee estimate against the API's
  1-block target. No coin selection, RBF/CPFP, PSBT, or hardware wallet.
- No fee bumping, no watch-only mode, no multi-signature.
- Blockstream's API is the only network source; no fallback endpoint.
- **Not wired in:** there is no CLI command, service endpoint, harness
  tool, or chat command for the wallet. Wiring it in (a token-gated
  `/api/wallet` with the same ask-mode operator approval, plus tests for
  the exposure) is a deliberate next step, not an oversight.

## Tests

```
python -m pytest tests/test_wallet.py -q
# 20 passed, 77 subtests passed
```

- `Bech32VectorTests`: BIP173/BIP350 generic and segwit vectors above,
  disjointness, canonical P2WPKH addresses, encode-length rejection.
- `Bip143VectorTests`: reference sighash, reference DER signature, the
  builder reproducing the single-input vector.
- `WalletContractTests`: disabled by default (no audit file), address
  derivation from WIF, network mismatch rejection, cap/dust/address
  rejection, ask-mode sign-without-broadcast, auto-spend broadcast, honest
  offline/insufficient-funds behavior, and the key never surfacing.

## References

- BIP141 (segwit), BIP143 (transaction signatures), BIP173 (bech32),
  BIP350 (bech32m).
- BIP173 test-vector recovery: the fix re-fetched
  `bip-0173.mediawiki` and `bip-0350.mediawiki` from the bitcoin/bips
  repository and parsed the vectors, so the pinned strings are the spec's,
  not a recollection.

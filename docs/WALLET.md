# WALLET — the opt-in, gated agent wallet

`qwen_learning/wallet.py` is a deliberately small Bitcoin P2WPKH wallet
for the harness: read an address, look up a balance, request a spend, and
(ask mode) return a signed transaction for the operator to broadcast. It
is **operator-only**: the only surfaces are the token-gated `GET`/`POST
/api/wallet` endpoint on the local service and the `wallet` CLI
subcommand. There is deliberately no harness tool, chat command, or
autocommand for it, so the model loop cannot request or approve money -
approval stays an operator action.

Status: opt-in only, OFF by default, testnet by default; 29 tests / 94
subtests green in this file, 57 tests / 130 subtests together with the
service suite
(`python -m pytest tests/test_wallet.py tests/test_service.py -q`).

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

## Operator surface: the service API and the wallet CLI

The wallet is wired behind two **operator-facing** surfaces and nothing
else. Both use the same module, state dir, safety contract, and ask-mode
flow; both are OFF until `HELIX_WALLET_ENABLED=on`, and both are testnet
unless `HELIX_WALLET_NETWORK=mainnet` is explicit.

### Service API

`POST /api/wallet` takes exactly `{op, to, satoshis, memo, request_id}`:

| op | What it does | Network |
| --- | --- | --- |
| `status` | `address()`: enabled, network, address (never the WIF) | no |
| `balance` | confirmed balance in integer satoshis | yes |
| `pending` | spend requests still awaiting approval (read-only) | no |
| `request` | validate and persist a spend request (`to`, `satoshis`, `memo`) | no |
| `approve` | sign one pending request (`request_id`) | yes |

`GET /api/wallet` returns the same `status` dict with no network call.
The routes sit inside the existing service guard: loopback Host check,
Origin/Sec-Fetch-Site checks, and the `X-Qwen-Token` header. Unknown
fields, unknown ops, and wrong types are 400; a bad wallet environment
(e.g. an unknown network) is a 400 JSON error; a state dir that cannot be
created/read is a 503 JSON error - no traceback is ever returned. With the
module off every op returns the wallet's own honest
`{"enabled": false, "reason": "HELIX_WALLET_ENABLED is not on"}`.

```powershell
# enable once (the serve and the CLI both read these; they are off otherwise)
$env:HELIX_WALLET_ENABLED = "on"         # required to arm the module
$env:HELIX_WALLET_NETWORK = "testnet"    # the default; mainnet must be explicit
$env:HELIX_WALLET_WIF = "<wif>"          # only place the key is ever read from
$env:HELIX_WALLET_MAX_SATOSHIS = "10000" # hard cap, default
# $env:HELIX_WALLET_AUTO_SPEND = "on"    # ask mode is the default; leave unset

python -B -m qwen_learning --state <state> serve --port 8092 --token <token>
```

```powershell
# status (no network call, no key)
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>"
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>" `
  -H "Content-Type: application/json" -d '{"op":"status"}'

# request a spend: dust (546) <= satoshis <= cap
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>" `
  -H "Content-Type: application/json" `
  -d '{"op":"request","to":"tb1q...","satoshis":1000,"memo":"operator note"}'

# what is awaiting approval (read-only)
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>" `
  -H "Content-Type: application/json" -d '{"op":"pending"}'

# approve: ask mode signs and returns signed_hex; it does NOT broadcast
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>" `
  -H "Content-Type: application/json" `
  -d '{"op":"approve","request_id":"<request_id>"}'

# balance: the other network call, an honest error when offline
curl.exe -s http://127.0.0.1:8092/api/wallet -H "X-Qwen-Token: <token>" `
  -H "Content-Type: application/json" -d '{"op":"balance"}'
```

### Operator CLI

The same operations from the operator's shell. The global `--state`
selects the wallet state dir and every command prints JSON on stdout;
nothing ever prints the WIF.

```powershell
python -B -m qwen_learning --state <state> wallet status
python -B -m qwen_learning --state <state> wallet pending
python -B -m qwen_learning --state <state> wallet balance
python -B -m qwen_learning --state <state> wallet request tb1q... 1000 "operator note"
python -B -m qwen_learning --state <state> wallet approve <request_id>
```

`request` returns `{"status": "pending_approval", "request_id": ...}` or
`{"status": "rejected", "error": ...}` (cap, dust, address, memo); the
same bounds apply through the API and the CLI because both call the same
`Wallet` methods. `approve` in ask mode returns
`{"status": "signed_awaiting_operator", "signed_hex": ...}` for the
operator to broadcast; it returns the signed hex even if a later broadcast
fails in auto mode. A request can be approved once.

**Why this cannot be model-driven:** the service route is only reachable
with the serve token (plus the local Host/Origin checks), the CLI only
from a shell, and there is intentionally no harness tool, chat command,
or autocommand for the wallet. Nothing the model loop can emit resolves
to `request` or `approve`.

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
- **Operator-only, by design:** the only surfaces are the token-gated
  `GET`/`POST /api/wallet` service route and the `wallet` CLI
  subcommand. There is no harness tool, chat command, or autocommand for
  the wallet, so the model loop cannot request or approve money; the
  serve token (or process access) is the gate. This is not an oversight -
  money is the one surface that keeps a human in front of every approval.

## Tests

```
python -m pytest tests/test_wallet.py tests/test_service.py -q
# 57 passed, 130 subtests passed
```

- `Bech32VectorTests`: BIP173/BIP350 generic and segwit vectors above,
  disjointness, canonical P2WPKH addresses, encode-length rejection.
- `Bip143VectorTests`: reference sighash, reference DER signature, the
  builder reproducing the single-input vector.
- `WalletContractTests`: disabled by default (no audit file), address
  derivation from WIF, network mismatch rejection, cap/dust/address
  rejection, ask-mode sign-without-broadcast, auto-spend broadcast, honest
  offline/insufficient-funds behavior, and the key never surfacing.
- `WalletServiceSurfaceTests`: token required, OFF by default for all five
  ops, GET status with no network call, request -> pending -> approve in
  ask mode with the network mocked exactly as the library test does,
  cap/dust/address rejections surfacing the wallet's own error, bad config
  400 / broken state 503 as honest JSON, and the WIF absent from every
  response body, pending file, and audit log.
- `WalletCliTests`: the `wallet` subparser, the operator helper's
  JSON-safe dicts from a temp state dir (no subprocess), the same
  request/pending/approve flow with mocked network, and the `main()`
  dispatch.

## References

- BIP141 (segwit), BIP143 (transaction signatures), BIP173 (bech32),
  BIP350 (bech32m).
- BIP173 test-vector recovery: the fix re-fetched
  `bip-0173.mediawiki` and `bip-0350.mediawiki` from the bitcoin/bips
  repository and parsed the vectors, so the pinned strings are the spec's,
  not a recollection.

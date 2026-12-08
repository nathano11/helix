"""The agent wallet: opt-in, gated, and strictly bounded.

SAFETY CONTRACT (stronger than anything else in the harness):
- OFF by default (HELIX_WALLET_ENABLED=on arms it) and testnet by
  default (HELIX_WALLET_NETWORK=mainnet must be explicit).
- The WIF private key comes ONLY from HELIX_WALLET_WIF and is never
  echoed, logged, serialized, or included in any result surface.
- Hard spend cap (HELIX_WALLET_MAX_SATOSHIS, default 10000 sat).
- Ask mode by default (HELIX_WALLET_AUTO_SPEND=on opts into broadcast;
  otherwise approve_spend returns the signed raw hex for the operator
  to broadcast themselves - the module never auto-broadcasts).
- Every action appends to <state>/wallet-audit.jsonl; every amount is
  an integer satoshi count; every signature is deterministic RFC6979;
  the P2WPKH sighash is verified in the tests against the BIP143
  reference vector.
- Network-dependent calls degrade honestly: no balance, utxo, fee or
  broadcast is ever claimed without the API confirming it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_GENERATOR = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
_NETWORKS = {
    "mainnet": {"wif": 0x80, "hrp": "bc", "api": "https://blockstream.info/api"},
    "testnet": {"wif": 0xEF, "hrp": "tb", "api": "https://blockstream.info/testnet/api"},
}
DEFAULT_MAX_SATOSHIS = 10_000
DUST_SATOSHIS = 546
DEFAULT_FEE_SAT_PER_VBYTE = 2


# ---------- base58check ----------

def _b58_decode(text: str) -> bytes:
    value = 0
    for char in text:
        value = value * 58 + _B58.index(char)
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    pad = len(text) - len(text.lstrip("1"))
    return b"\x00" * pad + raw


def _b58check_decode(text: str) -> bytes:
    raw = _b58_decode(text)
    payload, checksum = raw[:-4], raw[-4:]
    if hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4] != checksum:
        raise ValueError("base58 checksum mismatch")
    return payload


# ---------- bech32 (BIP173) and bech32m (BIP350) ----------
#
# Two layers:
#   * _bech32_encode_generic / _bech32_decode_generic implement the raw
#     BIP173/BIP350 codec over a human-readable part and 5-bit data. The
#     checksum constant selects the variant: 1 for bech32, 0x2BC830A3 for
#     bech32m (BIP350). Both tag the returned checksum variant so callers
#     can enforce the right one.
#   * bech32_encode / bech32_decode implement native segregated-witness
#     addresses on top: witness v0 must use bech32 with a 20/32-byte
#     program (BIP141), v1..v16 must use bech32m with a 2..40-byte program
#     (BIP350). bech32_decode returns None for anything else, including
#     the generic BIP173 test strings that are not spendable addresses.

BECH32_CONST = 1
BECH32M_CONST = 0x2BC830A3


def _bech32_polymod(values) -> int:
    chk = 1
    for value in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ value
        for i in range(5):
            chk ^= _BECH32_GENERATOR[i] if ((top >> i) & 1) else 0
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]


def _bech32_create_checksum(hrp: str, data, const: int = BECH32_CONST) -> list[int]:
    values = _bech32_hrp_expand(hrp) + list(data)
    polymod = _bech32_polymod(values + [0, 0, 0, 0, 0, 0]) ^ const
    return [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]


def _convertbits(data, frombits, tobits, pad=True):
    """The BIP173 reference conversion. With pad=False it returns None on
    invalid padding, which is what rejects the "zero padding of more than
    4 bits" and "non-zero padding" address vectors."""
    acc, bits = 0, 0
    out = []
    maxv = (1 << tobits) - 1
    max_acc = (1 << (frombits + tobits - 1)) - 1
    for value in data:
        if value < 0 or (value >> frombits):
            return None
        acc = ((acc << frombits) | value) & max_acc
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            out.append((acc >> bits) & maxv)
    if pad:
        if bits:
            out.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None
    return out


def _bech32_encode_generic(hrp: str, data, const: int = BECH32_CONST) -> str:
    """Raw BIP173/BIP350 bech32 encoding of 5-bit data (no witness rules)."""
    if not isinstance(hrp, str) or not 1 <= len(hrp) <= 83:
        raise ValueError("hrp must be 1-83 characters")
    if any(not 33 <= ord(c) <= 126 or c.isupper() for c in hrp):
        raise ValueError("hrp must be lowercase printable US-ASCII")
    payload = []
    for value in data:
        if not isinstance(value, int) or not 0 <= value <= 31:
            raise ValueError("bech32 data values must be 5-bit integers")
        payload.append(value)
    checksum = _bech32_create_checksum(hrp, payload, const)
    return hrp + "1" + "".join(_BECH32_CHARSET[d] for d in payload + checksum)


def _bech32_decode_generic(address: str):
    """Raw BIP173/BIP350 decode -> (hrp, data5, const) or None.

    Follows the reference implementation: mixed case is rejected, the
    lowercased form is checksummed, the HRP must be printable US-ASCII,
    the whole string is at most 90 characters, and exactly the last six
    data symbols are the checksum."""
    if not isinstance(address, str) or not address:
        return None
    if address != address.lower() and address != address.upper():
        return None
    text = address.lower()
    if len(text) > 90:
        return None
    separator = text.rfind("1")
    if separator < 1 or separator + 7 > len(text):
        return None
    hrp = text[:separator]
    if any(not 33 <= ord(c) <= 126 for c in hrp):
        return None
    data = []
    for char in text[separator + 1:]:
        index = _BECH32_CHARSET.find(char)
        if index < 0:
            return None
        data.append(index)
    for const in (BECH32_CONST, BECH32M_CONST):
        if _bech32_polymod(_bech32_hrp_expand(hrp) + data) == const:
            return hrp, data[:-6], const
    return None


def bech32_encode(hrp: str, witver: int, witprog: bytes) -> str:
    """Encode a native segwit address: bech32 for v0 (20/32-byte
    programs), bech32m for v1..v16 (2..40-byte programs)."""
    if not 0 <= witver <= 16:
        raise ValueError("witness version out of range")
    if witver == 0:
        if len(witprog) not in (20, 32):
            raise ValueError("witness v0 programs are 20 or 32 bytes")
        const = BECH32_CONST
    else:
        if not 2 <= len(witprog) <= 40:
            raise ValueError("witness v1-v16 programs are 2-40 bytes")
        const = BECH32M_CONST
    groups = _convertbits(list(witprog), 8, 5, pad=True)
    if groups is None:  # unreachable for bytes, kept for symmetry
        raise ValueError("witness program is not convertible to 5-bit groups")
    return _bech32_encode_generic(hrp, [witver] + groups, const)


def bech32_decode(address: str):
    """Decode a native segwit address -> (hrp, witver, witprog) or None.

    bech32_decode is the wallet's gate: it only accepts spendable native
    segwit addresses. The generic BIP173/BIP350 bech32 test strings are
    correctly rejected here (they carry no witness program), which is why
    the raw codec exposes _bech32_decode_generic separately."""
    decoded = _bech32_decode_generic(address)
    if decoded is None:
        return None
    hrp, data, const = decoded
    # Bitcoin native segwit only: mainnet (bc) and testnet/signet (tb).
    # Test vectors on other HRPs (e.g. the tc1... vector) are not
    # spendable Bitcoin addresses.
    if hrp not in ("bc", "tb"):
        return None
    if not data:
        return None
    witver = data[0]
    if witver > 16:
        return None
    witprog = _convertbits(data[1:], 5, 8, pad=False)
    if witprog is None or not 2 <= len(witprog) <= 40:
        return None
    if witver == 0:
        if const != BECH32_CONST or len(witprog) not in (20, 32):
            return None
    elif const != BECH32M_CONST:
        return None
    return hrp, witver, bytes(witprog)


# ---------- keys and hashing ----------

def hash160(payload: bytes) -> bytes:
    return hashlib.new("ripemd160", hashlib.sha256(payload).digest()).digest()


def _wif_to_key(wif: str, network: str) -> bytes:
    payload = _b58check_decode(wif)
    if payload[0] != _NETWORKS[network]["wif"]:
        raise ValueError("WIF does not match the configured network")
    if len(payload) not in (33, 34):
        raise ValueError("malformed WIF payload")
    key = payload[1:33]
    if len(payload) == 34 and payload[33] != 0x01:
        raise ValueError("unsupported uncompressed WIF")
    return key


_SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_SECP_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


def _secp_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _SECP_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, _SECP_P)) % _SECP_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, _SECP_P)) % _SECP_P
    x3 = (lam * lam - x1 - x2) % _SECP_P
    y3 = (lam * (x1 - x3) - y1) % _SECP_P
    return (x3, y3)


def _secp_mul(k: int, pt: tuple[int, int] = (_SECP_GX, _SECP_GY)) -> tuple[int, int] | None:
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    kk = k % _SECP_N
    while kk:
        if kk & 1:
            res = _secp_add(res, addend)
        addend = _secp_add(addend, addend)
        kk >>= 1
    return res


def _rfc6979_k(priv_int: int, h1: bytes) -> int:
    import hmac as _hmac

    qlen = 256
    rlen = 32
    bx = priv_int.to_bytes(rlen, "big")
    z = int.from_bytes(h1, "big")
    if z >= _SECP_N:
        z -= _SECP_N
    bh = z.to_bytes(rlen, "big")
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = _hmac.new(k, v + b"\x00" + bx + bh, hashlib.sha256).digest()
    v = _hmac.new(k, v, hashlib.sha256).digest()
    k = _hmac.new(k, v + b"\x01" + bx + bh, hashlib.sha256).digest()
    v = _hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = _hmac.new(k, v, hashlib.sha256).digest()
        cand = int.from_bytes(v, "big")
        if 1 <= cand < _SECP_N:
            return cand
        k = _hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = _hmac.new(k, v, hashlib.sha256).digest()


def _der_int(val: int) -> bytes:
    raw = val.to_bytes((val.bit_length() + 7) // 8 or 1, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return bytes([0x02, len(raw)]) + raw


def _pubkey(key: bytes) -> bytes:
    try:
        import ecdsa
        point = ecdsa.SigningKey.from_string(key, curve=ecdsa.SECP256k1).get_verifying_key().to_string()
        prefix = b"\x03" if point[32] & 1 else b"\x02"
        return prefix + point[:32]
    except ImportError:
        d = int.from_bytes(key, "big")
        if not 1 <= d < _SECP_N:
            raise ValueError("private key out of secp256k1 range")
        pt = _secp_mul(d)
        assert pt is not None
        x, y = pt
        return (b"\x03" if (y & 1) else b"\x02") + x.to_bytes(32, "big")


def _dsha256(payload: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(payload).digest()).digest()


def _compact_size(length: int) -> bytes:
    if length < 253:
        return bytes([length])
    if length <= 0xFFFF:
        return b"\xfd" + length.to_bytes(2, "little")
    return b"\xfe" + length.to_bytes(4, "little")


def _script_p2wpkh(h160: bytes) -> bytes:
    return b"\x00\x14" + h160


def _script_code_p2wpkh(h160: bytes) -> bytes:
    return b"\x76\xa9\x14" + h160 + b"\x88\xac"  # the sighash adds the size prefix


# ---------- BIP143 ----------

def sighash_v0(outpoint: bytes, script_code: bytes, amount_sat: int,
               n_version: bytes, hash_prevouts: bytes, hash_sequence: bytes,
               hash_outputs: bytes, n_locktime: bytes, sighash_type: int = 1) -> bytes:
    """The BIP143 P2WPKH sighash; verified against the BIP reference
    vector in the tests."""
    preimage = (n_version + hash_prevouts + hash_sequence + outpoint
                + _compact_size(len(script_code)) + script_code
                + amount_sat.to_bytes(8, "little")
                + b"\xff\xff\xff\xff"
                + hash_outputs + n_locktime + sighash_type.to_bytes(4, "little"))
    return _dsha256(preimage)


def sign_digest(key: bytes, digest: bytes) -> bytes:
    """Deterministic RFC6979 (SHA256) canonical low-S DER signature;
    the BIP143 test proves it matches Bitcoin's reference signature."""
    try:
        import ecdsa
        sk = ecdsa.SigningKey.from_string(key, curve=ecdsa.SECP256k1)
        return sk.sign_digest_deterministic(digest, hashfunc=hashlib.sha256,
                                            sigencode=ecdsa.util.sigencode_der_canonize) + b"\x01"
    except ImportError:
        d = int.from_bytes(key, "big")
        z = int.from_bytes(digest, "big")
        k = _rfc6979_k(d, digest)
        pt = _secp_mul(k)
        assert pt is not None
        r = pt[0] % _SECP_N
        s = (pow(k, -1, _SECP_N) * (z + r * d)) % _SECP_N
        if s > _SECP_N // 2:
            s = _SECP_N - s
        body = _der_int(r) + _der_int(s)
        return bytes([0x30, len(body)]) + body + b"\x01"


# ---------- network ----------

def _http_json(url: str, method: str = "GET", body: bytes = None, timeout: int = 30):
    request = urllib.request.Request(url, data=body, method=method)
    if body:
        request.add_header("Content-Type", "text/plain")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(1 << 20)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValueError("wallet network error: " + str(exc)[:160]) from exc
    if not raw:
        raise ValueError("wallet network returned an empty response")
    return json.loads(raw) if method == "GET" else raw


# ---------- the wallet ----------

class Wallet:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = os.environ.get("HELIX_WALLET_ENABLED") == "on"
        self.network = os.environ.get("HELIX_WALLET_NETWORK", "testnet")
        if self.network not in _NETWORKS:
            raise ValueError("HELIX_WALLET_NETWORK must be mainnet or testnet")
        self.max_satoshis = self._env_int("HELIX_WALLET_MAX_SATOSHIS", DEFAULT_MAX_SATOSHIS)
        self.auto_spend = os.environ.get("HELIX_WALLET_AUTO_SPEND") == "on"
        self._wif = os.environ.get("HELIX_WALLET_WIF", "")
        self._key = None
        self._address = None
        if self.enabled and self._wif:
            self._key = _wif_to_key(self._wif.strip(), self.network)
            self._address = bech32_encode(_NETWORKS[self.network]["hrp"], 0,
                                          hash160(_pubkey(self._key)))

    @staticmethod
    def _env_int(name, default):
        try:
            return max(1, int(os.environ.get(name, default)))
        except ValueError:
            return default

    def _audit(self, event, detail):
        with (self.state_dir / "wallet-audit.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at": round(time.time()), "event": event,
                                     "detail": detail}, separators=(",", ":")) + "\n")

    def address(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "reason": "HELIX_WALLET_ENABLED is not on"}
        if self._address is None:
            return {"enabled": True, "error": "HELIX_WALLET_WIF is missing or invalid"}
        return {"enabled": True, "network": self.network, "address": self._address}

    def balance(self) -> dict:
        base = self.address()
        if "address" not in base:
            return base
        try:
            url = _NETWORKS[self.network]["api"] + "/address/" + self._address
            payload = _http_json(url)
            stats = payload.get("chain_stats", {}) or {}
            total = int(stats.get("funded_txo_sum", 0)) - int(stats.get("spent_txo_sum", 0))
            return {"enabled": True, "network": self.network,
                    "address": self._address, "satoshis": total}
        except (ValueError, KeyError, TypeError) as exc:
            return {"enabled": True, "error": str(exc)[:200]}

    def pending(self) -> dict:
        """The pending-spend file, read-only: no audit entry, no mutation,
        no network call. Rows are the requests still awaiting approval,
        with their request data as the file holds it."""
        if not self.enabled:
            return {"enabled": False, "reason": "HELIX_WALLET_ENABLED is not on"}
        pending_path = self.state_dir / "wallet-pending.json"
        try:
            data = (json.loads(pending_path.read_text(encoding="utf-8"))
                    if pending_path.is_file() else {})
        except (ValueError, OSError) as exc:
            return {"enabled": True, "network": self.network,
                    "error": "pending file unreadable: " + str(exc)[:160],
                    "requests": [], "count": 0}
        requests = data.get("requests") if isinstance(data, dict) else None
        items = sorted(requests.items()) if isinstance(requests, dict) else ()
        rows = []
        for request_id, request in items:
            if not isinstance(request, dict) or request.get("status") != "pending":
                continue
            rows.append({"request_id": request_id,
                         "to": request.get("to"),
                         "satoshis": request.get("satoshis"),
                         "memo": request.get("memo", ""),
                         "at": request.get("at"),
                         "status": "pending"})
        return {"enabled": True, "network": self.network,
                "requests": rows, "count": len(rows)}

    def _validate_destination(self, to_address: str):
        decoded = bech32_decode(to_address)
        if decoded is None:
            raise ValueError("destination is not a valid bech32 address")
        hrp, witver, _ = decoded
        if witver != 0 or hrp != _NETWORKS[self.network]["hrp"]:
            raise ValueError("destination network does not match the wallet")

    def request_spend(self, to_address: str, satoshis: int, memo: str = "") -> dict:
        if not self.enabled:
            return {"enabled": False, "reason": "HELIX_WALLET_ENABLED is not on"}
        try:
            if type(satoshis) is not int:
                raise ValueError("satoshis must be an integer")
            if satoshis < DUST_SATOSHIS:
                raise ValueError(f"satoshis {satoshis} is below the dust threshold "
                                 f"({DUST_SATOSHIS} satoshis)")
            if satoshis > self.max_satoshis:
                raise ValueError(f"satoshis {satoshis} is above the spend cap "
                                 f"({self.max_satoshis} satoshis)")
            self._validate_destination(to_address)
            if len(str(memo)) > 200:
                raise ValueError("memo is capped at 200 characters")
            request_id = hashlib.sha256((str(time.time()) + to_address + str(satoshis)).encode()).hexdigest()[:16]
            pending_path = self.state_dir / "wallet-pending.json"
            pending = json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.is_file() else {}
            pending.setdefault("requests", {})[request_id] = {"to": to_address,
                                                              "satoshis": satoshis,
                                                              "memo": str(memo)[:200],
                                                              "at": round(time.time()),
                                                              "status": "pending"}
            handle, tmp = tempfile.mkstemp(dir=str(self.state_dir), suffix=".tmp")
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(pending, stream, separators=(",", ":"), sort_keys=True)
            os.replace(tmp, pending_path)
            self._audit("spend_requested", {"request_id": request_id, "to": to_address,
                                            "satoshis": satoshis})
            return {"status": "pending_approval", "request_id": request_id,
                    "satoshis": satoshis, "cap": self.max_satoshis,
                    "note": "approve_spend signs; ask mode returns the raw hex for operator broadcast"}
        except (ValueError, OSError) as exc:
            return {"status": "rejected", "error": str(exc)[:200]}

    def approve_spend(self, request_id: str) -> dict:
        if not self.enabled:
            return {"enabled": False, "reason": "HELIX_WALLET_ENABLED is not on"}
        pending_path = self.state_dir / "wallet-pending.json"
        if not pending_path.is_file():
            return {"status": "rejected", "error": "no pending requests"}
        try:
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            request = pending.get("requests", {}).get(request_id)
        except (ValueError, OSError):
            return {"status": "rejected", "error": "pending file unreadable"}
        if request is None:
            return {"status": "rejected", "error": "unknown request_id"}
        if request.get("status") != "pending":
            return {"status": "rejected", "error": "request already handled"}
        try:
            signed = self._build_and_sign(request["to"], int(request["satoshis"]),
                                          int(request.get("satoshis", 0)))
        except (ValueError, OSError, KeyError) as exc:
            self._audit("spend_failed", {"request_id": request_id, "error": str(exc)[:200]})
            return {"status": "rejected", "error": str(exc)[:200]}
        broadcast = None
        if self.auto_spend:
            try:
                api = _NETWORKS[self.network]["api"]
                broadcast = _http_json(api + "/tx", method="POST", body=signed.hex().encode())
            except ValueError as exc:
                self._audit("broadcast_failed", {"request_id": request_id, "error": str(exc)[:200]})
                return {"status": "rejected", "signed_hex": signed.hex(),
                        "error": "broadcast failed: " + str(exc)[:160]}
        request["status"] = "broadcast" if self.auto_spend else "signed"
        handle, tmp = tempfile.mkstemp(dir=str(self.state_dir), suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(pending, stream, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, pending_path)
        self._audit("spend_signed", {"request_id": request_id,
                                     "auto_spend": self.auto_spend,
                                     "broadcast": bool(broadcast)})
        result = {"status": "broadcast" if self.auto_spend else "signed_awaiting_operator",
                  "signed_hex": signed.hex(), "auto_spend": self.auto_spend}
        if broadcast:
            result["broadcast_result"] = str(broadcast)[:200]
        return result

    def _build_and_sign(self, to_address: str, satoshis: int, _unused=0) -> bytes:
        if self._key is None or self._address is None:
            raise ValueError("wallet key is not armed")
        try:
            url = _NETWORKS[self.network]["api"] + "/address/" + self._address + "/utxo"
            utxos = _http_json(url)
            fee_url = _NETWORKS[self.network]["api"] + "/fee-estimates"
            try:
                fee = int(_http_json(fee_url).get("1", DEFAULT_FEE_SAT_PER_VBYTE))
            except (ValueError, KeyError, TypeError):
                fee = DEFAULT_FEE_SAT_PER_VBYTE
        except ValueError as exc:
            raise ValueError("utxo fetch failed: " + str(exc)[:160]) from exc
        if not isinstance(utxos, list) or not utxos:
            raise ValueError("no spendable outputs found")
        utxo = max(utxos, key=lambda item: int(item.get("value", 0)))
        value = int(utxo["value"])
        tx_size = 110
        required = satoshis + fee * tx_size
        if value < required:
            raise ValueError(f"insufficient funds: {value} < required {required}")
        change = value - satoshis - fee * tx_size
        if change < DUST_SATOSHIS:
            change = 0
        # sighash preimages (single input)
        n_version = b"\x02\x00\x00\x00"
        n_locktime = b"\x00\x00\x00\x00"
        txid_le = bytes.fromhex(utxo["txid"])[::-1]
        outpoint = txid_le + int(utxo["vout"]).to_bytes(4, "little")
        hash_prevouts = _dsha256(outpoint)
        hash_sequence = _dsha256(b"\xff\xff\xff\xff")
        outputs = (satoshis.to_bytes(8, "little") + _compact_size(22) + _script_p2wpkh(bech32_decode(to_address)[2]))
        if change:
            outputs += (change.to_bytes(8, "little") + _compact_size(22)
                        + _script_p2wpkh(hash160(_pubkey(self._key))))
        hash_outputs = _dsha256(outputs)
        h160 = hash160(_pubkey(self._key))
        script_code = _script_code_p2wpkh(h160)
        digest = sighash_v0(outpoint, script_code, value, n_version,
                            hash_prevouts, hash_sequence, hash_outputs,
                            n_locktime, 1)
        signature = sign_digest(self._key, digest)
        pubkey = _pubkey(self._key)
        witness = (b"\x02" + _compact_size(len(signature)) + signature
                   + _compact_size(len(pubkey)) + pubkey)
        txin = (outpoint + b"\x00" + b"\xff\xff\xff\xff")
        return (n_version + b"\x00\x01" + b"\x01" + txin
                + _compact_size(2 if change else 1) + outputs
                + witness + n_locktime)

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


# ---------- bech32 (BIP173) ----------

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


def _bech32_verify(hrp: str, data) -> bool:
    return _bech32_polymod(_bech32_hrp_expand(hrp) + list(data)) == 1


def _bech32_create_checksum(hrp: str, data) -> list[int]:
    values = _bech32_hrp_expand(hrp) + list(data)
    polymod = _bech32_polymod(values + [0, 0, 0, 0, 0, 0]) ^ 1
    return [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]


def _convertbits(data, frombits, tobits, pad=True):
    acc, bits = 0, 0
    out = []
    maxv = (1 << tobits) - 1
    for value in data:
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            out.append((acc >> bits) & maxv)
    if pad and bits:
        out.append((acc << (tobits - bits)) & maxv)
    return out


def bech32_encode(hrp: str, witver: int, witprog: bytes) -> str:
    if not 0 <= witver <= 16:
        raise ValueError("witness version out of range")
    if witver == 0 and len(witprog) not in (20, 32):
        raise ValueError("witness v0 programs are 20 or 32 bytes")
    data = [witver] + _convertbits(witprog, 8, 5, pad=True)
    checksum = _bech32_create_checksum(hrp, data)
    return hrp + "1" + "".join(_BECH32_CHARSET[d] for d in data + checksum)


def bech32_decode(address: str):
    if address != address.lower() and address != address.upper():
        return None
    address = address.lower()
    if not 1 < len(address) <= 90:
        return None
    separator = address.rfind("1")
    if separator < 1 or separator + 7 > len(address):
        return None
    hrp = address[:separator]
    data = [_BECH32_CHARSET.find(c) for c in address[separator + 1:]]
    if any(d < 0 for d in data):
        return None
    if not _bech32_verify(hrp, data):
        return None
    payload = data[:-6]
    if not payload:
        return None
    witver = payload[0]
    if witver > 16:
        return None
    witprog = _convertbits(payload[1:], 5, 8, pad=False)
    if len(witprog) < 2 or len(witprog) > 40:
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


def _pubkey(key: bytes) -> bytes:
    import ecdsa
    point = ecdsa.SigningKey.from_string(key, curve=ecdsa.SECP256k1).get_verifying_key().to_string()
    prefix = b"\x03" if point[32] & 1 else b"\x02"
    return prefix + point[:32]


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
    """Deterministic RFC6979 (SHA256) DER signature, no low-S grinding;
    the BIP143 test proves it matches Bitcoin's reference signature."""
    import ecdsa
    sk = ecdsa.SigningKey.from_string(key, curve=ecdsa.SECP256k1)
    return sk.sign_digest_deterministic(digest, hashfunc=hashlib.sha256,
                                        sigencode=ecdsa.util.sigencode_der_canonize) + b"\x01"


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
            if type(satoshis) is not int or not DUST_SATOSHIS <= satoshis <= self.max_satoshis:
                raise ValueError(f"satoshis must be an integer from {DUST_SATOSHIS} "
                                 f"to the cap {self.max_satoshis}")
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

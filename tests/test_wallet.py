"""The wallet: BIP173 vectors, the BIP143 reference sighash + signature,
the safety contract (off by default, caps, ask mode, audit log)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.wallet import (Wallet, bech32_encode, bech32_decode,
                                  _bech32_decode_generic, _bech32_encode_generic,
                                  _bech32_create_checksum, _bech32_hrp_expand,
                                  _bech32_polymod, BECH32_CONST, BECH32M_CONST,
                                  sighash_v0, sign_digest, hash160, _pubkey,
                                  _wif_to_key)


class Bech32VectorTests(unittest.TestCase):
    """The BIP173 (bech32) and BIP350 (bech32m) reference vectors.

    The generic test strings carry no witness version or program, so they
    are exercised through the raw codec (_bech32_decode_generic /
    _bech32_encode_generic) where a decode -> encode round trip is defined.
    bech32_decode is the wallet's address gate, so it is checked against
    the native segwit vectors: each valid address must decode to its real
    witness program and translate to the published scriptPubKey, and every
    invalid address must be rejected.
    """

    BIP173_VALID = [
        "A12UEL5L",
        "a12uel5l",
        "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs",
        "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw",
        "11qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqc8247j",
        "split1checkupstagehandshakeupstreamerranterredcaperred2y9e3w",
        "?1ezyfcl",
    ]
    BIP173_INVALID = [
        " 1nwldj5",
        "1axkwrx",
        "1eym55h",
        "an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1569pvx",
        "pzry9x0s0muk",
        "1pzry9x0s0muk",
        "x1b4n0q5v",
        "li1dgmt3",
        "de1lg7wtÿ",
        "A1G7SGD8",
        "10a06t8",
        "1qzzfhee",
    ]
    BIP350_VALID = [
        "A1LQFN3A",
        "a1lqfn3a",
        "an83characterlonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11sg7hg6",
        "abcdef1l7aum6echk45nj3s0wdvt2fg8x9yrzpqzd3ryx",
        "11llllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllludsr8",
        "split1checkupstagehandshakeupstreamerranterredcaperredlc445v",
        "?1v759aa",
    ]
    BIP350_INVALID = [
        " 1xj0phk",
        "1g6xzxy",
        "1vctc34",
        "an84characterslonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11d6pts4",
        "qyrz8wqd2c9m",
        "1qyrz8wqd2c9m",
        "y1b0jsk6g",
        "lt1igcx5c0",
        "in1muywd",
        "mm1crxm3i",
        "au1s5cgom",
        "M1VUXWEZ",
        "16plkw9",
        "1p2gdwpf",
    ]
    # (address, hrp, witness version, scriptPubKey hex)
    SEGWIT_VALID = [
        ("BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4", "bc", 0, "0014751e76e8199196d454941c45d1b3a323f1433bd6"),
        ("tb1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3q0sl5k7", "tb", 0, "00201863143c14c5166804bd19203356da136c985678cd4d27a1b8c6329604903262"),
        ("bc1pw508d6qejxtdg4y5r3zarvary0c5xw7kw508d6qejxtdg4y5r3zarvary0c5xw7kt5nd6y", "bc", 1, "5128751e76e8199196d454941c45d1b3a323f1433bd6751e76e8199196d454941c45d1b3a323f1433bd6"),
        ("BC1SW50QGDZ25J", "bc", 16, "6002751e"),
        ("bc1zw508d6qejxtdg4y5r3zarvaryvaxxpcs", "bc", 2, "5210751e76e8199196d454941c45d1b3a323"),
        ("tb1qqqqqp399et2xygdj5xreqhjjvcmzhxw4aywxecjdzew6hylgvsesrxh6hy", "tb", 0, "0020000000c4a5cad46221b2a187905e5266362b99d5e91c6ce24d165dab93e86433"),
        ("tb1pqqqqp399et2xygdj5xreqhjjvcmzhxw4aywxecjdzew6hylgvsesf3hn0c", "tb", 1, "5120000000c4a5cad46221b2a187905e5266362b99d5e91c6ce24d165dab93e86433"),
        ("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0", "bc", 1, "512079be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"),
    ]
    SEGWIT_INVALID = [
        "tc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vq5zuyut",
        "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqh2y7hd",
        "tb1z0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqglt7rf",
        "BC1S0XLXVLHEMJA6C4DQV22UAPCTQUPFHLXM9H8Z3K2E72Q4K9HCZ7VQ54WELL",
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kemeawh",
        "tb1q0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vq24jc47",
        "bc1p38j9r5y49hruaue7wxjce0updqjuyyx0kh56v8s25huc6995vvpql3jow4",
        "BC130XLXVLHEMJA6C4DQV22UAPCTQUPFHLXM9H8Z3K2E72Q4K9HCZ7VQ7ZWS8R",
        "bc1pw5dgrnzv",
        "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7v8n0nx0muaewav253zgeav",
        "BC1QR508D6QEJXTDG4Y5R3ZARVARYV98GJ9P",
        "tb1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vq47Zagq",
        "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7v07qwwzcrf",
        "tb1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vpggkg4j",
        "bc1gmk9yu",
    ]

    def test_bip173_generic_vectors(self):
        for address in self.BIP173_VALID:
            with self.subTest(address=address):
                decoded = _bech32_decode_generic(address)
                self.assertIsNotNone(decoded)
                hrp, data, const = decoded
                self.assertEqual(const, BECH32_CONST)
                self.assertEqual(_bech32_encode_generic(hrp, data, const), address.lower())

    def test_bip173_generic_payload(self):
        hrp, data, const = _bech32_decode_generic(
            "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw")
        self.assertEqual((hrp, const), ("abcdef", BECH32_CONST))
        self.assertEqual(data, list(range(32)))

    def test_bip173_invalid_strings(self):
        for address in self.BIP173_INVALID:
            with self.subTest(address=address):
                self.assertIsNone(_bech32_decode_generic(address))
                self.assertIsNone(bech32_decode(address))

    def test_bip350_generic_vectors(self):
        for address in self.BIP350_VALID:
            with self.subTest(address=address):
                decoded = _bech32_decode_generic(address)
                self.assertIsNotNone(decoded)
                hrp, data, const = decoded
                self.assertEqual(const, BECH32M_CONST)
                self.assertEqual(_bech32_encode_generic(hrp, data, const), address.lower())

    def test_bip350_invalid_strings(self):
        for address in self.BIP350_INVALID:
            with self.subTest(address=address):
                self.assertIsNone(_bech32_decode_generic(address))

    def test_bech32_and_bech32m_are_disjoint(self):
        # BIP350: no string is simultaneously valid under both constants.
        for address in self.BIP173_VALID + self.BIP350_VALID:
            with self.subTest(address=address):
                hrp, data, const = _bech32_decode_generic(address)
                checksum = _bech32_create_checksum(hrp, data, const)
                values = _bech32_hrp_expand(hrp) + data + checksum
                matches = [candidate for candidate in (BECH32_CONST, BECH32M_CONST)
                           if _bech32_polymod(values) == candidate]
                self.assertEqual(matches, [const])

    def test_segwit_addresses(self):
        for address, hrp, witver, script_hex in self.SEGWIT_VALID:
            with self.subTest(address=address):
                decoded = bech32_decode(address)
                self.assertIsNotNone(decoded)
                got_hrp, got_witver, program = decoded
                self.assertEqual(got_hrp, hrp)
                self.assertEqual(got_witver, witver)
                opcode = b"\x00" if witver == 0 else bytes([0x50 + witver])
                script = opcode + bytes([len(program)]) + program
                self.assertEqual(script.hex(), script_hex)
                self.assertEqual(bech32_encode(hrp, witver, program), address.lower())

    def test_invalid_segwit_addresses(self):
        for address in self.SEGWIT_INVALID:
            with self.subTest(address=address):
                self.assertIsNone(bech32_decode(address))

    def test_known_p2wpkh_addresses(self):
        # pubkey of privkey 1 -> the canonical BIP173 examples.
        pub = bytes.fromhex("0279BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798")
        h160 = hash160(pub)
        self.assertEqual(bech32_encode("bc", 0, h160), "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
        self.assertEqual(bech32_encode("tb", 0, h160), "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx")
        self.assertEqual(bech32_decode("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"),
                         ("bc", 0, h160))

    def test_encode_rejects_wrong_program_lengths(self):
        with self.assertRaises(ValueError):
            bech32_encode("bc", 0, b"\x00" * 21)
        with self.assertRaises(ValueError):
            bech32_encode("bc", 1, b"\x00")  # v1 needs at least 2 bytes
        with self.assertRaises(ValueError):
            bech32_encode("bc", 1, b"\x00" * 41)
        with self.assertRaises(ValueError):
            bech32_encode("bc", 17, b"\x00" * 32)


class Bip143VectorTests(unittest.TestCase):
    def test_reference_sighash(self):
        preimage = bytes.fromhex(
            "01000000"
            "96b827c8483d4e9b96712b6713a7b68d6e8003a781feba36c31143470b4efd37"
            "52b0a642eea2fb7ae638c36f6252b6750293dbe574a806984b8e4d8548339a3b"
            "ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a01000000"
            "1976a9141d0f172a0ecb48aee1be1f2687d2963ae33f71a188ac"
            "0046c32300000000"
            "ffffffff"
            "863ef3e1a92afbfdb97f31ad0fc7683ee943e9abcf2501590ff8f6551f47e5e5"
            "11000000"
            "01000000")
        import hashlib
        self.assertEqual(hashlib.sha256(hashlib.sha256(preimage).digest()).digest().hex(),
                         "c37af31116d1b27caf68aae9e3ac82f1477929014d5b917657d0eb49478cb670")

    def test_reference_signature(self):
        # Signing the BIP143 sighash with the BIP's P2WPKH key must
        # reproduce Bitcoin's reference DER signature exactly (proves
        # deterministic RFC6979 via ecdsa matches Bitcoin Core).
        digest = bytes.fromhex("c37af31116d1b27caf68aae9e3ac82f1477929014d5b917657d0eb49478cb670")
        key = bytes.fromhex("619c335025c7f4012e556c2a58b2506e30b8511b53ade95ea316fd8c3286feb9")
        signature = sign_digest(key, digest)
        self.assertEqual(signature.hex(),
                         "304402203609e17b84f6a7d30c80bfa610b5b4542f32a8a0d5447a12fb1366d7f01cc44a"
                         "0220573a954c4518331561406f90300e8f3358f51928d43c212a8caed02de67eebee01")

    def test_sighash_builder_matches_the_vector(self):
        # Our builder over the vector's parts must produce the same digest.
        outpoint = bytes.fromhex("ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a01000000")
        script_code = bytes.fromhex("76a9141d0f172a0ecb48aee1be1f2687d2963ae33f71a188ac")
        digest = sighash_v0(outpoint, script_code, 600_000_000,
                            bytes.fromhex("01000000"),
                            bytes.fromhex("96b827c8483d4e9b96712b6713a7b68d6e8003a781feba36c31143470b4efd37"),
                            bytes.fromhex("52b0a642eea2fb7ae638c36f6252b6750293dbe574a806984b8e4d8548339a3b"),
                            bytes.fromhex("863ef3e1a92afbfdb97f31ad0fc7683ee943e9abcf2501590ff8f6551f47e5e5"),
                            bytes.fromhex("11000000"), 1)
        self.assertEqual(digest.hex(),
                         "c37af31116d1b27caf68aae9e3ac82f1477929014d5b917657d0eb49478cb670")


class WalletContractTests(unittest.TestCase):
    WIF = "KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn"  # key 1, mainnet

    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {}, clear=True):
            wallet = Wallet(tmp)
            self.assertEqual(wallet.address(), {"enabled": False,
                                                "reason": "HELIX_WALLET_ENABLED is not on"})
            self.assertIn("enabled", wallet.request_spend("tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx", 1000))
            self.assertFalse((Path(tmp) / "wallet-audit.jsonl").exists())

    def test_address_derivation_from_wif(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet"}, clear=False):
            wallet = Wallet(tmp)
            self.assertEqual(wallet.address()["address"],
                             "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")

    def test_network_mismatch_and_bounds_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "testnet"}, clear=False):
            with self.assertRaises(ValueError):
                Wallet(tmp)  # mainnet WIF on testnet config
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet"}, clear=False):
            wallet = Wallet(tmp)
            over_cap = wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 10_001)
            self.assertEqual(over_cap["status"], "rejected")
            self.assertIn("cap", over_cap["error"])
            tiny = wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 100)
            self.assertEqual(tiny["status"], "rejected")
            self.assertIn("dust", tiny["error"])
            bad_addr = wallet.request_spend("not-an-address", 1000)
            self.assertEqual(bad_addr["status"], "rejected")

    def test_ask_mode_flow_signs_without_broadcast(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet"}, clear=False):
            wallet = Wallet(tmp)
            requested = wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 1000)
            self.assertEqual(requested["status"], "pending_approval")
            fake_utxos = [{"txid": "ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a",
                           "vout": 0, "value": 100_000}]
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=[fake_utxos, {"1": 2}]):
                approved = wallet.approve_spend(requested["request_id"])
            self.assertEqual(approved["status"], "signed_awaiting_operator")
            self.assertFalse(approved["auto_spend"])
            self.assertEqual(len(approved["signed_hex"]) % 2, 0)
            # The signed tx starts with version + segwit marker.
            self.assertTrue(approved["signed_hex"].startswith("020000000001"))
            audit = (Path(tmp) / "wallet-audit.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(audit), 2)
            self.assertNotIn(self.WIF, json.dumps([json.loads(line) for line in audit]))

    def test_auto_spend_broadcasts_only_when_armed(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet",
                                             "HELIX_WALLET_AUTO_SPEND": "on"}, clear=False):
            wallet = Wallet(tmp)
            requested = wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 1000)
            fake_utxos = [{"txid": "ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a",
                           "vout": 0, "value": 100_000}]
            responses = [fake_utxos, {"1": 2}, b"txid-abc123"]
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=responses):
                approved = wallet.approve_spend(requested["request_id"])
            self.assertEqual(approved["status"], "broadcast")
            self.assertIn("txid-abc123", approved["broadcast_result"])

    def test_insufficient_funds_and_offline_are_honest(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet"}, clear=False):
            wallet = Wallet(tmp)
            requested = wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 1000)
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=ValueError("wallet network error: offline")):
                approved = wallet.approve_spend(requested["request_id"])
            self.assertEqual(approved["status"], "rejected")
            self.assertIn("utxo fetch failed", approved["error"])
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=ValueError("wallet network error: offline")):
                balance = wallet.balance()
            self.assertIn("error", balance)
            self.assertNotIn("satoshis", balance)

    def test_the_key_never_surfaces(self):
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                             "HELIX_WALLET_WIF": self.WIF,
                                             "HELIX_WALLET_NETWORK": "mainnet"}, clear=False):
            wallet = Wallet(tmp)
            wallet.request_spend("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", 1000)
            everything = json.dumps([wallet.address(),
                                     (Path(tmp) / "wallet-pending.json").read_text(),
                                     (Path(tmp) / "wallet-audit.jsonl").read_text()])
            self.assertNotIn(self.WIF, everything)
            self.assertNotIn(self.WIF[-20:], everything)


class WalletServiceSurfaceTests(unittest.TestCase):
    """The token-gated service surface: OFF by default, token required, the
    same ask-mode approval, and the WIF never in any response body."""

    WIF = WalletContractTests.WIF
    ADDRESS = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"
    FAKE_UTXOS = [{"txid": "ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a",
                   "vout": 0, "value": 100_000}]
    ARMED = {"HELIX_WALLET_ENABLED": "on",
             "HELIX_WALLET_WIF": WalletContractTests.WIF,
             "HELIX_WALLET_NETWORK": "mainnet",
             "HELIX_WALLET_AUTO_SPEND": "off"}

    def setUp(self):
        from qwen_learning.service import ServiceApp
        self.workflow = mock.Mock()
        self.state = tempfile.TemporaryDirectory()
        self.workflow.state_dir = self.state.name
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json",
                        "X-Qwen-Token": "test-token"}

    def tearDown(self):
        self.state.cleanup()

    def post(self, value, headers=None):
        status, content_type, raw = self.app.handle(
            "POST", "/api/wallet", headers or self.headers, json.dumps(value).encode())
        self.assertEqual(content_type, "application/json; charset=utf-8")
        return status, json.loads(raw), raw

    def test_off_by_default_and_token_required(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            for op in ("status", "balance", "pending", "request", "approve"):
                with self.subTest(op=op):
                    code, result, _ = self.post({"op": op})
                    self.assertEqual(code, 200)
                    self.assertFalse(result["enabled"])
                    self.assertIn("HELIX_WALLET_ENABLED", result["reason"])
            code, _mime, _raw = self.app.handle("GET", "/api/wallet",
                                                {"Host": "127.0.0.1:8092"})
            self.assertEqual(code, 403)
            untokened = {key: value for key, value in self.headers.items()
                         if key != "X-Qwen-Token"}
            code, result, _ = self.post({"op": "status"}, untokened)
            self.assertEqual(code, 403)
            self.assertEqual(result, {"error": "Missing or invalid session token"})
            self.assertFalse((Path(self.state.name) / "wallet-audit.jsonl").exists())

    def test_get_status_never_calls_the_network(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            code, _mime, raw = self.app.handle("GET", "/api/wallet", self.headers)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(raw), {"enabled": False,
                                               "reason": "HELIX_WALLET_ENABLED is not on"})
        with mock.patch.dict(os.environ, self.ARMED, clear=False), \
                mock.patch("qwen_learning.wallet._http_json",
                           side_effect=AssertionError("network call")):
            code, _mime, raw = self.app.handle("GET", "/api/wallet", self.headers)
            self.assertEqual(code, 200)
            status = json.loads(raw)
            self.assertEqual(status["address"], self.ADDRESS)
            self.assertEqual(status["network"], "mainnet")

    def test_request_pending_approve_ask_mode_and_the_key_never_leaks(self):
        with mock.patch.dict(os.environ, self.ARMED, clear=False):
            code, requested, raw_requested = self.post(
                {"op": "request", "to": self.ADDRESS, "satoshis": 1000, "memo": "operator"})
            self.assertEqual(code, 200)
            self.assertEqual(requested["status"], "pending_approval")
            request_id = requested["request_id"]
            code, pending, raw_pending = self.post({"op": "pending"})
            self.assertEqual(code, 200)
            self.assertEqual(pending["count"], 1)
            self.assertEqual(pending["requests"][0]["request_id"], request_id)
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=[self.FAKE_UTXOS, {"1": 2}]):
                code, approved, raw_approved = self.post({"op": "approve",
                                                          "request_id": request_id})
            self.assertEqual(code, 200)
            self.assertEqual(approved["status"], "signed_awaiting_operator")
            self.assertFalse(approved["auto_spend"])
            self.assertTrue(approved["signed_hex"].startswith("020000000001"))
            for body in (raw_requested, raw_pending, raw_approved):
                self.assertNotIn(self.WIF.encode(), body)
                self.assertNotIn(self.WIF[-20:].encode(), body)
            self.assertEqual(self.post({"op": "pending"})[1]["requests"], [])
            audit = (Path(self.state.name) / "wallet-audit.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(self.WIF, audit)

    def test_cap_dust_and_address_rejections_surface_the_wallet_error(self):
        with mock.patch.dict(os.environ, self.ARMED, clear=False):
            for satoshis, needle in ((10_001, "cap"), (100, "dust")):
                with self.subTest(satoshis=satoshis):
                    code, result, _ = self.post({"op": "request", "to": self.ADDRESS,
                                                 "satoshis": satoshis})
                    self.assertEqual(code, 200)
                    self.assertEqual(result["status"], "rejected")
                    self.assertIn(needle, result["error"])
            bad = self.post({"op": "request", "to": "not-an-address", "satoshis": 1000})[1]
            self.assertEqual(bad["status"], "rejected")
            for payload in ({"op": "request", "to": self.ADDRESS, "satoshis": True},
                            {"op": "request", "to": self.ADDRESS, "satoshis": "1000"},
                            {"op": "request", "to": self.ADDRESS, "satoshis": 1000,
                             "memo": 5},
                            {"op": "status", "extra": 1},
                            {"op": "not_an_op"}):
                with self.subTest(payload=payload):
                    self.assertEqual(self.post(payload)[0], 400)

    def test_bad_config_and_broken_state_are_honest_json(self):
        with mock.patch.dict(os.environ, {"HELIX_WALLET_ENABLED": "on",
                                          "HELIX_WALLET_NETWORK": "signet"}, clear=False):
            code, result, _ = self.post({"op": "status"})
            self.assertEqual(code, 400)
            self.assertIn("HELIX_WALLET_NETWORK", result["error"])
            self.assertNotIn("Traceback", result["error"])
            code, _mime, raw = self.app.handle("GET", "/api/wallet", self.headers)
            self.assertEqual(code, 400)
            self.assertIn("HELIX_WALLET_NETWORK", json.loads(raw)["error"])
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "not-a-directory"
            blocked.write_text("x", encoding="utf-8")
            self.workflow.state_dir = str(blocked)
            with mock.patch.dict(os.environ, {}, clear=True):
                code, result, _ = self.post({"op": "status"})
                self.assertEqual(code, 503)
                self.assertIn("error", result)
                code, _mime, raw = self.app.handle("GET", "/api/wallet", self.headers)
                self.assertEqual(code, 503)
                self.assertIn("error", json.loads(raw))


class WalletCliTests(unittest.TestCase):
    """The operator CLI helper: JSON-safe dicts from a temp state dir, the same
    ask-mode flow, and no WIF in anything it returns. The helper is called
    directly (no subprocess), exactly as the command dispatcher calls it."""

    WIF = WalletContractTests.WIF
    ADDRESS = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"
    FAKE_UTXOS = [{"txid": "ef51e1b804cc89d182d279655c3aa89e815b1b309fe287d9b2b55d57b90ec68a",
                   "vout": 0, "value": 100_000}]
    ARMED = {"HELIX_WALLET_ENABLED": "on",
             "HELIX_WALLET_WIF": WalletContractTests.WIF,
             "HELIX_WALLET_NETWORK": "mainnet",
             "HELIX_WALLET_AUTO_SPEND": "off"}

    def test_parser_accepts_the_operator_subcommands(self):
        from qwen_learning.__main__ import build_parser
        parser = build_parser()
        self.assertEqual(parser.parse_args(["--state", "s", "wallet", "status"]).wallet_op,
                         "status")
        for op in ("pending", "balance"):
            with self.subTest(op=op):
                self.assertEqual(parser.parse_args(["wallet", op]).wallet_op, op)
        request = parser.parse_args(["wallet", "request", self.ADDRESS, "1000", "memo text"])
        self.assertEqual((request.to, request.satoshis, request.memo),
                         (self.ADDRESS, 1000, "memo text"))
        self.assertEqual(parser.parse_args(["wallet", "request", self.ADDRESS, "1000"]).memo, "")
        self.assertEqual(parser.parse_args(["wallet", "approve", "abc"]).request_id, "abc")
        with self.assertRaises(SystemExit):
            parser.parse_args(["wallet"])

    def test_helper_is_off_by_default(self):
        from qwen_learning.__main__ import wallet_command
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=True):
            for op in ("status", "balance", "pending"):
                with self.subTest(op=op):
                    result = wallet_command(tmp, op)
                    self.assertEqual(json.dumps(result, allow_nan=False),
                                     json.dumps({"enabled": False,
                                                 "reason": "HELIX_WALLET_ENABLED is not on"}))
            self.assertFalse((Path(tmp) / "wallet-audit.jsonl").exists())

    def test_helper_request_pending_approve_flow_with_mocked_network(self):
        from qwen_learning.__main__ import wallet_command
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, self.ARMED, clear=False):
            status = wallet_command(tmp, "status")
            self.assertEqual(status["address"], self.ADDRESS)
            self.assertEqual(wallet_command(tmp, "pending")["requests"], [])
            requested = wallet_command(tmp, "request", to=self.ADDRESS, satoshis=1000,
                                       memo="cli")
            self.assertEqual(requested["status"], "pending_approval")
            pending = wallet_command(tmp, "pending")
            self.assertEqual(pending["count"], 1)
            unknown = wallet_command(tmp, "approve", request_id="missing")
            self.assertEqual(unknown["status"], "rejected")
            self.assertIn("unknown request_id", unknown["error"])
            with mock.patch("qwen_learning.wallet._http_json",
                            side_effect=[self.FAKE_UTXOS, {"1": 2}]):
                approved = wallet_command(tmp, "approve",
                                          request_id=requested["request_id"])
            self.assertEqual(approved["status"], "signed_awaiting_operator")
            for result in (status, requested, pending, unknown, approved):
                self.assertNotIn(self.WIF, json.dumps(result, allow_nan=False))
            with self.assertRaises(ValueError):
                wallet_command(tmp, "transfer")

    def test_main_dispatches_wallet_commands_as_json(self):
        import contextlib
        import io
        import sys
        from qwen_learning.__main__ import main
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(sys, "argv",
                                  ["qwen_learning", "--state", tmp, "wallet", "status"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        self.assertEqual(json.loads(captured.getvalue()),
                         {"enabled": False, "reason": "HELIX_WALLET_ENABLED is not on"})


if __name__ == "__main__":
    unittest.main()
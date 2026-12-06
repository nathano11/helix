"""The wallet: BIP173 vectors, the BIP143 reference sighash + signature,
the safety contract (off by default, caps, ask mode, audit log)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.wallet import (Wallet, bech32_encode, bech32_decode,
                                  sighash_v0, sign_digest, hash160, _pubkey,
                                  _wif_to_key)


class Bech32VectorTests(unittest.TestCase):
    VALID = [
        ("A12UEL5L", "a", 0, b""),
        ("a12uel5l", "a", 0, b""),
        ("an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs", "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio", 0, b""),
        ("abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw", "abcdef", 0, bytes(range(32))),
        ("split1checkupstagehandshakeupstreamerranterredcaperred2y9e3w", "split", 0, bytes.fromhex("c5f38b70305f519bf66d85fb6cf03058f3dde463ecd7918f2dc743415f")),
    ]
    INVALID = [
        "pzry9x0s0muk", "1pzry9x0s0muk", "x1b4n0q5v", "li1dgmt3", "A1G7SGD8",
        "10a06t8", "1qzzfhee", "de1lg7wt",
        "an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1569pvx",
    ]

    def test_valid_vectors(self):
        for address, hrp, witver, prog in self.VALID:
            with self.subTest(address=address):
                self.assertEqual(bech32_decode(address), (hrp, witver, prog))
                self.assertEqual(bech32_encode(hrp, witver, prog), address.lower())

    def test_invalid_vectors(self):
        for address in self.INVALID:
            with self.subTest(address=address):
                self.assertIsNone(bech32_decode(address))

    def test_known_p2wpkh_addresses(self):
        # pubkey of privkey 1 -> the canonical BIP173 examples.
        pub = bytes.fromhex("0279BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798")
        h160 = hash160(pub)
        self.assertEqual(bech32_encode("bc", 0, h160), "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")
        self.assertEqual(bech32_encode("tb", 0, h160), "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx")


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


if __name__ == "__main__":
    unittest.main()

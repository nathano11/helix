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


if __name__ == "__main__":
    unittest.main()
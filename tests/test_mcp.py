"""MCP server tests: protocol frames over subprocess pipes."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent


class McpTests(unittest.TestCase):
    def test_handle_request_tools_list_and_unknown(self):
        from qwen_learning.mcp import handle_request
        listed = handle_request({"jsonrpc": "2.0", "id": 1,
                                 "method": "tools/list", "params": {}})
        names = {tool["name"] for tool in listed["result"]["tools"]}
        self.assertEqual(len(names), 7)
        self.assertIn("solve_integer_factorization", names)
        unknown = handle_request({"jsonrpc": "2.0", "id": 2,
                                  "method": "frobnicate"})
        self.assertEqual(unknown["error"]["code"], -32601)
        missing = handle_request({"jsonrpc": "2.0", "id": 3})
        self.assertEqual(missing["error"]["code"], -32600)

    def _spawn(self):
        return subprocess.Popen([sys.executable, "-m", "qwen_learning.mcp"],
                                cwd=WORKSPACE, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)

    def test_initialize_and_tools_list_over_pipes(self):
        with self._spawn() as process:
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                 "params": {}}) + "\n")
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                 "params": {}}) + "\n")
            process.stdin.close()
            lines = process.stdout.read().strip().splitlines()
        self.assertEqual(len(lines), 2)
        init = json.loads(lines[0])
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init["result"]["serverInfo"]["name"], "helix-harness")
        listed = json.loads(lines[1])
        names = {tool["name"] for tool in listed["result"]["tools"]}
        self.assertEqual(len(names), 7)
        self.assertIn("solve_integer_factorization", names)
        self.assertIn("solve_game_episode", names)

    def test_tools_call_runs_verified_dispatch(self):
        with self._spawn() as process:
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "solve_game_episode",
                            "arguments": {"kind": "game_episode",
                                          "problem": {"n": 4, "max_value": 100},
                                          "budget": {"max_evaluations": 100000,
                                                     "timeout_ms": 10000},
                                          "verify": "independent_score_check"}}}) + "\n")
            process.stdin.close()
            lines = process.stdout.read().strip().splitlines()
        self.assertEqual(len(lines), 1)
        reply = json.loads(lines[0])
        self.assertNotIn("error", reply)
        receipt = json.loads(reply["result"]["content"][0]["text"])
        self.assertEqual(receipt["status"], "verified")
        self.assertFalse(reply["result"]["isError"])

    def test_unknown_method_and_bad_call(self):
        with self._spawn() as process:
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": 4, "method": "frobnicate"}) + "\n")
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                 "params": {"name": "not_a_tool", "arguments": {}}}) + "\n")
            process.stdin.write("not json\n")
            process.stdin.close()
            lines = process.stdout.read().strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(json.loads(lines[0])["error"]["code"], -32601)
        self.assertEqual(json.loads(lines[1])["error"]["code"], -32602)
        self.assertEqual(json.loads(lines[2])["error"]["code"], -32700)


if __name__ == "__main__":
    unittest.main()

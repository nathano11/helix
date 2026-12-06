"""Model-command parsing and the auto-flow gate."""
import tempfile

from qwen_learning.autocommands import (allowed_in_auto, execute_auto_command,
                                        explain_gate, parse_model_commands)


def test_parse_extracts_known_commands_with_args():
    text = "I will /learn now and check /brain later; also /policy study 0.1"
    found = parse_model_commands(text)
    assert ("/learn", "now and check") in found
    assert ("/brain", "later; also") in found
    assert ("/policy", "study 0.1") in found


def test_parse_ignores_unknown_commands():
    found = parse_model_commands("/frobnicate everything /learn")
    assert found == [("/learn", "")]


def test_parse_rejects_non_strings():
    assert parse_model_commands(None) == []


def test_auto_gate_splits_safe_from_dangerous():
    assert allowed_in_auto("/learn")
    assert allowed_in_auto("/status")
    assert allowed_in_auto("/brain")
    assert not allowed_in_auto("/clear")
    assert not allowed_in_auto("/act")
    assert "safe" in explain_gate("/learn")
    assert "refused" in explain_gate("/clear")


def test_execute_auto_command_mirrors_the_harness():
    with tempfile.TemporaryDirectory() as tmp:
        result = execute_auto_command("/status", "", tmp)
        assert result.get("command") == "/status"
        assert "kinds" in result
        blocked = execute_auto_command("/clear", "", tmp)
        assert "error" in blocked

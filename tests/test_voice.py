"""The voice module: STT through the Spark whisper server, TTS via an
env-configurable command."""
import unittest

from qwen_learning import voice


class VoiceTests(unittest.TestCase):
    def test_transcribe_requires_bytes(self):
        with self.assertRaises(TypeError):
            voice.transcribe("not bytes")

    def test_transcribe_offline_reports_honestly(self):
        result = voice.transcribe(b"RIFFxxxx", stt_url="http://127.0.0.1:1/transcribe",
                                  timeout=2)
        self.assertFalse(result["ok"])
        self.assertIn("error", result)

    def test_speak_validates_text(self):
        with self.assertRaises(ValueError):
            voice.speak("   ")

    def test_speak_runs_the_configured_command(self):
        fake_cmd = "python -c \"import sys; sys.stdout.buffer.write(b'RIFF-fake-wav')\""
        wav = voice.speak("hello", tts_cmd=fake_cmd)
        self.assertEqual(wav, b"RIFF-fake-wav")


if __name__ == "__main__":
    unittest.main()

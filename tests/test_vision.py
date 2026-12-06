"""Vision payloads: images and honest PDF handling."""
import base64
import io
import tempfile
from pathlib import Path

from PIL import Image

from qwen_learning.vision import image_payload, pdf_payload


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_payload_is_openai_shaped():
    raw = _png_bytes()
    parts = image_payload(raw, "describe this")
    assert parts[0]["type"] == "image_url"
    url = parts[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == raw
    assert parts[1] == {"type": "text", "text": "describe this"}


def test_image_payload_accepts_paths_and_rejects_bad_formats():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pic.png"
        path.write_bytes(_png_bytes())
        parts = image_payload(path, "p")
        assert parts[0]["type"] == "image_url"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pic.gif"
        Image.new("RGB", (2, 2)).save(path, format="GIF")
        try:
            image_payload(path, "p")
            raise AssertionError("gif should be rejected")
        except ValueError:
            pass


def test_pdf_payload_never_fakes_support():
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fake.pdf"
        fake.write_bytes(b"%PDF-1.4 garbage without a real xref")
        parts = pdf_payload(fake, "read this")
        assert parts[0]["type"] == "text"
        assert "read this" in parts[0]["text"]
        # either extracted text pages or an honest limitation note
        assert ("[pdf" in parts[0]["text"] or "page" in parts[0]["text"]
                or "extract" in parts[0]["text"].lower())


def test_pdf_missing_path_raises():
    try:
        pdf_payload("does-not-exist.pdf", "p")
        raise AssertionError("missing pdf should raise")
    except ValueError:
        pass

"""Vision payloads for the model loop: images and PDFs.

Images: Pillow loads png/jpg/webp and produces an OpenAI-style
multimodal content part with a base64 data URL.

PDFs: pypdf extracts the first pages as text parts alongside the prompt.
When pypdf or the extraction fails, the module reports the limitation
honestly (a structured "unsupported" part) - PDF support is never faked.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Union

SUPPORTED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_PDF_PAGES = 16


def image_payload(image: Union[str, Path, bytes], prompt: str) -> list[dict]:
    """OpenAI-style content parts: the image as a data URL plus the text."""
    from PIL import Image
    if isinstance(image, (str, Path)):
        raw = Path(image).read_bytes()
        name = str(image)
    else:
        raw = image
        name = "image"
    with Image.open(io.BytesIO(raw)) as opened:
        fmt = (opened.format or "").upper()
        if fmt not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"unsupported image format {fmt!r}; use png, jpg or webp")
        opened.load()
    mime = "image/" + ("jpeg" if fmt == "JPEG" else fmt.lower())
    data_url = f"data:{mime};base64," + base64.b64encode(raw).decode()
    return [
        {"type": "image_url", "image_url": {"url": data_url, "detail": "auto"}},
        {"type": "text", "text": prompt},
    ]


def pdf_payload(pdf: Union[str, Path], prompt: str,
                max_pages: int = MAX_PDF_PAGES) -> list[dict]:
    """Text parts for the first pages plus the prompt; on any failure the
    limitation is reported explicitly, never faked."""
    path = Path(pdf)
    if not path.is_file():
        raise ValueError("pdf path does not exist")
    try:
        from pypdf import PdfReader
    except ImportError:
        return [{"type": "text",
                 "text": prompt + "\n[pdf extraction unavailable: pypdf is not installed]"}]
    try:
        reader = PdfReader(str(path))
        pages = []
        for index, page in enumerate(reader.pages[:max_pages]):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[page {index + 1}]\n{text}")
        if not pages:
            return [{"type": "text",
                     "text": prompt + "\n[pdf contained no extractable text]"}]
        body = "\n\n".join(pages)
        if len(reader.pages) > max_pages:
            body += f"\n\n[only the first {max_pages} of {len(reader.pages)} pages are included]"
        return [{"type": "text", "text": prompt + "\n\n" + body}]
    except Exception as exc:  # any extraction failure: the honest note
        return [{"type": "text",
                 "text": prompt + f"\n[pdf extraction failed: {exc}]"}]

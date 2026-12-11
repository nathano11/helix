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
        if opened.width * opened.height > 16_000_000:
            raise ValueError("images may contain at most 16 million pixels")
        opened.load()
    mime = "image/" + ("jpeg" if fmt == "JPEG" else fmt.lower())
    data_url = f"data:{mime};base64," + base64.b64encode(raw).decode()
    return [
        {"type": "image_url", "image_url": {"url": data_url, "detail": "auto"}},
        {"type": "text", "text": prompt},
    ]


def chat_image_parts(images, prompt: str) -> list[dict]:
    """Validate a bounded set of local uploads and build one multimodal user turn."""
    if not isinstance(images, list) or not 1 <= len(images) <= 4:
        raise ValueError("Attach between one and four images")
    from PIL.Image import DecompressionBombError
    parts = [{"type": "text", "text": prompt}]
    remaining = 4 * 1024 * 1024
    for encoded in images:
        if not isinstance(encoded, str) or len(encoded) > 4 * ((remaining + 2) // 3):
            raise ValueError("Image uploads may total at most 4 MiB")
        try:
            raw = base64.b64decode(encoded, validate=True)
            if len(raw) > remaining:
                raise ValueError("Image uploads may total at most 4 MiB")
            parts.append(image_payload(raw, "")[0])
        except (ValueError, OSError, DecompressionBombError) as exc:
            raise ValueError("Invalid image attachment: " + str(exc)) from None
        remaining -= len(raw)
    return parts


def _stdlib_pdf_text_fallback(raw_bytes: bytes) -> tuple[str, int]:
    """Pure-stdlib resilient PDF text extractor for truncated/non-strict PDFs."""
    import re
    import zlib
    chunks: list[str] = []
    streams: list[bytes] = [raw_bytes]
    for match in re.finditer(rb"stream\r?\n(.*?)(?:\r?\nendstream|$)", raw_bytes, flags=re.S):
        blob = match.group(1)
        if not blob:
            continue
        decompressed = None
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS, zlib.MAX_WBITS | 32):
            try:
                decompressed = zlib.decompressobj(wbits).decompress(blob)
                if decompressed:
                    break
            except zlib.error:
                continue
        streams.append(decompressed if decompressed else blob)
    for stream_data in streams:
        for bt_match in re.finditer(rb"(?:^|[\s\r\n])BT\b(.*?)(?:\bET(?=$|[\s\r\n])|$)", stream_data, flags=re.S):
            seg = bt_match.group(1)
            for lit in re.finditer(rb"\(((?:\\.|[^\\()])*)\)", seg):
                raw_s = lit.group(1)
                raw_s = raw_s.replace(rb"\n", b"\n").replace(rb"\r", b"\r").replace(rb"\t", b"\t")
                raw_s = raw_s.replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
                txt = raw_s.decode("latin-1", errors="ignore").strip()
                if txt and sum(ch.isprintable() for ch in txt) >= max(1, len(txt) // 2):
                    chunks.append(txt)
            for hx in re.finditer(rb"<([0-9A-Fa-f]{4,})>\s*(?:Tj|TJ|\')", seg):
                hx_bytes = hx.group(1)
                if len(hx_bytes) % 2 == 1:
                    hx_bytes += b"0"
                try:
                    raw_h = bytes.fromhex(hx_bytes.decode("ascii"))
                    if raw_h.startswith(b"\xfe\xff"):
                        txt = raw_h[2:].decode("utf-16-be", errors="ignore").strip()
                    elif len(raw_h) >= 4 and raw_h[0::2].count(0) > len(raw_h) // 4:
                        txt = raw_h.decode("utf-16-be", errors="ignore").strip()
                    else:
                        txt = raw_h.decode("latin-1", errors="ignore").strip()
                    if txt and sum(ch.isprintable() for ch in txt) >= max(1, len(txt) // 2):
                        chunks.append(txt)
                except ValueError:
                    continue
    page_count = len(re.findall(rb"/Type\s*/Page\b", raw_bytes))
    return (" ".join(chunks)[:200_000], page_count)


def pdf_payload(pdf: Union[str, Path], prompt: str,
                max_pages: int = MAX_PDF_PAGES) -> list[dict]:
    """Text parts for the first pages plus the prompt; handles truncated/non-strict
    PDFs with strict=False, EOF repair, and pure-stdlib fallback; never fakes content."""
    path = Path(pdf)
    if not path.is_file():
        raise ValueError("pdf path does not exist")
    raw_bytes = path.read_bytes()
    pypdf_err = None
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None  # type: ignore[assignment]
    if PdfReader is not None:
        for candidate in (raw_bytes, raw_bytes + b"\n%%EOF\n"):
            try:
                reader = PdfReader(io.BytesIO(candidate), strict=False)
                pages = []
                total_pages = len(reader.pages)
                for index, page in enumerate(reader.pages[:max_pages]):
                    try:
                        text = (page.extract_text() or "").strip()
                    except Exception:
                        text = ""
                    if text:
                        pages.append(f"[page {index + 1}]\n{text}")
                if pages:
                    body = "\n\n".join(pages)
                    if total_pages > max_pages:
                        body += f"\n\n[only the first {max_pages} of {total_pages} pages are included]"
                    return [{"type": "text", "text": prompt + "\n\n" + body}]
                if candidate is raw_bytes and total_pages > 0:
                    break
            except Exception as exc:
                pypdf_err = exc
    fallback_text, page_count = _stdlib_pdf_text_fallback(raw_bytes)
    if fallback_text:
        return [{"type": "text", "text": prompt + "\n\n" + fallback_text}]
    if PdfReader is None:
        return [{"type": "text",
                 "text": prompt + "\n[pdf extraction unavailable: pypdf is not installed]"}]
    if pypdf_err is not None:
        return [{"type": "text",
                 "text": prompt + f"\n[pdf extraction failed: {pypdf_err}]"}]
    return [{"type": "text",
             "text": prompt + "\n[pdf contained no extractable text]"}]

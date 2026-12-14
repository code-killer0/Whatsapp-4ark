"""Document parser for user-uploaded PDF, DOCX, TXT, MD, and JSON business info files."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_EXTRACTED_TEXT_CHARS = 15_000
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".json"}


def _extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract selectable text from all pages of a PDF file."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[str] = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
    text = "\n\n".join(pages).strip()
    if not text:
        raise ValueError(
            "No selectable text found in PDF (it may be a scanned image PDF). "
            "Please upload a text-based PDF or paste your business info directly."
        )
    return text


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph and table text from a DOCX archive using stdlib XML."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    lines: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX file: word/document.xml not found.")
        tree = ET.fromstring(zf.read("word/document.xml"))

    for para in tree.findall(".//w:p", ns):
        parts = [t.text for t in para.findall(".//w:t", ns) if t.text]
        joined = "".join(parts).strip()
        if joined:
            lines.append(joined)

    text = "\n".join(lines).strip()
    if not text:
        raise ValueError("Uploaded DOCX document is empty.")
    return text


def build_text_business_info(
    text: str,
    business_name: str = "",
    business_type: str = "",
    google_review_link: str = "",
) -> dict[str, Any]:
    """Wrap unstructured extracted or pasted text into a standard business_info dict."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Business info text cannot be empty.")
    if len(cleaned) > MAX_EXTRACTED_TEXT_CHARS:
        raise ValueError(
            f"Extracted business info ({len(cleaned)} chars) exceeds the "
            f"{MAX_EXTRACTED_TEXT_CHARS}-character limit for low-latency prompting."
        )

    info: dict[str, Any] = {
        "business_name": business_name.strip() or "Custom Business",
        "type": business_type.strip() or "local business",
        "business_details": cleaned,
    }
    if google_review_link.strip():
        info["google_review_link"] = google_review_link.strip()
    return info


def parse_uploaded_business_file(
    filename: str,
    raw_bytes: bytes,
    business_name: str = "",
    business_type: str = "",
    google_review_link: str = "",
) -> dict[str, Any]:
    """Parse an uploaded .pdf, .docx, .txt, .md, or .json file into a business_info dict."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 5 MB size limit.")

    path = Path(filename or "business.txt")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    fallback_name = business_name.strip() or path.stem.replace("_", " ").replace("-", " ").strip()

    if ext == ".json":
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON file: {exc}") from exc
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("JSON file must contain a non-empty JSON object.")
        if business_name.strip():
            parsed["business_name"] = business_name.strip()
        if google_review_link.strip():
            parsed["google_review_link"] = google_review_link.strip()
        return parsed

    if ext == ".pdf":
        text = _extract_pdf_text(raw_bytes)
    elif ext == ".docx":
        text = _extract_docx_text(raw_bytes)
    else:
        text = raw_bytes.decode("utf-8", errors="replace").strip()

    return build_text_business_info(
        text=text,
        business_name=fallback_name,
        business_type=business_type,
        google_review_link=google_review_link,
    )

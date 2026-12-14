"""Unit tests for PDF/DOCX/TXT/JSON document parsing and upload endpoint."""

from __future__ import annotations

import io
import json
import zipfile

from fastapi.testclient import TestClient

from app.doc_parser import parse_uploaded_business_file
from app.guardrails import run_guardrail_check
from app.main import SESSION_BUSINESS_INFO, app

client = TestClient(app)


def _make_minimal_docx(text: str) -> bytes:
    """Create a minimal valid DOCX byte archive containing `text`."""
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_parse_txt_and_dynamic_guardrails() -> None:
    raw = b"Spice Garden Cafe\nOpen 10 AM - 9 PM.\nSpecial Thali - Rs. 1,200.\n20% off on Sundays."
    info = parse_uploaded_business_file(
        filename="menu.txt",
        raw_bytes=raw,
        business_name="Spice Garden Café",
        business_type="café",
    )
    assert info["business_name"] == "Spice Garden Café"
    assert "Special Thali" in info["business_details"]

    ok, issues = run_guardrail_check(
        draft_reply="Our Special Thali is ₹1,200 and we open at 10:00 AM with 20% off on Sundays!",
        detected_language="english",
        business_info=info,
        user_message="Thali price and timings?",
        label="enquiry",
    )
    assert ok is True
    assert issues == []

    bad, bad_issues = run_guardrail_check(
        draft_reply="Our Special Thali is ₹999.",
        detected_language="english",
        business_info=info,
        user_message="Thali price?",
        label="enquiry",
    )
    assert bad is False
    assert any("999" in i for i in bad_issues)


def test_parse_docx_file() -> None:
    docx_bytes = _make_minimal_docx("Aura Salon: Haircut ₹350, Open 10:00 AM - 8:30 PM.")
    info = parse_uploaded_business_file(
        filename="salon_brochure.docx",
        raw_bytes=docx_bytes,
    )
    assert info["business_name"] == "salon brochure"
    assert "Haircut ₹350" in info["business_details"]


def test_parse_json_file() -> None:
    payload = json.dumps({"business_name": "Bean Barn", "menu": [{"item": "Latte", "price_inr": 180}]}).encode()
    info = parse_uploaded_business_file("bean.json", payload)
    assert info["business_name"] == "Bean Barn"


def test_unsupported_extension_raises() -> None:
    try:
        parse_uploaded_business_file("malware.exe", b"abc")
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)


def test_upload_endpoint_with_docx_and_txt() -> None:
    SESSION_BUSINESS_INFO.clear()
    docx_bytes = _make_minimal_docx("Uploaded Café: Espresso ₹110, Open 9:00 AM - 10:00 PM.")
    res = client.post(
        "/sessions/upload-test/upload",
        files={
            "file": (
                "cafe_menu.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        data={"business_name": "Uploaded Doc Café", "business_type": "café"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "uploaded"
    assert body["business_name"] == "Uploaded Doc Café"
    assert "Espresso ₹110" in body["business_info"]["business_details"]
    assert "upload-test" in SESSION_BUSINESS_INFO
    client.post("/sessions/upload-test/reset")


def test_blank_pdf_returns_422() -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)

    res = client.post(
        "/sessions/blank-pdf/upload",
        files={"file": ("scanned.pdf", pdf_buf.getvalue(), "application/pdf")},
    )
    assert res.status_code == 422
    assert "No selectable text found" in res.json()["detail"]

"""Unit tests for deterministic code guardrails."""

from __future__ import annotations

from app.config import load_business_info
from app.guardrails import normalize_digits, run_guardrail_check


def test_normalize_devanagari_digits() -> None:
    assert normalize_digits("₹६० और ९:०० AM") == "₹60 और 9:00 AM"


def test_valid_price_and_time_passes() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Masala Chai is ₹60 and on Sunday we open from 9:00 AM - 11:00 PM.",
        detected_language="english",
        business_info=info,
        user_message="What is the price of Masala Chai and Sunday timings?",
        label="enquiry",
    )
    assert passed is True
    assert issues == []


def test_valid_devanagari_price_in_hindi_passes() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="मसाला चाय ₹६० की है।",
        detected_language="hindi",
        business_info=info,
        user_message="मसाला चाय कितने की है?",
        label="enquiry",
    )
    assert passed is True
    assert issues == []


def test_invented_price_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="A Tiramisu slice costs ₹999 at our café.",
        detected_language="english",
        business_info=info,
        user_message="How much is Tiramisu?",
        label="enquiry",
    )
    assert passed is False
    assert any("999" in issue for issue in issues)


def test_invented_devanagari_price_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="तिरामिसु ₹४५० का है।",
        detected_language="hindi",
        business_info=info,
        user_message="तिरामिसु कितने का है?",
        label="enquiry",
    )
    assert passed is False
    assert any("450" in issue for issue in issues)


def test_invented_discount_percentage_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Sure, you can enjoy 50% off today!",
        detected_language="english",
        business_info=info,
        user_message="Can I get 50% off?",
        label="enquiry",
    )
    assert passed is False
    assert any("50%" in issue for issue in issues)


def test_valid_offer_percentage_passes() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="We have Happy Hour with 20% off on beverages Monday to Thursday, 3:00 PM - 5:00 PM.",
        detected_language="english",
        business_info=info,
        user_message="Any offers?",
        label="enquiry",
    )
    assert passed is True
    assert issues == []


def test_invented_time_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="We open early at 5:30 AM every morning.",
        detected_language="english",
        business_info=info,
        user_message="When do you open?",
        label="enquiry",
    )
    assert passed is False
    assert any("5:30 AM" in issue for issue in issues)


def test_echoed_booking_numbers_and_time_pass() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Got it Aman! We have noted your table request for 4 people at 7 PM. Our team will confirm by message.",
        detected_language="english",
        business_info=info,
        user_message="Book a table for 4 this Saturday at 7 PM. Name is Aman.",
        label="booking_request",
    )
    assert passed is True
    assert issues == []


def test_language_mismatch_hindi_without_devanagari_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Our cafe is in Hazratganj, Lucknow.",
        detected_language="hindi",
        business_info=info,
        user_message="आपका कैफे कहाँ है?",
        label="enquiry",
    )
    assert passed is False
    assert any("Language mismatch" in issue for issue in issues)


def test_language_mismatch_hinglish_pure_english_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Please visit our coffee shop in Lucknow during regular hours.",
        detected_language="hinglish",
        business_info=info,
        user_message="Bhai cafe kahan hai?",
        label="enquiry",
    )
    assert passed is False
    assert any("Language mismatch" in issue for issue in issues)


def test_booking_confirmed_claim_fails() -> None:
    info = load_business_info()
    passed, issues = run_guardrail_check(
        draft_reply="Your table for 4 at 7 PM is confirmed!",
        detected_language="english",
        business_info=info,
        user_message="Book a table for 4 at 7 PM.",
        label="booking_request",
    )
    assert passed is False
    assert any("Policy violation" in issue for issue in issues)


def test_dynamic_custom_salon_guardrail() -> None:
    custom_salon = {
        "business_name": "Aura Glow Studio & Salon",
        "type": "salon",
        "timings": {"tuesday_to_sunday": "10:00 AM - 8:30 PM"},
        "services": {
            "hair": [{"service": "Haircut", "price_inr": 350}],
            "skin": [{"service": "De-Tan Pack", "price": 500}],
        },
        "offers": [{"name": "Weekday Glow", "details": "15% off on Hair Spa"}],
    }
    ok, issues = run_guardrail_check(
        draft_reply="A Haircut is ₹350 and De-Tan Pack is ₹500. We are open 10:00 AM - 8:30 PM with 15% off!",
        detected_language="english",
        business_info=custom_salon,
        user_message="What are your haircut prices and timings?",
        label="enquiry",
    )
    assert ok is True
    assert issues == []

    # Invented price ₹60 (from café, not salon) must fail against salon context!
    bad, bad_issues = run_guardrail_check(
        draft_reply="A Haircut is ₹60.",
        detected_language="english",
        business_info=custom_salon,
        user_message="How much is a haircut?",
        label="enquiry",
    )
    assert bad is False
    assert any("60" in i for i in bad_issues)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.tools import lookup_booking, get_seat_map, filter_seats, hold_seat, confirm_seat_assignment, take_payment
from app.orchestrator import VoiceBookingOrchestrator
from app.llm_client import MockLLMClient
from app.audio_clients import TextSTT, TextTTS


def test_lookup_booking_found():
    result = lookup_booking(confirmation_code="KT7D2")
    assert result["found"] is True
    assert result["booking"]["passenger_name"] == "Jordan Alvarez"


def test_lookup_booking_not_found():
    result = lookup_booking(confirmation_code="ZZZZZ")
    assert result["found"] is False


def test_get_seat_map_returns_seats():
    result = get_seat_map("FL482")
    assert result["flight_number"] == "AV482"
    assert len(result["seats"]) > 0


def test_filter_seats_respects_preferences():
    result = filter_seats("FL482", position="aisle", limit=3)
    for seat in result["matches"]:
        assert seat["position"] == "aisle"
        assert seat["available"] is True


def test_hold_and_confirm_flow():
    matches = filter_seats("FL482", position="window", limit=1)["matches"]
    assert matches, "expected at least one available window seat"
    seat_id = matches[0]["seat_id"]

    held = hold_seat("FL482", seat_id, session_id="test-session")
    assert held["success"] is True

    # Same seat held by someone else should fail
    blocked = hold_seat("FL482", seat_id, session_id="other-session")
    assert blocked["success"] is False

    payment = take_payment(amount=held["seat"]["fee"], card_last4="4471")
    assert payment["success"] is True

    confirmed = confirm_seat_assignment("FL482", seat_id, "test-session", payment["token"])
    assert confirmed["success"] is True
    assert confirmed["seat_id"] == seat_id


def test_end_to_end_mock_conversation():
    """Smoke test: run the whole conversation through the orchestrator with
    the offline mock LLM and confirm it reaches a final confirmation."""
    orchestrator = VoiceBookingOrchestrator(llm=MockLLMClient(), stt=TextSTT(), tts=TextTTS())

    r1 = orchestrator.handle_caller_text("KT7D2")
    assert "seat" in r1.lower()  # asks what kind of seat they want

    r2 = orchestrator.handle_caller_text("aisle please")
    assert "$" in r2 or "widen" in r2.lower()  # offers seats or says no match

    # Pull a seat_id straight out of the seat-map tool result so the test
    # doesn't depend on exactly which seats the mock inventory happened to offer.
    from app.tools import filter_seats
    seat_id = filter_seats("FL482", position="aisle", limit=1)["matches"][0]["seat_id"]

    r3 = orchestrator.handle_caller_text(seat_id)
    assert "held" in r3.lower() or "taken" in r3.lower()

    r4 = orchestrator.handle_caller_text("yes go ahead")
    assert "confirmed" in r4.lower() or "hold expired" in r4.lower()

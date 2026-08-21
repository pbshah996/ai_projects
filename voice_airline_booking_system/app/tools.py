"""Tool layer. These are the ONLY source of truth the LLM is allowed to speak from.

Each function returns plain dict/JSON-serializable data so it can be dropped
straight into an LLM tool-call response. Nothing here talks to the LLM —
this file has zero knowledge of the dialogue layer, which keeps it easy to
unit test and easy to later replace with real backend/API calls.
"""
from __future__ import annotations
from typing import Optional
from app.mock_data import FLIGHTS, BOOKINGS
from app.models import Booking, PaymentResult


class ToolError(Exception):
    """Raised when a tool can't complete — orchestrator turns this into a
    graceful spoken fallback rather than letting the LLM improvise."""


def lookup_booking(confirmation_code: Optional[str] = None,
                    phone_last4: Optional[str] = None,
                    passenger_name: Optional[str] = None) -> dict:
    """Resolve a caller's identity to a booking. Mirrors the graceful
    degradation path from the healthcare patient-lookup step: try the
    strongest identifier first, fall back to weaker combinations."""
    code = (confirmation_code or "").strip().upper()
    if code and code in BOOKINGS:
        b = BOOKINGS[code]
        return {"found": True, "booking": b.model_dump()}

    if phone_last4:
        for b in BOOKINGS.values():
            if b.phone_last4 == phone_last4:
                return {"found": True, "booking": b.model_dump()}

    if passenger_name:
        name_norm = passenger_name.strip().lower()
        for b in BOOKINGS.values():
            if b.passenger_name.lower() == name_norm:
                return {"found": True, "booking": b.model_dump()}

    return {"found": False, "booking": None}


def get_seat_map(flight_id: str) -> dict:
    """Return the live seat map. Orchestrator should re-fetch this after
    any hold/release so quoted availability is never stale."""
    flight = FLIGHTS.get(flight_id)
    if not flight:
        raise ToolError(f"No such flight_id: {flight_id}")
    return {
        "flight_id": flight.flight_id,
        "flight_number": flight.flight_number,
        "origin": flight.origin,
        "destination": flight.destination,
        "date": flight.date,
        "seats": [s.model_dump() for s in flight.seats],
    }


def filter_seats(flight_id: str,
                  position: Optional[str] = None,
                  cabin_class: Optional[str] = None,
                  extra_legroom: Optional[bool] = None,
                  max_fee: Optional[float] = None,
                  limit: int = 3) -> dict:
    """Filter the live seat map by caller preferences. Only returns seats
    that are currently available and not on hold."""
    flight = FLIGHTS.get(flight_id)
    if not flight:
        raise ToolError(f"No such flight_id: {flight_id}")

    candidates = [s for s in flight.seats if s.available and s.held_by is None]
    if position:
        candidates = [s for s in candidates if s.position == position]
    if cabin_class:
        candidates = [s for s in candidates if s.cabin_class == cabin_class]
    if extra_legroom is not None:
        candidates = [s for s in candidates if s.extra_legroom == extra_legroom]
    if max_fee is not None:
        candidates = [s for s in candidates if s.fee <= max_fee]

    candidates.sort(key=lambda s: (s.fee, s.row))
    top = candidates[:limit]
    return {"matches": [s.model_dump() for s in top], "total_matches": len(candidates)}


def hold_seat(flight_id: str, seat_id: str, session_id: str) -> dict:
    """Temporary hold — not a booking — so the seat can't be taken mid-call."""
    flight = FLIGHTS.get(flight_id)
    if not flight:
        raise ToolError(f"No such flight_id: {flight_id}")
    seat = next((s for s in flight.seats if s.seat_id == seat_id), None)
    if not seat:
        raise ToolError(f"No such seat_id: {seat_id}")
    if not seat.available or (seat.held_by and seat.held_by != session_id):
        return {"success": False, "reason": "seat_unavailable"}

    seat.held_by = session_id
    return {"success": True, "seat": seat.model_dump()}


def release_seat(flight_id: str, seat_id: str, session_id: str) -> dict:
    flight = FLIGHTS.get(flight_id)
    if not flight:
        raise ToolError(f"No such flight_id: {flight_id}")
    seat = next((s for s in flight.seats if s.seat_id == seat_id), None)
    if seat and seat.held_by == session_id:
        seat.held_by = None
        return {"success": True}
    return {"success": False}


def take_payment(amount: float, card_last4: str) -> dict:
    """Stand-in for a tokenized payment gateway call. In production this
    would be a DTMF capture flow or a card-on-file token exchange —
    raw card numbers never pass through the LLM's context in either case."""
    if amount <= 0:
        return PaymentResult(success=True, token="NO_CHARGE", amount=0.0).model_dump()
    # Simulated gateway — always succeeds here for demo purposes.
    token = f"tok_{card_last4}_{int(amount * 100)}"
    return PaymentResult(success=True, token=token, card_last4=card_last4, amount=amount).model_dump()


def confirm_seat_assignment(flight_id: str, seat_id: str, session_id: str, payment_token: str) -> dict:
    flight = FLIGHTS.get(flight_id)
    if not flight:
        raise ToolError(f"No such flight_id: {flight_id}")
    seat = next((s for s in flight.seats if s.seat_id == seat_id), None)
    if not seat or seat.held_by != session_id:
        return {"success": False, "reason": "hold_expired_or_invalid"}

    seat.available = False
    seat.held_by = None

    for booking in BOOKINGS.values():
        if booking.flight_id == flight_id:
            booking.current_seat_id = seat_id

    return {
        "success": True,
        "seat_id": seat_id,
        "fee": seat.fee,
        "payment_token": payment_token,
    }


# Registry used by the orchestrator to dispatch LLM tool calls by name.
TOOL_REGISTRY = {
    "lookup_booking": lookup_booking,
    "get_seat_map": get_seat_map,
    "filter_seats": filter_seats,
    "hold_seat": hold_seat,
    "release_seat": release_seat,
    "take_payment": take_payment,
    "confirm_seat_assignment": confirm_seat_assignment,
}

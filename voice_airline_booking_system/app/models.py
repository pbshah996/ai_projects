"""Core data models for the voice airline seat booking system."""
from __future__ import annotations
from typing import Optional, Literal
from pydantic import BaseModel


class Seat(BaseModel):
    seat_id: str          # e.g. "14C"
    row: int
    column: str            # "A".."F"
    cabin_class: Literal["economy", "premium_economy", "business"]
    position: Literal["window", "middle", "aisle"]
    extra_legroom: bool = False
    exit_row: bool = False
    fee: float = 0.0        # USD upgrade/assignment fee, 0 if free
    available: bool = True
    held_by: Optional[str] = None  # session id currently holding this seat


class Flight(BaseModel):
    flight_id: str
    flight_number: str
    origin: str
    destination: str
    date: str               # ISO date
    seats: list[Seat]


class Booking(BaseModel):
    confirmation_code: str
    passenger_name: str
    phone_last4: str
    flight_id: str
    current_seat_id: Optional[str] = None


class PaymentResult(BaseModel):
    success: bool
    token: Optional[str] = None
    card_last4: Optional[str] = None
    amount: float = 0.0
    reason: Optional[str] = None


class DialogueState(BaseModel):
    """Everything the orchestrator needs to remember across turns."""
    session_id: str
    stage: Literal[
        "greeting",
        "identify",
        "seat_map",
        "preferences",
        "hold_confirm",
        "payment",
        "done",
        "handoff",
    ] = "greeting"
    booking: Optional[Booking] = None
    flight: Optional[Flight] = None
    held_seat_id: Optional[str] = None
    last_offered_seat_ids: list[str] = []
    failed_identify_attempts: int = 0
    transcript: list[dict] = []   # [{"role": "...", "content": "..."}]

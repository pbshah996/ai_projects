"""Mock backend: stands in for the real PNR system + seat inventory API.

In production these functions (lookup_booking, get_seat_map, hold, confirm)
would call your actual reservation system. Keeping them isolated here means
swapping in the real backend later only touches this file.
"""
from __future__ import annotations
import random
import string
from app.models import Booking, Flight, Seat

# Fixed seed so the seat map is reproducible across runs — makes the demo
# script and tests deterministic instead of depending on random luck.
random.seed(42)

_ROWS = range(10, 32)
_COLS = ["A", "B", "C", "D", "E", "F"]


def _build_seats() -> list[Seat]:
    seats = []
    for row in _ROWS:
        cabin = "business" if row < 12 else ("premium_economy" if row < 15 else "economy")
        exit_row = row in (14, 22)
        for col in _COLS:
            position = "window" if col in ("A", "F") else ("aisle" if col in ("C", "D") else "middle")
            fee = 0.0
            if cabin == "business":
                fee = 0.0  # already paid for in fare class, no extra seat fee
            elif exit_row or (cabin == "premium_economy"):
                fee = 45.0 if position != "middle" else 35.0
            elif position == "aisle" or position == "window":
                fee = 12.0
            seats.append(
                Seat(
                    seat_id=f"{row}{col}",
                    row=row,
                    column=col,
                    cabin_class=cabin,
                    position=position,
                    extra_legroom=exit_row or cabin in ("premium_economy", "business"),
                    exit_row=exit_row,
                    fee=fee,
                    available=random.random() > 0.35,  # simulate realistic partial occupancy
                )
            )
    return seats


FLIGHTS: dict[str, Flight] = {}
BOOKINGS: dict[str, Booking] = {}


def _seed():
    flight = Flight(
        flight_id="FL482",
        flight_number="AV482",
        origin="JFK",
        destination="SFO",
        date="2026-09-14",
        seats=_build_seats(),
    )
    FLIGHTS[flight.flight_id] = flight

    BOOKINGS["KT7D2"] = Booking(
        confirmation_code="KT7D2",
        passenger_name="Jordan Alvarez",
        phone_last4="4471",
        flight_id="FL482",
        current_seat_id=None,
    )


_seed()


def gen_confirmation_code() -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=5))

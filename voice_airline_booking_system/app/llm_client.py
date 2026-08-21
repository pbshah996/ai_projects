"""LLM client layer. Two implementations behind one interface:

- OpenAICompatibleClient: talks to any OpenAI-compatible chat-completions
  endpoint (NVIDIA NIM, OpenRouter, a self-hosted vLLM server running
  Qwen3, or OpenAI itself). Point it at your endpoint + key via env vars.

- MockLLMClient: a small deterministic state machine that reproduces the
  same tool-calling flow without any network access, so the rest of the
  system (orchestrator, tools, TTS/STT stubs) is fully testable offline.

The orchestrator only depends on the LLMClient interface, so swapping
Mock -> real is a one-line change (see demo_cli.py).
"""
from __future__ import annotations
import json
import os
from abc import ABC, abstractmethod
from typing import Any, Optional


class LLMClient(ABC):
    @abstractmethod
    def next_turn(self, messages: list[dict], tools: list[dict]) -> dict:
        """Given the running message history and tool schemas, return either:
        {"type": "tool_call", "name": str, "arguments": dict, "call_id": str}
        or
        {"type": "message", "content": str}
        """
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """Works with NVIDIA NIM, OpenRouter, vLLM, or OpenAI's own API —
    they all speak the same chat-completions + tools JSON shape.

    Env vars:
      LLM_BASE_URL   e.g. https://integrate.api.nvidia.com/v1
      LLM_API_KEY    your key
      LLM_MODEL      e.g. "qwen/qwen3-235b-a22b" (NIM) or provider-specific id
    """

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL", "qwen/qwen3-235b-a22b")
        if not self.base_url or not self.api_key:
            raise RuntimeError(
                "OpenAICompatibleClient requires LLM_BASE_URL and LLM_API_KEY "
                "(e.g. NVIDIA NIM: https://integrate.api.nvidia.com/v1, "
                "or OpenRouter: https://openrouter.ai/api/v1)"
            )
        import requests  # local import so the mock path has zero extra deps
        self._requests = requests

    def next_turn(self, messages: list[dict], tools: list[dict]) -> dict:
        resp = self._requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        tool_calls = choice.get("tool_calls")
        if tool_calls:
            call = tool_calls[0]
            return {
                "type": "tool_call",
                "name": call["function"]["name"],
                "arguments": json.loads(call["function"]["arguments"]),
                "call_id": call["id"],
            }
        return {"type": "message", "content": choice.get("content", "")}


class MockLLMClient(LLMClient):
    """Deterministic offline stand-in. Rather than trying to reproduce real
    NLU, it tracks an explicit conversation phase (how many user turns have
    happened, what the last tool call was) and reproduces the same
    identify -> preferences -> offer -> hold -> pay -> confirm progression
    a real tool-calling LLM would follow. Good enough to exercise the full
    pipeline end to end with zero network access; not a substitute for the
    real LLM's actual language understanding.
    """

    def next_turn(self, messages: list[dict], tools: list[dict]) -> dict:
        last_user = self._last_user_text(messages)
        last_msg = messages[-1]
        last_tool_result = (
            json.loads(last_msg["content"]) if last_msg["role"] == "tool" else None
        )
        last_tool_name = last_msg.get("name") if last_msg["role"] == "tool" else None

        # State is derived from the single most recent tool EVENT in the
        # whole transcript, not a cumulative "tools called so far" list —
        # that's what lets a retry (wrong code, then correct code; seat
        # taken, then a different seat) work instead of getting stuck
        # thinking the earlier attempt already satisfied that step.
        prev_tool_name, prev_tool_result = self._last_tool_event(messages)

        # 1) Just got a fresh user utterance -> decide what tool (if any) to call.
        if last_msg["role"] == "user":
            if prev_tool_name is None:
                return {"type": "tool_call", "name": "lookup_booking",
                        "arguments": {"confirmation_code": self._extract_code(last_user)},
                        "call_id": "mock-identify"}

            if prev_tool_name == "lookup_booking":
                if not prev_tool_result.get("found"):
                    # Caller is retrying identification with new info.
                    return {"type": "tool_call", "name": "lookup_booking",
                            "arguments": {"confirmation_code": self._extract_code(last_user),
                                           "phone_last4": self._extract_phone_last4(last_user)},
                            "call_id": "mock-identify-retry"}
                prefs = self._extract_prefs(last_user)
                prefs["flight_id"] = self._last_flight_id(messages)
                return {"type": "tool_call", "name": "filter_seats",
                        "arguments": prefs, "call_id": "mock-filter"}

            if prev_tool_name == "filter_seats":
                seat_id = self._extract_seat_id(last_user)
                return {"type": "tool_call", "name": "hold_seat",
                        "arguments": {"flight_id": self._last_flight_id(messages),
                                       "seat_id": seat_id, "session_id": "demo-session"},
                        "call_id": "mock-hold"}

            if prev_tool_name == "hold_seat":
                if not prev_tool_result.get("success"):
                    # Last hold failed (seat taken) -> treat this utterance
                    # as a new seat choice and try again.
                    seat_id = self._extract_seat_id(last_user)
                    return {"type": "tool_call", "name": "hold_seat",
                            "arguments": {"flight_id": self._last_flight_id(messages),
                                           "seat_id": seat_id, "session_id": "demo-session"},
                            "call_id": "mock-hold-retry"}
                seat = prev_tool_result["seat"]
                if not self._affirmative(last_user):
                    return {"type": "message", "content": "No problem — want to look at other seats instead?"}
                if seat["fee"] > 0:
                    return {"type": "tool_call", "name": "take_payment",
                            "arguments": {"amount": seat["fee"], "card_last4": "4471"},
                            "call_id": "mock-pay"}
                return {"type": "tool_call", "name": "confirm_seat_assignment",
                        "arguments": {"flight_id": self._last_flight_id(messages),
                                       "seat_id": seat["seat_id"], "session_id": "demo-session",
                                       "payment_token": "NO_CHARGE"}, "call_id": "mock-confirm"}

            return {"type": "message", "content": "You're all set — anything else I can help with?"}

        # 2) Just got a tool RESULT -> decide what to say / call next, no new user input.
        if last_tool_name == "lookup_booking":
            if not last_tool_result.get("found"):
                return {"type": "message", "content": (
                    "I couldn't find a reservation with that code — could you double check "
                    "it, or give me the phone number on the booking instead?"
                )}
            return {"type": "message", "content": (
                "Got it, I've got your reservation pulled up. What kind of seat are you "
                "looking for — window, aisle, extra legroom?"
            )}

        if last_tool_name == "filter_seats":
            seats = last_tool_result["matches"]
            if not seats:
                return {"type": "message", "content": (
                    "I'm not finding an exact match right now — want me to widen the search?"
                )}
            lines = ", ".join(
                f"{s['seat_id']} ({s['position']}{', extra legroom' if s['extra_legroom'] else ''}, "
                f"${s['fee']:.0f})" for s in seats
            )
            return {"type": "message", "content": f"Here's what I've got: {lines}. Which one would you like?"}

        if last_tool_name == "hold_seat":
            if not last_tool_result.get("success"):
                return {"type": "message", "content": (
                    "That seat just got taken — want me to pull up a couple more options?"
                )}
            seat = last_tool_result["seat"]
            fee_line = f"There's a ${seat['fee']:.0f} fee for it." if seat["fee"] > 0 else "No extra charge for that one."
            return {"type": "message", "content": (
                f"Great, I've held seat {seat['seat_id']} for you. {fee_line} Should I confirm it?"
            )}

        if last_tool_name == "take_payment":
            seat = self._last_held_seat(messages)
            return {"type": "tool_call", "name": "confirm_seat_assignment",
                    "arguments": {"flight_id": self._last_flight_id(messages),
                                   "seat_id": seat["seat_id"], "session_id": "demo-session",
                                   "payment_token": last_tool_result["token"]},
                    "call_id": "mock-confirm2"}

        if last_tool_name == "confirm_seat_assignment":
            if not last_tool_result.get("success"):
                return {"type": "message", "content": (
                    "That hold expired before I could confirm it — let's grab another seat."
                )}
            return {"type": "message", "content": (
                f"You're all set — confirmed in seat {last_tool_result['seat_id']} for a "
                f"${last_tool_result['fee']:.0f} charge. Anything else I can help with?"
            )}

        return {"type": "message", "content": "Sorry, could you say that again?"}

    # ---- tiny heuristics standing in for real NLU/tool-planning ----

    @staticmethod
    def _last_user_text(messages: list[dict]) -> str:
        for m in reversed(messages):
            if m["role"] == "user":
                return m["content"]
        return ""

    @staticmethod
    def _affirmative(text: str) -> bool:
        t = text.lower()
        return any(w in t for w in ("yes", "yeah", "confirm", "go ahead", "sure", "sounds good"))

    @staticmethod
    def _last_tool_event(messages: list[dict]) -> tuple:
        """Returns (name, parsed_result) of the most recent tool message,
        or (None, None) if no tool has been called yet. This is what all
        state derivation is keyed off — using the *latest* event rather
        than a cumulative history lets retries (wrong code then right
        code, seat taken then a different seat) behave correctly."""
        for m in reversed(messages):
            if m["role"] == "tool":
                return m.get("name"), json.loads(m["content"])
        return None, None

    @staticmethod
    def _extract_phone_last4(text: str) -> Optional[str]:
        import re
        digits = re.sub(r"\D", "", text)
        return digits[-4:] if len(digits) >= 4 else None

    @staticmethod
    def _extract_code(text: str) -> str:
        import re
        m = re.search(r"\b[A-Z0-9]{5}\b", text.upper())
        return m.group(0) if m else text.strip().upper()

    @staticmethod
    def _extract_prefs(text: str) -> dict:
        t = text.lower()
        prefs: dict[str, Any] = {}
        if "aisle" in t:
            prefs["position"] = "aisle"
        elif "window" in t:
            prefs["position"] = "window"
        if "legroom" in t or "exit" in t:
            prefs["extra_legroom"] = True
        return prefs

    @staticmethod
    def _extract_seat_id(text: str) -> str:
        import re
        m = re.search(r"\b(\d{1,2}[A-F])\b", text.upper())
        return m.group(1) if m else text.strip().upper()

    @staticmethod
    def _last_flight_id(messages: list[dict]) -> str:
        for m in reversed(messages):
            if m["role"] == "tool":
                data = json.loads(m["content"])
                if "flight_id" in data:
                    return data["flight_id"]
                if "booking" in data and data["booking"]:
                    return data["booking"]["flight_id"]
        return "FL482"

    @staticmethod
    def _last_held_seat(messages: list[dict]) -> Optional[dict]:
        """Returns the seat from the most recent *successful* hold_seat
        result, or None if the last hold attempt failed (seat taken) —
        callers must handle the None case rather than assume a hold exists."""
        for m in reversed(messages):
            if m["role"] == "tool" and m.get("name") == "hold_seat":
                data = json.loads(m["content"])
                return data.get("seat")  # None if hold failed
        return None

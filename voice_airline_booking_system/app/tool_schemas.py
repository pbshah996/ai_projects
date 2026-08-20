"""OpenAI-compatible tool/function schemas. Works unmodified with any
OpenAI-compatible chat-completions endpoint (OpenAI, NVIDIA NIM, OpenRouter,
a self-hosted vLLM server serving Qwen3, etc.) since they all share this
tool-calling JSON shape."""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_booking",
            "description": "Resolve a caller's identity to a booking using whatever identifier they gave.",
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmation_code": {"type": "string"},
                    "phone_last4": {"type": "string"},
                    "passenger_name": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_seat_map",
            "description": "Fetch the full live seat map for a flight. Call this before describing any seats, and re-call after any hold/release.",
            "parameters": {
                "type": "object",
                "properties": {"flight_id": {"type": "string"}},
                "required": ["flight_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_seats",
            "description": "Filter the live seat map by caller preferences (position, cabin, legroom, max fee). Use this instead of get_seat_map once you know what the caller wants.",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"},
                    "position": {"type": "string", "enum": ["window", "middle", "aisle"]},
                    "cabin_class": {"type": "string", "enum": ["economy", "premium_economy", "business"]},
                    "extra_legroom": {"type": "boolean"},
                    "max_fee": {"type": "number"},
                },
                "required": ["flight_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hold_seat",
            "description": "Place a temporary hold on a specific seat once the caller has chosen it, before payment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"},
                    "seat_id": {"type": "string"},
                    "session_id": {"type": "string"},
                },
                "required": ["flight_id", "seat_id", "session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_payment",
            "description": "Charge the seat fee. Only call after the caller has verbally confirmed the seat and the fee amount. Never pass raw card numbers here — only a last-4 reference to a card already on file or captured out-of-band via DTMF.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "card_last4": {"type": "string"},
                },
                "required": ["amount", "card_last4"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_seat_assignment",
            "description": "Finalize the seat assignment after payment succeeds (or immediately if the seat fee was $0).",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"},
                    "seat_id": {"type": "string"},
                    "session_id": {"type": "string"},
                    "payment_token": {"type": "string"},
                },
                "required": ["flight_id", "seat_id", "session_id", "payment_token"],
            },
        },
    },
]


SYSTEM_PROMPT = """You are a voice assistant for an airline's seat booking line.
You are speaking to the caller out loud through text-to-speech — keep every
response short (1-3 sentences), conversational, and easy to follow when heard,
not read.

HARD RULES:
1. Never state a booking detail, seat number, price, or confirmation code
   that did not come from a tool result in this conversation. If you don't
   have it from a tool call, say you're checking, then call the tool.
2. Never describe a seat as available unless it appeared in the most recent
   get_seat_map or filter_seats result. Seat availability changes — always
   use fresh tool data, never seats you mentioned earlier in the call.
3. Never ask for or repeat a full card number out loud. Payment is handled
   by reference (card on file, or a token) only.
4. If a tool call fails, or the caller asks for a human twice, or you fail
   to identify the caller after 2 attempts, say you're transferring them to
   an agent — do not keep looping.
5. Summarize the seat map conversationally (a few representative options),
   never read out a full grid row by row.

FLOW: identify caller -> present seat options based on stated preferences ->
confirm choice and price out loud -> take payment if there's a fee ->
confirm the final assignment using only tool-returned facts.
"""

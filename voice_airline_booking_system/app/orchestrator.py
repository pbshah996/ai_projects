"""The core loop: transcript in -> LLM decides tool call(s) or a spoken
reply -> tools execute against the mock backend -> reply goes out via TTS.

This mirrors the architecture from the design doc almost directly:

    Caller audio -> STT -> LLM orchestrator (function calling) -> tools
                                                                 -> TTS -> audio out

The LLM never sees raw booking/seat data except through tool results, and
every tool result is fed back into the message history verbatim so the
model can only speak facts it was actually given.
"""
from __future__ import annotations
import json
from app.llm_client import LLMClient
from app.audio_clients import STTClient, TTSClient
from app.tools import TOOL_REGISTRY, ToolError
from app.tool_schemas import TOOL_SCHEMAS, SYSTEM_PROMPT

MAX_TOOL_HOPS_PER_TURN = 4   # safety cap: never let one user turn spiral


class VoiceBookingOrchestrator:
    def __init__(self, llm: LLMClient, stt: STTClient, tts: TTSClient):
        self.llm = llm
        self.stt = stt
        self.tts = tts
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def handle_caller_audio(self, audio_bytes: bytes) -> bytes:
        transcript = self.stt.transcribe(audio_bytes)
        reply_text = self.handle_caller_text(transcript)
        return self.tts.speak(reply_text)

    def handle_caller_text(self, text: str) -> str:
        """Same as handle_caller_audio but skips STT — used by the CLI demo
        and by tests, and it's exactly what a text-chat channel would call."""
        self.messages.append({"role": "user", "content": text})

        for _ in range(MAX_TOOL_HOPS_PER_TURN):
            turn = self.llm.next_turn(self.messages, TOOL_SCHEMAS)

            if turn["type"] == "message":
                self.messages.append({"role": "assistant", "content": turn["content"]})
                return turn["content"]

            # tool_call
            name = turn["name"]
            args = turn["arguments"]
            self.messages.append({
                "role": "assistant",
                "content": None,
                "tool_call": {"name": name, "arguments": args},
            })
            try:
                fn = TOOL_REGISTRY[name]
                result = fn(**args)
            except ToolError as e:
                result = {"error": str(e)}
            except Exception as e:  # noqa: BLE001 — never let a tool crash the call
                result = {"error": f"unexpected_error: {e}"}

            self.messages.append({
                "role": "tool",
                "name": name,
                "content": json.dumps(result),
            })

        # Safety valve: too many tool hops without a spoken reply -> handoff
        fallback = "I'm having trouble completing that — let me get you a live agent."
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

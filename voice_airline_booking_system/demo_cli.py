#!/usr/bin/env python3
"""Runnable text-mode demo of the full voice booking flow.

Works fully offline out of the box (MockLLMClient + text STT/TTS stand-ins).

To use a real LLM instead, set env vars and flip USE_REAL_LLM:
    export LLM_BASE_URL="https://integrate.api.nvidia.com/v1"
    export LLM_API_KEY="nvapi-..."
    export LLM_MODEL="qwen/qwen3-235b-a22b"
    python demo_cli.py --real-llm

Try it with:
    KT7D2
    aisle with extra legroom if not much more
    14C
    yes go ahead
    yes confirm the payment
"""
import argparse
from app.orchestrator import VoiceBookingOrchestrator
from app.llm_client import MockLLMClient, OpenAICompatibleClient
from app.audio_clients import TextSTT, TextTTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-llm", action="store_true",
                         help="Use OpenAICompatibleClient (needs LLM_BASE_URL/LLM_API_KEY env vars) instead of the offline mock.")
    args = parser.parse_args()

    llm = OpenAICompatibleClient() if args.real_llm else MockLLMClient()
    orchestrator = VoiceBookingOrchestrator(llm=llm, stt=TextSTT(), tts=TextTTS())

    print("=" * 60)
    print(" Voice Airline Seat Booking — text-mode demo")
    print(" (type like you're speaking; Ctrl+C to hang up)")
    print("=" * 60)
    orchestrator.tts.speak(
        "Thanks for calling. Can I get your confirmation code or the "
        "phone number on your reservation?"
    )

    try:
        while True:
            caller_text = input("You: ").strip()
            if not caller_text:
                continue
            reply = orchestrator.handle_caller_text(caller_text)
            orchestrator.tts.speak(reply)
    except (KeyboardInterrupt, EOFError):
        print("\n[call ended]")


if __name__ == "__main__":
    main()

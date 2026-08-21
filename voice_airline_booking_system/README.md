# Voice Airline Seat Booking — Working Prototype

A runnable prototype of the voice-based seat booking flow: identity/booking
lookup → seat map → preferences (aisle/window/extra legroom) → payment →
confirmation. Runs fully offline out of the box with a mock LLM and text
STT/TTS stand-ins, with clean seams to swap in real Whisper, Kokoro, and
Qwen3 (or any OpenAI-compatible model) when you're ready.

## Quick start

```bash
pip install -r requirements.txt
python demo_cli.py
```

Try this scripted call:
```
KT7D2
aisle with extra legroom
11C
yes go ahead
```

Run the tests:
```bash
pytest tests/ -v
```

## Project layout

```
app/
  models.py         Pydantic schemas (Booking, Flight, Seat, DialogueState)
  mock_data.py       In-memory PNR + seat inventory (seeded, deterministic)
  tools.py           The functions the LLM is allowed to call — the ONLY
                      source of truth for anything spoken to the caller
  tool_schemas.py     OpenAI-compatible tool JSON schemas + system prompt
  llm_client.py       LLMClient interface: MockLLMClient (offline, deterministic)
                       + OpenAICompatibleClient (real, for NIM/OpenRouter/vLLM)
  audio_clients.py     STTClient/TTSClient interfaces: TextSTT/TextTTS (demo)
                       + WhisperSTT/KokoroTTS (real, commented dependencies)
  orchestrator.py      The core loop: transcript -> LLM tool calls -> tools
                       -> spoken reply
demo_cli.py            Runnable text-mode call simulator
tests/test_tools.py    Unit tests for the tools layer + a full-conversation
                       smoke test through the orchestrator
```

## How it maps to the original design

```
Caller audio
   │
   ▼
STT  (TextSTT for demo → WhisperSTT for real, large-v3-turbo)
   │
   ▼
LLM Orchestrator (MockLLMClient for demo → OpenAICompatibleClient + Qwen3 for real)
   │  function calls only — never invents an identifier, seat, or price
   ├──► lookup_booking()
   ├──► filter_seats() / get_seat_map()
   ├──► hold_seat()
   ├──► take_payment()          (tokenized — no raw card data ever reaches the LLM)
   └──► confirm_seat_assignment()
   │
   ▼
TTS  (TextTTS for demo → KokoroTTS for real)
   │
   ▼
Audio out
```

The one rule that matters most and is enforced structurally, not just by
prompting: **the LLM never states a seat, price, or confirmation code that
didn't come back from a tool call in this conversation.** Every tool result
is appended to the message history verbatim; the orchestrator never lets
the LLM "fill in" a gap.

## Going from mock to real

1. **STT** — `pip install faster-whisper`, then swap `TextSTT()` for
   `WhisperSTT()` in `demo_cli.py`. Model runs at `large-v3-turbo` by default
   (see the design doc — it's Whisper's fastest current checkpoint, not a
   nonexistent "v4").
2. **TTS** — `pip install kokoro-onnx soundfile`, download the Kokoro
   `.onnx` + voices files, swap `TextTTS()` for `KokoroTTS()`.
3. **LLM** — set env vars and pass `--real-llm` to `demo_cli.py`:
   ```bash
   export LLM_BASE_URL="https://integrate.api.nvidia.com/v1"   # or OpenRouter, or your vLLM server
   export LLM_API_KEY="nvapi-..."
   export LLM_MODEL="qwen/qwen3-235b-a22b"
   python demo_cli.py --real-llm
   ```
   `OpenAICompatibleClient` speaks the standard chat-completions + tools
   JSON shape, so this works unmodified against NVIDIA NIM, OpenRouter, a
   self-hosted vLLM endpoint, or OpenAI itself — just change the base URL,
   key, and model string.
4. **Telephony** — none of this includes a SIP/PSTN or WebRTC layer yet;
   `orchestrator.handle_caller_audio(audio_bytes)` is the entry point a
   telephony integration (Telnyx, Twilio, etc.) would call per audio chunk.

## Known limitations of the mock LLM

`MockLLMClient` is a small deterministic state machine, not real NLU — it
uses regex to pull seat IDs/codes out of text and only understands a
narrow set of phrasings ("aisle", "window", "legroom", "yes"/"confirm").
It's there so the *pipeline* (tools, orchestrator, state handling, retries)
is fully testable without any API key. Swap in the real LLM client to get
actual language understanding — the tool schemas and system prompt are
already written for it.

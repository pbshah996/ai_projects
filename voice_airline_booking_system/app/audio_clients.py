"""STT/TTS layer, kept behind small interfaces so the orchestrator never
knows whether it's talking to real audio models or a text-mode stand-in.

Swap TextSTT/TextTTS for WhisperSTT/KokoroTTS once you're ready to wire up
real audio — the orchestrator and demo_cli code don't change.
"""
from __future__ import annotations
from abc import ABC, abstractmethod


class STTClient(ABC):
    @abstractmethod
    def transcribe(self, audio_bytes: bytes) -> str:
        raise NotImplementedError


class TTSClient(ABC):
    @abstractmethod
    def speak(self, text: str) -> bytes:
        """Return audio bytes (e.g. WAV) for the given text."""
        raise NotImplementedError


class TextSTT(STTClient):
    """Demo stand-in: 'transcription' is just passthrough text, so the CLI
    demo can simulate a phone call by typing instead of speaking."""
    def transcribe(self, audio_bytes: bytes) -> str:
        return audio_bytes.decode("utf-8")


class TextTTS(TTSClient):
    """Demo stand-in: 'speaking' just prints to the console instead of
    synthesizing audio."""
    def speak(self, text: str) -> bytes:
        print(f"\n\U0001F3A7 Agent: {text}\n")
        return text.encode("utf-8")


class WhisperSTT(STTClient):
    """Real implementation using faster-whisper (Whisper large-v3-turbo).
    Not wired up by default since it needs model weights + a GPU/CPU
    inference environment this sandbox doesn't have — install and
    uncomment to use.

        pip install faster-whisper

    Usage:
        from faster_whisper import WhisperModel
        model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
        segments, _ = model.transcribe(audio_path)
        text = " ".join(seg.text for seg in segments)
    """
    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cpu"):
        try:
            from faster_whisper import WhisperModel  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "faster-whisper not installed. Run: pip install faster-whisper"
            ) from e
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device=device)

    def transcribe(self, audio_bytes: bytes) -> str:
        import io
        segments, _ = self.model.transcribe(io.BytesIO(audio_bytes))
        return " ".join(seg.text for seg in segments).strip()


class KokoroTTS(TTSClient):
    """Real implementation using kokoro-onnx. Not wired up by default for
    the same reason as WhisperSTT — install and uncomment to use.

        pip install kokoro-onnx

    Usage:
        from kokoro_onnx import Kokoro
        kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
        samples, sample_rate = kokoro.create(text, voice="af_sarah")
    """
    def __init__(self, model_path: str = "kokoro-v1.0.onnx",
                 voices_path: str = "voices-v1.0.bin", voice: str = "af_sarah"):
        try:
            from kokoro_onnx import Kokoro  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "kokoro-onnx not installed. Run: pip install kokoro-onnx"
            ) from e
        from kokoro_onnx import Kokoro
        self.kokoro = Kokoro(model_path, voices_path)
        self.voice = voice

    def speak(self, text: str) -> bytes:
        import io
        import soundfile as sf
        samples, sample_rate = self.kokoro.create(text, voice=self.voice)
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        return buf.getvalue()

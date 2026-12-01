"""Thin wrapper around LFM3-Omni-2B for text and voice, shared by test_lfm3.py and app.py.

Loads the local checkpoint in models\\LFM3-Omni-2B with its bundled code (trust_remote_code, audited
2026-11-26: imports only torch/torchvision/transformers/numpy/triton, no network or process calls).
Runs fully offline.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

# never reach the network: everything is local
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "models" / "LFM3-Omni-2B"
IN_RATE = 16_000   # the model hears 16 kHz mono
OUT_RATE = 24_000  # the codec speaks 24 kHz mono

SPEECH_SETTINGS = dict(audio_temperature=0.4, audio_repetition_penalty=1.2)


@dataclass
class Reply:
    text: str
    audio: np.ndarray | None = None          # float32, OUT_RATE, mono
    seconds: float = 0.0                     # wall time of generate + decode
    new_tokens: int = 0
    timings: dict = field(default_factory=dict)

    @property
    def audio_seconds(self) -> float:
        return 0.0 if self.audio is None else len(self.audio) / OUT_RATE


def to_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    """Mono float32 at 16 kHz."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != IN_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=rate, target_sr=IN_RATE)
    return audio.astype(np.float32)


class Lfm3:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        import torch
        self.torch = torch
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = self.processor = self.codec = None
        self.load_seconds = 0.0

    def load(self) -> "Lfm3":
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        t0 = time.perf_counter()
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_dir, dtype=self.dtype, device_map=self.device, trust_remote_code=True
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
        self.codec = self.processor.audio_tokenizer.to(device=self.device).eval()
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - t0
        return self

    def vram_gb(self) -> float:
        if self.device != "cuda":
            return 0.0
        return self.torch.cuda.memory_allocated() / 1e9

    # ---- core -----------------------------------------------------------------------------------
    def generate(self, conversation: list[dict], mode: str = "text", max_new_tokens: int = 1024,
                 tools: list | None = None, **gen_kwargs) -> Reply:
        """mode: "text", "audio" (speech only) or "interleaved" (text and speech)."""
        torch = self.torch
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            conversation, tools=tools, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        t1 = time.perf_counter()
        kwargs = dict(max_new_tokens=max_new_tokens, generation_mode=mode)
        if mode != "text":
            kwargs.update(SPEECH_SETTINGS)
        kwargs.update(gen_kwargs)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
            start = inputs["input_ids"].shape[1]
            end = int(out.sequence_lengths[0])
            text = self.processor.decode(out.sequences[0, start:end], skip_special_tokens=True).strip()
            audio = None
            n_frames = 0 if out.audio_lengths is None else int(out.audio_lengths[0])
            t2 = time.perf_counter()
            if n_frames > 0:
                wave = self.codec.decode(out.audio_codes[:1, :, :n_frames]).audio_values[0]
                audio = wave.squeeze(0).float().cpu().numpy().astype(np.float32)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        return Reply(text=text, audio=audio, seconds=t3 - t0, new_tokens=end - start,
                     timings=dict(prep=t1 - t0, generate=t2 - t1, codec=t3 - t2, audio_frames=n_frames))

    # ---- helpers --------------------------------------------------------------------------------
    @staticmethod
    def audio_part(audio16k: np.ndarray) -> dict:
        return {"type": "audio", "audio": np.asarray(audio16k, dtype=np.float32)}

    def chat_text(self, history: list[dict], system: str | None = None, **kw) -> Reply:
        conv = ([{"role": "system", "content": system}] if system else []) + history
        return self.generate(conv, mode="text", **kw)

    def tts(self, text: str, voice: str = "British English using a female voice", **kw) -> Reply:
        conv = [{"role": "system", "content": f"Perform TTS in {voice}."},
                {"role": "user", "content": text}]
        return self.generate(conv, mode="audio", max_new_tokens=kw.pop("max_new_tokens", 1024), **kw)

    def asr(self, audio16k: np.ndarray, language: str = "English", **kw) -> Reply:
        conv = [{"role": "system", "content": f"Perform ASR in {language}."},
                {"role": "user", "content": [self.audio_part(audio16k)]}]
        return self.generate(conv, mode="text", **kw)

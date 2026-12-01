"""Step 2 check: load LFM3-Omni-2B on the GPU and test text and voice both ways.

Run:  lfm3\\.venv\\Scripts\\python.exe lfm3\\test_lfm3.py [--play]
Writes logs\\lfm3_test.json and the WAV files it made into lfm3\\logs\\.

Voice in is tested without a microphone: the model's own speech (TTS) is resampled to 16 kHz and fed back
as the user's audio, and the transcript is compared word for word with the text it was asked to say.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from lfm3_core import IN_RATE, OUT_RATE, Lfm3, to_16k

LOGS = Path(__file__).resolve().parent / "logs"
results: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": {}}


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("-", " ")).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def record(name: str, ok: bool, **info):
    results["tests"][name] = {"pass": bool(ok), **info}
    flag = "PASS" if ok else "FAIL"
    detail = "  ".join(f"{k}={v}" for k, v in info.items() if not isinstance(v, (list, dict)))
    print(f"[{flag}] {name}: {detail}", flush=True)


def play(audio: np.ndarray, rate: int):
    import sounddevice as sd
    sd.play(audio, rate)
    sd.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="play the speech through the default speakers")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)

    import torch
    results["env"] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    import transformers
    results["env"]["transformers"] = transformers.__version__
    print("env:", results["env"], flush=True)

    # 1. load ---------------------------------------------------------------------------------------
    lm = Lfm3().load()
    record("load", lm.device == "cuda", seconds=round(lm.load_seconds, 1), vram_gb=round(lm.vram_gb(), 2),
           device=lm.device)

    # 2. text chat, two turns ------------------------------------------------------------------------
    hist = [{"role": "user", "content": "Name a famous bridge in San Francisco."}]
    r1 = lm.chat_text(hist, system="Respond with text.", max_new_tokens=64)
    hist += [{"role": "assistant", "content": r1.text}, {"role": "user", "content": "What year did it open?"}]
    r2 = lm.chat_text(hist, system="Respond with text.", max_new_tokens=64)
    record("text_chat", "golden gate" in r1.text.lower() and "1937" in r2.text,
           reply1=r1.text, reply2=r2.text, seconds=round(r1.seconds + r2.seconds, 2),
           tok_per_s=round((r1.new_tokens + r2.new_tokens) / (r1.seconds + r2.seconds), 1))

    # 3. voice out: TTS -------------------------------------------------------------------------------
    sentences = ["The quick brown fox jumps over the lazy dog.",
                 "Draw a circle on the board, then draw a square next to it."]
    tts_audio = []
    for i, s in enumerate(sentences):
        r = lm.tts(s)
        ok = r.audio is not None and r.audio_seconds > 1.0 and np.isfinite(r.audio).all()
        path = LOGS / f"tts_{i}.wav"
        if r.audio is not None:
            sf.write(path, r.audio, OUT_RATE)
        record(f"tts_{i}", ok, text=s, audio_s=round(r.audio_seconds, 2), gen_s=round(r.seconds, 2),
               realtime_x=round(r.audio_seconds / r.seconds, 2) if r.seconds else None,
               peak=round(float(np.abs(r.audio).max()), 3) if r.audio is not None else None, file=str(path))
        tts_audio.append(r.audio)
        if args.play and r.audio is not None:
            play(r.audio, OUT_RATE)

    # 4. voice in: ASR on the model's own speech -------------------------------------------------------
    for i, (s, a) in enumerate(zip(sentences, tts_audio)):
        if a is None:
            record(f"asr_{i}", False, reason="no TTS audio")
            continue
        r = lm.asr(to_16k(a, OUT_RATE))
        e = wer(s, r.text)
        record(f"asr_{i}", e <= 0.15, said=s, heard=r.text, wer=round(e, 3), seconds=round(r.seconds, 2))

    # 4b. same, but loading the WAV by path (the processor's own audio loader) --------------------------
    try:
        conv = [{"role": "system", "content": "Perform ASR in English."},
                {"role": "user", "content": [{"type": "audio", "audio": str(LOGS / "tts_0.wav")}]}]
        r = lm.generate(conv, mode="text", max_new_tokens=128)
        e = wer(sentences[0], r.text)
        record("asr_from_file_path", e <= 0.15, heard=r.text, wer=round(e, 3))
    except Exception as exc:  # informational: the app passes arrays, not paths
        record("asr_from_file_path", False, error=f"{type(exc).__name__}: {exc}"[:300])

    # 5. spoken question -> text answer ------------------------------------------------------------------
    q = lm.tts("What is the capital city of Australia?")
    q16 = to_16k(q.audio, OUT_RATE)
    sf.write(LOGS / "question.wav", q.audio, OUT_RATE)
    r = lm.generate([{"role": "user", "content": [lm.audio_part(q16)]}], mode="text", max_new_tokens=128)
    record("voice_in_text_out", "canberra" in r.text.lower(), answer=r.text, seconds=round(r.seconds, 2))

    # 6. spoken question -> spoken + text answer (voice chat) --------------------------------------------
    r = lm.generate([{"role": "system", "content": "Respond with interleaved text and audio."},
                     {"role": "user", "content": [lm.audio_part(q16)]}], mode="interleaved", max_new_tokens=1024)
    info = dict(text=r.text, audio_s=round(r.audio_seconds, 2), seconds=round(r.seconds, 2))
    ok = r.audio is not None and "canberra" in r.text.lower()
    if r.audio is not None:
        sf.write(LOGS / "reply.wav", r.audio, OUT_RATE)
        back = lm.asr(to_16k(r.audio, OUT_RATE))
        info.update(reply_heard=back.text, text_vs_speech_wer=round(wer(r.text, back.text), 3))
        ok = ok and "canberra" in back.text.lower()
        if args.play:
            play(r.audio, OUT_RATE)
    record("voice_in_voice_out", ok, **info)

    # 7. spoken request -> tool call (preview of step 4) ----------------------------------------------------
    tools = [{"type": "function", "function": {
        "name": "draw_shape", "description": "Draw a shape with the pen on the board.",
        "parameters": {"type": "object", "properties": {
            "shape": {"type": "string", "enum": ["circle", "square"], "description": "Which shape to draw."},
            "size_cm": {"type": "number", "description": "Radius or side length in centimetres."}},
            "required": ["shape"]}}}]
    ask = lm.tts("Please draw a circle with a radius of three centimetres.")
    r = lm.generate([{"role": "user", "content": [lm.audio_part(to_16k(ask.audio, OUT_RATE))]}],
                    mode="text", max_new_tokens=256, tools=tools)
    raw = r.text
    m = re.search(r"<function=([^>\n]+)>(.*?)</function>", raw, re.S)
    record("spoken_tool_call", bool(m) and m.group(1).strip() == "draw_shape" and "circle" in m.group(2),
           output=raw[:300], seconds=round(r.seconds, 2))

    out = LOGS / "lfm3_test.json"
    results["all_pass"] = all(t["pass"] for k, t in results["tests"].items() if k != "asr_from_file_path")
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nall core tests pass: {results['all_pass']}   peak VRAM {results['peak_vram_gb']} GB   -> {out}")
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

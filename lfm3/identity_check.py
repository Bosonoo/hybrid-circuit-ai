"""HANDOFF build step 2, the identity check: with every new part attached and switched off, LFM3 is unchanged.

    .venv\\Scripts\\python.exe identity_check.py              # the full set (about 25 minutes)
    .venv\\Scripts\\python.exe identity_check.py --limit 12   # a quick probe on the first items of each kind
    add --deterministic to switch on PyTorch's deterministic algorithms

Pass mark (HANDOFF, proposed): with every new gate at zero, logits match exactly on the step 2 tests plus 200 fixed
prompts across text, voice and images. Three passes over the same fixed inputs:
  A  stock LFM3            B  attach.py's parts installed, all switched off            C  stock again
A vs C says whether stock LFM3 repeats itself exactly on this GPU (the floor of the check); A vs B is the identity.
Compared per prompt: every position's logits (exact equality, via a hash of the bits with -0 folded into +0), the
generated tokens, and the speech codes (fixed seed). Controls: opening each part must change what it should, so the
check is shown to be able to fail. The base weights are hashed in memory before and after.
Fixed inputs are made once into identity\\ (prompts.json, voice\\*.wav, images\\*.png) and reused by every run.
Results: logs\\identity_check.json. The switched-off parts: parts\\step2_zero_parts.safetensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SET_DIR = HERE / "identity"
LOGS = HERE / "logs"
PARTS = HERE / "parts"

TOPICS = ["photosynthesis", "the water cycle", "black holes", "the French Revolution", "how a transistor works",
          "compound interest", "the immune system", "plate tectonics", "machine learning", "the Great Barrier Reef",
          "Ohm's law", "the printing press", "vaccines", "the Moon's phases", "recycling", "jazz music",
          "the Roman Empire", "electric cars", "honeybees", "the internet"]
FORMS = ["Explain {} in one sentence.", "Give two facts about {}.", "What is a common misconception about {}?",
         "Write a short poem about {}.", "Why does {} matter?"]
OTHER_LANGUAGES = ["Quelle est la capitale de l'Australie ?", "Erkläre kurz, was ein Regenbogen ist.",
                   "¿Cuántos días tiene una semana?", "日本の首都はどこですか？", "Qual è il colore del cielo?",
                   "Что такое вода?", "Jaki jest największy ocean?", "Translate 'good morning' into Spanish.",
                   "Translate 'thank you very much' into German.", "Write one sentence in French about cats."]
ASR_SENTENCES = ["The quick brown fox jumps over the lazy dog.", "Please put the kettle on before the guests arrive.",
                 "The train to the city leaves at half past seven.", "Our dog likes to sleep in the sun.",
                 "Turn left at the second set of traffic lights.", "The soup needs a little more salt.",
                 "We planted three apple trees last spring.", "The meeting has been moved to Thursday afternoon.",
                 "Rain is expected across the south tonight.", "She played the piano for almost an hour."]
VOICES = ["British English using a female voice", "American English using a male voice",
          "British English using a male voice", "American English using a female voice"]


# ---------------------------------------------------------------- the fixed set

def build_set(lm):
    """Makes identity\\prompts.json and the voice and image files once; later runs reuse them unchanged."""
    import numpy as np  # noqa: F401
    import soundfile as sf
    from PIL import Image, ImageDraw, ImageFont
    from test_board_tools import SETS

    from lfm3_core import OUT_RATE
    (SET_DIR / "voice").mkdir(parents=True, exist_ok=True)
    (SET_DIR / "images").mkdir(parents=True, exist_ok=True)
    items = []

    def add(kind, conv, mode="text", max_new=24, tools=False, **gen):
        items.append(dict(id=f"{kind}_{sum(1 for i in items if i['kind'] == kind):03d}", kind=kind, conv=conv,
                          mode=mode, max_new=max_new, tools=tools, gen=gen))

    def speak(name, text, voice):
        path = SET_DIR / "voice" / f"{name}.wav"
        if not path.exists():
            torch_seed(7)
            sf.write(path, lm.tts(text, voice=voice).audio, OUT_RATE)
        return f"identity/voice/{name}.wav"

    # step 2 tests (test_lfm3.py), first
    add("step2", [{"role": "system", "content": "Respond with text."},
                  {"role": "user", "content": "Name a famous bridge in San Francisco."}], max_new=64)
    add("step2", [{"role": "system", "content": "Respond with text."},
                  {"role": "user", "content": "Name a famous bridge in San Francisco."},
                  {"role": "assistant", "content": "The Golden Gate Bridge is a famous bridge in San Francisco."},
                  {"role": "user", "content": "What year did it open?"}], max_new=64)
    for i, s in enumerate(["The quick brown fox jumps over the lazy dog.",
                           "Draw a circle on the board, then draw a square next to it."]):
        add("step2", [{"role": "system", "content": "Perform ASR in English."},
                      {"role": "user", "content": [{"type": "audio", "audio": speak(f"step2_said_{i}", s, VOICES[0])}]}],
            max_new=64)
    q = speak("step2_question", "What is the capital city of Australia?", VOICES[0])
    add("step2", [{"role": "user", "content": [{"type": "audio", "audio": q}]}], max_new=64)
    add("step2", [{"role": "system", "content": "Respond with interleaved text and audio."},
                  {"role": "user", "content": [{"type": "audio", "audio": q}]}], mode="interleaved", max_new=160,
        seed=1234)
    add("step2", [{"role": "system", "content": "Perform TTS in British English using a female voice."},
                  {"role": "user", "content": "The quick brown fox jumps over the lazy dog"}], mode="audio",
        max_new=96, seed=1234)
    add("step2", [{"role": "user", "content": [{"type": "audio", "audio": speak(
        "step2_tool", "Please draw a circle with a radius of three centimetres.", VOICES[1])}]}], max_new=96,
        tools=True)

    # 200 fixed prompts
    for t in TOPICS:
        for f in FORMS:
            add("text", [{"role": "user", "content": f.format(t)}])
    for p in OTHER_LANGUAGES:
        add("text", [{"role": "user", "content": p}])
    for said, _ in SETS["dev"] + SETS["test"]:
        add("tools", [{"role": "user", "content": said}], max_new=96, tools=True)
    for i, t in enumerate(TOPICS):
        a = speak(f"question_{i:02d}", FORMS[0].format(t), VOICES[i % 4])
        add("voice", [{"role": "user", "content": [{"type": "audio", "audio": a}]}])
    for i, s in enumerate(ASR_SENTENCES):
        a = speak(f"asr_{i:02d}", s, VOICES[(i + 1) % 4])
        add("voice", [{"role": "system", "content": "Perform ASR in English."},
                      {"role": "user", "content": [{"type": "audio", "audio": a}]}], max_new=48)
    for i, (said, _) in enumerate(SETS["test"]):
        a = speak(f"board_{i:02d}", said, VOICES[(i + 2) % 4])
        add("voice", [{"role": "user", "content": [{"type": "audio", "audio": a}]}], max_new=96, tools=True)

    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 56)
    colours = {"red": (220, 40, 40), "blue": (40, 80, 220), "green": (40, 160, 70), "orange": (240, 140, 20),
               "purple": (130, 60, 180)}
    shapes = [(s, c) for s in ("circle", "square") for c in colours]
    for i, (shape, c) in enumerate(shapes):
        img = Image.new("RGB", (256, 256), "white")
        d = ImageDraw.Draw(img)
        box = (48, 48, 208, 208)
        (d.ellipse if shape == "circle" else d.rectangle)(box, fill=colours[c])
        img.save(SET_DIR / "images" / f"shape_{i:02d}.png")
        add("image", [{"role": "user", "content": [{"type": "image", "image": f"identity/images/shape_{i:02d}.png"},
                                                   {"type": "text", "text": "What shape is this, and what colour?"}]}])
    for i, word in enumerate(["CAT", "RIVER", "42", "HELLO", "BOARD", "LINE 1", "7 + 5", "BLUE", "STOP", "LFM3"]):
        img = Image.new("RGB", (256, 256), "white")
        ImageDraw.Draw(img).text((128, 128), word, fill="black", font=font, anchor="mm")
        img.save(SET_DIR / "images" / f"word_{i:02d}.png")
        add("image", [{"role": "user", "content": [{"type": "image", "image": f"identity/images/word_{i:02d}.png"},
                                                   {"type": "text", "text": "What is written in this image?"}]}])
    for i in range(10):
        n = 1 + i % 6
        img = Image.new("RGB", (256, 256), "white")
        d = ImageDraw.Draw(img)
        for k in range(n):
            x, y = 40 + (k % 3) * 80, 70 + (k // 3) * 100 + (i % 2) * 10
            d.ellipse((x, y, x + 40, y + 40), fill=(20, 20, 20))
        img.save(SET_DIR / "images" / f"dots_{i:02d}.png")
        add("image", [{"role": "user", "content": [{"type": "image", "image": f"identity/images/dots_{i:02d}.png"},
                                                   {"type": "text", "text": "How many dots are there?"}]}])
    (SET_DIR / "prompts.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    return items


def torch_seed(s):
    import torch
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- running one item

def materialize(conv):
    """File paths -> arrays (audio, 16 kHz) and absolute paths (images)."""
    import soundfile as sf

    from lfm3_core import to_16k
    out = []
    for m in conv:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for p in c:
                if p["type"] == "audio":
                    a, rate = sf.read(HERE / p["audio"], dtype="float32")
                    parts.append({"type": "audio", "audio": to_16k(a, rate)})
                elif p["type"] == "image":
                    parts.append({"type": "image", "image": str(HERE / p["image"])})
                else:
                    parts.append(p)
            m = {**m, "content": parts}
        out.append(m)
    return out


def bits_hash(t):
    import torch
    t = t.detach()
    t = t + torch.zeros((), dtype=t.dtype, device=t.device)          # fold -0 into +0 (equal values, same bits)
    view = t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)
    return hashlib.sha256(view.cpu().numpy().tobytes()).hexdigest()[:24]


def run_item(lm, item, tools):
    import torch
    conv = materialize(item["conv"])
    inputs = lm.processor.apply_chat_template(conv, tools=tools if item["tools"] else None, add_generation_prompt=True,
                                              tokenize=True, return_dict=True, return_tensors="pt").to(lm.device)
    with torch.no_grad():
        logits = lm.model(**inputs).logits
        rec = dict(tokens_in=int(inputs["input_ids"].shape[1]), logits_hash=bits_hash(logits),
                   last=logits[0, -1].float().cpu())
        del logits
        torch_seed(item["gen"].get("seed", 1234))
        kw = dict(max_new_tokens=item["max_new"], generation_mode=item["mode"])
        if item["mode"] != "text":
            kw.update(audio_temperature=0.4, audio_repetition_penalty=1.2)
        g = lm.model.generate(**inputs, **kw)
        start, end = inputs["input_ids"].shape[1], int(g.sequence_lengths[0])
        rec["out_tokens"] = g.sequences[0, start:end].tolist()
        n = 0 if g.audio_lengths is None else int(g.audio_lengths[0])
        rec["codes_hash"] = bits_hash(g.audio_codes[:1, :, :n].to(torch.int32)) if n else None
        rec["text"] = lm.processor.decode(g.sequences[0, start:end], skip_special_tokens=True).strip()[:120]
    return rec


def run_pass(lm, items, tools, label):
    t0 = time.perf_counter()
    out = {}
    for k, item in enumerate(items):
        out[item["id"]] = run_item(lm, item, tools)
        if (k + 1) % 25 == 0 or k + 1 == len(items):
            print(f"  {label}: {k + 1}/{len(items)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def base_hash(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda x: x[0]):
        h.update(name.encode())
        t = p.detach().contiguous()
        h.update(t.view(torch_int(t)).cpu().numpy().tobytes())
    return h.hexdigest()[:24]


def torch_int(t):
    import torch
    return {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]


def compare(a, b):
    same_logits = a["logits_hash"] == b["logits_hash"]
    row = dict(logits=same_logits, tokens=a["out_tokens"] == b["out_tokens"], codes=a["codes_hash"] == b["codes_hash"])
    if not same_logits:
        row["max_abs_diff_last"] = float((a["last"] - b["last"]).abs().max())
    return row


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N items of each kind")
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from attach import BODY_IDS, Attachments
    from board_agent import BoardClient
    from lfm3_core import MODEL_DIR, Lfm3
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    LOGS.mkdir(exist_ok=True)
    PARTS.mkdir(exist_ok=True)
    safetensors = MODEL_DIR / "model.safetensors"
    file_before = (safetensors.stat().st_size, safetensors.stat().st_mtime)

    lm = Lfm3().load()
    client = BoardClient(sim=True, open_page=False)
    tools = client.tools
    client.close()
    items = json.loads((SET_DIR / "prompts.json").read_text(encoding="utf-8")) if (SET_DIR / "prompts.json").exists() \
        else build_set(lm)
    if args.limit:
        items = [it for kind in dict.fromkeys(i["kind"] for i in items)
                 for it in [i for i in items if i["kind"] == kind][:args.limit]]
    kinds = {k: sum(1 for i in items if i["kind"] == k) for k in dict.fromkeys(i["kind"] for i in items)}
    print(f"items: {len(items)} {kinds}", flush=True)

    weights_before = base_hash(lm.model)
    run_pass(lm, items[:2], tools, "warm-up")
    A = run_pass(lm, items, tools, "A stock")
    parts = Attachments().install(lm.model)
    parts.save(PARTS / "step2_zero_parts.safetensors")
    B = run_pass(lm, items, tools, "B parts attached, switched off")
    stats_b = dict(parts.stats)
    parts.remove()
    C = run_pass(lm, items, tools, "C stock again")

    # controls: each part, opened, must change what it should
    ctrl_items = [i for i in items if i["kind"] == "text"][:5]
    parts.install(lm.model)
    with torch.no_grad():
        parts.branch.alpha.fill_(0.01)
    opened = run_pass(lm, ctrl_items, tools, "control: side-branch gate at 0.01")
    branch_changes = sum(opened[i["id"]]["logits_hash"] != A[i["id"]]["logits_hash"] for i in ctrl_items)
    with torch.no_grad():
        parts.branch.alpha.zero_()
        torch.nn.init.normal_(parts.motor.out.weight, std=0.02)
    parts.stats["motor_max_abs"] = 0.0
    run_pass(lm, ctrl_items[:1], tools, "control: motor head opened")
    motor_opened = parts.stats["motor_max_abs"]
    with torch.no_grad():
        torch.nn.init.zeros_(parts.motor.out.weight)
        ids = lm.processor.apply_chat_template(ctrl_items[0]["conv"], add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")["input_ids"].to(lm.device)
        with_body = torch.cat([ids[:, :-3], torch.tensor([[BODY_IDS[0]]], device=lm.device), ids[:, -3:]], 1)
        g = torch.Generator(device=lm.device).manual_seed(5)
        parts.body_features = torch.randn(1, 32, device=lm.device, generator=g)
        plain = lm.model(input_ids=with_body).logits[0, -1].float()            # same input, two body features
        parts.body_features = torch.randn(1, 32, device=lm.device, generator=g)
        body = lm.model(input_ids=with_body).logits[0, -1].float()
    body_seen = parts.stats["body_ids_seen"]
    parts.remove()
    weights_after = base_hash(lm.model)
    file_after = (safetensors.stat().st_size, safetensors.stat().st_mtime)

    rows, ab, ac = [], [], []
    for it in items:
        r_ab, r_ac = compare(A[it["id"]], B[it["id"]]), compare(A[it["id"]], C[it["id"]])
        ab.append(r_ab)
        ac.append(r_ac)
        rows.append(dict(id=it["id"], kind=it["kind"], tokens_in=A[it["id"]]["tokens_in"], stock_vs_parts=r_ab,
                         stock_vs_stock=r_ac, answer=A[it["id"]]["text"]))
    count = lambda rs, k: sum(1 for r in rs if r[k])  # noqa: E731
    by_kind = {k: dict(n=n, logits_identical=sum(1 for r in rows if r["kind"] == k and r["stock_vs_parts"]["logits"]),
                       tokens_identical=sum(1 for r in rows if r["kind"] == k and r["stock_vs_parts"]["tokens"]))
               for k, n in kinds.items()}
    rep = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"), deterministic=args.deterministic, limit=args.limit, items=len(items),
        kinds=kinds, env=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
        stock_repeatable=dict(logits=count(ac, "logits"), tokens=count(ac, "tokens"), codes=count(ac, "codes"),
                              of=len(items)),
        identity=dict(logits=count(ab, "logits"), tokens=count(ab, "tokens"), codes=count(ab, "codes"),
                      of=len(items), by_kind=by_kind),
        parts_switched_off=dict(branch_calls=stats_b["branch_calls"], motor_calls=stats_b["motor_calls"],
                                motor_max_abs_output=stats_b["motor_max_abs"], body_ids_seen=stats_b["body_ids_seen"],
                                file="parts/step2_zero_parts.safetensors"),
        controls=dict(branch_gate_0_01_changed_logits=f"{branch_changes}/{len(ctrl_items)}",
                      motor_head_opened_max_abs_output=round(motor_opened, 6),
                      body_token_inserted_seen=body_seen,
                      body_token_changed_logits=bool(not torch.equal(plain, body))),
        base_weights=dict(hash_before=weights_before, hash_after=weights_after, unchanged=weights_before == weights_after,
                          file_unchanged=file_before == file_after),
        rows=rows)
    rep["passed"] = bool(rep["identity"]["logits"] == len(items) and rep["identity"]["tokens"] == len(items)
                         and rep["identity"]["codes"] == len(items) and rep["base_weights"]["unchanged"]
                         and rep["base_weights"]["file_unchanged"] and stats_b["motor_max_abs"] == 0.0
                         and branch_changes == len(ctrl_items) and motor_opened > 0 and body_seen > 0)
    name = "identity_check" + (f"_probe{args.limit}" if args.limit else "") + ("_det" if args.deterministic else "")
    path = LOGS / f"{name}.json"
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1, ensure_ascii=False))
    print(f"-> {path}\nPASSED: {rep['passed']}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

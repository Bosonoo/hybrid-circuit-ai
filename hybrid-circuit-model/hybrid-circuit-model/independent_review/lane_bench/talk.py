"""A small language circuit that types its own stories through one frequency line (10 December 2026).
Marks and predictions, written before this script: pass_marks_talk.txt.

The language circuit is lang/circuit_lm.py, trained by lang/train.py as it is. The typist is a bench circuit trained
on dictation with 64 keys (freq_dev.py's task and keyboard). This script trains and tests the typist, then runs the
closed loop: the language circuit picks a character, the typist types it, the keyboard hears a key, and that key is
the language circuit's next input.

usage:
  python -I -B -u talk.py typist <circuit|gru> [--seed 1] [--updates 3000] [--device cuda] [--out folder]
  python -I -B -u talk.py loop --seed 1 [--device cuda] [--out folder]
  python -I -B -u talk.py selftest
  python -I -B -u talk.py timing [--device cuda]
  python -I -B    talk.py digest [folder]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402  (puts the project folder on the path)
import freq_dev as fd  # noqa: E402
from lang.chars import Vocab, load_text, split_text  # noqa: E402  (the language experiment's own code, unchanged)
from lang.circuit_lm import CircuitLM  # noqa: E402
from model.circuit import K_MAX  # noqa: E402

DATA = Path(os.environ.get("TALK_DATA") or Path.home() / "Documents" / "data")   # beside the repository, never in it
TEXT = DATA / "tinystories" / "TinyStories-valid.txt"
TEXT_BYTES = 19_447_282
OUT = HERE / "results" / "talk"
VOCAB = 64
KEYS = 64
LENS = (1, 2, 3, 4, 5, 6)
WINDOW = 80
HID = 128
CHAR_S = 0.020                  # one character, as in lang/train.py
LM_STEPS = 4                    # the finest step the language circuit trained on (lang/train.py samples at it)
TEMP = 0.8                      # lang/train.py's own sample temperature
N_PROMPTS, PROMPT_CHARS, LOOP_BEATS, STALL = 32, 40, 1500, 40
LEAD, GAP = fd.LEAD, fd.GAP


LAYOUT = "rank"     # the registered layout. "skip_top" (added 9:40 am, after the typists finished): no circuit typist
                    # can reach the top band (key 63; they press 62), where "rank" puts the space, so "skip_top" gives
                    # key 63 to the rarest symbol (the 'other' slot) and moves every character down one key.


def key_of(ch, K=KEYS):
    """The most common characters get the highest, quickest bands."""
    if LAYOUT == "rank":
        return K - 1 - ch
    if torch.is_tensor(ch):
        return torch.where(ch == K - 1, ch, K - 2 - ch)
    return K - 1 if ch == K - 1 else K - 2 - ch


def char_of(key, K=KEYS):
    if LAYOUT == "rank":
        return K - 1 - key
    return key_of(key, K)                                      # skip_top is its own inverse


# ------------------------------------------------------------------------------------ the typist
def typist_task(dev):
    return fd.DevTask(dev, "dictate", KEYS, LENS, "none", False, WINDOW)


def typist_path(kind, seed):
    return DATA / "talk_runs" / f"typist_{kind}_s{seed}.pt"


def lm_ckpt(seed):
    return DATA / "talk_runs" / f"lang_talk_circuit_s{seed}.pt"


def save_typist(net, kind, seed):
    p = typist_path(kind, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), rest=getattr(net, "rest", None)), p)


def load_typist(kind, seed, dev):
    task = typist_task(dev)
    _, net = fd.build(kind, dict(task="dictate", K=KEYS, lens=LENS, echo="none", typed=False, window=WINDOW),
                      seed, HID, dev)
    saved = torch.load(typist_path(kind, seed), map_location=dev, weights_only=False)
    net.load_state_dict(saved["state"])
    if kind == "circuit":
        net.rest = saved["rest"].to(dev)                         # the fixed start it practised from
    return task, net


def run_typist(kind, seed, updates, dev, out):
    task, net = fd.build(kind, dict(task="dictate", K=KEYS, lens=LENS, echo="none", typed=False, window=WINDOW),
                         seed, HID, dev)
    name = f"typist_{kind}_s{seed}"
    say = lambda m: print(m, flush=True)  # noqa: E731
    say(f"[{name}] {task.describe()}, size {net.size():,}, {updates} updates, 64 words, device {dev}")
    curve, secs = fd.train(kind, task, net, seed, updates, HID, 64, 100, dev, say)
    save_typist(net, kind, seed)
    t0 = time.perf_counter()
    final = task.final_eval(net)
    res = dict(name=name, network=kind, seed=seed, updates=updates, inner_points=HID, size=net.size(), device=dev,
               seconds=round(secs, 1), final_test_seconds=round(time.perf_counter() - t0, 1), task=task.describe(),
               curve=curve, final=final)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [{name}] {secs:.0f}s unseen: {json.dumps(final['unseen'])}")
    say("exit=0")


# ------------------------------------------------------------------------------------ the language circuit
def load_text_checked():
    assert TEXT.exists() and TEXT.stat().st_size == TEXT_BYTES, f"{TEXT} missing or not {TEXT_BYTES} bytes"
    text = load_text(TEXT)
    train_text, held_text = split_text(text)
    return Vocab.build(train_text, VOCAB), held_text


def openings(held_text, n=N_PROMPTS, chars=PROMPT_CHARS):
    """The first `chars` characters of n stories spread evenly through the held-out text."""
    mark = "<|endoftext|>\n"
    starts, i = [], held_text.find(mark)
    while i >= 0:
        starts.append(i + len(mark))
        i = held_text.find(mark, i + 1)
    starts = [s for s in starts if s + chars <= len(held_text)]
    out = []
    for j in np.linspace(0, len(starts) - 1, n).round().astype(int):
        while held_text[starts[j]:starts[j] + chars] in out:     # many stories open alike: take the next one
            j += 1
        out.append(held_text[starts[j]:starts[j] + chars])
    return out


def load_lm(seed, dev):
    saved = torch.load(lm_ckpt(seed), map_location=dev, weights_only=False)
    cfg = saved["config"]
    lm = CircuitLM(cfg["vocab"], cfg["nodes"], seed=cfg["seed"], device=dev)
    lm.load_state_dict(saved["model"])
    lm.eval()
    return lm, cfg


class LMStepper:
    """The language circuit's own stepping (as in CircuitLM.chunk_loss and generate), one character at a time."""

    def __init__(self, lm, B, dev):
        self.lm = lm
        self.v = lm.rest_state(B)
        self.P = lm.gc.physical(state_dtype=self.v.dtype)
        self.k = (K_MAX * torch.sigmoid(lm.in_gain)).to(self.v.dtype)
        self.beta = lm.beta.to(self.v.dtype)

    def feed(self, ch, mask=None):
        """Present character ch (B,) for one character's time; only rows in mask move (None = all)."""
        I = F.one_hot(ch, self.lm.n).to(self.v.dtype) * self.k
        v = self.v
        for _ in range(LM_STEPS):
            v = self.lm.gc.step(v, I, CHAR_S / LM_STEPS, self.P)
        self.v = v if mask is None else torch.where(mask[:, None], v, self.v)

    def probs(self):
        return torch.softmax(self.beta * self.v[:, -self.lm.V:] / TEMP, dim=-1)


# ------------------------------------------------------------------------------------ the closed loop
@torch.no_grad()
def closed_loop(stepper, typist, prompts_ids, beats, dev, gen, n_sub=None, lm_feed=True, chooser=None):
    """prompts_ids: (B, Lp) characters read straight into the language circuit. Returns what happened, beat by beat.
    chooser (self-test only): a function (row choices so far) -> next character, in place of the language circuit."""
    B = prompts_ids.shape[0]
    K = KEYS
    if stepper is not None:
        for i in range(prompts_ids.shape[1]):
            stepper.feed(prompts_ids[:, i])

    def pick():
        return torch.multinomial(stepper.probs(), 1, generator=gen)[:, 0]

    n_done = torch.zeros(B, dtype=torch.long, device=dev)
    choice = chooser(n_done) if chooser is not None else pick()
    kb = fd.Keyboard(B, K, dev)
    net = typist
    n_sub = lb.substeps(net, fd.DevTask(dev, "dictate", K, LENS, "none", False, WINDOW)) if n_sub is None else n_sub
    net.prepare()
    st = net.start(B)
    gap = torch.zeros(B, dtype=torch.long, device=dev)
    since = torch.zeros(B, dtype=torch.long, device=dev)
    stalled = torch.zeros(B, dtype=torch.bool, device=dev)
    none = torch.full((B,), -1, dtype=torch.long, device=dev)
    rows_keys, rows_want, xs, stalls = [], [], [], torch.zeros(B, dtype=torch.long, device=dev)
    for t in range(LEAD + beats):
        on = torch.full((B,), t >= LEAD, dtype=torch.bool, device=dev)
        typing = on & (gap == 0)
        want = torch.where(typing, key_of(choice), none)
        x = torch.cat([F.one_hot(want.clamp(min=0), K).float() * typing[:, None].float(), on[:, None].float()], 1)
        xs.append(x)
        st = net.beat(st, x, n_sub)
        v = net.to_dials(net.out(st))[:, 0].float()
        press, band = kb.hear(v)
        adv = press & on
        rows_keys.append(torch.where(adv, band, none))
        rows_want.append(torch.where(adv, key_of(choice), none))
        gap = torch.where(adv, torch.full_like(gap, GAP), (gap - 1).clamp(min=0))
        since = torch.where(adv | ~typing, torch.zeros_like(since), since + 1)
        newly = (since > STALL) & ~stalled
        stalls += newly.long()
        stalled = (stalled | newly) & ~adv
        if bool(adv.any()):
            typed_char = char_of(band.clamp(min=0))
            n_done = n_done + adv.long()
            if chooser is not None:
                choice = torch.where(adv, chooser(n_done), choice)
            else:
                if lm_feed:
                    stepper.feed(typed_char, adv)
                choice = torch.where(adv, pick(), choice)
    return dict(keys=torch.stack(rows_keys, 1), want=torch.stack(rows_want, 1), x=torch.stack(xs, 1), stalls=stalls)


def score_loop(r, beats):
    keys, want = r["keys"], r["want"]
    pressed = keys >= 0
    n = pressed.sum(1).float()
    right = ((keys == want) & pressed).sum(1).float()
    secs = beats * lb.BEAT_S
    return dict(keys_registered=int(n.sum()), keys_as_chosen_pct=round(100.0 * float(right.sum() / n.sum().clamp(min=1)), 3),
                keys_per_second=round(float((n / secs).mean()), 3),
                keys_per_second_lowest_row=round(float((n / secs).min()), 3),
                stalls=int(r["stalls"].sum()), rows=int(keys.shape[0]))


def run_loop(seed, dev, out, kind="circuit"):
    vocab, held = load_text_checked()
    lm, cfg = load_lm(seed, dev)
    task, typist = load_typist(kind, seed, dev)
    prompts = openings(held)
    ids = torch.from_numpy(np.stack([vocab.encode(p) for p in prompts])).to(dev)
    gen = torch.Generator(device=dev).manual_seed(4242 + seed)
    stepper = LMStepper(lm, len(prompts), dev)
    r = closed_loop(stepper, typist, ids, LOOP_BEATS, dev, gen)
    sc = score_loop(r, LOOP_BEATS)
    keys = r["keys"].cpu().numpy()
    want = r["want"].cpu().numpy()
    stories = []
    for i, p in enumerate(prompts):
        got = [char_of(int(k)) for k in keys[i] if k >= 0]
        meant = [char_of(int(w)) for k, w in zip(keys[i], want[i]) if k >= 0]
        stories.append(dict(opening=p, typed=vocab.decode(got), chosen=vocab.decode(meant)))
    tag = "" if LAYOUT == "rank" else f"_{LAYOUT}"
    res = dict(name=f"loop_{kind}_s{seed}{tag}", seed=seed, typist=kind, lm=cfg, temperature=TEMP, beats=LOOP_BEATS,
               layout=LAYOUT, score=sc, stories=stories)
    # the typist alone at 8 steps per beat in the same loop (reported, no mark)
    if kind == "circuit":
        stepper8 = LMStepper(lm, len(prompts), dev)
        r8 = closed_loop(stepper8, typist, ids, LOOP_BEATS, dev, torch.Generator(device=dev).manual_seed(4242 + seed),
                         n_sub=8)
        res["score_at_8_steps_per_beat"] = score_loop(r8, LOOP_BEATS)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"loop_{kind}_s{seed}{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[loop seed {seed}] {json.dumps(sc)}", flush=True)
    for s in stories[:3]:
        print(f"  opening: {s['opening']!r}\n  typed:   {s['typed'][:200]!r}", flush=True)
    print("exit=0", flush=True)


# ------------------------------------------------------------------------------------ checks
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    # 1. the layout
    check("layout: the commonest character gets the top band, and back again",
          key_of(0) == 63 and key_of(63) == 0 and all(char_of(key_of(c)) == c for c in range(64)))

    # 2. the loop shows the typist exactly what dictation shows it, given the same characters to type
    torch.manual_seed(0)
    task = fd.DevTask(dev, "dictate", KEYS, (6,), "none", False, WINDOW)
    b = task._test_batch(6, 16, "unseen")
    hand = lambda want: torch.where(want >= 0, fd.centre(want.clamp(min=0).float(), KEYS),  # noqa: E731
                                    torch.full(want.shape, 0.05))
    ref = task.roll(None, b, 1, controller=hand)
    words = b["words"]                                           # keys to type
    chars = char_of(words)

    class Hand:                                                  # the hand-written typist, as a network
        kind = "gru"

        def prepare(self):
            pass

        def start(self, B):
            return torch.zeros(B, KEYS + 1)

        def beat(self, st, x, n_sub):
            return x

        def out(self, st):
            typing = st[:, :KEYS].sum(1) > 0
            return torch.where(typing, fd.centre(st[:, :KEYS].argmax(1).float(), KEYS), torch.full((st.shape[0],), 0.05))[:, None]

        def to_dials(self, raw):
            return raw

    chooser = lambda n_done: chars.gather(1, n_done.clamp(max=5)[:, None])[:, 0]  # noqa: E731
    r = closed_loop(None, Hand(), torch.zeros(16, 0, dtype=torch.long), WINDOW, dev, None, chooser=chooser)
    first6 = torch.stack([row[row >= 0][:6] for row in r["keys"]])
    same = True
    for i in range(16):                                          # up to the 6th key, where dictation's word ends
        last = int((ref["keys"][i] >= 0).nonzero()[5])
        same = same and torch.equal(r["x"][i, :last + 1], ref["x"][i, :last + 1])
    check("the loop's lanes are dictation's lanes, beat for beat, until the word ends", same)
    check("the hand-written typist types every chosen character in the loop", torch.equal(first6, words)
          and score_loop(r, WINDOW)["keys_as_chosen_pct"] == 100.0, f"({score_loop(r, WINDOW)['keys_per_second']} keys a second)")

    # 3. the language circuit's stepping in the loop is its own stepping
    lm = CircuitLM(VOCAB, 2 * VOCAB + 16, seed=3, device=dev)
    seq = torch.randint(VOCAB, (4, 12), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        _, v_ref = lm.chunk_loss(seq, seq, lm.rest_state(4), LM_STEPS, CHAR_S / LM_STEPS)
        st = LMStepper(lm, 4, dev)
        for i in range(12):
            st.feed(seq[:, i])
    check("one character at a time = chunk_loss's stepping", torch.equal(st.v, v_ref))
    with torch.no_grad():
        st2 = LMStepper(lm, 4, dev)
        st2.feed(seq[:, 0])
        keep = st2.v.clone()
        st2.feed(seq[:, 1], torch.tensor([True, False, True, False]))
    check("a row moves only when its key arrives", torch.equal(st2.v[1], keep[1]) and torch.equal(st2.v[3], keep[3])
          and not torch.equal(st2.v[0], keep[0]))

    # 4. openings, if the text is here
    if TEXT.exists():
        vocab, held = load_text_checked()
        ps = openings(held)
        check("32 story openings of 40 characters from the held-out text", len(ps) == 32 and all(len(p) == 40 for p in ps)
              and len(set(ps)) == 32, f"(first: {ps[0]!r})")
    else:
        check("story text present", False, f"({TEXT})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(dev):
    print(f"typist on {dev}: seconds per update (64 words, window {WINDOW})")
    for kind in ("circuit", "gru"):
        task, net = fd.build(kind, dict(task="dictate", K=KEYS, lens=LENS, echo="none", typed=False, window=WINDOW),
                             1, HID, dev)
        net.refresh_rest()
        opt = torch.optim.Adam([dict(g) for g in net.groups()])
        gen = torch.Generator(device=dev).manual_seed(0)
        secs = []
        for u in range(6):
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = task.train_loss(net, 64, gen, lb.substeps(net, task, u % 2))
            loss.backward()
            opt.step()
            if dev == "cuda":
                torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
        print(f"  {kind}: {np.mean(secs[2:]):.3f} s/update", flush=True)
    return 0


def digest(folder):
    folder = Path(folder)
    lm = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "lm").glob("lang_*.json"))}
    ty = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "typist").glob("*.json"))}
    lo = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "loop").glob("*.json"))}
    S = (1, 2, 3)
    print("language (held-out bits per character; lower is better)")
    marks = dict(L1=[], L2=[], L3=[], T1=[], C1=[], C2=[], valid=[])
    for s in S:
        c = lm.get(f"lang_talk_circuit_s{s}")
        gs = [lm.get(f"lang_talk_gru_s{s}_lr{r}") for r in ("002", "005")]
        gs = [g for g in gs if g and g.get("held_out_bits") is not None]
        if not c or "held_out_by_steps_per_char" not in c or not gs:
            print(f"  seed {s}: incomplete")
            continue
        floor = c["floor"]["letter_pairs"]
        ceil = min(g["held_out_bits"] for g in gs)
        by = c["held_out_by_steps_per_char"]
        c4, c8 = by["4"], by["8"]
        closed = (floor - c4) / (floor - ceil)
        l3 = abs(c8 - c4) <= 0.1 * (floor - c4)
        marks["L1"].append(c4 < floor)
        marks["L2"].append(closed >= 0.5)
        marks["L3"].append(l3)
        print(f"  seed {s}: floor {floor:.3f}  circuit {c4:.3f} (8 steps {c8:.3f})  ceiling {ceil:.3f}  gap closed "
              f"{closed:.0%}  ({c['seconds'] / 60:.1f} min)")
        print(f"    sample: {c.get('sample', '')[:240]!r}")
    print("typist (64 keys, unseen 6-symbol words)")
    for s in S:
        for kind in ("circuit", "gru"):
            t = ty.get(f"typist_{kind}_s{s}")
            if not t:
                print(f"  {kind} seed {s}: incomplete")
                continue
            u = t["final"]["unseen"]
            e8 = t["final"].get("unseen_at_8_steps_per_beat", {}).get("words_right_pct", "-")
            print(f"  {kind:8s} seed {s}: words {u['words_right_pct']}%  symbols {u['symbols_right_pct']}%  "
                  f"{u['keys_per_second_on_right_words']} keys/s  8 steps: {e8}  ({t['seconds'] / 60:.1f} min)")
            (marks["T1"] if kind == "circuit" else marks["valid"]).append(u["words_right_pct"] >= 95.0)
    print("closed loop (32 openings, 30 s each)")
    for s in S:
        r = lo.get(f"loop_circuit_s{s}")
        if not r:
            print(f"  seed {s}: incomplete")
            continue
        sc = r["score"]
        marks["C1"].append(sc["keys_as_chosen_pct"] >= 98.0)
        marks["C2"].append(sc["keys_per_second"] >= 3.3)
        e8 = r.get("score_at_8_steps_per_beat", {})
        print(f"  seed {s}: {sc['keys_as_chosen_pct']}% of {sc['keys_registered']} keys as chosen, "
              f"{sc['keys_per_second']} keys/s (slowest opening {sc['keys_per_second_lowest_row']}), stalls {sc['stalls']}; "
              f"at 8 steps: {e8.get('keys_as_chosen_pct', '-')}%")
        for st in r["stories"][:2]:
            print(f"    {st['opening']!r} -> {st['typed'][:160]!r}")
    print("closed loop with the top key given to the rarest symbol (skip_top; added after the typists finished, "
          "reported apart, not counted for C1 or C2)")
    for s in S:
        r = lo.get(f"loop_circuit_s{s}_skip_top")
        if not r:
            print(f"  seed {s}: not run")
            continue
        sc = r["score"]
        print(f"  seed {s}: {sc['keys_as_chosen_pct']}% of {sc['keys_registered']} keys as chosen, "
              f"{sc['keys_per_second']} keys/s (slowest opening {sc['keys_per_second_lowest_row']}), stalls {sc['stalls']}")
        for st in r["stories"][:2]:
            print(f"    {st['opening']!r} -> {st['typed'][:160]!r}")
    print("marks (seeds 1, 2, 3)")
    for k, v in marks.items():
        print(f"  {k}: {v} -> {('PASS' if all(v) else 'FAIL') if len(v) == 3 else 'incomplete'}")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("typist", "loop", "timing"))
    ap.add_argument("kind", nargs="?", default="circuit", choices=("circuit", "gru"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--wait", action="store_true", help="loop: wait until this seed's parts are finished")
    ap.add_argument("--layout", default="rank", choices=("rank", "skip_top"))
    o = ap.parse_args()
    global LAYOUT
    LAYOUT = o.layout
    torch.set_num_threads(o.threads)
    dev = o.device if (o.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if o.what == "timing":
        sys.exit(timing(dev))
    if o.what == "typist":
        run_typist(o.kind, o.seed, o.updates, dev, o.out or OUT / "typist")
    else:
        if o.wait:                                               # until this seed's language circuit and typist are done
            lm_json, ty_json = OUT / "lm" / f"lang_talk_circuit_s{o.seed}.json", OUT / "typist" / f"typist_{o.kind}_s{o.seed}.json"
            while not (lm_json.exists() and "held_out_by_steps_per_char" in json.loads(lm_json.read_text())
                       and ty_json.exists() and typist_path(o.kind, o.seed).exists()):
                time.sleep(30)
            print(f"{time.strftime('%H:%M:%S')} both parts ready", flush=True)
        run_loop(o.seed, dev, o.out or OUT / "loop", o.kind)


if __name__ == "__main__":
    main()

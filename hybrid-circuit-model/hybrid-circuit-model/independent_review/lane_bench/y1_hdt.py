#!/usr/bin/env python3
"""Y1: H-dt through every conversation mark (eval only; nothing trains).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y1_hdt.txt.

  python -I -B -u y1_hdt.py check                  # the selftest; nothing is scored unless it passes
  python -I -B -u y1_hdt.py run --arm Hdt|H --seed 1
  python -I -B -u y1_hdt.py digest

H-dt (timing.HDeltaT) and H (remember.py's turns12 H) are both tested with remember.py's own test code, unchanged.
The one new piece is HdtNet.char: remember.Stepper calls net.char once a character time, with a silent character
during pauses. For H-dt a silent character takes no step; it is counted in the state, and the next real character
is stepped with log(count + 1), as timing.TimingStepper does and as HDeltaT.compress_batch trained it.
Results go to results/y1_hdt/, never over remember.py's own results.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import timing as tm  # noqa: E402

OUT = HERE / "results" / "y1_hdt"
ARMS = ("H", "Hdt")


class HdtNet(tm.HDeltaT):
    """H-dt with remember.py's char(): a silent character takes no step of its own."""

    def start(self, B, ring=rm.NOTES):
        st = super().start(B, ring)
        st["pend"] = torch.zeros(B, dtype=torch.long, device=st["h"].device)
        return st

    def char(self, st, ch, S=None, dt=None, P=None, ckpt=False):
        sil = ch < 0
        base = {k: v for k, v in st.items() if k != "pend"}
        new = self.char_dt(base, ch.clamp(min=0), torch.log((st["pend"] + 1).float()))
        out = {k: torch.where(sil.view(-1, *([1] * (t.dim() - 1))), base[k], t) for k, t in new.items()}
        out["pend"] = torch.where(sil, st["pend"] + 1, torch.zeros_like(st["pend"]))
        return out


def load_hdt(seed, dev):
    vocab = rm.vocab_of_text()
    path = tm.hdt_ckpt("turns12", seed)
    saved = torch.load(path, map_location=dev, weights_only=False)
    net = HdtNet(vocab.size, seed, dev, H=saved["H"])
    net.load_state_dict(saved["model"])
    net.eval()
    return net, vocab, dict(config=dict(arm="Hdt", H=saved["H"], stage=saved.get("stage"), source=path.name),
                            state=dict(history=[]))


_LOAD = rm.load


def patched_load(arm, seed, dev):
    if arm == "Hdt":
        return load_hdt(seed, dev)
    return _LOAD(arm, seed, dev)


def setup():
    rm.set_data("turns12")
    rm.OUT = OUT
    rm.load = patched_load


@torch.no_grad()
def session60(net, vocab, dev, seed, takes=16):
    """notebook_tests.eval_60turn_crowding with the plain 256-note ring, written out with remember.Stepper (which
    steps exactly as NotebookStepper does in ring mode)."""
    words = {q["q"]: q["words"] for q in an.all_questions()}
    subj = [(i, q) for i, q in enumerate(rm.SESSION) if q in words]
    gen = torch.Generator(device=dev).manual_seed(8300 + seed)
    st = rm.Stepper(net, takes, dev, an.ANSWER_TEMP)
    lines = rm.SESSION * 5
    turns_said = []
    for j, q in enumerate(lines):
        if j == 0:
            rm.feed_question(st, vocab, [q] * takes, dev, 0)
        else:
            rm.next_turn(st, vocab, [q] * takes, dev, pause=50)
        turns_said.append(rm.say(st, vocab, dev, gen))
    per_round = []
    for r in range(5):
        rr = turns_said[r * 12:(r + 1) * 12]
        named = [an.mentions(a, words[q]) for i, q in subj for a, _ in rr[i]]
        flat = [a for t in rr for a, _ in t]
        per_round.append(dict(round=r + 1, names_subject_pct=rm.pct(named),
                              loops_pct=rm.pct([rm.loops(a) for a in flat]),
                              real_words_pct=rm.real_words_pct(flat),
                              finished_pct=rm.pct([f for t in rr for _, f in t])))
    return per_round


def run_one(arm, seed, dev):
    setup()
    t0 = time.perf_counter()
    rm.run_test(arm, seed, dev)
    rm.run_followup(arm, seed, dev)
    rm.run_converse(arm, seed, dev)
    net, vocab, _ = rm.load(arm, seed, dev)
    s60 = session60(net, vocab, dev, seed)
    print(f"[60-turn {arm} s{seed}] naming by round: {[r['names_subject_pct'] for r in s60]}", flush=True)
    NL, _ = rm.vocab_ids(vocab)
    _, held = rm.records(vocab)
    with torch.no_grad():
        hb = rm.held_bits(net, held, dev, NL)
    print(f"[held-out {arm} s{seed}] {hb:.4f} bits a character", flush=True)
    res = dict(arm=arm, seed=seed, session60_plain256=s60, held_out_bits=round(float(hb), 4),
               seconds=round(time.perf_counter() - t0, 1))
    (OUT / "extra").mkdir(parents=True, exist_ok=True)
    (OUT / "extra" / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done {arm} s{seed} in {res['seconds']}s", flush=True)


# ------------------------------------------------------------------------------------ marks and digest
def marks_of(arm, seed):
    tag = "turns12_"
    t = json.loads((OUT / "test" / f"{tag}{arm}_s{seed}.json").read_text(encoding="utf-8"))
    f = json.loads((OUT / "followup" / f"{tag}{arm}_s{seed}.json").read_text(encoding="utf-8"))
    c = json.loads((OUT / "conversation" / f"{tag}{arm}_s{seed}.json").read_text(encoding="utf-8"))
    x = json.loads((OUT / "extra" / f"{arm}_s{seed}.json").read_text(encoding="utf-8"))
    p, fp, se = t["sets"]["new pairing"], f["sets"]["new pairing"], f["session"]
    v = dict(M1=p["own_cheaper_pct"], M2=(p["names_subject_pct"], p["names_subject_when_asked_about_another_pct"]),
             C1=p["real_words_pct"],
             T1=(fp["names_subject_pct"], fp["names_subject_when_turn_before_was_another_pct"]),
             S1=(c["session_real_words_pct"], c["session_finished_pct"]),
             S2=(se["names_subject_in_session_pct"], se["names_subject_from_rest_pct"], se["loops_pct"]),
             new_subject=t["sets"]["new subject"]["names_subject_pct"],
             T1_new_subject=f["sets"]["new subject"]["names_subject_pct"],
             round5=x["session60_plain256"][4]["names_subject_pct"],
             rounds=[r["names_subject_pct"] for r in x["session60_plain256"]],
             held_out_bits=x["held_out_bits"],
             silence={k: s["names_subject_pct"] for k, s in t["silence"].items()})
    ok = dict(M1=v["M1"] >= 75.0, M2=v["M2"][0] >= 50.0 and v["M2"][0] >= 3 * v["M2"][1], C1=v["C1"] >= 90.0,
              T1=v["T1"][0] >= 50.0 and v["T1"][0] >= 3 * v["T1"][1],
              S1=v["S1"][0] >= 90.0 and v["S1"][1] >= 90.0,
              S2=v["S2"][0] >= 0.5 * v["S2"][1] and v["S2"][2] <= 10.0)
    return v, ok


def digest():
    lines = ["Y1: H-dt THROUGH EVERY CONVERSATION MARK (y1_hdt.py; pass_marks_y1_hdt.txt). Both networks re-tested "
             "on the same computer.",
             "arm  seed | M1     M2 named/control  C1     T1 named/control  S1 words/finished  S2 session/rest, loops"
             "      | 60-turn naming by round       | new subj  held-out bits"]
    got = {}
    for arm in ARMS:
        for seed in (1, 2, 3):
            try:
                v, ok = marks_of(arm, seed)
            except FileNotFoundError as e:
                lines.append(f"{arm:4s} {seed}    | missing: {Path(str(e).split(': ')[-1].strip(chr(39))).name}")
                continue
            got[(arm, seed)] = (v, ok)
            tick = lambda k: "ok" if ok[k] else "x"  # noqa: E731
            lines.append(
                f"{arm:4s} {seed}    | {v['M1']:5.1f}{tick('M1'):>3} {v['M2'][0]:5.1f}/{v['M2'][1]:4.1f}{tick('M2'):>3}     "
                f"{v['C1']:5.1f}{tick('C1'):>3} {v['T1'][0]:5.1f}/{v['T1'][1]:4.1f}{tick('T1'):>3}     "
                f"{v['S1'][0]:5.1f}/{v['S1'][1]:5.1f}{tick('S1'):>3}    "
                f"{v['S2'][0]:5.1f}/{v['S2'][1]:5.1f}, {v['S2'][2]:4.1f}{tick('S2'):>3} | "
                f"{' '.join(f'{r:5.1f}' for r in v['rounds'])} | {v['new_subject']:5.1f}    {v['held_out_bits']:.4f}")
    lines.append("")
    verdict = []
    for seed in (1, 2, 3):
        if ("H", seed) not in got or ("Hdt", seed) not in got:
            verdict.append(None)
            lines.append(f"seed {seed}: not judged (a result is missing)")
            continue
        (vh, okh), (vd, okd) = got[("H", seed)], got[("Hdt", seed)]
        lost = [k for k in okh if okh[k] and not okd[k]]
        r5 = vd["round5"] >= vh["round5"] - 5.0
        verdict.append(not lost and r5)
        lines.append(f"seed {seed}: marks H passes that H-dt misses: {lost or 'none'}; 60-turn round 5: H-dt "
                     f"{vd['round5']:.1f} vs H {vh['round5']:.1f} ({'within' if r5 else 'not within'} 5 points)")
    if all(x is not None for x in verdict):
        lines.append(f"Y1: {'PASS' if all(verdict) else 'FAIL'} (prediction 70%)")
    else:
        lines.append("Y1: not judged yet")
    lines.append("Reported, naming the subject after silences (new pairings): " + "; ".join(
        f"{a} s{s}: " + ", ".join(f"{k} {n:.1f}" for k, n in got[(a, s)][0]["silence"].items())
        for (a, s) in sorted(got)))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


# ------------------------------------------------------------------------------------ selftest
@torch.no_grad()
def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    setup()
    ck(rm.OUT == OUT and OUT != HERE / "results" / "remember" and rm.TAG == "turns12_",
       f"results go to {OUT.relative_to(HERE)}; data turns12 (tag {rm.TAG})")
    vocab = rm.vocab_of_text()
    plain = tm.HDeltaT(vocab.size, 7, dev)
    wrap = HdtNet(vocab.size, 7, dev, H=plain.H)
    wrap.load_state_dict(plain.state_dict())
    plain.eval()
    wrap.eval()

    # 1. remember.Stepper with the adapter = timing.TimingStepper, on characters, silences and waiting rows
    B, T = 6, 120
    g = torch.Generator(device="cpu").manual_seed(3)
    chars = torch.randint(0, vocab.size, (T, B), generator=g)
    chars[torch.rand(T, B, generator=g) < 0.35] = rm.SIL
    masks = torch.rand(T, B, generator=g) < 0.85
    a = tm.TimingStepper(plain, B, dev)
    b = rm.Stepper(wrap, B, dev)
    worst = 0.0
    for t in range(T):
        ch, mk = chars[t].to(dev), masks[t].to(dev)
        a.feed(ch, mk)
        b.feed(ch, mk)
        if t % 10 == 9:
            a.silence(7)
            b.silence(7)
        worst = max(worst, float((a.logits() - b.logits()).abs().max()))
    ck(worst < 1e-5, f"the adapter in remember.Stepper matches timing.TimingStepper (largest logit gap {worst:.2e})")

    # 2. one character at a time = training's whole-record logits (HDeltaT.seq_loss, silences in the records)
    NL, _ = rm.vocab_ids(vocab)
    _, held = rm.records(vocab)
    x, y, m = (torch.from_numpy(z).to(dev) for z in rm.make_batch(held[:8], np.random.default_rng(5), NL, True))
    _, lg = wrap.seq_loss(x, y, m, want_logits=True)
    st = rm.Stepper(wrap, x.shape[0], dev)
    worst, n_cmp = 0.0, 0
    pos = torch.zeros(x.shape[0], dtype=torch.long)
    nsil = int((x < 0).sum())
    for t in range(x.shape[1]):
        st.feed(x[:, t])
        real = (x[:, t] >= 0).cpu()
        for r in torch.nonzero(real)[:, 0].tolist():
            worst = max(worst, float((st.logits()[r] - lg[r, pos[r]]).abs().max()))
            pos[r] += 1
            n_cmp += 1
    ck(worst < 1e-4 and nsil > 0,
       f"stepping matches HDeltaT.seq_loss on 8 held-out records with silences ({n_cmp} characters, largest logit "
       f"gap {worst:.2e})")

    # 3. remember.load gives H-dt for "Hdt" and H for "H"
    nd, _, sd = rm.load("Hdt", 1, dev)
    nh, _, _ = rm.load("H", 1, dev)
    ck(isinstance(nd, HdtNet) and isinstance(nh, rm.GRUNet) and nh.copy and sd["config"]["arm"] == "Hdt",
       f"remember.load: Hdt -> HdtNet (H={nd.H}), H -> GRUNet with the copy path (H={nh.H})")

    # 4. a short smoke run of remember.py's own answer path with H-dt
    gen = torch.Generator(device=dev).manual_seed(1)
    qs = ["What does a cat eat?", "Where does a tiger live?", "What color is a parrot?", "Can a duck swim?"]
    said = rm.generate(lambda n: rm.Stepper(nd, n, dev), vocab, qs, dev, gen, sil=50)
    for q, s in zip(qs, said):
        print(f"  Q: {q}  (1 s of quiet)  A: {s}", flush=True)
    ck(all(isinstance(s, str) for s in said), "H-dt answers through remember.generate after 1 s of quiet")
    print("selftest PASS" if not fails else f"selftest FAIL ({len(fails)})", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="Hdt", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "run":
        run_one(a.arm, a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()

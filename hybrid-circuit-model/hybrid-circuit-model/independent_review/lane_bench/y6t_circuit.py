#!/usr/bin/env python3
"""Y6t for the circuits: a day of talk for layered.py's L2 and l2_dt.py's L2-dt (eval only; nothing trains).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y6t_circuit.txt.

  python -I -B -u y6t_circuit.py check
  python -I -B -u y6t_circuit.py run --arm L2|L2dt --seed 2
  python -I -B -u y6t_circuit.py digest

y6_talk.py's day of talk and its marks, unchanged, given two more networks (12-turn stage): L2, which steps every
silent character as H does (30 minutes are 90,000 steps), and L2-dt, for which a silence only adds to the count of
silent characters it reads at the next character, as for H-dt (the same as stepping them one by one; checked).
For the circuits the drift line measures the layer voltages (layers 1 to 4) instead of H's hidden numbers.
Results go to results/y6_talk/ beside H's and H-dt's: L2_s<seed>.json, L2dt_s<seed>.json, digest_circuit.txt.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import layered as ly  # noqa: E402
import l2_dt as l2  # noqa: E402
import y1_hdt as y1  # noqa: E402
import y6_talk as y6  # noqa: E402

ARMS = ("L2", "L2dt")
VOLTS = ("v_1", "v_2", "v_3", "v_4")


def load_circuit(arm, seed, dev):
    rm.set_data("turns12")
    if arm == "L2dt":
        net, vocab = l2.load_dt(seed, dev)
        path = ly.ckpt_path("L2", "turns12", seed, l2.TAG)
    else:
        vocab = rm.vocab_of_text()
        path = ly.ckpt_path("L2", "turns12", seed)
        saved = torch.load(path, map_location=dev, weights_only=False)
        net = l2._Base("L2", vocab.size, seed, dev, width=saved["W"])
        net.load_state_dict(saved["model"])
        net.eval()
    return net, vocab, dict(config=dict(arm=arm, source=path.name), state=dict(history=[]))


def patched_load(arm, seed, dev):
    if arm in ARMS:
        return load_circuit(arm, seed, dev)
    return y1.patched_load(arm, seed, dev)


_Y1_SETUP = y1.setup
_SILENCE = y6.DayStepper.silence
_DRIFT = y6.drift


def setup():
    _Y1_SETUP()
    rm.load = patched_load


def silence(self, n):
    """y6_talk.DayStepper.silence; for L2-dt a silence of n characters is added to its count at once."""
    if n > 0 and isinstance(self.net, l2.LayeredDtNet):
        self.st = dict(self.st, pend=self.st["pend"] + int(n))
        return
    _SILENCE(self, n)


@torch.no_grad()
def drift(net, vocab, dev, seed, long_chars=30 * y6.MINUTE):
    """y6_talk.drift for the circuits: how far 1 s and 30 min of quiet move L2's layer voltages (L2-dt: nothing)."""
    if isinstance(net, l2.LayeredDtNet):
        return None
    if not isinstance(net, l2._Base):
        return _DRIFT(net, vocab, dev, seed, long_chars)
    gen = torch.Generator(device=dev).manual_seed(7 + seed)
    st = y6.DayStepper(net, 4, dev, an.ANSWER_TEMP)
    rm.feed_question(st, vocab, ["What does a cat eat?"] * 4, dev, 0)
    rm.say(st, vocab, dev, gen)
    volts = lambda: torch.cat([st.st[k] for k in VOLTS], -1).clone()  # noqa: E731
    h0 = volts()
    st.silence(y6.SEC)
    h1 = volts()
    st.silence(long_chars - y6.SEC)
    h2 = volts()
    return dict(mean_abs_h=round(float(h0.abs().mean()), 4), change_after_1s=round(float((h1 - h0).abs().mean()), 4),
                change_after_30min=round(float((h2 - h0).abs().mean()), 4),
                change_from_1s_to_30min=round(float((h2 - h1).abs().mean()), 4))


def install():
    y1.setup = setup                     # y6_talk.run_one calls y1.setup() and then rm.load(arm, ...)
    y6.DayStepper.silence = silence
    y6.drift = drift


def run(arm, seed, dev):
    install()
    y6.run_one(arm, seed, dev)


def digest():
    lines = ["Y6t FOR THE CIRCUITS: A DAY OF TALK (y6t_circuit.py; pass_marks_y6t_circuit.txt). Eval only, Modal L4.",
             "H and H-dt from y6_talk.py's runs for reference. L2 seed 1's network is on the PC only (not run here).",
             "arm  seed | session 1 s: named loops words | day session: named loops words | follow-up named/control "
             "at 1 s, 1 min, 5 min, 30 min | after Hello + 30 min / from rest | marks a b c"]
    res = {}
    for arm in ("H", "Hdt") + ARMS:
        for seed in (1, 2, 3):
            p = y6.OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                lines.append(f"{arm:4s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            m = y6.marks(r)
            res[(arm, seed)] = (r, m)
            s1, sd, fb, fc = r["session_1s"], r["session_day"], r["followup"], r["fresh_after_30min"]
            fu = "  ".join(f"{fb[k]['names_subject_pct']:5.1f}/{fb[k]['control_pct']:4.1f}"
                           for k in ("1 s", "60 s", "300 s", "1800 s"))
            lines.append(f"{arm:4s} {seed}    | {s1['names_subject_in_session_pct']:5.1f} {s1['loops_pct']:5.1f} "
                         f"{s1['real_words_pct']:5.1f} | {sd['names_subject_in_session_pct']:5.1f} {sd['loops_pct']:5.1f} "
                         f"{sd['real_words_pct']:5.1f} | {fu} | {fc['after_hello_and_quiet_pct']:5.1f} / "
                         f"{fc['from_rest_pct']:5.1f} | {' '.join('ok' if m[k] else 'x' for k in 'abc')}")
    lines.append("")
    for arm, seeds in (("L2dt", (1, 2, 3)), ("L2", (2, 3))):
        have = [res[(arm, s)][1] for s in seeds if (arm, s) in res]
        if len(have) == len(seeds):
            lines.append(f"{arm}: Y6t {'PASS' if all(all(m.values()) for m in have) else 'FAIL'} on seeds {seeds} "
                         f"(a {[m['a'] for m in have]}, b {[m['b'] for m in have]}, c {[m['c'] for m in have]})")
        else:
            lines.append(f"{arm}: not judged yet ({len(have)} of {len(seeds)} seeds)")
    both = [s for s in (2, 3) if ("L2", s) in res and ("L2dt", s) in res]
    if both:
        better = all(res[("L2dt", s)][0]["followup"]["1800 s"]["names_subject_pct"]
                     > res[("L2", s)][0]["followup"]["1800 s"]["names_subject_pct"] for s in both)
        lines.append(f"L2-dt better than L2 on the follow-up after 30 min, seeds {both}: {'yes' if better else 'no'}")
    for (arm, seed), (r, _) in sorted(res.items()):
        if arm in ARMS and r.get("drift"):
            lines.append(f"{arm} s{seed} layer-voltage change after an answer: 1 s {r['drift']['change_after_1s']}, "
                         f"30 min {r['drift']['change_after_30min']} (mean |v| {r['drift']['mean_abs_h']})")
    text = "\n".join(lines) + "\n"
    y6.OUT.mkdir(parents=True, exist_ok=True)
    (y6.OUT / "digest_circuit.txt").write_text(text, encoding="utf-8")
    print(text, end="")


@torch.no_grad()
def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    install()
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()

    def feed(st, text):
        for c in vocab.encode(text):
            st.feed(torch.full((3,), int(c), dtype=torch.long, device=dev))

    # 1. L2-dt: a silence added at once = the same silence stepped one character at a time
    nd = l2.LayeredDtNet(vocab.size, 5, dev)
    nd.dt_gain.fill_(1.0)
    nd.eval()
    a, b = y6.DayStepper(nd, 3, dev), rm.Stepper(nd, 3, dev)
    for st in (a, b):
        feed(st, "\nQ: What does a cat eat?\n")
        st.silence(3000)
        feed(st, "A:")
    gap = float((a.logits() - b.logits()).abs().max())
    ck(gap < 1e-6, f"L2-dt: 3,000 silent characters added at once = stepped one by one (largest logit gap {gap:.1e})")

    # 2. L2: DayStepper steps every silent character (as remember.Stepper does), and the voltages move in a silence
    nl = l2._Base("L2", vocab.size, 5, dev)
    nl.eval()
    a, b = y6.DayStepper(nl, 3, dev), rm.Stepper(nl, 3, dev)
    for st in (a, b):
        feed(st, "\nQ: What does a cat eat?\n")
    v0 = a.st["v_3"].clone()
    for st in (a, b):
        st.silence(700)
    moved = float((a.st["v_3"] - v0).abs().mean())
    for st in (a, b):
        feed(st, "A:")
    gap = float((a.logits() - b.logits()).abs().max())
    ck(gap < 1e-6 and moved > 0.0, f"L2: every silent character is stepped (as remember.Stepper does; layer 3 "
                                   f"moved {moved:.2e} V on average in 14 s)")

    # 3. every test runs on both circuits (small sizes), and the drift line
    for name, net in (("L2-dt", nd), ("L2", nl)):
        s = y6.session(net, vocab, dev, 1, [y6.SEC, 5 * y6.SEC] + [y6.SEC] * 9, takes=2)
        f = y6.followup_gaps(net, vocab, dev, 1, [y6.SEC, 2 * y6.SEC], limit=6)
        c = y6.fresh_after(net, vocab, dev, 1, 3 * y6.SEC, limit=6)
        ck(len(s["per_turn"]) == 12 and set(f) == {"1 s", "2 s"} and c["n"] == 6,
           f"{name}: the day session, follow-ups across quiet and a question after quiet all run")
    dl, dd = drift(nl, vocab, dev, 1, long_chars=6 * y6.SEC), drift(nd, vocab, dev, 1)
    ck(dd is None and dl is not None and dl["change_after_1s"] > 0,
       f"drift is measured for L2 (6 s here: {dl}) and not for L2-dt, which does not move in a silence")

    # 4. the loaders find the networks that exist
    found = []
    for arm, seed in (("L2", 2), ("L2", 3), ("L2dt", 1), ("L2dt", 2), ("L2dt", 3)):
        path = ly.ckpt_path("L2", "turns12", seed, l2.TAG if arm == "L2dt" else "")
        if path.exists():
            net, _, cfg = patched_load(arm, seed, dev)
            ok = isinstance(net, l2.LayeredDtNet) == (arm == "L2dt")
            found.append(f"{arm} s{seed}{'' if ok else ' (WRONG CLASS)'}")
            if not ok:
                fails.append(f"{arm} s{seed} loads as {type(net).__name__}")
    ck(any(f.startswith("L2 ") for f in found), f"networks found and loaded: {found or 'none'}")
    print("selftest PASS" if not fails else f"selftest FAIL ({len(fails)})", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="L2dt", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "run":
        run(a.arm, a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()

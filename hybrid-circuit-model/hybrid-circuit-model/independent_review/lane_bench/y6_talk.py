#!/usr/bin/env python3
"""Y6t: a day of talk (eval only; nothing trains). The conversation version of Y6.

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y6t_day_of_talk.txt.

  python -I -B -u y6_talk.py check
  python -I -B -u y6_talk.py run --arm H|Hdt --seed 1
  python -I -B -u y6_talk.py digest

turns12 H and turns12 H-dt (through y1_hdt.HdtNet) hold remember.py's conversations with turns minutes to half an hour
apart. Silences are simulated in full: H steps every silent character; for H-dt a silence only adds to the count of
silent characters it reads at the next character (the same as stepping them one by one through HdtNet).
Results go to results/y6_talk/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import y1_hdt as y1  # noqa: E402

OUT = HERE / "results" / "y6_talk"
SEC = 50                                         # characters a second (20 ms each)
MINUTE = 60 * SEC
DAY_PAUSES = [1 * SEC, 5 * MINUTE, SEC // 2, 20 * MINUTE, 2 * SEC, 1 * MINUTE, 30 * MINUTE, 3 * SEC, 10 * MINUTE,
              1 * SEC, 15 * MINUTE]            # the quiet before turns 2..12 (81 minutes in all)
GAPS = [1 * SEC, 1 * MINUTE, 5 * MINUTE, 30 * MINUTE]
ARMS = ("H", "Hdt")


class DayStepper(rm.Stepper):
    """remember.Stepper; for H-dt a silence of n characters is added to its count at once."""

    def silence(self, n):
        if n <= 0:
            return
        if isinstance(self.net, y1.HdtNet):
            self.st = dict(self.st, pend=self.st["pend"] + int(n))
            return
        super().silence(n)


def tests_of(name):
    return [q for q in json.loads(rm.TESTSET.read_text(encoding="utf-8")) if q["set"] == name]


@torch.no_grad()
def session(net, vocab, dev, seed, pauses, takes=16):
    words = {q["q"]: q["words"] for q in an.all_questions()}
    gen = torch.Generator(device=dev).manual_seed(9600 + seed)
    st = DayStepper(net, takes, dev, an.ANSWER_TEMP)
    rm.feed_question(st, vocab, [rm.SESSION[0]] * takes, dev, 0)
    said = [rm.say(st, vocab, dev, gen)]
    for q, p in zip(rm.SESSION[1:], pauses):
        rm.next_turn(st, vocab, [q] * takes, dev, p)
        said.append(rm.say(st, vocab, dev, gen))
    subj = [(i, q) for i, q in enumerate(rm.SESSION) if q in words]
    flat = [a for t in said for a, _ in t]
    return dict(names_subject_in_session_pct=rm.pct([an.mentions(a, words[q]) for i, q in subj for a, _ in said[i]]),
                loops_pct=rm.pct([rm.loops(a) for a in flat]), real_words_pct=rm.real_words_pct(flat),
                finished_pct=rm.pct([f for t in said for _, f in t]),
                per_turn=[dict(turn=i + 1, q=q, quiet_before_s=(pauses[i - 1] / SEC if i else None),
                               named_pct=(rm.pct([an.mentions(a, words[q]) for a, _ in said[i]]) if q in words else None),
                               example=said[i][0][0]) for i, q in enumerate(rm.SESSION)])


@torch.no_grad()
def followup_gaps(net, vocab, dev, seed, gaps, limit=None):
    import turns as tn
    T = [q for q in tests_of("new pairing") if q.get("cat") in tn.FOLLOW][:limit]
    fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T]
    out = {}
    for gap in gaps:
        gen = torch.Generator(device=dev).manual_seed(9500 + seed)
        got = {}
        for cond, first in (("about it", [q["other_pattern_q"] for q in T]),
                            ("about another", [q["other_subject_q"] for q in T])):
            st = DayStepper(net, len(T), dev, an.ANSWER_TEMP)
            rm.feed_question(st, vocab, first, dev, 0)
            rm.say(st, vocab, dev, gen)
            rm.next_turn(st, vocab, fq, dev, gap)
            got[cond] = [a for a, _ in rm.say(st, vocab, dev, gen)]
        out[f"{gap / SEC:g} s"] = dict(
            n=len(T), names_subject_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about it"], T)]),
            control_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about another"], T)]),
            examples=[dict(first=q["other_pattern_q"], follow=f, said=a)
                      for q, f, a in list(zip(T, fq, got["about it"]))[:4]])
    return out


@torch.no_grad()
def fresh_after(net, vocab, dev, seed, gap, limit=None):
    T = tests_of("new pairing")[:limit]
    qs = [q["q"] for q in T]
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    rest = rm.generate(lambda B: DayStepper(net, B, dev), vocab, qs, dev, gen)
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    st = DayStepper(net, len(T), dev, an.ANSWER_TEMP)
    rm.feed_question(st, vocab, ["Hello!"] * len(T), dev, 0)
    rm.say(st, vocab, dev, gen)
    rm.next_turn(st, vocab, qs, dev, gap)
    after = [a for a, _ in rm.say(st, vocab, dev, gen)]
    return dict(n=len(T), quiet_s=gap / SEC, from_rest_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(rest, T)]),
                after_hello_and_quiet_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(after, T)]),
                examples=[dict(q=q, from_rest=r, after=a) for q, r, a in list(zip(qs, rest, after))[:4]])


@torch.no_grad()
def drift(net, vocab, dev, seed, long_chars=30 * MINUTE):
    """How far 1 s and 30 min of quiet move H's hidden numbers after an answer (H-dt: nothing moves)."""
    if isinstance(net, y1.HdtNet):
        return None
    gen = torch.Generator(device=dev).manual_seed(7 + seed)
    st = DayStepper(net, 4, dev, an.ANSWER_TEMP)
    rm.feed_question(st, vocab, ["What does a cat eat?"] * 4, dev, 0)
    rm.say(st, vocab, dev, gen)
    h0 = st.st["h"].clone()
    st.silence(SEC)
    h1 = st.st["h"].clone()
    st.silence(long_chars - SEC)
    h2 = st.st["h"].clone()
    return dict(mean_abs_h=round(float(h0.abs().mean()), 4), change_after_1s=round(float((h1 - h0).abs().mean()), 4),
                change_after_30min=round(float((h2 - h0).abs().mean()), 4),
                change_from_1s_to_30min=round(float((h2 - h1).abs().mean()), 4))


def run_one(arm, seed, dev):
    y1.setup()
    rm.OUT = OUT
    t0 = time.perf_counter()
    net, vocab, _ = rm.load(arm, seed, dev)
    res = dict(arm=arm, seed=seed)
    res["session_1s"] = session(net, vocab, dev, seed, [SEC] * 11)
    print(f"[{arm} s{seed}] 1-s session: " + json.dumps({k: v for k, v in res["session_1s"].items() if k != "per_turn"}),
          flush=True)
    res["session_day"] = session(net, vocab, dev, seed, DAY_PAUSES)
    print(f"[{arm} s{seed}] day session: " + json.dumps({k: v for k, v in res["session_day"].items() if k != "per_turn"}),
          flush=True)
    for t in res["session_day"]["per_turn"]:
        print(f"    turn {t['turn']:2d} after {t['quiet_before_s']} s: named {t['named_pct']}  | {t['example']}", flush=True)
    res["followup"] = followup_gaps(net, vocab, dev, seed, GAPS)
    print(f"[{arm} s{seed}] follow-ups: " + json.dumps({k: (v["names_subject_pct"], v["control_pct"])
                                                        for k, v in res["followup"].items()}), flush=True)
    res["fresh_after_30min"] = fresh_after(net, vocab, dev, seed, 30 * MINUTE)
    print(f"[{arm} s{seed}] after Hello and 30 min: " + json.dumps(
        {k: v for k, v in res["fresh_after_30min"].items() if k != "examples"}), flush=True)
    res["drift"] = drift(net, vocab, dev, seed)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done {arm} s{seed} in {res['seconds']}s; drift {res['drift']}", flush=True)


def marks(r):
    s1, sd, fb, fc = r["session_1s"], r["session_day"], r["followup"], r["fresh_after_30min"]
    b30, b1 = fb["1800 s"], fb["1 s"]
    return dict(a=sd["names_subject_in_session_pct"] >= 0.9 * s1["names_subject_in_session_pct"]
                and sd["loops_pct"] <= 10.0 and sd["real_words_pct"] >= 90.0,
                b=b30["names_subject_pct"] >= b1["names_subject_pct"] - 10.0
                and b30["names_subject_pct"] >= 3 * b30["control_pct"],
                c=fc["after_hello_and_quiet_pct"] >= fc["from_rest_pct"] - 5.0)


def digest():
    lines = ["Y6t: A DAY OF TALK (y6_talk.py; pass_marks_y6t_day_of_talk.txt). Eval only; both networks on Modal CPUs.",
             "arm  seed | session 1 s: named loops words | day session: named loops words | follow-up named/control "
             "at 1 s, 1 min, 5 min, 30 min | after Hello + 30 min / from rest | marks a b c"]
    res = {}
    for arm in ARMS:
        for seed in (1, 2, 3):
            p = OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                lines.append(f"{arm:4s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            m = marks(r)
            res[(arm, seed)] = (r, m)
            s1, sd, fb, fc = r["session_1s"], r["session_day"], r["followup"], r["fresh_after_30min"]
            fu = "  ".join(f"{fb[k]['names_subject_pct']:5.1f}/{fb[k]['control_pct']:4.1f}" for k in ("1 s", "60 s", "300 s",
                                                                                                    "1800 s"))
            lines.append(f"{arm:4s} {seed}    | {s1['names_subject_in_session_pct']:5.1f} {s1['loops_pct']:5.1f} "
                         f"{s1['real_words_pct']:5.1f} | {sd['names_subject_in_session_pct']:5.1f} {sd['loops_pct']:5.1f} "
                         f"{sd['real_words_pct']:5.1f} | {fu} | {fc['after_hello_and_quiet_pct']:5.1f} / "
                         f"{fc['from_rest_pct']:5.1f} | {' '.join('ok' if m[k] else 'x' for k in 'abc')}")
    lines.append("")
    for arm in ARMS:
        have = [res[(arm, s)][1] for s in (1, 2, 3) if (arm, s) in res]
        if len(have) == 3:
            lines.append(f"{arm}: Y6t {'PASS' if all(all(m.values()) for m in have) else 'FAIL'} "
                         f"(a {[m['a'] for m in have]}, b {[m['b'] for m in have]}, c {[m['c'] for m in have]})")
        else:
            lines.append(f"{arm}: not judged yet ({len(have)} of 3 seeds)")
    both = [(res[("H", s)][0], res[("Hdt", s)][0]) for s in (1, 2, 3) if ("H", s) in res and ("Hdt", s) in res]
    if len(both) == 3:
        better = all(d["followup"]["1800 s"]["names_subject_pct"] > h["followup"]["1800 s"]["names_subject_pct"]
                     for h, d in both)
        lines.append(f"H-dt better than H on the follow-up after 30 min, every seed: {'yes' if better else 'no'}")
    for (arm, seed), (r, _) in sorted(res.items()):
        if r.get("drift"):
            lines.append(f"{arm} s{seed} hidden-number change after an answer: 1 s {r['drift']['change_after_1s']}, "
                         f"30 min {r['drift']['change_after_30min']} (mean |h| {r['drift']['mean_abs_h']})")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


@torch.no_grad()
def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    y1.setup()
    rm.OUT = OUT
    nd, vocab, _ = rm.load("Hdt", 1, dev)
    nh, _, _ = rm.load("H", 1, dev)
    # a silence added at once equals the same silence stepped one character at a time (H-dt)
    a, b = DayStepper(nd, 3, dev), rm.Stepper(nd, 3, dev)
    ids = vocab.encode("\nQ: What does a cat eat?\n")
    for c in ids:
        ch = torch.full((3,), int(c), dtype=torch.long, device=dev)
        a.feed(ch)
        b.feed(ch)
    a.silence(700)
    b.silence(700)
    for c in vocab.encode("A:"):
        ch = torch.full((3,), int(c), dtype=torch.long, device=dev)
        a.feed(ch)
        b.feed(ch)
    gap = float((a.logits() - b.logits()).abs().max())
    ck(gap < 1e-6, f"H-dt: 700 silent characters added at once = stepped one by one (largest logit gap {gap:.1e})")
    # every test runs on both networks (small sizes)
    for name, net in (("H-dt", nd), ("H", nh)):
        s = session(net, vocab, dev, 1, [SEC, 5 * SEC] + [SEC] * 9, takes=2)
        f = followup_gaps(net, vocab, dev, 1, [SEC, 2 * SEC], limit=6)
        c = fresh_after(net, vocab, dev, 1, 3 * SEC, limit=6)
        ck(len(s["per_turn"]) == 12 and set(f) == {"1 s", "2 s"} and c["n"] == 6,
           f"{name}: the day session, follow-ups across quiet and a question after quiet all run "
           f"(e.g. turn 3: {s['per_turn'][2]['example']!r})")
    dh, dd = drift(nh, vocab, dev, 1, long_chars=6 * SEC), drift(nd, vocab, dev, 1)
    ck(dd is None and dh is not None and dh["change_after_1s"] > 0,
       f"drift is measured for H (6 s here: {dh}) and not for H-dt, which does not move in a silence")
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

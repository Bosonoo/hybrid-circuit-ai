"""D4: sleep, moving told facts from the conversation into the weights (13-14 December 2026).
Pass marks and predictions, written before this script ran: pass_marks_d4_sleep.txt. Design: proposal_before_v1.md's
D4 (11 December), adapted as the pass marks say.

Start: H (remember.py's GRU with the copy path), seeds 1-3, after D3b's 4,000 updates of told-fact practice (D3's
1,000 if D3b's networks are missing). d3_facts.py is imported unchanged for its data, practice batches and tests.

An owner's day: eight facts, one a D3 slot, six from D3's held-out values and two made-up words; three corrected later
the same day. Sleep: 128 runs an update (48 practice records of the newest values in five question forms, 16 replays
of the day's transcript, 64 rows of D3's practice batches), D3's learning rate and schedule, a fresh optimiser.
Morning: a fresh start (empty notebook), each fact asked in D3's two forms (SL1) and a sixth form never slept on
(SL1b). Four owners a seed; owners 1-2 also live a second day that changes four facts (SL4').

usage (from lane_bench/):
  python -I -B -u d4_sleep.py check
  python -I -B -u d4_sleep.py run --seed 1
  python -I -B -u d4_sleep.py digest
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d3_facts as d3  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402

OUT = HERE / "results" / "d4_sleep"
OWNERS = 4
SLEEP = 300
EXTRA = (100, 600)
N_PRACTICE, N_REPLAY = 48, 16          # with 64 of D3's rows: 128 runs an update
PRED = {"SL1": 65, "SL2": 60, "SL3": 55, "SL4'": 40, "SL5": 50}

# Three more question forms a slot for sleep (with D3's two: five), and a sixth for the morning only.
MORE_ASK = [
    (["Tell me my dog's name.", "Do you remember my dog's name?", "What did I call my dog?"],
     "What's my dog's name again?"),
    (["Tell me my cat's name.", "Do you remember my cat's name?", "What did I call my cat?"],
     "What's my cat's name again?"),
    (["Tell me my sister's name.", "Do you remember my sister's name?", "Who is my sister?"],
     "What's my sister's name again?"),
    (["Tell me my best friend's name.", "Do you remember my best friend's name?", "What is my best friend's name?"],
     "Who's my best friend again?"),
    (["Tell me my teacher's name.", "Do you remember my teacher's name?", "What is my teacher called?"],
     "What's my teacher's name again?"),
    (["Tell me my favourite colour.", "Do you remember my favourite colour?", "What colour do I like most?"],
     "What's my favourite colour again?"),
    (["Tell me my favourite food.", "Do you remember my favourite food?", "What food do I like most?"],
     "What's my favourite food again?"),
    (["Tell me where I live.", "Do you remember where I live?", "Which town do I live in?"],
     "Where do I live again?"),
]


def start_ckpt(seed):
    for name in (f"d3b_more_practice_H_s{seed}.pt", f"d3_facts_H_s{seed}.pt"):
        p = rm.WORK / name
        if p.exists():
            return p
    return None


def load_start(seed, dev):
    net, vocab, lr0, mk = d3.load_arm("H", seed, dev)
    p = start_ckpt(seed)
    if p is None:
        raise FileNotFoundError(f"no D3b or D3 network for seed {seed} in {rm.WORK}")
    net.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["model"])
    net.eval()
    return net, vocab, lr0, mk, p.name


def make_owner(F, seed, owner):
    """Eight facts (slot -> value): the first values told, the three corrected slots and their newest values."""
    rng = np.random.default_rng([seed, owner, 4242])
    made = sorted(int(s) for s in rng.choice(len(d3.SLOTS), size=2, replace=False))
    which = lambda s: "made" if s in made else "held"  # noqa: E731
    first = {s: F.value(rng, s, which(s)) for s in range(len(d3.SLOTS))}
    corr = sorted(int(s) for s in rng.choice(len(d3.SLOTS), size=3, replace=False))
    final = dict(first)
    for s in corr:
        final[s] = F.value(rng, s, which(s), avoid=first[s])
    return dict(first=first, final=final, corrected=corr, made=made, which={s: which(s) for s in first})


def day_two(F, seed, owner, final):
    """Day 2: four of the eight facts change."""
    rng = np.random.default_rng([seed, owner, 777])
    changed = sorted(int(s) for s in rng.choice(len(d3.SLOTS), size=4, replace=False))
    new = dict(final)
    for s in changed:
        new[s] = F.value(rng, s, "held", avoid=final[s])
    return dict(changed=changed, final=new)


def transcript(F, rng, told, corr_vals):
    """The day's conversation runs: told facts four at a time (ordinary turns between), then the corrections."""
    runs = []
    slots = list(told)
    order = [slots[i] for i in rng.permutation(len(slots))]
    for part in (order[:4], order[4:]):
        if not part:
            continue
        t = []
        for s in part:
            if rng.random() < 0.5:
                t.append(F.filler(rng))
            t.append((F.tell(s, told[s], int(rng.integers(2))), F.ack(s, told[s])))
        runs.append(t)
    if corr_vals:
        t = []
        for s, v in corr_vals.items():
            if rng.random() < 0.5:
                t.append(F.filler(rng))
            t.append((F.correct(s, v, int(rng.integers(2)), int(rng.integers(2))), F.ack(s, v)))
        runs.append(t)
    return runs


def practice_turns(rng, practise):
    """One practice record: 1-3 of the facts to practise, each asked in one of five forms."""
    keys = list(practise)
    k = int(rng.integers(1, min(3, len(keys)) + 1))
    turns = []
    for s in [keys[i] for i in rng.choice(len(keys), size=k, replace=False)]:
        forms = d3.SLOTS[s]["ask"] + MORE_ASK[s][0]
        turns.append((forms[int(rng.integers(len(forms)))], None, s))
    return turns


def sleep_batch(F, practise, day_runs, seed, owner, day, u):
    rng = np.random.default_rng([seed, owner, day, u])
    rows = []
    for _ in range(N_PRACTICE):
        turns = [(q, F.ans(s, practise[s])) for q, _, s in practice_turns(rng, practise)]
        rows.append(F.encode_run(rng, turns))
    for i in range(N_REPLAY):
        rows.append(F.encode_run(rng, day_runs[i % len(day_runs)]))
    rows += F.batch(seed * 1000 + 100 * owner + 10 * day + 7, u, B=d3.BATCH // 2)
    rows.sort(key=len)
    return rows


def sleep(net, F, NL, practise, day_runs, seed, owner, day, updates, lr0, dev):
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pick = np.random.default_rng([seed, owner, day, 31]).integers(0, 2, updates + 1)
    t0, log, recent = time.perf_counter(), [], []
    net.train()
    for u in range(updates):
        x, y, m = (torch.from_numpy(a).to(dev) for a in
                   rm.make_batch(sleep_batch(F, practise, day_runs, seed, owner, day, u), None, NL, False))
        S = (2, 4)[int(pick[u])]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        nz = m.sum(0).nonzero()
        Tc = int(nz.max()) + 1
        b = net.seq_loss(x[:, :Tc], y[:, :Tc], m[:, :Tc], S, talk.CHAR_S / S)
        if torch.isfinite(b):
            b.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(float(b.detach()))
        if (u + 1) % 50 == 0 or u + 1 == updates:
            log.append(dict(update=u + 1, train_bits=round(float(np.mean(recent)), 4) if recent else None))
            recent = []
    net.eval()
    return dict(updates=updates, seconds=round(time.perf_counter() - t0, 1), log=log)


@torch.no_grad()
def morning(mk, vocab, dev, seed, tag, facts, first=None, corrected=(), changed=None, kept=None):
    """Ask every fact from a fresh start (empty notebook): D3's two forms, and the sixth form."""
    gen = torch.Generator(device=dev).manual_seed(99_000 + seed)
    slots = sorted(facts)
    qs = [(s, f, d3.SLOTS[s]["ask"][f]) for s in slots for f in (0, 1)]
    said = d3.converse(mk, vocab, dev, [[q for _, _, q in qs]], gen)[0]
    hit = [d3.has(a, facts[s]) for (s, _, _), a in zip(qs, said)]
    res = dict(SL1=round(100.0 * float(np.mean(hit)), 2), n=len(hit))
    if corrected:
        idx = [i for i, (s, _, _) in enumerate(qs) if s in corrected]
        res["SL3_newest"] = round(100.0 * float(np.mean([hit[i] for i in idx])), 2)
        res["SL3_first"] = round(100.0 * float(np.mean([d3.has(said[i], first[qs[i][0]]) for i in idx])), 2)
    if changed is not None:
        idx_c = [i for i, (s, _, _) in enumerate(qs) if s in changed]
        idx_k = [i for i, (s, _, _) in enumerate(qs) if s in kept]
        res["SL4_changed"] = round(100.0 * float(np.mean([hit[i] for i in idx_c])), 2)
        res["SL4_kept"] = round(100.0 * float(np.mean([hit[i] for i in idx_k])), 2)
    q6 = [MORE_ASK[s][1] for s in slots]
    said6 = d3.converse(mk, vocab, dev, [q6], gen)[0]
    res["SL1b"] = round(100.0 * float(np.mean([d3.has(a, facts[s]) for s, a in zip(slots, said6)])), 2)
    res["examples"] = [dict(q=q, said=a, want=facts[s]) for (s, _, q), a in list(zip(qs, said))[:6]]
    print(f"[{tag}] " + json.dumps({k: v for k, v in res.items() if k != "examples"}), flush=True)
    return res


def short_tests(F, net, mk, vocab, dev, seed, tag):
    fx = d3.fact_tests(F, mk, vocab, dev, seed, tag)
    od = d3.old_skills(net, mk, vocab, dev, seed, tag)
    return dict(FT1_held_d0=fx["FT1_held_d0"], FT2_newest=fx["FT2_newest"], FT4_dont_know=fx["FT4_dont_know"],
                old=od)


def run(seed):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, vocab, lr0, mk, start = load_start(seed, dev)
    F = d3.Facts(vocab)
    NL, _ = rm.vocab_ids(vocab)
    s0 = copy.deepcopy(net.state_dict())
    out = dict(seed=seed, start=start, lr=lr0, sleep_updates=SLEEP, owners=[])
    print(f"{time.strftime('%H:%M:%S')} D4 s{seed}: from {start}, lr {lr0}", flush=True)
    out["before"] = short_tests(F, net, mk, vocab, dev, seed, f"s{seed} before sleep")
    for o in range(OWNERS):
        ow = make_owner(F, seed, o)
        net.load_state_dict(s0)
        rec = dict(owner=o, facts={str(k): v for k, v in ow["final"].items()}, corrected=ow["corrected"],
                   made=ow["made"])
        rec["before"] = morning(mk, vocab, dev, seed, f"s{seed} owner {o} before", ow["final"], ow["first"],
                                ow["corrected"])
        rng = np.random.default_rng([seed, o, 99])
        runs = transcript(F, rng, ow["first"], {s: ow["final"][s] for s in ow["corrected"]})
        rec["sleep"] = sleep(net, F, NL, ow["final"], runs, seed, o, 1, SLEEP, lr0, dev)
        rec["morning"] = morning(mk, vocab, dev, seed, f"s{seed} owner {o} morning", ow["final"], ow["first"],
                                 ow["corrected"])
        rec["after"] = short_tests(F, net, mk, vocab, dev, seed, f"s{seed} owner {o} after sleep")
        if o < 2:
            d2 = day_two(F, seed, o, ow["final"])
            kept = [s for s in ow["final"] if s not in d2["changed"]]
            runs2 = transcript(F, np.random.default_rng([seed, o, 98]), {},
                               {s: d2["final"][s] for s in d2["changed"]})
            rec["day2"] = dict(changed=d2["changed"], facts={str(k): v for k, v in d2["final"].items()})
            rec["day2"]["sleep"] = sleep(net, F, NL, {s: d2["final"][s] for s in d2["changed"]}, runs2, seed, o, 2,
                                         SLEEP, lr0, dev)
            rec["day2"]["morning"] = morning(mk, vocab, dev, seed, f"s{seed} owner {o} day 2 morning", d2["final"],
                                             changed=d2["changed"], kept=kept)
            rec["day2"]["after"] = short_tests(F, net, mk, vocab, dev, seed, f"s{seed} owner {o} after day 2")
        if o == 0:
            rec["more_or_less"] = {}
            for n in EXTRA:
                net.load_state_dict(s0)
                sleep(net, F, NL, ow["final"], runs, seed, o, 1, n, lr0, dev)
                rec["more_or_less"][str(n)] = morning(mk, vocab, dev, seed, f"s{seed} owner 0, {n} updates",
                                                      ow["final"], ow["first"], ow["corrected"])
        out["owners"].append(rec)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"H_s{seed}.json").write_text(json.dumps(out, indent=1))
    print("exit=0", flush=True)
    return 0


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    F = d3.Facts(vocab)
    forms = [q for sleep_forms, morning_form in MORE_ASK for q in sleep_forms + [morning_form]]
    bad = [q for q in forms if (np.asarray(vocab.encode(q)) == vocab.other).any()]
    d3_forms = {q for s in d3.SLOTS for q in s["ask"]}
    sixth_ok = all(m not in sf and m not in d3_forms for sf, m in MORE_ASK)
    say("1. new question forms spelled in the networks' symbols, new, and the sixth never slept on",
        not bad and not (set(q for sf, _ in MORE_ASK for q in sf) & d3_forms) and sixth_ok and len(MORE_ASK) == 8,
        f"({len(forms)} forms; misspelt {bad})")
    ow = make_owner(F, 1, 0)
    say("2. an owner's day: eight facts, two made-up words, three corrections that differ",
        len(ow["final"]) == 8 and len(ow["made"]) == 2 and len(ow["corrected"]) == 3 and
        all(ow["final"][s] != ow["first"][s] for s in ow["corrected"]),
        f"(first {ow['first']}; corrected {ow['corrected']} -> {[ow['final'][s] for s in ow['corrected']]})")
    others = [make_owner(F, 1, o)["final"] for o in range(1, OWNERS)]
    say("   owners differ", all(f != ow["final"] for f in others))
    runs = transcript(F, np.random.default_rng(5), ow["first"], {s: ow["final"][s] for s in ow["corrected"]})
    rows = sleep_batch(F, ow["final"], runs, 1, 0, 1, 0)
    txt = [vocab.decode(r[r >= 0]) if hasattr(vocab, "decode") else "" for r in rows]
    newest_ok = all(any(F.ans(s, ow["final"][s]) in t for t in txt) for s in ow["final"]) if any(txt) else True
    say("3. a sleep batch: 128 runs, practice records at the newest values, replays, D3's rows",
        len(rows) == d3.BATCH and len(runs) == 3 and newest_ok, f"(transcript runs {len(runs)}; first run "
        f"{' | '.join(q + ' -> ' + a for q, a in runs[0])})")
    if dev == "cuda":
        net, vocab2, lr0, mk, start = load_start(1, dev)
        NL, _ = rm.vocab_ids(vocab2)
        r = sleep(net, F, NL, ow["final"], runs, 1, 0, 1, 2, lr0, dev)
        m = morning(mk, vocab2, dev, 1, "check", ow["final"], ow["first"], ow["corrected"])
        say("4. the starting network loads, two sleep updates run, a morning test runs",
            r["log"] and r["log"][-1]["train_bits"] is not None and math.isfinite(r["log"][-1]["train_bits"]),
            f"(from {start}; bits {r['log'][-1]['train_bits']}; e.g. '{m['examples'][0]['q']}' -> "
            f"'{m['examples'][0]['said']}')")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for f in sorted(OUT.glob("H_s*.json")):
        r = json.loads(f.read_text())
        rows[r["seed"]] = r
    L = ["D4: SLEEP (d4_sleep.py; pass_marks_d4_sleep.txt). H after told-fact practice; each owner's eight facts slept "
         f"on for {SLEEP} updates (48 practice records, 16 transcript replays, 64 of D3's rows each), then asked with an "
         "empty notebook. Four owners a seed.",
         f"{'seed':>4s} {'start':28s} | {'SL1 before':>10s} {'SL1':>6s} {'SL1b':>6s} | {'SL3 new':>7s} {'first':>6s} | "
         f"{'kept':>6s} {'changed':>7s} | {'FT1 d0 bef/aft':>14s} | {'rest% bef/aft':>13s} {'T1% bef/aft':>12s} "
         f"{'bits bef/aft':>13s}"]
    marks = {k: [] for k in PRED}
    for seed in sorted(rows):
        r = rows[seed]
        ows = r["owners"]
        b4 = r["before"]
        sl1 = float(np.mean([o["morning"]["SL1"] for o in ows]))
        sl1_0 = float(np.mean([o["before"]["SL1"] for o in ows]))
        sl1b = float(np.mean([o["morning"]["SL1b"] for o in ows]))
        new = float(np.mean([o["morning"]["SL3_newest"] for o in ows]))
        fst = float(np.mean([o["morning"]["SL3_first"] for o in ows]))
        d2 = [o["day2"]["morning"] for o in ows if "day2" in o]
        kept = float(np.mean([d["SL4_kept"] for d in d2])) if d2 else float("nan")
        chg = float(np.mean([d["SL4_changed"] for d in d2])) if d2 else float("nan")
        ft1_a = float(np.mean([o["after"]["FT1_held_d0"] for o in ows]))
        od_a = {k: float(np.mean([o["after"]["old"][k] for o in ows])) for k in
                ("names_subject_from_rest", "follow_up_names_subject", "held_out_bits")}
        ob = b4["old"]
        L.append(f"{seed:4d} {r['start']:28s} | {sl1_0:10.1f} {sl1:6.1f} {sl1b:6.1f} | {new:7.1f} {fst:6.1f} | "
                 f"{kept:6.1f} {chg:7.1f} | {b4['FT1_held_d0']:6.1f}/{ft1_a:<7.1f} | "
                 f"{ob['names_subject_from_rest']:5.1f}/{od_a['names_subject_from_rest']:<7.1f} "
                 f"{ob['follow_up_names_subject']:5.1f}/{od_a['follow_up_names_subject']:<6.1f} "
                 f"{ob['held_out_bits']:6.3f}/{od_a['held_out_bits']:<6.3f}")
        mol = ows[0].get("more_or_less", {})
        if mol:
            L.append("     first owner, SL1 by sleep length: " + ", ".join(
                f"{n} updates {mol[n]['SL1']:.1f}" for n in sorted(mol, key=int)) + f", {SLEEP} updates "
                f"{ows[0]['morning']['SL1']:.1f}")
        marks["SL1"].append(sl1 >= 80.0)
        marks["SL2"].append(od_a["names_subject_from_rest"] >= ob["names_subject_from_rest"] - 3.0 and
                            od_a["follow_up_names_subject"] >= ob["follow_up_names_subject"] - 3.0 and
                            od_a["held_out_bits"] <= ob["held_out_bits"] + 0.05)
        marks["SL3"].append(new >= 80.0 and fst <= 5.0)
        marks["SL4'"].append(kept >= 70.0 and chg >= 80.0)
        marks["SL5"].append(ft1_a >= b4["FT1_held_d0"] - 10.0)
    names = {"SL1": "SL1 (the day's facts next morning, empty notebook, >= 80%)",
             "SL2": "SL2 (old skills within 3 points, held-out bits within 0.05)",
             "SL3": "SL3 (corrected: newest >= 80%, first <= 5%)",
             "SL4'": "SL4' (two days: facts left alone >= 70%, changed >= 80%)",
             "SL5": "SL5 (a fact told after sleep: FT1 d0 within 10 points of before)"}
    for k, nm in names.items():
        got = marks[k]
        res = "PASS" if got and all(got) else ("FAIL" if got else "not run")
        L.append(f"{nm}: {res} {got} (prediction {PRED[k]}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return run(o.seed)


if __name__ == "__main__":
    sys.exit(main())

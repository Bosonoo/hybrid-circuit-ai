"""CF3: conversation and uninterrupted mixed-fact sessions, evaluation only."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cg_hold_revision as rev
import cg_native_facts as cf
import d3_facts as d3
import turns

rm, an, talk = cf.rm, d3.an, cf.talk
OUT = HERE / "results" / "cg_stream_check"
N = 128


class Backbone:
    """Use the same replay engine for CF1's unmodified step and the R1 step."""
    def __init__(self, net, arm, dev):
        self.base, self.native, self.dev = net, arm == "M", dev
        self.logits, self.start = net.logits, net.start

    def transition(self, state, ch, mask, p):
        if self.native:
            log_dt = torch.log(state["pend"].float() + 1.)
            new = self.base._char_heard(state, ch, log_dt, 4, talk.CHAR_S / 4, p)
            new["pend"] = torch.zeros_like(state["pend"])
        else:
            new = self.base.char(state, ch)
        return {k: torch.where(mask.view(-1, *([1] * (v.ndim - 1))), v, state[k]) for k, v in new.items()}


def load_snapshot(arm, seed, variant, dev):
    if variant == "fresh":
        net, vocab, _ = cf.load(arm, seed, dev, cf.ckpt(arm, seed))
        return Backbone(net, arm, dev), vocab
    data = cf.weights(cf.WORK / f"cf1r_{arm}_s{seed}.pt")
    assert data["arm"] == arm and data["seed"] == seed
    rm.set_data("turns12")
    vocab = cf.CachedVocab(rm.vocab_of_text())
    base = (cf.native.build_net(vocab.size, seed, dev, rev="v2c") if arm == "M"
            else rm.build("H", vocab, seed, dev))
    core = rev.HoldingCore(base, arm, vocab, dev)
    core.load_state_dict(data["model"], strict=True)
    return core.eval(), vocab


def pct(values):
    return 100 * sum(bool(x) for x in values) / len(values)


@torch.no_grad()
def conversation(mk, vocab, dev, seed):
    """Mirror eval_m3v2 with a shared maker, unrounded scores and no transcript."""
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    pairs = [q for q in tests if q["set"] == "new pairing"]
    new = [q for q in tests if q["set"] == "new subject"]
    follows = [q for q in pairs if q.get("cat") in turns.FOLLOW]
    new_follows = [q for q in new if q.get("cat") in turns.FOLLOW]
    ans = [q["answer"] for q in pairs]
    own = rm.char_bits(mk, vocab, [q["q"] for q in pairs], ans, dev)
    other = rm.char_bits(mk, vocab, [q["other_subject_q"] for q in pairs], ans, dev)
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)

    def naming(items, got):
        return pct([an.mentions(reply, q["words"]) for reply, q in zip(got, items)])

    def follow(items, key):
        st = mk(len(items))
        rm.feed_question(st, vocab, [q[key] for q in items], dev, 0)
        rm.say(st, vocab, dev, gen)
        rm.next_turn(st, vocab, [turns.FOLLOW[q["cat"]][q["pattern"]] for q in items], dev)
        return naming(items, [a for a, _ in rm.say(st, vocab, dev, gen)])

    def real(answers):
        import re
        words = [w for a in answers for w in re.findall(r"[a-z']+", a.lower())]
        return pct([w in known for w in words]) if words else 0.

    import re
    known = set(re.findall(r"[a-z']+", d3.split_text(d3.load_text(rm.TEXT))[0].lower()))
    qs = [q["q"] for q in pairs]
    got = rm.generate(mk, vocab, qs, dev, gen)
    ctl = rm.generate(mk, vocab, [q["other_subject_q"] for q in pairs], dev, gen)
    novel = rm.generate(mk, vocab, [q["q"] for q in new], dev, gen)
    scores = dict(M1=pct([a.sum() < b.sum() for a, b in zip(own, other)]),
                  M2=naming(pairs, got), M2_ctrl=naming(pairs, ctl), C1=real(got),
                  new_subj=naming(new, novel), T1=follow(follows, "other_pattern_q"),
                  T1_ctrl=follow(follows, "other_subject_q"), T1_new=follow(new_follows, "other_pattern_q"))
    by_q = {q["q"]: q["words"] for q in an.all_questions()}
    st = mk(16)
    rounds, first, finished = [], [], []
    for rd in range(5):
        hits = []
        for j, question in enumerate(rm.SESSION):
            if not rd and not j:
                rm.feed_question(st, vocab, [question] * 16, dev, 0)
            else:
                rm.next_turn(st, vocab, [question] * 16, dev)
            replies = rm.say(st, vocab, dev, gen)
            if not rd:
                first.extend(a for a, _ in replies)
                finished.extend(end for _, end in replies)
            if question in by_q:
                hits.extend(an.mentions(a, by_q[question]) for a, _ in replies)
        rounds.append(pct(hits))
    fresh = []
    for question in rm.SESSION:
        if question in by_q:
            replies = rm.generate(mk, vocab, [question] * 16, dev, gen)
            fresh.extend(an.mentions(a, by_q[question]) for a in replies)
    scores.update(rounds=rounds, loops=pct([rm.loops(a) for a in first]), S1_words=real(first),
                  S1_fin=pct(finished), S2_fresh=pct(fresh))
    g = torch.Generator(device=dev).manual_seed(9100 + seed)
    scores["pause"] = naming(pairs, rm.generate(mk, vocab, qs, dev, g, sil=3000))
    return scores


def plan(f, seed):
    """The prompts and independent scoring keys never contain model answers."""
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    fillers = [q["q"] for q in tests if q["set"] == "new pairing"]
    rng = np.random.default_rng(97100 + seed)
    rand = lambda n: int(rng.integers(n))
    people = []
    for _ in range(N):
        order = rng.permutation(8).tolist()[:6]
        first, used = {}, set()
        def draw(s):
            pool = "held" if order.index(s) < 3 else "made"
            for _ in range(200):
                v = f.value(rng, s, pool)
                if v.lower() not in used:
                    used.add(v.lower())
                    return v
            raise ValueError("No distinct value")
        for s in order:
            first[s] = draw(s)
        prompts = [f.tell(s, first[s], rand(2)) for s in order]
        final = dict(first)
        for s in rng.permutation(order).tolist()[:2]:
            prompts.append(fillers[rand(len(fillers))])
            final[s] = draw(s)
            prompts.append(f.correct(s, final[s], rand(2), rand(2)))
        prompts.extend(fillers[rand(len(fillers))] for _ in range(12))
        audit = rng.permutation(8).tolist()
        prompts.extend(f.ask(s, rand(2)) for s in audit)
        people.append(dict(prompts=prompts, first=first, final=final, audit=audit))
    return people


def score(people, answers):
    known, new, stale, kept, unknown, all_ok, exact, perfect = ([] for _ in range(8))
    assert len(answers) == 8 and all(len(a) == len(people) for a in answers)
    for i, p in enumerate(people):
        right, whole = [], []
        for j, s in enumerate(p["audit"]):
            a = answers[j][i]
            if s in p["final"]:
                v = p["final"][s]
                target = d3.Facts.ans(s, v)
                named = d3.has(a, v)
                known.append(named)
                obsolete = False
                if v != p["first"][s]:
                    obsolete = d3.has(a, p["first"][s])
                    new.append(named)
                    stale.append(obsolete)
                else:
                    kept.append(named)
                right.append(named and not obsolete)
            else:
                target = d3.UNKNOWN
                unknown.append(d3.idk(a))
                right.append(d3.idk(a))
            exact.append(a == target)
            whole.append(a == target)
        all_ok.append(all(right))
        perfect.append(all(whole))
    return dict(known=pct(known), newest=pct(new), stale=pct(stale), kept=pct(kept), unknown=pct(unknown),
                all_eight=pct(all_ok), exact_answers=pct(exact), exact_sessions=pct(perfect), n=len(people))


@torch.no_grad()
def session(mk, vocab, dev, arm, seed):
    people = plan(d3.Facts(vocab), seed)
    st, answers = mk(N), []
    gen = torch.Generator(device=dev).manual_seed(220000 + seed)
    for j in range(30):
        prompts = [p["prompts"][j] for p in people]
        if j == 0:
            rm.feed_question(st, vocab, prompts, dev, 0)
        else:
            rm.next_turn(st, vocab, prompts, dev, 3000 if j == 22 and arm == "M" else 50)
        replies = rm.say(st, vocab, dev, gen)
        if j >= 22:
            answers.append([a for a, _ in replies])
    return score(people, answers)


def marks(row):
    a, b = row["conversation"], row["session"]
    return dict(M1=a["M1"] >= 75, M2=a["M2"] >= max(50, 3 * a["M2_ctrl"]), C1=a["C1"] >= 90,
                T1=a["T1"] >= max(50, 3 * a["T1_ctrl"]), S1=min(a["S1_words"], a["S1_fin"]) >= 90,
                S2=a["rounds"][0] >= .5 * a["S2_fresh"], loops=a["loops"] <= 10,
                long=a["rounds"][4] >= 50, new=a["new_subj"] >= 50, pause=a["pause"] >= a["M2"] - 5,
                known=b["known"] >= 85, newest=b["newest"] >= 90, stale=b["stale"] <= 5,
                kept=b["kept"] >= 90, unknown=b["unknown"] >= 80, all8=b["all_eight"] >= 50)


def digest():
    lines = ["CF3. Fresh CF1 and R1. One model per run. Percentages rounded for display.",
             "A: M1 M2/control C1 T1/control S1 words/finished S2 in/fresh loops round5 novel 60s",
             "B: known newest stale kept unknown all8 exact-answers exact-sessions (128 sessions)",
             "For B the circuit pauses 60 s before question 1. H pauses 1 s. Both get 60 s on A."]
    for arm in cf.ARMS:
        previous = None
        for v in ("fresh", "r1"):
            if v == "r1" and not (OUT / v).exists():
                continue
            rows = cf.complete(OUT / v, arm, ["session", "conversation"])
            lines.append(f"\n{arm} {v}")
            for r in rows:
                a, b = r["conversation"], r["session"]
                av = [a[k] for k in ("M1", "M2", "M2_ctrl", "C1", "T1", "T1_ctrl", "S1_words", "S1_fin")]
                av.extend([a["rounds"][0], a["S2_fresh"], a["loops"], a["rounds"][4], a["new_subj"], a["pause"]])
                bv = [b[k] for k in ("known", "newest", "stale", "kept", "unknown", "all_eight",
                                      "exact_answers", "exact_sessions")]
                for label, values in (("A", av), ("B", bv)):
                    lines.append(f"{arm}{r['seed']} {label} " + " ".join(f"{x:.2f}" for x in values))
            predicted = {"M1", "M2", "C1", "S1", "S2", "loops"}
            if arm == "M":
                predicted.update(["long", "pause"])
            else:
                predicted.update(["T1", "new"])
            no_pred = {"known", "newest", "stale", "kept"}
            if arm == "H":
                no_pred.add("long")
            if v == "r1":
                no_pred.add("unknown")
            for line in cf.verdicts(rows, marks, predicted):
                lines.append(line.split(" predicted")[0] if line.split()[0] in no_pred else line)
            if previous:
                gains = [r["session"]["known"] - p["session"]["known"] for r, p in zip(rows, previous)]
                lines.append("Known gains vs fresh: " + " ".join(f"{d:+.2f}" for d in gains)
                             + (" (predicted >=30)" if min(gains) >= 30 else " (wrong prediction, expected >=30)"))
            previous = rows
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)


@torch.no_grad()
def check(args, dev):
    for arm in cf.ARMS:
        net, vocab, mk = cf.load(arm, 1, dev)
        candidate = rev.factory(Backbone(net, arm, dev), args.graph)(3)
        ref = mk(3)
        for st in (ref, candidate):
            rm.feed_question(st, vocab, ["A?", "B test?", "C here?"], dev, 0)
            rm.next_turn(st, vocab, ["What?", "Where?", "Why?"], dev, 50)
        assert torch.allclose(candidate.logits(), ref.logits(), atol=1e-4, rtol=1e-4)
    f = d3.Facts(vocab)
    for seed in cf.SEEDS:
        people = plan(f, seed)
        assert people == plan(f, seed)
        for p in people:
            first, final = p["first"], p["final"]
            assert len(set(p["audit"])) == 8 and len(first) == 6 and len(p["prompts"]) == 30
            assert sum(v.lower() in f.made for v in final.values()) == 3
            assert sum(first[s] != v for s, v in final.items()) == 2
            assert len(set(final.values()) | set(first.values())) == 8
            assert all(p["prompts"][j].startswith(("No, ", "Actually, ")) for j in (7, 9))
            assert all(p["prompts"][22+i] in d3.SLOTS[s]["ask"] for i, s in enumerate(p["audit"]))
        def synthetic(key):
            return [[f.ans(s, p[key][s]) if s in p[key] else d3.UNKNOWN
                     for p in people for s in [p["audit"][j]]] for j in range(8)]
        good = score(people, synthetic("final"))
        bad = score(people, synthetic("first"))
        assert good["all_eight"] == good["exact_sessions"] == 100 and good["stale"] == 0
        assert bad["stale"] == 100 and bad["newest"] == bad["all_eight"] == 0
        assert bad["kept"] == bad["unknown"] == 100
    print("CF3 check PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", choices=cf.SEEDS, type=int, default=1)
    ap.add_argument("--arm", choices=cf.ARMS, default="M")
    ap.add_argument("--variant", choices=("fresh", "r1"), default="fresh")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    a = ap.parse_args()
    if a.cmd == "digest":
        digest()
    elif a.cmd == "check":
        check(a, cf.setup(a))
    else:
        d = cf.setup(a)
        path = OUT / a.variant / f"{a.arm}_s{a.seed}.json"
        if path.exists():
            raise FileExistsError("already scored")
        t0 = time.perf_counter()
        model, voc = load_snapshot(a.arm, a.seed, a.variant, d)
        make = rev.factory(model, a.graph)
        result = dict(arm=a.arm, seed=a.seed, variant=a.variant, graph=a.graph,
                      conversation=conversation(make, voc, d, a.seed),
                      session=session(make, voc, d, a.arm, a.seed))
        result["seconds"] = round(time.perf_counter() - t0, 1)
        cf.write_json(result, path)
        print("Saved", a.variant, a.arm, a.seed)

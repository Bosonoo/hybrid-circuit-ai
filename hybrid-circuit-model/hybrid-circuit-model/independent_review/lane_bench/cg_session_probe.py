"""CF5. Inspect the frozen R1 conversation without changing any input or reply."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_stream_check as stream
from cg_stream_check import cf, d3, rev, rm

OUT = HERE / "results" / "cg_session_probe"
STEPS = (0, 1, 2, 3, 4, 5, 7, 9)
MISSES = ("miss_write", "miss_later", "miss_select", "miss_reply")
KEYS = ("known", "write", "after_changes", "after_chatter", "query", "selected", "ready",
        "spelled", "lost", "success", *MISSES, "no_spell", "unknown", "empty",
        "unknown_selected", "unknown_ready", "declined")


def write_order(person):
    order = list(person["first"])
    for j in (7, 9):
        match = [s for s, v in person["final"].items()
                 if v != person["first"][s] and person["prompts"][j] in {
                     d3.Facts.correct(s, v, a, b) for a in (0, 1) for b in (0, 1)}]
        assert len(match) == 1
        order.append(match[0])
    assert len(order) == 8 and order[6] != order[7]
    return order


class Inspection:
    """Independent scoring arrays. The network is never passed any of these."""
    def __init__(self, core, vocab, people):
        n = len(people)
        self.latest = np.full((n, rev.FIELDS), -1, dtype=np.int32)
        labels = np.full((n, rev.FIELDS, rev.LETTERS + 1), -1, dtype=np.int64)
        for i, p in enumerate(people):
            for j, s in zip(STEPS, write_order(p)):
                self.latest[i, s] = j
            for s, word in p["final"].items():
                assert self.latest[i, s] >= 0 and len(word) <= rev.LETTERS
                labels[i, s, :len(word)+1] = vocab.encode(word + ".")
        self.expect = core.code.cpu().numpy()[labels.clip(min=0)]
        self.ignore = labels < 0
        self.write = np.zeros_like(self.latest, dtype=bool)

    def inspect(self, state):
        filled = state["filled"].cpu().numpy()
        exact = (state["charges"].cpu().numpy() == self.expect).all(-1)
        return (exact | self.ignore).all(-1) & filled & (self.latest >= 0), ~filled

    def observe(self, j, state):
        intact, _ = self.inspect(state)
        self.write |= (self.latest == j) & intact
        if j == 9:
            self.changes = intact
        elif j == 21:
            self.chatter = intact


def outcome(known, write, changes, chatter, query, empty, selected, spelled, success):
    flags = {k: 0 for k in KEYS}
    if known:
        flags.update(known=1, write=write, after_changes=changes, after_chatter=chatter, query=query,
                     selected=selected, ready=query and selected, spelled=spelled, lost=write and not query,
                     success=success)
        if not success:
            if not query:
                flags["miss_later" if write else "miss_write"] = 1
            elif not selected:
                flags["miss_select"] = 1
            else:
                flags["miss_reply"] = 1
                flags["no_spell"] = not spelled
    else:
        flags.update(unknown=1, empty=empty, unknown_selected=selected,
                     unknown_ready=empty and selected, declined=success)
    return {k: int(v) for k, v in flags.items()}


def validate(t):
    assert t["known"] == t["success"] + sum(t[k] for k in MISSES)
    assert t["miss_later"] <= t["lost"] <= t["write"]
    assert t["miss_write"] <= t["known"] - t["write"]
    assert t["no_spell"] <= t["miss_reply"] <= t["ready"] <= min(t["query"], t["selected"])
    assert t["unknown_ready"] <= min(t["empty"], t["unknown_selected"]) <= t["unknown"]


class WatchReply:
    """Read the spelling flag after each step, also if a later step clears it."""
    def __init__(self, stepper):
        self.stepper = stepper
        self.fired = torch.zeros_like(stepper.st["played"])

    @property
    def st(self):
        return self.stepper.st

    def probs(self):
        return self.stepper.probs()

    def feed(self, ch, mask=None):
        self.stepper.feed(ch, mask)
        self.fired |= self.st["played"]


@torch.no_grad()
def observe(core, vocab, a):
    people = stream.plan(d3.Facts(vocab), a.seed)
    probe = Inspection(core, vocab, people)
    n, dev = len(people), core.dev
    st = rev.factory(core, a.graph)(n)
    gen = torch.Generator(device=dev).manual_seed(220000 + a.seed)
    answers, total = [], Counter()
    fields = [Counter() for _ in range(rev.FIELDS)]
    sessions = np.ones(n, dtype=bool)
    ready = np.ones(n, dtype=bool)
    for j in range(30):
        qs = [p["prompts"][j] for p in people]
        if j == 0:
            rm.feed_question(st, vocab, qs, dev, 0)
        else:
            rm.next_turn(st, vocab, qs, dev, 3000 if j == 22 and a.arm == "M" else 50)
        if j >= 22:
            current, empty = probe.inspect(st.st)
            chosen = st.st["active"].tolist()
        monitor = WatchReply(st) if j >= 22 else st
        replies = rm.say(monitor, vocab, dev, gen)
        if j in STEPS or j == 21:
            probe.observe(j, st.st)
        if j < 22:
            continue
        answers.append([x for x, _ in replies])
        fired = monitor.fired.tolist()
        for i, (p, (reply, _)) in enumerate(zip(people, replies)):
            s = p["audit"][j-22]
            known = s in p["final"]
            if known:
                v = p["final"][s]
                stale = v != p["first"][s] and d3.has(reply, p["first"][s])
                success = d3.has(reply, v) and not stale
            else:
                success = d3.idk(reply)
            flags = outcome(known, probe.write[i, s], probe.changes[i, s], probe.chatter[i, s],
                            current[i, s], empty[i, s], chosen[i] == s, fired[i], success)
            sessions[i] &= bool(success)
            ready[i] &= bool(flags["ready"] or flags["unknown_ready"])
            total.update(flags)
            fields[s].update(flags)
    audit = stream.score(people, answers)
    assert 100 * int(sessions.sum()) / n == audit["all_eight"]
    for t in fields + [total]:
        validate(t)
    return dict(total=total, fields=fields, all_ready=int(ready.sum()), all_right=int(sessions.sum()),
                both=int((sessions & ready).sum()), score=audit)

def marks(row):
    t = row["total"]
    wrong = t["known"] - t["success"]
    return dict(L0=row["score"] == row["original"] and t["known"] == 768 and t["unknown"] == 256,
                L1=100 * t["write"] >= 95 * t["known"],
                L2=t["write"] > 0 and 100 * t["lost"] <= 2 * t["write"],
                L3=100 * t["selected"] >= 95 * t["known"],
                L4=wrong > 0 and 100 * t["miss_reply"] >= 75 * wrong,
                L5=t["miss_reply"] > 0 and 100 * t["no_spell"] >= 75 * t["miss_reply"])


def run(args, dev):
    path = OUT / f"{args.arm}_s{args.seed}.json"
    if path.exists():
        raise FileExistsError("Already inspected this session set")
    ref = json.loads((stream.OUT / "r1" / path.name).read_text(encoding="utf-8"))
    assert (ref["arm"], ref["seed"], ref["graph"], ref["variant"]) == (args.arm, args.seed, args.graph, "r1")
    start = time.perf_counter()
    core, vocab = stream.load_snapshot(args.arm, args.seed, "r1", dev)
    data = observe(core, vocab, args)
    row = dict(arm=args.arm, seed=args.seed, graph=args.graph, original=ref["session"],
               seconds=round(time.perf_counter() - start, 2), **data)
    cf.write_json(row, path)
    print(path.name, marks(row))


def digest():
    lines = ["CF5: counts from the same 128 R1 sessions per seed. No extra trials.",
             "Known (768): write, after changes, after chatter, at query, selected, ready, spelled,",
             "lost from write, success, four error classes, reply errors without spelling.",
             "Unknown (256): empty, selected, ready, declined. Sessions: ready, right, both.",
             "L4/L5 with zero eligible cases are unconfirmed, not evidence of a problem."]
    for arm in cf.ARMS:
        rows = cf.complete(OUT, arm, ["score", "original", "total", "fields"])
        for r in rows:
            t = r["total"]
            validate(t)
            nums = [t[k] for k in KEYS if k not in ("known", "unknown")]
            nums += [r[k] for k in ("all_ready", "all_right", "both")]
            lines.append(f"{arm}{r['seed']} " + " ".join(str(x) for x in nums))
        wanted = {"L0", "L1", "L2", "L3"}
        if arm == "M":
            wanted.update(("L4", "L5"))
        lines.extend(cf.verdicts(rows, marks, wanted))
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)


@torch.no_grad()
def check(args, dev):
    for arm in cf.ARMS:
        core, vocab = rev.build(arm, 1, dev, None)
        f = d3.Facts(vocab)
        people = stream.plan(f, 1)
        for p in people:
            for j, s in enumerate(write_order(p)[:6]):
                assert p["prompts"][j] in [f.tell(s, p["first"][s], i) for i in (0, 1)]
        probe = Inspection(core, vocab, people)
        assert set(np.unique(probe.latest)) == set(STEPS) | {-1}
        st = core.start(len(people))
        intact, empty = probe.inspect(st)
        assert not intact.any() and empty.all()
        st["charges"].copy_(torch.as_tensor(probe.expect, device=dev))
        st["filled"].copy_(torch.as_tensor(probe.latest >= 0, device=dev))
        intact, _ = probe.inspect(st)
        assert np.array_equal(intact, probe.latest >= 0)
        for j in STEPS:
            probe.observe(j, st)
        assert np.array_equal(probe.write, intact)
        for i in (0, 1, 2):
            s = next(iter(people[i]["final"]))
            k = len(people[i]["final"][s])
            if i == 0:
                st["charges"][i, s, 0].fill_(.5)
            elif i == 1:
                st["charges"][i, s, k].fill_(.5)
            else:
                st["filled"][i, s] = False
            assert not probe.inspect(st)[0][i, s]
        assert probe.inspect(st)[0].sum() == len(people) * 6 - 3
        # A monitored step must not replace, mutate or bypass the underlying stepper.
        mk = rev.factory(core, args.graph)
        a, b = mk(3), mk(3)
        watch = WatchReply(b)
        for ch in vocab.encode("A: Test.\n"):
            token = torch.full((3,), int(ch), device=dev)
            a.feed(token)
            watch.feed(token)
            assert torch.equal(watch.probs(), a.probs())
        assert all(torch.equal(a.st[k], v) for k, v in b.st.items())
        print(arm, "position, code and monitoring checks passed")
    for i, (write, integrity, select) in enumerate(((0, 0, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1))):
        t = outcome(True, write, 1, 1, integrity, 0, select, False, False)
        validate(t)
        assert t[MISSES[i]] == 1 and t["no_spell"] == int(i == 3)
    u = outcome(False, 0, 0, 0, 0, 1, 1, 0, True)
    validate(u)
    assert u["unknown_ready"] == u["declined"] == 1 and u["known"] == 0
    print("CF5 accounting checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", type=int, choices=cf.SEEDS, default=1)
    ap.add_argument("--arm", choices=cf.ARMS, default="M")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    opts = ap.parse_args()
    if opts.cmd == "digest":
        digest()
    else:
        device = cf.setup(opts)
        if opts.graph and device != "cuda":
            raise ValueError("CUDA graph requested without CUDA")
        (check if opts.cmd == "check" else run)(opts, device)

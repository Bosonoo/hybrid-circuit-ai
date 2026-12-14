"""CF2: D4 sleep and all-fact replay from the CF1 fresh weights. See pass marks."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cg_native_facts as cf
import d3_facts as d3
import d4_sleep as d4

OUT = HERE / "results" / "cg_native_sleep"
SEEDS, WORK = cf.SEEDS, cf.WORK


def morning(mk, vocab, dev, seed, tag, facts, **kw):
    raw = d4.morning(mk, vocab, dev, seed, tag, facts, **kw)
    ns = dict(SL1=16, SL1b=8, SL3_newest=6, SL3_first=6, SL4_changed=8, SL4_kept=8)
    return {k: cf.percent(raw[k], ns[k]) for k in raw if k in ns}


def regression(f, net, mk, vocab, dev, seed, tag):
    net.eval()
    return dict(immediate=cf.immediate(f, mk, vocab, dev, seed),
                old=cf.old_skills(net, mk, vocab, dev, seed, tag))


def day_one(f, seed, owner):
    ow = d4.make_owner(f, seed, owner)
    runs = d4.transcript(f, np.random.default_rng([seed, owner, 99]), ow["first"],
                         {s: ow["final"][s] for s in ow["corrected"]})
    return ow, runs


def day_two(f, seed, owner, ow):
    d2 = d4.day_two(f, seed, owner, ow["final"])
    changed = {s: d2["final"][s] for s in d2["changed"]}
    kept = [s for s in ow["final"] if s not in changed]
    runs = d4.transcript(f, np.random.default_rng([seed, owner, 98]), {}, changed)
    return d2, changed, kept, runs


def run(args, dev):
    arm, seed = args.arm, args.seed
    path = OUT / f"{arm}_s{seed}.json"
    start = cf.ckpt(arm, seed)
    if not start.is_file() or cf.weights(start)["recipe"] != "fresh":
        raise ValueError("CF2 requires the completed fresh CF1 model")
    net, vocab, mk = cf.load(arm, seed, dev, start)
    f = d3.Facts(vocab)
    data = json.loads(path.read_text()) if path.exists() else dict(arm=arm, seed=seed, owners={})
    if "before" not in data:
        data["before"] = regression(f, net, mk, vocab, dev, seed, "before")
        cf.write_json(data, path)

    for o in range(4):
        rec = data["owners"].setdefault(str(o), {})
        prefix = f"cf2_{arm}_s{seed}_o{o}"
        ow, runs = day_one(f, seed, o)
        first = dict(first=ow["first"], corrected=ow["corrected"])
        if "prior" not in rec:
            net.load_state_dict(cf.weights(start)["model"])
            rec["prior"] = morning(mk, vocab, dev, seed, prefix, ow["final"], **first)
            cf.write_json(data, path)

        def night(label, initial, day, n, practise, transcripts, answers, score_kw, test_old):
            if label in rec:
                return
            tag = prefix + "_" + label
            net.load_state_dict(cf.weights(initial)["model"])

            def batch(u):
                return d4.sleep_batch(f, practise, transcripts, seed, o, day, u)

            stats = cf.train(net, vocab, dev, arm, seed, tag, n, batch, [seed, o, day, 31], args)
            if label == "one":
                cf.save(dict(model=net.state_dict(), arm=arm, seed=seed), WORK / (tag + ".pt"))
            result = dict(train=stats, morning=morning(mk, vocab, dev, seed, tag, answers, **score_kw))
            if test_old:
                result["after"] = regression(f, net, mk, vocab, dev, seed, tag)
            rec[label] = result
            cf.write_json(data, path)
            (WORK / (tag + ".resume.pt")).unlink(missing_ok=True)

        night("one", start, 1, 300, ow["final"], runs, ow["final"], first, True)
        if o < 2:
            d2, changed, kept, runs2 = day_two(f, seed, o, ow)
            selection = dict(changed=list(changed), kept=kept)
            for label, practise in (("changes", changed), ("replay", d2["final"])):
                night(label, WORK / (prefix + "_one.pt"), 2, 300, practise, runs2, d2["final"],
                      selection, True)
        if o == 0:
            for n in d4.EXTRA:
                night(f"extra{n}", start, 1, n, ow["final"], runs, ow["final"], first, False)
    data["summary"] = summary(data)
    cf.write_json(data, path)
    print(json.dumps(data["summary"]), flush=True)


def summary(row):
    owners = [row["owners"][str(o)] for o in range(4)]
    assert all(r["one"]["train"]["updates"] == 300 for r in owners)
    assert all(owners[0][f"extra{n}"]["train"]["updates"] == n for n in d4.EXTRA)
    assert all(r[k]["train"]["updates"] == 300 for r in owners[:2] for k in ("changes", "replay"))

    def avg(key_fn, n=4):
        # Match the Python 3.11 training machine's left-to-right additions
        # exactly when rebuilding its saved summaries on newer interpreters.
        total = 0.0
        for record in owners[:n]:
            total += key_fn(record)
        return total / n

    out = {k: avg(lambda r: r["one"]["morning"][k])
           for k in ("SL1", "SL1b", "SL3_newest", "SL3_first")}
    out["prior"] = avg(lambda r: r["prior"]["SL1"])
    out["immediate"] = avg(lambda r: r["one"]["after"]["immediate"])
    out["old"] = {k: avg(lambda r: r["one"]["after"]["old"][k]) for k in cf.SKILL}
    for label in ("changes", "replay"):
        for key in ("SL4_kept", "SL4_changed"):
            out[label + "_" + key] = avg(lambda r: r[label]["morning"][key], 2)
    return out


def marks(row):
    s = summary(row)
    bef = row["before"]
    return {"SL1": s["SL1"] >= 80, "SL2": cf.retained(s["old"], bef["old"]),
            "SL3": s["SL3_newest"] >= 80 and s["SL3_first"] <= 5,
            "SL4'": s["changes_SL4_kept"] >= 70 and s["changes_SL4_changed"] >= 80,
            "SL5": s["immediate"] >= bef["immediate"] - 10,
            "SL4R": s["replay_SL4_kept"] >= 70 and s["replay_SL4_changed"] >= 80}


def digest():
    lines = ["CF2: empty-state recall after labelled practice. 4 owners per seed, 2 for day two.",
             "Paired day-two results are from the same day-one state. Decisions use counts.",
             "Order: before, morning, sixth form, corrected, obsolete, kept/changed (changes only),",
             "       kept/changed (replay all), then before/after immediate, held bits, rest, follow-up."]
    keys = ("prior", "SL1", "SL1b", "SL3_newest", "SL3_first", "changes_SL4_kept",
            "changes_SL4_changed", "replay_SL4_kept", "replay_SL4_changed")
    for arm in cf.ARMS:
        rows = cf.complete(OUT, arm, ("before", "owners", "summary"))
        for row in rows:
            s = summary(row)
            assert s == row["summary"]
            vals = [s[k] for k in keys]
            vals += [row["before"]["immediate"], s["immediate"]]
            for key in cf.SKILL:
                vals.extend([row["before"]["old"][key], s["old"][key]])
            lines.append(f"{arm}{row['seed']} " + " ".join(f"{x:6.3f}" for x in vals))
            r = row["owners"]["0"]
            curve = [r[k]["morning"]["SL1"] for k in ("extra100", "one", "extra600")]
            lines.append("   owner 0 at 100/300/600 updates: " + " ".join(f"{v:.2f}" for v in curve))
        expected = {"SL1", "SL3", "SL4R"}
        if arm == "H":
            expected.add("SL5")
        lines += cf.verdicts(rows, marks, expected)
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)


def check(args, dev):
    for arm in cf.ARMS:
        net, vocab, mk = cf.load(arm, 1, dev)
        f = d3.Facts(vocab)
        nl = cf.rm.vocab_ids(vocab)[0]
        for s, slot in enumerate(d3.SLOTS):
            forms = slot["ask"] + d4.MORE_ASK[s][0] + [d4.MORE_ASK[s][1]]
            assert len(set(forms)) == 6 and all(set(q) <= set(vocab.chars) for q in forms)
        for seed in SEEDS:
            for o in range(4):
                ow, runs = day_one(f, seed, o)
                assert len(ow["final"]) == 8 and len(ow["made"]) == 2
                assert sum(v != ow["first"][s] for s, v in ow["final"].items()) == 3
                if o < 2:
                    d2, changed, kept, runs2 = day_two(f, seed, o, ow)
                    assert len(changed) == len(kept) == 4 and not set(changed).intersection(kept)
                    assert all(ow["final"][s] != v for s, v in changed.items())
                    assert all(ow["final"][s] == d2["final"][s] for s in kept)
                    test = [d4.sleep_batch(f, p, runs2, seed, o, 2, 0) for p in (changed, d2["final"])]
                    assert all(len(batch) == 128 for batch in test)
                    assert any(not np.array_equal(x, y) for x, y in zip(*test))
        assert (d4.N_PRACTICE, d4.N_REPLAY, d3.BATCH // 2) == (48, 16, 64)
        rows = d4.sleep_batch(f, ow["final"], runs, seed, o, 1, 0)
        assert len(rows) == 128
        net.train()
        opt = torch.optim.Adam(net.parameters())
        size = args.chunk if arm == "M" else args.h_chunk
        loss = cf.update(net, opt, rows, nl, dev, 2, .0005, size, arm == "M" and not args.no_recompute)
        net.eval()
        # Check inference on a disposable, non-scored model without logging predictions.
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            m = morning(mk, vocab, dev, seed, "test", ow["final"], first=ow["first"],
                        corrected=ow["corrected"])
        assert set(m) == {"SL1", "SL1b", "SL3_newest", "SL3_first"}
        assert cf.percent(83.33, 6) == 100 * 5 / 6
        print(arm, "finite sleep update", round(loss, 5))
        del net, mk, opt
    print("CF2 check PASS")


if __name__ == "__main__":
    a = cf.parser().parse_args()
    if a.cmd == "digest":
        digest()
    elif a.cmd == "check":
        check(a, cf.setup(a))
    else:
        run(a, cf.setup(a))

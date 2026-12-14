"""L1 scoring. Never used by practice. All labelled scoring is downstream of generation."""
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import A, WORK, Codec, ans, load_json, save_json, words
from train import setup, clock
from speak import State, Stream, restore
from reserve import reword


def pct(v):
    return 100 * sum(v) / len(v) if len(v) else None


def has(reply, v):
    return bool(re.search(r"\b" + re.escape(v.lower()) + r"\b", reply.lower()))


def names(reply, line):
    return any(has(reply, v) for v in line["words"])


def refusal(a):
    return "don't know" in a.lower() or "do not know" in a.lower()


def whole(d, s, v):
    return d["unknown"] if v is None else ans(d, s).format(v=v)


def from_rest(model, lines):
    return model.live([line["q"] for line in lines])[0]


def conversation(model, p, examples):
    tests = p["test"]
    known = set(p["known"])
    base = [r for r in tests if r["set"] == "new pairing"]
    new = [r for r in tests if r["set"] == "new subject"]
    subset = [r for r in base if "follow" in r]
    newset = [r for r in new if "follow" in r]

    def follow(records, key):
        a, state, _ = model.live([row[key] for row in records])
        reply, _, aux = model.live([row["follow"] for row in records], state)
        return pct([names(y, x) for x, y in zip(records, reply)]), a, reply, aux

    replies, _, aux = model.live([r["q"] for r in base])
    ctl = model.live([r["other_subject_q"] for r in base])[0]
    fresh = from_rest(model, new)
    t1, a, f, info = follow(subset, "other_pattern_q")
    control = follow(subset, "other_subject_q")[0]
    newt = follow(newset, "other_pattern_q")[0]
    real = [w in known for y in replies for w in re.findall(r"[a-z']+", y.lower())]
    eligible = [r for r in p["tail"] if len(words(r[1])) < A and all(w in model.c.out for w in words(r[1]))]
    qs = [r[0] for r in eligible]
    refs = [r[1] for r in eligible]
    bits = sum(model.likelihood(qs, refs))
    length = sum(len(y) + 1 for y in refs)
    old = [names(y, x) for x, y in zip(base, replies) if "follow" in x]
    examples["follow"] = [[r["other_pattern_q"], first, r["follow"], last]
                          for r, first, last in list(zip(subset, a, f))[:6]]
    examples["new"] = [[r["q"], y] for r, y in list(zip(new, fresh))[:5]]
    examples["from_rest"] = [[x["q"], y] for x, y in list(zip(base, replies))[:6]]
    small = [r for r in tests if r["set"] == "small talk new"]
    examples["small"] = [[r["q"], y] for r, y in zip(small, from_rest(model, small))]
    return dict(pairs=len(base), new_n=len(new), paired_n=len(subset), novel_follow_n=len(newset),
                M2=pct([names(a, q) for a, q in zip(replies, base)]),
                M2_ctrl=pct([names(a, q) for a, q in zip(ctl, base)]),
                M2_paired=pct(old), C1=pct(real) or 0., words=len(real),
                new=pct([names(a, q) for a, q in zip(fresh, new)]), T1=t1, T1_ctrl=control, T1_new=newt,
                complete=pct(aux["finished"]), follow_complete=pct(info["finished"]),
                exact_reference=pct([a == q["answer"] for a, q in zip(replies, base)]),
                bpc=bits / length, held=len(refs), tail=len(p["tail"]), chars=length)


def short_line(model, d, panel, overlap, key, effect=None):
    turns, pairs = panel["turns"], panel["pairs"]
    state = None
    for i, rows in enumerate(turns):
        replies, state, aux = model.live(rows, state)
        if i == 0:
            if effect == "erase":
                state = None
            elif effect == "remove_memory":
                state = State(state.voltage, torch.zeros_like(state.matrix))
            elif effect == "memory_only":
                state = State(torch.zeros_like(state.voltage), state.matrix)
            elif effect == "roundtrip":
                f = io.BytesIO()
                torch.save((state.voltage, state.matrix), f)
                f.seek(0)
                state = State(*torch.load(f, weights_only=True, map_location=model.device))
    ns, ok, good, oov, ov, raw, spelled, obsolete, invented = len(pairs), [], [], [], [], [], [], [], []
    for i, ((s, v), y) in enumerate(zip(pairs, replies)):
        good.append(whole(d, s, v) == y)
        if v is None:
            ok.append(refusal(y))
            stem = d["slots"][s]["ans"].split("{v}")[0].strip()
            invented.append(stem in y.lower() and not refusal(y))
        else:
            ok.append(has(y, v))
            (ov if v.lower() in overlap else oov).append(ok[-1])
            raw.append(v in aux["read"][i])
            spelled.append(bool(aux["source"][i]))
        if panel["old"]:
            obsolete.append(has(y, panel["old"][i]))
    return dict(n=ns, hits=sum(ok), score=pct(ok), exact=pct(good), overlap_n=len(ov),
                overlap_score=pct(ov), absent_n=len(oov), absent_score=pct(oov),
                prior=pct(obsolete), invented=pct(invented), literal=pct(raw), used=pct(spelled))


def shorts(model, d, p, seed):
    data = p[str(seed)]["short"]
    overlap = set(p["legacy_value_overlap"])
    out = {k: short_line(model, d, panel, overlap, k, "memory_only" if k == "resume" else None)
           for k, panel in data.items()}
    for kind in ("erase", "remove_memory", "roundtrip"):
        out[kind] = short_line(model, d, data["held0"], overlap, kind, kind)
    return out


def long_session(model, d, people, examples, label):
    state = None
    session, exact_session = [True] * len(people), [True] * len(people)
    known, newest, stale, kept, unknown, exact, literal, used, made, held = ([] for _ in range(10))
    by_topic = [[] for _ in range(8)]
    examples[label] = []
    for t in range(30):
        prompts = [p["prompts"][t] for p in people]
        replies, state, aux = model.live(prompts, state)
        if t >= 22 or t in (0, 1, 7, 9):
            examples[label].append([prompts[0], replies[0]])
        if t < 22:
            continue
        for i, (p, y) in enumerate(zip(people, replies)):
            s = p["audit"][t-22]
            v, old = p["final"].get(str(s)), p["first"].get(str(s))
            good = y == whole(d, s, v)
            exact.append(good)
            if v is None:
                right = refusal(y)
                unknown.append(right)
            else:
                right = has(y, v)
                known.append(right)
                literal.append(v in aux["read"][i])
                used.append(bool(aux["source"][i]))
                (made if v.lower() in MADE else held).append(right)
                if old != v:
                    newest.append(right)
                    stale.append(has(y, old))
                    right = right and not stale[-1]
                else:
                    kept.append(right)
            session[i] &= right
            exact_session[i] &= good
            by_topic[s].append(right)
    assert len(known) == len(people) * 6 and len(newest) == len(unknown) == len(people) * 2
    assert len(held) == len(made) == len(people) * 3
    return dict(n=len(people), known=pct(known), newest=pct(newest), stale=pct(stale), kept=pct(kept),
                unknown=pct(unknown), all8=sum(session), exact8=sum(exact_session), exact=pct(exact),
                held=pct(held), made=pct(made), literal=pct(literal), used=pct(used),
                topic_pct=[pct(xs) for xs in by_topic])


def passes(row):
    sh, live, old = row["short"], row["mixed"], row["talk"]
    sc = lambda k: sh[k]["score"]
    out = dict(FT1=min(sc(f"held{i}") for i in range(3)) >= 85 and
               min(sc(f"made{i}") for i in range(3)) >= 60,
               FT2=sc("newest") >= 90 and sh["newest"]["prior"] <= 5,
               FT3=sc("kept") >= 90, FT4=sc("unknown") >= 80 and sh["unknown"]["invented"] <= 10,
               wipe=sc("erase") <= 5, memory=sc("held0") - sc("remove_memory") >= 50,
               M2=live["M2"] >= max(50, live["M2_ctrl"] * 3),
               T1=live["T1"] >= max(50, live["T1_ctrl"] * 3),
               new=live["new"] >= 50, C1=live["C1"] >= 90,
               preserve=min(live[k]-old[k] for k in ("M2_paired", "T1")) >= -3,
               bpc=live["bpc"] <= old["bpc"] + .05)
    out["A"] = all(out[k] for k in ("FT1", "FT2", "FT3", "FT4", "wipe"))
    for key in ("familiar", "blind", "both"):
        s = row[key]
        out[key] = (s["known"] >= 85 and s["newest"] >= 90 and s["stale"] <= 5 and s["kept"] >= 90
                    and s["unknown"] >= 80 and s["all8"] >= 64)
    out["B"] = out["familiar"] and out["blind"]
    out["C"] = all(out[k] for k in ("M2", "T1", "new", "C1", "preserve", "bpc"))
    return out


@torch.inference_mode()
def evaluate(run, device, d, p, prefix="L1", group=0, restore_fn=restore, stream_cls=Stream):
    global MADE
    MADE = set(p["made"])
    seed, start = int(run[1]), time.perf_counter()
    row = dict(run=run, started=clock(), group=group)
    c = Codec(d)
    for phase in ("talk", "mixed"):
        net, meta = restore_fn(run, phase, c, device, prefix=prefix)
        assert meta["updates"] == (2400 if phase == "talk" else 4800)
        model = stream_cls(net, c)
        examples = {}
        row[phase] = conversation(model, p, examples)
        if phase == "talk":
            del model, net
    row["parameters"] = meta["parameters"]
    row["state"] = meta["state_per_session"]
    row["practice_checksum"] = meta["practice_checksum"]
    row["train_seconds"] = meta["elapsed"]
    row["short"] = shorts(model, d, p, seed)
    original = p[str(seed)]["long"]
    for label in ("familiar", "blind", "both"):
        people = original if label == "familiar" else reword(original, seed, label == "both", group)
        row[label] = long_session(model, d, people, examples, label)
    row["passed"] = passes(row)
    row["elapsed"] = round(time.perf_counter() - start, 3)
    row["ended"] = clock()
    save_json(WORK / f"{prefix}_{run}_examples.json", examples)
    save_json(WORK / f"{prefix}_{run}_result.json", row)
    print(clock(), run, "scored", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d, p = (load_json(WORK / f"{n}.json") for n in ("practice", "panels"))
    for run in args.runs:
        evaluate(run, args.device, d, p)


if __name__ == "__main__":
    main()

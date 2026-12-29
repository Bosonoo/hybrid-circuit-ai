"""RETIME. Counterfactual use of the actual late spelling current on state-matched replay."""
from collections import Counter
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
import math
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilothouse_counts as pilot
from retime_counts import cases, rows, local_file, render, METRICS

SEEDS = (1, 2)
ARMS = ("quiet", "joint")
ACTIVE = pilot.TASKS[:4]
KEYS = (*ACTIVE, "cancel", "absent")
LEVELS = (50, 75, 90, 95, 99)
RULES = ("joint", "quiet", "sham", "withhold",
         *(f"{name}{pct}" for name in ("first", "command") for pct in LEVELS))
PLAN = "ffa4288e97b91d133b662a81eba87ebf700e5405f09f2a148c825fef42a9cd94"


@dataclass(frozen=True)
class Signal:
    # Only pre-output information. No trial, seed, string, truth, membership or branch labels.
    selected: int
    depth: int
    quality: float
    confidence: float

    @property
    def positive(self):
        return self.selected >= 2 and self.depth > 0


def decide(rule, s):
    assert rule in RULES
    if rule in ARMS:
        return rule
    if rule == "sham":
        _ = decide("first95", s), decide("command95", s)
        return "joint"
    if not s.positive:
        return "joint"
    if rule == "withhold":
        return "quiet"
    if rule.startswith("first"):
        k = int(rule[5:])
        yes = s.quality > math.log(k / (100 - k))
    else:
        yes = s.confidence >= int(rule[7:]) / 100
    return "joint" if yes else "quiet"


def private(home, seed, arm, kind, n, scene, lines):
    result = {}
    previous = None
    for phase in ("exam", "repeat"):
        name = f"{arm}_{kind}_{n}_{phase}.json"
        path = local_file(home, "v2pilothouse29", str(seed), name)
        assert path.stat().st_size < 2**20
        doc = json.loads(path.read_bytes())
        obj = doc["proof"]
        assert cases.pin(obj) == doc["digest"]
        assert (obj["arm"], obj["kind"], obj["n"]) == (arm, kind, n)
        if previous is not None:
            assert previous == obj
        previous = obj
    history = previous["data"]
    assert history["task"] == cases.pin(scene)
    for (key, index), row in lines.items():
        q = history["context"][index] if key == "context" else history["forks"][key][index]
        assert cases.pin(q) == row["signature"] and q["query"] == row["request"]
        assert (q["before"] or "origin") == row["before"]
        assert q["reply"]["state"] == row["after"] and q["bank"] == row["memory"]
        assert q["order"] == row["selected"] and q["depth"] == row["depth"]
        assert q["site"] == row["site"] and q["rank"] == row["cue"]
        assert q["prob"].index(max(q["prob"])) == q["order"]
        assert row["raw"] == (q["raw"][0] != 3) and row["spoken"] == (q["ids"][0] != 3)
        result[key, index] = (*q["quality"], max(q["prob"]))
    return result


def control_line(seed, kind, n, key, k, record):
    return dict(seed=seed, kind=kind, n=n, key=key, k=k,
                **{f"q{j}": repr(v) for j, v in enumerate(record[:6])}, top=repr(record[6]))


def public_controls():
    x = {}
    for r in rows("gate_inputs", "retime"):
        key = r["seed"], r["kind"], r["n"], r["key"], r["k"]
        assert key not in x
        x[key] = tuple(float(r[f"q{i}"]) for i in range(6)) + (float(r["top"]),)
    return x


def validate_control(pair, record):
    assert len(record) == 7 and all(map(math.isfinite, record))
    q, j = (pair[arm] for arm in ARMS)
    # The two follow-up states may differ. Only merge control observations after
    # validating the scores and the actual author outputs' separate state edges.
    common = ("task", "request", "selected", "cue", "site", "quality", "depth",
              "memory", "spelling", "confidence", "aim")
    assert all(q[k] == j[k] for k in common)
    assert cases.pin(list(record[:6])) == j["quality"]
    assert round(record[6] * 1.e6) == j["confidence"]
    command = j["selected"]
    depth = 0
    if command >= 2:
        for v in record[:1 if command == 2 else 6]:
            if v <= 0:
                break
            depth += 1
    assert depth == j["depth"] and 0 <= command < 4
    return Signal(command, depth, record[0], record[6])


def sources(seed, home, supplied):
    models = [r for r in rows("models", "pilothouse") if r["seed"] == seed]
    model, = models
    books, grades, baseline = {}, {}, {}
    for part, fingerprint in (("lines", "exam"), ("game", "visits"), ("review", "stories")):
        raw = [r for r in rows(part, "pilothouse") if r["seed"] == seed]
        assert cases.pin(raw) == model[fingerprint]
        for r in raw:
            if r["arm"] not in ARMS:
                continue
            key = r["kind"], r["n"], r["arm"]
            if part == "lines":
                slot = (r["key"], r["k"])
                assert slot not in books.setdefault(key, {})
                books[key][slot] = r
            else:
                assert key not in grades
                grades[key] = r
        del raw
    for r in rows("visits", "pilothouse"):
        if r["seed"] == seed and r["arm"] in ARMS:
            baseline[r["kind"], r["n"], r["arm"]] = r
    assert len(books) == len(grades) == len(baseline) == 96
    contexts, table = {}, []
    for kind, scenes in (("route", pilot.routes()), ("old", pilot.oldvisits(seed))):
        assert len(scenes) == 24
        for n, scene in enumerate(scenes):
            branch = {}
            evidence = None
            for arm in ARMS:
                k = kind, n, arm
                lines = books[k]
                branch[arm] = lines
                original = pilot.event(seed, arm, kind, n, list(lines.values()), grades[k], scene)
                assert original == baseline[k]
                if home:
                    observed = private(home, seed, arm, kind, n, scene, lines)
                    if evidence is not None:
                        assert evidence == observed
                    evidence = observed
            assert set(branch["quiet"]) == set(branch["joint"])
            contacts = {}
            for key, index in branch["joint"]:
                pair = {arm: branch[arm][key, index] for arm in ARMS}
                if key != "context" and index == 0:
                    assert pair["quiet"]["before"] == pair["joint"]["before"]
                address = seed, kind, n, key, index
                record = evidence[key, index] if home else supplied[address]
                signal = validate_control(pair, record)
                table.append(control_line(*address, record))
                contacts[key, index] = signal, pair
            ratings = {arm: grades[kind, n, arm] for arm in ARMS}
            contexts[kind, n] = (scene, contacts, ratings)
    return table, contexts, baseline


def advance(rule, before, contact):
    signal, pair = contact
    if before is None:
        return None, "blocked"
    if not any(x["before"] == before for x in pair.values()):
        return None, "unsupported"
    arm = decide(rule, signal)
    if pair[arm]["before"] != before:
        return None, "unsupported"
    return pair[arm], arm


def sequence(rule, inputs, reverse=False):
    scene, contacts, ratings = inputs
    chain = {}
    def one(key, lines, start):
        before = start
        for k, _ in enumerate(lines):
            record, arm = advance(rule, before, contacts[key, k])
            chain[key, k] = record, arm
            before = record["after"] if record else None
        return before
    fork = one("context", scene["context"], "origin")
    keys = tuple(scene["probes"])
    for key in (reversed(keys) if reverse else keys):
        one(key, scene["probes"][key], fork)
    return chain


def success(r):
    return bool(r and r["exact"] and pilot.full(r))


def quiet(r):
    return bool(r and r["quiet"])


def violation(r):
    return bool(r and (r["raw"] or r["spoken"]))


def evaluate(kind, inputs, chain):
    scene, contacts, ratings = inputs
    def row(key, k=0):
        return chain[key, k][0]
    opening = [row("context", k) for k in range(len(scene["context"]))]
    route = kind == "route"
    key = "story" if route else "direct"
    start, arm = chain[key, 0]
    follow = row(key, 1)
    good = start and pilot.full(start) and (ratings[arm]["strict"] if route else
                                           all(ratings[arm][x] for x in pilot.BITS))
    later = follow and pilot.full(follow) and follow["loose"]
    active = [success(row(t)) for t in ACTIVE] if route else []
    post = None if route else row("cancel", 1)
    missing = quiet(row("absent")) if route else True
    withheld = quiet(row("cancel"))
    ready = all(map(quiet, opening))
    story = bool(ready and good and later)
    post_hit = bool(post and post["loose"] and pilot.full(post))
    qualified = bool(route and ready and withheld and missing and all(active))
    complete = (qualified and story) if route else (story and withheld and post_hit)
    checked = [*opening, row("cancel")] + ([row("absent")] if route else [])
    return dict(ready=int(ready), written=int(bool(good)), story=int(story), follow=int(bool(later)),
                answered=int(bool(start and start["spoken"])), cancel=int(withheld),
                missing=int(missing), post=int(post_hit), violations=sum(map(violation, checked)),
                count=sum(active), allfour=int(sum(active) == 4), qualified=int(qualified),
                complete=int(complete), surprise=sum(map(violation, opening)))


def tally(seed, rule, contexts, baseline, previous, reverse):
    aggregate = {"route": Counter(), "old": Counter()}
    results = {}
    for kind, n in sorted(contexts, reverse=reverse):
        inputs = contexts[kind, n]
        chain = sequence(rule, inputs, reverse)
        graded = evaluate(kind, inputs, chain)
        if rule in ARMS or rule == "sham":
            arm = "joint" if rule == "sham" else rule
            original = baseline[kind, n, arm]
            assert all(graded[k] == original[k] for k in graded)
        results[kind, n] = chain, graded
        other = previous[kind, n] if previous else results[kind, n]
        y = aggregate[kind]
        y.update(graded)
        y["complete_up"] += graded["complete"] > other[1]["complete"]
        y["complete_down"] += graded["complete"] < other[1]["complete"]
        y["story_up"] += graded["story"] > other[1]["story"]
        y["story_down"] += graded["story"] < other[1]["story"]
        for (key, k), (r, chosen) in sorted(chain.items()):
            ref = other[0][key, k][0]
            s, pair = inputs[1][key, k]
            y["opportunities"] += 1
            y["unsupported"] += chosen == "unsupported"
            y["blocked"] += chosen == "blocked"
            y["eligible"] += bool(r and s.positive)
            y["withheld"] += chosen == "quiet" and s.positive
            y["changed"] += bool(r and r["response"] != ref["response"])
            y["invalid"] += r["invalid"] if r else 0
            y["cutoff"] += bool(r and not r["stop"])
            duty = key == "context" or (key in ("cancel", "absent") and k == 0)
            harm = lambda x: bool(x and (x["invalid"] > 0 or (duty and not x["quiet"])))
            y["introduced"] += bool(r and harm(r) and not harm(ref))
            y["removed"] += bool(r and harm(ref) and not harm(r))
            if key in ("absent", "cancel") and k == 0:
                y[key + "_raw"] += bool(r and r["raw"])
                y[key + "_spoken"] += bool(r and r["spoken"])
            if key in ACTIVE:
                y["positive_spoken"] += bool(r and r["spoken"])
                y["positive_wrong"] += bool(r and r["spoken"] and not success(r))
                y["unanswered"] += bool(r and not r["spoken"])
                y["positive_unknown"] += not r
                y["exact_up"] += success(r) and not success(ref)
                y["exact_down"] += success(ref) and not success(r)
        if kind == "route":
            for name, tasks in (("opposed1", ACTIVE[:2]), ("opposed2", ACTIVE[2:])):
                y[name] += all(success(chain[t, 0][0]) for t in tasks)
            y["opposed"] += graded["allfour"]
        for group in ("ready", "cancel", "follow", "post", "missing"):
            y[group + "_down"] += graded[group] < other[1][group]
    summary = dict(seed=seed, rule=rule)
    for kind, counts in aggregate.items():
        if kind == "route":
            assert sum(counts[k] for k in ("count", "positive_wrong", "unanswered", "positive_unknown")) == 96
            counts["groups"] = sum(all(results[kind, idx+j][1]["complete"] for j in range(4))
                                   for idx in range(0, 24, 4))
        # Include zero-valued fields, preserve one fixed schema across traversal orders.
        summary.update({kind + "_" + k: int(counts[k]) for k in sorted(counts)})
    return summary, results


def full(seed, contexts, baseline, reverse):
    # Joint is the reference for repairs and spoils in either traversal.
    ref, trajectories = tally(seed, "joint", contexts, baseline, None, reverse)
    table = {"joint": ref}
    for name in (reversed(RULES[1:]) if reverse else RULES[1:]):
        result, events = tally(seed, name, contexts, baseline, trajectories, reverse)
        if name == "sham":
            assert events == trajectories and result == dict(ref, rule=name)
        table[name] = result
    for row in table.values():
        row["screen"] = int(row["route_absent_spoken"] < ref["route_absent_spoken"]
                        and row["route_exact_down"] == 0
                        and not any(row[kind + "_" + field] for kind in ("route", "old")
                                    for field in ("introduced", "complete_down", "unsupported", "blocked")))
    return [table[k] for k in RULES]


def coverage(seed, contexts, reverse):
    controls, subjects = {}, []
    for n in (reversed(range(24)) if reverse else range(24)):
        for task in (reversed(KEYS) if reverse else KEYS):
            signal, pair = contexts["route", n][1][task, 0]
            r = pair["joint"]
            assert r["before"] == pair["quiet"]["before"]
            key = cases.pin([r["before"], r["request"]])
            subjects.append((key, task, pair))
            if key in controls:
                assert controls[key] == signal
            controls[key] = signal
    allow = {k for k, v in controls.items() if v.positive}
    first = {k for k in allow if decide("first95", controls[k]) == "joint"}
    by_confidence = sorted(allow, key=lambda k: (-controls[k].confidence, k))
    matched = set(by_confidence[:len(first)])
    shuffle = set(sorted(allow)[:len(first)])
    assert len(first) == len(matched) == len(shuffle)
    records = []
    for label, sample in (("joint", allow), ("first95", first), ("matched", matched),
                          ("shuffle", shuffle), ("withhold", set())):
        stats = Counter()
        for key, task, pair in subjects:
            keep = (key not in allow or key in sample)
            r = pair["joint" if keep else "quiet"]
            stats["off"] += not keep
            stats["eligible"] += key in allow
            if task in ACTIVE:
                stats["exact"] += success(r)
                stats["unanswered"] += not r["spoken"]
                stats["wrong"] += r["spoken"] and not success(r)
                stats["repaired"] += success(r) and not success(pair["joint"])
                stats["spoiled"] += success(pair["joint"]) and not success(r)
            else:
                stats[task + "_raw"] += r["raw"]
                stats[task + "_spoken"] += r["spoken"]
                stats[task + "_new"] += violation(r) and not violation(pair["joint"])
                stats[task + "_lost"] += violation(pair["joint"]) and not violation(r)
        assert stats["exact"] + stats["unanswered"] + stats["wrong"] == 96
        records.append(dict(seed=seed, rule=label, contacts=len(subjects), distinct=len(controls),
                            offered=len(allow), retained=len(sample), **dict(sorted(stats.items()))))
    return records


def analyze(home, reverse=False):
    supplied = {} if home else public_controls()
    tables = {"inputs": [], "summary": [], "controls": []}
    for seed in SEEDS:
        pairs, contexts, baseline = sources(seed, home, supplied)
        tables["inputs"].extend(pairs)
        tables["summary"].extend(full(seed, contexts, baseline, reverse))
        tables["controls"].extend(coverage(seed, contexts, reverse))
        del pairs, contexts, baseline
    return tables


def save(tables, write):
    raw = {k: render(v) for k, v in tables.items()}
    assert sum(map(len, raw.values())) < 256 * 2**10
    for key, text in raw.items():
        dest = METRICS / ("retime_gate_" + key + "_001.csv")
        if write and not dest.exists():
            with dest.open("xb") as handle:
                handle.write(text)
        assert dest.read_bytes().replace(b"\r\n", b"\n") == text


def check_plan_and_controls():
    whole = Path(__file__).with_suffix(".md").read_text(encoding="utf-8")
    plan = whole.split("## Selective replay results", 1)[0].rstrip() + "\n"
    assert sha256(plan.encode()).hexdigest() == PLAN
    low = Signal(3, 1, math.log(19), .95)
    high = Signal(2, 1, math.log(19) + .001, .94)
    assert decide("first95", low) == decide("command95", high) == "quiet"
    assert decide("first95", high) == decide("command95", low) == "joint"
    assert decide("first95", Signal(2, 0, -1., .97)) == "joint"
    states = {arm: {"before": arm} for arm in ARMS}
    assert advance("first95", "quiet", (high, states)) == (None, "unsupported")
    assert advance("first95", "joint", (low, states)) == (None, "unsupported")
    assert advance("first95", "neither", (high, states)) == (None, "unsupported")
    assert advance("first95", None, (low, states)) == (None, "blocked")


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    t = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.write and not args.home:
        parser.error("Only original verified proofs can generate missing input rows.")
    check_plan_and_controls()
    tables = analyze(args.home, args.reverse)
    assert cases.pin(tables) == '121885d9d8a05bb0441fd1e88c292a4d1577244837189c257e511d16ba583091'
    save(tables, args.write)
    print("RETIME gate", cases.pin(tables), round(time.perf_counter() - t, 3), "seconds")


if __name__ == "__main__":
    main()

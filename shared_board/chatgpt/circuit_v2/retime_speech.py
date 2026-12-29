"""RETIME A follow-up. Missing queries and their matched PILOTHOUSE speech branches."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retime_counts as a
from retime_counts import cases, rows, local_file
from pilothouse_cases import routes, TASKS

PILOTS = (1, 2)


def absent(p, case):
    vocabulary = {"distant": cases.practice.first.GUEST, "remote": cases.practice.ODD,
                  "tide": cases.held.ABSENT}[p]
    unknown, = cases.names([case[7]]) & set(vocabulary)
    assert all(unknown not in cases.names(cases.prefix(case, s)) for s in cases.ORDERS)
    units = cases.WORD.findall(case[7].lower())
    assert units.count(unknown) == 1
    slot, = [k for k, q in enumerate(case[5]) if case[7].replace(unknown, case[9][0]) == q]
    assert case[5][slot].replace(case[9][0], unknown) == case[7]
    return slot, units.index(unknown)


def missing(items, rev=False):
    result = []
    for seed in a.SEEDS:
        for first, last in a.PAIRS:
            c = Counter()
            for p, d in cases.SHAPE:
                deck = cases.tables(p, d)
                for j in (reversed(range(len(deck))) if rev else range(len(deck))):
                    slot, _ = absent(p, deck[j])
                    x, y = (items[seed, p, d, order, j] for order in (first, last))
                    u, v = (int(r["commands"][6]) for r in (x, y))
                    assert x["case"] == y["case"] == cases.pin(deck[j])
                    for r, cmd in ((x, u), (y, v)):
                        if cmd >= 2:
                            assert not r["decline"]
                        else:
                            assert r["decline"] == r["avoid"]
                        if cmd == 1:
                            assert r["avoid"]
                    c["cases"] += 1
                    c["same_command_as_known"] += v == int(y["commands"][1 + slot])
                    c["missing_from"] += x["avoid"]
                    c["missing_to"] += y["avoid"]
                    for label, change in (("repaired", y["avoid"] > x["avoid"]),
                                          ("spoiled", y["avoid"] < x["avoid"])):
                        c[label] += change
                        c[label + "_same_route"] += change and u == v and u >= 2
                        c[label + "_other_route"] += change and u != v and min(u, v) >= 2
                        c[label + "_nonroute"] += change and min(u, v) < 2
            assert c["missing_to"] - c["missing_from"] == c["repaired"] - c["spoiled"]
            for key in ("repaired", "spoiled"):
                assert c[key] == sum(c[key + "_" + x] for x in ("same_route", "other_route", "nonroute"))
            result.append(dict(seed=seed, first=first, last=last, **c))
    return result


def verify_private(home, seed, n, card, selected):
    """Only read the specific synthetic route proofs, never any training state or weights."""
    previous = None
    for phase in ("exam", "repeat"):
        folder = ("v2pilothouse29", str(seed))
        p = local_file(home, *folder, f"joint_route_{n}_{phase}.json")
        assert p.stat().st_size < 2**20
        doc = json.loads(p.read_bytes())
        proof = doc["proof"]
        assert cases.pin(proof) == doc["digest"]
        assert (proof["n"], proof["kind"], proof["arm"]) == (n, "route", "joint")
        if previous is not None:
            assert previous == proof
        previous = proof
    data = previous["data"]
    assert data["task"] == cases.pin(card) and data["point"] == selected["absent", 0]["fork"]
    for (key, k), r in selected.items():
        z = data["context"][k] if key == "context" else data["forks"][key][k]
        assert r["signature"] == cases.pin(z)
        assert r["depth"] == z["depth"] and r["selected"] == z["order"]
        assert r["quality"] == cases.pin(z["quality"])
        if r["selected"] >= 2:
            assert (r["depth"] > 0) == (z["quality"][0] > 0)
        assert r["raw"] == (z["raw"][0] != 3) and r["spoken"] == (z["ids"][0] != 3)
        assert r["request"] == z["query"] and r["site"] == z["site"]
        assert r["response"] == cases.pin(z["reply"]["text"])


def speech_data(home):
    models = {r["seed"]: r for r in rows("models", "pilothouse")}
    deck = routes()
    result = {}
    for seed in PILOTS:
        all_lines = [r for r in rows("lines", "pilothouse") if r["seed"] == seed]
        assert cases.pin(all_lines) == models[seed]["exam"]
        branches = {}
        for r in all_lines:
            if (r["arm"], r["kind"]) != ("joint", "route"):
                continue
            t = branches.setdefault(r["n"], {})
            assert (r["key"], r["k"]) not in t
            t[r["key"], r["k"]] = r
        del all_lines
        assert set(branches) == set(range(24))
        for n, card in enumerate(deck):
            p, d = cases.SHAPE[n//4]
            assert (card["panel"], card["depth"], card["j"]) == (p, d, n % 4)
            history = cases.tables(p, d)[n % 4]
            assert tuple(card["context"]) == tuple(cases.prefix(history, "after"))
            lines = dict(context=card["context"], **card["probes"])
            pairs = branches[n]
            assert set(pairs) == {(key, k) for key in lines for k in range(len(lines[key]))}
            point = pairs["context", len(card["context"])-1]["after"]
            for key, texts in lines.items():
                before = "origin" if key == "context" else point
                for k, text in enumerate(texts):
                    r = pairs[key, k]
                    assert r["request"] == cases.pin(text) and r["task"] == cases.pin(card)
                    assert r["before"] == before and r["fork"] == point
                    assert r["quiet"] == (not r["raw"] and not r["spoken"] and r["stop"])
                    before = r["after"]
            if home:
                verify_private(home, seed, n, card, pairs)
            result[seed, n] = pairs
    return result


def align(data, visits, reverse=False):
    items, questions, _ = data
    lines = []
    for seed in PILOTS:
        c = Counter()
        for n in (reversed(range(24)) if reverse else range(24)):
            p, d = cases.SHAPE[n//4]
            j = n % 4
            key = (seed, p, d, "after", j)
            case = cases.tables(p, d)[j]
            slot, where = absent(p, case)
            it, visit = items[key], visits[seed, n]
            assert it["case"] == cases.pin(case) and it["observation"] == cases.pin(cases.prefix(case, "after"))
            c["cases"] += 1
            for k, task in enumerate(TASKS[:6]):
                r = visit[task, 0]
                assert r["request"] == cases.pin((*case[5], case[6], case[7])[k])
                cmd = int(it["commands"][1+k])
                if k < 4:
                    q = questions[key + (k,)]
                    assert q["command"] == cmd
                    assert r["aim"] == cases.pin(case[9][-1 if k % 2 else 1])
                    c["positives"] += 1
                    c["cmd_disagreements"] += cmd != r["selected"]
                    c["depth_disagreements"] += q["hops"] != r["depth"]
                    c["spelling_disagreements"] += q["name"] != r["internal"]
                    c["correct_command"] += r["selected"] == 2 + k % 2
                    c["qualified"] += q["complete"]
                    c["internal"] += r["internal"]
                    exact = r["exact"] and r["stop"] and not r["invalid"]
                    c["spoken"] += r["spoken"]
                    c["exact"] += exact
                    c["exact_internal"] += exact and r["internal"]
                    c["exact_qualified"] += exact and q["complete"]
                    c["exact_without_internal"] += exact and not r["internal"]
                    c["lost_internal"] += r["internal"] and not exact
                    c["relay7"] += r["branch"] == 7
                    c["internal_relay7"] += r["internal"] and r["branch"] == 7
                    c["exact_relay7"] += exact and r["branch"] == 7
                else:
                    c[task + "_cmd_disagreements"] += cmd != r["selected"]
                    for field in ("raw", "spoken", "quiet", "invalid"):
                        c[task + "_" + field] += r[field]
            z, known = visit["absent", 0], visit[TASKS[slot], 0]
            miss = z["depth"] > 0
            hit = z["site"] == where
            assert not miss or z["selected"] >= 2
            c["absent_site"] += hit
            c["absent_and_known_site"] += hit and known["site"] == where
            c["known_site"] += known["site"] == where
            c["same_command_as_known"] += z["selected"] == known["selected"]
            c["known_exact"] += known["exact"] and known["stop"] and not known["invalid"]
            c["missing_nonempty_cox"] += not it["avoid"]
            c["missing_nonempty_pilot"] += miss
            c["missing_nonempty_agree"] += miss == (not it["avoid"])
            c["missing_route_cox"] += int(it["commands"][6]) >= 2
            c["missing_route_pilot"] += z["selected"] >= 2
            c["missing_read_target_site"] += miss and hit
            c["missing_read_other_site"] += miss and not hit
            c["missing_read_raw"] += miss and z["raw"]
            c["missing_read_spoken"] += miss and z["spoken"]
            c["missing_empty_spoken"] += not miss and z["spoken"]
            c["cancel_cox_quiet"] += it["stop"]
            c["cancel_both_quiet"] += it["stop"] and visit["cancel", 0]["quiet"]
        assert c["cases"] == 24 and c["positives"] == 96
        assert c["exact"] == c["exact_internal"] + c["exact_without_internal"]
        assert c["internal"] == c["exact_internal"] + c["lost_internal"]
        assert c["missing_read_spoken"] + c["missing_empty_spoken"] == c["absent_spoken"]
        lines.append(dict(seed=seed, **c))
    return lines


def matched_branches(data, visits):
    """Record the missing-subject controls and each source's separate decision."""
    out = []
    items, _, _ = data
    for (seed, n), visit in sorted(visits.items()):
        panel, depth = cases.SHAPE[n//4]
        j = n % 4
        slot, where = absent(panel, cases.tables(panel, depth)[j])
        r, known = visit["absent", 0], visit[TASKS[slot], 0]
        it = items[seed, panel, depth, "after", j]
        out.append(dict(seed=seed, n=n, panel=panel, length=depth, j=j, slot=slot,
                        visible_site=where, case=it["case"], prior=it["observation"],
                        known_cue=known["request"], missing_cue=r["request"],
                        known_site=known["site"], known_exact=known["exact"],
                        cox_command=it["commands"][6], cox_empty=it["avoid"],
                        pilot_command=r["selected"], pilot_site=r["site"], depth=r["depth"],
                        raw=r["raw"], spoken=r["spoken"], branch=r["branch"],
                        quiet_drive=r["quiet_drive"], route_drive=r["route_drive"],
                        first_confidence=r["confidence"], proof=r["signature"]))
    return out


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    t = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = a.load(args.home)
    visits = speech_data(args.home)
    result = dict(absent=missing(data[0]), speech=align(data, visits))
    assert result == dict(absent=missing(data[0], True), speech=align(data, visits, True))
    print("Missing and speech totals", cases.pin(result))
    result["branches"] = matched_branches(data, visits)
    for name, content in result.items():
        dest = a.METRICS / ("retime_" + name + "_001.csv")
        raw = a.render(content)
        if args.write and not dest.exists():
            with dest.open("xb") as handle:
                handle.write(raw)
        assert dest.read_bytes().replace(b"\r\n", b"\n") == raw
    print("RETIME missing and speech", cases.pin(result), "original proofs" if args.home else "public data",
          "seconds", round(time.perf_counter() - t, 3))


if __name__ == "__main__":
    main()

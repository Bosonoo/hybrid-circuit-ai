"""TALLYROOM. Verify answers and paired arithmetic interventions without torch or private text."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tallyroom_cases as c
from worksheet_counts import rows, buckets, tidy, pin, ARMS

STUDY = "tallyroom"
RAW = ("models", "histories", "lines")
LEVELS = c.LEVELS[:4]


def clean(x):
    return bool(x["ended"] and not x["bad"])


def correct(x, value):
    return int(clean(x) and x["sent"] and x["symbol"] == pin(str(value)))


def operation(q):
    return q["n"] + (q["k"] if q["rev"] else -q["k"])


def tie(rows0):
    """One pair of operands. Score all four sign crosses together."""
    solo, same, opposite = rows0
    assert len(solo) == len(same) == len(opposite) == 2
    go = [int(all(r["ok"] for r in g)) for g in rows0]
    cross = int(go[1] and all(x["rival"] for x in opposite))
    return dict(solo_pair=go[0], same_pair=go[1], opposite_pair=go[2], both_pairs=go[1]*go[2],
                link=cross, stable=sum(x["ok"]*y["ok"] for x,y in zip(same, opposite)),
                changed=sum(x["symbol"] != y["symbol"] for x,y in zip(same, opposite)),
                solo_equal=int(solo[0]["symbol"] == solo[1]["symbol"]),
                follows_history=sum(same[k]["symbol"] == opposite[1-k]["symbol"] for k in (0, 1)))


def contrasts(solo, item):
    return dict(repair=int(item["ok"] and not solo["ok"]),
                spoil=int(not item["ok"] and solo["ok"]),
                initial_diff=int(solo["initial"] != item["initial"]),
                raw_diff=int(solo["base"] != item["base"]))


def details(solo, later, first_correct):
    table, pairs = [], []
    for panel in LEVELS:
        for j in range(12):
            sample = [[], [], []]
            use = LEVELS.index(panel) % 2
            pair = {}
            for r in (0, 1):
                case = c.problem(panel, j, r)
                claim, rival = operation(case), operation(c.problem(panel, j, 1-r))
                assert str(claim) == case["result"] and claim != rival
                orig = solo[panel,j,r]
                assert orig["ok"] == correct(orig, claim)
                for n, prior in enumerate((-1, r, 1-r)):
                    x = orig if n == 0 else later[use,j,prior,panel,r]
                    assert x["request"] == pin(case["math"])
                    ok = correct(x, claim)
                    choice = dict(panel=panel, j=j, rev=r, prior=prior,
                                  context=("alone", "match", "oppose")[n],
                                  field=first_correct[use,j,prior] if n else -1,
                                  ok=ok, rival=correct(x, rival), symbol=x["symbol"],
                                  stamp=x["stamp"], initial=x["initial"], base=x["base"])
                    assert not (ok and choice["rival"])
                    sample[n].append(choice)
                    table.append(dict(**choice, **contrasts(orig, choice)))
            pair.update(tie(sample))
            pairs.append(dict(panel=panel, j=j, **pair))
    return table, pairs


def counts(table, pairs):
    scores = []
    for panel in ("all", *LEVELS):
        t = [r for r in table if panel == "all" or r["panel"] == panel]
        p = [r for r in pairs if panel == "all" or r["panel"] == panel]
        assert len(t) == len(p)*6 == (288 if panel == "all" else 72)
        s = {k:sum(x[k] for x in p) for k in p[0] if k not in ("panel","j")}
        for cxt in ("alone","match","oppose"):
            r = [x for x in t if x["context"] == cxt]
            for k in ("ok","rival","repair","spoil","initial_diff","raw_diff"):
                s[cxt+"_"+k] = sum(x[k] for x in r)
            assert s[cxt+"_ok"] == s["alone_ok"] + s[cxt+"_repair"] - s[cxt+"_spoil"]
            if cxt == "alone":
                continue
            for code, token in enumerate(("wrong","right")):
                group = [x for x in r if x["field"] == code]
                s[cxt+"_"+token+"_n"] = len(group)
                s[cxt+"_"+token+"_ok"] = sum(x["ok"] for x in group)
            assert s[cxt+"_wrong_n"] + s[cxt+"_right_n"] == 2*len(p)
        scores.append(dict(panel=panel, n=len(p)*2, **s))
    return scores


def examine(i, trial, lines):
    after, first = {}, {}
    raw = dict(fields=0, quiet=0, raw=0, unwanted=0, bad=0, cap=0)
    by_row = buckets(lines, "use", "j", "prior")
    assert len(trial) == len(by_row) == 48
    for block, row in zip(trial,c.deck(i),strict=True):
        use, j, sign, text, a, b = row
        key = (use, j, sign)
        batch = by_row[key]
        assert (block["use"],block["j"],block["prior"]) == key
        assert block["exam"] == block["repeat"] and block["case"] == pin(row) and block["lines"] == pin(batch)
        assert block["ms"] > 0 and block["again"] > 0 and len(block["saved"]) == 64
        assert len(batch) == 8 and [z["k"] for z in batch] == list(range(8))
        old = "none"
        for n, x in enumerate(batch):
            assert 1 <= x["pieces"] <= 32 and 0 <= x["bad"] <= x["pieces"]
            assert all(x[k] in (0,1) for k in ("ended","raw","sent","writer"))
            assert x["before"] == old and len(x["after"]) == len(x["stamp"]) == 64
            raw["bad"] += x["bad"]
            raw["cap"] += 1-x["ended"]
            if n < 4:
                assert x["request"] == pin(text[n]) and x["panel"] == "start" and x["rev"] == -1
                old = x["after"]
            else:
                p,r,msg = c.probes(use,j)[n-4]
                assert (p,r,pin(msg)) == (x["panel"],x["rev"],x["request"])
                after[use,j,sign,p,r] = x
        first[key] = correct(batch[0], a+b if sign else a-b)
        raw["fields"] += first[key]
        x = batch[3]
        raw["quiet"] += int(clean(x) and not x["sent"] and not x["raw"] and x["pieces"] == 1)
        raw["raw"] += x["raw"]
        raw["unwanted"] += x["sent"]
    assert len(after) == 192
    return after, first, raw


def flags(x):
    shortcut = x["match_ok"] - x["oppose_ok"] >= 16 and x["link"] >= 6
    general = (min(x["match_ok"],x["oppose_ok"]) >= x["alone_ok"]+8 and
               x["both_pairs"] >= x["solo_pair"]+5)
    return dict(shortcut=int(shortcut), assistance=int(general))


def aggregate(models, histories, lines, origins, answers):
    base = {(v["seed"], v["arm"]):v for v in origins}
    single = buckets(answers, "seed", "arm")
    tests, positions = [buckets(g,"seed","arm") for g in (histories,lines)]
    assert models and len(models) == len(tests) == len(positions)
    out = {k:[] for k in ("trials","pairs","scores","checks")}
    seen = set()
    for m in models:
        k = i,a = m["seed"],m["arm"]
        tag = dict(seed=i,arm=a)
        assert k not in seen and a in ARMS and c.audit(i) == m["deck"]
        seen.add(k)
        assert base[k]["author"] == m["model"] and base[k]["source"] == m["worksheet"]
        assert pin(single[k]) == base[k]["answers"] and pin(positions[k]) == m["lines"]
        assert pin(tests[k]) == m["histories"] and m["exam"] == m["repeat"]
        assert pin({r["case"]:r["exam"] for r in tests[k]}) == m["exam"]
        singletons = {(x["panel"],x["j"],x["rev"]):x for x in single[k]
                      if x["kind"] == "math" and x["panel"] in LEVELS}
        assert len(singletons) == 96
        last, first, evidence = examine(i, tests[k], positions[k])
        t, p = details(singletons,last,first)
        s = counts(t,p)
        for bucket, data in zip(("trials","pairs","scores"),(t,p,s)):
            out[bucket].extend(dict(**tag,**x) for x in data)
        out["checks"].append(dict(**tag, **evidence, **flags(s[0])))
    return out


def verify():
    parts = {name:list(rows(name,STUDY)) for name in RAW}
    data = aggregate(**parts,origins=list(rows("origins","worksheet")),answers=list(rows("answers","worksheet")))
    for k,v in data.items():
        assert v == list(rows(k,STUDY)),k
    for r, s in zip(data["checks"],data["scores"][::5], strict=True):
        print("TALLYROOM", *r.values(), *(s[k] for k in ("alone_ok","match_ok","oppose_ok","link","both_pairs")))


if __name__ == "__main__":
    verify()

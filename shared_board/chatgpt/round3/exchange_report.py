"""R3B. Aggregate paired histories from the judgment files. No weights needed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def percent(bits):
    return round(100*bits.count("1")/len(bits), 4)


def halves(bits):
    return percent(bits[:len(bits)//2]), percent(bits[len(bits)//2:])


def cluster(bits, names, resample):
    n = resample.shape[1]
    def one(key):
        v = np.asarray(list(bits[key]), dtype=np.int32)
        if key.endswith("_twins"):
            return v
        return v.reshape(2,n,-1).mean((0,2))
    y = np.stack([one(k) for k in names], -1)
    values = (100*y[resample].mean(1))
    low, high = np.quantile(values, [.025, .975], axis=0).round(4)
    return {k:[float(a),float(b)] for k,a,b in zip(names,low,high,strict=True)}


def report(code, salts=(483527,258279)):
    folder = ROOT/code
    rows, intervals, seen, summary = [], [], {}, []
    for s in "123":
        practice = []
        for f in "CG":
            tag = f+"PE"+s
            raw, train = [json.loads((folder/(tag+"_"+k+".json")).read_text()) for k in ("test","fit")]
            assert len(raw["panels"])==12 and raw["worlds"]==128
            assert raw["tag"]==train["tag"]==tag and raw["checksum"]==train["model"]
            practice.append(train)
            assert len({(p["fresh"],p["salt"],p["depth"]) for p in raw["panels"]}) == 12
            for item in raw["panels"]:
                salt, n, fresh = [item[k] for k in ("salt", "depth", "fresh")]
                assert salt in salts and n in (2,8,32) and fresh in (False, True)
                assert seen.setdefault((salt,n,fresh), item["test"])==item["test"]
                result = item["outcomes"]
                assert set(result)==set("BAPZX" if n==32 else "B")
                measures = {}
                for k, doc in result.items():
                    bits = doc["bits"]
                    for field, x in bits.items():
                        assert doc["counts"][field]==[x.count("1"),len(x)] and set(x)<=set("01")
                    for field in ("point","reverse","pen","undo"):
                        assert len(bits[field])==6*128
                    assert len(bits["donor"])==4*128
                    assert len(bits["joint_twins"])==128
                    for field in ("joint", "complete"):
                        h = bits[field]
                        twins = "".join("1" if a==b=="1" else "0" for a,b in zip(h[:128],h[128:]))
                        assert twins == bits[field+"_twins"]
                    score = {field:percent(x) for field,x in bits.items()}
                    score["weak_history"] = min(halves(bits["point"]))
                    row = dict(model=f+k, seed=s, salt=salt, depth=n, transfer=int(fresh), **score)
                    rows.append(row)
                    measures[k] = score
                m = measures["B"]
                gaps = {}
                if n==32:
                    gaps = dict(blocked=round(m["point"]-measures["Z"]["point"],4),
                                passive=round(m["point"]-measures["P"]["point"],4),
                                transferred=measures["X"]["donor"])
                check = dict(point=90, reverse=90, pen=85, undo=90, real=90,
                             possible=90, after=90, joint_twins=85)
                if gaps:
                    check.update(blocked=20, passive=20, transferred=90)
                combine = {**m, **gaps}
                fail = [k for k,v in check.items() if combine[k]<v]
                summary.append(dict(model=f, seed=s, salt=salt, depth=n, transfer=int(fresh),
                                    **combine, passed=int(not fail), misses="|".join(fail)))
                rng = np.random.default_rng([salt,n,int(fresh),731])
                sample = rng.integers(128,size=(2000,128))
                fields = ["point", "reverse","pen","undo","possible","joint_twins","complete_twins","intrusion"]
                ci = cluster(result["B"]["bits"], fields, sample)
                intervals.append(dict(tag=tag, salt=salt, depth=n, transfer=bool(fresh), ci=ci))
        left, right = practice
        assert all(left[field]==right[field] for field in ("first","last","practice","seed","updates","batch"))
        assert abs(left["parameters"]/right["parameters"]-1)<.01
    for file, rec in (("per_panel.csv",rows),("decisions.csv",summary)):
        keys = list(dict.fromkeys(k for r in rec for k in r))
        with (folder/file).open("w", encoding="utf-8", newline="") as handle:
            out = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
            out.writeheader()
            out.writerows(rec)
    (folder/"intervals.json").write_text(json.dumps(intervals, indent=1, allow_nan=False)+"\n",
                                        encoding="utf-8", newline="\n")
    print("checked", len(rows), "configurations,", sum(i["passed"] for i in summary), "of",len(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("code", default="R3B", nargs="?")
    args = p.parse_args()
    report(args.code)

"""HP. Score the independent causal and storage controls from saved records."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from project_report import ORDER
from joint_report import pct


def grade(z):
    def one(key):
        d = z[key]
        q = d["one"]
        good = pct(q,"sentence")>=70 and pct(q,"both")>=65 and pct(q,"pairs")*2>=50
        lost = pct(q,"both")-pct(d["separate"],"both")
        swap = d["exchange"]
        moves = pct(swap["donor"],"both")>=60 and pct(q,"both")-pct(swap,"both")>=40
        def effect(row):
            better = row["coupled"]["wins"]
            return better>=.65*q["n"] and better-row["individual"]["wins"]>=.2*q["n"]
        return dict(F=good,I=good and lost>=25,X=good and moves,D=all(effect(d[k]) for k in ("question","action")))
    a,b = one("S"),one("N")
    return dict(E=True,**a,N=all(b.values()))


def inspect(z,key,ex):
    d = z[key]
    h = {"S":6,"N":9}[key]
    assert d["parity"] and d["n"]==384 and d["depth"]==h
    for t in ("question","action"):
        r = d[t]
        assert 0<=min(r["error"])<=max(r["error"])<=.001
        for k in ("coupled","individual"):
            x = r[k]
            assert 0<=x["wins"]<=384 and len(x["example"])==2
            assert all(len(row)==h for row in x["example"]+x["distribution"])
            assert len(x["distribution"])==3 and x["median_other"]>=0
            assert all(0<=a<=b<=c for a,b,c in zip(*x["distribution"]))
    assert len(ex)==2 and ex[0]["lines"][-2:]==ex[1]["lines"][-2:]
    assert ex[0]["centres"]==ex[1]["centres"] and ex[0]["path"][-1]!=ex[1]["path"][-1]
    for mode in ("normal","one","separate","exchange","donor"):
        q = d[mode] if mode!="donor" else d["exchange"]["donor"]
        assert 0<=2*q["pairs"]<=q["both"]<=min(q["sentence"],q["held"])<=q["n"]==384
        assert q["both"]>=q["sentence"]+q["held"]-q["n"]
        assert 0<=q["within_one"]<=q["held"] and q["sentence"]<=q["finished"]<=q["n"]
        if mode!="donor":
            assert all(len(x["path"])==h+1 and len(x["lines"])==3*h+2
                       and len(x["outcomes"][mode]["final"])==10 for x in ex)
    assert d["exchange"]["both"]+d["exchange"]["donor"]["both"]<=384


def report(export):
    root = HERE/"results"/"HP"
    lines = ["HP | What did storage do? New pairs. 384 histories and 192 pairs on each row.",
             "One step during speech and movement, twelve steps on history. Full uses twelve for all.",
             "Joint = exact sentence and all final ten positions within 1.5 px. Fine = 1 px hold.",
             "Independent uses individual fits at matched norm. Exchange swaps just the matrix product.",
             "Last two columns compare terminal weights, both coupled / independent, question then move.",
             "Run links   one step                             full   independent  exchange   terminal wins",
             "            said held fine both pairs            both      both       own donor     Q         move"]
    records = {}
    errors = []
    for name in ORDER:
        def read(k):
            p = root/f"HP_{name}_{k}.json"
            if export:
                save_json(p,load_json(WORK/p.name),compact=k=="examples")
            return load_json(p)
        z = read("result")
        examples = read("examples")
        base = load_json(HERE/"results"/"H1R"/f"H1R_{name}_alias_result.json")
        assert z["meta"]==base["meta"] and z["salt"]==628771 and z["name"]==name
        assert z["started"]<=z["ended"]
        if name[0]=="G":
            twin = records["C"+name[1]][0]
            assert twin["meta"]["practice"]==z["meta"]["practice"]
            assert all(abs(twin["meta"][k]/z["meta"][k]-1)<.01 for k in ("total","trainable"))
            assert all(twin[k]["inputs"]==z[k]["inputs"] for k in ("S","N"))
        for k in "SN":
            inspect(z,k,examples[k])
            d = z[k]
            errors.extend(d[t]["error"] for t in ("question","action"))
            assert d["inputs"]!=base[k]["inputs"]
            take = [d["one"][u] for u in ("sentence","held","within_one","both","pairs")]
            rest = [d["normal"]["both"],d["separate"]["both"],d["exchange"]["both"],d["exchange"]["donor"]["both"]]
            winds = [f'{d[t]["coupled"]["wins"]:3}/{d[t]["individual"]["wins"]:3}' for t in ("question","action")]
            lines.append(f"{name}   {d['depth']}     "+" ".join(f"{i:4}" for i in take)+
                         f"         {rest[0]:4}      {rest[1]:4}       {rest[2]:4} {rest[3]:4}    "+"   ".join(winds))
        records[name] = z,grade(z)
    lines.append("\nMaximum error reconstructing P, M and a'M  "+" ".join(f"{max(x):.8f}" for x in zip(*errors)))
    lines.append("All matched state, motion and output checks passed. Percentiles 10/50/90 in raw files.")
    lines.append("\nMedian absolute coefficient by true chain position, terminal last, question and action.")
    for name,(z,_) in records.items():
        m = z["meta"]
        lines.append(f"{name} {m['total']} parameters / {m['trainable']} trained / {m['state']} state values")
        for k in "SN":
            for what in ("question","action"):
                for which in ("coupled","individual"):
                    x = z[k][what][which]
                    path = x["distribution"][1]
                    lines.append(f"{k} {what:8} {which:10} "+" ".join(f"{v:.4f}" for v in path)+
                                 f"   other final {x['median_other']:.4f}")
    for a in "CG":
        for k in "EFIXDN":
            ok = [records[a+i][1][k] for i in "123"]
            lines.append(a+" "+k+" "+"".join("P" if v else "F" for v in ok)+
                         (" PASS" if all(ok) else " FAIL")+(" RIGHT" if all(ok)==(k=="E") else " WRONG"))
    for k in "FIXD":
        hit = records["C1"][1][k]
        lines.append(f"Discovery prediction C1 only {k} "+("RIGHT" if hit else "WRONG"))
    txt = "\n".join(lines)+"\n"
    p = root/"digest.txt"
    if export:
        p.write_text(txt,encoding="utf-8",newline="\n")
    assert p.read_text(encoding="utf-8")==txt
    print(txt)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)

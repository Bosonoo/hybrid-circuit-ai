"""V2b. Count whole replies and check what each source could have offered."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json,words
from several_cases import N,PANELS,SALT,build
from several_words import ACK

ORDER = [a+s for s in "123" for a in "CG"]
COLUMNS = ("exact","available","whole","changed","stale","kept","max_exact","max_offer",
           "done","ack","history","quiet","intervals","presses")


def counts(rows,r,other=False,donor=False):
    total = {k:0 for k in COLUMNS}
    records = r["other"] if other else r["records"]
    assert len(rows)==len(records)==len(r["history"])==N
    for t,h,a in zip(rows,r["history"],records,strict=True):
        assert len(t["history"])==len(h) and len(a)==len(t["targets"])
        n = m = 0
        for i,x in enumerate(a):
            name = t["old"][(i+1)%len(a)] if donor else t["current"][i]
            label = t["donor" if donor else "targets"][i]
            assert len(x["offers"])==2
            answered = x["said"]==label and x["ended"]
            offered = name in x["offers"]
            if answered:
                assert offered and any(x["offers"][u]==name for u in x["source"])
            if i in t["changed"]:
                total["changed"] += int(answered)
                total["stale"] += int(t["old"][i] in words(x["said"]))
            else:
                total["kept"] += int(answered)
            n += int(answered)
            m += int(offered)
            total["done"] += int(x["ended"])
        total["exact"] += n
        total["available"] += m
        total["whole"] += int(n==len(a))
        total["max_exact"] = max(total["max_exact"],n)
        total["max_offer"] = max(total["max_offer"],m)
        if not other:
            total["ack"] += sum(x["said"]==ACK and x["ended"] for x in h)
            total["history"] += len(h)
            total["intervals"] += len(a)+len(h)
            total["quiet"] += sum(not(x["move"] or x["ink"]) for x in a+h)
            total["presses"] += sum(x["ink"] for x in a+h)
    assert total["exact"]==total["kept"]+total["changed"]
    return total


def decision(k,z):
    n = 4 if k=="F" else 3
    ok = 10*z["exact"]>=9*n*N and 5*z["whole"]>=4*N
    if k=="C":
        ok &= 10*z["changed"]>=18*N and 10*z["kept"]>=9*N and 20*z["stale"]<=2*N
    return ok


def verify(record,stats,lines):
    trials = record["D"]["checks"]
    assert len(trials)==12 and all(0<=x["violation"]<=x["covered"]<=96 for x in trials)
    m,s,w = (max(x[k] for x in trials) for k in ("matrix","spelling","witness"))
    v,a = (sum(x[k] for x in trials) for k in ("violation","covered"))
    lines.append("  Largest error on matrix %.8g, score %.8g, witness %.8g, inconsistent winners %d/%d."%
                 (m,s,w,v,a))
    return (max(m,s)<=.00001 and w==0 and v==0 and stats["max_exact"]<=stats["max_offer"]<=2)


def fetch(name,prefix,folder,export):
    path = folder/f"{prefix}_{name}_several_result.json"
    if export:
        save_json(path,load_json(WORK/path.name),compact=True)
    x = load_json(path)
    assert x["salt"]==SALT and x["name"]==name and prefix==x["prefix"] and x["ticks"]==20
    base = load_json(HERE/"results/Q1R"/f"Q1R_{name}_language_result.json")["meta"]
    assert x["meta"]["ended"]<=x["started"]<=x["ended"]
    if prefix=="V2b":
        assert x["meta"]==base
    else:
        m = x["meta"]
        assert m["previous"]=="Q1R" and m["parent"]==base["practice"] and m["model_parent"]==base["model_hash"]
        assert m["total"]==base["total"]+m["added"] and m["state"]==base["state"]
        assert m["blocked"]==prefix.endswith("u")
    return x,base


def measure(x,lines):
    tag,name = x["prefix"],x["name"]
    values = {}
    for k in PANELS:
        rows,h = build(int(name[1]),k)
        assert x[k]["inputs"]==h
        if k=="D":
            original = rows
        if k=="S":
            assert rows==original
            assert x[k]["history"]==x["D"]["history"]
            for row,first,sequence in zip(rows,x["D"]["records"],x[k]["records"],strict=True):
                j = row["order"][0]
                assert first[j]==sequence[j]
        values[k] = counts(rows,x[k])
    if tag!="V2b":
        values["swap"] = counts(original,x["D"],True)
        values["donor"] = counts(original,x["D"],True,True)
    for k,r in values.items():
        lines.append(f"{tag} {name} {k:<5} "+" ".join(str(r[c]) for c in COLUMNS))
    return values


def roll(tag,arm,grades,expect,lines):
    for k,y in expect.items():
        marks = [grades[tag,arm+i][k] for i in "123"]
        lines.append(tag+" "+arm+" "+k+" "+"".join("P" if v else "F" for v in marks)+
                     (" PASS" if all(marks) else " FAIL")+(" RIGHT" if y==all(marks) else " WRONG"))


def finish(folder,lines,export):
    body = "\n".join(lines)+"\n"
    dest = folder/"digest.txt"
    if export:
        dest.write_text(body,encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==body
    print(body)


def report(export=False):
    folder = HERE/"results"/"V2b"
    lines = ["V2b | Six Q1R parents. One triple in D. Same three separately in P.",
             "192 groups. Three questions (576) or four on F (768). Changes and stale on C /384.",
             "Actual complete replies in the evidence. Other than B and D these are descriptive.",
             "Run panel "+" ".join(COLUMNS)]
    results = {}
    for name in ORDER:
        x,base = fetch(name,"V2b",folder,export)
        values = measure(x,lines)
        results["V2b",name] = dict(B=verify(x,values["D"],lines),D=decision("D",values["D"]),meta=base)
        if name[0]=="G":
            peer = results["V2b","C"+name[1]]["meta"]
            assert peer["practice"]==base["practice"] and abs(peer["total"]/base["total"]-1)<.01
    for arm in "CG":
        roll("V2b",arm,results,dict(B=True,D=False),lines)
    finish(folder,lines,export)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)

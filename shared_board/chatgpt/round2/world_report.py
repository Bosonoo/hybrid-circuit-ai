"""DW1. Rebuild all questions, exact replies, gates and restarts without checkpoints."""
from pathlib import Path
import sys
import argparse
import math
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_text import (Codec,Text,BENCH,LONG,PANEL,world,restart_cases,restore,pack,
                        SAMPLE_WANT,source_id,NAMES)
from world_fit import make,size,UPDATES,BATCH,POOL,PEAK
from lessons import HERE,WORK,load_json,save_json

PRIMARY = ("V0","B1","B2","B3","B4","B5","B6","B7","B8")
MARKS = PRIMARY+("N","R","A","S","H")
EXTRA = ("remembered","namedOld","recallOld","namedNew","recallNew","altered","first")
SPEECH = tuple(world.KINDS)
SHORT = ("short","fresh")
SKILLS = ("told","far","unknown","named","corrected","sessions","all")
DIAG = ("told","named","corrected","unknown","first")
BOTH = ("C","G")


def show(x):
    a,b = x
    return f"{a}/{b} ({100*a/b:.2f})" if b else "-"


def pc(x):
    return 100*x[0]/x[1]


def validate_answers(obj,codec,n):
    a = restore(obj)
    assert len(a)==n and pack(a)==obj
    for v in obj["table"]:
        assert isinstance(v,str) and "\n" not in v[:-1] and len(v)<=25*max(map(len,codec.lex))
        assert set(v)<=set("".join(codec.lex))
    return a


def reopen(a,b,c,rows,m):
    assert a["model"]==b["model"]==m["model_hash"]
    assert a["inputs"]==source_id(repr(rows).encode())
    assert b["inputs"]==source_id(repr([v[1] for v in rows]).encode())
    assert a["before"]==b["before"]
    n = sum(len(r[0]) for r in rows)
    y = [v+"\n" for r in rows for v in r[2]]
    one = validate_answers(a["first"],c,n)
    two,other = [validate_answers(d["second"],c,len(y)) for d in (a,b)]
    all_y = validate_answers(a["whole"],c,n+len(y))
    i,j,p = 0,0,0
    for u,v,w in rows:
        assert len(v)==len(w)
        length = len(u)+len(v)
        assert all_y[p:p+length]==one[i:i+len(u)]+two[j:j+len(v)]
        i,j,p = i+len(u),j+len(v),p+length
    def same(x,y):
        return [sum(v==w for v,w in zip(x,y,strict=True)),len(x)]
    s = one[:7]+other[:6]
    sample = same(s,[v+"\n" for v in SAMPLE_WANT])
    short = same(two[:6],other[:6])
    extended = same(two[6:],other[6:])
    accuracy = same(y[6:],other[6:])
    assert len(rows)==129 and len(s)==13
    return dict(mark=two==other,sample=sample,short=short,extended=extended,
                accuracy=accuracy,end=a["end"]==b["end"],example=s)


def grade(scores,n,k,restart):
    def get(a,key,mode="full"):
        return pc(scores[n][a][mode][key])
    def val(key,mode="full"):
        return get(k,key,mode)
    z = dict(V0=abs(val("told")-val("told","carry"))<=10,B1=val("told")>=75,
             B2=val("far")>=50,B3=val("unknown")>=90,
             B4=get(LONG[SHORT.index(k)],"told")>=60,
             B5=val("named")>=90,B6=val("corrected")>=90)
    z["B7"] = all(z[f"B{i}"] for i in range(1,7))
    z["B8"] = restart["mark"]
    z["N"] = min(val(j) for j in ("namedNew","recallNew"))>=75
    z["R"] = min(val(j) for j in SPEECH+("altered",))>=75
    z["A"] = (z["B1"] and z["B6"] and val("named")-val("named","links")<=5
              and all(val(j)-val(j,"links")>=30 for j in ("told","corrected")))
    z["S"] = val("sessions")>=60
    other = ({"C":"G","G":"C"}[n[0]])+n[1]
    z["H"] = z["B7"] and z["N"] and z["R"] and all(
        val(j)-pc(scores[other][k]["full"][j])>=10 for j in ("told","corrected"))
    assert tuple(z)==MARKS
    return z


def summarize(scores,opening,meta,tag):
    lines = [f"{tag} | One network from the beginning. Exact answers including final newline.",
             "Every fraction gives correct and total, with percent in parentheses.",
             "Short 7000 and fresh 7200. Long 7001 and extended 7201.",
             "C circuit. G matched GRU. Both get learned changeable links.",
             "B5 includes the withheld combinations in their actual proportions.",
             "Place is the room problem. First is told in the first session of each reader.",
             "Sessions only counts untruncated sessions, all replies correct.",
             "Statistics include every complete reply, even from a truncated final session.",""]
    for n,m in meta.items():
        lines.append(f"{n} parameters {m['total']} state {m['state']} practice {m['practice']}")

    for k in BENCH:
        for heading,columns in (("Core",SKILLS),("Picture and correction",EXTRA),("Told by kind",SPEECH),
                                ("Other replies",("tell","change","fill"))):
            lines.extend(["",k+" / "+heading+" | "+" | ".join(columns)])
            for n in NAMES:
                a = scores[n][k]["full"]
                lines.append(n+" | "+" | ".join(show(a[j]) for j in columns))
        if k in SHORT:
            lines.extend(["",k+" / starting conditions and removals | "+" | ".join(DIAG)])
            for n in NAMES:
                for mode in PANEL:
                    a = scores[n][k][mode]
                    lines.append(n+" "+mode+" | "+" | ".join(show(a[j]) for j in DIAG))
    lines.extend(["","Cold reload in a second process. First two columns test identity, next two accuracy.",
                  "Run | final six same | 128 suffixes same by turn | sample | suffix | identical final state"])
    for n in NAMES:
        r = opening[n]
        lines.append(n+" | "+" | ".join(show(r[j]) for j in ("short","extended","sample","accuracy"))
                     +" | "+str(r["end"]))
    lines.extend(["","What the thirteen prompts elicited. Literal replies, including newline."])
    for i,want in enumerate(SAMPLE_WANT):
        lines.append(f"{i+1:2d} expected {repr(want+chr(10))}")
        for arm in BOTH:
            lines.append("  "+"  ".join(n+" "+repr(opening[n]["example"][i]) for n in NAMES if n[0]==arm))
    lines.append("")
    verdicts = {}
    for k in SHORT:
        for n in NAMES:
            z = grade(scores,n,k,opening[n])
            verdicts[k,n] = z
            lines.append(k+" "+n+" "+" ".join(j+("+" if v else "-") for j,v in z.items()))
    lines.append("Both reader pairs, all three seeds")
    for arm in BOTH:
        passed = [j for j in MARKS if all(z[j] for (k,n),z in verdicts.items() if n[0]==arm)]
        lines.append(arm+" pass "+(" ".join(passed) or "none"))
        lines.append(arm+" miss "+(" ".join(j for j in MARKS if j not in passed) or "none"))
    return "\n".join(lines)+"\n"


def check_meta(n,m,c,tag,factory,steps):
    net = factory(n)
    assert (m["tag"],m["name"],m["updates"],m["batch"],m["peak"])==(tag,n,steps,BATCH,PEAK)
    assert m["total"]==size(net) and m["state"]==sum(t.numel() for t in net.rest(1))
    assert m["vocabulary"]==c.hash and m["pairs"]==POOL
    assert len(m["log"])==steps//300 and all(math.isfinite(v) for v in m["log"])
    assert m["started"]<m["ended"] and m["model_hash"]!=m["model_parent"]
    for kind in ("model_hash","model_parent","practice","pool","last","carried"):
        assert re.fullmatch("[a-f0-9]{64}" if kind.startswith("model") else "[a-f0-9]{32}",m[kind])


def report(export=False,tag="DW1",factory=make,steps=UPDATES):
    folder = HERE/"results"/tag
    src = WORK if export else folder
    c = Codec()
    books = {k:Text(c,k) for k in BENCH}
    rows = restart_cases(c)
    scores,opening,meta = {},{},{}
    def artifact(n,suffix):
        path = f"{tag}_{n}_{suffix}.json"
        obj = load_json(src/path)
        if export:
            save_json(folder/path,obj,compact=True)
        return obj
    for n in NAMES:
        data = artifact(n,"result")
        m = data["model"]
        check_meta(n,m,c,tag,factory,steps)
        if export:
            assert m==load_json(WORK/f"{tag}_{n}_train.json")
        meta[n] = m
        assert set(data["scores"])==set(books)
        scores[n] = {}
        for k,book in books.items():
            row = data["scores"][k]
            assert row["stream"]==book.summary() and set(row["modes"])==set(book.modes)
            modes = {}
            for mode,d in row["modes"].items():
                a = validate_answers(d["answers"],c,len(book.y))
                counts = book.first_right(a)
                assert counts==d["counts"]
                modes[mode] = counts
            scores[n][k] = modes
        opening[n] = reopen(artifact(n,"evening"),artifact(n,"morning"),c,rows,m)
    assert len({m["practice"] for m in meta.values()})==3
    if tag=="DW1" and export:
        from world_practice_check import check
        check()
    for s in "123":
        x,y = meta["C"+s],meta["G"+s]
        if tag=="DW1":
            row = load_json(folder/f"{tag}_input_{s}_result.json")
            assert 0<row["distinct"]<=row["practice_count"]
            assert all(row[j]==x[j]==y[j] for j in ("last","pool","practice","vocabulary",
                                                     "practice_count","pairs","updates"))
        assert abs(x["total"]/y["total"]-1.)<.01
        for j in ("graph","pool","practice","vocabulary","last","state","practice_count"):
            assert x[j]==y[j],j
    text = summarize(scores,opening,meta,tag)
    digest = folder/"digest.txt"
    if export:
        digest.write_text(text,encoding="utf-8",newline="\n")
    assert digest.read_text(encoding="utf-8")==text
    print(text,end="")
    return scores,opening,meta


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)

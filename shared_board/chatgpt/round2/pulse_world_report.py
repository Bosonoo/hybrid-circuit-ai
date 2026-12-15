"""PW1. Recount the two pairs of readers, including fixed-message interventions."""
from pathlib import Path
import argparse
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_report import (Text,Codec,BENCH,PANEL,SHORT,LONG,SKILLS,EXTRA,DIAG,SPEECH,MARKS,
                          grade,validate_answers,check_meta,show,pc,reopen,restart_cases,SAMPLE_WANT)
from world_turn_report import newgroups
from pulse_world import TAG,NAMES,STEPS,make,ARMS,PROBES
from lessons import HERE,WORK,save_json,load_json

OPPONENT = dict(C="GP",F="G",G="C",P="C")
FORECAST = {a:{"V0","B3","B5","B8"} for a in ARMS}
for a in "CP":
    FORECAST[a].update(("B1","B2","B6","D"))
FORECAST["C"].add("M")
STATE = dict(C=6480,F=80,G=58,P=6480)


def controls(book,c,raw,altered,arm):
    assert set(altered)==set(PROBES)
    full = raw["full"]
    if arm in "FG":
        assert full==raw["links"] and raw["cells"]==raw["both"]
    ans = {}
    for mode,entry in altered.items():
        assert entry["end"]==full["end"] and re.fullmatch(r"[a-f0-9]{32}",entry["end"])
        replies = validate_answers(entry["answers"],c,len(book.y))
        ans[mode] = book.first_right(replies)
        assert ans[mode]==entry["counts"]
    return ans


def assess(scores,changes,reload,n,k):
    # Use the common DW1 arithmetic, once for each required opponent.
    # C and G here are just aliases for the two arguments of that function.
    key = n[1]
    checks = []
    for other in OPPONENT[n[0]]:
        paired = {"C"+key:scores[n],"G"+key:scores[other+key]}
        checks.append(grade(paired,"C"+key,k,reload[n]))
    v = {j:all(r[j] for r in checks) for j in MARKS}
    def know(name,mode):
        return pc(scores[name][k][mode]["told"])
    def probe(mode):
        return pc(changes[n][k][mode]["told"])
    now = know(n,"full")
    if n[0]=="C":
        v["M"] = (now>=50 and now-know("F"+key,"full")>=15 and now-know(n,"links")>=15)
    v["D"] = now>=50 and now-probe("early")>=15
    v["U"] = now>=50 and now-probe("low")<=5 and now-probe("hold")>=10
    return v


def digest(meta,scores,changes,opening,tag,forecast):
    lines = [tag+" | Whole messages. Each row is a count over its denominator with percent.",
             "C circuit, F circuit with fixed links, G ordinary GRU, P GRU with connection memory.",
             "Last three columns in the design table are trained parameters, cross-turn state and practice.",
             "Short 7000, long 7001. Fresh 7200, extended 7201. New pictures were never taught.",
             "B5 includes familiar and new pictures. Sessions require every reply in an untruncated visit.",
             "First is the told score at the start of each reader. All counts require the final newline.",
             "Links or cells means clearing those components before every message.",
             "Early, hold and low change the reading alone. Later messages always see the intact state.",""]
    for n in NAMES:
        z = meta[n]
        lines.append(f"{n} {z['total']} {z['state']} {z['practice']}")
    for k in BENCH:
        for heading,fields in (("core",SKILLS),("drawing",EXTRA),("told by kind",SPEECH),
                               ("rest",("tell","change","fill"))):
            lines.extend(["",k+" / "+heading+" | "+" | ".join(fields)])
            for n in NAMES:
                lines.append(n+" | "+" | ".join(show(scores[n][k]["full"][j]) for j in fields))
        if k not in SHORT:
            continue
        lines.extend(["",k+" / interventions | "+" | ".join(DIAG)])
        for n in NAMES:
            for mode,z in {**scores[n][k],**changes[n][k]}.items():
                lines.append(n+" "+mode+" | "+" | ".join(show(z[j]) for j in DIAG))
        lines.extend(["",k+" / told percentage point losses, intact minus changed",
                      "run "+" ".join(m.rjust(8) for m in (*PANEL[1:],*PROBES))])
        for n in NAMES:
            r = {**scores[n][k],**changes[n][k]}
            lines.append(n+"  "+" ".join(f'{pc(r["full"]["told"])-pc(r[m]["told"]):8.2f}'
                                       for m in (*PANEL[1:],*PROBES)))
    lines.extend(["","Restart | last six same | other suffixes same | all 13 correct by turn | "
                  "other suffix accuracy | end state identical"])
    for n in NAMES:
        r = opening[n]
        lines.append(n+" | "+" | ".join(show(r[j]) for j in ("short","extended","sample","accuracy"))
                     +" | "+str(r["end"]))
    lines.append("")
    for i,s in enumerate(SAMPLE_WANT):
        lines.append(f"{i+1:2d} expected {repr(s+chr(10))}")
        for arm in ARMS:
            lines.append("  "+"  ".join(n+" "+repr(opening[n]["example"][i]) for n in NAMES if n[0]==arm))
    lines.append("")
    marks = {}
    for k in SHORT:
        for n in NAMES:
            row = assess(scores,changes,opening,n,k)
            marks[n,k] = row
            lines.append(k+" "+n+" "+" ".join(j+("+" if v else "-") for j,v in row.items()))
    lines.append("Every seed on both pairs")
    for a in ARMS:
        keys = list(marks[a+"1","short"])
        yes = [j for j in keys if all(r[j] for (n,k),r in marks.items() if n[0]==a)]
        failed = [j for j in keys if j not in yes]
        assert forecast[a]<=set(keys)
        wrong = [j for j in keys if (j in yes)!=(j in forecast[a])]
        for name,vals in (("pass",yes),("miss",failed),("wrong forecasts",wrong)):
            lines.append(a+" "+name+" "+(" ".join(vals) or "none"))
    return "\n".join(lines)+"\n"


def report(export=False,tag=TAG,factory=make,steps=STEPS,forecast=FORECAST):
    folder = HERE/"results"/tag
    src = WORK if export else folder
    c = Codec()
    books = {k:Text(c,k) for k in BENCH}
    rows = restart_cases(c)
    scores,changes,meta,opening = {},{},{},{}
    def record(n,suffix):
        path = f"{tag}_{n}_{suffix}.json"
        obj = load_json(src/path)
        if export:
            save_json(folder/path,obj,compact=True)
        return obj
    for n in NAMES:
        data = record(n,"result")
        m = data["model"]
        check_meta(n,m,c,tag,factory,steps)
        if export:
            assert m==load_json(WORK/f"{tag}_{n}_train.json")
        assert m["state"]==STATE[n[0]] and m["graph"]
        meta[n] = m
        assert set(data["scores"])==set(books) and set(data["change"])==set(SHORT)
        scores[n] = {k:newgroups(data["scores"][k],b,c) for k,b in books.items()}
        changes[n] = {k:controls(books[k],c,data["scores"][k]["modes"],data["change"][k],n[0])
                      for k in SHORT}
        opening[n] = reopen(record(n,"evening"),record(n,"morning"),c,rows,m)
    assert len({m["practice"] for m in meta.values()})==3
    for s in "123":
        prior = load_json(HERE/"results"/"DW1"/f"DW1_input_{s}_result.json")
        values = [meta[a+s] for a in ARMS]
        assert meta["C"+s]["model_parent"]==meta["F"+s]["model_parent"]
        sizes = [v["total"] for v in values]
        assert max(sizes)/min(sizes)<1.01
        for m in values:
            for label in ("last","pool","practice","vocabulary","practice_count","pairs","updates"):
                assert prior[label]==m[label],(s,label)
    text = digest(meta,scores,changes,opening,tag,forecast)
    path = folder/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text,end="")
    return meta,scores,changes,opening


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)

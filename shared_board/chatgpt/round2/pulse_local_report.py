"""PW1R. Recount all answers without a model. Earlier PW1 is evaluated on a third pair too."""
import argparse
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_local_exam import TAG,OLD,ADDED,NAMES,STEPS
from pulse_local import make,ARMS
from pulse_world_report import (Text,Codec,BENCH,STATE,SKILLS,SPEECH,EXTRA,DIAG,HERE,WORK,
                                save_json,load_json,check_meta,controls,newgroups,assess,
                                reopen,restart_cases,show,pc,validate_answers)
from pulse_world import make as parent

PAIRS = (("short","long"),("fresh","extended"),("third","longer"))
BEFORE = {a:{"V0","B5","B8"} for a in ARMS}
BEFORE["C"].update(("B1","B2","B3","B4","S","M","D"))
AFTER = {a:b.copy() for a,b in BEFORE.items()}
AFTER["C"].update(("B6","B7","A","L","K"))
TYPES = ("told","corrected","named","sessions","far","unknown","recallNew","namedNew")
REQUIRED = ("practice","vocabulary","practice_count","pairs","batch","updates","pool","state","last")


def flat_record(row,book,c):
    assert re.fullmatch("[a-f0-9]{32}",row["end"])
    answers = validate_answers(row["answers"],c,len(book.y))
    z = book.first_right(answers)
    assert row["counts"]==z
    return z


def read_all(tag,c,books,rows,export):
    before = tag==OLD
    inside = HERE/"results"/tag
    extra = HERE/("checks" if before else "results")/TAG
    meta,counts,probe,opened,flat = {},{},{},{},{}
    def read(folder,fn):
        copy = export and (not before or folder==extra)
        obj = load_json((WORK if copy else folder)/fn)
        if copy:
            save_json(folder/fn,obj,compact=True)
        return obj
    for n in NAMES:
        def load(part):
            return read(inside,f"{tag}_{n}_{part}.json")
        raw = load("result")
        z = read(extra,f"{TAG}_{tag}_{n}_extra.json")
        m = meta[n] = raw["model"]
        assert m==z["model"] and m["graph"] and m["state"]==STATE[n[0]]
        check_meta(n,m,c,tag,parent if before else make,STEPS)
        if export:
            assert m==load_json(WORK/f"{tag}_{n}_train.json")
        if not before:
            old = load_json(HERE/"results"/OLD/f"{OLD}_{n}_result.json")["model"]
            assert all(old[j]==m[j] for j in REQUIRED)
            assert old["model_parent"][:32]==z["start"]
            assert m["total"]-old["total"]==(480 if n[0] in "CP" else 0)
            assert (old["model_parent"]==m["model_parent"])==(n[0] in "FG")
        opened[n] = reopen(load("evening"),load("morning"),c,rows,m)
        assert set(raw["scores"])==set(BENCH) and set(raw["change"])=={"short","fresh"}
        assert set(z["scores"])==set(ADDED)
        data = dict(raw["scores"],third=z["scores"]["short"],longer=z["scores"]["long"])
        q = dict(raw["change"],third=z["probes"])
        counts[n] = {k:newgroups(data[k],b,c) for k,b in books.items()}
        probe[n] = {k:controls(books[k],c,data[k]["modes"],y,n[0]) for k,y in q.items()}
        assert set(z["flat"])==(set(books) if not before and n[0] in "CP" else set())
        flat[n] = {k:flat_record(y,books[k],c) for k,y in z["flat"].items()}
    assert len({m["practice"] for m in meta.values()})==3
    for seed in "123":
        r = [meta[a+seed] for a in ARMS]
        assert all(all(m[j]==r[0][j] for j in REQUIRED if j!="state") for m in r)
        sz = [m["total"] for m in r]
        assert max(sz)/min(sz)<1.01
    return meta,counts,probe,opened,flat


def pair_grade(n,pair,current,previous):
    _,scores,changes,opened,flat = current
    short,long = pair
    pairs = {i:{"short":a[short],"long":a[long]} for i,a in scores.items()}
    altered = {i:{"short":a[short]} for i,a in changes.items()}
    marks = assess(pairs,altered,opened,n,"short")
    if previous:
        def rate(book,key,table=scores):
            return pc(table[n][book]["full"][key])
        def gain(book,key):
            return rate(book,key)-rate(book,key,previous[1])
        marks["L"] = marks["B7"] and rate(long,"sessions")>=15 and rate(long,"far")>=50
        marks["I"] = (marks["L"] and gain(long,"sessions")>=8 and gain(long,"told")>=4
                      and min(gain(short,j) for j in ("told","corrected","named"))>=-2)
        if n[0] in "CP":
            marks["K"] = (marks["B1"] and marks["B4"] and
                          all(rate(b,"told")-pc(flat[n][b]["told"])>=10 for b in pair))
    return marks


def describe(tag,current,previous):
    meta,scores,probe,opened,flat = current
    forecast = AFTER if previous else BEFORE
    lines = [tag,"Short and long 7000 7001. Fresh and extended 7200 7201. Third and longer 8100 8101.",
             "Counts require whole answers and final newline. Sessions require all turns.",
             "V0 through U from PW1 on every pair. L long accuracy. I improvement over PW1.",
             "K relies on gain. Flat forces the multiplier to one with every weight unchanged.",
             "Run | trained parameters | cross-turn state | practice"]
    for n,m in meta.items():
        lines.append(f"{n} {m['total']} {m['state']} {m['practice']}")
    marks = {}
    for pair in PAIRS:
        for k in pair:
            for block,fields in (("core",SKILLS),("drawing",EXTRA),("told by kind",SPEECH),
                                 ("rest",("tell","change","fill"))):
                lines.extend(["",k+" / "+block+" | "+" | ".join(fields)])
                for n in NAMES:
                    lines.append(n+" | "+" | ".join(show(scores[n][k]["full"][j]) for j in fields))
            lines.extend(["",k+" / interventions | "+" | ".join(DIAG)])
            for n in NAMES:
                series = dict(scores[n][k],**probe[n].get(k,{}))
                if k in flat[n]:
                    series["flat"] = flat[n][k]
                for mode,q in series.items():
                    lines.append(n+" "+mode+" | "+" | ".join(show(q[j]) for j in DIAG))
            if previous:
                lines.append(k+" / difference from same PW1 run in percentage points | "+" | ".join(TYPES))
                for n in NAMES:
                    d = [pc(scores[n][k]["full"][j])-pc(previous[1][n][k]["full"][j]) for j in TYPES]
                    lines.append(n+" | "+" | ".join(f"{v:+.2f}" for v in d))
        for n in NAMES:
            row = marks[n,pair] = pair_grade(n,pair,current,previous)
            lines.append(pair[0]+" "+n+" "+" ".join(j+("+" if v else "-") for j,v in row.items()))
    lines.append("Restart | last six same | other suffixes same | sample exact | other suffix exact | exact state")
    for n in NAMES:
        r = opened[n]
        lines.append(n+" | "+" | ".join(show(r[j]) for j in ("short","extended","sample","accuracy"))
                     +" | "+str(r["end"]))
    lines.append("All seeds and all three pairs")
    for a in ARMS:
        keys = list(marks[a+"1",PAIRS[0]])
        assert forecast[a]<=set(keys)
        yes = [j for j in keys if all(r[j] for (n,p),r in marks.items() if n[0]==a)]
        failed = [j for j in keys if j not in yes]
        wrong = [j for j in keys if (j in yes)!=(j in forecast[a])]
        for name,vals in (("pass",yes),("miss",failed),("wrong forecasts",wrong)):
            lines.append(a+" "+name+" "+(" ".join(vals) or "none"))
    return "\n".join(lines)+"\n"


def report(export=False,earlier=False):
    c = Codec()
    books = {k:Text(c,k) for k in BENCH}
    books.update(third=Text(c,"short",seed=ADDED["short"]),longer=Text(c,"long",seed=ADDED["long"]))
    assert len({repr(z.summary()) for z in books.values()})==6
    rows = restart_cases(c)
    previous = None
    for tag in ((OLD,) if earlier else (OLD,TAG)):
        copy = export and (tag==TAG or earlier)
        current = read_all(tag,c,books,rows,copy)
        content = describe(tag,current,previous)
        folder = HERE/("checks" if tag==OLD else "results")/TAG
        path = folder/"digest.txt"
        if copy:
            path.write_text(content,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==content
        print(content,end="")
        previous = current


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--earlier",action="store_true")
    a = p.parse_args()
    report(a.export,a.earlier)

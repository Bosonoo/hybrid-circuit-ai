"""DW1R paired report. No private model, practice examples or live state required."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,save_json,load_json
from world_more import NEW,OLD,CUTS
from world_revision import make,TAG,STEPS
from world_report import (grade,show,pc,validate_answers,report as core,SKILLS,SPEECH,NAMES,
                          EXTRA,SHORT,LONG,DIAG,MARKS,BOTH,Text,Codec,world)

SHAPES = ("namedNew","recallNew")
ROTATE = str.maketrans("6842","8426")
SEEN = ("told","unknown","namedOld","recallOld")


def conditions(book,c,z,base):
    assert z["stream"]==book.summary()==base["stream"]
    assert set(z["modes"])==set(CUTS)
    a,b = z["modes"]["rotate"],z["modes"]["uniform"]
    full = base["modes"]["full"]
    assert a["end"]==b["end"]==full["end"]
    original,rotated,flat = [validate_answers(d["answers"],c,len(book.y)) for d in (full,a,b)]
    normal = np.array([y==w for y,w in zip(original,book.y,strict=True)])
    ok = np.array([y==w.translate(ROTATE) for y,w in zip(rotated,book.y,strict=True)])
    draw = book.masks["remembered"] | book.masks["named"]
    assert set("".join(y for y,d in zip(book.y,draw) if d))<=set("6842\n")
    assert not (set("".join(y for y,d in zip(book.y,draw) if not d))&set("6842"))
    def count(hit,which):
        return [int((which&hit).sum()),int(which.sum())]
    saved = book.first_right(original)
    assert saved==full["counts"]
    cut = book.first_right(flat)
    stats = dict(saved=count(ok,draw&normal),turned=count(ok,draw),other=count(ok,~draw),
                 base=count(normal,~draw),same=count(np.array([u==v for u,v in zip(original,rotated)]),~draw))
    for key in SHAPES:
        stats[key] = saved[key]
        stats[key+"Flat"] = cut[key]
    return stats


def compare(before,after,read):
    def change(k,j):
        return pc(after[k]["full"][j])-pc(before[k]["full"][j])
    short = after["short"]["full"]
    last = after["long"]["full"]
    novel = min(pc(short[j]) for j in SHAPES)>=75
    move = all(change("short",j)>=15 for j in SHAPES)
    keep = all(change("short",j)>=-3 for j in SEEN) and change("long","told")>=-3
    fine = min(pc(a[j]) for a in (short,last) for j in SHAPES)>=90 and pc(last["sessions"])>=60
    lost = all(pc(read[j])-pc(read[j+"Flat"])>=30 for j in SHAPES)
    return dict(U=novel and move and keep,X=fine,Y=novel and pc(read["saved"])>=98 and lost)


def newgroups(data,book,c):
    assert data["stream"]==book.summary() and set(data["modes"])==set(book.modes)
    entries = {}
    for mode,z in data["modes"].items():
        out = validate_answers(z["answers"],c,len(book.y))
        counts = book.first_right(out)
        assert counts==z["counts"]
        entries[mode] = counts
    return entries


def report(export=False):
    c = Codec()
    folder = HERE/"results"/TAG
    source = WORK if export else folder
    # This also independently rechecks the original DW1 stream and answers.
    first,one,m1 = core()
    second,two,m2 = core(export,TAG,make,STEPS)
    books = {k:Text(c,k,seed=i) for k,i in NEW.items()}
    before = {k:Text(c,k) for k in SHORT}
    lines = ["DW1R | Additional short and long streams 7600 and 7601. Old endpoints on the same text.",
             "B8 uses the original cold-reload test. Fractions are exact with percentages.",
             "Short then long, same definitions as digest.txt."]
    repeat,causes = {},{}
    for label in (OLD,TAG):
        repeat[label] = {}
        for n in NAMES:
            name = f"{label}_{n}_later.json"
            z = load_json(source/name)
            if export:
                save_json(folder/name,z,compact=True)
            assert z["model"]==(m1 if label==OLD else m2)[n]
            assert set(z["scores"])==set(NEW)
            repeat[label][n] = {k:newgroups(z["scores"][k],b,c) for k,b in books.items()}
            if label==OLD:
                assert not z["changed"]
                continue
            for key in ("model_parent","vocabulary","practice","pairs","pool","last","batch",
                        "state","total","graph","updates","practice_count","peak"):
                assert m1[n][key]==m2[n][key],(key,n)
            assert set(z["changed"])==set(SHORT)|{"repeat"}
            origin = load_json(folder/f"{TAG}_{n}_result.json")["scores"]
            for k,book in (*before.items(),("repeat",books["short"])):
                base = origin[k] if k!="repeat" else z["scores"]["short"]
                causes[k,n] = conditions(book,c,z["changed"][k],base)
    for label,starts in ((OLD,one),(TAG,two)):
        scores = repeat[label]
        lines.append("\n"+label)
        for k in NEW:
            for heading,keys in (("Core",SKILLS),("Pictures",EXTRA),("Sort",SPEECH)):
                lines.append(k+" / "+heading+" | "+" | ".join(keys))
                for n in NAMES:
                    a = scores[n][k]["full"]
                    lines.append(n+" | "+" | ".join(show(a[j]) for j in keys))
            if k=="short":
                lines.append(k+" / Removed | "+" | ".join(DIAG))
                for n in NAMES:
                    for mode,a in scores[n][k].items():
                        lines.append(n+" "+mode+" | "+" | ".join(show(a[j]) for j in DIAG))
        verdict = {n:grade(scores,n,"short",starts[n]) for n in NAMES}
        for n,d in verdict.items():
            lines.append(label+" "+n+" "+" ".join(k+("+" if v else "-") for k,v in d.items()))
        for a in BOTH:
            passed = [k for k in MARKS if all(verdict[a+s][k] for s in "123")]
            lines.append(label+" "+a+" extra pass "+(" ".join(passed) or "none"))

    lines.append("\nQuarter-turn check | "+" | ".join(causes["short","C1"]))
    all_trials = {}
    for k in (*SHORT,"repeat"):
        for n in NAMES:
            values = causes[k,n]
            def pair(z,label):
                if k=="repeat":
                    return repeat[label][n]
                return {"short":z[n][k],"long":z[n][LONG[SHORT.index(k)]]}
            v = compare(pair(first,OLD),pair(second,TAG),values)
            all_trials[k,n] = v
            lines.append(k+" "+n+" | "+" | ".join(show(q) for q in values.values())+
                         " | "+" ".join(j+("+" if b else "-") for j,b in v.items()))
    for arm in BOTH:
        passed = [k for k in "UXY" if all(v[k] for (_,n),v in all_trials.items() if n[0]==arm)]
        lines.append(arm+" comparison pass "+(" ".join(passed) or "none"))
    out = folder/"new.txt"
    text = "\n".join(lines)+"\n"
    if export:
        out.write_text(text,encoding="utf-8",newline="\n")
    assert out.read_text(encoding="utf-8")==text
    print(text,end="")


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--export",action="store_true")
    report(a.parse_args().export)

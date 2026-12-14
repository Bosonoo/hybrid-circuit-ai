"""Q1. Recompute exact complete conversation scores without any private data."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct
from alias_report import scores,ORDER
from social_course import CODES

N = 512
MAIN = ("together","join","other","remember","bye")
EXPECT = {a:dict(F=True,B=False,L=a=="G",A=True,C=False,Q=False,R=False) for a in "CG"}
BEFORE = {a:dict(F=False) for a in "CG"}


def get_result(tag,name,key):
    folder = tag[:-1] if tag.endswith("f") else tag
    return load_json(HERE/"results"/folder/f"{tag}_{name}_{key}_result.json")


def grade(z,loss=None):
    def familiar(panel):
        x = z[panel]
        return (min(pct(x["speech"][k],"exact") for k in MAIN)>=90
                and pct(x["all"],"exact")>=80 and 4*pct(x["all"],"sets")>=65)
    verdict = {k:familiar(k) for k in "FB"}
    verdict["L"] = (min(pct(z["L"]["speech"][k],"exact") for k in MAIN[1:])>=90
                    and pct(z["L"]["late"],"exact")>=70)
    observed = pct(z["F"]["speech"]["together"],"exact")
    control = z["F"]["control"]
    verdict["A"] = (verdict["F"] and pct(control["transfer"],"donor")>=80
                    and min(observed-pct(control[k],"own") for k in ("transfer","erase"))>=60)
    verdict["C"] = pct(z["C"],"exact")>=80
    verdict["Q"] = all(pct(z[k]["hand"],"quiet")>=98 for k in "FB")
    if loss is not None:
        verdict["R"] = min(loss[:3])>=-3 and min(loss[3:])>=-5
    return verdict


def show(z,name,ex,source):
    assert z["name"]==z["meta"]["name"]==name and z["ticks"]==60 and z["source"]==source
    assert z["started"]<=z["ended"]
    out = []
    for k in "FBL":
        row = z[k]
        v = row["speech"]
        assert set(v)==set(CODES)
        for s in [*v.values(),row["all"],row["late"],row["main"]]:
            assert s["n"]==N and 0<=4*s["sets"]<=s["exact"]<=N
            assert s["exact"]<=3*N//4+s["sets"]
        assert row["all"]["exact"]<=row["main"]["exact"]<=row["late"]["exact"]
        assert row["all"]["exact"]<=min(r["exact"] for r in v.values())
        assert row["exact"]==sum(r["exact"] for r in v.values())<=row["finished"]<=row["turns"]==N*12
        h = row["hand"]
        assert h["n"]==N*(36 if k=="L" else 12)
        assert max(h["move"],h["ink"])<=h["n"]-h["quiet"]<=h["move"]+h["ink"]
        check = ex[k]
        assert len(check)==4
        for i,story in enumerate(check):
            assert [x["turn"] for x in story if x["turn"]!="filler"]==list(CODES)
            assert len(story)==h["n"]//N and sum(x["expected"] is None for x in story)==len(story)-12
            changes = [j for j,(a,b) in enumerate(zip(check[0],story)) if a["q"]!=b["q"]]
            assert changes==([],[7],[4],[4,7])[i]
        values = [v[j]["exact"] for j in MAIN]
        values.extend([row["all"]["exact"],row["all"]["sets"],row["late"]["exact"],
                       row["exact"],h["quiet"],h["move"],h["ink"]])
        out.append(name+" "+k+" "+" ".join(f"{x:5}" for x in values))
    for cond in ("transfer","erase"):
        control = z["F"]["control"][cond]
        assert control["donor"]+control["own"]<=N==control["n"]
        assert len(ex["A"][cond])==4
    assert len(ex["C"])==z["C"]["n"]==72 and len(ex["old"])==8
    assert sum(x["finished"] and x["expected"]==x["said"] for x in ex["C"])==z["C"]["exact"]
    assert sum(x["finished"] for x in ex["C"])==z["C"]["finished"]
    return out


def notes(records,expect):
    lines = ["", "Transfer after turn 5, /512. Greeting original, donor after transfer, original after transfer,",
             "original after erase. C = held social replies /72. Last column = completed C replies /72."]
    for name,(v,g,*_) in records.items():
        u = v["F"]
        t = u["control"]
        vals = [u["speech"]["together"]["exact"],t["transfer"]["donor"],t["transfer"]["own"],
                t["erase"]["own"],v["C"]["exact"],v["C"]["finished"]]
        lines.append(name+" "+" ".join(f"{x:6}" for x in vals))
    lines.extend(["", "Literal names (five columns in same order), activity in join and other, /512."])
    for name,(v,g,*_) in records.items():
        for k in "FBL":
            vals = [v[k]["literal"][m] for m in MAIN]+[v[k]["activity"][m] for m in MAIN[1:3]]
            lines.append(name+" "+k+" "+" ".join(f"{x:5}" for x in vals))
    lines.append("")
    for a,preds in expect.items():
        for k,p in preds.items():
            ok = [records[a+s][1][k] for s in "123"]
            lines.append(f"{a} {k}  "+"".join("P" if x else "F" for x in ok)+
                         ("  PASS" if all(ok) else "  FAIL")+("  RIGHT" if all(ok)==p else "  WRONG"))
    return lines


def retention(read,tag,paired=False):
    earlier,_ = scores(read,tag)
    if paired:
        chat = read("language",tag)["speech"]["chat"]
        assert chat["paired_n"]==234 and chat["pairs"]==265
        earlier[0] = chat["M2_paired"]
    z = read("alias",tag)
    earlier.extend(pct(z[k]["full"],"both") for k in "DS")
    earlier.extend(pct(z["U"]["full"],k) for k in ("sentence","still","both"))
    return earlier


def evaluate(prefix="Q1",base="H1R",export=False,before=False,expected=EXPECT,updates=12000,
             previous="Q1b",old_folder="checks",repeat=None):
    folder = HERE/("checks" if before else "results")/prefix
    src = base if before else (repeat or prefix)
    lines = [prefix+" | Every sentence must end. New names and the same four histories for each seed pair.",
             "F familiar. B reserved. L familiar plus 24 interruptions. Each has 512 histories.",
             "Five main turns /512, all twelve /512, all four in a set /128, final four /512,",
             "exact turns /6144. Hand over 6144 turns in F and B, 18432 in L including distractors.",
             "Run    both  join other  back   bye  full  sets  late turns quiet move   ink"]
    records = {}
    for name in ORDER:
        def public(k):
            path = folder/f"{prefix}_{name}_social_{k}.json"
            if export:
                save_json(path,load_json(WORK/path.name),compact=k=="examples")
            return load_json(path)
        z,ex = public("result"),public("examples")
        lines.extend(show(z,name,ex,src))
        meta = z["meta"]
        prior = get_result(base,name,"alias")["meta"]
        if name[0]=="G":
            twin = records["C"+name[1]][0]
            assert z["inputs"]==twin["inputs"] and meta["practice"]==twin["meta"]["practice"]
            assert all(abs(meta[k]/twin["meta"][k]-1.)<.01 for k in ("total","trainable"))
        if before:
            assert meta==prior
            records[name] = z,grade(z)
            continue
        if previous:
            controls = load_json(HERE/old_folder/previous/f"{previous}_{name}_social_result.json")
            assert controls["inputs"]==z["inputs"]
        if repeat:
            assert meta==get_result(repeat,name,"alias")["meta"]
            records[name] = z,grade(z)
            continue
        assert meta["previous"]==base and meta["parent"]==prior["practice"]
        assert meta["updates"]==updates
        assert all(meta[k]==prior[k] for k in ("total","state"))
        if "model_hash" in prior:
            assert prior["model_hash"]==meta["model_parent"]
        elif base in ("H1","H1R"):
            assert get_result(base,name,"integrity")["model_hash"]==meta["model_parent"]
        def read(k,tag):
            path = HERE/"results"/(tag[:-1] if tag.endswith("f") else tag)/f"{tag}_{name}_{k}_result.json"
            if tag in (prefix,prefix+"f") and export:
                save_json(path,load_json(WORK/path.name))
            return load_json(path)
        earlier = retention(read,base,paired=True)
        final = retention(read,prefix,paired=True)
        for k in ("alias","language","memory","retention","pictures","sequence","follow"):
            row = read(k,prefix)
            assert row["name"]==name and row["meta"]==meta
            old = read(k,base)
            if k=="alias":
                for x in ("D","S","U"):
                    assert row[x]["inputs"]==old[x]["inputs"]
            if "panels" in old:
                assert row["panels"]==old["panels"]
        assert read("follow",prefix+"f")["panels"]==read("follow",base+"f")["panels"]
        assert all(read(k,prefix+"f")["meta"]==meta for k in ("follow","memory"))
        delta = [y-x for x,y in zip(earlier,final)]
        records[name] = z,grade(z,delta),earlier,final,delta
    if not before and not repeat:
        lines.extend(["","Retention. Percent in paired M2, T1, named reach, familiar 8/8, held pictures, paired P,",
                      "continuous six, three links joint, six links joint, unknown reply, still, unknown joint."])
        for name,(z,g,old,new,loss) in records.items():
            for label,vals in (("before",old),("after ",new),("change",loss)):
                lines.append(name+" "+label+" "+" ".join(f"{x:6.2f}" for x in vals))
    for name,(z,g,*_) in records.items():
        m = z["meta"]
        lines.append(f"{name}   {m['total']} parameters  {m['trainable']} last fit  {m['state']} state values")
    lines.extend(notes(records,BEFORE if before else expected))
    path = folder/"digest.txt"
    text = "\n".join(lines)+"\n"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return records


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--before",action="store_true")
    ap.add_argument("--base",default="H1R")
    a = ap.parse_args()
    evaluate("Q1b",a.base,a.export and a.before,True)
    if not a.before:
        evaluate("Q1",a.base,a.export)

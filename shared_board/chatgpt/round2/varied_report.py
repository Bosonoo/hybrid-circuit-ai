"""Q1R. Retain both comparisons and the new held tests with separate decisions."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from social_report import evaluate,grade,show,notes,ORDER,MAIN,get_result,retention,pct
from lessons import WORK,HERE,load_json,save_json
from social_course import CODES

EXPECTED = {a:dict(F=True,B=False,L=True,A=True,C=False,Q=True,R=True) for a in "CG"}
BASE = {a:dict(F=True,B=False,L=True,A=True,C=False,Q=a=="C",X=False) for a in "CG"}
EXTRA = {a:{**{k:v for k,v in EXPECTED[a].items() if k!="R"},"X":False,"W":True} for a in "CG"}
ORDERED = [0,1,6,7,2,3,4,5,9,8,10,11]
ORIGINAL = HERE/"checks"/"Q1Rb"


def xgrade(x):
    sample = x["score"]
    assert x["order"]==ORDERED and x["continuous"] and x["started"]<=x["ended"]
    assert all([v["turn"] for v in ex]==[CODES[j] for j in ORDERED] for ex in x["examples"])
    for i,ex in enumerate(x["examples"]):
        ref = x["examples"][0]
        assert [j for j,(a,b) in enumerate(zip(ref,ex)) if a["q"]!=b["q"]]==([],[3],[6],[3,6])[i]
    assert len(x["examples"])==4
    assert sample["turns"]==sample["hand"]["n"]==6144
    assert sample["exact"]==sum(item["exact"] for item in sample["speech"].values())
    assert 4*sample["all"]["sets"]<=sample["all"]["exact"]<=512
    assert sample["all"]["n"]==512 and all(y["n"]==512 for y in sample["speech"].values())
    return (min(pct(sample["speech"][k],"exact") for k in MAIN)>=90 and
            pct(sample["all"],"exact")>=80 and 4*pct(sample["all"],"sets")>=65)


def group(export,before,original=None):
    tag = "Q1Rb" if before else "Q1Rw"
    src = "Q1" if before else "Q1R"
    folder = ORIGINAL if before else HERE/"results"/"Q1R"
    lines = [tag+" | New names, new histories and new B and C forms.",
             "Before = Q1 weights with continuous share. After = additional Q1R practice.",
             "F B L use the original turn order. X chooses the activity earlier and reverses invitations.",
             "Each 512 visits. All four /128. The extra 24 interruptions in L are counted for quiet.",
             "Run    both  join other  back   bye  full  sets  late turns quiet move   ink"]
    rows,orders,beforedata = {},{},[]
    for name in ORDER:
        def take(which):
            path = folder/f"{tag}_{name}_{which}.json"
            if export:
                save_json(path,load_json(WORK/path.name),compact=which.endswith("examples"))
            return load_json(path)
        v,ex,x = take("social_result"),take("social_examples"),take("order_result")
        lines.extend(show(v,name,ex,src))
        g = grade(v)
        g["X"] = xgrade(x)
        z = x["score"]
        assert v["meta"]==x["meta"]==get_result(src,name,"social")["meta"]
        assert x["source"]==src and x["name"]==name
        assert x["inputs"]!=v["inputs"]
        assert v["ended"]<=x["started"]
        if name[0]=="G":
            pair = rows["C"+name[1]][0]
            assert pair["inputs"]==v["inputs"] and orders["C"+name[1]]["inputs"]==x["inputs"]
            assert pair["meta"]["practice"]==v["meta"]["practice"]
            assert all(abs(pair["meta"][k]/v["meta"][k]-1.)<.01 for k in ("total","trainable"))
        fields = [z["speech"][k]["exact"] for k in MAIN]
        fields += [z["all"]["exact"],z["all"]["sets"],z["late"]["exact"],
                   z["exact"],z["hand"]["quiet"],z["hand"]["move"],z["hand"]["ink"]]
        lines.append(name+" X "+" ".join(f"{b:5}" for b in fields))
        if original:
            last,y = original[0][name][0],original[1][name]
            assert last["inputs"]==v["inputs"] and y["inputs"]==x["inputs"]
            assert last["meta"]["model_hash"]==v["meta"]["model_parent"]
            assert y["ended"]<=v["meta"]["started"]
            gain = (v["B"]["exact"]-last["B"]["exact"])*100/6144
            g["W"] = gain>=15.
            beforedata.append(f"{name}  B exact {last['B']['exact']:4} -> {v['B']['exact']:4}  {gain:+.2f} points")
        rows[name] = v,g
        orders[name] = x
    lines.extend(beforedata)
    lines.extend(notes(rows,BASE if before else EXTRA))
    if original:
        lines.append("R against H1R. Paired M2 T1 named all8 pictures P I1 D S U-word U-still U-both.")
        held = {}
        for name in ORDER:
            read = lambda k,t:get_result(t,name,k)
            old = retention(read,"H1R",True)
            new = retention(read,"Q1R",True)
            diff = [b-a for a,b in zip(old,new)]
            held[name] = grade(rows[name][0],diff)["R"]
            lines.append(name+"  "+" ".join(f"{d:+6.2f}" for d in diff))
        for a in "CG":
            marks = [held[a+j] for j in "123"]
            lines.append(f"{a} R H1R "+"".join("P" if v else "F" for v in marks)+
                         ("  PASS  WRONG" if all(marks) else "  FAIL  RIGHT"))
    text = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if before else "fresh.txt")
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert text==path.read_text(encoding="utf-8")
    print(text)
    return rows,orders


def report(export=False,before=False):
    prior = group(export and before,True)
    if before:
        return prior
    standard = evaluate("Q1R","Q1",export,False,EXPECTED,10800,"Q1","results")
    extra = group(export,False,prior)
    return standard,extra


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--before",action="store_true")
    opt = ap.parse_args()
    report(opt.export,opt.before)

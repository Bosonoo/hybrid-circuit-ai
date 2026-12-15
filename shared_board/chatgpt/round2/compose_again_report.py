"""Reproduce the two exams on all twelve Z1R endpoints. Only public evidence."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compose_report as original
from compose_report import HERE,WORK,DEPTH,ORDER,N,load_json,save_json,inspect,grade

EXPECT = {a:dict(C=True,G=False,W=False,T=True,D=False,E=True,Q=True,
                 A=False,B=False,R=False,L=True) for a in "CG"}
CONTROL = {a:dict(C=False,G=False,W=False,T=False,D=False,E=False,Q=a=="C",
                  R=False,L=False) for a in "CG"}


def direct(z):
    return all(10*z[k]["names"]>=9*N for k in "CGE")


def report(export=False):
    if not export:
        original.report(False,base="Y1R",before=True)
    prior = original.CONTROL
    try:
        original.CONTROL = CONTROL
        first = original.report(export,prefix="Z1R",control="Z1Ru",prior="Z1b",base="Y1R",
                                updates=15600,expect=EXPECT)
    finally:
        original.CONTROL = prior
    folder = HERE/"results"/"Z1R"
    lines = ["Z1R | New names and a new W, same columns as digest.txt.",
             "Second requires the mark on new trials. Repeat requires both.",
             "R is retention on earlier tasks, reported once in digest.txt.",
             "ID   Mode     exact hold fine both sets quiet Qmov Qink move ink clean done ack name Emov Eink earlier"]
    fresh = {}
    for label,pred in (("Z1Ru",CONTROL),("Z1R",EXPECT)):
        lines.append("\n"+label)
        fresh[label] = {}
        for name in ORDER:
            stem = label+"n_"+name
            a,b = folder/f"{stem}_both_result.json", folder/f"{stem}_first.json"
            if export:
                save_json(a,load_json(WORK/a.name))
                save_json(b,load_json(WORK/f"{stem}_both_examples.json"),compact=True)
            z,ex = load_json(a),load_json(b)
            orig,old = first[label][name]
            assert z["name"]==name and z["started"]<=z["ended"]
            assert z["salt"]==570319 and z["added"]==(label=="Z1R")
            assert z["meta"]==orig["meta"] and z["meta"]["ended"]<=z["started"]
            assert all(z[k]["inputs"]!=orig[k]["inputs"] for k in DEPTH)
            inspect(z,ex,lines)
            old["L"] = direct(orig)
            other = fresh["Z1Ru"][name][0] if z["added"] else None
            for q in ([other] if other else [])+([fresh[label]["C"+name[1]][0]] if name[0]=="G" else []):
                assert all(z[k]["inputs"]==q[k]["inputs"] for k in DEPTH)
            now = grade(z,control=other)
            now["L"] = direct(z)
            fresh[label][name] = z,now
        for arm in "CG":
            for k in fresh[label][arm+"1"][1]:
                def line(what,flags):
                    value = "".join("P" if x else "F" for x in flags)
                    decision = "PASS" if all(flags) else "FAIL"
                    hit = "RIGHT" if all(flags)==pred[arm][k] else "WRONG"
                    lines.append(f"{label} {arm} {k} {what:6} {value}  {decision}  {hit}")
                old = [first[label][arm+s][1][k] for s in "123"]
                new = [fresh[label][arm+s][1][k] for s in "123"]
                if k=="L":
                    line("first",old)
                line("second",new)
                line("repeat",[x and y for x,y in zip(old,new)])
    content = "\n".join(lines)+"\n"
    path = folder/"fresh.txt"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    report(ap.parse_args().export)

"""HZ. Recalculate contribution signs and report all successful and failed checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from constraints import SALT,B,N,DEPTHS,METHODS,compare
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER

ROOT = HERE/"results"/"HZ"
PAIRS = ("question","move")
KEYS = ("sentence","both")
LOCK = ("a72bb35c e97e52aa 70e0d8e7 273d305d e4db9a2d 79daac55 fc4b532e",
        "893e58a7 d6f2d425 8109e69f 91be50b6 77db9a19 3abd1110 c057a95b",
        "77b9c63e 04abb05d 36400747 a92fa7e1 321dbe1e a03ad7a4 6d350195")


def criteria(r):
    def strong(x):
        return x["sentence"]*100>=70*B and x["both"]*100>=65*B
    def loss(x,y):
        return min(x[j]-y[j] for j in KEYS)*100
    def z(t):
        return strong(t["one"]) and strong(t["Z"]) and loss(t["Z"],t["one"])>=-5*B
    def lost(t):
        return z(t) and min(loss(t["Z"],t["D"]),loss(t["one"],t["C"]))>=40*B
    def s(h):
        return all(r[str(h)][j]["both"]*100>=80*B for j in PAIRS)
    e = all(r[str(h)]["parity"] and r[str(h)]["additivity"]<=.001 and
            max(v for j in PAIRS for v in r[str(h)][j]["error"])<=.001 for h in DEPTHS)
    assert e,"Attribution stopped"
    x = r["6"]
    good = all(s(h) for h in range(3,7))
    return dict(E=e,S=good,Z=z(x),D=lost(x),F=good and z(x) and loss(x["Z"],x["F"])>=25*B,
                X=good and all(s(h) and lost(r[str(h)]) for h in (7,8,9)))


def read(export,name):
    def get(t):
        path = ROOT/f"HZ_{name}_{t}.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        return load_json(path)
    r = get("result")
    examples = get("examples")
    base = load_json(ROOT.parent/"HV"/f"HV_{name}_result.json")
    assert r["name"]==name and r["model_hash"]==base["model_hash"] and r["meta"]==base["meta"]
    assert base["ended"]<=r["started"]<=r["ended"]
    assert (r["salt"],r["quiet"],r["motion"],r["methods"])==(SALT,20,150,list(METHODS))
    assert " ".join(r[str(h)]["inputs"][:8] for h in DEPTHS)==LOCK[int(name[1])-1]
    for h in DEPTHS:
        x = r[str(h)]
        left,right = examples[str(h)]
        assert x["h"]==h and 0<=x["ack"]<=x["ack_n"]==B*3*h
        assert x["parity"] and len(x["history"])==32
        assert left["centres"]==right["centres"] and left["truth"][-1]!=right["truth"][-1]
        assert left["truth"][:2]==right["truth"][:2]
        assert len(left["statements"])==len(right["statements"])==3*h+2
        assert left["statements"][-2:]==right["statements"][-2:]
        for m in METHODS:
            t = x[m]
            assert t["n"]==B and 0<=t["sentence"]<=t["finished"]<=B
            assert 0<=t["within_one"]<=t["held"]<=B
            assert max(0,t["sentence"]+t["held"]-B)<=t["both"]<=min(t["sentence"],t["held"])
            assert max(0,t["both"]-N)<=t["pairs"]<=t["both"]//2
            assert all(len(side["responses"][m]["final"])==10 for side in (left,right))
            assert 0<=t["quiet"]<=B-max(x["early_move"],x["early_ink"],t["q_move"],t["q_down"])
        for j in PAIRS:
            p = x[j]
            z = np.array(p["terminal"])
            assert z.shape==(B,3) and len(p["error"])==3
            assert all(p[k]==v for k,v in compare(z,h).items())
    return r,criteria(r)


def report(export=False):
    lines = ["HZ | Can empty values still connect words? All rows /384. Paired count /192.",
             "One and Z are the single-read trials with actual and blank intermediate values.",
             "Q M final coefficient dominant with expected sign, speech then hand. Median signed coefficient.",
             "Run links | full joint | one said held 1px joint pairs | Z said held 1px joint pairs | D C F joint | Q M medQ medM"]
    rows = {}
    for name in ORDER:
        r,g = read(export,name)
        rows[name] = r,g
        if name[0]=="G":
            ref = rows["C"+name[1]][0]
            assert all(ref[str(h)]["inputs"]==r[str(h)]["inputs"] for h in DEPTHS)
            assert r["meta"]["practice"]==ref["meta"]["practice"]
            assert all(abs(r["meta"][k]/ref["meta"][k]-1.)<.01 for k in ("trainable","total"))
        for h in DEPTHS:
            t = r[str(h)]
            counts = [t["full"]["both"]]
            counts += [t[m][k] for m in ("one","Z") for k in ("sentence","held","within_one","both","pairs")]
            counts += [t[m]["both"] for m in ("D","C","F",*PAIRS)]
            lines.append(f"{name} {h} "+" ".join(f"{v:4}" for v in counts)+" "+
                         " ".join(f"{t[m]['median']:+.6f}" for m in PAIRS))
    lines += ["","Six links. Spoken joint quiet (no movement or contact before reaching) for each setting in order.",
              "Twelve, one, Z, F reversed, D drop writes, C zero terminal. Contact counts and examples in records."]
    for name,(r,g) in rows.items():
        x = r["6"]
        line = [x[m][k] for m in METHODS for k in ("sentence","both","quiet")]
        lines.append(name+" "+" ".join(f"{v:4}" for v in line))
    errors = [v for r,g in rows.values() for h in DEPTHS for m in PAIRS for v in r[str(h)][m]["error"]]
    split = [r[str(h)]["additivity"] for r,g in rows.values() for h in DEPTHS]
    lines.append(f"Maximum reconstruction error {max(errors):.9f}, maximum split error {max(split):.9f}.")
    for arm in "CG":
        for k in "ESZDFX":
            flags = [rows[arm+i][1][k] for i in "123"]
            lines.append(f"{arm} {k} "+"".join("P" if v else "F" for v in flags)+
                         (" PASS" if all(flags) else " FAIL")+(" RIGHT" if all(flags)==(k=="E") else " WRONG"))
    lines.append("C1 separate prediction "+" ".join(k+(" right" if v==(k in "ESZD") else " WRONG")
                                                     for k,v in rows["C1"][1].items()))
    body = "\n".join(lines)+"\n"
    path = ROOT/"digest.txt"
    if export:
        path.write_text(body,encoding="utf-8",newline="\n")
    assert body==path.read_text(encoding="utf-8")
    print(body)


if __name__=="__main__":
    report("--export" in sys.argv)

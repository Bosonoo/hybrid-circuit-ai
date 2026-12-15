"""CW1R. Audit each repetition separately and compare with both controls."""
import sys
from pathlib import Path
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_again import VERSIONS,STEPS,ORIGINAL,validate,DRAWS,NAMES,PANELS,WORK,save_json
from word_report import (grade,at,decision,show,ARMS,HERE,load_json,PEAK,BATCH,make)
from pulse_lock import check


def delta(z,n):
    now,prev,base = [z[t][n] for t in ("CW1R","CW1O","CW1")]
    verdict = decision(z["CW1R"],n)
    def gain(reference,panels,bound):
        return all(at(now[p]["whole"]-reference[p]["whole"],bound) for p in panels)
    return dict(P=verdict["D"] and verdict["C"] and gain(prev,"TU",15) and gain(prev,"DCW",-3),
                I=gain(base,"CWTU",10) and gain(base,"SD",-3))


def fmt(z):
    return " ".join(k+("+" if v else "-") for k,v in z.items())


def report(export=False):
    folder = HERE/"results"/"CW1R"
    src = WORK if export else folder
    validate()
    initials = check("CW1")
    data = {k:{} for k in DRAWS}
    lines = ["CW1R. Words in successive pulses, one final answer for practice.",
             "CW1 original duration, O extended unchanged, R extended and revised.",
             "Old and new contain different names. W uses different held forms too.",
             "Known /1152 (/384 for S), unknown /384, whole /384,",
             "changed /384, preserved /768, obsolete /384.",
             "Each intervention reports donor and original /1152, unknown /384.",
             "P and I belong to R, comparing to O and CW1 respectively."]
    for tag in VERSIONS:
        meta = {}
        for k in DRAWS:
            data[k][tag] = {}
        for n in NAMES:
            f = f"CW1R_{tag}_{n}_result.json"
            obj = load_json(src/f)
            m = meta[n] = obj["meta"]
            orig = load_json(HERE/"results"/"CW1"/f"CW1_{n}_result.json")
            if tag=="CW1":
                assert orig["panels"]==obj["tests"]["old"] and m==orig["meta"]
            else:
                assert m["model_hash"]!=orig["meta"]["model_hash"]
            if export:
                assert m==load_json(WORK/f"{tag}_{n}_train.json")
            assert m["tag"]==tag and m["name"]==n and (m["peak"],m["batch"])==(PEAK,BATCH)
            assert m["updates"]==(ORIGINAL if tag=="CW1" else STEPS)
            assert m["model_parent"]==initials[n]["second"]==orig["meta"]["model_parent"]
            assert m["total"]==orig["meta"]["total"] and m["state"]==orig["meta"]["state"]
            assert m["total"]==sum(v.numel() for v in make(n[0],int(n[1])).parameters())
            assert set(obj["tests"])==set(DRAWS)
            for k,draw in DRAWS.items():
                run = obj["tests"][k]
                assert set(run)==set(PANELS)
                data[k][tag][n] = {p:grade(run,int(n[1]),p,n[0] in "CP",draw) for p in PANELS}
            if export:
                save_json(folder/f,obj)
        for s in "123":
            runs = [meta[k+s] for k in ARMS]
            assert len({m["inputs"] for m in runs})==1
            assert meta["C"+s]["state"]==meta["P"+s]["state"]
            assert all(abs(m["total"]/meta["C"+s]["total"]-1)<.02 for m in runs)
            assert len({m["model_hash"] for m in runs})==4
    marks = {}
    for k,z in data.items():
        for tag,runs in z.items():
            lines.extend(["",k+" "+tag,"Run Test Known  New  All Edit Kept Old   Nodes         Links        Everything"])
            for n,r in runs.items():
                for p,a in r.items():
                    row = n+"   "+p+"  "+" ".join("%4s"%show(a[j]) for j in
                                       ("known","unknown","whole","changed","preserved","stale"))
                    if p in ("C","A"):
                        row += "  "+" ".join("%4s %4s %3s"%tuple(a.get(j,["-"]*3))
                                             for j in ("nodes","links","entire"))
                    lines.append(row)
                mark = decision(runs,n)
                if tag=="CW1R":
                    mark.update(delta(z,n))
                marks[k,tag,n] = mark
                lines.append(k+" "+tag+" "+n+" "+fmt(mark))
    lines.append("")
    for tag in VERSIONS:
        for arm in ARMS:
            both = []
            for k in DRAWS:
                d = [marks[k,tag,arm+s] for s in "123"]
                passed = [j for j in d[0] if all(q[j] for q in d)]
                both.append(passed)
                lines.append(f"{tag} {arm} {k} pass "+(" ".join(passed) or "none"))
            lines.append(f"{tag} {arm} both pass "+(" ".join(j for j in both[0] if j in both[1]) or "none"))
    digest = folder/"digest.txt"
    text = "\n".join(lines)+"\n"
    if export:
        digest.write_text(text,encoding="utf-8",newline="\n")
    assert digest.read_text(encoding="utf-8")==text
    print(text,end="")
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)

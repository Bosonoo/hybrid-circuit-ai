"""OX. Verify pairs, role counts, controls and all forecast verdicts."""
from pathlib import Path
import argparse
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from candidate_path import public
from page_test import NAMES,GROUPS,MODES,SALT

FOLDER = HERE/"results/OX"


def array(seq):
    assert len(seq)==320 and set(seq)<={"0","1"}
    return np.array(list(seq))=="1"


def review(row):
    labels = ("corrected","kept","two","pending","whole")
    correct,other,two,tail,whole = [array(row["flags"][k]) for k in labels]
    s = row["meter"]
    assert s["n"]==320 and np.array_equal(whole,correct&other&two&~tail)
    assert s["whole"]==whole.sum() and s["pairs"]==(whole[:160]&whole[160:]).sum()
    assert correct.sum()+other.sum()==s["made"]<=s["starts"]<=640
    assert s["exact_count"]==two.sum() and s["pending"]==tail.sum()
    array(row["early"])
    array(row["ack"])
    for f in ("signs","different"):
        assert len(row[f])==4
        for x in row[f]:
            array(x)
    assert "1" not in row["different"][-1]
    return correct,other,whole


def inspect(z,label):
    assert len(z["examples"])==2
    a,b = z["examples"]
    assert a["start"]==b["start"] and a["r"]==b["r"]
    assert [j for j,(x,y) in enumerate(zip(a["lines"],b["lines"],strict=True)) if x!=y]==[2]
    assert (a["i"]!=b["i"])^(a["j"]!=b["j"])
    for stage in MODES:
        row = z[stage]
        review(row)
        if stage in ("initial","revised"):
            assert not any("1" in v for v in row["different"])
        if stage=="initial":
            continue
        assert row["signs"]==z["revised"]["signs"]
        for j in range(3):
            change = array(row["different"][j])
            original = array(row["signs"][j])
            if stage=="O":
                assert not (change&(original==array(z["initial"]["signs"][j]))).any()
            if stage in ("B","E","F"):
                assert not (change&original).any()
                if (j==2 and stage=="B") or (j!=2 and stage=="E"):
                    assert not change.any()


def summarise(data):
    lines = ["OX | Changing only the page during two statements and a correction.",
             "Initial O1 and revised O1R are autonomous. All others are interventions.",
             "P smooth. F all on. E correction on. B opening on. O signs from O1. Z page frozen.",
             "H new histories, WH held wording. Marks /320. Pairs /160 require both whole.",
             "New and lost are item changes vs natural O1R. Different counts a changed page",
             "on at least one statement relative to what the rule would do at that moment.",
             "Corrected and other use the positions of the first and second physical strokes.",
             "Run set mode    corrected other whole pairs new lost different early ink ack"]
    for name in NAMES:
        for label in GROUPS:
            z = data[name][label]
            inspect(z,label)
            base = array(z["revised"]["flags"]["whole"])
            for mode in MODES:
                row = z[mode]
                x,y,w = review(row)
                changed = np.stack([array(q) for q in row["different"]]).any(0)
                row_values = (x.sum(),y.sum(),w.sum(),row["meter"]["pairs"],(w&~base).sum(),
                              (base&~w).sum(),changed.sum(),array(row["early"]).sum(),array(row["ack"]).sum())
                lines.append(f"{name}  {label:2}  {mode:7} "+" ".join(f"{v:4d}" for v in row_values))
    lines += ["","Unaltered choice > 0 out of 320. Messages 1 2 3 and final request, O1 then O1R.",
              "Also number of complete histories under each of the eight three-bit O1R patterns."]
    for name in NAMES:
        for label in GROUPS:
            z = data[name][label]
            counts = [v.count("1") for op in ("initial","revised") for v in z[op]["signs"]]
            rev = z["revised"]
            full = array(rev["flags"]["whole"])
            value = np.array([int("".join(q),2) for q in zip(*rev["signs"][:3])])
            txt = " ".join(f"{k:03b} {(full&(value==k)).sum()}/{(value==k).sum()}" for k in range(8))
            lines.append(f"{name} {label:2} "+" ".join(f"{u:3d}" for u in counts)+"  "+txt)
    lines += ["","Decisions from changes in whole drawings compared to O1R. Each seed must qualify."]
    def emit(a,key,value,predicted):
        lines.append(a+" "+key+(" PASS" if value else " FAIL")+(" RIGHT" if value==predicted else " WRONG"))
    for a in "CG":
        def scores(k,label="H"):
            return [data[a+s][label][k]["meter"] for s in "123"]
        def whole(k,label="H"):
            return np.asarray([x["whole"] for x in scores(k,label)])
        for mode in "PFEBO":
            gains = whole(mode)-whole("revised")
            ok = (gains.sum()>=240 and gains.min()>=-16 and min(whole(mode))>=256
                  and min(x["pairs"] for x in scores(mode))>=112)
            emit(a,mode+" H",ok,mode=="P" or (mode in "FO" and a=="C"))
        gains = whole("P","WH")-whole("revised","WH")
        emit(a,"P WH",gains.sum()>=96 and gains.min()>=-16,False)
        for s in "123":
            x,y,w = review(data[a+s]["H"]["revised"])
            if w.sum()<256:
                emit(a+s,"corrected stroke deficit",y.sum()-x.sum()>=64,True)
            else:
                lines.append(a+s+" corrected stroke deficit not forecast at this score")
        emit(a,"Z",all(whole("Z",label).max()<=32 for label in GROUPS),True)
    return "\n".join(lines)+"\n"


def report(export=False):
    records = {}
    if export:
        FOLDER.mkdir(exist_ok=True)
    for name in NAMES:
        path = FOLDER/f"OX_{name}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name))
        z = records[name] = load_json(path)
        assert z["name"]==name and z["salt"]==SALT
        assert z["meta"]["O1R"]["ended"]<=z["started"]<=z["ended"]
        for t in ("O1","O1R"):
            assert z["meta"][t]==public(t,name,"layout")["meta"]
            if name[0]=="G":
                earlier = records["C"+name[1]]["meta"][t]
                assert earlier["practice"]==z["meta"][t]["practice"]
                for k in ("total","trainable"):
                    assert abs(earlier[k]/z["meta"][t][k]-1.)<.01
        for label in GROUPS:
            assert z[label]["inputs"] not in (public("O1",name,"layout")[label]["inputs"],
                                              public("O1Rf",name,"layout","O1R")[label]["inputs"])
            if name[0]=="G":
                paired = records["C"+name[1]][label]
                for k in ("inputs","examples"):
                    assert paired[k]==z[label][k]
    text = summarise(records)
    path = FOLDER/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert text==path.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)

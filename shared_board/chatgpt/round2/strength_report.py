"""OY. Per-item comparison of geometry and write magnitude, using public files."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from page_report import review,public
from strength_test import NAMES,GROUPS,MODES,SALT
from lessons import HERE,WORK,load_json,save_json

FOLDER = HERE/"results/OY"


def compare(rows):
    assert len(rows["amplitude"])==4 and all(0<=x<=1 for x in rows["amplitude"])
    corrected,other,base = review(rows["H0"])
    saved = ~base&review(rows["P"])[-1]
    cases = saved&corrected&~other
    counts = {}
    for mode in MODES:
        r = rows[mode]
        assert r["signs"]==rows["H0"]["signs"]
        if mode=="H0":
            assert not any("1" in v for v in r["different"])
        if mode.startswith("B"):
            assert "1" not in r["different"][2]
        if mode.startswith("E"):
            assert not any("1" in v for v in r["different"][:2])
        x,y,w = review(r)
        counts[mode] = dict(whole=w.sum(),corrected=x.sum(),other=y.sum(),rescued=(w&saved).sum(),
                            gained=(w&~base).sum(),lost=(base&~w).sum(),pairs=r["meter"]["pairs"])
    ratios = []
    for k in ("H0","P"):
        v = rows[k]
        assert len(v["radii"])==len(cases)
        assert [x is not None for x in v["radii"]]==[f=="1" for f in v["flags"]["two"]]
        assert all(len(x)==2 and np.isfinite(x).all() and min(x)>=0 for x in v["radii"] if x is not None)
    for i in np.flatnonzero(cases):
        before,after = (rows[k]["radii"][i] for k in ("H0","P"))
        if before is not None and after is not None and after[1]>0:
            a = before[0]/after[0] if after[0]>0 else np.nan
            ratios.append([a,before[1]/after[1]])
    ratio = np.asarray(ratios).reshape(-1,2)
    shape = dict(included=cases.sum(),observed=len(ratios),large=(ratio[:,1]>1.10).sum())
    for k,axis in enumerate(("corrected","other")):
        col = ratio[:,k]
        shape[axis] = f"{np.median(col[np.isfinite(col)]):.4f}" if np.isfinite(col).any() else "-"
    return counts,shape


def summary(data):
    log = ["OY | Keep mix and strength of the write. H familiar, WH held words. No change to normal operation.",
           "H0 live. P both smooth. K keep mix only. W strength only. B opening. E edit. W suffix strength only.",
           "Strength = median smooth value on each of four utterances. No change during the fourth.",
           "N = whole rescues by P over H0. Eligible H seeds have N >=80.",
           "All /320 except pairs /160 and matched rescues /N. New and lost relative to H0.",
           "Radius compares actual contacts H0 / P where P rescued a case with only the other mark wrong.",
           "eligible strokes, measured, ratios >1.10 for other, median ratios corrected then other.",
           "Name set mode  whole   pairs  corrected  other  matched  new  lost"]
    tests = {}
    for name in NAMES:
        for k in GROUPS:
            z = data[name][k]
            c,r = tests[name,k] = compare(z)
            amps = " ".join(f"{v:.4f}" for v in z["amplitude"])
            log.append(f"{name} {k:2} N {c['P']['gained']:3d} strength "+amps)
            for mode,vals in c.items():
                numbers = [vals[key] for key in ("whole","pairs","corrected","other","rescued","gained","lost")]
                log.append(f"{name} {k:2} {mode:2}   "+" ".join(f"{x:5d}" for x in numbers))
            log.append(f"{name} {k:2} Radius {r['included']} {r['observed']} {r['large']} {r['corrected']} {r['other']}")
    log += ["","Attribution on H. Lost limit on all seeds, recovery and geometry on eligible seeds only."]
    for a in "CG":
        all_seeds = [a+s for s in "123"]
        use = [u for u in all_seeds if tests[u,"H"][0]["P"]["gained"]>=80]
        log.append(a+" eligible "+" ".join(use))
        def emit(k,value,pred):
            log.append(a+" "+k+(" PASS" if value else " FAIL")+(" RIGHT" if value==pred else " WRONG"))
        for mode in MODES[2:]:
            keep = all(tests[u,"H"][0][mode]["lost"]<=16 for u in all_seeds)
            recover = all(tests[u,"H"][0][mode]["rescued"]*10>=9*tests[u,"H"][0]["P"]["gained"] for u in use)
            emit(mode,len(use)>=2 and keep and recover,mode in ("W","B","BW"))
        ratios = [tests[u,"H"][1] for u in use]
        passed = len(use)>=2 and all(r["included"]>=80 and r["large"]*4>=r["included"]*3 for r in ratios)
        emit("radius",passed,True)
    return "\n".join(log)+"\n"


def report(export=False):
    data = {}
    for name in NAMES:
        path = FOLDER/f"OY_{name}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        t = data[name] = load_json(path)
        assert t["name"]==name and t["salt"]==SALT
        assert t["meta"]==public("O1R",name,"layout")["meta"]
        assert t["meta"]["ended"]<=t["started"]<=t["ended"]
        if name[0]=="G":
            m = data["C"+name[1]]["meta"]
            assert m["practice"]==t["meta"]["practice"]
            assert all(abs(m[k]/t["meta"][k]-1)<.01 for k in ("total","trainable"))
        for k in GROUPS:
            assert t[k]["inputs"] not in (public("O1",name,"layout")[k]["inputs"],
                                          public("O1Rf",name,"layout","O1R")[k]["inputs"],
                                          public("OX",name)[k]["inputs"])
            if name[0]=="G":
                assert all(data["C"+name[1]][k][f]==t[k][f] for f in ("inputs","examples"))
    text = summary(data)
    dest = FOLDER/"digest.txt"
    if export:
        dest.write_text(text,encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)

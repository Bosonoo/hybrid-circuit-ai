"""H1. Recompute the grades and before/after comparisons without model files."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from joint_report import pct
from project_report import ORDER

PANELS = ("D","W","S","N","U")
ALT = ("t1","t3","t6","t9","full","donor","erase")
EXPECT = {a:dict(D=True,W=False,S=True,N=False,T=True,A=True,U=True,R=False) for a in "CG"}


def grade(row,delta):
    def marks(x):
        return (min(pct(x,k) for k in ("sentence","held"))>=90 and
                pct(x,"both")>=85 and 2*pct(x,"pairs")>=75)
    verdict = {k:marks(row[k]["full"]) for k in "DWSN"}
    s = row["S"]
    full = pct(s["full"],"both")
    verdict["T"] = verdict["S"] and full-pct(s["t3"],"both")>=30
    verdict["A"] = (verdict["S"] and pct(s["donor"],"both")>=75 and
                    full-pct(s["donor"]["original"],"both")>=50 and all(
                        pct(s["full"],k)-pct(s["erase"],k)>=40 for k in ("both","sentence","held")))
    unknown = row["U"]["full"]
    verdict["U"] = pct(unknown,"sentence")>=80 and pct(unknown,"still")>=90
    verdict["R"] = min(delta[:3])>=-3 and min(delta[3:])>=-5
    return verdict


def scores(read,tag):
    def get(k):
        return read(k,tag)
    chat = get("language")["speech"]
    motor = get("retention")["earlier"]
    original = get("follow")
    extra = read("follow",tag+"f")
    earlier = [chat["chat"][k] for k in ("M2","T1")]
    earlier.extend((pct(motor["named"]),100*chat["familiar"]["all8"]/128,
                    pct(get("pictures")["new"],"whole"),2*pct(original["P"],"pairs"),
                    pct(get("sequence"),"complete")))
    fresh = [100*get("memory")["fresh"]["all8"]/128,
             100*read("memory",tag+"f")["fresh"]["all8"]/128,
             2*pct(original["B"],"pairs"),2*pct(extra["B"],"pairs")]
    return earlier,fresh


def verify(export=False,prefix="H1",base="I1R",expect=EXPECT,loaded=None,source=None,updates=6000):
    folder = HERE/"results"/prefix
    lines = [prefix+" | Follow a chain to an answer and an action. Invented names withheld throughout.",
             "D three links. W three links, withheld wording. S six links. N nine links. U no path.",
             "384 trials each. Pairs require the exact spoken answer and correct spot in both histories.",
             "Held = last ten ticks all within 1.5 pixels. U substitutes no motion. Within1 = all within 1.",
             "Early = histories with movement or contact in 20 ticks after any statement. Q = after the question.",
             "Full results also give contact during the action, question totals and all acknowledgement counts."]
    info = {}
    for name in ORDER:
        def get(k,tag=prefix):
            save = loaded or prefix
            alias = k=="alias"
            src = tag if alias or tag not in (prefix,prefix+"f") else save+tag[len(prefix):]
            path = HERE/"results"/(src[:-1] if src.endswith("f") else src)/f"{src}_{name}_{k}_result.json"
            if export and (src==prefix or src==prefix+"f"):
                save_json(path,load_json(WORK/path.name))
            return load_json(path)
        z = get("alias")
        path = folder/f"{name}_first.json"
        if export:
            save_json(path,load_json(WORK/f"{prefix}_{name}_alias_examples.json"),compact=True)
        ex = load_json(path)
        meta = z["meta"]
        assert z["name"]==name and z["quiet"]==20 and z["motion"]==150
        parent = source or base
        assert meta["previous"]==parent and meta["updates"]==updates
        par = get("language",parent)["meta"]
        assert par["practice"]==meta["parent"]
        if source:
            par = get("integrity",source)
        assert par["model_hash"]==meta["model_parent"]
        if prefix in ("H1","H1R"):
            check = get("integrity")
            assert check["name"]==name and check["model_parent"]==par["model_hash"]
            assert check["practice"]==meta["practice"] and check["unchanged"]<check["total"]
            assert len(check["model_hash"])==64 and check["model_hash"]!=par["model_hash"]
        for k in ("language","retention","memory","follow","sequence","pictures"):
            fresh = get(k)
            assert fresh["name"]==name and fresh["meta"]==meta
            if "panels" in fresh:
                assert fresh["panels"]==get(k,base)["panels"]
        for k in ("memory","follow"):
            f = get(k,prefix+"f")
            assert f["meta"]==meta
            if k=="follow":
                assert f["panels"]==get(k,base+"f")["panels"]
        for key,depth in zip(PANELS,(3,3,6,9,6)):
            q = z[key]
            assert q["n"]==384 and q["depth"]==depth and q["ack_n"]==3*depth*384
            assert len(ex[key]["statements"])==2
            assert all(len(chain)==(1 if key=="U" else depth+1) for chain in ex[key]["answer_key"])
            for k in ALT if key=="S" else ("full",):
                run = q[k]
                assert run["n"]==384 and 0<=2*run["pairs"]<=run["both"]<=min(run["sentence"],run["held"])
                assert run["held"]<=384 and run["sentence"]<=run["finished"]<=384
                assert run["internal"]==(int(k[1:]) if k.startswith("t") else 12)
                a,b = ex[key]["turns"][k]
                assert a["q"]==b["q"] and a["move"]==b["move"] and a["centres"]==b["centres"]
                assert len(a["path"])==len(b["path"])==150
                if key!="U":
                    assert a["expected"]!=b["expected"]
        if name[0]=="G":
            paired = info["C"+name[1]][0]
            assert all(z[k]["inputs"]==paired[k]["inputs"] for k in PANELS)
            assert meta["practice"]==paired["meta"]["practice"]
            for k in ("trainable","total"):
                assert abs(meta[k]/paired["meta"][k]-1)<.01
        if name[1]=="1":
            lines.append(f"{name[0]}  {meta['total']} parameters, {meta['trainable']} trained, {meta['state']} state values.")
        before,oldwords = scores(get,base)
        after,words = scores(get,prefix)
        delta = [a-b for a,b in zip(after,before)]
        info[name] = z,grade(z,delta),before,after,delta,oldwords,words
    lines.append("\nRun panel sentence held within1 both pairs   early motion/ink   Q motion/ink   move ink   still")
    for name,(z,*_) in info.items():
        for k in PANELS:
            y,x = z[k],z[k]["full"]
            nums = " ".join(f"{x[a]:5d}" for a in ("sentence","held","within_one","both","pairs"))
            lines.append(f"{name}    {k}   {nums}       {y['premature_motion']:3d}  {y['premature_ink']:3d}       "
                         f"{x['q_motion']:3d}  {x['q_ink']:3d}         {x['contact']:3d}      {x['still']:3d}")
    lines.append("\nS. Both correct /384 at 1, 3, 6, 9, 12 ticks. Transfer scores donor / original. Erasure uses original.")
    for name,(z,*_) in info.items():
        x = z["S"]
        vals = [x[k]["both"] for k in ALT[:-1]]+[x["donor"]["original"]["both"],x["erase"]["both"]]
        lines.append(name+"   "+" ".join(f"{v:4d}" for v in vals))
    lines.append("\nRetention. M2, T1, named, familiar 8/8, held drawing, paired P, continuous six. Percent.")
    show = lambda xs:" ".join(f"{v:6.2f}" for v in xs)
    for name,(_,_,before,after,delta,*_) in info.items():
        lines.extend([f"{name} before  {show(before)}",f"{name} after   {show(after)}",f"{name} change  {show(delta)}"])
    lines.append("\nHeld language. Earlier and later. F1 / F1R long all eight. F1 / F1R paired B. Percent.")
    for name,(_,_,_,_,_,old,new) in info.items():
        lines.append(f"{name}   {show(old)}    {show(new)}")
    for arm,pred in expect.items():
        for key,want in pred.items():
            outcome = [info[arm+s][1][key] for s in "123"]
            lines.append(f"{arm} {key}  "+''.join("P" if a else "F" for a in outcome)+
                         ("  PASS" if all(outcome) else "  FAIL")+("  RIGHT" if all(outcome)==want else "  WRONG"))
    data = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert file.read_text(encoding="utf-8")==data
    print(data)
    return info


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--base",default="I1R")
    args = ap.parse_args()
    verify(args.export,base=args.base)

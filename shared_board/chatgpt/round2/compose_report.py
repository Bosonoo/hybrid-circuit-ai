"""Z1. Recompute the scores from per-trial records without private materials."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json,words
from scenes import SAY
from compose_panels import N,DEPTH
from joint_report import pct
from route_report import earlier,summarize,ORDER

EXPECT = {a:dict(C=True,G=True,W=False,T=True,D=True,E=True,A=False,B=False,R=False,Q=True) for a in "CG"}
CONTROL = {a:dict(G=False,E=False) for a in "CG"}
ENTRY = {a:dict(C=False,G=False,E=False) for a in "CG"}


def values(seq,n=2):
    assert len(seq)==N and set(seq)<=set("0123"[:n])
    return np.fromiter(map(int,seq),dtype=np.int64)


def recount(events,obs,target,k):
    sentence,held,one = [values(obs[v],4) for v in ("said","held","fine")]
    ended,ack,qm,qi,move,ink = [values(obs[v]) for v in ("ended","ack","q_move","q_ink","move","ink")]
    assert np.all((one==3)|(one==held)) and np.all((sentence==3)|(ended==1))
    right = (sentence==target)&(held==target)
    quiet = (qm+qi+values(events["motion"])+values(events["ink"]))==0
    width = 4 if k=="D" else 2
    success = right.reshape(width,-1).all(0)
    return dict(n=N,sets=N//width,sentence=int((sentence==target).sum()),held=int((held==target).sum()),
                within_one=int((one==target).sum()),both=int(right.sum()),groups=int(success.sum()),
                quiet=int(quiet.sum()),finished=int(ended.sum()),q_move=int(qm.sum()),q_ink=int(qi.sum()),
                move=int(move.sum()),ink=int(ink.sum()),clean_right=int((right&quiet&(ink==0)).sum()))


def examples(k,z,first,target):
    h = DEPTH[k]
    n = N//(4 if k=="D" else 2)
    starts = list(range(0,N,n))
    assert len(first["past"])==len(starts)
    for ix,j in enumerate(starts):
        trail = first["answer_key"][ix]
        assert len(trail)==h+1 and trail[-1] in SAY[target[j]]
        past = first["past"][ix]
        assert len(past)==3*h+3+int(k=="E")
        probe = first["probe"][ix]
        assert (probe[1]==probe[3] and probe[2])==bool(int(z["events"]["names"][j]))
        assert trail[0] in words(probe[3])
        for v,w in zip(trail,trail[1:]):
            assert any(v in words(x[0]) and w in words(x[0]) for x in past)
        for mode,ex in first["branches"].items():
            y = target[(j+N//2)%N] if mode=="donor" else target[j]
            case = ex[ix]
            assert case["expected"]==SAY[y]
            assert not any(trail[0] in words(case[key]) for key in ("question","action"))
            evidence = z[mode]["events"]
            code = SAY.index(case["said"]) if case["done"] and case["said"] in SAY[:3] else 3
            assert code==int(evidence["said"][j])
            assert int(evidence["ack"][j])==(case["reply"]=="Okay." and case["finish"])
            path = np.array(case["path"])
            assert path.shape==(150,4)
            assert bool(int(evidence["ink"][j]))==path[:,3].any()
            err = np.linalg.norm(path[-10:,None,:2]-np.array(case["centres"])[None],axis=2).max(0)
            for t,r in (("held",1.5),("fine",1.)):
                v = int(evidence[t][j])
                assert (err[v]<=r+.001 if v<3 else err.min()>=r-.001)


def grade(info,delta=None,control=None):
    def success(k):
        r = info[k]["full"]
        if k=="D":
            return 100*r["groups"]>=75*r["sets"]
        return (min(pct(r,s) for s in ("sentence","held"))>=90 and pct(r,"both")>=85
                and 100*r["groups"]>=75*r["sets"])
    mark = {k:success(k) for k in DEPTH}
    mark["Q"] = all(pct(info[k]["full"],"quiet")>=95 and pct(info[k]["full"],"ink")<=1 for k in "CG")
    if control is not None:
        def exchange(z):
            return (pct(z["donor"],"both")>=75 and
                    pct(z["full"],"both")-pct(z["donor"]["original"],"both")>=50 and
                    pct(z["full"],"both")-pct(z["mute"],"both")>=40)
        mark["A"] = all(mark[k] and exchange(info[k]) for k in "CG")
        mark["B"] = all(mark[k] and pct(info[k]["full"],"both")-pct(control[k]["full"],"both")>=20
                        for k in "CG")
    if delta is not None:
        mark["R"] = min(delta[:3])>=-3 and min(delta[3:])>=-5
    return mark


def past(get,label):
    route = get("route",label)
    joint = []
    for k in ("D","L"):
        y = values(route[k]["want"],3)
        joint.append(pct(summarize(route[k]["full"],y),"both"))
    return earlier(get,label,paired=True)+joint


def inspect(info,ex,lines):
    assert info["quiet"]==20 and info["motion"]==150 and info["readings"]==12
    for k,depth in DEPTH.items():
        z = info[k]
        assert z["n"]==N and z["depth"]==depth
        assert z["ack_n"]==N*(3*depth+3+int(k=="E")) and 0<=z["ack"]<=z["ack_n"]
        for col,key in (("names","names"),("early_move","motion"),("early_ink","ink")):
            assert z[col]==values(z["events"][key]).sum()
        target = values(z["key"],3)
        assert (np.bincount(target)==N//3).all()
        if k!="D":
            assert np.all(target!=np.roll(target,N//2))
        else:
            a,b,c,d = target.reshape(4,-1)
            assert np.all((a==d)&(b==c)&(a!=b))
        examples(k,z,ex[k],target)
        list_modes = ["full"]
        if k in ("C","G"):
            list_modes += ["donor","original"]+(["mute"] if info["added"] else [])
        assert set(ex[k]["branches"])==set(list_modes)-{"original"}
        for mode in list_modes:
            part = z[mode if mode!="original" else "donor"]
            o = part["events"]
            y = np.roll(target,N//2) if mode=="donor" else target
            row = recount(z["events"],o,y,k)
            assert part["ack"]==values(o["ack"]).sum()
            expected = part["original"] if mode=="original" else part
            assert all(expected[u]==v for u,v in row.items())
            columns = ("sentence","held","within_one","both","groups","quiet","q_move",
                       "q_ink","move","ink","clean_right","finished")
            lines.append(info["name"]+" "+k+f" {mode:8} "+" ".join(f"{row[s]:4}" for s in columns)+
                         f" {part['ack']:4} {z['names']:4} {z['early_move']:4} {z['early_ink']:4}"+
                         f" {z['ack']:5}/{z['ack_n']:5}")


def report(export=False,prefix="Z1",base="Y1R",before=False,control="Z1u",prior="Z1b",
           updates=11100,expect=EXPECT,salt=552901,main=None):
    tag = prior if before else prefix
    old = HERE/"checks"/prior
    folder = old if before else HERE/"results"/(main or prefix)
    all_results = {}
    lines = [tag+" | 384 histories per panel. D has 96 groups of four. Others have 192 pairs.",
             "Joint = exact sentence and all last 10/150 ticks held within 1.5 px. Fine uses 1 px.",
             "Quiet through end of answer, Q movement and ink on question, final move and ink,",
             "clean = joint with quiet and no ink on reach. Named = separate probe on a copy.",
             "Early movement and ink at any prior statement. Last column exact prior replies.",
             "Donor and original rescore the same exchange against different answer keys.",
             "ID   Mode     exact hold fine both sets quiet Qmov Qink move ink clean done ack name Emov Eink earlier"]
    for label,prediction in ([(tag,ENTRY)] if before else [(control,CONTROL),(prefix,expect)]):
        lines.append("\n"+label)
        rows = {}
        for name in ORDER:
            def get(key,which=label):
                src = which[:-1] if which.endswith("f") else which
                active = src==label and (key=="both" or not before)
                loc = folder if active else HERE/"results"/src
                path = loc/f"{which}_{name}_{key}_result.json"
                if export and active:
                    save_json(path,load_json(WORK/path.name))
                return load_json(path)
            z = get("both")
            loc = folder/f"{label}_{name}_first.json"
            if export:
                save_json(loc,load_json(WORK/f"{label}_{name}_both_examples.json"),compact=True)
            ex = load_json(loc)
            m = z["meta"]
            initial = get("route",base)["meta"]
            assert z["started"]<=z["ended"] and z["name"]==name==m["name"]
            assert z["salt"]==salt and z["added"]==(label==prefix)
            if name[0]=="G":
                match = rows["C"+name[1]][0]
                assert m["practice"]==match["meta"]["practice"]
                assert all(abs(m[k]/match["meta"][k]-1.)<.01 for k in ("total","trainable"))
                assert all(z[k]["inputs"]==match[k]["inputs"] for k in DEPTH)
            inspect(z,ex,lines)
            compare = None
            changes = None
            if before:
                assert initial==m
            else:
                saved = load_json(old/f"{prior}_{name}_both_result.json")
                assert saved["meta"]==initial and saved["ended"]<=m["started"]
                assert m["previous"]==base and m["updates"]==updates and m["parent"]==initial["practice"]
                assert m["model_parent"]==initial["model_hash"] and m["state"]==initial["state"]
                count = (915 if name[0]=="C" else 783) if z["added"] else 0
                assert m["total"]==initial["total"]+count and m["connected"]==z["added"]
                assert all(z[k]["inputs"]==saved[k]["inputs"] for k in DEPTH)
                if z["added"]:
                    compare = all_results[control][name][0]
                    assert m["practice"]==compare["meta"]["practice"]
                    assert m["trainable"]==compare["meta"]["trainable"]+count
                for key in ("alias","language","memory","retention","pictures","sequence",
                            "follow","social","layout","route"):
                    x,y = get(key),get(key,base)
                    assert x["meta"]==m and y["meta"]==initial
                    for u in ("panels","inputs"):
                        if u in x:
                            assert x[u]==y[u]
                    for u in dict(layout="SDH",alias="DS",route="DL").get(key,""):
                        assert x[u]["inputs"]==y[u]["inputs"]
                a,b = past(get,base),past(get,label)
                changes = [v-u for u,v in zip(a,b)]
                lines.append("Retention % paired-M2 T1 named 8/8 pictures P I1 H1-D H1-S Q1-F O1-S O1-D O1-H Y1-D Y1-L")
                for t,seq in (("before",a),("after ",b),("delta ",changes)):
                    lines.append(name+" "+t+" "+" ".join(f"{v:6.2f}" for v in seq))
            lines.append(f"{name} {m['total']} parameters, {m['trainable']} active, {m['state']} state values")
            rows[name] = z,grade(z,changes,compare)
        all_results[label] = rows
        for arm,pred in prediction.items():
            for k in rows[arm+"1"][1]:
                flags = [rows[arm+s][1][k] for s in "123"]
                line = f"{label} {arm} {k}  "+"".join("P" if x else "F" for x in flags)
                line += "  PASS" if all(flags) else "  FAIL"
                if k in pred:
                    line += "  RIGHT" if pred[k]==all(flags) else "  WRONG"
                lines.append(line)
    content = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return all_results


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--before",action="store_true")
    ap.add_argument("--base",default="Y1R")
    a = ap.parse_args()
    if not a.before and not a.export:
        report(False,base=a.base,before=True)
    report(a.export,base=a.base,before=a.before)

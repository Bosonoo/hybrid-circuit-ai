"""I1. Independent cross-check of the same candidate hash through all activities."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct
from night_report import measure
from eye_report import verdict,BLOBS,SHAPES
import project_report as projects
import refer_report as speech
from contrast_report import extra

EXPECT = dict(C=dict(S=True,L=False,T=False,J=True,M=True,E=True,N=True,U=False,
                     FP=True,FB=False,FD=False,FV=True,WD=True,WC=True,WN=False,WL=True,WA=True,WQ=True),
              G=dict(S=True,L=False,T=True,J=True,M=True,E=False,N=True,U=False,
                     FP=True,FB=False,FD=True,FV=False,WD=True,WC=False,WN=False,WL=False,WA=False,WQ=True))


def combined(x):
    return (x["vision"]["start_and_finish_pct"]>=90 and min(pct(x[k]) for k in ("named","remembered"))>=85
            and min(pct(x,k) for k in ("summary","exact_name","exact_colour"))>=85
            and pct(x["drawing"],"whole")>=80 and pct(x,"complete")>=60 and x["quiet"]>=.9*x["quiet_n"])


def joint(motor,chat,j,old):
    hit = pct(motor["single"],"hit")
    return (min(chat[k]-old[k] for k in ("M2","T1"))>=-5 and hit>=90
            and hit>=pct(j["hand"]["single"],"hit")-3 and motor["single"]["median"] is not None
            and motor["single"]["median"]<=1. and pct(motor["colour"],"exact")>=90 and pct(motor["chat"],"quiet")>=90
            and all(pct(motor[k])>=85 and pct(motor[k])-pct(motor[ctrl])>=25
                    for k,ctrl in (("named","named_shuffle"),("new","new_shuffle"),("memory","erase"))))


def verify(export=False,prefix="I1",base="F1R",expect=EXPECT,seq_seed=41509,bench_seed=7,probe=88171,steps=0):
    first = speech.report(export,prefix,{},steps,base)
    both = extra(export,prefix,first)
    root = HERE/"results"/prefix
    rows,passes = {},{}
    lines = [prefix+" | Each row is one frozen model throughout. New fast state only at the start of an independent trial.",
             "Nights use weights only. Slow weights change separately for each synthetic owner.",
             "Three matched training seeds. No best seed. Full per-panel counts in dialogue.txt and digest.txt."]
    for name in projects.ORDER:
        def get(tag,first=False):
            suffix = "examples" if first else "result"
            f = f"{prefix}_{name}"+("_"+tag if tag else "")+"_"+suffix+".json"
            if export:
                save_json(root/f,load_json(WORK/f),compact=first)
            return load_json(root/f)
        def past(phase,tag=""):
            f = f"{phase}_{name}"+("_"+tag if tag else "")+"_result.json"
            return load_json(root.parent/phase/f)
        a = get("assembly")
        x,m,y,f,w,b,r,u = [get(k) for k in ("","memory","language","follow","sessions","pictures","retention","sequence")]
        assert all(row["meta"]==a and row["name"]==name for row in (x,m,y,f,w,b,r,u))
        assert a["base"]==base and a["name"]==name and a["updates"]==steps
        if steps:
            previous = past(base,"assembly")
            assert 0<a["trainable"]<a["total"] and a["model_parent"]==previous["model_hash"]
            assert all(a[k]==previous[k] for k in ("total","state","eye_hash","retinal","bank"))
        else:
            assert a["trainable"]==0
        assert a["body_hash"] and a["eye_hash"] and len(a["model_hash"])==64
        assert a["retinal"]==past("E1")["meta"]["practice"] and a["front"]==past(base,"language")["meta"]["practice"]
        assert u["bench"]==seq_seed and u["n"]==128 and u["messages"]==14 and u["ticks"]==3104
        assert u["quiet_n"]==1024 and u["complete"]<=min(u[k] for k in ("exact_name","exact_colour","summary"))
        assert u["complete"]<=min(u["drawing"]["whole"],u["named"]["held"],u["remembered"]["held"])
        examples = get("sequence",True)
        assert len(examples)==2 and all(len(v["facts"])==14 for v in examples)
        assert x["original_seed"]==bench_seed and x["probe_seed"]==probe and x["blobs"]==u["blobs"]==BLOBS
        for k in ("official","fresh","blind","live"):
            z = x[k]
            assert set(z["by_shape"])==set(SHAPES)
            assert (z["streams"],z["ticks"],z["seed"])==((200,1500,bench_seed) if k=="official" else (48,900,probe))
        if bench_seed==7:
            assert x["official"]["first"]==past("E1R")["official"]["first"]
        dates = [get("day"+str(day)) for day in (1,2)]
        assert all(day["parameters"]==a["total"] and all(o["verified"] for o in day["owners"]) for day in dates)
        assert dates[0]["ended"]<=dates[1]["started"]
        if export:
            from overnight import score
            d = load_json(WORK/"practice.json")
            owners = load_json(WORK/"day_labels.json")
            morning = load_json(WORK/f"{prefix}_{name}_night2.json")
            for i,v in enumerate(morning["rows"]):
                assert score(d,v["prior"],owners[name[1]+"_"+str(i)],1)==dates[0]["owners"][i]["cold"]
        night = measure(*dates)
        scores = y["speech"]
        t = scores["chat"]
        before = past("L1R")["talk"]
        check = both[name]
        raw = projects.grade(w,scores,b,projects.retain(root,name,r["earlier"],scores,b))
        v = verdict(x)
        motor = r["earlier"]
        ok = dict(S=check["S"],L=check["L"],
                  T=min(speech.cuts(t,before)[1:])>=-3 and all(t[k]>=max(50,3*t[k+"_ctrl"]) for k in ("M2","T1")),
                  J=joint(motor,t,past("J1R","world"),past("L1R")["mixed"]),
                  M=pct(b["new"],"whole")>=80 and min(j["coverage"] for j in b["new"]["by_kind"].values())>=.9,
                  E=all(v[k] for k in ("D0","D1","D2","D3","E","H")),
                  N=all(night["marks"][k] for k in ("SL1","SL2","SL3","SL4","SL5","B")),
                  U=combined(u))
        ok.update({"F"+k:check[k] for k in "PBDV"})
        ok.update({"W"+k:raw[k] for k in "DCNLAQ"})
        passes[name] = ok
        rows[name] = a,u,r,x,night,scores,m
        if name[0]=="G":
            other,history = rows["C"+name[1]][:2]
            assert abs(a["total"]/other["total"]-1.)<.01 and a["bank"]==other["bank"]
            assert a["front"]==other["front"] and a["retinal"]==other["retinal"]
            assert history["panels"]==u["panels"]
        lines.append(f"{name}  {a['total']} parameters   {a['state']} state scalars   {a['model_hash'][:16]}")
    lines.extend(["","Continuous trials (128). Trace %, held targets (last 10 within 1.5), exact words and all strokes.",
                  "Run  trace   favourite named summary whole dog colour all6 all6+quiet   quiet/1024  false presses"])
    for name,(_,u,*_) in rows.items():
        lines.append(f"{name}   {u['vision']['start_and_finish_pct']:5.2f}    {u['remembered']['held']:3d}     "
                     f"{u['named']['held']:3d}    {u['summary']:3d}   {u['drawing']['whole']:3d}   {u['exact_name']:3d}  "
                     f"{u['exact_colour']:3d}   {u['complete']:3d}   {u['plus_quiet']:3d}           {u['quiet']:4d}     {u['false_ink']:4d}")
    lines.append("\nIndependent screen tests, 384 each. Later median error in pixels. Stop = last 10 ticks all <=1 px.")
    lines.append("Run hit  error  stop  pen up blank still named shuffle new shuffle correction erased chat still colour exact")
    for name,(_,_,r,*_) in rows.items():
        motor = r["earlier"]
        strict,blank = r["strict"],r["blank"]
        single = motor["single"]
        v = single["median"]
        med = "n/a" if v is None else f"{v:.3f}"
        sub = "   ".join(f"{motor[k]['held']:4d}" for k in ("named","named_shuffle","new","new_shuffle","memory","erase"))
        lines.append(f"{name} {single['hit']:4d}  {med:>5s}  {strict['within_one']:3d}    {strict['up']:3d}      "
                     f"{blank['quiet']:3d}    {sub}       {motor['chat']['quiet']:3d}       {motor['colour']['exact']:3d}")
    lines.append("\nV10. 200 streams of 1500 ticks. Coverage within 1.5 px. Controls 48 streams of 900 ticks.")
    lines.append("Run   strokes  start%  both%    cov    px    stray  pen quiet  ring%   min cov    control%  no patch  no memory")
    for name,(_,_,_,x,*_) in rows.items():
        o = x["official"]
        def s(z):
            return "n/a" if z is None else f"{z:5.3f}"
        worst = min(y["coverage"] for y in o["by_shape"].values())
        lines.append(f"{name}    {o['strokes']:4d}  {o['started_pct']:6.2f}  {o['start_and_finish_pct']:6.2f}   "
                     f"{o['coverage_median']:5.3f}  {s(o['accuracy_median_px'])}  {s(o['stray_median'])}    "
                     f"{o['quiet_pen_pct']:6.2f}  {o['by_shape']['ring']['start_finish_pct']:6.2f}   {worst:5.3f}  "
                     +"    ".join(f"{x[k]['start_and_finish_pct']:6.2f}" for k in ("fresh","blind","live")))
    lines.extend(["\nNights. Direct and exact /64. Wording /128. Corrections /24. Second night fixed owners /16, all /32.",
                  "Run    cold exact wording   new old   kept changed  keptAll changedAll     delta M2 T1 bpc override"])
    for name,(_,_,_,_,night,*_) in rows.items():
        first,last = night["one"],night["two"]
        a = " ".join(f"{first[k][0]:4d}" for k in ("direct","exact","blind","new","obsolete"))
        b = "    ".join(f"{last[k][0]:4d}" for k in ("kept","changed","kept_all","changed_all"))
        lines.append(f"{name}    "+a+"   "+b+"    "+" ".join(f"{night['change'][k]:+.4f}" for k in ("M2_paired","T1","bpc","override")))
        lines.append("      "+" ".join(k+"="+("P" if night["marks"][k] else "F") for k in ("SL1","SL2","SL3","SL4","SL5","B")))
    lines.append("\nS short facts, L long, T old talk, J words and hand, M picture, E tracing, N two nights, U uninterrupted.")
    lines.append("F and W prefixes are the previous dialogue and editing tests. See dialogue.txt and digest.txt.")
    lines.append("F and L require both F1 and F1R sets. See additional.txt for the second set.")
    for arm,targets in expect.items():
        for key,pred in targets.items():
            checks = [passes[arm+s][key] for s in "123"]
            lines.append(f"{arm} {key:3s}   "+''.join("P" if b else "F" for b in checks)+
                         (" PASS" if all(checks) else " FAIL")+(" RIGHT" if all(checks)==pred else " WRONG"))
    data = "\n".join(line.rstrip() for line in lines)+"\n"
    path = root/"candidate.txt"
    if export:
        path.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert path.read_text(encoding="utf-8")==data
    print(data)
    return passes


if __name__=="__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base",default="F1R")
    ap.add_argument("--export",action="store_true")
    args = ap.parse_args()
    verify(args.export,base=args.base)

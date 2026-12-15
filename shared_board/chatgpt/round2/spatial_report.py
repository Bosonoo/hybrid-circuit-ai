"""O1. Recompute placement, transfer and earlier task marks from public files."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from spatial_book import SHAPES
from spatial_panels import PANELS
from joint_report import pct
from social_report import retention,ORDER
from spatial_mark import LENGTH

EXPECT = {a:dict(S=True,D=True,H=False,W=False,L=False,A=False,Q=a=="C",R=False) for a in "CG"}


def rate(x):
    return 100*x["whole"]/x["n"]


def draw(row,which="normal",key="draw"):
    return row[which][key]


def grade(z,changes):
    def marked(k):
        x = draw(z[k])
        overall = (100*x["starts"]/x["strokes"]>=90 and x["coverage"]>=.90 and x["stray"]<=.10
                   and rate(x)>=80 and min(v["coverage"] for v in x["by_shape"].values())>=.90)
        if k=="S":
            return (overall and min(map(rate,x["by_shape"].values()))>=80 and
                    rate(x)-rate(draw(z[k],"substitute"))>=40)
        return overall and 2*pct(x,"pairs")>=70
    earlier = z["H"]
    actual = rate(draw(earlier))
    against = min(actual-rate(draw(earlier,s)) for s in ("exchange","clear"))
    quiet = all(z[k]["early_ink"]<=.02*z[k]["n"] for k in ("H","WD","WH"))
    for k in ("note","talk"):
        raw = z[k]["normal"]
        quiet &= raw["ink"]<=.02*raw["n"] and pct(raw,"quiet")>=90
    return dict(S=marked("S"),D=marked("D"),H=marked("H"),W=marked("WD") and marked("WH"),L=marked("L"),
                A=marked("H") and rate(draw(earlier,"exchange","donor"))>=75 and against>=50,
                Q=quiet,R=min(changes[:3])>=-3 and min(changes[3:])>=-5)


def inspect(z,ex):
    assert z["ticks"]==LENGTH and z["interim"]==20
    for k in PANELS:
        v = z[k]
        assert v["n"]==dict(S=640,talk=384).get(k,320)
        assert v["before"]==dict(H=3,WH=3,L=27).get(k,0)
        assert len(ex[k]["before"])==v["before"]
        if k in ("H","WH","L"):
            lead = ex[k]["before"]
            assert [j for j,x in enumerate(lead) if x[0][0]!=x[1][0]]==[2]
            assert ex[k]["normal"][0]["q"]==ex[k]["normal"][1]["q"]
        for u in ["normal"]+dict(S=["substitute"],H=["exchange","clear"]).get(k,[]):
            trial = v[u]
            assert len(ex[k][u])==2 and trial["n"]==v["n"]
            assert 0<=trial["ack"]<=trial["finished"]<=v["n"]
            assert max(trial["move"],trial["ink"],trial["future"])<=v["n"]-trial["quiet"]
            assert trial["quiet"]>=v["n"]-trial["move"]-trial["ink"]-trial["future"]
            for item in ex[k][u]:
                for s in item["strokes"]:
                    assert 0<=s["tick"]<s["lift"]<=LENGTH and len(s["points"])==s["lift"]-s["tick"]
            if k in ("talk","note"):
                continue
            for mode in (("draw","donor") if u=="exchange" else ("draw",)):
                r = trial[mode]
                assert r["n"]==trial["n"] and r["pending"]==trial["future"]
                assert r["strokes"]==(1 if k=="S" else 2)*r["n"]
                assert set(r["by_shape"])==set(SHAPES)
                assert r["strokes"]==sum(x["n"] for x in r["by_shape"].values())
                assert r["starts"]==sum(x["starts"] for x in r["by_shape"].values())
                assert all(0<=x["whole"]<=x["stroke"]<=x["starts"]<=x["n"] for x in r["by_shape"].values())
                assert (1 if k=="S" else 2)*r["whole"]==sum(x["whole"] for x in r["by_shape"].values())
                assert r["whole"]<=r["exact_count"]<=r["n"]-r["extra"]-r["empty"]
                assert r["made"]<=min(r["starts"],r["ends"])<=r["strokes"]
                assert r["whole"]<=r["n"]-r["pending"]
                if k!="S":
                    assert 2*r["pairs"]<=r["whole"]<=r["n"]//2+r["pairs"]


def old_marks(get,tag):
    standard = retention(get,tag)
    speech = get("social",tag)["F"]
    picture = get("sessions",tag)
    assert picture["C_yes"]["n"]==picture["C_no"]["n"]==192
    prior = standard[:3]+[pct(speech["all"],"exact"),standard[7],standard[8],standard[6],standard[4],
                          100*picture["C_pairs"]/192]
    adjacent = get("language",tag)["speech"]["chat"]
    assert adjacent["paired_n"]==234 and adjacent["pairs"]==265
    return prior,[standard[3],standard[5],*standard[9:],adjacent["M2_paired"]]


def report(export=False,prefix="O1",base="Q1R",expect=EXPECT,updates=8400,reference=None,extra=None):
    folder = HERE/"results"/prefix
    lines = [prefix+" | Spatial decisions from speech and the existing drawing memory.",
             "S one shape. D direct. H corrected history. W held wordings. L adds 24 unrelated questions.",
             "S /640, others /320 drawings and /160 pairs. Two-shape drawings need both in order.",
             "All have 640 requested strokes. A second veto checks for a planned contact beyond 320 ticks.",
             "Run panel starts made   median coverage / stray    whole pairs   early move ink   extra pending ack"]
    results = {}
    for name in ORDER:
        def get(k,tag=prefix):
            src = tag[:-1] if tag.endswith("f") else tag
            if k=="sessions" and tag==base and not (HERE/"results"/base/f"{tag}_{name}_sessions_result.json").exists():
                src = prefix
            if k=="sessions" and tag==reference and reference=="Q1R":
                src = "O1"
            path = HERE/"results"/src/f"{tag}_{name}_{k}_result.json"
            if export and src==prefix:
                save_json(path,load_json(WORK/path.name))
            return load_json(path)
        z = get("layout")
        loc = folder/f"{name}_first.json"
        if export:
            save_json(loc,load_json(WORK/f"{prefix}_{name}_layout_examples.json"),compact=True)
        inspect(z,load_json(loc))
        meta,prior = z["meta"],get("social",base)["meta"]
        assert z["name"]==meta["name"]==name
        assert meta["updates"]==updates and meta["previous"]==base
        assert prior["practice"]==meta["parent"] and meta["model_parent"]==prior["model_hash"]
        assert meta["state"]==prior["state"]
        if reference is None:
            assert prior["total"]+meta["trainable"]==meta["total"]
        else:
            assert prior["total"]==meta["total"] and prior["trainable"]==meta["trainable"]
            assert all(z[k]["inputs"]==get("layout",base)[k]["inputs"] for k in PANELS)
        if name[0]=="G":
            twin = results["C"+name[1]][0]
            assert all(z[k]["inputs"]==twin[k]["inputs"] for k in PANELS)
            assert twin["meta"]["practice"]==meta["practice"]
            assert all(abs(twin["meta"][k]/meta[k]-1)<.01 for k in ("total","trainable"))
        for k in ("alias","language","memory","retention","pictures","sequence","follow","sessions","social"):
            x,y = get(k),get(k,base)
            assert x["name"]==y["name"]==name and x["meta"]==meta and y["meta"]==prior
            for f in ("panels","inputs"):
                if f in x:
                    assert x[f]==y[f]
            if k=="alias":
                assert all(x[a]["inputs"]==y[a]["inputs"] for a in ("D","S","U"))
        before,early = old_marks(get,reference or base)
        after,late = old_marks(get,prefix)
        loss = [a-b for a,b in zip(after,before)]
        results[name] = z,grade(z,loss),before,after,loss,early,late
        for k in PANELS[:6]:
            v = z[k]
            x = draw(v)
            lines.append(f"{name} {k:4}   {x['starts']:4} {x['made']:4}      {x['coverage']:.3f}   {x['stray']:.3f}"
                         f"        {x['whole']:4} {str(x['pairs']):>5}        {v['early_move']:3} {v['early_ink']:3}"
                         f"      {x['extra']:3} {x['pending']:4} {v['normal']['ack']:6}")
    lines.append("\nSingle marks made out of 64 each, in this order. "+" ".join(SHAPES))
    for name,(z,*_) in results.items():
        lines.append(name+" "+" ".join(f"{draw(z['S'])['by_shape'][k]['whole']:5}" for k in SHAPES))
    lines.extend(["","Controls. S changed name /640. H after exchange against donor and original then erased /320.",
                  "Talk /384, note /320. No movement or ink, any contact, any movement."])
    for name,(z,*_) in results.items():
        counts = [draw(z["S"],"substitute")["whole"],draw(z["H"],"exchange","donor")["whole"],
                  draw(z["H"],"exchange")["whole"],draw(z["H"],"clear")["whole"]]
        counts.extend(z[k]["normal"][g] for k in ("talk","note") for g in ("quiet","ink","move"))
        lines.append(name+" "+" ".join(f"{v:5}" for v in counts))
    lines.append("\nRetention %. M2-265 T1 named Q1 whole H1-D H1-S I1-six M1R-new W1-C. Then long 8/8 P U-say U-still U-both M2-paired-234.")
    for name,(z,g,b,a,l,early,late) in results.items():
        for label,vs in (("before",b+early),("after ",a+late),("change",l)):
            lines.append(f"{name} {label} "+" ".join(f"{v:6.2f}" for v in vs))
    for name,(z,*_) in results.items():
        m = z["meta"]
        lines.append(f"{name}  {m['total']} parameters, {m['trainable']} trained, {m['state']} state values.")
    if extra is not None:
        extra(lines,results,folder,export)
    for arm,pred in expect.items():
        for key,val in pred.items():
            ok = [results[arm+s][1][key] for s in "123"]
            lines.append(f"{arm} {key}  "+"".join("P" if x else "F" for x in ok)+
                         ("  PASS" if all(ok) else "  FAIL")+("  RIGHT" if all(ok)==val else "  WRONG"))
    out = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(out,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==out
    print(out)
    return results


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--base",default="Q1R")
    args = ap.parse_args()
    report(args.export,base=args.base)

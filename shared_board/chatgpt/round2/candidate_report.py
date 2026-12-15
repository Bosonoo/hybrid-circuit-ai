"""B1. Verify one immutable lineage. No substitutions across seeds, arms or versions."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from candidate_path import ROOT,public,verify
from lessons import WORK,load_json,save_json
from candidate_model import NAMES
from candidate_checks import flags,speech,hand,scene,visual,visit,topic,social,previous
import candidate_speed
import candidate_recall
import candidate_dawn
import visit_report

FOLDER = ROOT/"B1"
MARKS = dict(S="short facts and original talk retained",L="original and new long conversations",
             T="original follow-up topic",J="talk and hand retained, targeting and link controls",
             P="point, stop and stay still",E="V10 trace in both samples",D="single mark and 12 strokes",
             N="two nights on all four panels",U="six outcomes on both combined samples")
EXPECT = {"C":set("TPE"),"G":set("P")}
EXTRA = {"Q1":set("FLA"),"Q1R":set("FLA"),"TH":set()}


def keep(file,lines,export):
    text = "\n".join(x.rstrip() for x in lines)+"\n"
    path = FOLDER/file
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert text==path.read_text(encoding="utf-8")
    return text


def common(export,tag,name,part="",kind="result"):
    stem = f"{tag}_{name}"+("_"+part if part else "")
    f = FOLDER/(stem+"_"+kind+".json")
    if export:
        save_json(f,load_json(WORK/f.name),compact=kind!="result")
    return load_json(f)


def decision(label,passed,want=None):
    final = all(passed)
    word = "PASS" if final else "FAIL"
    forecast = "" if want is None else "  RIGHT" if want==final else "  WRONG"
    return f"{label:8} "+"".join("P" if x else "F" for x in passed)+f"  {word}"+forecast


def report(export=False):
    with redirect_stdout(StringIO()):
        packages = candidate_speed.report()
        facts = candidate_recall.report()
        nights = candidate_dawn.render()
        visits = visit_report.report()
    assert all(p["P"] for p in packages.values()),"Package differs. Re-run the daytime checks on the package."
    versions = {name:public("B1",name,"package","B1p") for name in NAMES}
    source, = set(v["source"] for v in versions.values())
    chain,parents = verify(source)
    chain.append("Package identity and model fingerprint prefixes below. Full model hashes checked in JSON.")
    tickets = {}
    for name in NAMES:
        manifest = versions[name]
        meta = parents[name]
        assert manifest["model_hash"]==meta["model_hash"]
        assert meta["total"]==manifest["parameters"]
        assert sum(manifest["state"].values())==meta["state"]+12288
        chain.append(name+"  "+manifest["identity"]+"  "+meta["model_hash"][:32])
        tickets[name] = {}
        for k,tag,part in (("old","B1",""),("new","B1e",""),("carry","B1u","sequence"),
                           ("topic","B1","topic"),("extra","B1w","social"),("order","B1w","order")):
            r = common(export,tag,name,part)
            assert r["meta"]==meta and r["name"]==name
            # eye_test records the finish of each panel, without
            # duplicating the final timestamp at the top level.
            if k in ("old","new"):
                times = [manifest["ended"],r["started"]]
                times += [r[p]["ended"] for p in ("official","fresh","blind","live")]
                assert times==sorted(times)
            else:
                assert manifest["ended"]<=r["started"]<=r["ended"]
            tickets[name][k] = r
        for tag in ("B1","B1e"):
            trail = common(export,tag,name,"action","example")
            assert len(trail)==520 and all(len(v)==3 and v[-1] in (0,1) for v in trail)
        for tag in (source,"B1u"):
            pair = common(export,tag,name,"sequence","examples")
            assert len(pair)==2 and all(len(r["facts"])==14 for r in pair)
    keep("practice.txt",chain,export)
    log = ["B1 | Same endpoint for the entire row. Only deliberate intervention runs change ordinary state.",
           "The package's extra statistics do not reach the daytime outputs. B1p checks every seed.",
           "Same tasks as the last J2 stage use its published results with their original identities.",
           "TH, new Q1R sessions, both V10 panels, U fresh, new fact panels, nights and visits use the packages.",
           "Paths are numeric points from the simulator. No desktop access.",
           "For the complete night and visit scores see B1n and B1c separately."]
    table,aux = {},{}
    for name in NAMES:
        meta,r = parents[name],tickets[name]
        def take(k,second=False):
            result = public(source+("f" if second else ""),name,k,source)
            assert result["meta"]==meta and result["name"]==name
            return result
        assert r["topic"]["source"]==source
        assert r["carry"]["panels"]!=take("sequence")["panels"]==public("I1R",name,"sequence")["panels"]
        assert r["extra"]["inputs"]==public("Q1Rw",name,"social","Q1R")["inputs"]
        assert r["order"]["inputs"]==public("Q1Rw",name,"order","Q1R")["inputs"]
        assert take("social")["inputs"]==public("Q1",name,"social")["inputs"]
        if name[0]=="G":
            twin = tickets["C"+name[1]]
            assert twin["carry"]["panels"]==r["carry"]["panels"]
            for k in ("extra","order"):
                assert twin[k]["inputs"]==r[k]["inputs"]
        log.extend(["",name+" "+source+"   "+meta["model_hash"][:32]])
        main,f = speech(name,take,facts[name],log)
        main.update(hand(name,take,log))
        drawing,halves = scene(name,take,log)
        main.update(drawing)
        v = {}
        for i,k in enumerate(("old","new")):
            match = tickets["G"+name[1]][k] if name[0]=="C" else None
            v[k] = visual(name,r[k],i,log,match)
        main["E"] = all(v.values())
        primary = visit(name,take("sequence"),False,log)
        fresh = visit(name,r["carry"],True,log)
        main["U"] = primary and fresh
        main["N"] = all(nights[name,p]["N"] for p in candidate_dawn.PANELS)
        table[name] = main
        a = dict(FT=f,drawing=halves,trace=v,carry=dict(original=primary,fresh=fresh),
                 package=packages[name],visit=visits[name])
        a["TH"] = topic(name,take,r["topic"],common(export,"B1",name,"topic","examples"),log)
        a["Q1"] = social(name,take("social"),common(export,source,name,"social","examples"),source,log)
        a["Q1R"] = social(name,r["extra"],common(export,"B1w",name,"social","examples"),source,log,r["order"])
        a.update(previous(name,take,log))
        log.append(name+"  "+flags(main))
        for label,mark in a.items():
            log.append(f"   {label:8} "+flags(mark))
        aux[name] = a
    keep("observations.txt",log,export)
    assert all(set(row)==set(MARKS) for row in table.values()) and set(table)==set(NAMES)
    lines = ["B1 | One model, no replacement across skills. Each triplet lists seeds 1, 2, 3.",
             "P pass, F fail. Every seed required. T counts naming a topic. See exact matches in observations.",
             "D requires both single shapes and complete pictures. U covers the daytime sequence.",
             "B1c additionally tests the whole evening and morning with a real local click.",
             "RIGHT or WRONG records a prior group forecast, never the quality of an answer.", ""]
    for k,meaning in MARKS.items():
        lines.append(f"{k}  {meaning}")
        for arm in "CG":
            checks = [table[arm+i][k] for i in "123"]
            lines.append("   "+decision(arm,checks,k in EXPECT[arm]))
    for arm in "CG":
        count = sum(all(table[arm+s][k] for s in "123") for k in MARKS)
        lines.append(arm+" passed "+str(count)+" of 9 gates")
    lines.append("\nComponents, paired tests and interventions. Prior R and earlier gains are not re-awarded.")
    lines.append("FT gives the two earlier follow-up sets. D1/D1R angle and direction remained failures.")
    lines.append("That older angle input is absent in this model. B1 never substitutes a drawing for that trial.")
    for tag,fields in aux["C1"].items():
        lines.append("\n"+tag)
        for field in fields:
            for arm in "CG":
                selected = [aux[arm+s][tag][field] for s in "123"]
                want = field in EXTRA[tag] if tag in EXTRA else None
                lines.append(decision(arm+" "+field,selected,want))
    print(keep("digest.txt",lines,export))
    return table,aux


if __name__=="__main__":
    report("--export" in sys.argv)

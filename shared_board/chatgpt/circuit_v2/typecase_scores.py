"""Replay the writing proofs, recompute free answers and expose counts only."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import math
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from typecase_train import ARMS,VIEWS,origins,digest,signature,directory,STEPS
from typecase_run import TESTS,SOURCES
from typecase_cases import fresh,summarize,verify as deck
from jot_cases import stamp
from jotlex_cases import exams,trace,signature as traceproof,result,collapse
from jot_scores import retention,score,verify
from keyway_world import atlas
from galleyr_scores import readfile
from book_stream import CODE


def decide(allrows):
    p=allrows["parent"]
    a=allrows["aligned"]
    r=allrows["raw"]
    x=allrows["crossed"]
    diff=dict(held=a["withheld_object"]-p["withheld_object"],
              raw_delta=a["withheld_object"]-r["withheld_object"],
              invented=a["invented_object"]-p["invented_object"],
              familiar=a["familiar_object"]-p["familiar_object"],
              perturb=a["test_usual"]-x["test_usual"])
    adequate=diff["held"]>=16 and diff["raw_delta"]>=8 and diff["invented"]>=32 and diff["familiar"]>=-4
    spelling=(a["test_usual"]*100>=90*128 and a["test_wide"]*100>=70*128 and
              diff["perturb"]*100>=20*128)
    controls=(a["test_route"]*100>=95*1024 and a["test_colour"]*100>=95*256 and
              a["test_hidden"]*100>=95*512 and a["access"] and a["shown_colour"]*100>=95*480 and
              (a["blank_colour"]+a["blank_object"])*100>=95*960)
    return dict(**diff,pieces=adequate,untaught=spelling,controls=controls,
                passed=adequate and spelling and controls)


def verify_fit(root,arm,seed,tables):
    tag=arm+str(seed)
    folder=directory(root,arm,seed).relative_to(root)
    plan=readfile(folder/"settings.json")
    if not plan:
        return None
    parent=report.read("v2jotrtune"+tag+"/result.json")
    stream=report.read("v2jotrdata"+str(seed)+"/settings.json")
    assert plan["origin"]==parent["sha256"] and parent["proof"]["same"]
    assert plan["seed"]==seed and plan["arm"]==arm and plan["cases"]==deck()
    assert plan["steps"]==STEPS and plan["examples"]==8 and plan["ticks"]==128
    assert plan["held"]==plan["newquestions"]==0 and plan["inputs"]==stream["sha256"]
    assert plan["source"]==origins()
    seal=signature(plan)
    tables["plans"].append(dict(run=tag,**{k:v for k,v in plan.items() if k not in ("source","paths")},
                     **{"file_"+k:v for k,v in plan["source"].items()},
                     **{"lookup_"+k:v for k,v in plan["paths"].items()},config=seal))
    doc=readfile(folder/"result.json")
    if not doc:
        return None
    proof=doc["proof"]
    assert doc["config"]==seal and len(doc["curves"])==STEPS and proof["exact"]
    assert proof["verified"]==signature([s["both"] for s in doc["curves"][100:110]])
    for form in VIEWS:
        assert digest(root/folder/(form+".f32"))==doc["sha256"][form]
        evidence=doc["preflight"][form]
        assert evidence["prefix"] and evidence["first"] and evidence["exact"] and evidence["tick"]<.00025
        tables["fits"].append(dict(run=tag,form=form,seconds_pair=doc["seconds"],
                                  weights=doc["sha256"][form],restart=proof["verified"],**evidence))
        for k,item in enumerate(doc["curves"],1):
            assert item["k"]==k
            v=item["both"][form]
            assert math.isfinite(v["loss"]) and math.isfinite(v["grad"])
            assert 0<=v["ok"]<=v["n"] and 0<=v["bare"]<=v["n"]
            tables["updates_"+form+str(seed)].append(dict(run=tag,k=k,**v))
        assert doc["curves"][-1]["both"][form]["state"]==doc["sha256"][form]
    return plan,doc


def verify_words(folder,d,exposure,enc,meta,tables):
    raw=(folder/"answers.private").read_bytes()
    assert sha256(raw).hexdigest()==d["source"] and traceproof(exposure)==d["trace"]
    first,second=json.loads(raw)
    original=[result(q,exposure,enc,answer) for q,answer in zip(exams(),first,strict=True)]
    main,cells=collapse(original)
    assert d["main"]==main and d["cells"]==cells
    assert main["n"]==1920
    new=list(fresh())
    extras=summarize(new,second)
    assert d["unseen"]==extras
    for name,items,records,number in (("original",list(exams()),first,950),("fresh",new,second,520)):
        encountered={}
        bins=defaultdict(list)
        for row,entry in zip(items,records,strict=True):
            ui=(row["q"],row["page"])
            reply=(entry["reply"],entry["open"],entry["back"],entry["stop"])
            assert encountered.setdefault(ui,reply)==reply
            if name=="fresh":
                right=entry["reply"]==row["answer"] and entry["stop"]=="sent" and reply[1:3]==(4,5)
                bins[(row["group"],row["frame"],row["field"],row["hidden"])].append(right)
        assert len(encountered)==number
        for (g,j,f,hidden),results in bins.items():
            assert len(results)==32
            tables["transfer"].append(dict(**meta,group=g,frame=j,field=f,hidden=hidden,n=32,
                                          correct=sum(results)))
    tables["panels"].extend(dict(**meta,**r) for r in cells)
    values=dict(**main,**{"test_"+k:v for k,v in extras.items()})
    tables["answers"].append(dict(**meta,**values,source=d["source"],trace=d["trace"],seconds=d["seconds"]))
    return values


def emit():
    root=report.DATA
    if not (root/"v2books/edition1/alphabet.json").is_file():
        return
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    def tokens(s):
        return [v+8 for v in codec.encode(s).ids]
    tables=defaultdict(list)
    bank=None
    for seed in (1,2,3):
        exposure=None
        for arm in ARMS:
            tag=arm+str(seed)
            loaded=verify_fit(root,arm,seed,tables)
            if loaded is None:
                continue
            plan,doc=loaded
            gathered={}
            for form in TESTS:
                folder=Path("v2typecaseexam"+form+tag)
                settings=readfile(folder/"settings.json")
                if not settings:
                    continue
                meta=dict(run=tag,seed=seed,form=form)
                assert settings["form"]==form and settings["run"]==tag and settings["seed"]==seed
                assert settings["code"]==origins(SOURCES) and settings["test"]==stamp()
                assert settings["origin"]==plan["origin"] and settings["cases"]==plan["cases"]
                assert settings["config"]==doc["config"]
                if form=="parent":
                    assert not settings["projection"] and settings["speech"]==plan["origin"]
                else:
                    assert settings["projection"]==doc["sha256"]["raw" if form=="raw" else "aligned"]
                    h=sha256((root/("v2jotrtune"+tag)/"parameters.f32").read_bytes())
                    assert h.hexdigest()==plan["origin"]
                    h.update((directory(root,arm,seed)/("raw.f32" if form=="raw" else "aligned.f32")).read_bytes())
                    assert h.hexdigest()==settings["speech"]
                pin=digest(root/folder/"settings.json")
                tables["settings"].append(dict(**meta,config=pin,plan=doc["config"],base=plan["origin"],
                   weights=settings["speech"],optical=settings["sight"],motor=settings["motor"],
                   projection=settings["projection"],**{"file_"+k:v for k,v in settings["code"].items()}))
                words=readfile(folder/"lex.json")
                if words:
                    assert words["settings"]==pin and words["weights"]==settings["speech"]
                    assert words["data"]==plan["inputs"]
                    if exposure is None:
                        source=root/("v2jotrdata"+str(seed))/"stream.u16"
                        assert digest(source)==plan["inputs"]
                        block=np.fromfile(source,dtype="<u2").reshape(STEPS,16,129)
                        exposure=trace(block,tokens)
                    gathered[form]=verify_words(root/folder,words,exposure,tokens,meta,tables)
                    if form=="parent":
                        prior=readfile(Path("v2jotrlex"+tag)/"result.json")
                        if prior:
                            assert prior["main"]==words["main"]
                action=readfile(folder/"desk.json")
                if action:
                    assert action["settings"]==pin
                    if bank is None:
                        bank,reference=atlas(root)
                    assert settings["bank"]==reference
                    paths=verify(root/folder,action,bank)
                    counts=score(action["rows"],paths)
                    tables["desk"].append(dict(**meta,**counts,seconds=action["seconds"],
                                               texts=action["texts"],traces=action["traces"]))
                    tables["trials"+str(seed)].extend(dict(**meta,**r) for r in action["rows"])
                    tables["paths"].extend(dict(**meta,**r) for r in paths)
                old=readfile(folder/"old.json")
                if old:
                    assert old["settings"]==pin
                    past=retention(folder,old,settings,codec)
                    tables["previous"].append(dict(**meta,**past))
                if old and action:
                    tables["physical"].append(dict(**meta,complete=counts["success_complete"],
                        **{k:counts[k] for k in ("own","other","hidden","unsafe")},prior=past["maintained"],
                        passed=counts["qualified"] and past["maintained"]))
            if set(gathered)==set(TESTS):
                tables["decisions"].append(dict(run=tag,seed=seed,**decide(gathered)))
    for k,rows in tables.items():
        if rows:
            report.output("typecase_"+k+".csv",rows)
    print("TYPECASE",len(tables["fits"]),"fits",len(tables["decisions"]),"word tests",
          len(tables["physical"]),"physical gates")


if __name__=="__main__":
    emit()

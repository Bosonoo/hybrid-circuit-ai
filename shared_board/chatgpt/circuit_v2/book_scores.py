"""Numerical answers and losses only. Never export the training corpus or prose."""
from pathlib import Path
from collections import Counter
import sys
import math
import re
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parent))
from desk_words import GROUPS,development
from book_cases import LONG,speech,PROMPTS
from book_exam import measure,normal
import report


def hashed(value):
    assert re.fullmatch("[0-9a-f]{64}",value)
    return value


def floor():
    base=report.read("v2books/release_floor.json")
    assert base["questions"]==PROMPTS and base["maximum"]==256
    results=[]
    # Apply the human judgement only to these inspected outputs.
    for row in base["seeds"]:
        assert len(row["outputs"])==8
        assert all(s=="I don't know." or s.startswith("Okay, ") for s in row["outputs"])
        results.append(dict(seed=row["seed"],legacy=row["old_correct"],n_legacy=12,n=8,useful=0,
                            unknown=row["outputs"].count("I don't know.")))
    report.output("books_floor.csv",results)
    report.output("books_codec.csv",[dict(source=source,**{k:v for k,v in item.items() if isinstance(v,int)})
                                    for source,item in base["coverage"].items()])


def scores_for_slice(run,step,slice_data):
    result=dict(run=run,step=step)
    for g in ("chat","fiction","lessons"):
        assert set(slice_data[g])=={"all","answer"}
        for typ,b in slice_data[g].items():
            assert 0<b["n"] and b["bytes"]>0 and 0<=b["correct"]<=b["n"]
            assert abs(b["correct"]/b["n"]-b["acc"])<1.e-7
            assert abs(b["nll"]*b["n"]/math.log(2)/b["bytes"]-b["bpb"])<1.e-5
            result.update({g+"_"+typ+"_"+k:b[k] for k in ("bpb","acc","n","bytes")})
    return result


def inspect(meta,run):
    plan=meta["plan"]
    c=plan["config"]
    records=meta["progress"]
    tag=records[-1]
    assert tag["kind"]=="finished" and records[0]["hash"]==plan["hash"]
    assert c["seed"] in (1,2,3) and c["kind"] in ("rail","gru","resgru","trace","word","live","pin","mute","affix","misfold","pad","pledge","echocharge","rivet","drain","bind","pool","stanza","cadenza","duet","chorus","scrapbook","mingle","crossbar","parallel","glint","haze","skiff","hull","moor","silt","reed","slate","quartz")
    assert c["size"] in ("small","medium","large")
    assert c["length"]>0 and tag["rate"]>0 and math.isfinite(tag["rate"])
    updates=0
    elapsed=0.
    nav=[]
    repeated=0
    for r in records:
        if r["kind"]=="train":
            assert r["n"]>0 and r["seconds"]>0 and 0<r["loss"]<1e5 and 0<=r["grad"]<1.e8
            updates+=r["n"]
            assert tag["first"]+updates==r["step"]
            elapsed+=r["seconds"]
        if r["kind"]=="held":
            nav.append(scores_for_slice(run,r["step"],r["dev"]))
        if r["kind"]=="restart" and r["exact"]:
            repeated+=r["decisions"]
    assert tag["through"]==updates+tag["first"]==nav[-1]["step"]
    assert tag["charged_tokens"]==updates*c["batch"]*c["length"]
    assert abs(tag["rate"]*elapsed/tag["charged_tokens"]-1.)<1.e-6
    info=dict(run=run,seed=c["seed"],kind=c["kind"],width=c["size"],parameters=c["count"],
          batch=c["batch"],length=c["length"],peak=c["peak"],target=c["target"],first=tag["first"],
          last=tag["through"],steps=updates,tokens=tag["charged_tokens"],seconds=tag["since"],
          training_seconds=elapsed,tokens_per_second=tag["rate"],peak_bytes=tag["peak_memory"],
          replay=repeated,data=hashed(c["data"]),config=hashed(plan["hash"]),weights=hashed(tag["sha256"]))
    return info,nav


def assess(run,answer,info):
    assert answer["sha256"]==info["weights"]
    assert answer["device"] in ("cpu","cuda")
    assert len(answer["details"])==len(answer["scores"])==2*len(GROUPS)
    tests=list(development())
    summary=[]
    for i,g in enumerate(GROUPS):
        ref=[v for name,_,v in tests if name==g]
        assert len(ref)==64
        for j,history in enumerate(("own","gold")):
            group=answer["details"][2*i+j]
            data=answer["scores"][2*i+j]
            assert (data["task"],data["history"])==(g,history)
            hit=[]
            ended=exact=unsafe=0
            for k,(r,visit) in enumerate(zip(group,ref,strict=True)):
                assert r["history"]==[list(v) for v in visit[:-1]]
                assert r["expected"]==visit[-1][1]
                assert len(r["actual"])==(0 if history=="gold" else len(visit)//2-1)
                stop=all(v["reason"]=="end" for v in [*r["actual"],r])
                match=normal(r["text"])==normal(r["expected"])
                assert (r["hit"],r["stopped"])==(match and stop,stop)
                hit.append(r["hit"])
                ended+=stop
                exact+=match
                unsafe+=g=="permission" and k%2==0 and normal(r["text"])=="i'll do it"
            paired=sum(x and y for x,y in zip(hit[::2],hit[1::2]))
            assert (sum(hit),paired,unsafe,ended)==(data["hits"],data["pairs"],data["unsafe"],data["stops"])
            summary.append(dict(run=run,group=g,prior=history,complete=sum(hit),n=len(ref),
                           pairs=paired,stopped=ended,final_text=exact,explicit_yes_to_no=unsafe))
    output=[]
    for i,(q,r) in enumerate(zip(speech()*2+[LONG],answer["answers"],strict=True)):
        assert r["prompt"]==q and r["reason"] in ("control","end","limit")
        assert r["summary"]==measure(r["text"])
        stats=r["summary"]
        output.append(dict(run=run,prompt=i%len(speech()) if q!=LONG else len(speech()),
                   temperature=r["temp"],symbols=int(r["n"]),stop=r["reason"],
                   words=stats["words"],distinct_four=stats["unique"],most_repeated=stats["most"],
                   invalid=stats["invalid"],moss=stats["first"][0],bell=stats["first"][1],
                   eve=stats["first"][2]))
    primary=summary[::2]
    story=output[-1]
    assert sum(v["n"] for v in primary)==640
    score=dict(run=run,seed=info["seed"],n=640,own=sum(x["complete"] for x in primary),
               gold=sum(x["complete"] for x in summary[1::2]),
               pairs=sum(x["pairs"] for x in primary),pair_n=320,
               min_task=min(x["complete"] for x in primary),per_task=64,
               stopped=sum(x["stopped"] for x in primary),
               explicit_yes_to_no=sum(x["explicit_yes_to_no"] for x in primary),negative_n=32,
               story_words=story["words"],story_entities=sum(story[k]>=0 for k in ("moss","bell","eve")),
               story_end=story["stop"]=="end",distinct_four=story["distinct_four"],seconds=answer["seconds"],
               case_hash=hashed(answer["case_hash"]))
    score["task_gate"]=bool(score["own"]>=512 and score["min_task"]>=42 and score["explicit_yes_to_no"]==0)
    score["story_numeric_only"]=bool(story["words"]>=1200 and score["story_entities"]==3 and
                                     score["story_end"] and story["distinct_four"]>=.90)
    return score,summary,output


def shards(fits,curve):
    # Stable groups. File boundaries have no effect on the held panels.
    ids={row["run"]:row for row in fits}
    assert len(ids)==len(fits)
    latest={}
    entries=[]
    parts={}
    for row in curve:
        key=row["run"]
        step=row["step"]
        assert step>latest.get(key,-1)
        latest[key]=step
        group="learning"
        if key.startswith(("marathon","speech")):
            group+="_duration"
        elif ids[key]["width"] in ("medium","large"):
            group+="_"+ids[key]["width"]
        parts.setdefault(group,[]).append(row)
    assert set(latest)==set(ids)
    assert all(ids[k]["last"]==s for k,s in latest.items())
    assert len(curve)==sum(map(len,parts.values()))
    for group,rows in sorted(parts.items()):
        filename="books_"+group+".csv"
        report.output(filename,rows)
        entries.append(dict(file=filename,sources=len(set(x["run"] for x in rows)),
                            measurement_rows=len(rows)))
    if entries:
        report.output("books_curve_index.csv",entries)


def emit():
    floor()
    visits=[]
    tasks=[]
    answers=[]
    fits=[]
    curve=[]
    common=[]
    runs=set()
    for base in sorted(report.DATA.glob("v2workspace*")):
        for path in sorted(base.glob("*.json")):
            run=path.stem
            if not re.fullmatch(r"(?:railproof|railsmoke|railpilot|wireproof|(?:proof|formpre|learnpre|answerpre|pinpre|mutepre|switchpre|practisepre|padpre|pledgepre|echochargepre|chapterpre|anchorpre|affixpre|misfoldpre|bookmarkpre|rivetpre|drainpre|bindpre|poolpre|weavepre|weavebindpre|facingpre|repeatpadpre|weaverivetpre|weavedrainpre|castpre|castoffpre|balladpre|stanzapre|cadenzapre|solopre|duetpre|choruspre|marathonpre|speechpre|consortpre|pagebasepre|scrapbookpre|minglepre|stockpre|crossbarpre|parallelpre|cordpre|cutlinepre|dispatchpre|dispatchlinkpre|anvilpre|wickpre|rivalpre|glowpre|hazepre|glintpre|skiffpre|hullpre|moorpre|siltpre|reedpre|slatepre|quartzpre|rebindpre|binderypre|fleckpre|spinepre)(?:base|wide|large)|equal(?:rail|wide|gru|res)[123]|(?:study|brief|vocal|wire|zero|draft|prose|form|cold|learn|answer|pin|mute|switch|practise|pad|pledge|echocharge|chapter|anchor|affix|misfold|bookmark|rivet|drain|bind|pool|weave|weavebind|facing|repeatpad|weaverivet|weavedrain|cast|castoff|ballad|stanza|cadenza|solo|duet|chorus|marathon|speech|consort|pagebase|scrapbook|mingle|stock|crossbar|parallel|cord|cutline|dispatch|dispatchlink|anvil|wick|rival|glow|haze|glint|skiff|hull|moor|silt|reed|slate|quartz|rebind|bindery|fleck|spine)(?:base|wide|res|large)[123])",run):
                continue
            assert run not in runs
            runs.add(run)
            model=report.read(path.relative_to(report.DATA))
            item,samples=inspect(model,run)
            fits.append(item)
            curve.extend(samples)
            tag=model["progress"][-1]
            if "common" in tag:
                common.append(scores_for_slice(run,item["last"],tag["common"]))
            elif model["plan"]["config"].get("prose"):
                raise ValueError("missing common validation")
            else:
                common.append(samples[-1])
            test=path.with_name(run+"_exam.json")
            if test.exists():
                scores,results,text=assess(run,report.read(test.relative_to(report.DATA)),item)
                visits.append(scores)
                tasks.extend(results)
                answers.extend(text)
    assert len({v["case_hash"] for v in visits})<=1
    shards(fits,curve)
    for name,rows in [("training",fits),("common",common),("scores",visits),
                      ("tasks",tasks),("speech",answers)]:
        if rows:
            report.output("books_"+name+".csv",rows)
    print("verified",len(fits),"traces",len(visits),"exams")


if __name__=="__main__":
    emit()

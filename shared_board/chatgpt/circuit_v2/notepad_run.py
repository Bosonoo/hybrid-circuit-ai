"""NOTEPAD. Isolated physical history, paired files and fresh-process continuation."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_desk import (STYLES,ARMS,VIEWS,SIZE,PARTS,scene,perform,assisted,trace,replay_scene,
           Reading,travel,MOTION,QUIET,EDITOR,LIMIT,THRESHOLD,fingerprint,checkpoint,
           restore_state,replay)
from notepad_train import (MODELS,use,directory,digest,save,sig,verified,SEAL,read,proof_case,required)
from book_train import atomic,store


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in (
            "notepad_desk","notepad_run","bookplate_run","ribbon_screen","galley_run")}


def params(cfg,course,fit):
    return dict(lesson=course,arm=cfg["arm"],seed=cfg["seed"],parent=sig(cfg),
            trained=sig(fit),motion=MOTION,quiet=QUIET,editor=EDITOR,contacts=LIMIT,
            seal=SEAL,threshold=THRESHOLD,code=source(),styles=list(STYLES),views=list(VIEWS))


def settings(root,arm,seed,course):
    folder=directory(root,arm,seed)
    actor,bank,prior,agreement=use(root,arm,seed,course)
    out=folder/course/"desk"
    out.mkdir(exist_ok=True)
    values=params(prior,course,agreement)
    save(out/"settings.json",values)
    return out,actor,bank,values


def put_answers(file,data):
    # Raw strings must remain under the private data root.
    b=json.dumps(data,sort_keys=True,allow_nan=False).encode("ascii")
    if not file.exists():
        atomic(file,lambda p:p.write_bytes(b))
    assert b==file.read_bytes()
    return digest(file)


def guide(root,arm,seed,course):
    folder,actor,bank,cfg=settings(root,arm,seed,course)
    tests,_,_=verified()
    for stage in STYLES:
        out=folder/stage
        out.mkdir(exist_ok=True)
        stats=out/"assisted.json"
        result=out/"teacher.private"
        if stats.exists():
            old=read(stats)
            assert old["record"]==digest(result) and old["setup"]==sig(cfg)
            continue
        t=time.monotonic()
        cases=tests[stage]
        answers=[]
        for i,row in enumerate(cases):
            both=dict(row,other=cases[i^1]["origin"])
            answers.append(assisted(actor,bank,both))
        proof=put_answers(result,answers)
        store(stats,dict(setup=sig(cfg),stage=stage,record=proof,count=len(answers),
                         elapsed=time.monotonic()-t))
        print(arm,seed,course,stage,"assisted",len(answers),round(time.monotonic()-t,1),flush=True)


def rows(tag,case,part,carry,doc,bank,owner):
    if part=="plain":
        # The unrelated control ends at the first application launch.
        # No reply length, speaking or typing score is assigned to it.
        world=Reading(bank,scene(case,part),case[part],doc)
        obs,commands,prior,entry=travel(world,owner,None)
        assert carry is None
        test=dict(**obs,typed=world.typed,applied=world.applied,misses=world.missed,
             submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
             early=world.early,double=world.double,down=int(world.down),ticks=len(commands),
             presses=world.attempts,total_raw=int((commands[:,2]>=.65).sum()),
             ink=0,complete=int(entry is not None),review=fingerprint(prior),
             end=obs["exit_screen"],moved=trace(commands),
             output=sha256(b"").hexdigest(),delivery={})
        return None,doc,"",commands,test
    return perform(owner,bank,case,part,carry,doc)


def segment(steps,actor,bank,case,tag,part,at,paper):
    start=None if at is None else at[1]
    end,doc,message,motion,row=rows(tag,case,part,at,paper,bank,actor)
    cursor,logged=replay_scene(bank,case,part,start,paper,motion,row,message)
    assert logged==doc and (end is None or end[1]==cursor)
    assert tag not in steps
    steps[tag]=(row,motion,message)
    return end,doc


def pack_record(records):
    return {k:v[0] for k,v in records.items()}


def connected(actor,bank,case,steps,check,home,away):
    # The only stored word the policy can see is in the rendered file. The
    # same restored hand, language and cursor state precedes all four branches.
    if check is None:
        return
    before=fingerprint(check[0])
    segment(steps,actor,bank,case,"check","check",replay(check),home)
    for step,content in zip(VIEWS,(home,away,""),strict=True):
        after,doc=segment(steps,actor,bank,case,step,"read",replay(check),content)
        if after is not None:
            segment(steps,actor,bank,case,step+"_last","last",after,doc)
        assert fingerprint(check[0])==before


def files(folder,n):
    p=folder/("set%02d"%n)
    return p.with_suffix(".json"),p.with_suffix(".private"),p.with_suffix(".npz")


def episode(out,cfg,stage,case_pair,n,actor,bank):
    meta,letters,waves=files(out,n)
    if meta.exists():
        old=read(meta)
        assert old["settings"]==sig(cfg) and old["text"]==digest(letters)
        assert old["actions"]==digest(waves) and old["stage"]==stage
        return digest(meta)
    start=time.monotonic()
    stored=[]
    text={}
    batches={}
    allrows=[{},{}]
    prefixes=[]
    for side,case in enumerate(case_pair):
        steps=allrows[side]
        assert case["index"]==n*2+side
        pen=None
        paper=""
        for role in ("quiet","plain"):
            segment(steps,actor,bank,case,role,role,None,"")
        for role in ("intro","write","edit"):
            pen,paper=segment(steps,actor,bank,case,role,role,pen,paper)
            if pen is None:
                break
        snap=out/("state%02d.pt"%case["index"])
        if pen is None:
            stored.append(None)
        else:
            stored.append(checkpoint(snap,pen))
        prefixes.append((pen,paper))
    for side,case in enumerate(case_pair):
        steps=allrows[side]
        pen,paper=prefixes[side]
        connected(actor,bank,case,steps,pen,paper,prefixes[side^1][1])
        for label,(_,actions,actual) in steps.items():
            marker=str(side)+label
            batches[marker]=actions
            text[marker]=actual
    records=[pack_record(x) for x in allrows]
    words=put_answers(letters,text)
    if not waves.exists():
        def write(file):
            with file.open("xb") as f:
                np.savez_compressed(f,**batches)
        atomic(waves,write)
    with np.load(waves,allow_pickle=False) as a:
        assert set(a.files)==set(batches)
        for k,v in batches.items():
            assert np.array_equal(a[k],v)
    seconds=time.monotonic()-start
    store(meta,dict(settings=sig(cfg),stage=stage,pair=n,steps=records,states=stored,
          text=words,actions=digest(waves),seconds=seconds))
    print(cfg["arm"],cfg["seed"],cfg["lesson"],stage,n,"branches",len(text),
          "ticks",sum(map(len,batches.values())),round(seconds,1),flush=True)
    return digest(meta)


def perform_all(root,arm,seed,course):
    folder,actor,bank,cfg=settings(root,arm,seed,course)
    tests,_,_=verified()
    panels={}
    for stage in STYLES:
        assert read(folder/stage/"assisted.json")["setup"]==sig(cfg)
        for i in range(SIZE//2):
            key=stage+str(i)
            cases=tests[stage][i*2:i*2+2]
            panels[key]=episode(folder/stage,cfg,stage,cases,i,actor,bank)
    save(folder/"result.json",dict(configuration=sig(cfg),panels=panels))


def recovered_files(record,side,text):
    doc=""
    for stage in ("intro","write","edit"):
        r=record.get(stage)
        if r and r["opened"]==0 and r["submitted"]:
            doc=text[str(side)+stage]
    return doc


def verify_all(root,arm,seed,course):
    """New process. The continuation receives only numbers, current pixels
    and the simulated document. No saved question or answer is replayed."""
    folder,actor,bank,cfg=settings(root,arm,seed,course)
    tests,_,_=verified()
    report=read(folder/"result.json")
    assert report["configuration"]==sig(cfg) and len(report["panels"])==SIZE
    receipt={}
    for stage in STYLES:
        for i in range(SIZE//2):
            path,papers,_=files(folder/stage,i)
            assert digest(path)==report["panels"][stage+str(i)]
            stored=read(path)
            assert stored["text"]==digest(papers)
            text=read(papers)
            for side,row in enumerate(stored["steps"]):
                if not stored["states"][side]:
                    continue
                j=2*i+side
                # Regenerate the entire direct Chat branch. There is no way
                # for the actor to consume the examiner's earlier reply.
                q=folder/stage/("state%02d.pt"%j)
                assert digest(q)==stored["states"][side]
                prior=restore_state(q)
                assert fingerprint(prior[0])==row["edit"]["review"]
                document=recovered_files(row,side,text)
                new={}
                segment(new,actor,bank,tests[stage][j],"check","check",prior,document)
                result,wave,reply=new["check"]
                assert result==row["check"] and reply==text[str(side)+"check"]
                receipt[stage+str(j)]=dict(restored=digest(q),ticks=len(wave),score=sig(result),
                       trace=trace(wave),start=result["before"],end=result["review"])
        print(arm,seed,course,stage,"replayed",len(receipt),flush=True)
    save(folder/"restart.json",dict(exam=digest(folder/"result.json"),verified=receipt))


MODES=dict(assist=guide,live=perform_all,verify=verify_all)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=MODELS)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("course",choices=ARMS)
    parser.add_argument("mode",choices=MODES)
    v=parser.parse_args()
    with torch.inference_mode():
        MODES[v.mode](v.root,v.arm,v.seed,v.course)

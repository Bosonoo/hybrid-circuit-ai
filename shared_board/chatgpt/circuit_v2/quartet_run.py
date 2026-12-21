"""QUARTET. Full crossed interventions on a frozen writer at a single boundary."""
from pathlib import Path
import sys
import torch
import argparse
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidetrack_run as prev
from sidetrack_run import (actors,restore,parent,read,save,material,MODELS,sense,
      opening,visible,scene,bits,proof,sig,digest,decide,ENDS,GAP,same)
from quartet_measure import splice,grade,summarize,EVENTS,FACTORS,RECHECK,COUNT
from ownvoice_run import replay,roll


def folder(h,a,i):
    return h/("v2quartet"+a+str(i))


def settings(h,a,i,data):
    source=prev.folder(h,a,i)
    assert read(source/"settings.json")==prev.settings(h,a,i,data)
    trial=source/"new"/"choices.json"
    assert digest(trial)==read(source/"result.json")["new"]
    assert digest(source/"result.json")==read(source/"restart.json")["sha"]
    return dict(arm=a,seed=i,config=sig(data),earlier=digest(trial),
            earlier_replay=digest(source/"restart.json"),n=COUNT,
            choices=sig([EVENTS,FACTORS,RECHECK]),engine=str(torch.__version__),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in
              ("quartet_run","quartet_measure","sidetrack_run","earmark_cell",
               "parchment_cell","surpriser_cell","notepad_cell","ownvoice_run")})


def actor(w,jury,question,rng,state):
    menu,after=w.net.scan(question,state,False)
    sensed=sense(w.net,menu,after)
    chosen,scale=jury(sensed)
    # No resource from the opening page is available here.
    nxt,x,final=roll(w,replay(after),rng.clone())
    evidence=dict(menu=menu.tolist(),route=decide(menu.tolist()),text=sig(x["text"]),
         ended=int(x["stopped"]),length=len(x["ids"]),first=x["first"],
         state=bits(after),future=bits(nxt),random=proof(final))
    return evidence,x["text"],dict(chosen=decide(chosen[0].tolist()),scale=float(scale[0]),
                      lights=chosen[0].tolist(),stimulus=bits(state))


def expect(row,earlier,routes,event):
    m=row["mask"]
    if m not in (0,8,15):
        return
    ev="now" if m==15 else event
    variant="carry" if m==8 else "original"
    rec=earlier["events"][ev]["bodies"][variant]["forecast"]
    assert row["evidence"]=={k:v for k,v in rec.items() if k!="exact"}
    if not (m==15 and event=="change"):
        assert row["grade"]["exact"]==rec["exact"]
    decision=routes[ev]["choices"][variant]["signal"]
    assert row["lights"]==decision["menu"] and row["chosen"]==decision["route"]
    assert row["scale"]==decision["logit"]


def examine(w,jury,atlas,r,i,j,old,routes):
    opened,_,before,_,rng=opening(w,atlas,r,i,j+prev.COUNT,"fresh")
    assert opened==old["opened"] and before[-1][3].item()>0
    question=visible(w.desk,atlas,scene(r,"check"),r["check"],False)
    # Same exact pre-question states may occur more than once. A digest hit
    # is checked tensor for tensor. Each non-identical copy draws from rng.
    cache={}
    out={}
    for mode in EVENTS:
        msg=GAP if mode=="pause" else r[mode]
        light=visible(w.desk,atlas,scene(r,"edit"),msg,False)
        menu,after=w.net.scan(light,before,False)
        assert bits(after)==old["events"][mode]["prior"]
        assert after[-1][3].item()==0
        probe=sense(w.net,menu,after)
        turn=jury(probe)[0][0].tolist()
        route=decide(turn)
        assert turn==routes[mode]["pause"]["signal"]["menu"]
        rows=[]
        for mask in range(16):
            blended=splice(before,after,mask)
            key=bits(blended)
            if key not in cache:
                cache[key]=blended,actor(w,jury,question,rng,blended)
            past,(data,text,query)=cache[key]
            assert same(past,blended)
            result=grade(text,data["ended"],r["hero"],r["changed"],ENDS,
                        opened["item"],r["second"],mode,opened["accepted"])
            row=dict(mask=mask,evidence=data,**query,grade=result)
            expect(row,old,routes,mode)
            rows.append(row)
        out[mode]=dict(route=route,after=bits(after),rows=rows)
    return dict(start=bits(before),accepted=opened["accepted"],message=sig(r),
                draw=proof(rng),events=out)


@torch.inference_mode()
def run(h,a,i,restart=False):
    panels,data=material(h)
    cfg=settings(h,a,i,data)
    where=folder(h,a,i)
    if not restart:
        where.mkdir(exist_ok=True)
        save(where/"settings.json",cfg)
    assert read(where/"settings.json")==cfg
    src=prev.folder(h,a,i)/"new"
    data=read(src/"choices.json")
    base=parent(h,a,i)
    judge=restore(base,"signal",read(base/"settings.json"))
    versions,atlas,_=actors(h,a,i)
    w=versions["linked"]
    all_rows=[]
    receipts=[]
    for j,r in enumerate(panels["new"][:COUNT]):
        path=where/("case%02d.json"%j)
        old=src/path.name
        assert digest(old)==data["hashes"][j]
        meta=read(old)
        assert meta["case"]==sig(r) and meta["index"]==prev.COUNT+j
        def trial():
            return examine(w,judge,atlas,r,i,j,meta["record"],data["outputs"][j])
        if not restart and not path.exists():
            start=time.monotonic()
            obs=trial()
            save(path,dict(setup=sig(cfg),source=digest(old),seconds=time.monotonic()-start,record=obs))
        unit=read(path)
        assert unit["source"]==digest(old) and unit["setup"]==sig(cfg)
        if restart and j in RECHECK:
            assert unit["record"]==trial()
        all_rows.append(unit["record"])
        receipts.append(digest(path))
        if not j or j%4==3:
            print(a,i,j+1,"checked" if restart else "complete",flush=True)
    results=summarize(all_rows)
    final=dict(settings=sig(cfg),hashes=receipts,aggregates=sig(results),rows=results["verdict"])
    if not restart:
        save(where/"result.json",final)
    assert read(where/"result.json")==final
    if restart:
        save(where/"restart.json",dict(n=len(RECHECK),proof=digest(where/"result.json")))
    print([(v["mask"],v["aside"],v["changed"],v["veto"]) for v in results["verdict"]])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))

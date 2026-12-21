"""Screen proposals under the same questions and protected random streams."""
import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from surprise_run import (trial,first,free,digest,save,read,sig,THRESHOLD,TEMPERATURE,LOCK as ORIGINAL,
                           VARIANTS,DECODERS,streams,MODELS)
from surprise_cases import cases,SIZE,RESERVE
from surpriser_cases import PANELS
from surpriser_fit import folder,settings,models,proof,atomic,LOCK
from daybook_cell import sample
from notepad_desk import replay

CHECK=("parent","held","reset","ablated")
SAVE_AT=7


def identity(h,a,i):
    p=folder(h,a,i)
    assert read(p/"settings.json")==settings(h,a,i)
    return dict(arm=a,seed=i,weights=digest(p/"result.json"),parent=digest(p/"settings.json"),
        earlier=digest(h/("v2surprise"+a+str(i))/"paper"/"result.json"),
        lock=LOCK,opening=ORIGINAL,proposal=THRESHOLD,temperature=TEMPERATURE,
        run=SAVE_AT,cases=SIZE+RESERVE,torch=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in (
               "surpriser_run","surprise_run","surprise_cases","surpriser_fit","surpriser_cell",
               "notepad_desk","daybook_cell","bookplate_run","afterimage_cell")})


def paused(net,port,memory,token,random,n,begin=0):
    tape=[]
    for _ in range(begin,n):
        val,memory=net(torch.tensor([[token]]),memory)
        token,random=sample(val[0,0],random,port.mask)
        tape.append((token,proof(val),proof(random),sig([[proof(v) for v in row] for row in memory])))
        if token==3:
            break
    return tape,memory,token,random


def cut(dest,actor,atlas,r,i,j,check=False):
    # The stored state includes the actual preceding output, not a
    # preferred prefix. Interrupted at the same step for every history.
    pt=dest/("cut%02d.pt"%j)
    meta=pt.with_suffix(".json")
    if check:
        entry=read(meta)
        assert digest(pt)==entry["state"]
        x=torch.load(pt,map_location="cpu",weights_only=True)
        assert x["j"]==j and x["condition"]==sig(r)
        if not x["done"]:
            future,*_=paused(actor.net,actor.port,x["memory"],x["token"],x["random"],12,SAVE_AT)
            assert sig(future)==entry["next"] and len(future)==entry["additional"]
        else:
            assert entry["next"]==sig([]) and entry["additional"]==0
        return entry["additional"]
    obs,_=first(actor,atlas,r,r["open"])
    assert obs.first>=0
    state=obs.page.language
    rng=torch.Generator().manual_seed(streams(i,j)[0]).get_state()
    head,m,k,t=paused(actor.net,actor.port,state,2,rng,SAVE_AT)
    if not pt.exists():
        item=dict(memory=m,token=k,random=t,done=k==3,condition=sig(r),j=j)
        atomic(pt,lambda f:torch.save(item,f))
    tail=[] if k==3 else paused(actor.net,actor.port,m,k,t,12,SAVE_AT)[0]
    replayed=paused(actor.net,actor.port,state,2,rng,12)[0]
    assert replayed==head+tail
    chars=[]
    for token,*_ in replayed:
        if token!=3:
            chars.extend("\n" if a==97 else chr(int(a)+32) for a in actor.port.output[token])
    response=read(dest/"held"/("case%02d.private"%j))
    assert "".join(chars)==response["open_sample0"]
    save(meta,dict(case=j,receipt=sig(head),prefix=len(head),next=sig(tail),
               additional=len(tail),state=digest(pt)))


def view(dest,actor,atlas,r,i,j,key,who):
    p=dest/who
    p.mkdir(exist_ok=True)
    q=p/("case%02d.json"%j)
    private=q.with_suffix(".private")
    if not q.is_file():
        row,text=trial(actor,atlas,r,i,j)
        save(private,text)
        save(q,dict(setup=key,model=who,outputs=digest(private),**row))
    record=read(q)
    assert record["setup"]==key and record["j"]==j and record["case"]==sig(r)
    assert record["model"]==who and digest(private)==record["outputs"]
    return record["visits"],digest(q)


@torch.no_grad()
def run(h,a,i,revive=False):
    cfg=identity(h,a,i)
    p=folder(h,a,i)/"proposals"
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    rows,code=cases(h)
    assert sig(code)==ORIGINAL
    actors,atlas,_=models(h,a,i)
    assert set(actors)==set(CHECK)
    key=sig(cfg)
    refs={}
    checks=0
    for j,r in enumerate(rows):
        if revive:
            checks+=cut(p,actors["held"],atlas,r,i,j,True)
            continue
        output={}
        for who in CHECK:
            values,d=view(p,actors[who],atlas,r,i,j,key,who)
            refs[who+str(j)]=d
            if j<SIZE and who=="parent":
                original=h/("v2surprise"+a+str(i))/"paper"/("case%02d.json"%j)
                assert read(original)["visits"]==values
            output[who]=values
        for k in VARIANTS:
            assert len({str(output[x][k]["menu"]) for x in CHECK[1:]})==1
            assert len({output[x][k]["image"] for x in CHECK})==1
            if k!="cancel" and output["held"][k]["initial"]>=0:
                assert output["held"][k]["first_scores"]==output["ablated"][k]["first_scores"]
        cut(p,actors["held"],atlas,r,i,j)
        refs["restore"+str(j)]=digest(p/("cut%02d.json"%j))
        if j%4==3:
            print(a,i,j+1,flush=True)
    if revive:
        assert checks>0 and read(p/"result.json")["setup"]==key
        save(p/"restart.json",dict(setup=key,proof=digest(p/"result.json"),tests=len(rows),
                contacts=checks))
        print(a,i,"resume",checks,flush=True)
    else:
        save(p/"result.json",dict(setup=key,files=refs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    run(args.root,args.arm,args.seed,args.verify)

"""POLARITYR. Paired exposure and one revised practice distribution."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import polarity_fit as base
from polarity_fit import (fit,screen,save,read,config as previous,digest,signature,VERSIONS,
                          setup,checksum,STEPS,BATCH,COUNT,summary,encode,check_load,start)
from polarityr_cases import design
from polarity_cell import Polarity

LOCK="d15bfaf66f96e74494444767b29a71a610af989602d7c9ab699257e190cec4c2"


def folder(h,i):
    return h/("v2polarityrfit"+str(i))


def config(h,i,seal):
    assert signature(seal)==LOCK
    old=base.folder(h,i)
    assert read(old/"restart.json")==dict(result=digest(old/"result.json"),versions=list(VERSIONS))
    cfg=previous(i,base.design(h)[-1])
    assert cfg==read(old/"settings.json")
    src=dict(cfg["code"])
    for k in ("polarityr_fit","polarityr_cases"):
        src[k]=digest(Path(__file__).with_name(k+".py"))
    return dict(cfg,locked=LOCK,parent=digest(old/"result.json"),code=src,replaced=768)


def restore(h,i,k,cfg):
    p=folder(h,i)
    assert cfg==read(p/"settings.json")
    t=read(p/(k+".json"))
    assert t["setup"]==signature(cfg) and t["version"]==k and t["replay"]
    ck=check_load(p/(k+"1280.pt"),t["checkpoint"],cfg,k,STEPS)
    m,_=start(cfg,k)
    m.load_state_dict(ck["weights"])
    assert checksum(m)==t["weights"]
    return m.eval().requires_grad_(False)


def differences(before,now):
    rows=[]
    for k in VERSIONS:
        for record in now[k]["panels"]:
            mode=record["panel"]
            left=[v for v in before[k]["pairs"] if v["panel"]==mode]
            right=[v for v in now[k]["pairs"] if v["panel"]==mode]
            assert [v["j"] for v in left]==[v["j"] for v in right]==list(range(record["n"]))
            a=sum(x["both"] for x in left)
            b=sum(x["both"] for x in right)
            repairs=sum(y["both"]*(1-x["both"]) for x,y in zip(left,right,strict=True))
            losses=sum(x["both"]*(1-y["both"]) for x,y in zip(left,right,strict=True))
            assert a+repairs-losses==b
            rows.append(dict(version=k,panel=mode,original=a,revised=b,n=len(left),
                       old_ranked=sum(x["positive"]>x["negative"] for x in left),
                       ranked=sum(x["positive"]>x["negative"] for x in right),
                       fixed=repairs,lost=losses,net=b-a))
    return rows


def decision(prior,current):
    changed=differences(prior,current)
    results=summary(current)
    idx={(x["version"],x["panel"]):x for x in changed}
    for y in results:
        k=y["version"]
        loss=max(idx[k,m]["lost"] for m in ("source","edits"))
        new=(idx[k,"edits_equal"]["fixed"])
        floor=min(idx[k,n]["revised"] for n in ("extra_first","extra_last"))
        gap=min(idx[k,n]["revised"]-idx[v,n]["revised"]
                     for n in ("extra_first","extra_last") for v in ("sorted","shuffled"))
        y.update(max_lost=loss,recovery=new,lowest=floor,extra_lead=gap,
             promote=int(y["passed"] and loss<=4 and new>=40 and floor>=103 and gap>=26))
    return changed,results


def ancestor(h,i,items,data,seen=None):
    p=base.folder(h,i)
    meta=read(p/"settings.json")
    if seen is None:
        seen=read(p/"result.json")["results"]
    baseline={}
    for k in VERSIONS:
        m=base.restore(h,i,k,meta)
        block=screen(m,items,data)
        for table in ("panels","pairs","phrases","verbs"):
            old=seen[k][table]
            rows=block[table][:len(old)]
            for x,y in zip(old,rows,strict=True):
                assert x.keys()==y.keys()
                for col,v in x.items():
                    if type(v)==float:
                        assert abs(v-y[col])<.0001
                    else:
                        assert v==y[col]
        baseline[k]=block
    return baseline


def execute(h,i,items,data,verify=False):
    cfg=config(h,i,items[-1])
    p=folder(h,i)
    if not verify:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    fixed=ancestor(h,i,items,data)
    if not verify:
        save(p/"prior.json",fixed)
    assert read(p/"prior.json")==fixed
    results={}
    links={}
    for k in VERSIONS:
        if not verify and not (p/(k+".json")).exists():
            fit(cfg,p,k,items[int(k=="shuffled")],data[1],data[2])
        field=restore(h,i,k,cfg)
        results[k]=screen(field,items,data)
        links[k]=digest(p/(k+".json"))
        print(i,k,[s["both"] for s in results[k]["panels"]],flush=True)
    changes,verdict=decision(fixed,results)
    record=dict(setup=digest(p/"settings.json"),parent=digest(p/"prior.json"),
                results=results,links=links,verdict=verdict,changes=changes)
    if not verify:
        save(p/"result.json",record)
    assert read(p/"result.json")==record
    if verify:
        save(p/"restart.json",dict(result=digest(p/"result.json"),versions=list(VERSIONS)))
    print(i,"verified" if verify else "fitted",verdict[0],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,nargs="+",choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    inputs=design(args.h)
    data=encode(args.h,inputs)
    print(len(data[0]),data[2].shape,flush=True)
    for i in args.i:
        execute(args.h,i,inputs,data,args.verify)

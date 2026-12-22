"""CLOSEREAD. Change only the extent of the displayed ink, having fixed the admission choice."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import closeread_cases as task
import bookend_run as desk
import verso_run as old
from verso_run import read,digest,signature,store,PARENTS,source,N

COURSE="open"
CODE=tuple(dict.fromkeys(("closeread_cases","closeread_run",*desk.CODE)))


def folder(h,a,i):
    return h/("v2closeread"+a+str(i))


def settings(h,a,i,get=read):
    p=old.folder(h,a,i,COURSE)
    q=desk.folder(h,a,i)
    assert get(p/"settings.json")==old.config(h,a,i,COURSE,get)
    assert get(p/"restart.json")["source"]==digest(p/"result.json")
    assert get(q/"restart.json")["file"]==digest(q/"result.json")
    return dict(actor=a,seed=i,writer=digest(p/"restart.json"),desk=digest(q/"restart.json"),
             protocol=task.lock(),engine=str(torch.__version__),
             code={key:digest(Path(__file__).with_name(key+".py")) for key in CODE})


class Screen:
    def __init__(self,light,tiles,pages,d):
        self.light=light
        self.tiles=tiles
        self.pages=[task.panel(pages[d][j],pages[1-d][j],j) for j in range(N)]
        self.seen={}
        self.proof={}

    def read(self,which,j):
        if (which,j) not in self.seen:
            text=self.pages[j][which]
            material=source.base.library.observation(self.light,self.tiles,j,text)
            valid=int(material is not None)
            if not valid:
                material=np.empty(0,dtype=np.int16)
            self.seen[which,j]=material
            self.proof[which,j]=dict(exact=int(valid and material.tolist()==[ord(v)-32 for v in text]),
                    valid=valid,image=signature(text),signal=signature(material.tolist()),length=len(text))
        return self.seen[which,j]


def recorded(h,a,i,v,d,get=read):
    loc=v+str(d)
    trace=old.folder(h,a,i,COURSE)/(loc+".json")
    assert get(trace)["proof"]==digest(trace.with_suffix(".private"))
    base=read(trace.with_suffix(".private"))["real"]
    p=desk.folder(h,a,i)
    controls={}
    for j in range(N):
        f=p/(desk.token(v,d,j)+".json")
        rec=get(f)
        assert rec==desk.replay_existing(f,get(p/"settings.json"))
        raw=read(f.with_suffix(".private"))
        for mode in ("own","blank","other","deny"):
            controls[j,mode]=dict(text=raw[mode]["text"],intent=rec["controls"][mode]["grade"]["intent"])
    return base,controls


def cards(h,a,i,v,d,writer,light,tiles,restart):
    original,controls=recorded(h,a,i,v,d)
    block,z,docs,pages,_=old.sources(h,a,i,COURSE,v,d)
    identity=old.src.key(z)
    display=Screen(light,tiles,pages,d)
    flags={}
    output={}
    for role in ("name",) if restart else task.ROLES:
        x,stage=writer.proposed(z[1],[task.prompts(v)[role]]*N)
        assert [signature(y.tolist()) for y in x]==[q["proposal"] for q in block[role]["contacts"]]
        flags[role]=[bool(q["access"]) for q in block[role]["contacts"]]
        def see(mode):
            votes=old.observed(writer,stage,role,[True]*N,display,mode)
            assert identity==old.src.key(z)
            return votes
        output[role]={mode:see(mode) for mode in (("own","eight") if restart else task.paths(role))}
    if restart:
        return output
    for t in ("own","blank","other"):
        for j in range(N):
            u=block["name"]["read"][t][j]
            got=display.proof[t,j]
            assert (u["image"],u["symbols"])==(got["image"],got["signal"])
    measured=task.grades(v,d,docs,output,original,controls,flags,display.proof)
    before=original["name"]["direct"]
    denial=sum(controls[j,"deny"]["text"]==before[j]["text"] for j in range(N))
    return dict(answers=output,look=flags),measured,denial


def finish(cfg,items):
    totals=task.aggregate([z for group in items for z in group["rows"]])
    return dict(setup=signature(cfg),counts=totals,source=signature(items),
                denial=sum(group["denial"] for group in items))


def proof(p,t):
    return dict(result=digest(p/"result.json"),source=t["source"],rows=96)


@torch.inference_mode()
def run(h,a,i,restart):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    s=settings(h,a,i)
    if not restart and not (p/"settings.json").exists():
        store(p/"settings.json",s)
    assert read(p/"settings.json")==s
    world=old.models(h,a,i,COURSE)["real"]
    inputs=[]
    for v in task.SPLIT:
        for d in (0,1):
            path=p/(v+str(d)+".json")
            raw=path.with_suffix(".private")
            if restart or not path.exists():
                start=time.monotonic()
                data=cards(h,a,i,v,d,*world,restart)
                if restart:
                    prior=read(raw)["answers"]["name"]
                    assert data["name"]=={k:prior[k] for k in ("own","eight")}
                else:
                    answers,measure,denial=data
                    if not raw.exists():
                        source.private(raw,answers)
                    assert read(raw)==answers
                    store(path,dict(panel=v,draw=d,rows=measure,denial=denial,proof=digest(raw)))
                print(a,i,v,d,restart,round(time.monotonic()-start,2),flush=True)
            group=read(path)
            assert group["proof"]==digest(raw)
            inputs.append(group)
    t=finish(s,inputs)
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",t)
    assert t==read(p/"result.json")
    if restart:
        if not (p/"restart.json").exists():
            store(p/"restart.json",proof(p,t))
        assert read(p/"restart.json")==proof(p,t)
    print("restarted",restart,"denied matches",t["denial"])
    print([(x["window"],x["correct"],x["elected"],x["gain"],x["harm"],x["restore"])
        for x in t["counts"] if x["role"]=="name"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))

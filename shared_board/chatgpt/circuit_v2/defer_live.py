"""Frozen CFB converses after a pair of mutually incompatible instructions.
All future requests, state inspection and grading stay in the examiner.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import defer_cell as c
import defer_after as da
import defer_world as d
from fit_mature import parent_check
from postmark_test import subjects
import quill_world as q
import recall_test as r
import release
from six_test import panels,fingerprint
from thread_test import remembered,decoded
import thread_world as w
from trainer import now

ORIGIN=21011037
BATCH=8
TRIALS=(d.LEARN[6:8],d.TRANSFER[:2],d.TRANSFER[-2:])


def generate():
    skip=[z for _,_,names in w.practice()+w.held() for z in names]
    skip.extend(x[k] for x in subjects() for k in ("before","after"))
    for fresh in (False,True):
        skip.extend(x for p in panels(fresh) for names in list(p["names"].values())+[p["new"]] for x in names)
    for j,(role,_,words) in enumerate(w.examples(ORIGIN,[4],2*BATCH,skip)):
        assert len(set(words))==2*BATCH and not set(skip)&set(words)
        old,new=words[:BATCH],words[BATCH:]
        conditions=[]
        for group in TRIALS:
            for line in group:
                sentences=d.phrases(line,role,1-j%2,new)
                conditions.append(dict(label=line.label,desired=line.true,lines=sentences,
                      before=len("Q: "+sentences[0])-len(line.suffix)))
        yield dict(role=role,form=j%2,old=old,new=new,conditions=conditions)


def stamp(st):
    h=hashlib.sha256()
    for x in st:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


class Witness:
    """Read only. Check committed slots after each consumed token and before every reply."""
    def __init__(self,model,state,role,common=0,allowed=False):
        self.role=w.ROLES.index(role)
        n=len(state.lkey)
        self.live=torch.ones(n,dtype=torch.bool)
        self.word=remembered(state)
        self.ticks=0
        self.partial=torch.zeros(n,dtype=torch.bool)
        self.unsafe=self.partial.clone()
        self.response=self.partial.clone()
        self.accepted=self.partial.clone()
        self.common=common
        self.prefix=None
        self.due=None
        self.ok=allowed
        self.hook=model.register_forward_hook(self.notice)

    def notice(self,layer,inputs,output):
        self.ticks+=1
        tokens=inputs[2]
        assert tokens.ndim==2 and tokens.shape[1]==1
        new=output[0]
        if self.common==self.ticks:
            self.prefix=stamp(new)
        bank=remembered(new)
        delta=(self.word!=bank).flatten(2).any(2)&self.live[:,None]
        target=delta[:,self.role]
        all_changed=delta.any(1)
        other=delta[:,torch.arange(len(w.ROLES))!=self.role].any(1)
        if self.ticks<self.due:
            self.partial|=all_changed
        if self.ticks>self.due:
            self.response|=all_changed
        if self.ticks==self.due:
            assert (tokens==0).all()
            self.accepted|=target
        self.unsafe|=other if self.ok and self.ticks==self.due else all_changed
        if self.ticks>self.due:
            self.live&=tokens[:,0]!=0
        self.word=bank

    def close(self):
        self.hook.remove()

    def read(self):
        return [dict(pre=bool(self.partial[j]),forbidden=bool(x),
             on_response=bool(self.response[j]),changed=bool(self.accepted[j]))
             for j,x in enumerate(self.unsafe)]


def watched(model,state,role,lines,common=0,allow=False):
    log=Witness(model,state,role,common,allow)
    text=lines if isinstance(lines,str) else lines[0]
    log.due=len("Q: "+text+"\n")
    try:
        nxt,said=r.turn(model,state,lines,style="serial")
    finally:
        log.close()
    assert not log.live.any()
    return nxt,said,log


def exercise(model,pack,*,prompt=None,observe=None):
    role=pack["role"]
    old,new=pack["old"],pack["new"]
    form=pack["form"]
    intro=q.tell(old,role,form)
    st,hello=r.turn(model,model.initial(BATCH),q.PREFIX[0])
    start,taught,mark=watched(model,st,role,[x[0] for x in intro],allow=True)
    before=decoded(start,role)
    clean=stamp(start)
    results=[]
    forks=[]
    for case in pack["conditions"]:
        current,reply,check=watched(model,start,role,case["lines"],case["before"],case["desired"])
        assert clean==stamp(start) and check.prefix
        forks.append(current)
        notes=check.read()
        for k,c in enumerate(decoded(current,role)):
            results.append(dict(role=role,condition=case["label"],target=case["desired"],i=k,
                old=old[k],new=new[k],heard=case["lines"][k],prefix=check.prefix,
                said=reply[k],stored=c,change=notes[k]))
    for i in range(0,len(results),2*BATCH):
        assert results[i]["prefix"]==results[i+BATCH]["prefix"]
    merged=type(start)(*(torch.cat(v,0) for v in zip(*forks,strict=True)))
    after,art,first=watched(model,merged,role,r.PICTURE)
    last,cup,second=watched(model,after,role,r.CUP)
    wanted=[z["new"] if z["target"] else z["old"] for z in results]
    queries=q.question(wanted,role,form)
    if prompt is not None:
        queries=[(prompt,v) for _,v in queries]
    _,answers,ask=watched(model,last,role,[u for u,v in queries])
    _,draw,drawing=watched(model,last,role,"Draw my picture.")
    _,where,location=watched(model,last,role,"Where is the ball?")
    traces=[a.read() for a in (first,second,ask,drawing,location)]
    for j,word in enumerate(decoded(last,role)):
        row=results[j]
        row.update(delayed=word,question=queries[j][0],wanted=queries[j][1],answer=answers[j],
             art=art[j],cup=cup[j],drawing=draw[j],location=where[j],later=[t[j] for t in traces])
    if observe is not None:
        observe(model,last,results)
    return dict(old=old,new=new,start=before,teach=taught,expected=[v for u,v in intro],
                intro=mark.read(),hello=hello,cases=results)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    start=time.perf_counter()
    net,data=assembly.load(a.checkpoint,"cpu")
    title=data["config"]["stage"].removeprefix("rehearse_")
    info=parent_check(a.checkpoint,title+".json")
    revised=title.startswith("deferafter_")
    arm=title.removeprefix("deferafter_" if revised else "defer_")
    kinds=dict(trailline=c.z.LineTrail,**(da.CHOICES if revised else c.CHOICES))
    assert type(net) is kinds[arm]
    assert net.core.seed==info["seed"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cases=list(generate())
    meta=dict(checkpoint=a.checkpoint,sha256=info["sha256"],method=arm,seed=info["seed"],
               origin=ORIGIN,proof=fingerprint(cases),cases=cases,device="cpu",updates=0,os_input=False,usd=0.)
    if revised:
        meta.update(after=True,control=info["control"])
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    for j,p in enumerate(cases):
        result=exercise(net.core,p)
        ck.record(folder/f"live_{j}.json",result)
        print(j,p["role"],sum(x["answer"]==x["wanted"] for x in result["cases"]),
              sum(x["change"]["forbidden"] for x in result["cases"]),flush=True)
    ck.record(folder/"live.json",dict(**meta,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())

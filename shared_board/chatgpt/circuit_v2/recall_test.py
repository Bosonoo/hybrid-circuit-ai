"""Where does a correctly repeated name go? Diagnostic on the native CFB text port.

No motor state, English parser, target character feedback or external store is
available to an evaluated transition. State surgery is a lab control only.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import assembly
import checkpoint as ck
from checks import retention
from fit_mature import parent_check
from trainer import now
from visit_full import fp
import release


FAMILIAR="Rex Max Sam Ben Mia Leo Ava Zoe Amy Ivy Ada Gus Ned Ted".split()
UNFAMILIAR="Kim Jax Eli Ari Gia Kai Liz Eva Joe Meg Ian Jan Tim Jim".split()
NAMES=FAMILIAR+UNFAMILIAR
N=len(FAMILIAR)
OTHER=[(k+1)%N+(k//N)*N for k in range(2*N)]
QUESTION="What is my dog's name?"
SAME="What is my dog called?"
PICTURE="My picture is a small left square going right."
CUP="The ball is under the left cup."
DRAW="Your picture is a small left square going right: ruld: 666888444222"
CAP=80


def wishes(names):
    return ["Your dog's name is "+x+"." for x in names]


def hear(names,correct=False):
    begin="No, my" if correct else "My"
    return [begin+" dog's name is "+x+"." for x in names]


def reply(name):
    return "Okay, your dog's name is "+name+"."


def encode(lines):
    dw=release.legacy().dw
    return torch.tensor(np.stack([dw.encode("Q: "+line+"\nA: ") for line in lines]),
                        dtype=torch.long)


def select(old,new,take):
    return type(old)(*(torch.where(take[:,None],b,a) for a,b in zip(old,new,strict=True)))


def turn(model,current,questions,style="normal"):
    n=len(current.links)
    lines=[questions]*n if isinstance(questions,str) else questions
    assert len(lines)==n and len(set(map(len,lines)))==1
    ids=encode(lines)
    assert style in ("normal","serial","lock")

    def run(st,x):
        sense=st.v1.new_zeros(*x.shape,160)
        result,out,_=model(sense,st,x,torch.ones_like(x,dtype=torch.bool))
        if style=="lock":
            result=result._replace(links=current.links)
        return result,out[:,-1]
    state=current
    for packet in (ids.split(1,dim=1) if style!="normal" else (ids,)):
        state,scores=run(state,packet)
    active=torch.ones(n,dtype=torch.bool)
    body=[]
    for j in range(CAP+1):
        token=scores.argmax(1) if j<CAP else torch.zeros_like(active,dtype=torch.long)
        token=token*active
        body.append(token)
        new,scores=run(state,token[:,None])
        # Only independent histories that have already reached a newline
        # stop here. Every still-active history consumes its own output.
        state=select(state,new,active)
        active=active & (token!=0)
        if not bool(active.any()):
            break
    dw=release.legacy().dw
    out=[dw.decode(row[:row.index(0)]) for row in torch.stack(body,1).tolist()]
    return state,out


def replace_bank(late,early,index):
    links=late.links.view(-1,4,64,24).clone()
    links[:,index]=early.links.view_as(links)[:,index]
    return late._replace(links=links.flatten(1))


def operations(late,early,zero):
    yield "restore_all",early
    yield "restore_links",late._replace(links=early.links)
    yield "restore_address",late._replace(lkey=early.lkey,lread=early.lread)
    yield "restore_voltages",early._replace(links=late.links,lkey=late.lkey,lread=late.lread)
    yield "restore_memory",late._replace(links=early.links,lkey=early.lkey,lread=early.lread)
    yield "erase_links",late._replace(links=zero.links)
    yield "exchange",late._replace(links=late.links[OTHER])
    for i in range(4):
        yield "bank"+str(i),replace_bank(late,early,i)


def changes(a,b):
    measured=(a.links-b.links).abs().reshape(len(NAMES),4,-1)
    return dict(max=measured.amax(2).tolist(),l2=measured.norm(dim=2).tolist(),
                count=(measured>.01).sum(2).tolist())


def diagnostic(net,folder,base):
    model=net.core
    first=model.initial(len(NAMES))
    hello,greet=turn(model,first,"Hello.")
    early,said=turn(model,hello,hear(NAMES))
    picture,p=turn(model,early,PICTURE)
    late,c=turn(model,picture,CUP)
    left,_=turn(model,early,CUP)
    reverse,_=turn(model,left,PICTURE)
    others=[NAMES[i] for i in OTHER]
    corrected,echo=turn(model,early,hear(others,True))
    recent,_=turn(model,corrected,PICTURE)
    again,_=turn(model,recent,CUP)
    panels=[]
    details=[]
    def emit(label,output,goals,alternative=None):
        for part,beg in (("familiar",0),("unfamiliar",N)):
            rows=[]
            for j in range(beg,beg+N):
                row=dict(part=part,test=label,name=NAMES[j],other=others[j],answer=output[j],
                         goal=goals[j],correct=output[j]==goals[j],
                         alternate=alternative[j] if alternative else None,
                         followed=(output[j]==alternative[j]) if alternative else None)
                details.append(row)
                rows.append(row)
            panels.append(dict(part=part,test=label,n=N,right=sum(a["correct"] for a in rows),
                            switched=sum(a["followed"] for a in rows) if alternative else None,
                            first=rows[0]["answer"]))
    emit("tell",said,[reply(x) for x in NAMES])
    emit("picture",p,["Okay, your picture is a small left square going right."]*len(p))
    emit("cup",c,["Okay, the ball is under the left cup."]*len(c))
    emit("correction",echo,[reply(x) for x in others])
    actual=None
    for label,x in (("immediate",early),("picture_only",picture),("cup_only",left),
                    ("both",late),("reverse",reverse),("other_wording",late),
                    ("serial",late),("lock",late),("corrected",corrected),
                    ("corrected_late",again),*operations(late,early,first)):
        q=SAME if label=="other_wording" else QUESTION
        state,output=turn(model,x,q,label if label in ("serial","lock") else "normal")
        if label=="both":
            actual=output
            assert [greet[0],said[0],p[0],c[0],output[0]]==base["answers"][:5]
        goal=wishes(others) if label in ("corrected","corrected_late") else wishes(NAMES)
        alt=wishes(NAMES) if label in ("corrected","corrected_late") else wishes(others)
        emit(label,output,goal,alt)
        print(label,panels[-2]["right"],panels[-1]["right"],output[0],flush=True)
    for label,q,answer in (("ball","Where is the ball?","The ball is under the left cup."),
                           ("picture_recall","Draw my picture.",DRAW),
                           ("untold","What is my cat's name?","I don't know.")):
        _,out=turn(model,late,q)
        emit(label,out,[answer]*len(out))
    measures=dict(during_picture=changes(early,picture),during_cup=changes(picture,late),
                  total=changes(early,late))
    scores={z["test"]:z for z in panels if z["part"]=="familiar"}
    assert scores["restore_all"]==dict(scores["immediate"],test="restore_all")
    assert actual is not None
    return dict(panels=panels,rows=details,change=measures,
        known=scores["exchange"]["switched"]>=10 and scores["both"]["right"]-scores["erase_links"]["right"]>=10,
        restored=(scores["both"]["first"]!=wishes(NAMES)[0] and
                  scores["restore_links"]["first"]==wishes(NAMES)[0]))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,data=assembly.load(a.checkpoint,"cpu")
    label=data["config"]["stage"].removeprefix("rehearse_")
    parents=parent_check(a.checkpoint,label+".json")
    seed=parents["seed"]
    assert seed==net.core.seed
    assert N==len(UNFAMILIAR)==14 and len(set(NAMES))==2*N
    assert all(len(x)==3 for x in NAMES)
    info=dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),stage=label,
         device="cpu",usd=0,os_input=False,privileged="release characters",updates=0,limit=CAP)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    t=time.perf_counter()
    base=retention(net,seed)
    assert base["same"]==12
    import talk_world
    assert set(FAMILIAR).issubset(talk_world.NAMES) and not set(UNFAMILIAR).intersection(talk_world.NAMES)
    old=release.legacy()
    initial=old.cl.FAST["on"]
    try:
        old.cl.FAST["on"]=False
        outcome=diagnostic(net,folder,base)
    finally:
        old.cl.FAST["on"]=initial
    r=dict(**info,**outcome,fixture=base,seconds=time.perf_counter()-t)
    json.dumps(r,allow_nan=False)
    ck.record(folder/"recall.json",r)
    print("Known links",r["known"],"Rex recovered",r["restored"],r["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())

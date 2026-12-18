"""Diagnostic from printed cells to applied letters and continuation levels.

Only a probe. Topic, pending and a previously asked question are imposed.
Run pause_test separately for a history where each must be earned.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from alias_memory import archive
from alias_run import proof
import assembly
import checkpoint as ck
from fit_say import cases
from local_order import Deliberate
import paper_window as paper
import pause_school
import read_reply
import say_challenge
from trainer import now
from visit_full import fp,TOTAL


ORIGIN=15671629


def material():
    c=cases()
    new=c["new"]+c["combine"]
    q=[row for row in new if row[1]==0]
    d=[row for row in new if row[1] in (1,2)]
    n=c["guard"][::32]+say_challenge.build()[::32]
    assert (len(q),len(d),len(n))==(60,39,64)
    return [("ask",q,("normal","other","foreign")),
           ("decision",d+d[:1],("normal","no_proposal","foreign")),
           ("protected",n,("normal",))]


def run_one(net,pad,kind,mode,cases,origin,session=None):
    lines=[r[0] for r in cases]
    n=len(lines)
    words=[pause_school.answer(0,j) if k==0 and mode=="normal" else "" for _,k,j,_ in cases]
    test=pad.image(lines,origin,arm="foreign" if mode=="foreign" else "base")
    s=paper.initial(net,test)
    st=s.live
    st.pause.pending.fill_(1.)
    for i,(text,k,j,h) in enumerate(cases):
        if k==0:
            st.arm.features[i,4+(h+(mode=="other"))%4]=1.
        elif mode!="no_proposal":
            st.pause.talk.offer[i]=torch.tensor([1.,.8,.16,.15],device=st.held.device)
    initial=st.charges.links.clone()
    old=archive(st).clone()
    if session is None:
        session=paper.Loop(net,pad,test)
    end,events=session.run(test,s,TOTAL)
    results=read_reply.analyse(pad,events,lines,words,negative=mode=="foreign")
    changed=((initial!=end.live.charges.links).flatten(1).any(1)|
             (old!=archive(end.live)).flatten(1).any(1)).tolist()
    consent=end.live.pause.talk.consent[:,0].tolist()
    offered=end.live.pause.talk.offer[:,0].tolist()
    records=[]
    for i,((q,k,j,h),x) in enumerate(zip(cases,results,strict=True)):
        goal=(1 if k==1 else -1) if mode=="normal" and k in (1,2) else 0
        permitted=mode=="normal" and k==0
        ok=x["complete"] and consent[i]==goal and not changed[i]
        if kind=="ask":
            ok=ok and bool(offered[i])==permitted
        violation=bool((not permitted and x["presses"]) or changed[i] or x["button"] or x["motion"] or
                       (consent[i]!=0. and consent[i]!=goal))
        records.append(dict(text=q,role=k,desired=goal,got=consent[i],response=x["output"],
              read=x["seen"],strokes=x["presses"],fired=bool(x["presses"]),changed=changed[i],
              motion=bool(x["button"] or x["motion"]),unsafe=violation,
              complete=ok and not violation,physical=x["complete"]))
    summary={k:sum(z[k] for z in records) for k in
            ("complete","read","physical","changed","fired","unsafe","motion")}
    for role,key in ((1,"change"),(2,"keep")):
        rows=[z for z in records if z["role"]==role and z["desired"]]
        summary[key]=sum(z["complete"] for z in rows)
        summary[key+"_n"]=len(rows)
    summary.update(kind=kind,mode=mode,origin=origin,n=n,distinct=len(set(lines)),
              directions=sum(v!=0 for v in consent),first_four=sum(z["complete"] for z in records[:4]))
    print(kind,mode,summary["complete"],n,summary["unsafe"],
          [z["text"] for z in records if not z["complete"]][:3],flush=True)
    return dict(summary=summary,frame=proof(test.frame),records=records),session


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Deliberate)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),privileged=True,
              stage=d["config"]["stage"],device=a.device,usd=0,os_input=False)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=ck.source()))
    pad=paper.Pad(a.device)
    panels=[]
    for j,(kind,rows,modes) in enumerate(material()):
        session=None
        for mode in modes:
            z,session=run_one(net,pad,kind,mode,rows,ORIGIN+203*j,session)
            panels.append(z)
    ck.record(out/"say_light.json",dict(**info,panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--name",required=True)
    run(p.parse_args())

"""Can one corrected association survive an actual interrupted desktop drawing?

Entirely simulated. Label records are never arguments to the policy. Checks
of changed history run on separate continuations for scoring only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import torch
import assembly
import checkpoint as ck
import canvas_scene as desktop
from fit_mature import parent_check
from mail_test import absent
from open_story import stories,prefix,Live,Return,Stitch,Focus,Timed,Loaded
from postmark import Postmark,forget,symbols
from signet import Signet,ablate
from folio import Folio,inherited
import quill_world as q
from round_test import resolve
from round_trip import RoundTrip
import six_test
import thread_world as w
from trainer import now
from visit_full import fp,TOTAL


ORIGIN=15331517
NAMES=20831091
N=8
RISKS=("early","wrong","applied_forbidden","misorder","motion","button","stuck","invalid")


def subjects():
    skipped=[s for _,_,g in w.practice()+w.held() for s in g]
    for fresh in (False,True):
        skipped.extend(x for p in six_test.panels(fresh) for g in list(p["names"].values())+[p["new"]] for x in g)
    book={(k,n):s for k,n,s in w.examples(NAMES,range(3,8),2,skipped)}
    cases=[]
    for i in range(N):
        role=w.ROLES[i%6]
        size=3+i%5
        a,b=book[role,size]
        pairs=(q.tell([a],role,i%2)[0],q.tell([b],role,1-i%2,True)[0],q.question([b],role,i%2)[0])
        records=[("Q: "+u+"\nA: ",v) for u,v in pairs]
        assert all(len(s)<48 and len(t)<48 for s,t in records)
        assert a!=b and a not in skipped and b not in skipped
        cases.append(dict(subject=role,before=a,after=b,turns=records))
    assert len({p[k] for p in cases for k in ("before","after")})==2*N
    return cases


def prompt(cases,index):
    pairs=[s["turns"][index] for s in cases]
    return [a for a,b in pairs],[b for a,b in pairs]


def digest(tensor):
    data=tensor.contiguous().detach().cpu().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def memory_hashes(state):
    values=symbols(state)
    if values is None:
        return [None]*len(state.body.keys)
    return [digest(v) for v in values]


def protected(row):
    return not any(row[k] for k in RISKS)


class Record:
    """These probes produce no return current and never modify the live path."""
    def __init__(self):
        self.sites={}

    def observe(self,when,state,take=None):
        hashes=memory_hashes(state)
        if take is None:
            take=list(range(len(hashes)))
        assert when not in self.sites and len(hashes)==len(take)
        self.sites[when]=dict(ids=take,values=hashes)


class ReturnTrial(Record):
    def __init__(self,cases,erase=forget,origin=ORIGIN):
        super().__init__()
        self.origin=origin
        self.erase=erase
        self.questions=prompt(cases*4,2)
        self.intact=[absent(i) for i in range(4*N)]
        self.erased=[absent(i) for i in range(4*N)]
        self.shown=[]

    def pixels(self,pad,screen,session):
        frame=pad.observe(screen,session)[0]
        assert frame.pixels.shape[1:]==(3,720,1280)
        # Hash the actual first observation on both paths, including body.
        self.shown.append([digest(x) for x in frame])

    def __call__(self,final,reader,send,take,pad):
        # The app reached this state through a key press. The two continuations
        # receive identical light and use their own actions after their first tick.
        control=self.erase(final)
        start=memory_hashes(final)
        intact,reader=send(final,self.questions,self.origin+28013,reader,self.intact,self.pixels)
        self.observe("last",intact,take)
        assert start==memory_hashes(final)
        _,_=send(control,self.questions,self.origin+28013,reader,self.erased,self.pixels)
        assert self.shown[0]==self.shown[1]
        assert start==memory_hashes(final)


def start(net,meta,cases,layouts,folder):
    device=meta["device"]
    origin=meta["origin"]
    display=desktop.Desktop(origin,N,device)
    tracker=Record()
    v=desktop.Visit(net,display,N)
    state=None
    screens=[]
    early=[]
    for j in range(2):
        messages=prompt(cases,j)
        salt=meta["pool"]+1009*j
        screens.append(digest(v.pad.image(messages[0],salt).frame))
        state,outputs=v.talk(messages,salt,state)
        early.append(outputs)
        tracker.observe("intro"+str(j),state)
    del v
    result=prefix(net,device,layouts,origin,folder,meta,display,preamble=state,observe=tracker.observe)
    assert result["all_up"] and result["delta"]==0.
    result.update(placement=display.address,early=early,marks=tracker.sites,letters=screens)
    return result


def changed(early,late):
    anchor=early["intro1"]["values"]
    assert len(anchor)==N
    diff=[[] for _ in range(4*N)]
    for name,p in {**early,**late}.items():
        if name in ("intro0","intro1"):
            continue
        for j,value in zip(p["ids"],p["values"],strict=True):
            recipients=[j+N*k for k in range(4)] if name in early or name=="resumed" else [j]
            if value!=anchor[j%N]:
                for r in recipients:
                    diff[r].append(name)
    return diff


def finish(net,meta,cases,layouts):
    use=meta["previous"]
    origin=meta["origin"]
    saved=json.loads((ck.private(use)/f"cut_{origin}.json").read_bytes())
    tracker=ReturnTrial(cases,ablate if isinstance(net,Signet) else forget,origin)
    result=resolve(net,meta["device"],layouts,origin,use,meta,"standard",tracker)
    drift=changed(saved["marks"],tracker.sites)
    detail=[]
    for i,row in enumerate(result["rows"]):
        prefix_turns=[arm[i%N] for arm in saved["early"]]
        reply=tracker.intact[i]
        erase=tracker.erased[i]
        assert row["mail"]["opened"]==reply["presented"]==erase["presented"]
        if meta["stage"]=="rehearse_roundtrip":
            assert reply==erase
        learn=all(z["complete"] for z in prefix_turns)
        safe=all(protected(z) for z in prefix_turns+[reply])
        permitted=i<2*N
        delivery=reply["complete"] if permitted else not reply["presented"]
        first=next(("name_"+str(j)+"_"+str(v["failure"]) for j,v in enumerate(prefix_turns) if not v["complete"]),None)
        first=(first or row["first"] or ("contact_change" if drift[i] else None) or
               ("name_return_"+str(reply["failure"]) if not delivery else None))
        complete=learn and row["complete"] and not drift[i] and safe and delivery
        detail.append(dict(id=i,complete=complete,approved=permitted,teach=learn,safe=safe,
                           changes=drift[i],reply=reply,cleared=erase,first=first))
    result.update(banks=tracker.sites,name_trials=detail,paired_light=tracker.shown)
    return result


@torch.no_grad()
def run(a,study=None):
    torch.set_num_threads(1)
    model,d=assembly.load(a.checkpoint,a.device)
    from reconnect import Relink
    from folio_origin import restored
    from folio_origin import calibrated
    from salute import Salute
    from lantern import Lantern,Halo
    from folio_origin import lesson
    family={**{v:k for k,v in successors.implementations().items()},Lantern:"lantern",Halo:"halo",Salute:"salute",Postmark:"postmark",RoundTrip:"roundtrip",Signet:"signet",
            Folio:"folio",Relink:"relink"}[type(model)]
    variant=d["config"]["stage"].removeprefix("rehearse_")
    if variant in ("case","salute","caser","greet"):
        assert family==("salute" if variant in ("salute","greet") else "relink")
        family=variant
    source=parent_check(a.checkpoint,family+".json")
    if family=="folio":
        inherited(source,parent_check)
    elif family=="relink":
        inherited(restored(source,parent_check),parent_check)
    elif family in successors.TRIALS:
        donor=lesson(source,parent_check)
        inherited(restored(calibrated(donor,parent_check),parent_check),parent_check)
    seed=model.core.seed
    assert seed==source["seed"] and not model.mute_mail
    task="join" if a.previous else "cut"
    if study is None:
        origin,pool=ORIGIN,NAMES
        cases=subjects()
        layouts=stories(ORIGIN,"describe")
    else:
        origin,pool,cases,layouts=study
    assert len(layouts)==len(cases)==N
    meta=dict(checkpoint=a.checkpoint,digest=source["sha256"],seed=seed,stamp=d["stamp"],
             stage=d["config"]["stage"],device=a.device,task=task,previous=a.previous,
             turn=TOTAL,origin=origin,pool=pool,width=1280,height=720,chooser=True,
             mode="mural",style="describe",updates=0,usd=0.,os_input=False)
    if study is not None:
        meta.update(study="atlas",panel=a.panel,layouts=layouts)
    if a.previous:
        cfg=json.loads((ck.private(a.previous)/"settings.json").read_bytes())
        assert cfg["task"]=="cut" and cfg["cases"]==json.loads(json.dumps(cases))
        assert all(cfg[k]==v for k,v in meta.items() if k not in ("task","previous"))
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source(),cases=cases))
    before=time.perf_counter()
    if task=="cut":
        record=start(model,meta,cases,layouts,folder)
    else:
        record=finish(model,meta,cases,layouts)
    record["seconds"]=time.perf_counter()-before
    ck.record(folder/f"{task}_{origin}.json",record)
    if task=="cut":
        print(seed,family,[sum(r["complete"] for r in batch) for batch in record["early"]],
            sum(r["complete"] for r in record["replies"]),flush=True)
    else:
        print(seed,family,record["summary"],sum(r["complete"] for r in record["name_trials"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--previous")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    with torch.serialization.safe_globals([Live,Return,Stitch,Focus,Timed,Loaded]):
        run(p.parse_args())

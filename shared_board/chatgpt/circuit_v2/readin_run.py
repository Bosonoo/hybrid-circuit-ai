"""READIN. Force a single viewing before the question, without mixing page logits into any reply."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_run as old
import giftbox_cases as g
import readin_grade as judge
from giftbox_run import read,digest,store,private,fingerprint,N

FILES=("readin_run","readin_grade","giftbox_run","giftbox_grade","giftbox_cases","inset_body","inset_cell",
       "selfname_run","foldback_run","foldback_cases","marginalia_run","marginalia_cell",
       "ribbon_port","galley_cell","refrain_run","autograph_play","book_reply")
VIEW=("empty","own","twin")
REPEAT=((0,0),(1,1),(0,2),(1,2))


def folder(h,a,i,k):
    return h/("v2readin"+k+a+str(i))


def settings(h,a,i,k):
    p=old.folder(h,a,i,k)
    config=old.metadata(h,a,i,k)
    assert {u:v for u,v in read(p/"settings.json").items() if not u.startswith("extra_")}==config
    return dict(actor=a,seed=i,course=k,config=digest(p/"settings.json"),weights=config["model"],
            lesson=config["lesson"],exposure=g.signature([VIEW,REPEAT,g.lock()]),size=config["size"],
            version=str(torch.__version__),code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def inspect(w,start,view):
    before=fingerprint(start)
    lights=[view(j) for j in range(N)]
    state=w.see(w.start(start),lights,True)
    assert before==fingerprint(start)
    for z in state[-1][1:]:
        assert not z.ne(0.).any()
    return state


def silent(p,mode,history,arm):
    return p/(mode+history+arm+".pt")


def go(p,root,mode,prior,w,light,tiles,i,restart):
    starts={}
    original={}
    for d in g.DRAWS:
        values,s=old.opening(w,i,d,mode)
        s=old.keep(root/(mode+"start"+str(d)+".pt"),s,True)
        pause,starts[d]=old.msg(w,s,g.PAUSE)
        original[str(d)]=dict(opening=values,initial=fingerprint(s),pause=pause,
                              interrupted=fingerprint(starts[d]))
    assert prior["inputs"]==original
    screen=old.page.Screen(light,tiles,original)
    results={}
    saved={}
    for d in g.DRAWS:
        for sw,r in g.HISTORIES:
            # First history of each draw. Reload all three annotated states.
            if restart and (sw or r):
                continue
            key=old.name(d,sw,r)
            answer,s=old.msg(w,starts[d],g.change(sw,r))
            if d==sw:
                s=old.keep(root/(mode+key+".pt"),s,True)
            before=fingerprint(s)
            assert prior["worlds"][key]==dict(d=d,switch=sw,route=r,reply=answer,proof=before)
            views={}
            for arm in VIEW:
                who={"empty":-1,"own":d,"twin":1-d}[arm]
                image=inspect(w,s,lambda j:screen.view(who,j))
                if not sw and not r:
                    f=silent(p,mode,key,arm)
                    image=old.keep(f,image,restart)
                    saved[f.name]=digest(f)
                views[arm]=image
            marks={k:fingerprint(v) for k,v in views.items()}
            for t,words in enumerate(g.QUERIES):
                for q,text in enumerate(words):
                    if restart and (t,q) not in REPEAT:
                        continue
                    index=old.point(key,t,q)
                    u=prior["actions"][index]
                    assert u["question"]==g.signature(text) and u["state"]==before
                    replies,after=old.msg(w,s,text)
                    assert u["answers"]["direct"]==replies
                    branches={}
                    for arm,image in views.items():
                        # The document contacts remain held. Their word-mixing connection is open.
                        bare,tail=old.msg(w,image[:-1],text)
                        branches[arm]=dict(answers=bare,after=fingerprint(tail),contact=marks[arm])
                    results[index]=dict(before=before,direct=g.signature(replies),after=fingerprint(after),
                                     question=u["question"],branches=branches)
            assert fingerprint(s)==before
            assert marks=={k:fingerprint(v) for k,v in views.items()}
            print(mode,key,len(results),flush=True)
    assert len(results)==(len(REPEAT)*2 if restart else 48)
    earlier={(v["draw"],v["j"]):v for v in prior["screens"]}
    assert screen.trace==earlier and len(earlier)==3*N
    return results,saved


def receipt(p,mode,doc):
    sub={old.point(old.name(d,0,0),t,q):doc[old.point(old.name(d,0,0),t,q)]
            for d in g.DRAWS for t,q in REPEAT}
    return dict(source=digest(p/(mode+".json")),proof=g.signature(sub),
            branches=len(sub),views=len(VIEW),replies=len(sub)*N*len(VIEW))


def verify(p,root,mode,take=read):
    base,_,_=old.verified(root,mode,take)
    sign=take(root/(mode+"_restart.json"))
    assert sign==old.again_receipt(root,mode,base)
    rec=take(p/(mode+".json"))
    assert rec["settings"]==digest(p/"settings.json") and rec["parent"]==digest(root/(mode+".json"))
    assert rec["parent_replay"]==g.signature(sign)
    assert rec["results"]==digest(p/(mode+".private"))
    assert len(rec["states"])==len(g.DRAWS)*len(VIEW)
    for name,stamp in rec["states"].items():
        assert name in {silent(p,mode,old.name(d,0,0),arm).name for d in g.DRAWS for arm in VIEW}
        assert digest(p/name)==stamp
    replies=read(p/(mode+".private"))
    tab,score=judge.measure(base,replies)
    assert score==rec["score"] and g.signature(tab)==rec["table"]
    return replies,tab,rec


@torch.inference_mode()
def run(h,a,i,k,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    clock=time.monotonic()
    p=folder(h,a,i,k)
    root=old.folder(h,a,i,k)
    cfg=settings(h,a,i,k)
    mode=phase.split("_")[0]
    restart=phase.endswith("_restart")
    source,_,_=old.verified(root,mode)
    parent=old.again_receipt(root,mode,source)
    assert read(root/(mode+"_restart.json"))==parent
    old.setting(p,cfg)
    w,_,light,tiles,_=old.actor(h,a,i,k,old.metadata(h,a,i,k))
    result=p/(mode+".json")
    if restart or not result.exists():
        if restart:
            before,_,rec=verify(p,root,mode)
        data,states=go(p,root,mode,source,w,light,tiles,i,restart)
        if restart:
            assert states==rec["states"] and all(z==before[j] for j,z in data.items())
            confirmation=p/(phase+".json")
            outcome=receipt(p,mode,before)
            if not confirmation.exists():
                store(confirmation,outcome)
            assert read(confirmation)==outcome
        else:
            table,score=judge.measure(source,data)
            out=p/(mode+".private")
            private(out,data)
            store(result,dict(settings=digest(p/"settings.json"),parent=digest(root/(mode+".json")),
                parent_replay=g.signature(parent),results=digest(out),states=states,
                table=g.signature(table),score=score,seconds=time.monotonic()-clock))
    _,_,r=verify(p,root,mode)
    print(a,i,k,phase,r["score"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=g.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=g.COURSES)
    cli.add_argument("phase",choices=old.PHASES)
    run(**vars(cli.parse_args()))

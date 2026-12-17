"""R3FIND. Test one state and two possible continuations of a question."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_cell import (ARMS,FITS,CODE,OUT,TAGS,apply,run,reply_ids,axis,pair,
                       fork,numeric,fingerprint,store,checksum)
from find_world import make_case,STYLES,SALTS,N,gallery,AT
from find_fit import trained,attach
from guide_exam import teach,noise,say


def reach(st,start,command):
    active=apply(st,command)
    end,moved,last=run(start,active.aim,active.permission>.5)
    return dict(code=command.int().tolist(),end=end.tolist(),moved=moved.tolist(),last=last.tolist())


def record(net,st,start,arm):
    # Unanswered, then one world per possible reply. No second reply
    # or alternative outcome is visible to the policy under test.
    zero=torch.full((len(start),),-1)
    before=net.decide(st,zero,arm)
    ready=reach(st,start,before)
    terms=reply_ids(st)
    after=[]
    for index in range(2):
        q=fork(st)
        response=net.decide(q,terms[:,index],arm)
        after.append(reach(q,start,response))
    return dict(ready=ready,after=after)


def prefix(net,d,links,film):
    w=d.w
    st=net.start(w.intro)
    replies=[]
    changes=[]
    for j,i in enumerate(AT):
        if j<2:
            st=teach(net,st,d,j)
        else:
            st=noise(net,st,d)
            for h,p in enumerate(links):
                st,edit=net.listen(st,p,film[:,h])
                assert not edit.any()
        for t in (i-1,i,i+1):
            st,y,q=say(net,st,w,t)
            replies.append(y)
            if t==i-1:
                changes.append(q)
            else:
                assert not q.any()
            if j==2 and t==i:
                # Continue from the state requesting the wanted picture.
                # The independent last question must never overwrite it.
                query=st
                st=fork(query)
    words=torch.stack(replies,1)
    change=torch.stack(changes,1)
    return query,words,change


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    net=trained(tag)
    baseline=checksum(net)
    data=[]
    for s in SALTS:
        d,examples,film=make_case(s)
        st,words,change=prefix(net,d,examples,film)
        key=fingerprint(numeric(st))
        trials=[]
        for k in STYLES:
            for turn in range(3):
                page=gallery(d.w,s,k,turn)
                active,looks=net.search(st,page.pixels)
                saved=fingerprint(numeric(active))
                result={}
                for a in ARMS:
                    if a in FITS or a=="fixed":
                        attach(net,tag,a if a in FITS else "all")
                    result[a]=record(net,active,page.start,a)
                assert checksum(net)==baseline
                assert result["all"]==record(net,fork(active),page.start,"all")
                assert saved==fingerprint(numeric(active))
                trials.append(dict(style=k,turn=turn,page=page.proof(),state=saved,
                          peaks=pair(active).int().tolist(),values=active.best.tolist(),
                          looks=looks.tolist(),arms=result))
            print(tag,s,k,int(time.time())-start,flush=True)
        assert key==fingerprint(numeric(st))
        data.append(dict(salt=s,world=d.proof(),extra=fingerprint((*examples[0],*examples[1],film)),
                  query=key,trials=trials,words=words.tolist(),change=change.int().tolist(),
                  bytes=sum(x[0].numel()*x.element_size() for x in numeric(st))))
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=baseline,started=start,ended=int(time.time()),
                                          data=data))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)

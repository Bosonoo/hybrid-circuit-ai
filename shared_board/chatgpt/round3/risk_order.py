"""Post-hoc check of a logged disagreement between one and many visitors.

The registered failure stands even if both orders work for both replies.
No parameters are updated. Run all six readers on the same original case.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from risk_cell import (get,look,read,pair,reply_ids,reach,TAGS,CODE,OUT,load,
                       make_case,gallery,stop,LOOKS,store)
from find_exam import prefix
from risk_clean import select
from find_world import ordered
from canvas_report import write

SALT=469571
STYLE="plain"
TURN=1
ROW=24


@torch.inference_mode()
def check():
    d,examples,extra=make_case(SALT)
    page=gallery(d.w,SALT,STYLE,TURN)
    q=d.w.targets[ROW,7,1]
    assert page.count[ROW,q]==2
    expected=ordered(page.places[ROW,q][None])
    rows=[]
    summary=[]
    for tag in TAGS:
        obj=load(OUT/CODE/(tag+"_test.json"))
        panel=next(v for v in obj["data"] if v["salt"]==SALT)
        t=next(v for v in panel["trials"] if v["style"]==STYLE and v["turn"]==TURN)
        assert t["page"]==page.proof()
        result=t["arms"]["future"]
        net=get(tag,"future")
        st,*_=prefix(net,d,examples,extra)
        details=[]
        for mode in ("batch","single"):
            idx=torch.tensor([ROW]) if mode=="single" else torch.arange(len(page.start))
            j=0 if mode=="single" else ROW
            v=net.orient(select(st,idx),page.pixels[idx],"forward")
            for step in range(1,LOOKS+1):
                v,_,_,_,_=net.glance(v,page.pixels[idx])
                initial,p,risk,*_=read(net,v,torch.full_like(idx,-1),"future")
                if bool(stop(p,risk,step,"future")[j]):
                    break
            xy=pair(v)[j]
            if mode=="batch":
                assert xy.int().tolist()==result["peaks"][ROW] and step==result["steps"][ROW]
            commands=reply_ids(v)
            ends=[]
            for u in range(2):
                choice=read(net,v,commands[:,u],"future")[0]
                ends.append(reach(v,page.start[idx],choice)["end"][j])
            reply=torch.tensor(ends)
            gap=(reply-expected[0]).norm(dim=-1)
            rows.append(dict(tag=tag,mode=mode,salt=SALT,style=STYLE,turn=TURN,row=ROW,
                       count=step,action=int(initial[j]),x=int(xy[0,0]),y=int(xy[0,1]),
                       next_x=int(xy[1,0]),next_y=int(xy[1,1]),first=float(v.best[j,0]),
                       second=float(v.best[j,4]),answer_1=float(gap[0]),answer_2=float(gap[1])))
            details.append(xy)
        same=torch.equal(*details)
        swapped=torch.equal(details[0],details[1].flip(0))
        summary.append(dict(tag=tag,same=int(same),swapped=int(swapped)))
        print(tag,same,swapped,flush=True)
    write(OUT/CODE/"order.csv",rows)
    write(OUT/CODE/"swap.csv",summary)


if __name__=="__main__":
    torch.set_num_threads(1)
    check()

"""R3FINDR. Test one state and two possible continuations of a question."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from nearby_cell import (ARMS,OPTICS,CODE,OUT,TAGS,pair,fork,numeric,fingerprint,store,
                         trained,attach,checksum)
from nearby_world import make_case,STYLES,SALTS,N,gallery
from find_exam import prefix,record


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
                net.optics="all"
                active,looks=net.search(st,page.pixels)
                saved=fingerprint(numeric(active))
                result={a:record(net,active,page.start,a) for a in ("all","fixed","blind")}
                attach(net,tag,"single")
                result["single"]=record(net,active,page.start,"single")
                attach(net,tag,"all")
                assert checksum(net)==baseline
                assert result["all"]==record(net,fork(active),page.start,"all")
                assert saved==fingerprint(numeric(active))
                evidence={"all":active.best.tolist()}
                for method in OPTICS[1:]:
                    net.optics=method
                    test,q=net.search(st,page.pixels)
                    assert torch.equal(q,looks) and torch.equal(pair(test),pair(active))
                    evidence[method]=test.best.tolist()
                    result[method]=record(net,test,page.start,"all")
                net.optics="all"
                trials.append(dict(style=k,turn=turn,page=page.proof(),state=saved,
                          peaks=pair(active).int().tolist(),values=evidence,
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

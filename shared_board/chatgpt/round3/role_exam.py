"""R3ROLE. The hand and the graph have no access to generator labels."""
from pathlib import Path
import sys
import argparse
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from role_cell import build,Inlet,CODE,TAGS,OUT,ARMS,fingerprint,store,checksum
from role_world import SALTS,N,LESSONS,STYLES,scene,make_words,replace,proof,name
from rt_exam import teaching,triple,present
from lex_cell import restored,numeric,think


def initial(net,d):
    st=net.observe(d.w.intro)
    for j in (0,1):
        st,_=teaching(net,d,st,j)
        st,_=triple(net,d.w,st,j)
    return st


@torch.inference_mode()
def examine(tag):
    t=int(time.time())
    net,parent,words,levels,practice=build(tag)
    lens=net.lens
    def activate(a):
        net.lens=Inlet(lens,words,levels[int(a=="random")],a).eval().requires_grad_(False)
    allrows=[]
    for s in SALTS:
        net.lens=lens
        d=scene(s,"short",N)
        st=initial(net,d)
        start=fingerprint(numeric(st))
        for u in LESSONS:
            data=make_words(d,u)
            lessons,film,requests=data
            net.lens=lens
            current=restored(st)
            for j in (0,1):
                current=present(net,current,lessons[j],film[:,j])
            current=think(current,32)
            key=fingerprint(numeric(current))
            arms={}
            for a in ARMS:
                activate(a)
                arms[a]={k:triple(net,replace(d.w,p),restored(current),2)[1] for k,p in requests.items()}
            assert key==fingerprint(numeric(current)) and start==fingerprint(numeric(st))
            allrows.append(dict(salt=s,lesson=u,base=d.proof(),deck=proof(data),
                                start=start,after=key,arms=arms))
            print(tag,s,u,int(time.time())-t,flush=True)
    net.lens=lens
    assert checksum(net)==parent
    store(OUT/CODE/(tag+"_test.json"),dict(started=t,ended=int(time.time()),tag=tag,parent=parent,
          practice=practice,context=fingerprint((words,*levels)),counts=[int((q>.75).sum()) for q in levels],
          active=[[name([(v//32**i)%32 for i in range(10)]) for v in words[q>.75].tolist()]
                  for q in levels],coefficients=words.numel()*2,rows=allrows))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        examine(t)

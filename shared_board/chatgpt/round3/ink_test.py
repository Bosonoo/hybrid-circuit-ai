"""R3O. Free action films for each held condition, no teacher feedback."""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_hand import prepare,Stylus,CODE,TAGS
from ink_world import held,DECK,KINDS,SALTS,HORIZON,SIDE,SIZE,STOP
from ink_fit import load,OUT,modelsum,save


@torch.inference_mode()
def move(net,world,condition,dev,setup=prepare):
    st=setup(world.photo,world.start)
    n=len(st.xy)
    if condition=="exchange":
        assert torch.equal(st.blue,st.blue.roll(n//2,0))
        assert torch.equal(st.xy,st.xy.roll(n//2,0))
        st=st._replace(ink=st.ink.roll(n//2,0))
    contact=torch.zeros(n,device=dev,dtype=torch.long)
    actions=[]
    for _ in range(HORIZON):
        if condition=="slip":
            # This displacement belongs to the examiner alone. No mark
            # is laid down by the displacement itself. The controller
            # receives the changed cursor and its own previous command.
            mask=contact.eq(world.lengths//2) & st.pressure
            pos=(st.xy+mask[:,None]*world.slips).clamp(0,SIDE-1)
            st=st._replace(xy=pos)
        if condition=="forget":
            st=st._replace(own=torch.zeros_like(st.own))
        code,st=net.step(st)
        actions.append(code)
        contact+=st.pressure
    return ["".join(str(x) for x in seq) for seq in torch.stack(actions,1).tolist()]


def run(tag,dev,build=Stylus,code=CODE,setup=prepare,source=held,panels=KINDS,salts=SALTS):
    net=load(tag,dev,build,code)
    tests={}
    start=int(time.time())
    for salt in salts:
        for name in panels:
            panel=source(salt,name)
            signature=panel.key()
            w=panel.to(dev)
            for label in ([name,"exchange","forget"] if name=="open" else [name]):
                film=move(net,w,label,dev,setup)
                tests[f"{salt}_{label}"]=dict(proof=signature,actions=film)
    save(OUT/code/(tag+"_test.json"),dict(tag=tag,checksum=modelsum(net),panels=tests,
         started=start,ended=int(time.time())))
    print("saved",tag,len(tests),"films",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    for name in args.jobs:
        run(name,args.device)

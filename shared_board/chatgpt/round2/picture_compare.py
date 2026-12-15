"""DPA. Four corrected histories, three familiar inputs to an offline analogy."""
from pathlib import Path
import argparse
import itertools
import random
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json
from world_units import Codec,NAMES,source_id,world as w
from world_exam import checked,answer,State,digest,clock,setup,UPDATES
from world_text import pack
from world_fit import make as baseline
from world_revision import make as revised
from pulse_world import make as pulses,NAMES as ALL
from pulse_local import make as local

DRAW = "Draw my picture."
SEED = 388247
ORIGINAL = "DW1","DW1R","PW1"
FACTORY = dict(DW1=baseline,DW1R=revised,PW1=pulses,PW1R=local)
ORDER = {k:ALL if k.startswith("P") else NAMES for k in FACTORY}
EDITS = "SMVARO"
CONDITIONS = ("H0","H12","P0","P12")
TITLES = ("actual","B","C","D")
QUESTIONS = ("description","draw","named")
COUNT = 128


def four(p,control):
    size,shape,heading = p
    d = (heading+int(control))%4
    values = [(size^i,shape,(d+2*j)%4) for i,j in ((0,0),(0,1),(1,0),(1,1))]
    assert all(t in w.PRACTISED for t in values[1:])
    assert (values[0] in w.PRACTISED)==control and len(set(values))==4
    return values


def material(c):
    groups = {s:[] for s in CONDITIONS}
    rng = random.Random(SEED)
    for chosen in sorted(w.HELD,key=lambda p:p[1]):
        for i,j,a,b in itertools.product((0,1),repeat=4):
            old = rng.choice([p for p in w.PRACTISED if p[1]!=chosen[1]])
            intro = ("My picture is ","I want ")[i]+w.words(old)+"."
            change = ("No, my picture is ","Actually, I want ")[j]
            word = ("What is my picture?","Which picture do I want?")[a]
            bridge = tuple(t[0] for t in w.tw.Session(rng,12).run())
            assert len(bridge)==12 and not any("picture" in r for r in bridge)
            for label,rows in groups.items():
                ps = four(chosen,label[0]=="P")
                cases = []
                for p in ps:
                    title = w.words(p)
                    text = (intro,change+title+".")+bridge[:int(label[1:])]
                    now = ("Draw ","Please draw ")[b]+title+"."
                    cases.append((p,text,(word,DRAW,now)))
                rows.append(cases)
    book = {}
    for label,rows in groups.items():
        assert len(rows)==COUNT
        x = torch.tensor([[[c.question(t) for t in h] for p,h,q in group] for group in rows])
        q = torch.tensor([[[c.question(t) for t in q] for p,h,q in group] for group in rows])
        assert torch.equal(x[:,:,0],x[:,:1,0].expand(-1,4,-1))
        assert torch.equal(x[:,:,2:],x[:,:1,2:].expand(-1,4,-1,-1))
        assert torch.equal(q[:,:,:2],q[:,:1,:2].expand(-1,4,-1,-1))
        for i,j in itertools.combinations(range(4),2):
            assert (x[:,i,1]!=x[:,j,1]).any(-1).all()
            assert (q[:,i,2]!=q[:,j,2]).any(-1).all()
        book[label] = dict(rows=rows,x=x,q=q,inputs=source_id(repr(rows).encode()))
    return book


def arithmetic(x):
    # Only the three supplied states, never the target. No learned coefficient.
    b,c,d = x.unbind(1)
    return b+c-d


def mixed(s):
    # Shape batch, 3, .... Column 0 is B, not the missing corner.
    add = State(*(arithmetic(p) for p in s))
    other = State(*(p[:,2] for p in s))
    average = State(*(.5*(p[:,0]+p[:,1]) for p in s))
    return dict(S=add,M=State(other.cells,add.links),V=State(add.cells,other.links),A=average)


def expand(s,count):
    return State(*(z.repeat_interleave(count,0) for z in s))


def peak(s):
    # Ignore the zero-dimensional link state of the two controls.
    return max(float(z.abs().amax()) for z in s if z.numel())


def split_four(x,n):
    return x.reshape(n,4,*x.shape[1:])


@torch.inference_mode()
def compute(net,c,g,device,short=False,observer=None):
    p = net.physical()
    outputs = {k:[] for k in (*TITLES,*EDITS)}
    size = 8
    assert COUNT%size==0
    high = [0.,0.,0.]
    states = []
    for i in range(0,size if short else COUNT,size):
        x = g["x"][i:i+size].flatten(0,1).to(device)
        queries = g["q"][i:i+size].to(device)
        _,s = net.listen(x,None,p)
        before = digest(s._asdict())[:32]
        states.append(before)
        fullq = queries.reshape(size*4*3,1,-1)
        fulls = expand(s,3)
        drive,_ = net.listen(fullq,fulls,p)
        scores = net.reply(drive,p[2])
        # Confirm an end-to-end replay on all 4 x 3 ordinary histories.
        direct = net(torch.cat((x.repeat_interleave(3,0),fullq),dim=1),params=p)[0][:,-1:]
        high[2] = max(high[2],float((direct-scores).abs().max()))
        if observer is None:
            torch.testing.assert_close(direct,scores,rtol=1.e-7,atol=1.e-8)
            assert torch.equal(direct.argmax(-1),scores.argmax(-1))
        else:
            observer(direct,scores)
        def save(key,values):
            assert values.isfinite().all()
            outputs[key].extend(answer(c,v) for v in values.flatten(0,-3).argmax(-1).tolist())
        v = scores.reshape(size,4,3,*scores.shape[2:])
        z = drive.reshape(size,4,3,-1)
        for j,title in enumerate(TITLES):
            save(title,v[:,j])
        # The request is shared, and every source from here on has only B,C,D.
        alt = State(*(split_four(t,size)[:,1:] for t in s))
        edits = mixed(alt)
        high[0] = max(high[0],peak(alt))
        high[1] = max(high[1],peak(edits["S"]))
        paired = queries[:,3,:2].reshape(size*2,1,-1)
        for mode,st in edits.items():
            current,_ = net.listen(paired,expand(st,2),p)
            save(mode,net.reply(current,p[2]))
        save("R",net.reply(arithmetic(z[:,1:,:2]),p[2]))
        save("O",arithmetic(v[:,1:,:2]))
        assert digest(s._asdict())[:32]==before
    n = size if short else COUNT
    for mode,y in outputs.items():
        assert len(y)==n*(3 if mode in TITLES else 2)
    if not getattr(net,"live",True):
        assert outputs["V"]==outputs["S"]
        assert outputs["M"]==[a for j,a in enumerate(outputs["D"]) if j%3!=2]
    return dict(inputs=g["inputs"],states=states,before=high[0],after=high[1],difference=high[2],
                answers={k:pack(v) for k,v in outputs.items()})


def run(names,tag,device):
    c = Codec()
    panels = material(c)
    if tag=="check":
        x = torch.tensor([[[1.,2.],[3.,4.],[5.,6.]]])
        assert torch.equal(arithmetic(x),torch.tensor([[-1.,0.]]))
        for k,f in FACTORY.items():
            for arm in ORDER[k]:
                if arm[1]!="1":
                    continue
                test = f(arm).eval().double().to(device)
                compute(test,c,panels["H12"],device,True)
        print("All untrained families, four panels, arithmetic and replay passed",device)
    else:
        assert names and set(names)<=set(ORDER[tag])
        for n in names:
            net,_,meta = checked(n,c,device,tag,FACTORY[tag],UPDATES)
            net.double()
            stamp = digest(net.state_dict())
            data = {k:compute(net,c,item,device) for k,item in panels.items()}
            assert digest(net.state_dict())==stamp
            save_json(WORK/f"DPA_{tag}_{n}_result.json",dict(meta=meta,panels=data),compact=True)
            print(clock(),tag,n,"four panels recorded",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",choices=("check",*FACTORY))
    parser.add_argument("names",nargs="*")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = parser.parse_args()
    setup()
    run(args.names,args.source,args.device)

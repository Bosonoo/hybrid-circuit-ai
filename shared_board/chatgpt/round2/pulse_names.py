"""PWN. Matched time points and recovery of the earlier of two names."""
from pathlib import Path
from collections import defaultdict
import random
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_edits import (world,Codec,OLD,WORK,State,setup,clock,save_json,source_id,answer,
                         NAMES,STEPS,FACTORY,checked,pack)

COUNT = 192
ORDER = ("dog","cat")
ALL = "SWGDPJCR"
REPEAT = dict(P="W",J="G",C="G")
TEST = ("recover","wire","node","other")


def right(pet,value):
    return ("Your "+pet+"'s name is "+value+"." if value else world.IDK)+"\n"


def cases(c,seed,first):
    other = ORDER[1-ORDER.index(first)]
    r = random.Random(197315+seed)
    asks = [f"What is my {a}"+tail for tail in ("'s name?"," called?") for a in (first,other)]
    prefix,turns,answers,names = [],defaultdict(list),defaultdict(list),[]
    for i in range(COUNT):
        front = [r.choice(world.tw.FILL)[0] for _ in range(16)]
        front += [f"Draw {world.words(p)}." for p in r.sample(OLD,4)]
        r.shuffle(front)
        u,v,b,d,e = r.sample(world.tw.NAMES,5)
        t,w = [r.choice(world.tw.FILL)[0] for _ in range(2)]
        new = f"My {other}'s name is {b}."
        picture = "My picture is "+world.words(r.choice(OLD))+"."
        prefix.append(front)
        for a in (u,v):
            names.append((a,b,d,e))
            start = f"My {first}'s name is {a}."
            for k,y in dict(S=[],W=[t],G=[t,w],D=[picture,w],P=[new],J=[new,w],
                            C=[new,f"No, my {other}'s name is {d}."],
                            R=[new,f"No, my {first}'s name is {e}."]).items():
                z = [start,*y]
                turns[k].append(z)
                a1,a2 = (e if k=="R" else a),(b if k in "PJR" else d if k=="C" else "")
                target = [right(first,a1),right(other,a2)]*2
                answers[k].append(target)
                text = "".join(f"Q: {q}\nA: ?\n" for q in z+asks)
                assert [j+"\n" for _,j in world.reread(text)[-4:]]==target
    assert len(set(tuple(p) for p in prefix))==COUNT and len(asks)==4
    assert tuple(turns)==tuple(ALL) and world.PRACTICE_TURNS[1]==20
    for k,lines in turns.items():
        for x,y in zip(lines[::2],lines[1::2],strict=True):
            assert x[0]!=y[0] and x[1:]==y[1:]
        for row in answers[k]:
            for value in row:
                c.encode(value[:-1],True)
    def tensor(batch):
        return torch.tensor([[c.question(x) for x in row] for row in batch])
    return dict(inputs=source_id(repr((prefix,turns,asks,answers)).encode()),first=first,other=other,
                front=tensor(prefix),turns={k:tensor(x) for k,x in turns.items()},
                asks=tensor([asks])[0],targets=answers,names=names,
                example=dict(prefix=prefix[0],examples={k:d[:2] for k,d in turns.items()},asks=asks))


def reverse(v):
    return State(*(z.index_select(0,torch.arange(len(z),device=z.device)^1) for z in v))


def repair(v,matched):
    u = reverse(v)
    target = reverse(matched)
    rebuilt = State(*((a-b+w).clamp(-1.,1.) for a,b,w in zip(v,u,target,strict=True)))
    return dict(recover=rebuilt,wire=State(target.cells,rebuilt.links),
                node=State(rebuilt.cells,target.links),other=target)


def gap(x):
    d = (x[::2].double()-x[1::2].double()).flatten(1)
    return d.square().mean(-1).sqrt().tolist() if d.shape[1] else []


@torch.inference_mode()
def test(net,c,q,device,check=False,observer=None):
    p = net.physical()
    precise = net.clock.dtype==torch.float64
    shift = []
    batches = defaultdict(list)
    norms = {k:[[],[]] for k in ALL}
    step = 24
    for i in range(0,step if check else COUNT,step):
        past = q["front"][i:i+step].to(device)
        _,s = net.listen(past,params=p)
        s = State(*(z.repeat_interleave(2,0) for z in s))
        selected = slice(2*i,2*(i+step))
        state = {}
        for key,row in q["turns"].items():
            _,v = net.listen(row[selected].to(device),s,p)
            state[key] = v
            for t,x in enumerate(v):
                assert x.isfinite().all()
                norms[key][t].extend(gap(x))
        for k,j in REPEAT.items():
            for suffix,v in repair(state[k],state[j]).items():
                state[k+suffix] = v
        for k,v in state.items():
            memory = State(*(t.repeat_interleave(4,0) for t in v))
            x = q["asks"].to(device).repeat(2*step,1).unsqueeze(1)
            y = net(x,memory,p)[0][:,0]
            assert y.isfinite().all()
            if i==0 and k in ("P","C","R"):
                prefix = torch.cat([past.repeat_interleave(2,0),q["turns"][k][selected].to(device)],1)
                direct = net(torch.cat([prefix,x[::4]],1),params=p)[0][:,-1]
                lhs = y[::4]
                diff = (lhs-direct).abs()
                shift.append(dict(peak=float(diff.max()),elements=diff.numel(),
                                  above=int((diff>.0005+.003*direct.abs()).sum()),
                                  tokens=int((lhs.argmax(-1)!=direct.argmax(-1)).sum())))
                if observer is not None:
                    observer(lhs,direct)
                elif precise:
                    torch.testing.assert_close(lhs,direct,atol=1e-8,rtol=1e-7)
                    assert not shift[-1]["tokens"]
            batches[k].extend(answer(c,x) for x in y.argmax(-1).tolist())
    for k,j in REPEAT.items():
        assert all(a==batches[j][i^4] for i,a in enumerate(batches[k+"other"]))
        if not net.live:
            assert batches[k+"wire"]==batches[k+"other"] and batches[k+"node"]==batches[k+"recover"]
    return dict(inputs=q["inputs"],norms=norms,shift=shift,replies={k:pack(v) for k,v in batches.items()})


def validate(device):
    c = Codec()
    for i in (1,2,3):
        a,b = (cases(c,i,s) for s in ORDER)
        assert torch.equal(a["front"],b["front"]) and a["names"]==b["names"]
    base = torch.zeros(4,4,device=device)
    first = base+torch.eye(4,device=device)*.3
    both = first+torch.tensor([-.2,.1,.5,.05],device=device)
    y = repair(State(both,both[:,:,None]),State(first,first[:,:,None]))
    torch.testing.assert_close(y["recover"].cells,first)
    torch.testing.assert_close(y["recover"].links,first[:,:,None])
    for factory in FACTORY.values():
        for arm in "CFGP":
            plain = factory(arm+"1").eval().to(device)
            test(plain,c,a,device,True)
            test(plain.double(),c,a,device,True)
    print(device,"All pairs, grammar, direct replay, transfers and additive check passed.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=("check",*NAMES))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    a = p.parse_args()
    setup()
    if a.names==["check"]:
        validate(a.device)
    else:
        codec,books = Codec(),{}
        for name in a.names:
            seed = int(name[1])
            if seed not in books:
                books[seed] = {k:cases(codec,seed,k) for k in ORDER}
            net,_,m = checked(name,codec,a.device,a.source,FACTORY[a.source],STEPS)
            single = {k:test(net,codec,q,a.device) for k,q in books[seed].items()}
            net.double()
            result = {k:test(net,codec,q,a.device) for k,q in books[seed].items()}
            save_json(WORK/f"PWN_{a.source}_{name}_precise.json",dict(meta=m,cases=result,single=single),compact=True)
            print(clock(),a.source,name,"both name orders tested",flush=True)

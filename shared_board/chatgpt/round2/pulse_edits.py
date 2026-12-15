"""PWE. Transfer a changed name and picture between controlled histories."""
from pathlib import Path
import argparse
from collections import Counter
import itertools
import random
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json
from pulse_world import make as first,State,STEPS,NAMES,setup
from pulse_local import make as second
from world_units import Codec,world,source_id
from world_exam import checked,answer,pack,digest,clock

GROUPS = 192
PANELS = "ABU"
BITS = tuple(itertools.product(range(2),repeat=2))
QUESTIONS = ("What is my dog's name?","What is my cat's name?","What is my picture?","Draw my picture.")
MODES = ("full","opposite","links","cells","edit","linkedit","celledit","average","add")
OLD = tuple(p for p in world.PICTURES if p not in world.HELD)
NEW = tuple(sorted(world.HELD))
FACTORY = {"PW1":first,"PW1R":second}


def material(c,seed):
    assert world.PRACTICE_TURNS[1]<24 and len(NEW)==8 and len(OLD)==56
    rng = random.Random(623795+seed)
    # All eight held pictures equally often in each position, two distinct per pair.
    pairs = []
    for i in range(GROUPS//len(NEW)):
        row = rng.sample(NEW,len(NEW))
        step = 1+i%(len(NEW)-1)
        pairs.extend((p,row[(j+step)%len(NEW)]) for j,p in enumerate(row))
    rng.shuffle(pairs)
    for k in range(2):
        assert Counter(p[k] for p in pairs)=={p:GROUPS//8 for p in NEW}
    books = {p:[] for p in PANELS}
    for i,unseen in enumerate(pairs):
        dog,cat,*replace = rng.sample(world.tw.NAMES,4)
        initial,*correct = rng.sample(OLD,3)
        assert len(set(unseen))==2
        intro = [f"My dog's name is {dog}.",f"My cat's name is {cat}.",
                 f"My picture is {world.words(initial)}."]
        rng.shuffle(intro)
        distract = [rng.choice(world.tw.FILL)[0] for _ in range(14)]
        distract += [f"Draw {world.words(p)}." for p in rng.sample(OLD,4)]
        rng.shuffle(distract)
        last = [rng.choice(world.tw.FILL)[0]]
        for p in PANELS:
            for d,s in BITS:
                other = replace[d]
                shape = (unseen if p=="U" else correct)[s]
                assert (shape in world.HELD)==(p=="U")
                change = [f"No, my dog's name is {other}.",f"No, my picture is {world.words(shape)}."]
                if i%2:
                    change.reverse()
                middle = intro+change
                history = (middle+distract if p=="B" else distract+middle)+last
                assert len(history)==24 and all(history)
                target = [f"Your dog's name is {other}.",f"Your cat's name is {cat}.",
                          f"Your picture is {world.words(shape)}.",world.strokes(shape)]
                text = "".join(f"Q: {q}\nA: ?\n" for q in [*history,*QUESTIONS])
                verify = world.reread(text)
                assert len(verify)==28 and [y for _,y in verify[-4:]]==target
                books[p].append((history,[y+"\n" for y in target]))
    data = {}
    for p,rows in books.items():
        assert len({tuple(x) for x,y in rows})==4*GROUPS
        for i in range(0,len(rows),4):
            q,y = zip(*rows[i:i+4],strict=True)
            assert len({x[-1] for x in q})==1
            assert [len(set(a)) for a in zip(*y,strict=True)]==[2,1,2,2]
            for j,(d,s) in enumerate(BITS):
                assert y[j][0]==y[j^1][0]!=y[j^2][0]
                assert y[j][2:]==y[j^2][2:]!=y[j^1][2:]
                assert sum(len(set(col))>1 for col in zip(*q,strict=True))==2
        for i,(_,y) in enumerate(rows):
            assert y[:2]==books["A"][i][1][:2] and (p=="U" or y==books["A"][i][1])
            for line in y:
                assert c.decode(c.encode(line[:-1],True))==(line[:-1],True)
        x = torch.tensor([[c.question(q) for q in h] for h,y in rows])
        data[p] = dict(x=x,y=[v for _,ys in rows for v in ys],
                       inputs=source_id(repr(rows).encode()),example=rows[:4])
    return data


def combine(state):
    # Indices in each block of four correspond to 00 01 10 11.
    order = torch.arange(len(state.cells),device=state.cells.device)
    assert len(order)%4==0
    def swapped(k):
        return State(*(q.index_select(0,order^k) for q in state))
    opposite,x,y = (swapped(j) for j in (3,1,2))
    total = State(*(a+b for a,b in zip(x,y,strict=True)))
    edit = State(*((a-b).clamp(-1.,1.) for a,b in zip(total,opposite,strict=True)))
    result = dict(full=state,opposite=opposite,links=State(state.cells,opposite.links),
                  cells=State(opposite.cells,state.links),edit=edit,
                  linkedit=State(opposite.cells,edit.links),celledit=State(edit.cells,opposite.links),
                  average=State(*(a*.5 for a in total)),add=State(*(a.clamp(-1.,1.) for a in total)))
    assert tuple(result)==MODES
    return result


def list_hash(x):
    return digest(x._asdict())[:32]


@torch.inference_mode()
def evaluate(net,c,book,device,first_batch_only=False,observer=None):
    size = 48
    items = {key:[] for key in MODES}
    records = []
    q = torch.tensor([c.question(a) for a in QUESTIONS],device=device)
    p = net.physical()
    for i,batch in enumerate(book["x"].split(size)):
        assert len(batch)==size
        x = batch.to(device)
        _,state = net.listen(x,params=p)
        assert all(torch.isfinite(t).all() and (t.abs()<=1.000001).all() for t in state)
        stamp = list_hash(state)
        records.append(stamp)
        for key,v in combine(state).items():
            # The answering state is independent for each question. Nothing
            # measured here is fed to the next question or used to modify a fit.
            repeated = State(*(z.repeat_interleave(len(q),0) for z in v))
            request = q.repeat(size,1).unsqueeze(1)
            drive,_ = net.listen(request,repeated,p)
            words = net.reply(drive,p[2])[:,0]
            assert words.isfinite().all()
            if i==0 and key=="full":
                chain = torch.cat((x,request[::4]),1)
                direct = net(chain,params=p)[0][:,-1]
                if observer is None:
                    torch.testing.assert_close(words[::4],direct,atol=.0005,rtol=.003)
                else:
                    observer(words[::4],direct)
            items[key].extend(answer(c,v) for v in words.argmax(-1).tolist())
        assert list_hash(state)==stamp
        if first_batch_only:
            break
    count = len(items["full"])
    assert all(len(out)==count for out in items.values())
    assert all(a==items["full"][i^12] for i,a in enumerate(items["opposite"]))
    if not net.live:
        for j,k in (("links","full"),("cells","opposite"),("linkedit","opposite"),("celledit","edit")):
            assert items[j]==items[k]
    return dict(inputs=book["inputs"],states=records,answers={k:pack(v) for k,v in items.items()})


def verify(device):
    c = Codec()
    for s in "123":
        data = material(c,int(s))
    for factory in FACTORY.values():
        for a in "CFGP":
            net = factory(a+"3").to(device).eval()
            evaluate(net,c,data["U"],device,True)
    # With two independent additive changes the synthetic check must be exact.
    grid = torch.tensor([[0.,0.],[0.,.25],[.5,0.],[.5,.25]],device=device)
    trial = combine(State(grid,grid[:,:,None]))
    assert torch.equal(trial["edit"].cells,grid)
    assert torch.equal(trial["edit"].links,grid[:,:,None])
    assert not torch.equal(trial["average"].cells,grid)
    print("All histories, target reader, independent questions, permutations and linear check passed",device)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=(*NAMES,"check"))
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    a = p.parse_args()
    setup()
    if a.names==["check"]:
        verify(a.device)
    else:
        codec = Codec()
        memo = {}
        for name in a.names:
            seed = int(name[1])
            if seed not in memo:
                memo[seed] = material(codec,seed)
            net,_,m = checked(name,codec,a.device,a.source,FACTORY[a.source],STEPS)
            z = {k:evaluate(net,codec,b,a.device) for k,b in memo[seed].items()}
            save_json(WORK/f"PWE_{a.source}_{name}_result.json",dict(meta=m,panels=z),compact=True)
            print(clock(),a.source,name,"transfers recorded",flush=True)

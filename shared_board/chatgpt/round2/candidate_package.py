"""B1p. Package the last weights. No task evaluation or seed selection."""
from pathlib import Path
import sys
import argparse
import time
import numpy as np
import torch
from contextlib import contextmanager
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from candidate_model import Circuit,Desk,NAMES,MouseStream,encode,save_model
from contact_model import load
from contact_panel import tile
from lessons import WORK,load_json,save_json
from project import Spoken
from paper import step
from board_view import Board
from silent_night import digest,unchanged,fingerprint
from train import clock,setup
from visit_run import PACKAGE,ROOT

SCENES = ("buttons","paper","guide")
DURATION = 320
DIALOGUE = (3,4,2)


class Screens(Board):
    """Only screen pixels and position are observations of this world."""
    def __init__(self,device,case,seed):
        super().__init__(device)
        self.pos = torch.tensor([case["before"]["hand"]])
        xy = case["before"]["xy"]
        styles = case["before"]["styles"]
        data = np.zeros((128,128,3),np.uint8)
        for k,((x,y),s) in enumerate(zip(xy,styles)):
            block = tile(k,s)
            a,b = (q//2 for q in block.shape[:2])
            data[y-a:y+a+1,x-b:x+b+1] = block
        self.buttons = torch.tensor(data).float()[None]/255.
        self.prompts = [case["texts"][i] for i in [0,2,3,5,6,4,5,6,5]]
        self.seed = seed

    def episode(self,name):
        self.clear(name)
        if name=="guide":
            self.pending = True
            for i in range(92):
                self.add_point(13+i,35+self.seed*6+19*np.sin(.037*i+self.seed))
            self.pending = False
        return dict(buttons=self.prompts[:3],paper=self.prompts[3:7],guide=self.prompts[7:])[name]

    def image(self):
        if self.mode=="buttons":
            return self.buttons
        return super().image()


def shared(state,other):
    assert state._fields==other._fields[:-2]
    assert all(torch.equal(x,y) for x,y in zip(state,other))


@contextmanager
def tokens(model):
    original,emission = model.say,[]
    def compare(*a,**kw):
        result = original(*a,**kw)
        emission.extend(result[0].argmax(-1).reshape(-1).tolist())
        return result
    with patch.object(model,"say",compare):
        yield emission


def paper_copy(screen):
    return screen.image().clone()


def equal_path(master,regular,perturbed,case,seed,other):
    board = Screens(regular,case,seed)
    states = (regular,perturbed)
    st = master.net.start(1)
    prior = regular.snapshot()
    for action in (lambda:regular.hear("one "*17),lambda:regular.restore(other)):
        try:
            action()
            raise AssertionError("Invalid item accepted")
        except ValueError:
            pass
        shared(st,regular.state)
    regular.restore(prior)
    gen = torch.Generator().manual_seed(20171+seed)
    contact = 0
    body = []
    for which in SCENES:
        prompts = board.episode(which)
        # The cursor drawn over the guide depends on the previous actions.
        # Compare the underlying scene before the cursor is added.
        raw = board.guide if which=="guide" else board.image()
        body.append(fingerprint([prompts,digest({"pixels":raw})]))
        for text in prompts:
            saved = perturbed.state
            perturb = lambda t:torch.randn(t.shape,generator=gen)
            perturbed.state = saved._replace(gram=perturb(saved.gram),coactivity=perturb(saved.coactivity))
            screen = paper_copy(board)
            turn,_ = master.observe([text],st,screen)
            with tokens(master.net) as ref:
                words,done = master.generate(turn)
            assert ref
            st = turn.state
            for unit in states:
                with tokens(unit.network.net) as seen:
                    result = unit.hear(text,screen)
                assert result==(words[0],done["finished"][0]) and ref==seen
                shared(st,unit.state)
            assert not torch.equal(regular.state.gram,perturbed.state.gram)
        for j in range(DURATION):
            prior = board.pos.clone()
            screen = paper_copy(board)
            m,v,pen,st = master.advance(prior,st,screen)
            target = step(prior,m,v)
            for unit in states:
                a,b,z,trial = unit.network.advance(prior,unit.state,screen)
                assert torch.equal(m,a) and torch.equal(v,b) and torch.equal(pen,z)
                if unit is regular:
                    board.advance()
                    assert torch.equal(target,board.pos) and (pen.item()>0)==board.contact
                    contact += int(board.contact)
                else:
                    unit.state = trial
                shared(st,unit.state)
            if j==79:
                check = digest(regular.state._asdict())
                buf = regular.snapshot()
                regular.new()
                regular.restore(buf)
                assert digest(regular.state._asdict())==check
        assert not torch.equal(regular.state.gram,perturbed.state.gram)
    return dict(messages=len(board.prompts),ticks=board.ticks,contacts=contact,
                world=fingerprint(body),exact=True,resume=True,perturbed=True,rejected=True)


def benchmark(device,case,seed):
    # No reference, mocks, tracing, grading or secondary model in this loop.
    warm = Screens(device,case,seed)
    for which in SCENES:
        warm.hear(warm.episode(which)[0])
        warm.advance(16)
    device.new()
    desk = Screens(device,case,seed)
    stats = {}
    for which in SCENES:
        turns,times = [],[]
        for text in desk.episode(which):
            start = time.perf_counter_ns()
            desk.hear(text)
            turns.append(time.perf_counter_ns()-start)
        for _ in range(DURATION):
            start = time.perf_counter_ns()
            desk.advance()
            times.append(time.perf_counter_ns()-start)
        stats[which] = dict(messages=turns,ticks=times)
    return stats


@torch.inference_mode()
def package(name,c,source):
    assert name in NAMES
    first = clock()
    initial,meta = load(name,c,"cpu",source)
    base = MouseStream(initial,c)
    assert digest(initial.state_dict())==meta["model_hash"]
    assert meta==load_json(WORK/f"{source}_{name}_train.json")
    seed = int(name[1])
    current = Circuit(name[0],c,seed).eval()
    current.load_state_dict(initial.state_dict(),strict=True)
    item = encode(name,current,c)
    file = PACKAGE/f"{name}.pt"
    save_model(file,item)
    device,twin = Desk.open(file),Desk.open(file)
    assert device.id==twin.id==item["fingerprint"]
    assert all(torch.equal(v,device.network.net.state_dict()[k]) for k,v in initial.state_dict().items())
    assert not current.slow.any() and current.slow.numel()==139392
    assert meta["total"]==sum(p.numel() for p in current.parameters())
    fields = {k:v.numel() for k,v in device.state._asdict().items()}
    assert sum(fields.values())==meta["state"]+12288
    sample = load_json(ROOT/f"{seed}_key.json")[19]
    wrong,prior = load(("G" if name[0]=="C" else "C")+name[1],c,"cpu",source)
    foreign = Circuit(wrong.arm,c,seed)
    foreign.load_state_dict(wrong.state_dict(),strict=True)
    other = Desk(foreign,c,prior["name"],encode(prior["name"],foreign,c)["fingerprint"])
    info = equal_path(base,device,twin,sample,seed,other.snapshot())
    measurements = benchmark(Desk.open(file),sample,seed)
    data = dict(name=name,source=source,started=first,ended=clock(),model_hash=meta["model_hash"],
                identity=device.id[:32],frozen=unchanged(current)[:32],state=fields,
                parameters=meta["total"],file_bytes=file.stat().st_size,
                inputs=len(c.inp),lex=len(c.lex),checked=info,ns=measurements)
    save_json(WORK/f"B1_{name}_package_result.json",data)
    print(clock(),name,"package measured.",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--source",choices=("J2","J2R"),default="J2")
    args = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    for label in args.names:
        package(label,Spoken(load_json(WORK/"practice.json")),args.source)

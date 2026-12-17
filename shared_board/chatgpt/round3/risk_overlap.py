"""Check R3SAMPLE and R3SAMPLER optical practice overlap using exact pen codes.

An audit of the decision-contact practice split. A changed hard negative
can cross the nominal exclusion rule. Identify those cases separately.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import sample_world as world
from sample_cell import OUT,load,CODE,fingerprint
from sample_fit import ROWS
from risk_cell import SALTS,CODE as SECOND
from find_world import book
from guide_cell import unit
from canvas_report import write


def ids(x):
    return set(map(tuple,x.reshape(-1,6).tolist()))


def training(seed):
    first=set()
    all_seen=set()
    other=set()
    fn=world.paint
    def observe(codes,g):
        (first if codes.ndim==2 else other).update(ids(codes))
        all_seen.update(ids(codes))
        return fn(codes,g)
    proof=[]
    try:
        world.paint=observe
        for j in range(ROWS//96):
            proof.append(fingerprint(world.practice(826201+seed*100+j,96,j%4)))
    finally:
        world.paint=fn
    for kind in (CODE,SECOND):
        for letter in "CG":
            data=load(OUT/kind/(letter+"PE"+str(seed)+"_now_fit.json"))
            assert data["practice"]==proof
    return first,all_seen,other


def queries(s):
    w=world.make_case(s)[0].w
    shapes,library=book(True)
    gallery=w.events.pixels[::4,world.AT[2]].view(-1,15,3,15,3).transpose(1,2)
    value,index=(unit(world.dims(gallery).flatten(2))@library.T).max(-1)
    assert value.min()>.9999
    requested=w.targets[:,7,1]
    codes=shapes[index[torch.arange(len(requested))//4,requested]]
    assert torch.equal(codes,w.targets[:,7,-6:])
    return codes


def report():
    held=ids(world.pools("cpu",True)[0])
    rows=[]
    pairs=[(CODE,s) for s in world.SALTS]+[(SECOND,s) for s in SALTS]
    queries_by_salt={s:queries(s) for _,s in pairs}
    for seed in range(1,4):
        first,all_seen,other=training(seed)
        assert not held&first
        for code,s in pairs:
            q=queries_by_salt[s]
            match=[int(tuple(t) in all_seen) for t in q.tolist()]
            rows.append(dict(experiment=code,seed=seed,salt=s,
                 practice_goals=len(first),practice_total=len(all_seen),held_as_goal=len(first&held),
                 held_as_possible_negative=len(other&held),test_goals=len(ids(q)),rows=len(q),
                 same_goal=len(ids(q)&first),same_possible_negative=len(ids(q)&other),
                 repeated_rows=sum(match)))
            print(code,seed,s,sum(match),len(q))
    write(OUT/SECOND/"practice_overlap.csv",rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()

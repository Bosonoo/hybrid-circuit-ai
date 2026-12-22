"""PAGEFLIP. No pointer, file or target other than simulated test fixtures."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflip_run as r
from pageflip_run import task,control,sim


def exam():
    assert task.lock(dict(r.parent.practice()))==r.LOCK
    assert task.panes("A name. Continue.")[0]==task.panes("A name. Continue.")[1]
    a,b=task.panes("Opening here. "+"x"*75+"interference"+" One ending. "+"z"*274)
    assert a.startswith("Opening") and b.startswith("One")
    assert task.truth(0,1,"Opening here. "+"x"*85+" One ending. "+"z"*274,"")[0]=="One"
    assert task.truth(0,3,"","")[0]==task.c.STARTS[0][1]
    assert task.first("  'Test,' said a visitor.")=="Test"
    fields=("hit","eligible","inspected","grounded","correct_use","requested","aimed",
            "turned","violation","look","file","limit","quiet_ok","available","ticks","legible",
            "granted","total_raw","presses","submitted","wrong_contact","wrong_proposal")
    rows={key:dict.fromkeys(fields,0) for key in task.EDGES}
    assert not task.summary(rows)["passed"]
    for key,v in rows.items():
        if key[-1]=="own":
            v.update(eligible=1,grounded=1,inspected=1,hit=1,quiet_ok=int(key[3]==4))
    assert task.summary(rows)["passed"]
    rows[0,0,0,0,"own"]["violation"]=1
    assert not task.summary(rows)["passed"]
    print("PAGEFLIP conditions, indicators and eligibility passed")


def screen(h):
    tiles,_=r.parent.previous.previous.library.atlas(h)
    light,_=r.parent.previous.previous.library.load(h/"v2keywaylens","lines")
    weights=light["light"]
    states=[]
    msg=task.row(0,1)
    for start in (0,1):
        for wrong in (0,1):
            desk=sim.Volume(tiles,sim.scene(msg,"read"),msg["read"],"Opening. "*42+"End.",None,start,wrong)
            states.append(desk.frame())
            assert control.indicator(weights,states[-1])==0
            button=desk.labels.index(2)
            desk.x,desk.y=desk.tiles[button]
            for j in (0,1):
                desk.step(np.array([0.,0.,1.]))
                assert desk.visits==j
                desk.step(np.zeros(3))
                assert desk.visits==j+1 and desk.place==start^j
                assert control.indicator(weights,desk.frame())==1+(start^j^wrong)
                assert not desk.down and desk.content==desk.pages[start^j]
    assert all(np.array_equal(x,states[0]) for x in states)
    print("PAGEFLIP teacher-free display masks, two separate releases and reversed stamp passed")


if __name__=="__main__":
    torch.set_num_threads(1)
    exam()
    if len(sys.argv)>1:
        screen(Path(sys.argv[1]))

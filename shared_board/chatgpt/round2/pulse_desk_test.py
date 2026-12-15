"""PWa. Observe only. Run all checks without opening, replacing or saving a live visit."""
from pathlib import Path
import argparse
import tempfile
import shutil
from types import SimpleNamespace
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_desk import Listener,Scope,Session,Tick,contributions,tk,make,TAG,NAMES,WORK,setup
from world_restart import save_live,digest,state_hash
from world_text import SAMPLE,Codec,restart_cases,restore
from lessons import load_json,save_json


def synthetic():
    a = torch.tensor([[.1,.5,-.3,-.3],[-.38,.2,.22,.22]])
    # Check a counterexample of each polarity on separate rows.
    for i in (0,1):
        own,j,top,others = contributions(a,i)
        assert top*(top+others)<0 and abs(own+top+others-float(a[i].sum()))<1.e-6
        assert j==1-i


def same(x,y):
    assert all(torch.equal(a,b) for a,b in zip(x,y,strict=True))


def display(n,folder):
    root = tk.Tk()
    root.withdraw()
    try:
        view = Listener(n,folder,enable=False)
        win = Scope(root,view)
        win.ask.insert(0,SAMPLE[0])
        win.send()
        root.update_idletasks()
        assert win.app.ticks
        before = state_hash(view.state)
        for t in range(4):
            win.tick(t)
            for width,height in ((275,224),(405,394),(601,575)):
                win.render(width,height)
                x,y,dx,dy,m = win.box
                j = m-1
                pos = SimpleNamespace(x=x+(j%10+.5)*dx,y=y+(j//10+.5)*dy)
                win.select_cell(pos)
                assert win.cell==j
                win.render(width,height)
                boxes = [win.view.bbox(k) for k in win.view.find_all()]
                assert all(b[0]>=0 and b[1]>=0 and b[2]<=width+1 and b[3]<=height+1 for b in boxes),(
                    width,height,[b for b in boxes if b[0]<0 or b[1]<0 or b[2]>width+1 or b[3]>height+1][:3])
        for desired in (False,True):
            win.opened.set(desired)
            win.toggle()
            root.update_idletasks()
            assert bool(win.container.grid_info())==desired
            assert state_hash(view.state)==before
        win.cancel()
        view.clear()
        win.redraw()
        assert not view.ticks and win.box is None
    finally:
        root.destroy()


@torch.inference_mode()
def follow(name,folder,lines,pause=False):
    ref = Session(TAG,name,folder,False,make)
    seen = Listener(name,folder,enable=pause)
    assert not seen.loaded
    history = []
    peak = 0.
    watched = 0
    out = []
    assert digest(ref.net.state_dict())==digest(seen.net.state_dict())
    for i,line in enumerate(lines):
        if pause and i==7:
            seen = Listener(name,folder)
            assert seen.loaded and not seen.ticks
            same(seen.state,ref.state)
        v = ref.state.cells[0]
        ordinary,observed = ref.respond(line),seen.respond(line)
        assert ordinary==observed
        same(ref.state,seen.state)
        assert len(seen.ticks)==4 and "step" not in seen.net.__dict__
        for j,t in enumerate(seen.ticks):
            assert torch.equal(t.before,v)
            v = t.after
            if name[0] in "CF":
                assert t.signals.shape==(80,80)
                if j>0:
                    assert not t.inputs.any()
                peak = max(peak,float((t.reconstruct()-t.after).abs().max()))
                assert peak<=1.e-5
                for r in range(len(v)):
                    own,idx,top,rest = contributions(t.signals,r)
                    assert idx!=r
                    rebuilt = t.keep[r]*t.before[r]+(1.-t.keep[r])*(t.inputs[r]+own+top+rest)
                    peak = max(peak,abs(float(rebuilt-t.after[r])))
                assert peak<=1.e-5
                watched += len(v)
            else:
                assert t.inputs is t.signals is t.keep is None
        assert torch.equal(v,seen.state.cells[0])
        out.append(observed[0])
        history.append(state_hash(seen.state))
    return dict(history=history,replies=out,checked=watched,max_error=peak)


def run(name,rows,real):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        path = folder/(name+".pt")
        if real:
            shutil.copyfile(WORK/"preview"/TAG/path.name,path)
        else:
            m = make(name).eval()
            save_live(path,name,m,Codec(),m.rest(2))
        display(name,folder)
        visit = follow(name,folder,SAMPLE,True)
        extra = follow(name,folder,rows)
        if real:
            record = load_json(WORK/f"{TAG}_{name}_evening.json")
            assert visit["replies"]==restore(record["first"])[:7]+restore(record["second"])[:6]
            assert digest(Session(TAG,name,folder,False,make).net.state_dict())==record["model"]
            save_json(WORK/f"PWa_{name}_result.json",dict(name=name,tag=TAG,model=record["model"],panel=visit,
                      extra=extra,ui=True,matched=True,reopened=True))
    print(name,"observed all steps, replies and resume matched",visit["checked"],visit["max_error"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--real",action="store_true")
    opt = p.parse_args()
    setup()
    synthetic()
    first,second,_ = restart_cases(Codec())[1]
    for name in NAMES:
        run(name,list(first)+list(second),opt.real)

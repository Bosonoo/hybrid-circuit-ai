"""PWb. Check software on real visits in isolated storage."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import shutil
import math
import tempfile
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wire_desk import WireListener,WireScope,WireTick,FACTORIES,WORK,NAMES,setup,tk
from pulse_desk_test import same,digest,state_hash,Session,SAMPLE,Codec,restart_cases,restore
from world_restart import save_live
from lessons import load_json,save_json


def panel(tag,n,folder):
    root = tk.Tk()
    root.withdraw()
    try:
        seen = WireListener(n,folder,tag=tag)
        w = WireScope(root,seen)
        assert (w.sources is not None)==(n[0] in "CF")
        w.ask.insert(0,SAMPLE[0])
        w.send()
        root.update_idletasks()
        before = state_hash(seen.state)
        for i in range(4):
            w.tick(i)
            for width,height in ((275,224),(405,394),(601,575)):
                w.render(width,height)
                x,y,dx,dy,m = w.box
                j = m-1
                w.select_cell(SimpleNamespace(x=x+(j%10+.5)*dx,y=y+(j//10+.5)*dy))
                assert w.cell==j
                for src in ([-1,0,25,j,-2] if w.sources is not None else [-2]):
                    if w.sources is not None:
                        w.sources.current(src+2)
                        w.pick()
                        assert seen.view.source==src
                    w.render(width,height)
                    boxes = [w.view.bbox(k) for k in w.view.find_all()]
                    bad = [b for b in boxes if b[0]<0 or b[1]<0 or b[2]>width+1 or b[3]>height+1]
                    assert not bad,(n,i,width,height,src,bad)
                    expected = seen.ticks[i].show(j)
                    actual = [w.view.itemcget(k,"text") for k in w.view.find_all() if w.view.type(k)=="text"]
                    assert actual[-len(expected):]==expected
                    if src!=-2:
                        source = seen.ticks[i].wire(j)[0]
                        assert expected[0].startswith(f"From {source+1:02} to {j+1:02}")
        for desired in (False,True):
            w.opened.set(desired)
            w.toggle()
            root.update_idletasks()
            assert bool(w.container.grid_info())==desired and state_hash(seen.state)==before
        w.cancel()
        seen.clear()
        w.redraw()
        assert not seen.ticks and w.box is None
    finally:
        root.destroy()


def inspect(t,core):
    # Independent scalar identities, evaluated as double precision arrays.
    peak = 0.
    def close(a,b):
        nonlocal peak
        error = float((a.double()-b.double()).abs().max())
        assert error<=1.e-5,error
        peak = max(peak,error)
    v = t.before.double()
    x = t.sensor.double()
    div = core.divider.double().sigmoid()
    keep = core.clock.double().sigmoid()
    w = core.weight.double().tanh()
    fraction = core.area.double().softmax(1)*div[:,None]
    coeff = w if t.old is None else w+(1-w.abs())*t.old.double()
    out = torch.tanh(v*(2+15*core.gain.double().sigmoid()))
    signals = fraction*coeff*out
    close(t.sent,out)
    close(t.coeff,fraction*coeff)
    close(t.signals,signals)
    close(t.inputs,x*(1-div))
    close(t.keep,keep)
    target = x*(1-div)+signals.sum(1)
    close(t.after,v+(target-v)*(1-keep))
    if t.old is not None:
        u = torch.tanh(4*(target-v))
        if hasattr(core,"sensitivity"):
            features = torch.stack((torch.ones_like(v),x,x.abs(),out,u,u.abs()))
            scale = (features*core.sensitivity.double()).sum(0)
            u = u*1.5/(1+.5*torch.exp(-scale))
        event = torch.outer(u,u)*.42
        close(t.new,t.old.double()*.995*(1-event.abs())+event)
    else:
        assert t.new is None and not core.remember
    t.view.source = -1
    for j in range(len(v)):
        i,top,rest = t.wire(j)
        row = t.signals[j].clone()
        row[j] = 0
        assert j!=i and abs(top)==float(row.abs().max())
        assert abs(top+rest-float(row.double().sum()))<=1.e-5
    t.view.source = -2
    return peak


def follow(n,folder,tag,lines,resume):
    seen = WireListener(n,folder,resume,tag)
    ref = Session(tag,n,folder,False,FACTORIES[tag])
    assert not seen.loaded and digest(seen.net.state_dict())==digest(ref.net.state_dict())
    history = []
    replies = []
    checked = 0
    peak = 0.
    for i,line in enumerate(lines):
        if resume and i==7:
            seen = WireListener(n,folder,True,tag)
            assert seen.loaded and not seen.ticks
            same(seen.state,ref.state)
        v,m = ref.state.cells[0],ref.state.links[0]
        ordinary = ref.respond(line)
        observed = seen.respond(line)
        assert observed==ordinary
        same(seen.state,ref.state)
        assert len(seen.ticks)==4 and "step" not in seen.net.pulsecore.__dict__
        for j,t in enumerate(seen.ticks):
            assert torch.equal(v,t.before)
            if n[0] in "CF":
                assert isinstance(t,WireTick) and (j==0 or not t.sensor.any())
                if n[0]=="C":
                    assert torch.equal(t.old,m)
                    m = t.new
                else:
                    assert t.old is None
                peak = max(peak,inspect(t,ref.net.pulsecore))
                checked += t.signals.numel()
            else:
                assert not isinstance(t,WireTick) and "GRU hidden value" in t.show(0)
            v = t.after
        assert torch.equal(v,ref.state.cells[0])
        if n[0]=="C":
            assert torch.equal(m,ref.state.links[0])
        history.append(state_hash(seen.state))
        replies.append(observed[0])
    return dict(history=history,replies=replies,links=checked,max_error=peak)


@torch.inference_mode()
def run(n,tag,real):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        path = folder/(n+".pt")
        if real:
            shutil.copyfile(WORK/"preview"/tag/path.name,path)
        else:
            net = FACTORIES[tag](n).eval()
            save_live(path,n,net,Codec(),net.rest(2))
        panel(tag,n,folder)
        a,b,_ = restart_cases(Codec())[1]
        visit = follow(n,folder,tag,SAMPLE,True)
        extra = follow(n,folder,tag,list(a)+list(b),False)
        if real:
            record = load_json(WORK/f"{tag}_{n}_evening.json")
            assert visit["replies"]==restore(record["first"])[:7]+restore(record["second"])[:6]
            assert digest(Session(tag,n,folder,False,FACTORIES[tag]).net.state_dict())==record["model"]
            save_json(WORK/f"PWb_{tag}_{n}_result.json",
                      dict(name=n,tag=tag,model=record["model"],panel=visit,
                           extra=extra,ui=True,matched=True,reopened=True))
        print(tag,n,"ok",visit["links"]+extra["links"],max(visit["max_error"],extra["max_error"]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--real",action="store_true")
    p.add_argument("--model",choices=FACTORIES,nargs="+",default=tuple(FACTORIES))
    a = p.parse_args()
    setup()
    for tag in a.model:
        for n in NAMES:
            run(n,tag,a.real)

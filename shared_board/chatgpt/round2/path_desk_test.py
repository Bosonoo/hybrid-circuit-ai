"""CPa. Validate both interactive views against the archived observations."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from path_desk import Window,tk,codes_at,SCREENS
from path_run import Instrument,stories,CONFIG,votes,VOTES,NAMES,PANELS,mixed_signals
from chain_pulse_fit import initial,digest
from chain_switch_test import metadata
from lessons import WORK,HERE,load_json,save_json
from cascade_test import clock


def geometry(w):
    w.root.update_idletasks()
    assert w.error is None,w.error
    assert w.w>=870 and w.h>=390,(w.w,w.h)
    assert len(w.text_boxes)>26
    for j,(a,(x,y,r,b)) in enumerate(w.text_boxes):
        assert 0<=x<r<=w.w and 0<=y<b<=w.h,(a,x,y,r,b,w.h)
        for c,(s,t,u,v) in w.text_boxes[:j]:
            assert min(u,r)<=max(s,x) or min(b,v)<=max(y,t),(a,c,(x,y,r,b),(s,t,u,v),w.w,w.h)
    for row in (w.top,w.bar,w.bottom):
        assert row.winfo_reqwidth()<=row.winfo_width(),(row,row.winfo_reqwidth(),row.winfo_width())
    for row in (w.bar,w.controls,w.loud,w.mode2,w.switch):
        if row.winfo_ismapped():
            for widget in row.winfo_children():
                if widget.winfo_ismapped():
                    assert widget.winfo_width()>=widget.winfo_reqwidth()
    return len(w.text_boxes)


def screens(engine):
    host = tk.Tk()
    host.withdraw()
    root = tk.Toplevel(host)
    root.overrideredirect(True)
    root.attributes("-alpha",0.)
    counts = []
    try:
        w = Window(root,engine)
        for width,height in SCREENS:
            root.geometry(f"{width}x{height}+0+0")
            root.update()
            assert root.winfo_width()==width and root.winfo_height()==height
            w.tab(0)
            w.reset()
            trial = [geometry(w)]
            w.back.invoke()
            assert w.case[0]==96
            w.next.invoke()
            assert w.case[0]==1
            w.ask[1].invoke()
            assert w.query==1
            for j in range(3):
                w.legs[j].invoke()
                w.switches[j].invoke()
                assert w.flip==(2<<j)-1 and w.layer==j
                trial.append(geometry(w))
            w.reverse.invoke()
            assert w.order=="r"
            w.act(SimpleNamespace(x=85,y=w.h*.41*.43))
            assert w.query==0
            trial.append(geometry(w))
            w.modes[1].invoke()
            w.back.invoke()
            assert w.case[1]==192
            for j,k in enumerate(PANELS):
                w.picker.current(j)
                w.pick()
                assert w.cluster==k
                for x in range(3):
                    w.splitters[x].invoke()
                    w.ratios[x].invoke()
                    assert w.variant==x
                    trial.append(geometry(w))
            for z in (0,17,52,99,120):
                w.level.set(z)
                w.slide()
                assert w.cache[-1]==z
                trial.append(geometry(w))
            w.next.invoke()
            assert w.case[1]==1
            w.reset()
            assert w.flip==w.query==w.variant==0 and w.level.get()==65
            counts.append(trial)
    finally:
        host.destroy()
    return counts


def dry():
    # No model packages for this fixture.
    engine = Instrument.__new__(Instrument)
    engine.name,engine.seed = "C1",1
    engine.net = initial("C",1).eval()
    engine.history = {o:stories(1,3,o) for o in "fr"}
    engine.banks = {k:votes(1,k) for k in CONFIG}
    print("Synthetic text counts",list(map(sum,screens(engine))))
    for a in "CFGP":
        engine.net = initial(a,1).eval()
        for o in "fr":
            v = engine.select(96,o,7)
            check_route(v,7,o)
        check_unlisted(engine,3)
    print("Untrained paths, free mixtures, hidden windows passed")


def check_route(v,flip,o):
    for q in (0,1):
        order = v["positions"][q]
        assert list(order//2)==([0,1,2] if o=="f" else [2,1,0])
        # Displayed labels must identify the same physical statement when the
        # question is changed. Correct endpoint comes only from the input.
        seq = codes_at(q,flip)
        assert all(seq[j+1]==seq[j]^((flip>>j)&1) for j in range(3))
        assert v["goal"][0]!=v["goal"][1]
        assert np.isfinite(v["power"][q]).all()


def tally(answer,ref):
    expected = np.asarray([int(c) for c in ref],np.int64)
    assert expected.shape==answer.shape
    return int(np.sum(answer==expected)),int(answer.size)


def compare_paths(engine,o,ref):
    t = engine.history[o]
    assert all(ref[k]==v for k,v in metadata(t).items())
    keep = {}
    for case in range(1,97):
        physical = {}
        ends = {}
        for flip in range(8):
            v = engine.select(case,o,flip)
            check_route(v,flip,o)
            for q in (0,1):
                seq = codes_at(q,flip)
                for j,a in enumerate(seq[:3]):
                    num = int(v["positions"][q,j])
                    assert physical.setdefault((j,a),num)==num
                assert ends.setdefault(seq[3],v["goal"][q])==v["goal"][q]
            assert len(physical)==6 and len(set(physical.values()))==6
            for key in v:
                keep.setdefault(key,[]).append(v[key])
    full = {k:np.concatenate(seq) for k,seq in keep.items()}
    a,b = full["power"].transpose(2,1,0)
    win = (b>a)*1+2*(a==b)
    stats = {}
    for k in ("ordinary","clamp"):
        stats[k] = tally(full[k],ref["answer"][k])
    for j in range(3):
        stats["route"+str(j)] = tally(full["positions"][:,j]%2,ref["route"][j])
        stats["strength"+str(j)] = tally(win[j],ref["win"][j])
        for side in (0,1):
            key = f"{j+1}-{side}"
            stats[key] = tally(full["cuts"][:,j,side],ref["answer"][key])
    stats["goal"] = tally(full["goal"],ref["gold"])
    return stats


def compare_votes(engine,k,ref):
    base,signals,meta,values = engine.banks[k]
    assert all(ref[a]==b for a,b in meta.items())
    keep = {}
    for case in range(1,193):
        ix = slice(3*(case-1),3*case)
        for level,mark in zip((40,65,80),"lph"):
            v = engine.mix(case,k,level)
            assert np.array_equal(v["colours"],values[ix])
            for j,cue in enumerate(VOTES):
                if j<4 and mark!="l":
                    continue
                key = cue if j<4 else mark+cue
                keep.setdefault(key,[]).append(v["answer"][j])
    assert set(keep)==set(ref["answers"])
    return {key:tally(np.concatenate(a),ref["answers"][key]) for key,a in keep.items()}


@torch.inference_mode()
def check_unlisted(engine,case):
    peak,maximum,matched,count = 0.,0.,0,0
    ix = slice(3*(case-1),3*case)
    for k,(t,signals,_,_) in engine.banks.items():
        for level in (0,17,52,99,120):
            mix = engine.mix(case,k,level)
            pulse = mixed_signals(signals,level,ix)
            peak = max(peak,float(np.max(np.abs(np.linalg.norm(pulse,axis=-1)-1))))
            assert peak<1e-6
            for j,row in enumerate(pulse):
                x = t.x[:,ix].copy()
                x[t.start] = row
                direct = engine.net(torch.from_numpy(x))
                other = torch.from_numpy(mix["scores"][j])
                maximum = max(maximum,float((direct-other).abs().max()))
                torch.testing.assert_close(direct,other,atol=.00015,rtol=.0006)
                matched += int((direct.argmax(-1).numpy()==mix["answer"][j]).sum())
                count += 3
    return dict(norm_error=peak,score_error=maximum,matched=matched,count=count)


def evaluate(n):
    engine = Instrument(n)
    start = digest(engine.net.state_dict())
    assert start==engine.meta["model_hash"]
    def read(tag):
        evidence = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")
        assert evidence["meta"]==engine.meta
        return evidence["panels"]
    recorded,joint = read("CPB"),read("CPJ")
    ui = screens(engine)
    tests = {o:compare_paths(engine,o,recorded["3"+o]) for o in "fr"}
    choices = {k:compare_votes(engine,k,joint[k]) for k in CONFIG}
    free = check_unlisted(engine,7*engine.seed)
    assert digest(engine.net.state_dict())==start
    record = dict(name=n,model_hash=start,tests=tests,votes=choices,free=free,ui=ui)
    save_json(WORK/f"CPa_{n}_result.json",record,compact=True)
    print(clock(),n,"viewer checked",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=("check",*NAMES))
    args = ap.parse_args()
    if args.names==["check"]:
        dry()
    else:
        for n in args.names:
            evaluate(n)

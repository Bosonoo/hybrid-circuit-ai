"""Functional case replay for the independent POCKETDESK application. No OS input."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pocketdesk_loop as live
from streetcar_cases import cases
from streetcar_reel import original,records


def check(h):
    start=time.monotonic()
    live.setup()
    trial=live.Trial(live.verify(h))
    book=records(h,live.START)
    def sealed(j):
        key="split0",j
        return original(h,1,*key,book[key])["turns"]
    samples=cases(1,"split0")
    assert all(live.layout(k)==samples[j]["turns"][k][2]for j in (0,2)for k in range(4))
    def one(j,k):
        expected=sealed(j)[k]
        scenes=[]
        def view(w,image):
            assert image.shape==(450,800,3)
            scenes.append((w.time,w.applied,w.down))
        actual,elapsed=trial.post(samples[j]["turns"][k][1],view,lambda:False)
        for name in expected:
            if name!="snapshot":assert expected[name]==actual[name],(j,k,name)
        assert len(scenes)==expected["ticks"]
        assert all(scenes[a][0]+1==scenes[a+1][0]for a in range(len(scenes)-1))
        assert trial.n==k+1 and trial.last is not None
        assert expected["up"]and not expected["pending"]
        print("POCKETDESK",j,k,actual["ticks"],actual["applied"],actual["state"][:12],
              round(elapsed,2),flush=True)
        return live.fingerprint_arrays(trial.last)
    for key in (0,2):
        trial=live.Trial((trial.actor,trial.pixels))
        for k in range(4):one(key,k)
    trial.clear()
    for s in ("","\t","A"*257,"Hello\nHi","?","x "*78,"\u03bb"):
        try:trial.post(s,None,lambda:False)
        except live.Unsupported:pass
        else:raise AssertionError("unsupported input admitted")
        assert trial.n==0 and trial.last is None
    one(0,0)
    held=trial.keep()
    assert held==trial.recall()
    one(0,1)
    before=live.fingerprint_arrays(trial.last)
    tap=[]
    def interrupt(w,image):
        if w.down:tap.append(w)
    try:trial.post(samples[0]["turns"][2][1],interrupt,lambda:bool(tap))
    except live.Stopped:pass
    else:raise AssertionError("stop missed")
    assert len(tap)==1 and not tap[0].down and not tap[0].pending
    assert live.fingerprint_arrays(trial.last)==before and trial.n==2
    one(0,2)
    assert held==trial.recall()and trial.n==1
    for k in (1,2,3):one(2,k)
    assert live.model.fingerprint(trial.actor.author.net.state_dict())==live.MODEL
    assert held==trial.recall()
    trial.clear()
    assert trial.n==0 and trial.kept is None and trial.last is None
    print("POCKETDESK read, silent, interrupted, branched and delivered. Seconds",round(time.monotonic()-start,2))


if __name__=="__main__":
    try:
        check(Path(sys.argv[1]))
    except KeyboardInterrupt:
        raise SystemExit(1)

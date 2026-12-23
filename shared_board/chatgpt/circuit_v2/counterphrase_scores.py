"""Export checks on changed sequence order with a shared first phrase."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import counterphrase_run as r
from counterphrase_run import w
from counterphrase_totals import compute
H=report.DATA


def study(t,i):
    p=Path(f"v2counterphrase{i}")
    if not (H/p/"replay.json").exists():return
    x=report.read(p/"exam.json")
    y=report.read(p/"replay.json")
    z=x["proof"]
    assert y["proof"]==z and z["files"]==r.files()and z["seed"]==i
    earlier=Path(f"v2carrytone{i}")
    assert z["parent"]==w.digest(H/earlier/"replay.json")
    src=report.read(earlier/"replay.json")["proof"]
    assert src["files"]==r.old.scripts()
    pictures=report.read(p/"frames.json")
    assert z["deck"]==w.digest(H/p/"frames.json")
    t["studies"].append(dict(seed=i,input=z["input"],images=z["deck"],parent=z["parent"],
           files=w.stamp(z["files"]),exam=w.digest(H/p/"exam.json"),replay=w.digest(H/p/"replay.json"),
           seconds=x["seconds"],again=y["seconds"]))
    for j,(row,case) in enumerate(zip(pictures,r.cases.check(),strict=True)):
        assert (j,*case[:-1],len(case[-1]))==tuple(row[k]for k in
               ("row","lead","j","n","span","pos","y","glyphs"))
        t["pictures"].append(dict(seed=i,**row))
    for k in r.KINDS:
        for a in r.ARMS:
            name=k+"_"+a
            file=p/(name+".json")
            q=report.read(file)
            prior=report.read(earlier/(name+".json"))
            assert z["sets"][name]==w.digest(H/file)
            assert q["prior"]==src["sets"][name]==w.digest(H/earlier/(name+".json"))
            assert q["weights"]==prior["weights"]and 0<=q["compare"]<r.old.LIMIT and 0<=q["serial"]<r.old.LIMIT
            key=dict(seed=i,kind=k,arm=a)
            t["proofs"].append(dict(**key,trained=q["weights"],record=z["sets"][name],
                prior=q["prior"],serial=q["serial"],compare=q["compare"]))
            for pic,logits,stop in zip(pictures,q["outputs"],q["stop"],strict=True):
                t["votes"].append(dict(**key,row=pic["row"],silent=logits[0],answer=logits[1],
                                             story=logits[2],stop=stop))
    compute(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),1100):
            report.output(f"counterphrase_{k}_{j//1100+1:02d}.csv",v[j:j+1100])
    print("COUNTERPHRASE",{n:len(x)for n,x in t.items()})


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()

"""FIELDKIT. Re-score anonymous outputs after a confirmed second process.

python -I -B fieldkit_scores.py INPUTS TRIALS
Regenerate all hidden truths separately from the writer.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_read as f
import fieldkit_grade as g
from fieldkit_read import c
from test_fieldkit_public import recount
from understory_scores import sha,stamp,both,load,Tokenizer,b
import report


def emit(home,out):
    cases=c.cases()
    assert c.check(cases)==f.FIXED
    assert c.stamp(c.stimuli(cases,b.encoder(home)))==f.INPUTS
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    runs,items,summary=[],[],[]
    for i in (1,2,3):
        d=out/f"v2fieldkit{i}"
        if not(d/"repeat.json").exists():continue
        prior=both(out/f"v2pilotlight{i}")[0]
        x,seconds,heat=both(d)
        assert x["ref"]==prior["ref"]and stamp(prior)==x["pilot"] and prior["scripts"]==f.p.code()
        assert x["ref"]["seed"]==i and x["ref"]["split"]=="whole"
        assert x["scripts"]==f.scripts()and x["cases"]==f.FIXED and x["signals"]==f.INPUTS
        assert x["clock"]==prior["clock"]and sha(d/"tapes.json")==x["tapes"]
        legal=load(home/f"v2seafoldcourse{i}/queries.json")["legal"]
        assert stamp(legal)==x["mask"]==prior["mask"]
        data=load(d/"tapes.json")
        results=g.grade(cases,data,tok,legal)
        assert results==x["rows"]
        peak=max(load(d/(which+".json"))["peak"]for which in ("exam","repeat"))
        runs.append(dict(seed=i,signals=f.INPUTS,cases=f.FIXED,writer=x["ref"]["whole"],exam=sha(d/"exam.json"),
                         repeat=sha(d/"repeat.json"),tape=x["tapes"],scripts=stamp(x["scripts"]),
                         seconds=seconds,heat=heat,memory=peak,steps=x["steps"],mask=x["mask"],prior=x["pilot"]))
        items.extend(dict(seed=i,**q)for q in results)
        for r in recount(results):
            summary.append(dict(seed=i,**r))
            print(i,*[r[k]for k in ("mode","person","device","verb","result","direct","form","role","event",
                                    "grounded","quiet","active","complete","mechanism_pairs","grounded_pairs",
                                    "event_sets","link","transfer")])
    assert runs
    for name,t in dict(runs=runs,items=items,summary=summary).items():
        for j in range(0,len(t),384):report.output(f"fieldkit_{name}_{j//384+1:03d}.csv",t[j:j+384])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))

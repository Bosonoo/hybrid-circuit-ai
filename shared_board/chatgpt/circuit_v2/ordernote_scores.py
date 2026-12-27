"""ORDERNOTE. Re-score anonymous outputs after a confirmed second process.

python -I -B ordernote_scores.py INPUTS TRIALS
Regenerate all hidden truths separately from the writer.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ordernote_read as f
import ordernote_grade as g
from ordernote_read import c
from test_ordernote_public import recount
from understory_scores import sha,stamp,both,load,Tokenizer,b
import report


def emit(home,out):
    cases,packets=f.build.make(b.encoder(home))
    assert c.stamp(cases)==f.FIXED and c.stamp(packets)==f.INPUTS
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    runs,items,summary,changes,decisions=[],[],[],[],[]
    for i in (1,2,3):
        d=out/f"v2ordernote{i}"
        if not(d/"repeat.json").exists():continue
        prior=both(out/f"v2fieldkit{i}")[0]
        x,seconds,heat=both(d)
        assert x["ref"]==prior["ref"]and stamp(prior)==x["source_record"] and prior["scripts"]==f.source_reader.scripts()
        assert x["ref"]["seed"]==i and x["ref"]["split"]=="whole"
        assert x["scripts"]==f.scripts()and x["cases"]==f.FIXED and x["signals"]==f.INPUTS
        assert x["clock"]==prior["clock"]and sha(d/"tapes.json")==x["tapes"]
        legal=load(home/f"v2seafoldcourse{i}/queries.json")["legal"]
        assert stamp(legal)==x["mask"]==prior["mask"]
        data=load(d/"tapes.json")
        base=out/f"v2fieldkit{i}"/"tapes.json"
        assert sha(base)==prior["tapes"]
        g.reproduce(data,load(base))
        results=g.grade(cases,data,tok,legal)
        assert results==x["rows"]
        peak=max(load(d/(which+".json"))["peak"]for which in ("exam","repeat"))
        runs.append(dict(seed=i,signals=f.INPUTS,cases=f.FIXED,writer=x["ref"]["whole"],exam=sha(d/"exam.json"),
                         repeat=sha(d/"repeat.json"),tape=x["tapes"],scripts=stamp(x["scripts"]),
                         seconds=seconds,heat=heat,memory=peak,steps=x["steps"],mask=x["mask"],prior=x["source_record"]))
        items.extend(dict(seed=i,**q)for q in results)
        counts,moves,gates=recount(results)
        for table,part in ((summary,counts),(changes,moves),(decisions,gates)):
            table.extend(dict(seed=i,**r)for r in part)
        for r in counts:
            print(i,*[r[k]for k in ("mode","person","both","device","verb","result","quiet")])
        print(gates[0])
    assert runs
    for name,t in dict(runs=runs,items=items,summary=summary,changes=changes,decisions=decisions).items():
        for j in range(0,len(t),576):report.output(f"ordernote_{name}_{j//576+1:03d}.csv",t[j:j+576])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))

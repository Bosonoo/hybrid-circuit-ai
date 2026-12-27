"""Reopen both independent receipts and full private outputs, emit categorical rows."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from education_scores import report
from redress_frozen import w,sw,asks,replay,methods,paths,MODE
from redress_final import checked_source,methods as final_methods
from test_redress_public import proof,comparison,outcomes,LABELS


def emit(src,out):
    t=defaultdict(list)
    assert MODE==LABELS
    for i,who in [(1,"instruction_following"),(1,"bluelift"),(1,"parent"),(2,"parent"),(3,"parent")]:
        loc=paths(out,i,who)
        if not (loc/"repeat.json").is_file():continue
        inp,mask,tok=asks(src,i)
        _,old,writer,mark=checked_source(src,out,i,who)
        raw=loc/"raw.json"
        first,second=loc/"exam.json",loc/"repeat.json"
        a,b=w.read(first),w.read(second)
        k=a["proof"]
        assert k==b["proof"] and k["file"]==w.digest(raw)
        version=final_methods if who=="bluelift"else methods
        assert k["data"]==dict(source=mark,writer=writer,i=i,origin=who,code=version(),
                    input=w.stamp([inp,mask]),modes=list(MODE),original=w.stamp(old))
        stats,flags=replay(w.read(raw),old,mask,tok,i)
        assert stats==k["score"] and all(v["heat"]<86 and 0<v["seconds"]<7200 for v in (a,b))
        entries=[]
        for j in range(384):
            row=dict(seed=i,origin=who,case=j//2,delay=j%2)
            seen=[]
            for mode in MODE:
                part=flags[mode]
                # swatchbook_grade emits batch, delay, request, row.
                setrows=[part[(row["case"]//12)*120+60*row["delay"]+12*q+row["case"]%12]
                         for q in range(5)]
                assert all(z["case"]==row["case"] and z["delay"]==row["delay"] and
                           z["ask"]==sw.p.QUESTIONS[n]for n,z in enumerate(setrows))
                assert all(z[q]==setrows[0][q]for z in setrows for q in ("hello","name","pause"))
                seen.extend(z["trace"]for z in setrows)
                row[mode]="x"+"".join(str(v)for v in [*[setrows[0][q]for q in ("hello","name","pause")],
                                                         *[z["result"]for z in setrows]])
            entries.append(dict(**row,trace=w.stamp(seen)))
        panels=outcomes(entries)
        for q in panels:
            panel,=[v for v in stats[q["arm"]]["counts"] if v["style"]==q["style"]and v["delay"]==q["delay"]]
            assert all(q[k]==v for k,v in panel.items())
        t["items"]+=entries
        t["runs"].append(dict(seed=i,origin=who,match=1,ticks=k["ticks"],source=mark,writer=writer,
                         tape=k["file"],trace=sw.p.b.digest(entries),first=w.digest(first),second=w.digest(second),
                         exam_s=a["seconds"],repeat_s=b["seconds"],peak=max(a["heat"],b["heat"])))
        t["panels"]+=panels
        t["scores"]+=comparison(panels)
    assert t["runs"]
    for key,rows in t.items():
        for j in range(0,len(rows),768):
            report.output(f"redress_{key}_{1+j//768:03d}.csv",rows[j:j+768])
    proof()


if __name__=="__main__":
    emit(*map(Path,sys.argv[1:]))

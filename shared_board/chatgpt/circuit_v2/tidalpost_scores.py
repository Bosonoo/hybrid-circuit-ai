"""Rebuild TIDALPOST from verified private continuations and their provenance."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import knotwork_cases as words
import tidalpost_run as m
from test_tidalpost_public import tally,WAYS,ROLES,PLANS,KINDS
from inrush_scores import get,gap


def collect():
    assert WAYS==m.ARMS and PLANS==m.PLANS and KINDS==m.KIND
    t=defaultdict(list)
    for i in (1,2,3):
        path=m.site(Path("."),i)
        if not (report.DATA/path/"replay.json").is_file():continue
        a,b=get(path/"exam.json")
        x,y=get(path/"replay.json")
        v=a["proof"]
        assert x["proof"]==v and i==v["seed"] and v["files"]==m.scripts()
        assert v["size"]==24 and tuple(v["clock"])==m.GAPS and tuple(v["repeats"])==m.REPEAT
        assert v["width"]==17292 and v["controls"]==2304 and tuple(v["ways"])==WAYS
        ref,j0=get(m.source(Path("."),i)/"replay.json")
        prev,u=get(m.old.place(Path("."),i)/"settings.json")
        assert v["source"]==j0 and v["entry"]==u
        _,voc,codes=words.contacts(report.DATA.resolve(),i)
        index={tuple(code):k for k,code in enumerate(codes)}
        assert v["lexicon"]==m.old.c.SIGN(voc)==prev["lex"]and len(index)==131
        deck=m.old.c.deck()
        assert v["deck"]==m.old.c.SIGN(deck)==prev["data"]
        t["runs"].append(dict(seed=i,proof=m.w.stamp(v),exam=b,replay=y,original=j0,
                  entry=u,deck=v["deck"],files=m.w.stamp(v["files"]),controls=v["controls"],
                  fast=m.TRACE,scaled=m.MEM,slow=m.MEM*4,gate_gru=3,threads=v["threads"],
                  seconds=a["seconds"],again=x["seconds"]))
        for k in KINDS:
            record=v["comparisons"][k]
            old,_=get(m.old.place(Path("."),i)/(k+".json"))
            assert record["reader"]==old["bank"]and record["gate"]==old["final"]
            for p in PLANS:
                examples=[r for r in deck if r["panel"]==p]
                for n in m.REPEAT:
                    f=k+"_"+p+"_"+str(n)
                    batches,digest=get(path/(f+".json"))
                    assert record["frozen"][f]==digest and len(batches)==12
                    for start in range(0,288,24):
                        phases=batches[str(start)]
                        assert [z["delay"] for z in phases]==list(m.GAPS)
                        for panel in phases:
                            d=panel["delay"]
                            header=dict(seed=i,gate=k,panel=p,reps=n,delay=d)
                            out=panel["answers"]
                            stamp=m.w.stamp(panel)
                            assert 0<=panel["gap"]<2.e-5
                            assert set(out)==set(WAYS)and len(panel["levels"])==6
                            t["batches"].append(dict(**header,first=start,source=digest,stamp=stamp,
                               state=m.w.stamp(panel["levels"]),words=m.w.stamp(out),gap=panel["gap"],
                               reader=record["reader"],valve=record["gate"]))
                            for j in range(24):
                                case=start+j
                                q=examples[case]
                                g=panel["gate"][j]
                                assert len(g)==n+1+d
                                assert all(0.0<=v0<=1.0 for v0 in g+panel["question"][j])
                                alt=q["revised"if q["role"]else"initial"]
                                row=dict(**header,j=case,role=q["role"],receipt=stamp[:24],
                                         open_million=gap(g[0]),edit_million=gap(g[n]))
                                for l,r in enumerate(ROLES):
                                    row["want"+r]=voc.index(q["target"][l])
                                    row["other"+r]=voc.index(alt[l])
                                    row["q"+r]=gap(panel["question"][j][l])
                                for way in WAYS:
                                    hits=out[way]["words"][j]
                                    ties=out[way]["ties"][j]
                                    assert len(hits)==len(ties)==3
                                    if p=="both" and n==1 and d in (0,8) and way in WAYS[:2]:
                                        name="long_gap"if d else"no_gap"
                                        episode=288*m.old.c.PANEL.index(name)+case
                                        z=ref["proof"]["corrections"]["arms"][k]["outputs"][episode][way]
                                        assert z["words"]==hits and z["ties"]==ties
                                    row[way+"mass"]=gap(out[way]["mass"][j])
                                    for r,hit,tie in zip(ROLES,hits,ties):
                                        row[way+r]=-2 if tie else index.get(tuple(hit),-1)
                                t["items"].append(row)
    tally(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),1400):
            report.output("tidalpost_%s_%03d.csv"%(k,j//1400+1),v[j:j+1400])
    print("TIDALPOST",len(t["runs"]),len(t["items"]),[z for z in t["decision"]if z["rule"]=="chain"])


if __name__=="__main__":emit()

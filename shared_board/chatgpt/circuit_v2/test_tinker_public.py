"""Recount the TINKER held associations and the earlier exams. No GPU."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_briar_public import (ROOT,check_fit,select,keyed,describe,changes,total,SETS)

ARMS=("parent","fixed","varied")
ORDER=("familiar","left","right")
FIELDS=("worker","item","rival","former","former_in_text","named","quiet","unsolicited","tool",
        "form","ended","right","wrong","cause","broken","specific","clean","both",
        "complete","active","calc","final","final2")


def earlier(t):
    check_fit(t)
    rows=[]
    tests=keyed(t.get("runs",[]),"seed","arm")
    for i in (1,2,3):
        def get(table,a,p=None):
            return select(t[table],i,a,p)
        for a in ARMS:
            if not any(int(u)==i and v==a for u,v in tests):continue
            if a!="parent":assert len(get("fit",a))==1
            ordinary=keyed(get("visits",a),"case")
            assert len(ordinary)==192
            route=total(get("routes",a),"complete")
            assert len(get("routes",a))==114
            assert len(get("old",a))==96
            p=keyed(get("visits","parent"),"case")
            assert p.keys()==ordinary.keys()
            up,down=changes(ordinary,p,"complete")
            leak,fix=changes(ordinary,p,"unwanted")
            loss=[]
            for name in sorted({r["task"] for r in get("old",a)}):
                panel=[v for v in get("old",a) if v["task"]==name]
                before=[v for v in get("old","parent") if v["task"]==name]
                assert len(panel)==len(before)==24
                loss.append(total(before,"exact")-total(panel,"exact"))
            assert len(loss)==4
            # Count individual spoiled visits as well as the net change.
            for kind in SETS:
                u=get("items",a,kind)
                q=describe(u)
                b=get("items","parent",kind)
                assert q["asked"]==(0 if kind=="alone" else 24)
                dest=keyed(u,"j","swap")
                origin=keyed(b,"j","swap")
                repairs,spoils=changes(dest,origin,"grounded")
                errors,avoided=changes(dest,origin,"unsolicited")
                use=int(q["grounded"]>=6 and q["grounded_pairs"]>=2 and q["both"]>=2 and not errors and not leak
                        and down<4 and max(loss)<=0)
                rows.append(dict(seed=i,arm=a,set=kind,**q,route=route,earlier=total(ordinary.values(),"complete"),
                      visit_up=up,visit_down=down,unwanted=total(ordinary.values(),"unwanted"),extra=leak,
                      prevented=fix,worst_old_loss=max(loss),repair=repairs,spoil=spoils,
                      new_error=errors,stopped=avoided,gate=use))
    return rows


def summary(rows):
    frames=keyed(rows,"mode","j","z")
    out={k:total(rows,k) for k in FIELDS}
    cells={q["mode"]for q in rows}
    assert len(rows)==24*len(cells)
    for q in rows:
        assert int(q["clean"])==int(q["exclusive"])*(1-int(q["broken"]))
        assert int(q["specific"])<=int(q["clean"])<=int(q["grounded"])
        assert int(q["grounded"])==int(q["cause"])*int(q["form"])
        assert int(q["complete"])==int(q["clean"])*int(q["both"])
        assert int(q["item"])+int(q["rival"])<=1
        if q["mode"]!="familiar":assert int(q["item"])+int(q["rival"])+int(q["former"])<=1
        assert int(q["unsolicited"])+int(q["quiet"])==1
    out["median_x2"]=sum(sorted(int(q["words"])for q in rows)[len(rows)//2-1:len(rows)//2+1])
    for field in ("worker","item","clean","specific","complete"):
        out["all_"+field]=sum(total([q for q in rows if int(q["j"])==j],field)==len(cells)*2 for j in range(12))
    return out,frames


def grade(t):
    prior=earlier(t)
    impact=[]
    for i in (1,2,3):
        previous={}
        for a in ARMS:
            group=select(t.get("events",[]),i,a)
            tests=select(prior,i,a)
            if not tests:
                assert not group
                continue
            assert len(tests)==3 and len(group)==72
            parts={k:[q for q in group if q["mode"]==k] for k in ORDER}
            parts["opposed"]=parts["left"]+parts["right"]
            assert all(len(parts[k])==24 for k in ORDER)
            q0=tests[0]
            sections={n:summary(g)for n,g in parts.items()}
            previous[a]=sections
            held=sections["opposed"][0]
            clean=int(held["clean"]>=12 and held["all_clean"]>=2)
            whole=int(all(sections[k][0]["complete"]>=2 for k in ("left","right")))
            retained=int(q0["visit_down"]<=3 and q0["worst_old_loss"]<=0 and
                         not q0["extra"] and not any(v["new_error"]for v in tests))
            comparison="fixed" if a=="varied" and "fixed"in previous else "parent"
            more=0
            for k in ORDER:
                more+=changes(sections[k][1],previous["parent"][k][1],"unsolicited")[0]
            for k,(summary0,frames) in sections.items():
                old,base=previous[comparison][k]
                up,down=changes(frames,base,"clean")
                issued,withheld=changes(frames,base,"unsolicited")
                correct,lost=changes(frames,base,"item")
                gain=summary0["all_clean"]-old["all_clean"]
                mark=int(k=="opposed" and clean and whole and retained and not more)
                physical=int(mark and 2*summary0["specific"]>=summary0["clean"])
                prefer=int(mark and comparison=="fixed"and up-down>=6 and gain>=1 and not issued)
                impact.append(dict(seed=i,arm=a,panel=k,**summary0,earlier=q0["earlier"],
                        base=comparison,clean_up=up,clean_down=down,more_sets=gain,added=issued,
                        removed=withheld,detail_up=correct,detail_down=lost,
                        leaks=more,retained=retained,gate=mark,causal_marker=physical,advantage=prefer))
    return prior,impact


def load(k):
    data=[]
    for file in sorted(ROOT.glob(f"tinker_{k}_???.csv")):
        with file.open(encoding="utf-8",newline="") as f:data+=list(csv.DictReader(f))
    return data


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t={k:load(k) for k in ("runs","fit","history","visits","routes","old","items","events")}
    assert t["fit"] or t["runs"]
    for name,rows in zip(("panels","transfer"),grade(t),strict=True):
        assert load(name)==[{k:str(v)for k,v in row.items()}for row in rows]
    print("TINKER",len(t["runs"]),"writer exams",len(t["events"]),"new visits",len(t["items"]),"earlier stories")

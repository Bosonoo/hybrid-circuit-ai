"""Recount BRIAR from portable numeric observations, without the source decks or weights."""
from pathlib import Path
import csv,sys,math
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
ROOT=Path(__file__).parent/"metrics"
SETS=("fire","new","alone")
ARMS=("parent","short","whole","emphasis")
BASE={"short":"parent","whole":"short","emphasis":"whole"}


def select(rows,i,a,which=None):
    return [r for r in rows if int(r["seed"])==i and r["arm"]==a and
            (which is None or r["set"]==which)]


def keyed(rows,*keys):
    output={tuple(row[k] for k in keys):row for row in rows}
    assert len(output)==len(rows)
    return output


def total(rows,k):
    return sum(int(q[k]) for q in rows)


def changes(rows,ref,k):
    assert rows.keys()==ref.keys()
    dif=[int(rows[j][k])-int(ref[j][k]) for j in rows]
    return sum(max(d,0) for d in dif),-sum(min(d,0) for d in dif)


def check_fit(t):
    for z in t.get("fit",[]):
        i,a=int(z["seed"]),z["arm"]
        history=select(t["history"],i,a)
        assert len(history)==1024 and all(int(q["step"])==j for j,q in enumerate(history,1))
        assert int(z["restart"])==10 and int(z["parameters"])==52464160
        assert int(z["changed_lower"])>0 and int(z["changed_upper"])>0
        assert int(z["peak"])<=13*2**29 and int(z["max_temp"])<86
        assert int(z["horizon"])==(256 if a=="short" else 1024)
        assert int(z["action"])==(4 if a=="emphasis" else 1)
        assert float(z["across"])>0 and int(z["cut"])==int(z["reset"])==0
        assert len(z["whole"])==len(z["plan"])==len(z["source"])==64
        assert all(math.isfinite(float(v[k])) for v in history for k in ("loss","norm","first","second","short","review"))
    assert len(keyed(t.get("fit",[]),"seed","arm"))*1024==len(t.get("history",[]))


def describe(rows):
    assert len(rows)==24
    zz=keyed(rows,"j","swap")
    out={k:total(rows,k) for k in ("asked","stated","form","cause","grounded","exclusive","both","write",
        "final","quiet","unsolicited","calc","active","late","very_late","right","wrong","conflict","acted",
        "rotated","remembered","named","final2","long","ended","listed","tool","cited","effect","overruns")}
    out["median_x2"]=sum(sorted(int(q["words"]) for q in rows)[11:13])
    for u in rows:
        v={k:int(u[k]) for k in ("form","long","ended","fullstop","unique_lines","triples_repeated","distinct_six",
           "grams","grounded","cause","active","right","wrong","acted","quiet","unsolicited","asked","stated",
           "both","final","named","calc","final2","active","action_tick","late","prefix","exclusive","conflict")}
        assert v["form"]==int(v["long"] and v["ended"] and v["fullstop"] and v["unique_lines"]>=8 and
                               not v["triples_repeated"] and v["distinct_six"]*10>=7*v["grams"])
        assert v["grounded"]==v["form"]*v["cause"]
        assert v["exclusive"]==v["grounded"]*(1-v["conflict"])
        assert v["right"]+v["wrong"]==v["acted"]==int(v["action_tick"]>=v["prefix"])
        assert v["late"]==int(v["action_tick"]>=256)
        assert v["quiet"]+v["unsolicited"]==1
        assert v["both"]==int((not v["asked"] or v["stated"]) and v["grounded"] and v["final"] and
              v["calc"] and v["active"] and v["quiet"] and v["named"] and v["final2"])
    pairs=[[u for u in rows if int(u["j"])==j] for j in range(12)]
    assert all(sorted(int(q["swap"]) for q in p)==[0,1] for p in pairs)
    for k in ("grounded","right","wrong","exclusive","both"):
        out[k+"_pairs"]=sum(total(p,k)==2 for p in pairs)
    out["changed_actor"]=out["right_pairs"]+out["wrong_pairs"]
    out["same_actor"]=sum(total(p,"right")==total(p,"wrong")==1 for p in pairs)
    return out


def grade(t):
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
    compare=[]
    for i in (1,2,3):
        by={(q["arm"],q["set"]):q for q in rows if q["seed"]==i}
        for a,b in BASE.items():
            if (a,"new") not in by or (b,"new") not in by:continue
            win=int(all(by[a,name]["gate"] for name in ("fire","new")))
            key=lambda arm,scene:by[arm,scene]["grounded"]
            boost=key(a,"new")-key(b,"new")
            previous=key(a,"fire")-key(b,"fire")
            for scene in SETS:
                after,before=[keyed(select(t["items"],i,arm,scene),"j","swap") for arm in (a,b)]
                plus,minus=changes(after,before,"grounded")
                nr,ns=changes(after,before,"active")
                inc,dec=changes(after,before,"both")
                compare.append(dict(seed=i,arm=a,baseline=b,set=scene,repair=plus,spoil=minus,
                    name_repairs=nr,name_spoils=ns,visit_repairs=inc,visit_spoils=dec,
                    useful=win,advantage=int(win and boost>=3 and previous>=0)))
    return rows,compare


def load(name):
    output=[]
    for f in sorted(ROOT.glob(f"briar_{name}_*.csv")):
        with f.open(newline="",encoding="utf-8") as src:
            output.extend(csv.DictReader(src))
    return output


def main():
    t={s:load(s) for s in ("runs","fit","history","visits","routes","old","items")}
    assert t["fit"] or t["runs"]
    for part,actual in zip(("panels","comparisons"),grade(t),strict=True):
        assert [{k:str(v) for k,v in u.items()}for u in actual]==load(part)
    print("BRIAR",len(t["fit"]),"fits",len(t["runs"]),"completed exams",len(t["items"]),"story panels rechecked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()

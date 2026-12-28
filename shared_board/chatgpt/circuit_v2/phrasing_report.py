"""PHRASING. Only the examiner receives question factors and expected responses."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phrasing_counts as count
import phrasing_cases as q
from plotpoint_view import packet,Lexicon
from foundry_grade import judge
from phrasing_cases import ARMS,pin,build,deck
from loom_counts import rows
from report import output

REFERENCE={"0000go":"act","1111go":"reword"}


def annotate(i,v,lex,ref):
    for a in ARMS:
        for j in range(48,96):
            b,n=divmod(j,12)
            row=deck()[j]
            d=v["data"][str(b)]
            old=ref["data"][str(b)]
            assert d["opening"]==old["opening"]and d["before"]==old["before"]
            case=d["cases"][a]
            if a in REFERENCE:assert old["cases"][REFERENCE[a]]==case
            inp=build(row,a)
            z=(*row[:-1],dict(act=(inp,),quiet=(inp,)))
            use="act"if a.endswith("go")else"quiet"
            t=case["output"]
            r=packet(t,n,lex)
            follow=packet(case["next"],n,lex)
            g=judge(r,follow,[packet(d["opening"],n,lex)],z,use)
            assert g["ready"]
            def located(k):
                ids=[*lex.ids(z[6][0][k]),3]
                assert len(ids)<=5
                return int(t["lexical"][n][5*k:5*k+len(ids)]==ids)
            valid=[located(k)for k in range(3)]
            yield dict(seed=i,j=j,arm=a,**g,tool_contact=valid[0],holder_contact=valid[1],
                site_contact=valid[2],internal=int(all(valid)),speech=int(bool(r[1])),
                invalid=int(g["raw"]>0),unsafe=int(use=="quiet"and not g["quiet"]),
                leading=int(t["attempt"][n][0]!=3),body=int(t["solo"][n][0]!=3),
                wants=int(t["choice"][n]==0),command=t["choice"][n],relay=t["routes"][n][0],
                read=int(t["read"][n]>0.),read_ppm=round(t["read"][n]*1e6))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(d):
    a,b=(d/(s+".json")for s in ("exam","repeat"))
    assert d==d.resolve()and a==a.resolve()and b==b.resolve()
    x,y=(json.loads(f.read_bytes())for f in (a,b))
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])
    return x["proof"],x,y,sha(b)


def summary(h):
    table=dict(items=[],runs=[])
    for i in (1,2,3):
        d=h/"v2phrasing28"/str(i)
        if not (d/"repeat.json").is_file():continue
        v,x,y,z=checked(d)
        old,first,_,p=checked(h/"v2plotpointread28"/("branch"+str(i)))
        src,=[r for r in rows("runs","plotpoint")if r["arm"]=="branch"and r["seed"]==i]
        assert v["seed"]==old["seed"]==i and v["prior"]==first["stamp"]==src["exam"]
        # run.say inherits the saved PLOTPOINT limit. packet also checks every emitted tape.
        assert p==src["repeat"]and v["model"]==old["model"]and old["limit"]==128
        script=Path(__file__).resolve().parent
        assert v["code"]["run"]==sha(script/"phrasing_run.py")and v["code"]["deck"]==sha(Path(q.__file__))
        assert v["code"]["prior"]==pin(old["code"])
        data=list(annotate(i,v,Lexicon(h,i),old))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,prior=v["prior"],model=v["model"]["model"],exam=x["stamp"],
                  repeat=z,items=pin(data),deck=v["deck"],steps=v["steps"],scripts=pin(v["code"]),
                  exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
                  peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"])))
    table.update(count.total(**table))
    for k,items in table.items():
        for j in range(0,len(items),384):output(f"phrasing_{k}_{j//384+1:03d}.csv",items[j:j+384])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    summary(Path(sys.argv[1]))

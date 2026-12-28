"""SEEDBED. Retrospective location of a missing object, before the first generated piece."""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seedbed_report import source,Lexicon,cases,rows,output,pin,PANELS,ACTIVE
from seedbed_counts import verify,buckets


def trace(home,i):
    meta,cost,t=source(home,i)
    saved,=[v for v in rows("runs","seedbed")if v["seed"]==i]
    assert all(saved[k]==v for k,v in meta.items())and saved["charges"]==pin(cost)
    lex=Lexicon(home,i)
    def accurate(tape,target):
        stop=[*lex.ids(target),3]
        assert len(stop)<=5
        return int(tape[:len(stop)]==stop)
    for p in PANELS:
        state=t["results"][p]["base"]
        deck=cases(p)
        for j,r in enumerate(deck):
            x=state["lexical"][j]
            assert len(x)==15
            first,other=r["role"],r["other"]
            raw=re.findall("[a-zA-Z]+",r["cue"])
            spot=state["location"][j]
            # Address zero is the pre-existing option in threader_cell.Gate.current.
            assert 0<=spot<=len(raw)
            seen=raw[spot-1].lower()if spot else ""
            def examine(row):return [accurate(x[5*q:5*q+5],name)for q,name in enumerate(row)]
            y,z=examine(first),examine(other)
            travel=(p=="other")
            if travel:
                first,other=other,first
                y,z=z,y
            yield dict(seed=i,panel=p,j=j,line=pin(r["cue"]),pre=pin(x),held=state["choice"][j],
                lexical=int(first[0]in raw),location=spot,n=len(raw),
                chosen=int(seen==first[0]),foil=int(seen==other[0]),
                unrelated=int(seen not in (first[0],other[0])),
                object=y[0],person=y[1],place=y[2],expected=int(all(y)),
                alternative=int(all(z)),wrong_item=z[0],wrong_name=z[1],wrong_place=z[2],
                same=int(x==state["lexical"][j^2]),same_item=int(x==state["lexical"][j^1]),
                access=int(state["force"][j]>0.),
                supply=int(state["read"][j]>0.),fallback=int(state["borrow"][j]>0.),
                story=int(p in ACTIVE))


def count(signals,items):
    index=buckets(items,"seed","panel","arm","j")
    output=[]
    for (i,p),group in buckets(signals,"seed","panel").items():
        assert len(group)==12 and [v["j"]for v in group]==list(range(12))
        assert all(v["line"]==pin(r["cue"])for v,r in zip(group,cases(p),strict=True))
        for a in ("ordinary","hot","contrast","held"):
            g=[index[i,p,a,j]for j in range(12)]
            assert all(len(b)==4 and all(u["prompt"]==group[j]["line"]for u in b)for j,b in enumerate(g))
            facts=[int(p in ACTIVE and any(x["facts"]for x in b))for b in g]
            select="chosen foil unrelated object person place expected alternative wrong_item wrong_name wrong_place same same_item supply fallback"
            output.append(dict(seed=i,panel=p,arm=a,n=12,access=sum(v["access"]for v in group),
                **{k:sum(v[k]for v in group)for k in select.split()},
                directed=int(p in ACTIVE),all_facts=sum(facts),
                lost=sum(p in ACTIVE and v["expected"]and not ok for v,ok in zip(group,facts)),
                found=sum(ok and not v["expected"]for v,ok in zip(group,facts)),
                opposed=sum(group[j]["expected"]*group[j^2]["expected"]for j in range(12)if not j&2)))
    return output


def main(home):
    verify()
    data=[row for run in rows("runs","seedbed")for row in trace(home,run["seed"])]
    summary=count(data,list(rows("items","seedbed")))
    for k,table in (("addresses",data),("contacts",summary)):
        output("seedbed_"+k+"_001.csv",table)
        assert list(rows(k,"seedbed"))==table
    for r in summary:
        if r["arm"]=="ordinary":print(r["seed"],r["panel"],*(r[k]for k in
            "chosen foil unrelated object person place expected alternative all_facts lost found".split()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))

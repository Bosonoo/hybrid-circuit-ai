"""POSTSCRIPT. Classify the form actually returned in old and new demonstration swaps."""
from pathlib import Path
from statistics import median
import re,json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_cases import NOTES
from brocade_counts import sentences
from plotpoint_view import packet,Lexicon,rows,pin
from report import output
PAIRS=(("four","early"),("scatter","crowded"))
METRICS=("need","use","effect","finish","later","whole","internal","facts")
PATTERNS=[re.compile("".join("[A-Za-z]+"if w in "*~+"else re.escape(w)for w in s))for s in NOTES]


def source(d,r):
    payload=(d/"repeat.json").read_bytes()
    b=json.loads(payload)
    a=json.loads((d/"exam.json").read_bytes())
    assert a["proof"]==b["proof"]and pin(a["proof"])==a["stamp"]==b["stamp"]==r["exam"]
    assert hashlib.sha256(payload).hexdigest()==r["repeat"]
    return a["proof"]


def view(doc,n,lex,item):
    text,v,end,proposals,routes,bad=packet(doc,n,lex)
    assert pin(v)==item["response"]and pin(proposals)==item["attempt"]and end==item["done"]
    note=[i for i,p in enumerate(PATTERNS)if p.fullmatch(text)]
    assert len(note)<=1
    periods=text.count(".")
    cut=next((k for k in range(1,len(v)+1)if "."in lex.decode(v[:k])),-1)
    words=sum(map(len,sentences(text)))
    assert words==item["words"]
    record=dict(**{k:item[k]for k in METRICS},reply=pin(v),proposed=pin(proposals),words=words,pieces=len(v),
        note=int(bool(note)),form=note[0]if note else -1,empty=int(not v),
        other_short=int(bool(v)and not note and words<=12),five=int(periods==5 and text.endswith(".")),
        end=int(end),raw_end=int(end and proposals[-1]==3),via_end=int(end and routes[-1]==1),
        masked=bad,first_period=cut,ends_here=int(cut==len(v)and end),before=int(cut<0),
        continued=int(cut>=0 and cut<len(v)))
    return record,v


def matched(a,b):
    u,x=a;v,y=b
    z=next((n for n,(p,q)in enumerate(zip(x,y))if p!=q),min(len(x),len(y)))
    period=u["first_period"]
    assert (z==len(x)==len(y))==(u["reply"]==v["reply"])
    return dict(same=int(x==y),prefix=z,shorter_prefix=int(len(y)<len(x)and z==len(y)),
        different_start=int(z==0 and x!=y),shared_period=int(period>0 and period==v["first_period"]and z>=period),
        selected=int(all(p[k]for p in (u,v)for k in ("internal","facts","later"))),
        lost=int(u["effect"]>v["effect"]),repaired=int(u["effect"]<v["effect"]),
        new=int(u["note"]<v["note"]),gone=int(u["note"]>v["note"]))


def recount(h):
    counts=[];items=[];shifts=[];subsets=[]
    def group(i,a,r,condition,bag):
        assert len(bag)==48
        for j,(v,_)in enumerate(bag,48):
            items.append(dict(seed=i,arm=a,pair=r,condition=condition,j=j,**v))
        stats={k:sum(v[k]for v,_ in bag)for k in (*METRICS,"note","empty","other_short","five","end","raw_end",
                                                  "via_end","masked","ends_here","continued")}
        counts.append(dict(seed=i,arm=a,pair=r,condition=condition,n=len(bag),
                           twice_median=int(2*median(q["words"]for q,_ in bag)),**stats))
    def compare(i,a,r,name,left,right):
        records=[]
        for j,(u,v)in enumerate(zip(left,right,strict=True),48):
            info=matched(u,v)
            shifts.append(dict(seed=i,arm=a,pair=r,condition=name,j=j,**info))
            records.append((u[0],v[0],info))
        for selection in (0,1):
            subset=[e for e in records if not selection or e[2]["selected"]]
            gone=[v for u,v,z in subset if z["lost"]]
            sums={k:sum(z[k]for u,v,z in subset)for k in ("new","gone","lost","repaired","same","different_start","shared_period")}
            def typical(key):return -1 if not subset else int(2*median(e[key]["words"]for e in subset))
            def lost_words(k):
                return -1 if not gone else int(2*median(e[k]["words"]for e in subset if e[2]["lost"]))
            subsets.append(dict(seed=i,arm=a,pair=r,condition=name,selection=selection,n=len(subset),**sums,
                 old_effect=sum(u["effect"]for u,v,z in subset),new_effect=sum(v["effect"]for u,v,z in subset),
                 old_twice=typical(0),new_twice=typical(1),note_loss=sum(v["note"]for v in gone),
                 lost_before_twice=lost_words(0),lost_after_twice=lost_words(1),
                 new_note_loss=sum(z["new"]*z["lost"]for u,v,z in subset),
                 prefix_loss=sum(z["shorter_prefix"]*z["lost"]for u,v,z in subset),
                 stop_loss=sum(v["raw_end"]for v in gone),end_loss=sum(v["via_end"]for v in gone)))
    for name in ("cargolive","hawser"):
        data=list(rows("items",name))
        for run in rows("runs",name):
            i=run["seed"]
            a=run.get("arm","cross")
            cases=[v for v in data if v["seed"]==i and (a=="cross"or v["arm"]==a)]
            assert pin(cases)==run["items"]
            index={(v["arm"],v["panel"],v["j"]):v for v in cases}
            assert len(index)==len(cases)
            lex=Lexicon(h,i)
            d=h/("v2"+name+"28")/str(i)
            if a!="cross":d=d/a
            assert d.resolve()==d
            proof=source(d,run)
            for r,p in PAIRS:
                sequence={}
                for condition in (("recent","remote","writer","association")if a=="cross"else ("recent","remote")):
                    side=r if condition=="recent"else p
                    here=[]
                    for j in range(48,96):
                        block=proof["data"][str(j//12)]
                        if a=="cross":
                            post=block[r][condition]["output"]
                            row=index[condition,r,j]
                        else:
                            post=block[side]["output"]
                            row=index[a,side,j]
                        here.append(view(post,j%12,lex,row))
                    sequence[condition]=here
                    group(i,a,r,condition,here)
                compare(i,a,r,"delay",sequence["recent"],sequence["remote"])
                if a=="cross":
                    for swap in ("writer","association"):
                        compare(i,a,r,swap,sequence["remote"],sequence[swap])
    return dict(summary=counts,items=items,changes=shifts,paired=subsets)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    result=recount(Path(sys.argv[1]))
    for k,table in result.items():
        for j in range(0,len(table),480):output(f"postscript_{k}_{j//480+1:03d}.csv",table[j:j+480])
        assert table==list(rows(k,"postscript"))
    for r in result["summary"]:
        if r["arm"]in ("register","cross"):
            print("POSTSCRIPT",*[r[k]for k in ("seed","arm","pair","condition","note","other_short","five","effect","whole")])

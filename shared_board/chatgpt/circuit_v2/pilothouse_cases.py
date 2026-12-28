"""PILOTHOUSE. Preserve the first four-way episode family in every existing mixed panel."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cases import SHAPE,tables,pin,prefix
from bandstand_cases import cases as page
from cargo_cases import deck

ARMS=("parent","write","quiet","joint")
TASKS=("near","far","near2","far2","cancel","absent","story")


def routes():
    blocks=[]
    for line,(p,depth)in enumerate(SHAPE):
        data=[]
        for j,x in enumerate(tables(p,depth)[:4]):
            idx,head,ask,later,_,queries,withdraw,unknown,_,path,roles=x
            old=deck()[idx]
            assert roles==old[6]and old[-1]["split"]==(head[1],ask)
            assert old[7]==later and len(queries)==4
            openings=prefix(x,"after")
            assert openings[-2:]==head
            q={name:[s]for name,s in zip(TASKS[:6],(*queries,withdraw,unknown),strict=True)}
            q["story"]=[ask,later]
            assert all(1<=len(s)<=256 for s in (*openings,*queries,withdraw,unknown,ask,later))
            data.append(dict(panel=p,depth=depth,j=j,idx=idx,context=list(openings),probes=q,
                        correct=[path[1],path[-1]]*2,other=roles[1][2]))
        assert data[0]["probes"]["near"]==data[2]["probes"]["near"]
        assert data[0]["correct"][1]!=data[2]["correct"][1]
        blocks.extend(data)
    return blocks


def oldvisits(i):
    records=[]
    for j in range(24):
        b,k=divmod(j,12)
        straight,quiet=[page(i,"page"+p+str(b))[k]for p in ("direct","cancel")]
        a,t,c=straight["turns"]
        first,u,later=quiet["turns"]
        assert a==first and c==later and u[1].startswith(t[1])
        records.append(dict(j=j,context=[a[1]],probes=dict(direct=[t[1],c[1]],cancel=[u[1],c[1]])))
    return records


def pictures():
    cases=routes()
    visits=[]
    for i,(p,d)in enumerate(SHAPE):
        for j in (0,1):
            k=4*i+j
            x=cases[k]
            ask=TASKS[2*(i%2)+j]
            turns=[]
            for h,s in enumerate([*x["context"],*x["probes"][ask]]):
                theme=(i+h)%2
                setting=dict(scene=2907401+349*i+53*h,face=theme,delay=16*theme,drop=False,
                             scatter=True,phrase="",cancel=False)
                turns.append(("account"if h<len(x["context"])else"pick",s,setting))
            visits.append(dict(index=k,kind="ordinary",panel=ask,turns=turns))
    return visits


def seal(i):
    return pin((routes(),oldvisits(i),pictures()))


if __name__=="__main__":
    for i in (1,2,3):
        r=routes()
        print("PILOTHOUSE",i,seal(i),len(set(pin(q["context"])for q in r)),
              len(set(pin(q["correct"])for q in r)),len(pictures()))

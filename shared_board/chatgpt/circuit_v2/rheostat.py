"""Post-hoc separation diagnostics on public MIDPOINT log odds. Never modifies a decision."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midpoint_counts import EXAMS, PANELS, DESIGN, KEYS, N, unpack, buckets, rows, families, block, pin


def bounds(packets):
    """Each packet is a list of (0 for speak, 1 for wait, actual class, lead).
    A shift t opens where lead > t. An entire packet works on [max(wait), min(go)).
    At ties consume all changes together. No interval exists at coincident endpoints.
    """
    events=defaultdict(lambda:[0,0])
    stop,opening=[],[]
    ordinary=trials=whole=possible=0
    for packet in packets:
        want=[];avoid=[]
        for y,d,l in packet:
            assert y in (0,1) and d in range(4) and isinstance(l,int)
            events[l][0]+=1 if y else -1
            (avoid if y else want).append(l)
            ordinary+=int(y==d)
            trials+=1
        whole+=int(all(y==d for y,d,_ in packet))
        assert len(want)==len(avoid)>0
        stop.extend(avoid)
        opening.extend(want)
        lo,hi=max(avoid),min(want)
        if lo<hi:
            events[lo][1]+=1
            events[hi][1]-=1
            possible+=1
    right=best=len(opening)
    passed=most=0
    for point in sorted(events):
        delta,ok=events[point]
        right+=delta
        passed+=ok
        best=max(best,right)
        most=max(most,passed)
    assert right==len(stop) and passed==0 and most<=possible<=len(packets)
    max_stop=max(stop)
    return dict(decisions=trials,actual=ordinary,oracle=best,units=len(packets),
                complete=whole,separate=possible,shared=most,wanted=len(opening),
                safe=sum(x>max_stop for x in opening),
                floor=min(opening),ceiling=max(stop))


def squares(data):
    answers=defaultdict(dict)
    for z in data:
        panel,j=z["panel"],z["index"]
        frame,mark,rival=KEYS[panel][j]
        assert z["text"]==pin(block(panel,j))
        values=unpack(z)
        for r,(op,m,t) in enumerate(DESIGN):
            for n in range(4):
                order,y=divmod(n,2)
                d,_,l=values[n][r]
                key=(panel,families(panel)[m],frame,op,t,mark,order)
                other=y^int(rival=="conflict")
                assert (y,other) not in answers[key]
                answers[key][y,other]=(y,d,l)
    return answers


def exposed(data):
    # Both tests compare the same live assignment while holding its rival fixed.
    ranked=apart=whole=0
    raw=Counter()
    for s in data:
        assert len(s)==4
        ranked+=int(all(s[0,r][2]>s[1,r][2] for r in range(2)))
        apart+=int(min(s[0,r][2] for r in range(2))>max(s[1,r][2] for r in range(2)))
        whole+=int(all(y==d for y,d,_ in s.values()))
        raw["opens"]+=int(all(d==0 for y,d,l in s.values()))
        raw["stops"]+=int(all(d==1 for y,d,l in s.values()))
    return dict(squares=len(data),ranked=ranked,distinguished=apart,ok=whole,**{k:raw[k] for k in ("opens","stops")})


def measure(i,a,records):
    pool=squares(records)
    assert len(pool)==sum(N.values())*8
    out=[];pairs=[]
    for p in PANELS:
        for f in families(p):
            tag=dict(seed=i,arm=a,panel=p,family=f)
            selected={k:s for k,s in pool.items() if k[:2]==(p,f)}
            units=defaultdict(list)
            by_pair=[defaultdict(list) for _ in (0,1)]
            for (_,_,frame,op,t,mark,order),s in selected.items():
                for g in (units,by_pair[t]):g[frame,op].extend(s.values())
            assert len(units)==N[p]//3 and all(len(s)==32 for s in units.values())
            result=bounds(list(units.values()))
            for t,g in enumerate(by_pair):
                assert all(len(s)==16 for s in g.values())
                one=bounds(list(g.values()))
                right=[s for k,s in selected.items() if k[4]==t]
                pairs.append(dict(**tag,phrase=t,**one,**exposed(right),
                     blocked=sum(y==0 and d!=0 for s in g.values() for y,d,l in s),
                     unwanted=sum(y==1 and d!=1 for s in g.values() for y,d,l in s)))
            out.append(dict(**tag,**result,**exposed(selected.values())))
    return out,pairs


def generate():
    data=list(rows("items","midpoint"))
    groups=buckets(data,"seed","arm")
    head=buckets(rows("summary","midpoint"),"seed","arm","panel","family")
    table=dict(bounds=[],pairs=[])
    for ref in rows("runs","midpoint"):
        i=ref["seed"]
        assert ref["items"]==pin([x for x in data if x["seed"]==i])
        for a in EXAMS:
            stats,pairs=measure(i,a,groups[i,a])
            for b in stats:
                earlier,=head[i,a,b["panel"],b["family"]]
                assert earlier["complete"]==b["complete"]
                assert earlier["groups"]==b["units"] and b["actual"]==(
                    earlier["attempts"]-earlier["quiet_failed"]-earlier["go_missed"])
            table["bounds"].extend(stats)
            table["pairs"].extend(pairs)
    return table


def run(report):
    start=time.monotonic()
    tables=generate()
    for k,data in tables.items():
        assert data
        if report:
            from report import output
            output(f"rheostat_{k}_001.csv",data)
        assert data==list(rows(k,"rheostat"))
    for q in tables["bounds"]:
        if q["arm"] in ("fixed","layer","outlet") and q["panel"]=="request" and q["family"]=="new":
            print("RHEOSTAT",*[q[k] for k in ("seed","arm","actual","oracle","complete",
                    "separate","shared","safe","wanted","ranked","distinguished","squares")])
    assert time.monotonic()-start<300


if __name__=="__main__":
    assert sys.argv[1:] in (["report"],["verify"])
    run(sys.argv[1]=="report")

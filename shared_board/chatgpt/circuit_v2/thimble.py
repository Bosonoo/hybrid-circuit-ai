"""THIMBLE. Which associations are forced by the long practice stories?
Run with INPUTS to check all three full generator pins before writing metrics.
Run without arguments to independently replay the published counts.
"""
import sys,csv,re,collections,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_cases as c
import campfire_cases as f

PINS=(
    "7264886d69c194d5ed183a899c80e40671579f49a6cce017614455a940f8c951",
    "765fa71b7cc22495db3ddb672a23b71ed5d50e2672582674dd58b9a8d25e7219",
    "0f96cef45a188537536552c4ae2e9167f5a65f9cd82c30cddb6672b406ac3445",
)


def person(src,a,b):
    candidates=[k for k in re.findall("[A-Za-z]+",src)if k in (a,b)]
    return candidates[-1] if candidates else ""


def practice(i):
    for j in range(c.STEPS):
        pair=c.pair(i,j)
        for k,(turns,t,event,kid,frame) in enumerate(pair):
            a=turns[-1][1]
            b=pair[1-k][0][-1][1]
            assert a!=b and event.startswith(a+" ")
            line=turns[0][0]
            story=turns[t][1]
            scene,=(s for s in c.s.PRACTICE if s[0] in line)
            problem,item,bad,_,__,effect=scene
            assert item in event and effect in event and item in line and bad in line
            start=story.index(event)
            prefix=story[:start]
            answer=turns[0][1] if t else ""
            assert not t or answer==a
            yield dict(pair=j,z=k,worker=a,other=b,item=item,problem=problem,
                       bad=bad,effect=effect,echo=int(t),local=int(person(prefix,a,b)==a),
                       replay=int(person(answer+" "+prefix,a,b)==a),
                       unseen=int(not person(answer+" "+prefix,a,b)),
                       mentioned=int(problem in prefix),request=c.seal(turns))


def held(group):
    for z in (0,1):
        for q in (c.panel(z) if group=="new"else f.rows(z)):
            scene=(c.s.RESERVED if group=="new" else f.SCENES)[q["j"]]
            assert q["tool"]==scene[1] and q["bad"]==scene[2] and scene[0] in q["story"][0]
            yield dict(pair=q["j"],z=z,problem=scene[0],item=q["tool"],bad=q["bad"],
                       effect=q["effect"],worker=q["worker"],other=q["other"],request=c.seal(q))


def totals(i):
    rows=list(practice(i))
    assert len(rows)==2048
    panels={"practice":rows,"new":list(held("new")),"fire":list(held("fire"))}
    source=PINS[i-1]
    for name,batch in panels.items():
        assert len(set(q["pair"]for q in batch))*2==len(batch)
        for k in ("problem","bad","effect"):
            for target in ("item","worker"):
                counts=collections.defaultdict(collections.Counter)
                for q in rows:counts[q[k]][q[target]]+=1
                hits=[]
                for q in batch:
                    stat=counts[q[k]].copy()
                    if name=="practice":
                        # Remove both whole mirrored histories, including the
                        # other name when scoring actors in the same context.
                        stat[q[target]]-=1
                        stat[q["other"]if target=="worker"else q[target]]-=1
                        assert min(stat.values())>=0
                    ordered=(+stat).most_common()
                    outcome=("absent"if not ordered else
                             "tie"if len(ordered)>1 and ordered[0][1]==ordered[1][1]else
                             "hit"if ordered[0][0]==q[target]else "miss")
                    hits.append(outcome)
                yield dict(seed=i,group=name,cue=k,target=target,n=len(batch),
                           **{key:hits.count(key)for key in ("absent","tie","hit","miss")},
                           evidence=c.seal([batch,hits]),deck=source)
    for key in ("echo","local","replay","unseen","mentioned"):
        vals=[q[key]for q in rows]
        yield dict(seed=i,group="practice",cue=key,target="flag",n=len(vals),
                   absent=0,tie=0,hit=sum(vals),miss=len(vals)-sum(vals),
                   evidence=c.seal([rows,vals]),deck=source)


def check(q):
    assert len(q)==69
    assert all(v["n"]==sum(v[k]for k in ("absent","tie","hit","miss"))for v in q)
    for row in q:
        if row["cue"]=="replay":
            print("history",row["seed"],[v["hit"]for v in q if v["seed"]==row["seed"] and v["target"]=="flag"])
    for name in ("practice","new","fire"):
        items=[q0["hit"]for q0 in q if q0["group"]==name and q0["target"]=="item"]
        worker=[q0["hit"]for q0 in q if q0["group"]==name and q0["target"]=="worker"]
        print("lookup",name,items,worker)


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:
        import briar_deck as d
        import report
        for i in (1,2,3):
            assert d.b.seal(d.build(Path(sys.argv[1]),i)[0])==PINS[i-1]
    q=sum((list(totals(i))for i in (1,2,3)),[])
    check(q)
    if len(sys.argv)>1:report.output("thimble_001.csv",q)
    table=Path(__file__).parent/"metrics"/"thimble_001.csv"
    with table.open(encoding="utf-8")as f0:
        assert list(csv.DictReader(f0))==[{k:str(v)for k,v in z.items()}for z in q]
    print("replayed",len(q),hashlib.sha256(table.read_bytes()).hexdigest())


if __name__=="__main__":main()

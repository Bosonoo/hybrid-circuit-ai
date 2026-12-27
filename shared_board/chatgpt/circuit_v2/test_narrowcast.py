"""Standalone counts of single station, empty and varied answers."""
import csv,re,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import narrowcast as a


def synthetic():
    alphabet=list(range(10,33))
    t=a.Tally(alphabet)
    cards=dict(ids=[[3,-1,-1],[10,3,-1],[10,15,3],[90,3,-1],[10,80,80]],bad=[0]*5)
    for j in range(5):t.add(cards,j)
    assert t.total()==dict(attempts=5,stop=1,letter=3,single=1,other=1,events=7,
                           letters=4,distinct=4,distinct_outside=2,blocked=0)
    for trace in ([3,80],[7,3],[3,3],[-1]):
        try:t.add(dict(ids=[trace],bad=[0]),0)
        except AssertionError:continue
        raise AssertionError("corrupt trace accepted")


def read(key):
    data=Path(__file__).resolve().parent/'metrics'
    for p in sorted(data.glob(f'narrowcast_{key}_???.csv')):
        with p.open(encoding='utf-8-sig',newline='')as f:yield from csv.DictReader(f)


def tag(q):
    return q['study'],int(q['seed']),q['arm'],int(q['step'])


def verify():
    docs={}
    for row in read('receipts'):
        assert tag(row)not in docs
        docs[tag(row)]=row
        assert all(re.fullmatch('[a-f0-9]{64}',row[x])for x in
                   ('writer','visits','story','checks','alphabet','reader'))
    assert len({q['alphabet']for q in docs.values()})==1
    groups=defaultdict(dict)
    for row in read("counts"):
        k=tag(row)
        d=groups[k]
        part=row["panel"]
        assert part not in d
        z={n:int(val)for n,val in row.items()if n not in ('study','seed','arm','panel','step')}
        d[part]=z
        assert all(q>=0 for q in z.values())
        assert z['stop']+z['letter']+z['other']==z['attempts']
        assert z['single']<=z['letter']<=z['letters']<=z['events']
        assert z['other']<=z["events"]-z['letters']
        assert z['distinct_outside']<=z["events"]-z['letters']
        assert 0<=z['distinct']-z['distinct_outside']<=min(23,z["letters"])
        if part in ('story','lead','decline'):assert z['attempts']==24
    assert set(groups)==set(docs)
    result=defaultdict(list)
    for (exp,i,arm,step),d in groups.items():
        assert len(d)==9 and all(k in d for k in ('story','lead','decline'))
        assert d['positive']['attempts']+d['quiet']['attempts']==384
        for opt in ('attempts','stop','letter','single','other','events','letters','blocked'):
            assert d['wrong'][opt]+d['right'][opt]==d['positive'][opt]==d['first'][opt]+d['later'][opt]
        z=d['wrong']
        w=z['stop']+z['letter']
        n=z['attempts']
        result[exp,arm].append((i,w,n))
    entries={name:sorted(g)for name,g in result.items()if name[0]in ('original','crosstown')}
    for tagname,items in entries.items():
        ready=[j[0]for j in items]==[1,2,3]
        ok=(all(n and 10*w<=n for i,w,n in items)if tagname[0]=='original'else
            all(n and 10*w>=9*n for i,w,n in items))
        print(*tagname,items,("complete"if ready else "partial"),bool(ok))
    print("NARROWCAST",len(groups),"verified receipts",len({q["writer"]for q in docs.values()}),"distinct writers")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    synthetic()
    if sys.argv[1:]==['public']:verify()
    else:assert not sys.argv[1:]

"""Rebuild LINEBIND decisions from synthetic fixtures and aggregate records."""
import csv,re,sys
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linebind as m


def synthetic():
    phrase="egg book pan girl pond chair step hall"
    eight=m.b.c.words(phrase)
    ref=m.reference([("",phrase)])
    flags=m.flags(eight+eight,ref[1])
    assert flags==([1]*16,[0]*8+[1]*8)
    assert not m.reference([("",phrase[:13]),("",phrase[13:])])[1]
    assert not any(m.flags(eight[:7],ref[1])[0])
    n,items=m.text_profile(phrase+"\n\n"+phrase+" twig raw","twig",None,ref)
    assert n==2 and items['all']['unlisted']==1
    assert items['all']['duplicate']==8 and items['second']['covered']==8
    n,doc=m.text_profile("", "", None, ref)
    assert n==0 and not any(row["words"]for row in doc.values())
    first=phrase+" "
    ok="\n\n".join((first*10,first*8,first*8,first*8,first*9))
    no=ok.replace("\n\n"+first*8+"\n\n"+first*9,"\n\n"+"missing "*64+"\n\n"+first*9)
    def count(body,n=12,stop=1):
        return m.describe([("",body,None,stop,0)]*n,ref)
    ctl=count(ok)
    assert m.decision(count(no),ctl)==dict(eligible=1,dip_bp=10000,ref_bp=0,strong=1)
    assert not m.decision(count(no,11),ctl)['eligible']
    assert not m.decision(count(no,12,0),ctl)['eligible']
    assert not m.decision(count(no),count(no))['strong']
    assert not m.decision(count(ok),ctl)['strong']
    assert m.parts("\n \r\n"+phrase+"\r\n\r\n"+phrase)[0]==2
    assert m.parts("a b? c\n\nd")[0]==2
    assert all(len(next(m.course(kind,1))[1])>300 for kind in m.CONTROLS)
    print("LINEBIND window, eligibility and decision controls passed")


def rows(key):
    root=Path(__file__).resolve().parent/'metrics'
    paths=sorted(root.glob('linebind_'+key+'_???.csv'))
    assert paths
    for j,p in enumerate(paths,1):
        assert p.stem.endswith(f"_{j:03d}")
        with p.open(newline='',encoding="utf-8-sig")as f:
            yield from csv.DictReader(f)


def public():
    ref=defaultdict(dict)
    parts=defaultdict(dict)
    def key(row):return tuple(row[k]for k in ('seed','study','arm','book','deck'))
    for label in ("reference","part"):
        for row in rows(label):
            assert row["seed"]in "123"and row["book"]in m.CONTROLS
            bucket=ref[(row["seed"],row["book"])]if label=="reference"else parts[key(row)]
            k=row["group"],row["part"]
            assert k not in bucket
            bucket[k]={i:int(v)for i,v in row.items()if i not in
                  ("seed","book","study","arm","deck","group","part")}
    def gap(data,n):
        assert len(data)==len(m.GROUPS)*len(m.SLICES)
        counts=[]
        for group in m.GROUPS:
            total=data[group,"all"]
            counts.append(total["stories"])
            for v in m.SLICES:
                a=data[group,v]
                assert a["stories"]==total["stories"]and a["causal"]==total["causal"]
                assert 0<=a["present"]<=a["stories"]and 0<=a["causal"]<=a["stories"]
                assert all(0<=a[t]<=a['words']for t in ('covered','duplicate','unlisted'))
                assert a['words']>=a['present'] and a['unlisted']+a['covered']<=a['words']
                assert all(0<=u<=a["present"]for k,u in a.items()if k.startswith("has_"))
            for t in ("words","covered","duplicate","unlisted"):
                assert sum(data[group,f"part{j}"][t]for j in range(5))==total[t]
        assert counts[0]==n and counts==sorted(counts,reverse=True)
        if counts[-1]<12:return None
        def rate(k):
            a=data['aligned',k]
            assert a["present"]==counts[-1]
            return Fraction(a['covered'],a['words'])
        return min(rate("first"),rate("last"))-rate("fourth")
    priors={k:gap(v,2048)for k,v in ref.items()}
    completed=set()
    for row in rows("cases"):
        k=key(row)
        assert k not in completed
        completed.add(k)
        assert all(re.fullmatch('[a-f0-9]{64}',row[n])for n in
                   ('writer','voices','proof','alphabet','reader'))
        u,v=gap(parts[k],24),priors[(row['seed'],row['book'])]
        assert int(row['eligible'])==(u is not None)
        assert int(row['dip_bp'])==round(10000*(u or 0)) and int(row['ref_bp'])==round(10000*v)
        assert int(row["strong"])==(u is not None and 5*u>=1 and (u-v)*20>=3)
    assert completed==set(parts)
    print("LINEBIND",len(completed),"recounted comparisons")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    synthetic()
    if sys.argv[1:]==["public"]:public()
    else:assert not sys.argv[1:]

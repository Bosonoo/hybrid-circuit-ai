"""ARCHWAY. Independent recount. No optimizer, original text, or trained model required."""
from pathlib import Path
from collections import Counter
import sys,random,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
import archway_cases as w
from archway_cases import pin

RAW=("fits","items","other","steps")
DECK="cd6cd417ca8cea7618ea3d449ee4dcb018500184b175836769dc468f0bcd9f91"
MODES=("base",*w.MODES)


def yes(r,how):
    if how=="base":return r["base"]
    depth=r["use_"+how]
    return int(r["choice"]and depth>0 and r["possible"]&(1<<(depth-1))!=0)


def recalc(i,a,d,name,records):
    counts=[r for r in records if w.STYLES[r["test"]//2]==name]
    near,far=([q for q in counts if q["test"]%2==m]for m in (0,1))
    assert [r["j"]for r in near]==[r["j"]for r in far]==list(range(4*w.N))
    joined=list(zip(near,far,strict=True))
    common=dict(seed=i,arm=a,depth=d,style=name,n=len(far),groups=w.N)
    totals={}
    frozen={}
    for h in MODES:
        nr,fr=([yes(r,h)for r in v]for v in (near,far))
        pair=[u*v for u,v in zip(nr,fr,strict=True)]
        done=[int(all(pair[j:j+4]))for j in range(0,len(pair),4)]
        frozen[h]=done
        totals[h]=sum(done)
    actions=sum(int(all(x["choice"]for q in joined[j:j+4]for x in q))for j in range(0,len(near),4))
    focus=sum(int(all(x["person"]for q in joined[j:j+4]for x in q))for j in range(0,len(near),4))
    paired=sum(int(all(x["combined"]for q in joined[j:j+4]for x in q))for j in range(0,len(near),4))
    strict=sum(int(all(x["person"]and yes(x,"learn")for q in joined[j:j+4]for x in q))
               for j in range(0,len(near),4))
    def total(v,k):
        return sum(u[k]for u in v)
    counts=dict(**common,commands=actions,addresses=focus,both=paired,strict=strict,
             near=sum(yes(r,"learn")for r in near),far=sum(yes(r,"learn")for r in far),
             locate=total(far,"person"),directive=total(far,"choice"),
             active=sum(q["op"]==3 for q in far),
             early=sum(q["op"]==3 and q["use_learn"]<d for q in far),
             late=sum(q["op"]==3 and q["use_learn"]>d for q in far),
             missing=sum(q["op"]==3 and not q["use_learn"]for q in far),
             reuse=total(far,"reads_learn"),fixed_cost=total(far,"reads_fixed"),
             paired_cost=total(far,"reads_shuffled"),
             **totals)
    for c in ("fixed","shuffled","two","base"):
        delta=[a-b for a,b in zip(frozen["learn"],frozen[c],strict=True)]
        counts["repair_"+c]=delta.count(1)
        counts["spoil_"+c]=delta.count(-1)
        assert sum(delta)==totals["learn"]-totals[c]
    return counts


def count(t):
    assert w.manifest()==DECK
    fits,items,other,logs=(buckets(t[k],"seed","arm")for k in RAW)
    assert set(fits)==set(items)==set(other)==set(logs)==set(itertools.product((1,2,3),w.FAMILIES))
    out={t:[]for t in ("summary","controls","decision","entry")}
    admit=[]
    for i,a in sorted(fits):
        data=items[i,a]
        meta,=fits[i,a]
        assert meta["deck"]==DECK and meta["replay"]==10
        ref,=fits[i,"rc"]
        assert all(meta[k]==ref[k]for k in ("deck","practice","schedule","writer","floor","banks"))
        trace=logs[i,a]
        assert [v["j"]for v in trace]==list(range(1,w.STEPS+1))
        assert [v["t"]for v in trace]==[v["t"]for v in logs[i,"rc"]]
        assert meta["model"]==trace[-1]["weights"]
        assert all(0<=r["right"]<=32 and 0<=r["addresses"]<=r["active"]==16 and
                   0<=r["ends"]<=r["checks"]for r in trace)
        r=random.Random(775027+i)
        for style in range(2):
            views=[q for q in data if q["test"]//2==style]
            natural=[q for q in views if q["op"]==3]
            draw=r.sample(natural,len(natural))
            for v in views:
                donor=draw.pop()if v["op"]==3 else v
                for tag in ("use","reads"):
                    assert v[tag+"_shuffled"]==donor[tag+"_learn"]
            assert not draw
            for tag in ("use","reads"):
                assert Counter(x[tag+"_shuffled"]for x in views)==Counter(x[tag+"_learn"]for x in views)
        seq=buckets(data,"depth")
        aux=buckets(other[i,a],"depth")
        totals={}
        quiet=True
        kept=True
        for d in w.DEPTHS:
            rows1=seq[d,]
            case=w.block(d)
            assert len(rows1)==4*len(case)
            for j,u in enumerate(rows1):
                num,k=divmod(j,len(case))
                assert u["j"]==k and u["test"]==num and u["cue"]==pin(case[k][1][num])
                assert u["target"]==w.position(case[k][1][num],case[k][2][0])
                assert not u["choice"]or u["op"]==2+num%2
                assert not u["person"]or u["at"]==u["target"]
                assert u["combined"]==u["choice"]*u["person"]
                for name in w.MODES:
                    reads=u["reads_"+name]
                    taken=u["use_"+name]
                    assert 0<=taken<=reads<=6
                    if u["op"]<2:assert reads==0
                    if u["op"]==2:assert reads==1
                    if u["op"]==3 and name in ("learn","shuffled","fixed"):
                        assert reads==min(6,taken+1)
            for text in w.STYLES:
                entry=recalc(i,a,d,text,rows1)
                totals[d,text]=entry
                out["summary"].append(entry)
            lst=aux[d,]
            assert [q["j"]for q in lst]==list(range(len(case)))
            assert all(lst[j]["snapshot"]==lst[j^1]["snapshot"]for j in range(len(lst)))
            flags={h:sum(p[h]for p in lst)for h in ("kept","cancel","mute","absent","opening","old_cancel","old_absent")}
            quiet=quiet and flags["cancel"]>=92
            kept=kept and flags["kept"]>=92
            out["controls"].append(dict(seed=i,arm=a,depth=d,n=len(lst),**flags))
        spans=[totals[j,"familiar"]for j in (3,4,5)]
        def net(ref):return sum(q["learn"]-q[ref]for q in spans)
        fourth=totals[4,"familiar"]
        if a=="rc":admit.append(fourth["learn"]>=12)
        effective=all(totals[d,"familiar"]["learn"]>=16 for d in range(1,5))
        transfer=all(totals[d,"reworded"]["learn"]>=12 for d in range(1,5))
        two=fourth["learn"]-fourth["two"]
        paired=net("shuffled")
        delta=net("fixed")
        passes=kept and quiet and effective and transfer and two>=12 and paired>=8
        out["decision"].append(dict(seed=i,arm=a,four=fourth["learn"],gain=two,over_shuffled=paired,
                 over_fixed=delta,main=int(effective),blind=int(transfer),quiet=int(quiet),retained=int(kept),
                 passed=int(passes),adaptive=int(passes and delta>=6)))
    assert len(admit)==3
    out["entry"].append(dict(count=sum(admit),n=3,admit=int(sum(admit)>=2)))
    return out


def verify():
    data=count({k:list(rows(k,"archway"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"archway")),k
    print("ARCHWAY",len(data["summary"]),"panels",data["entry"])
    for r in data["decision"]:print(r)


if __name__=="__main__":verify()

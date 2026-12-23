"""PLOTLINE decision recomputation, from public numbers only."""

ARMS=("original","linked","pooled","shuffled")
from chapbook_totals import FORMS,OLD,COUNT,select,check,panel


def comparisons(t,i,arms):
    def memory(a):return {z["task"]:z["right"] for z in select(t,"retained",i,a)}
    def stories(a):return {(z["form"],z["j"],z["d"]):z for z in select(t,"items",i,a)}
    original=memory("original")
    for a in arms:
        old=memory(a)
        preserve=all(old[k]>=20 and original[k]-old[k]<=1 for k in OLD)
        content=all(z["passed"]for z in select(t,"panels",i,a))
        gains=[]
        pairs=[]
        for b in arms:
            if a==b:continue
            first,last=stories(b),stories(a)
            assert first.keys()==last.keys()
            for form in FORMS:
                for seen in (1,0):
                    keys=[k for k in first if k[0]==form and last[k]["seen"]==seen]
                    assert len(keys)==(40 if seen else 8)
                    for field,amount in (("pair",6),("effect",4),("written",0),("whole",2)):
                        changes=[last[k][field]-first[k][field]for k in keys]
                        if a=="linked"and b in ("pooled","shuffled")and seen and amount:
                            gains.append(sum(changes)>=amount)
                            if field=="pair":pairs.append(sum(changes)>=amount)
                        t["changes"].append(dict(seed=i,arm=a,baseline=b,form=form,seen=seen,field=field,
                             repaired=changes.count(1),spoiled=changes.count(-1),gain=sum(changes),n=len(keys)))
        t["decision"].append(dict(seed=i,arm=a,retention=int(preserve),content=int(content),
            owner=int(len(pairs)==4 and all(pairs)),benefit=int(len(gains)==12 and all(gains)),candidate=int(preserve and content),
            specific=int(len(gains)==12 and all(gains)and preserve and content)))

"""POSTCUT. Exact decomposition of accuracy under four diagnostic substitutions."""
from itertools import permutations
from collections import defaultdict

PANELS=("familiar","editor","facts","both","no_gap","long_gap")
BITS=("first","edit","gap","ask")
OUT=("job","tool","effect")


def summarize(t,i):
    rows=[z for z in t["items"]if z["seed"]==i]
    assert len(rows)==1728 and [x["j"]for x in rows]==list(range(1728))
    for z in rows:
        assert z["role"]==z["j"]%3 and 0<=z["world"]<4 and z["panel"]==PANELS[z["j"]//288]
        for k in OUT:
            assert 0<=z[k]<65536
            if z["panel"]=="no_gap":
                assert all(((z[k]>>m)^(z[k]>>(m^4)))&1==0 for m in range(16))
    passed=True
    for name in PANELS:
        for role in (-1,0,1,2):
            tests=[z for z in rows if z["panel"]==name and (role==-1 or role==z["role"])]
            assert len(tests)==(288 if role<0 else 96)
            key=dict(seed=i,panel=name,role=role)
            scores=[]
            for mask in range(16):
                bit=lambda r,k:(r[k]>>mask)&1
                counts={k:sum(bit(z,k)for z in tests)for k in OUT}
                before,after=0,0
                groups=defaultdict(list)
                for r in tests:
                    for k in OUT:
                        real=r[k]&1
                        current=bit(r,k)
                        groups[r["group"],r["world"]].append(current)
                        before+=int(real>current)
                        after+=int(current>real)
                assert len(groups)==96 and all(len(v)==len(tests)//32 for v in groups.values())
                complete=sum(all(x) for x in groups.values())
                total=sum(counts.values())
                scores.append(total)
                assert total-scores[0]==after-before
                t["masks"].append(dict(**key,mask=mask,**counts,n=3*len(tests),
                         complete=complete,right=total,repairs=after,spoils=before))
            shifts=[0]*4
            for order in permutations(range(4)):
                stamp=0
                for j in order:
                    full=stamp|(1<<j)
                    shifts[j]+=scores[full]-scores[stamp]
                    stamp=full
            assert sum(shifts)==24*(scores[15]-scores[0])
            guess=-1 if role<0 else int(role==0)
            lead=0 if guess<0 else shifts[guess]-max(x for k,x in enumerate(shifts)if k!=guess)
            if name=="both":
                if role==-1:passed &= abs(scores[4]-scores[0])<10 and scores[15]<864
                else:passed &= lead>=24*24
            t["credit"].append(dict(**key,total=scores[0],examiner=scores[-1],**dict(zip(BITS,shifts)),
                  first_only=scores[1],edit_only=scores[2],gap_only=scores[4],ask_only=scores[8],
                  lead24=lead))
    t["decision"].append(dict(seed=i,predicted=int(passed)))

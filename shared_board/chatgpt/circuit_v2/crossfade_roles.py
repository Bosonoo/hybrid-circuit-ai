"""CROSSFADE. Exploratory directions and pair transitions on registered public trials."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossfade_cases as c
from loom_counts import rows,buckets
from report import output
from footlightsr_cases import RULES,FRESH
from footlights_cases import HEAD

def examine(root="crossfade"):
    source=list(rows("items",root))
    for (_,a),group in buckets(source,"seed","arm").items():
        f,=[w for w in rows("fits",root)if w["arm"]==a and w["seed"]==group[0]["seed"]]
        assert c.pin(group)==f["items"]
    panels=["easy","lines","period","after","phrasing"]
    data=[z for z in source if z["panel"]in panels]
    choices=[]
    for (i,a,p,j),t in buckets(data,"seed","arm","panel","j").items():
        assert len(t)==4 and all(q["part"]==k for k,q in enumerate(t))
        # Every adjacent twin has the same prefix and changes which line has marks.
        # Opposite instructions have the same marks at distances of two.
        index=(j//2)%len(RULES)if p=="easy"else (j//2)%len(FRESH)if p=="phrasing"else (j//3)%len(HEAD)
        hit=[q["hit"]for q in t]
        selected=sum(q["reject"]if n<2 else q["desired"]for n,q in enumerate(t))
        plain=sum(q["desired"]if n<2 else q["reject"]for n,q in enumerate(t))
        choices.append(dict(seed=i,arm=a,panel=p,j=j,rule=index,ok=int(all(hit)),both=sum(hit[:2])==2,
            one=sum(hit[2:])==2,request=sum(hit[r]and hit[r+2]for r in (0,1)),
            first=sum(hit[:2]),second=sum(hit[2:]),marked=selected,plain=plain,
            flip=sum(t[r]["top"]!=t[r+2]["top"]for r in (0,1)),
            reversed=int(all(q["reject"]and q["wrong"]>50000000 for q in t)),
            empty=sum(q["null"]for q in t)))
    for keep in (True,False):
        for key,t in buckets(choices,"seed","arm","panel",*["rule"]*int(keep)).items():
            i,a,p=key[:3]
            sample=key[3]if keep else -1
            yield dict(seed=i,arm=a,panel=p,rule=sample,n=len(t),**{k:sum(q[k]for q in t)for k in
                        ("ok","both","one","request","first","second","marked","plain","flip","reversed","empty")})


if __name__=="__main__":
    name="crossfade_roles"
    values=list(examine())
    assert len(values)==12*(12+4*3+8+5)
    if "--record"in sys.argv:
        for j in range(0,len(values),360):output(f"{name}_{j//360+1:03d}.csv",values[j:j+360])
    assert values==list(rows("roles","crossfade"))
    for v in values:
        if v["panel"]=="lines"and v["arm"]=="rc_product"and v["rule"]==-1:print(*v.values())

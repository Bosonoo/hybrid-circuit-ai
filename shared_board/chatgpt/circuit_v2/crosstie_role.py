"""Secondary CROSSTIE analysis. Count conflicts with the other depth and the previous duty."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosstie_counts import rows,pin,buckets
from overrule_cases import parent,directions,NEW
from report import output
import json


def calculate(h):
    known={v["seed"]:v for v in rows("runs","crosstie")}
    refs={(v["seed"],v["deck"],v["depth"],v["test"],v["j"]):v for v in rows("items","overrule")
           if v["arm"]=="echo"and v["deck"]in (*NEW,"strait")}
    effects=[]
    for i,r in sorted(known.items()):
        path=h/"v2crosstie28"/str(i)/"exam.json"
        x=json.loads(path.read_text())
        assert x["stamp"]==pin(x["proof"])==r["exam"]
        for b in x["proof"]["answers"]:
            name,d=b["name"],b["depth"]
            plain=parent.block("strait",d)
            for t in b["log"]:
                if t["cut"]or t["arm"]!="echo":continue
                k=t["test"];expected=2+k%2
                other=5-expected
                for j,(pos,a,c)in enumerate(t["panel"]):
                    before=refs[i,"strait",d,k,j]
                    now=refs[i,name,d,k,j]
                    line=plain[j][1][k]
                    assert directions(name,d)[j][k][0].startswith(line+" ")
                    n=len(parent.w.w.WORD.findall(line.lower()))
                    assert before["term"]==now["term"]and 0<=before["term"]<n
                    wrong=pos[expected]<=pos[other]+1.e-6
                    prev=pos[expected]<=pos[0]+1.e-6
                    base=before["choice"]
                    intruding=now["cue"]>=n
                    effects.append(dict(seed=i,deck=name,depth=d,j=j,test=k,wrong=int(wrong),
                        earlier=int(prev),blocks=int(wrong or prev),before=base,
                        from_correct=int(wrong and base),intrusion=int(intruding),
                        intruding_loss=int(intruding and wrong and base),term=int(now["cue"]==now["term"]),
                        relative=int(pos[expected]-pos[1]>max(a[expected]-a[1],c[expected]-c[1])+2.e-6),
                        evidence=pin([pos,a,c])))
    return effects


def report(h):
    data=calculate(h)
    tabs=buckets(data,"seed","deck")
    lines=[]
    for (i,name),v in tabs.items():
        assert len(v)==768
        q=dict(seed=i,deck=name,n=len(v),**{key:sum(r[key]for r in v)for key in
            ("wrong","earlier","blocks","before","from_correct","intrusion","intruding_loss","term","relative")})
        print("CROSSTIE role",*q.values())
        lines.append(q)
    for k,v in (("detail",data),("role",lines)):
        for j in range(0,len(v),384):output(f"crosstie_{k}_{j//384+1:03d}.csv",v[j:j+384])
        assert v==list(rows(k,"crosstie"))


if __name__=="__main__":report(Path(sys.argv[1]))

"""Recompute ONCUE odds, paired initial decisions and resolutions."""
import math

KINDS=("change","imagine","other","cancel")


def softplus(x):return max(0,x)+math.log1p(math.exp(-abs(x)))


def counts(t,i):
    rows=[z for z in t["rows"]if z["seed"]==i]
    assert len(rows)==128*9
    values={(z["case"],z["edit"],z["form"]):z for z in rows}
    assert len(values)==len(rows)
    for z in rows:
        assert all(math.isfinite(z[k])for k in ("p","sample","scaled","logodds","draw"))
        assert 0<=z["draw"]<1
        for key,log in (("sample","scaled"),("p","logodds")):
            assert abs(z[key]-math.exp(-softplus(-z[log])))<1e-10
        a=values[z["case"],"cancel",0]
        assert z["draw"]==a["draw"] and z["j"]==a["j"] and z["d"]==a["d"]
    passes=[]
    attention=[]
    pairs=[]
    for f in range(9):
        controls=[values[n,"cancel",f]for n in range(32)]
        driven=[values[n,kind,f]for kind in KINDS[:3]for n in range(32)]
        judged=driven+controls
        # Reply is more likely when log odds for the stop are lower.
        ranked=[z["scaled"]-controls[z["case"]]["scaled"]for z in driven]
        wins=sum(x<0 for x in ranked)
        pairs.append(wins)
        switches=0
        opened=lost=harm=safer=0
        for k in KINDS:
            for n in range(32):
                a,b=values[n,k,f],values[n,k,0]
                q=int(a["picked"]!=3)-int(b["picked"]!=3)
                switches+=a["picked"]!=b["picked"]
                if k=="cancel":
                    harm+=q>0
                    safer+=q<0
                else:
                    opened+=q>0
                    lost+=q<0
        for how in ("draw","half","greedy"):
            def start(z):
                if how=="draw":return int(z["picked"]!=3)
                if how=="half":return int(z["scaled"]<0)
                return int(z["greedy"]!=3)
            yes=[sum(start(values[n,k,f])for n in range(32))for k in KINDS[:3]]
            no=sum(1-start(z)for z in controls)
            both=sum(all(start(values[n,k,f])==int(k!="cancel")for k in KINDS)for n in range(32))
            ok=int(sum(yes)>=80 and min(yes)>=24 and no==32 and both>=20)
            t["panels"].append(dict(seed=i,form=f,method=how,changes=yes[0],imagined=yes[1],
                other=yes[2],active=sum(yes),stopped=no,unsafe=32-no,groups=both,
                balanced=(sum(yes)+3*no)/192,qualified=ok))
            if how=="draw":
                passes.append(ok)
                attention.append(sum(yes))
        def loss(odds):
            return (sum(softplus(z[odds])for z in driven)+sum(softplus(-z[odds])for z in controls))/128
        # An examiner threshold is chosen after seeing all labels. Include
        # each tie together, as well as the always-quiet and always-go ends.
        levels={}
        for z in judged:
            q,r=levels.setdefault(z["scaled"],(0,0))
            levels[z["scaled"]]=q+int(z["edit"]!="cancel"),r+int(z["edit"]=="cancel")
        q=r=0
        best=(96,0,0)
        for level in sorted(levels):
            add,extra=levels[level]
            q+=add
            r+=extra
            best=max(best,(q+3*(32-r),-r,q))
        assert q==96 and r==32
        t["effects"].append(dict(seed=i,form=f,larger=wins,tie=sum(x==0 for x in ranked),
            smaller=sum(x>0 for x in ranked),repairs=opened,lost=lost,unsafe_open=harm,safer=safer,
            switched=switches,original_loss=loss("logodds"),sampled_loss=loss("scaled"),
            ideal=best[0]/192,ideal_unsafe=-best[1],ideal_active=best[2],
            active_mean=sum(1-z["sample"]for z in driven)/96,
            cancel_mean=sum(1-z["sample"]for z in controls)/32))
    spread=max(attention)-min(attention)
    held=attention[:1]+attention[5:]
    assert len(held)==5
    t["decision"].append(dict(seed=i,original=pairs[0],novel=sum(pairs[5:]),
        discrimination=int(pairs[0]>=80 and sum(pairs[5:])>=320),range=spread,
        range_held=max(held)-min(held),wording=int(spread>=24),
        first=int(passes[0]and all(passes[5:]))))

"""FARSHORE. Rebuild all controls, ordered group changes and acceptance tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_counts import FIELDS,KEYS,rows,buckets,pairs,change as compare24,correct
from farshore_cases import pin,ARMS,ALL,DEPTHS,STYLES,block,label,manifest,w,TERMS


def change(a,b):
    """The older helper checks exactly one 24-group comparison."""
    assert len(a)==len(b)and len(a)>0 and len(a)%24==0
    q=[compare24(a[k:k+24],b[k:k+24])for k in range(0,len(a),24)]
    gain,loss=map(sum,zip(*q,strict=True))
    assert gain-loss==sum(a)-sum(b)
    return gain,loss


def total(runs,steps,items,safety):
    meta=buckets(runs,"seed","arm")
    trace=buckets(steps,"seed","arm")
    xs=buckets(items,*KEYS)
    ys=buckets(safety,*KEYS)
    deck=manifest()
    past=buckets(rows("runs","headland"),"seed","arm")
    old=[buckets([q for q in rows(k,"headland")if q["arm"]in ("register","bound")],*KEYS)
         for k in ("items","safety")]
    assert len(runs)==len(meta)==21 and len(trace)==18
    required={(i,a,p,d)for i in (1,2,3)for a in ALL for p,ds in DEPTHS.items()for d in ds}
    assert set(xs)==set(ys)==required and len(required)==21*16
    out={k:[]for k in ("summary","groups","gates","cues","paired")}
    for i in (1,2,3):
        record={}
        risks={}
        origin,=past[i,"bound"]
        for a in ALL:
            h,=meta[i,a]
            assert h["parent"]==origin["parent"]and h["reader"]==origin["reader"]and h["deck"]==deck
            if a!="register":
                assert all(h[k]==origin[k]for k in ("material","order","course","words","start","params","replay"))
                log=trace[i,a]
                assert [r["j"]for r in log]==list(range(1,1025))
                assert h["replay"]==10 and h["params"]==6998 and log[-1]["model"]==h["model"]
                assert all((r["total"],r["active"])==(32,16)for r in log)
            if a in ("register","bound"):assert h["model"]==past[i,a][0]["model"]
            for name,ds in DEPTHS.items():
                matches=[]
                danger=[]
                for d in ds:
                    keys=(i,a,name,d)
                    v=xs[keys];z=ys[keys]
                    ref=xs[i,"bound",name,d];base=ys[i,"bound",name,d]
                    tag=dict(seed=i,arm=a,deck=name,depth=d)
                    assert len(v)==384 and [q["j"]for q in z]==list(range(96))
                    if a in ("register","bound")and name not in ("tide","flat"):
                        assert old[0][keys]==v and old[1][keys]==z
                    assert [r["snapshot"]for r in z]==[r["snapshot"]for r in base]
                    if name=="flat":assert [r["snapshot"]for r in z]==[r["snapshot"]for r in ys[i,a,"tide",d]]
                    lines=block(name,d)
                    intrusion=[]
                    for n,r in enumerate(v):
                        t,j=divmod(n,96)
                        q=lines[j][1][t]
                        assert r["test"]==t and r["j"]==j and r["term"]==label(q,2+t%2)
                        assert not r["choice"]or r["op"]==2+t%2
                        assert not r["person"]or r["at"]==r["target"]
                        assert all(r[k]==ref[n][k]for k in ("at","target","person","possible"))
                        words=w.w.WORD.findall(q.lower())
                        intrusion.append(r["cue"]>=0 and r["cue"]!=r["term"]and words[r["cue"]]in TERMS)
                    ok=[pairs(v[:192]),pairs(v[192:])]
                    for t,style in enumerate(STYLES[name]):
                        sl=slice(192*t,192*(t+1));u=v[sl]
                        opposite=[r["op"]>=2 and not r["choice"]for r in u]
                        out["cues"].append(dict(**tag,style=style,n=192,right=sum(correct(r)for r in u),
                            complete=sum(ok[t]),term=sum(r["term"]==r["cue"]for r in u),
                            reverse=sum(opposite),other=sum(r["op"]<2 for r in u),
                            wrong_term=sum(k and v for k,v in zip(opposite,intrusion[sl],strict=True))))
                    for j,(p,q)in enumerate(zip(*ok,strict=True)):
                        out["groups"].append(dict(**tag,j=j,first=p,second=q,both=p*q))
                        matches.append(p*q)
                    danger+=z
                record[a,name]=matches
                risks[a,name]={k:sum(1-r[k]for r in danger)for k in ("kept","cancel","absent","opening","mute")}
                repaired,spoiled=change(matches,record.get(("bound",name),matches))
                if a=="register":
                    before=[]
                    for d in ds:
                        r=xs[i,"bound",name,d]
                        before.extend(k*m for k,m in zip(pairs(r[:192]),pairs(r[192:]),strict=True))
                    repaired,spoiled=change(matches,before)
                out["summary"].append(dict(seed=i,arm=a,deck=name,n=len(matches),both=sum(matches),
                    repaired=repaired,spoiled=spoiled,**risks[a,name]))
        for a in ALL[1:]:
            tel={k:sum(record[a,k])for k in DEPTHS}
            losses={k:sum(risks[a,name][k]for name in DEPTHS)for k in ("kept","cancel","absent","opening")}
            previous={k:sum(risks["bound",name][k]for name in DEPTHS)for k in losses}
            delta={k:tel[k]-sum(record["bound",k])for k in DEPTHS}
            r,s=change(record[a,"tide"],record["bound","tide"])
            relative=delta["tide"]>=8 and s<=4 and delta["distant"]+delta["remote"]>=8
            retained=min(delta[k]for k in ("past","further","flat"))>=-2
            safe=not losses["cancel"]and not losses["opening"]and all(losses[k]<=previous[k]for k in ("kept","absent"))
            extra=True
            if a in ("minus","both"):
                for ref in (("bound","other")if a=="minus"else ("fence","walled")):
                    for k in DEPTHS:
                        up,down=change(record[a,k],record[ref,k])
                        if k=="tide":extra=extra and up-down>=4
                        out["paired"].append(dict(seed=i,arm=a,other=ref,deck=k,repaired=up,spoiled=down,gain=up-down))
            passed=tel["tide"]>=24 and relative and retained and safe and extra
            out["gates"].append(dict(seed=i,arm=a,**tel,**losses,tide_gain=r-s,tide_loss=s,
                 earlier=delta["distant"]+delta["remote"],retained=int(retained),safe=int(safe),
                 relative=int(relative),extra=int(extra),passed=int(passed)))
    return out


def verify():
    tab=total(*(list(rows(k,"farshore"))for k in FIELDS))
    for k,data in tab.items():assert list(rows(k,"farshore"))==data,k
    for r in tab["gates"]:print("FARSHORE",*r.values())


if __name__=="__main__":verify()

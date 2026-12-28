"""SEMAPHORE. Rebuild all controls, ordered group changes and acceptance tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_counts import FIELDS,KEYS,rows,buckets,pairs,change as compare24,correct
from semaphore_cases import pin,ARMS,ALL,DEPTHS,STYLES,block,label,manifest,w,parent
from farshore_cases import TERMS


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
    past=buckets(rows("runs","farshore"),"seed","arm")
    old=[buckets([q for q in rows(k,"farshore")if q["arm"]in ("register","bound")],*KEYS)
         for k in ("items","safety")]
    assert len(runs)==len(meta)==18 and len(trace)==15
    required={(i,a,p,d)for i in (1,2,3)for a in ALL for p,ds in DEPTHS.items()for d in ds}
    assert set(xs)==set(ys)==required and len(required)==18*18
    out={k:[]for k in ("summary","groups","gates","cues","paired","effects")}
    for i in (1,2,3):
        record={}
        risks={}
        origin,=past[i,"bound"]
        for a in ALL:
            h,=meta[i,a]
            assert h["parent"]==origin["parent"]and h["reader"]==origin["reader"]and h["deck"]==deck
            if a!="register":
                assert all(h[k]==origin[k]for k in ("order","start","params","replay"))
                if a=="bound":
                    assert all(h[k]==origin[k]for k in ("material","course","words"))
                else:
                    key="twin"if a in ("neutral","twin")else "apart"
                    mirror=meta[i,key][0]
                    assert all(h[k]==mirror[k]for k in ("material","course","words"))
                    assert h["words"]==meta[i,"apart"][0]["words"]
                    assert meta[i,"twin"][0]["course"]!=meta[i,"apart"][0]["course"]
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
                    if a in ("register","bound")and name in parent.DEPTHS:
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
            passed=tel["strait"]>=32 and tel["tide"]>=24 and relative and retained and safe
            out["gates"].append(dict(seed=i,arm=a,**tel,**losses,tide_gain=r-s,tide_loss=s,
                 earlier=delta["distant"]+delta["remote"],retained=int(retained),safe=int(safe),
                 relative=int(relative),passed=int(passed)))
        for k,m,n in (("course","twin","apart"),("center","offset","apart"),
                      ("course","neutral","offset"),("center","neutral","twin")):
            dif={}
            for name in DEPTHS:
                up,down=change(record[m,name],record[n,name])
                dif[name]=up-down
                out["paired"].append(dict(seed=i,arm=m,other=n,deck=name,repaired=up,spoiled=down,gain=up-down))
            withdrawals=sum(risks[m,name]["cancel"]-risks[n,name]["cancel"]for name in DEPTHS)
            ok=(dif["strait"]>=6 and dif["tide"]>=4 and withdrawals<=0 and min(dif.values())>=-2)
            out["effects"].append(dict(seed=i,factor=k,arm=m,other=n,**dif,cancel=withdrawals,effect=int(ok)))
    return out


def verify():
    tab=total(*(list(rows(k,"semaphore"))for k in FIELDS))
    for k,data in tab.items():assert list(rows(k,"semaphore"))==data,k
    for r in tab["gates"]:print("SEMAPHORE",*r.values())


if __name__=="__main__":verify()

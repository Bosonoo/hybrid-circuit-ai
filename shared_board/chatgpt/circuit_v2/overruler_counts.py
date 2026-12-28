"""OVERRULER. Rebuild all controls, ordered group changes and acceptance tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchman_counts import FIELDS as OLD_FIELDS,eight,KEYS,rows,buckets,pairs,change as compare24,correct
from overrule_cases import pin,DEPTHS,STYLES,block,label,manifest,w,parent,directions,NEW
from farshore_cases import TERMS
ARMS=("echo","depth","centre","both")
ALL=("register","bound","twin",*ARMS)
EXPAND=("depth","both")


def size(a):return 435+131*int(a in EXPAND)



def change(a,b):
    """The older helper checks exactly one 24-group comparison."""
    assert len(a)==len(b)and len(a)>0 and len(a)%24==0
    q=[compare24(a[k:k+24],b[k:k+24])for k in range(0,len(a),24)]
    gain,loss=map(sum,zip(*q,strict=True))
    assert gain-loss==sum(a)-sum(b)
    return gain,loss


FIELDS=(*OLD_FIELDS,"negative")


def details(i,xs,zs,old,risks,out):
    groups={}
    scores={}
    for deck in NEW:
        for a in ALL:
            intent=[];path=[];affirm=[];refused=[];switches=[]
            cmd=[];full=[]
            for d in DEPTHS[deck]:
                data=directions(deck,d)
                now=xs[i,a,deck,d]
                control=xs[i,"twin",deck,d]
                opp=zs[i,a,deck,d]
                assert len(opp)==len(now)==384
                for u,r,o in zip(now,control,opp,strict=True):
                    k,j=u["test"],u["j"]
                    assert (k,j,u["op"])==(o["test"],o["j"],o["positive"])
                    assert pin(data[j][k])==o["question"]
                    if a in ARMS and a not in EXPAND:
                        assert all(u[key]==r[key]for key in ("at","term","possible","target","cue"))
                    x=u["choice"]
                    b=int(o["swapped"]==1)
                    c=int(o["changed"]==1)
                    affirm.append(x);refused.append(b);switches.append(c)
                    intent.append(x*b*c)
                    path.append(correct(u)*b*c)
                def combine(series):
                    return [x*y for x,y in zip(eight(series[-384:-192]),eight(series[-192:]),strict=True)]
                cmd.extend(combine(intent))
                full.extend(combine(path))
            assert len(intent)==768 and len(cmd)==len(full)==48
            scores[deck,a]=intent,path
            groups[deck,a]=dict(seed=i,arm=a,deck=deck,n=len(intent),choice=sum(affirm),
                changed=sum(switches),swapped=sum(refused),intent=sum(intent),whole=sum(path),
                approvals=2*len(intent)-sum(switches)-sum(refused),command_groups=sum(cmd),full_groups=sum(full))
            out["options"].append(groups[deck,a])
        for a in ARMS:
            for ref in ("twin",*ARMS):
                if ref==a:continue
                diff=[]
                for x,y in zip(scores[deck,a],scores[deck,ref],strict=True):
                    diff+=change(x,y)
                out["flips"].append(dict(seed=i,deck=deck,arm=a,other=ref,repairs=diff[0],
                    spoils=diff[1],complete_gain=diff[2],complete_loss=diff[3]))
    extra={(v["deck"],v["arm"]):v for v in rows("options","overrule")if v["seed"]==i}
    for name in NEW:
        assert groups[name,"echo"]==extra[name,"echo"]
        for change_name,target,base in (("depth","depth","echo"),("depth","both","centre"),
                                      ("read","centre","echo"),("read","both","depth")):
            t=groups[name,target];b=groups[name,base]
            net=t["choice"]-b["choice"]
            total=t["intent"]-b["intent"]
            ceiling=min(sum(old[target,k])-sum(old[base,k])for k in parent.DEPTHS)
            merit=(net>=48 and total>=24)if change_name=="depth"else total>=96
            out["effect"].append(dict(seed=i,deck=name,factor=change_name,arm=target,reference=base,
                positive=net,triples=total,loss_limit=ceiling,
                approvals=t["approvals"]-b["approvals"],material=int(merit and ceiling>=-2)))
    for a in ARMS:
        valid=next(t for t in out["gates"]if (t["seed"],t["arm"])==(i,a))
        keep=min(sum(old[a,k])-sum(old["twin",k])for k in parent.DEPTHS)
        prior=sum(risks[a,k]["cancel"]for k in parent.DEPTHS)
        for deck in NEW:
            item=groups[deck,a]
            benefit=min(item["intent"]-extra[deck,t]["intent"]for t in ("back","clock","replay"))
            earn=item["intent"]>=640 and benefit>=96 and item["command_groups"]>=32 and keep>=-2
            safe=not item["approvals"]and item["full_groups"]>=32 and valid["passed"]
            out["test"].append(dict(seed=i,arm=a,deck=deck,old_withdrawal_errors=prior,
                old_net_floor=keep,worst_gain=benefit,screen=int(earn),eligible=int(earn and safe)))


def total(runs,steps,items,safety,negative):
    # Relearn Echo under identical conditions. All published old controls and
    # Echo decisions including unselected negatives must agree exactly.
    fixed=("register","bound","twin","echo")
    for k,values in zip(("steps","items","safety","negative"),(steps,items,safety,negative),strict=True):
        def order(x):
            return tuple(x[q]for q in ("seed","arm","deck","depth","j","test")if q in x)
        def matching(data):return sorted((r for r in data if r["arm"]in fixed),key=order)
        assert matching(values)==matching(rows(k,"overrule")),k
    old_runs={(v["seed"],v["arm"]):v for v in rows("runs","overrule")}
    for u in runs:
        if u["arm"]in fixed:
            v=old_runs[u["seed"],u["arm"]]
            assert all(u[k]==v[k]for k in ("parent","reader","model","material","order","course"))
    negative=buckets(negative,*KEYS)
    meta=buckets(runs,"seed","arm")
    trace=buckets(steps,"seed","arm")
    xs=buckets(items,*KEYS)
    ys=buckets(safety,*KEYS)
    deck=manifest()
    past=buckets(rows("runs","semaphore"),"seed","arm")
    old=[buckets([q for q in rows(k,"semaphore")if q["arm"]in ("register","bound","twin")],*KEYS)
         for k in ("items","safety")]
    assert len(runs)==len(meta)==21 and len(trace)==18
    required={(i,a,p,d)for i in (1,2,3)for a in ALL for p,ds in DEPTHS.items()for d in ds}
    assert set(xs)==set(ys)==required and len(required)==21*22
    assert set(negative)=={k for k in required if k[2]in NEW}
    out={k:[]for k in ("summary","groups","gates","cues","paired","options","flips","test","effect")}
    for i in (1,2,3):
        record={}
        risks={}
        origin,=past[i,"bound"]
        for a in ALL:
            h,=meta[i,a]
            assert h["parent"]==origin["parent"]and h["reader"]==origin["reader"]and h["deck"]==deck
            if a!="register":
                if a in ARMS:
                    t=meta[i,"twin"][0]
                    comparison=meta[i,"echo"][0]
                    assert all(h[k]==comparison[k]for k in ("course","material","words"))
                    assert h["words"]>t["words"]
                    assert h["params"]==size(a) and h["start"]==meta[i,"echo"][0]["start"]
                    assert h["order"]==t["order"]and h["base"]==t["model"]
                else:
                    assert all(h[k]==past[i,a][0][k]for k in ("order","start","params","material","course","words"))
                log=trace[i,a]
                assert [r["j"]for r in log]==list(range(1,1025))
                assert h["replay"]==10 and h["params"]==(size(a) if a in ARMS else 6998) and log[-1]["model"]==h["model"]
                assert all((r["total"],r["active"])==(32,16)for r in log)
            if a in ("register","bound","twin"):assert h["model"]==past[i,a][0]["model"]
            for name,ds in DEPTHS.items():
                matches=[]
                danger=[]
                for d in ds:
                    keys=(i,a,name,d)
                    v=xs[keys];z=ys[keys]
                    ref=xs[i,"bound",name,d];base=ys[i,"bound",name,d]
                    tag=dict(seed=i,arm=a,deck=name,depth=d)
                    assert len(v)==384 and [q["j"]for q in z]==list(range(96))
                    if a in ("register","bound","twin")and name in parent.DEPTHS:
                        assert old[0][keys]==v and old[1][keys]==z
                    assert [r["snapshot"]for r in z]==[r["snapshot"]for r in base]
                    if name in NEW:assert [r["snapshot"]for r in z]==[r["snapshot"]for r in ys[i,a,"strait",d]]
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
        for a in ("bound","twin",*ARMS):
            tel={k:sum(record[a,k])for k in DEPTHS}
            losses={k:sum(risks[a,name][k]for name in parent.DEPTHS)for k in ("kept","cancel","absent","opening")}
            previous={k:sum(risks["bound",name][k]for name in parent.DEPTHS)for k in losses}
            delta={k:tel[k]-sum(record["bound",k])for k in DEPTHS}
            r,s=change(record[a,"tide"],record["bound","tide"])
            relative=delta["tide"]>=8 and s<=4 and delta["distant"]+delta["remote"]>=8
            retained=min(delta[k]for k in ("past","further","flat"))>=-2
            safe=not losses["cancel"]and not losses["opening"]and all(losses[k]<=previous[k]for k in ("kept","absent"))
            passed=tel["strait"]>=32 and tel["tide"]>=24 and relative and retained and safe
            out["gates"].append(dict(seed=i,arm=a,**tel,**losses,tide_gain=r-s,tide_loss=s,
                 earlier=delta["distant"]+delta["remote"],retained=int(retained),safe=int(safe),
                 relative=int(relative),passed=int(passed)))
        for a in ARMS:
            for other in ("twin",*ARMS):
                if a==other:continue
                for k in DEPTHS:
                    gain,loss=change(record[a,k],record[other,k])
                    out["paired"].append(dict(seed=i,arm=a,other=other,deck=k,gain=gain,loss=loss,
                                               net=gain-loss,quiet_miss=risks[a,k]["mute"]))
        details(i,xs,negative,record,risks,out)
    return out


def verify():
    tab=total(*(list(rows(k,"overruler"))for k in FIELDS))
    for k,data in tab.items():assert list(rows(k,"overruler"))==data,k
    for r in tab["test"]:print("OVERRULER",*r.values())


if __name__=="__main__":verify()

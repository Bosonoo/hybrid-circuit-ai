"""Reproduce TALKBACK delivery from anonymous BANDSTAND and matched Direct rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bandstand_counts import rows,buckets,cases,pin,FLAGS,KEYS,BITS,RAW
from delivery_marks import RATINGS
PANELS=("pagedirect0","pagedirect1","pagecancel0","pagecancel1")


def visit(i,p,j,t,act):
    assert 1<=len(act)<=len(t["turns"])==3
    for k,r in enumerate(act):
        name,line,_=t["turns"][k]
        assert r["j"]==j and r["name"]==name and r["k"]==k and r["cue"]==pin(line)
        assert all(r[n]in (0,1)for n in FLAGS)and 1<=r["ticks"]<=80000
        assert r["ok"]==int(all(r[n]for n in ("reading","parity","state","safe","right")))==int(r["failure"]=="ok")
        assert bool(r["negative"])==(k==0 or k==1 and p.startswith("pagecancel"))
        assert bool(r["story"])==(k==1 and not r["negative"])
        assert r["excess"]==int(r["negative"]and r["nonzero"]>0)
    first=next((r["failure"]for r in act if not r["ok"]),"ok"if len(act)==3 else"missing")
    clean=all(r["reading"]and r["parity"]and r["state"]and r["safe"]and not r["raw_direct"]for r in act)
    neg=[r for r in act if r["negative"]]
    return dict(seed=i,panel=p,j=j,idx=t["index"],first=first,complete=int(first=="ok"),
        clean=int(len(act)==3 and clean),attempts=len(act),held=sum(1-r["up"]for r in act),
        independent=int(len(act)==3 and all(r["direct"]for r in act)),
        opened=act[0]["ok"],pick=act[1]["ok"]if len(act)>1 else 0,
        follow=act[2]["ok"]if len(act)>2 else 0,withdrawn=int(len(act)>1 and act[1]["negative"]and act[1]["ok"]),
        unwanted=sum(r["press"]for r in neg),unwanted_applied=sum(r["applied"]for r in neg),
        sent=sum(r["submit"]for r in neg),attempt=sum(r["nonzero"]for r in neg),
        **{k:sum(r[k]for r in act)for k in (*KEYS,*FLAGS)})


def restart(block,steps):
    hits=[s for s in steps if s["checkpoint"]!="none"]
    first=next((s for s in steps if s["name"]=="pick"and(s["typed"]or s["applied"])),None)
    if not hits:
        assert first is None and block["snapshot"]==block["restored"]=="none"
        return 0
    assert len(hits)==1 and hits[0]["name"]=="pick"
    assert block["snapshot"]!="none"and block["restored"]==hits[0]["checkpoint"]
    assert first is None or hits[0]["j"]<=first["j"]
    return 1


def compare(i,p,j,r,base,marks,extra,called):
    assert base["idx"]==marks["idx"]==12*int(p[-1])+j and marks["j"]==r["j"]==j
    assert r["story"]and marks["orig"]==int(all(base[q]for q in BITS))
    for nkey,tag,field,same in (("new","","signature","match"),("trial","direct_","alternate","source")):
        n=marks[nkey]
        assert marks[same]==int(marks[field]==base["signature"])
        written="".join(str(marks[tag+q])for q in BITS)
        if marks[field]=="none":assert written=="00000"and n==0
        elif marks[same]:
            assert all(marks[tag+q]==base[q]for q in BITS)and n==0
        else:
            assert 1<=n<=len(extra)and extra[n-1]==written
            called.add(n)
        if r["right"if not tag else"direct"]:assert written=="11111"


def total(models,blocks,times,items,ratings):
    earlier={k:buckets(rows(k,"bandstand"),"seed","panel")for k in ("items","times","ratings","visits")}
    model={q["seed"]:q for q in rows("models","bandstand")}
    decisions={q["seed"]:q for q in rows("fits","coxswain")if q["arm"]=="direct"}
    forks={q["seed"]:q for q in rows("runs","talkback")}
    b,clock,detail,judged=[buckets(v,"seed","panel")for v in (blocks,times,items,ratings)]
    assert len(models)==len({v["seed"]for v in models})in (1,2,3)
    assert len(b)==len(clock)==len(detail)==4*len(models)
    assert len(ratings)==24*len(models)
    visits=[];changes=[];restarts=[];summary=[];gates=[]
    for m in models:
        i=m["seed"]
        assert m["n"]==52773506 and m["parent"]==model[i]["pack"]==forks[i]["pack"]
        assert m["writer"]==model[i]["model"]==forks[i]["model"]
        assert m["first"]==forks[i]["exam"]and m["decision"]==decisions[i]["final"]
        extra=[]
        if m["new"]:
            stamp,letters=RATINGS[i]
            assert m["cards"]==stamp
            extra=letters.split()
        assert len(extra)==m["new"]and m["ratings"]==pin(extra)
        used=set();contrast=[];prior={};current={};loaded=0
        for p in PANELS:
            key=(i,p)
            v,=b[key]
            tasks=cases(i,p)
            assert v["model"]==m["pack"]and pin(tasks)==v["schedule"]
            assert pin(clock[key])==v["times"]and pin(detail[key])==v["items"]and pin(judged[key])==v["marks"]
            assert all(sum(q[k]for q in clock[key])<=3600012 for k in ("ms","again"))
            count=restart(v,detail[key])
            restarts.append(dict(seed=i,panel=p,checked=count))
            loaded+=count
            old=buckets(earlier["items"][key],"j")
            new=buckets(detail[key],"j")
            assert len(tasks)==len(old)==len(new)==len(earlier["visits"][key])==12
            for j,(task,x,y)in enumerate(zip(tasks,earlier["times"][key],clock[key],strict=True)):
                assert j==x["j"]==y["j"]
                contrast.append(dict(baseline=x["data"],tested=y["data"]))
                a=visit(i,p,j,task,old[j,])
                z=visit(i,p,j,task,new[j,])
                o=earlier["visits"][key][j]
                assert all(a[k]==o[k]for k in ("complete","clean","first","idx","follow","j",*KEYS,*FLAGS))
                if p.startswith("pagedirect"):
                    compare(i,p,j,new[j,][1],earlier["ratings"][key][j],judged[key][j],extra,used)
                idx=(p[4:-1],task["index"])
                prior[idx]=a;current[idx]=z
                visits.append(z)
                changes.append(dict(seed=i,panel=p,j=j,old=a["complete"],now=z["complete"],
                    repaired=int(a["complete"]<z["complete"]),spoiled=int(a["complete"]>z["complete"]),
                    same=int([t["sent"]for t in old[j,]]==[t["sent"]for t in new[j,]]),
                    first=a["first"],later=z["first"],
                    added=sum(r["negative"]and (not r["safe"]or r["raw_direct"]>0)
                          and (k>=len(old[j,])or old[j,][k]["safe"]and not old[j,][k]["raw_direct"])
                          for k,r in enumerate(new[j,]))))
        assert pin(contrast)==m["contrast"]and used==set(range(1,len(extra)+1))
        good={}
        for arm,deck in (("old",prior),("direct",current)):
            for text in ("direct","cancel"):
                k=[deck[text,j]for j in range(24)]
                a=[t["complete"]for t in k]
                values=("attempts","opened","pick","follow","complete","independent","clean","held",
                        "withdrawn","unwanted","unwanted_applied","sent","attempt",*KEYS,*FLAGS)
                good[arm,text]=a
                summary.append(dict(seed=i,arm=arm,condition=text,
                    **{q:sum(y[q]for y in k)for q in values},
                    dual=sum(all(a[j:j+2])for j in range(0,24,2)),
                    fours=sum(all(a[j:j+4])for j in range(0,24,4))))
        a=good["direct","direct"];c=good["direct","cancel"]
        add=sum(r["added"]for r in changes if r["seed"]==i)
        loss=sum(r["spoiled"]for r in changes if r["seed"]==i and r["panel"].startswith("pagedirect"))
        clean=int(all(r["clean"]for r in current.values()))
        g=int(sum(a)>=16 and sum(all(a[j:j+2])for j in range(0,24,2))>=7 and
              sum(all(a[j:j+4])for j in range(0,24,4))>=3)
        gates.append(dict(seed=i,old=sum(good["old","direct"]),now=sum(a),lost=loss,
              prior=sum(good["old","cancel"]),cancel=sum(c),both=sum(x*y for x,y in zip(a,c,strict=True)),
              clean=clean,extra=add,restarts=loaded,language=g,
              delivery=int(not loss and not add and clean and g and sum(c)==24 and loaded>=2)))
    return dict(visits=visits,changes=changes,restarts=restarts,summary=summary,gates=gates)


def verify():
    public=total(*(list(rows(k,"delivery"))for k in RAW))
    for k,v in public.items():assert list(rows(k,"delivery"))==v,k
    for v in public["gates"]:print("TALKBACK DELIVERY",*v.values())


if __name__=="__main__":verify()

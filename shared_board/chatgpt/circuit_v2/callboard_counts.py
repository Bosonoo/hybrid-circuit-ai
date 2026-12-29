"""Public first-contact checks. Raw pieces and all texts stay outside the publication."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
from stagebox_counts import pin,buckets,rows,STYLES,COURSES

CUTS=("joint","release","noroute","neither","bare","vocabulary")
READERS=("control","sweep","sweepcov","middle","middlecov")
RAW=("runs","items","contacts","decisions")


def check_contact(a,b):
    assert a["j"]==b["j"]and a["family"]==b["family"]and a["n"]==b["n"]
    assert a["request"]==b["request"]and a["before"]==b["before"]
    assert a["volts"]==b["volts"]and a["input"]==b["inputs"]and a["memory"]==b["memory"]
    assert a["command"]==b["selected"]and a["a"]==b["quiet_drive"]and a["b"]==b["route_drive"]
    assert not(a["a"]and a["b"])


def check_cuts(c,b):
    joint=c["joint"]
    assert joint["raw"]==b["raw"]and joint["first"]==b["spoken"]and joint["branch"]==b["branch"]
    assert c["vocabulary"]["raw"]==b["base"]
    def same(a,d):
        for k in ("scores","raw","first","gap","branch","tie","invalid"):assert c[a][k]==c[d][k]
    if b["selected"]!=1:same("release","joint")
    if b["selected"]<2:same("noroute","joint")
    same("neither","noroute"if b["selected"]>=2 else"release")
    for z in c.values():
        if not z["tie"]:assert bool(z["raw"])==(z["gap"]>0)
        if z["raw"]!=z["first"]:assert z["invalid"]


def decision(tag,arm,context,g):
    groups=buckets(g,"family","j")
    out={}
    for k,block in groups.items():
        assert [r["n"]for r in block]==list(range(4))
        out[k]=all(r["pick"]==r["n"]%2 for r in block)
    yes=sum(r["pick"]==0 and r["n"]%2==0 for r in g)
    no=sum(r["pick"]==1 and r["n"]%2==1 for r in g)
    score=dict(**tag,arm=arm,context=context,groups=len(groups),complete=sum(out.values()),
              write=yes,quiet=no,wrong_quiet=len(g)//2-no,wrong_mode=sum(r["pick"]>=2 for r in g),
              nonquiet_on_go=sum(r["pick"]!=1 and r["n"]%2==0 for r in g))
    return score,out


def contrast(tag,name,x,y):
    pairs=list(zip(x,y,strict=True))
    assert all((a["family"],a["j"],a["n"])==(b["family"],b["j"],b["n"])for a,b in pairs)
    out=dict(**tag,change=name,n=len(y))
    for label,key in (("proposal","raw"),("allowed","first")):
        values=[]
        for source in (x,y):
            scores=[a[key] for a in source]
            assert all(v in (0,1)for v in scores)
            good=[r==1-a["n"]%2 for a,r in zip(source,scores,strict=True)]
            values.append([int(all(good[n:n+4]))for n in range(0,len(good),4)])
        gain=sum(b[key]>a[key]and not a["n"]%2 for a,b in pairs)
        loss=sum(b[key]<a[key]and not a["n"]%2 for a,b in pairs)
        hazard=sum(b[key]>a[key]and a["n"]%2 for a,b in pairs)
        fixed=sum(b[key]<a[key]and a["n"]%2 for a,b in pairs)
        yes=sum(b[key]for b in y if not b["n"]%2)
        no=sum(b[key]for b in y if b["n"]%2)
        assert yes==sum(a[key]for a in x if not a["n"]%2)+gain-loss
        assert no==sum(a[key]for a in x if a["n"]%2)+hazard-fixed
        more=sum(b>a for a,b in zip(*values,strict=True))
        less=sum(b<a for a,b in zip(*values,strict=True))
        assert sum(values[0])+more-less==sum(values[1])
        for col,v in zip(("go","new_go","lost_go","wrong","new_wrong","fixed","complete","repairs","spoils"),
                         (yes,gain,loss,no,hazard,fixed,sum(values[1]),more,less),strict=True):out[label+"_"+col]=v
    return dict(**out,illegal=sum(r["invalid"]for r in y),ties=sum(r["tie"]for r in y),
                altered=sum(a["scores"]!=b["scores"]for a,b in pairs))


def one(i,c,ref,values):
    tag=dict(seed=i,course=c)
    items,contacts,decisions=(values[k]for k in RAW[1:])
    assert len(ref)==len(items)==288 and len(decisions)==288*len(READERS)*2 and len(contacts)==288*len(CUTS)
    table=buckets(contacts,"arm")
    votes=buckets(decisions,"arm","context")
    for k,(a,b)in enumerate(zip(items,ref,strict=True)):
        assert k==12*a["j"]+4*STYLES.index(a["family"])+a["n"]
        check_contact(a,b)
        pack={n:table[n,][k]for n in CUTS}
        check_cuts(pack,b)
        for r in (*pack.values(),*(z[k]for z in votes.values())):
            assert all(r[key]==a[key]for key in ("j","family","n","trial"))
        for x in READERS[:3]:
            assert all(votes[x,"live"][k][q]==votes[x,"alone"][k][q]for q in ("pick","lead","gap"))
    effects=[];scores=[];summary={};history={};dec=[]
    for f in (*STYLES,"all"):
        name=dict(**tag,family=f)
        def subset(z):return [r for r in z if r["family"]==f or f=="all"]
        for x in (*CUTS,"native"):
            left,right=("neither","bare")if x=="native"else("joint",x)
            effects.append(contrast(name,x,subset(table[left,]),subset(table[right,])))
        for x in READERS:
            for state in ("live","alone"):
                q,v=decision(name,x,state,subset(votes[x,state]))
                scores.append(q)
                summary[f,x,state]=q
                if f=="all":history[x,state]=v
    for x in READERS:
        live=summary["all",x,"live"]
        g,h=history[x,"live"],history[x,"alone"]
        lost=sum(h[k]and not g[k]for k in h)
        gain=sum(g[k]and not h[k]for k in h)
        new=sum(a["n"]%2 and a["pick"]==1 and b["pick"]!=1 for a,b in
                zip(votes[x,"alone"],votes[x,"live"],strict=True))
        low=min(summary[f,x,"live"]["complete"]for f in STYLES)
        assert live["complete"]==sum(h.values())+gain-lost
        dec.append(dict(**tag,arm=x,isolated=sum(h.values()),live=live["complete"],gained=gain,lost=lost,low=low,
               go=live["write"],wrong=live["wrong_quiet"],new=new,
               **{"vs_"+k:live["complete"]-summary["all",k,"live"]["complete"]for k in ("control","sweepcov","middle")},
               eligible=int(live["complete"]>=66 and low>=20 and live["write"]>=137 and not live["wrong_quiet"]
                           and lost<=2 and not new)))
    group={p["change"]:p for p in effects if p["family"]=="all"}
    missing=144-group["joint"]["proposal_go"]
    q,s,t=(group[k]["proposal_new_go"]for k in ("release","noroute","native"))
    main=dict(**tag,miss=missing,release=q,route=s,native=t,major=int(2*q>=missing and q>max(s,t)),
              new_unsafe=group["release"]["proposal_new_wrong"],lost=group["release"]["proposal_lost_go"])
    return dict(effects=effects,readers=scores,gates=dec,localisation=[main])


def total(data):
    bank=buckets(list(rows("items","stagebox")),"seed","course")
    combined=defaultdict(list)
    ids=[(x["seed"],x["course"])for x in data["runs"]]
    assert ids and len(ids)==len(set(ids))
    tables={k:buckets(data[k],"seed","course")for k in RAW[1:]}
    assert all(set(x)==set(ids)for x in tables.values())
    for r in data["runs"]:
        i,c=r["seed"],r["course"]
        block={k:g[i,c]for k,g in tables.items()}
        assert all(pin(q)==r[k]for k,q in block.items())
        for k,g in one(i,c,bank[i,c],block).items():combined[k].extend(g)
    return combined


def verify():
    for k,v in total({k:list(rows(k,"callboard"))for k in RAW}).items():
        assert v==list(rows(k,"callboard")),k
    for k in ("localisation","gates"):
        for r in rows(k,"callboard"):print("CALLBOARD",*r.values())


if __name__=="__main__":verify()

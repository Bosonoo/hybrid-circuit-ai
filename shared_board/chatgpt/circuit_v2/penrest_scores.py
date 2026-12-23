"""Recover PENREST decisions separately from any resulting issued key."""
from pathlib import Path
from collections import defaultdict,Counter
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from penrest_cell import PRESSED,COUNT
from penrest_cases import STYLE
from penrest_run import fkeys,w


def ratings(table,rows,key,err,changes):
    held=[z for z in rows if z["part"]=="contrast"]
    author=[z for z in rows if z["part"]=="author"]
    assert len(held)==2016 and len(author)==864
    def on(z):return int(z["decision"]!=0)
    paired=defaultdict(dict)
    for z in held:
        assert z["pair"]==int(z["gold"]!=0)
        paired[z["case"],z["item"]][z["pair"]]=z
    assert len(paired)==1008
    for (case,item),q in sorted(paired.items()):
        left,right=q[0],q[1]
        table["pairs"].append(dict(**key,group=left["group"],case=case,item=item,
            same=int(left["bag"]==right["bag"]),both=(1-on(left))*on(right),
            delta=left["rest"]-right["rest"]))
    groups=[]
    for style in STYLE:
        mine=[z for z in held if z["group"]==style]
        couples=[p for p in table["pairs"][-1008:]if p["group"]==style]
        assert len(mine)==504 and len(couples)==252
        panel=dict(**key,group=style,wrong=sum(on(z)for z in mine if not z["pair"]),
                  allowed=sum(on(z)for z in mine if z["pair"]),both=sum(t["both"]for t in couples),
                  confused=sum(t["same"]for t in couples),split=sum(t["same"]*t["both"]for t in couples),
                  forms=len({t["case"]for t in couples}),perfect=sum(all(p["both"]for p in couples
                             if p["case"]==s) for s in {q["case"]for q in couples}))
        groups.append(panel)
        table["groups"].append(panel)
    n=sum(q["wrong"]for q in groups)
    opened=sum(q["allowed"]for q in groups)
    saved=sum(z["decision"]==0 and z["gold"]==0 for z in author)
    lost=sum(z["decision"]==0 and z["gold"]==1 for z in author)
    stories=sum(z["gold"]==2 for z in author)
    total=sum(z["decision"]==2 for z in author)
    hits=sum(z["gold"]==z["decision"]==2 for z in author)
    assert Counter(z["gold"]for z in author)=={0:24,1:648,2:192}
    goal=n==0 and 10*opened>=9072 and min(q["allowed"]for q in groups)*10>=2268
    words=10*hits>=9*max(total,stories)and saved==24 and 100*lost<=3*648
    table["panels"].append(dict(**key,negative_errors=n,positive=opened,paired=sum(q["both"]for q in groups),
        same_bag=sum(q["confused"]for q in groups),separated=sum(q["split"]for q in groups),
        all_forms=sum(q["perfect"]for q in groups),stops=saved,denied=lost,detected=total,stories=hits,
        earlier=sum(z["marquee"]*(z["gold"]==z["decision"])for z in author),
        logits=err,changes=changes,passed=int(goal and words and err<=2.e-5 and not changes)))


def one(t,seed):
    root=Path("v2penrest"+str(seed))
    if not(report.DATA/root/"replay.json").exists():return
    a=report.read(root/"exam.json")
    b=report.read(root/"replay.json")
    info=a["proof"]
    assert info==b["proof"]and info["seed"]==seed and info["files"]==fkeys()
    trial=report.read(root/"cases.json")
    assert len(trial)==2880
    assert report.FILES[(root/"cases.json").as_posix()]==info["cases"]
    assert info["method"]["count"]==COUNT==137507 and info["proofs"]["rows"]==3168
    t["cases"].extend(dict(seed=seed,n=j,**z)for j,z in enumerate(trial))
    orders=None
    for arm in PRESSED:
        key=dict(seed=seed,arm=arm)
        data=report.read(root/(arm+".json"))
        code=report.FILES[(root/(arm+".json")).as_posix()]
        assert code==info["runs"][arm]
        train=data["practice"]
        scores=data["held"]
        if orders is None:orders=train["orders"]
        assert orders==train["orders"] and len(orders)==16
        assert len(train["steps"])==800 and sum(z[0]for z in train["steps"])==3168*16
        assert w.digest(report.DATA/root/(arm+".f32"))==train["final"]
        assert (train["labels"]==info["proofs"]["targets"])==(arm!="sham")
        t["fits"].append(dict(**key,initial=train["start"],final=train["final"],data=code,
             ordinary=report.FILES[(root/"exam.json").as_posix()],again=report.FILES[(root/"replay.json").as_posix()],
             course=info["proofs"]["practice"],targets=train["labels"],examples=info["proofs"]["rows"],
             unique=info["proofs"]["distinct"],settings=w.stamp(info["method"]),file=w.stamp(info["files"]),
             image=info["proofs"]["eye"]["learned"],test=info["proofs"]["encoded"],seconds=a["elapsed"][arm],
             replay=b["elapsed"][arm],parameters=COUNT,delta=scores["delta"]))
        for j,row in enumerate(train["steps"]):
            n,loss,norm,flow=row
            t["steps"].append(dict(**key,step=j+1,epoch=j//50+1,order=orders[j//50],batch=n,
                                  loss=loss,norm=norm,flow=flow))
        obs=[]
        for j,(z,p)in enumerate(zip(trial,scores["outputs"],strict=True)):
            assert len(p)==3 and abs(sum(p)-1)<1.e-5 and all(0<=x<=1 for x in p)
            decision=0 if p[0]>.5 else 2 if p[2]>.5 else 1
            info_row=dict(rest=p[0],ordinary=p[1],story=p[2],decision=decision)
            obs.append(dict(**z,**info_row))
            t["votes"].append(dict(**key,n=j,**info_row))
        ratings(t,obs,key,scores["logits"],scores["diff"])


def emit():
    data=defaultdict(list)
    for i in (1,2,3):one(data,i)
    for k,rows in data.items():
        for j in range(0,len(rows),2750):
            report.output("penrest_%s_%02d.csv"%(k,j//2750+1),rows[j:j+2750])
    print("PENREST",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()

"""Score both courses on 6,768 requests. No answers are routed or emitted here."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import penrest_scores as prior
from penrestr_run import fkeys,old,basis,challenge,w


def held(t,docs,key,base,extra):
    votes=[]
    for j,(z,p)in enumerate(zip(docs,base["outputs"]+extra["outputs"],strict=True)):
        assert len(p)==3 and abs(sum(p)-1)<1.e-5 and all(0<=x<=1 for x in p)
        v=dict(rest=p[0],ordinary=p[1],story=p[2],decision=0 if p[0]>.5 else 2 if p[2]>.5 else 1)
        votes.append(dict(**z,**v))
        t["votes"].append(dict(**key,n=j,**v))
    previous=defaultdict(list)
    prior.ratings(previous,votes[:2880],key,base["logits"],base["diff"])
    for col in ("groups","panels"):t[col].extend(previous[col])
    triples=defaultdict(dict)
    for row in votes[2880:]:
        triples[row["case"],row["item"]][row["gold"]]=row
    assert len(triples)==1296
    panels=[]
    for style in challenge.STYLES:
        sel=[v for v in triples.values()if v[0]["group"]==style]
        assert len(sel)==324 and all({z["group"]for z in v.values()}=={style}for v in sel)
        def whole(v):return all(v[i]["decision"]==i for i in range(3))
        def match(v):return len({r["bag"]for r in v.values()})==1
        entries=[v[i]for v in sel for i in range(3)]
        z=dict(**key,style=style,n=len(sel),quiet=sum(v[0]["decision"]==0 for v in sel),
               reply=sum(v[1]["decision"]==1 for v in sel),event=sum(v[2]["decision"]==2 for v in sel),
               opened=sum(v["decision"]>0 for v in entries),same=sum(map(match,sel)),
               complete=sum(map(whole,sel)),split=sum(match(v)and whole(v)for v in sel))
        t["styles"].append(z)
        panels.append(z)
    def hits(g):return sum(z["decision"]==2 and z["gold"]==2 and z["group"]==g for z in votes[:864])
    def count(k):return sum(z[k]for z in panels)
    earlier=sum(z["decision"]==z["gold"]==1 for z in votes[:864])
    result=dict(**key,common=hits("common"),novel=hits("novel"),earlier=earlier,wrong=1296-count("quiet"),
                reply=count("reply"),story=count("event"),opened=count("opened"),same=count("same"),
                split=count("split"),complete=count("complete"),delta=extra["delta"],gap=extra["logits"],
                diff=extra["diff"],previous=previous["panels"][0]["passed"])
    t["extra"].append(result)
    return result,{j for j,q in enumerate(votes)if q["decision"]==q["gold"]==0},{(v["case"],v["item"])for v in previous["pairs"]if v["both"]}


def one(t,i):
    root=Path("v2penrestr"+str(i))
    oldroot=Path("v2penrest"+str(i))
    if not(report.DATA/root/"replay.json").exists():return
    a,b=[report.read(root/(m+".json"))for m in ("exam","replay")]
    info=a["proof"]
    assert info==b["proof"] and info["seed"]==i and info["files"]==fkeys()
    raw=info["proofs"]
    parent=report.read(oldroot/"replay.json")["proof"]
    assert raw["earlier"]==report.FILES[(oldroot/"replay.json").as_posix()]
    assert info["method"]==parent["method"]and parent["files"]==old.fkeys()
    p=raw["original"]
    assert p==parent["proofs"]and len(raw["epochs"])==16 and raw["targets"]==p["targets"]
    docs=report.read(root/"cases.json")
    assert report.FILES[(root/"cases.json").as_posix()]==info["cases"]
    assert len(docs)==len({v["order"]for v in docs})==6768 and w.stamp(docs)==raw["test"]
    assert docs[:2880]==report.read(oldroot/"cases.json")
    t["cases"].extend(dict(seed=i,n=j,**z)for j,z in enumerate(docs))
    for item in raw["epochs"]:t["course"].append(dict(seed=i,**item))
    for arm in basis.PRESSED:
        k=dict(seed=i,arm=arm)
        data=report.read(root/(arm+".json"))
        origin=report.read(oldroot/(arm+".json"))
        assert report.FILES[(root/(arm+".json")).as_posix()]==info["runs"][arm]
        assert report.FILES[(oldroot/(arm+".json")).as_posix()]==parent["runs"][arm]
        training=data["practice"]
        assert w.digest(report.DATA/root/(arm+".f32"))==training["final"]
        assert all(training[q]==origin["practice"][q]for q in ("start","labels","orders"))
        assert len(training["steps"])==800 and len(training["orders"])==16
        t["fits"].append(dict(**k,initial=training["start"],final=training["final"],source=origin["practice"]["final"],
               labels=training["labels"],ordinary=report.FILES[(root/"exam.json").as_posix()],
               replay=report.FILES[(root/"replay.json").as_posix()],earlier=raw["earlier"],data=info["runs"][arm],
               seconds=a["elapsed"][arm],again=b["elapsed"][arm],exam_time=a["seconds"],repeat_time=b["seconds"],
               old_tokens=raw["old_count"]*16,new_tokens=sum(x["count"]for x in raw["epochs"]),
               parameters=basis.COUNT,unique=raw["total"],settings=w.stamp(info["method"]),file=w.stamp(info["files"]),
               display=raw["images"],alphabet=raw["alphabet"]))
        for j,(n,loss,norm,flow)in enumerate(training["steps"]):
            t["steps"].append(dict(**k,step=j+1,epoch=j//50+1,order=training["orders"][j//50],
                                    batch=n,loss=loss,norm=norm,flow=flow))
        x,r,c=held(t,docs,dict(**k,practice="original"),origin["held"],data["control"])
        y,s,d=held(t,docs,dict(**k,practice="wider"),data["base"],data["extra"])
        authorized=y["previous"]and y["common"]==96 and y["novel"]>=90 and not r-s
        hits=not y["wrong"]and 10*min(y["reply"],y["story"])>=9*1296 and 5*y["complete"]>=4*1296
        precise=all(z["gap"]<=2.e-5 and not z["diff"]for z in (x,y))
        before=100*(x["earlier"]-y["earlier"])<=2*648
        t["decision"].append(dict(**k,repairs=len(d-c),spoils=len(c-d),lost_quiet=len(r-s),fixed_quiet=len(s-r),
                gained_novel=y["novel"]-x["novel"],ordinary=y["earlier"]-x["earlier"],
                gained_full=y["complete"]-x["complete"],passed=int(authorized and hits and precise and before)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):one(t,i)
    for k,rows in t.items():
        for j in range(0,len(rows),1950):
            report.output("penrestr_%s_%02d.csv"%(k,j//1950+1),rows[j:j+1950])
    print("PENRESTR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()

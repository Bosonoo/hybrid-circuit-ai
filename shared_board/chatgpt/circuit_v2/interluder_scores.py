"""INTERLUDER. Paired tests of revising a request and leaving it alone."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from interluder_run import fkeys,w,basis,cases
from interlude_scores import grade


def extended(t,i,arm,docs,items,result,earlier):
    base=defaultdict(list)
    grade(base,items,earlier["held"],i,arm)
    prior=t["decision"][-1]
    key=dict(seed=i,arm=arm)
    def choices(data):
        out=[]
        for z in data["outputs"]:
            assert len(z)==3 and all(0<=b<=1 for b in z) and abs(sum(z)-1.)<1.e-6
            out.append(z.index(max(z)))
        return out
    labels=[z["gold"]for z in items["unique"]]
    ref=choices(earlier["held"])
    new=choices(result["held"])
    def changes(gold,ref,new):
        return [sum((a==g)==bool(before) and (b==g)!=bool(before)
                  for g,a,b in zip(gold,ref,new,strict=True))for before in (0,1)]
    gain,lost=changes(labels,ref,new)
    args=[z["gold"]for z in docs]
    control=choices(result["control"])
    wider=choices(result["extra"])
    fixed,hurt=changes(args,control,wider)
    for stage,out,which,seen in (("original",earlier["held"],"control",base["decision"][-1]),
                                  ("varied",result["held"],"extra",prior)):
        obs=result[which]
        out0=choices(out)
        first={(row["form"],row["j"],row["d"]):int(out0[row["msg"]]==1)
            for row in items["turns"]if row["kind"]==-1 and row["form"]!="pause"}
        assert len(first)==192
        zkey=dict(**key,course=stage)
        by=defaultdict(dict)
        for z,a,p in zip(docs,choices(obs),obs["outputs"],strict=True):
            triple=z["form"],z["j"],z["d"]
            by[(*triple,z["pattern"])][z["kind"]]=(int(z["gold"]==a),z["bag"],first[triple])
            t["additional"].append(dict(**zkey,msg=z["msg"],keep=p[0],replace=p[1],clear=p[2],decision=a))
        assert len(by)==1536 and all(set(d)=={0,1,2,3}for d in by.values())
        correct=[sum(v[u][0]for v in by.values())for u in range(4)]
        total=sum(v[0][2]and all(v[u][0]for u in range(4))for v in by.values())
        pairs=[v[0][0]*v[u][0]for v in by.values()for u in (1,2)if v[u][1]==v[0][1]]
        assert pairs and (arm!="bag"or not any(pairs))
        good=seen["passed"]and 5*seen["both"]>=4*seen["contrasts"]
        high=100*min(correct[:3])>=95*1536 and correct[3]==1536 and 10*total>=9*1536
        passed=good and high and 5*sum(pairs)>=4*len(pairs)and obs["logits"]<=2.e-5 and not obs["diff"]
        t["transfer"].append(dict(**zkey,first=sum(first.values()),old=seen["correct_unique"],initial=seen["passed"],
            old_pairs=seen["both"],changed=correct[0],considered=correct[1],different=correct[2],withdraw=correct[3],
            complete=total,pairs=len(pairs),joint=sum(pairs),error=obs["logits"],changes=obs["diff"],passed=int(passed)))
    t["swings"].append(dict(**key,repairs=gain,spoils=lost,fixed=fixed,hurt=hurt))


def emit():
    book=defaultdict(list)
    shared=None
    for i in (1,2,3):
        p=Path("v2interluder"+str(i))
        if not(report.DATA/p/"replay.json").exists():continue
        def read(name):return report.read(p/(name+".json"))
        def code(name):return report.FILES[(p/(name+".json")).as_posix()]
        start,end=read("exam"),read("replay")
        info=start["proof"]
        assert info==end["proof"] and info["files"]==fkeys()and info["seed"]==i
        assert info["proofs"]["original"]["words"]==cases.summary()and info["method"]["count"]==basis.COUNT
        items=read("cases")
        docs=read("extra")
        assert code("extra")==info["extra"] and len(docs)==6144
        meta=info["proofs"]
        root=Path("v2interlude"+str(i))
        source=report.read(root/"replay.json")["proof"]
        assert report.FILES[(root/"replay.json").as_posix()]==meta["source"]
        assert source["cases"]==info["cases"] and source["proofs"]==meta["original"]
        assert info["method"]==source["method"]
        book["course"].extend(dict(seed=i,**v)for v in meta["epochs"])
        assert code("cases")==info["cases"]
        if shared is None:
            shared=info["cases"]
            book["extra"].extend(docs)
            additional=info["extra"]
            book["messages"].extend(items["unique"])
            book["histories"].extend(items["turns"])
        assert shared==info["cases"]and additional==info["extra"]
        orders=None
        for arm in basis.PRESSED:
            result=read(arm)
            assert info["runs"][arm]==code(arm)
            earlier=report.read(root/(arm+".json"))
            assert source["runs"][arm]==report.FILES[(root/(arm+".json")).as_posix()]
            assert all(earlier["practice"][k]==result["practice"][k]for k in ("orders","labels","start"))
            train=result["practice"]
            assert len(train["steps"])==1088 and w.digest(report.DATA/p/(arm+".f32"))==train["final"]
            assert (train["labels"]==info["proofs"]["targets"])==(arm!="sham")
            if orders is None:orders=train["orders"]
            assert orders==train["orders"] and len(orders)==16
            book["fits"].append(dict(seed=i,arm=arm,inputs=info["proofs"]["inputs"],
               labels=train["labels"],practice=meta["sets"],start=train["start"],
               final=train["final"],run=code(arm),parameters=basis.COUNT,method=w.stamp(info["method"]),
               files=w.stamp(fkeys()),cases=shared,ordinary=code("exam"),again=code("replay"),
               seconds=start["elapsed"][arm],replay=end["elapsed"][arm],time=start["seconds"],reference=earlier["practice"]["final"],
               parent=meta["source"],new_count=sum(v["pieces"]for v in meta["epochs"]),old_count=meta["old_count"],
               distinct=meta["unique"],extra=additional))
            for j,(n,loss,norm,flow)in enumerate(train["steps"]):
                book["steps"].append(dict(seed=i,arm=arm,k=j+1,epoch=j//68+1,order=orders[j//68],
                                          n=n,loss=loss,norm=norm,flow=flow))
            grade(book,items,result["held"],i,arm)
            extended(book,i,arm,docs,items,result,earlier)
    for name,v in book.items():
        for j in range(0,len(v),2300):
            report.output("interluder_%s_%02d.csv"%(name,1+j//2300),v[j:j+2300])
    print("INTERLUDER",{k:len(v)for k,v in book.items()})


if __name__=="__main__":emit()

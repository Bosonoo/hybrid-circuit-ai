"""INTERLUDE scores. A successful switch would still need a live author test."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from interlude_run import fkeys,w,basis,cases
from interlude_cases import KIND,LABEL


def grade(book,items,results,seed,arm):
    key=dict(seed=seed,arm=arm)
    lookup=[]
    for code,(row,probs)in enumerate(zip(items["unique"],results["outputs"],strict=True)):
        assert len(probs)==3 and all(0<=x<=1 for x in probs) and abs(sum(probs)-1.)<1.e-6
        choice=probs.index(max(probs))
        assert code==row["msg"]
        book["votes"].append(dict(**key,msg=code,keep=probs[0],replace=probs[1],
                                  clear=probs[2],decision=choice))
        lookup.append(dict(**row,ok=int(choice==row["gold"]),picked=choice))
    begin={}
    panel=defaultdict(dict)
    stops=[]
    for row in items["turns"]:
        f,j,d,edit,p,k=map(row.get,("form","j","d","edit","pattern","kind"))
        result=lookup[row["msg"]]
        if f=="pause":
            assert result["gold"]==0
            stops.append(result["ok"])
        elif edit<0:
            assert result["gold"]==1
            begin[f,j,d]=result["ok"]
        else:
            assert result["gold"]==LABEL[k]
            panel[f,j,d,edit,p][k]=result
    assert len(begin)==192 and len(stops)==6 and len(panel)==2304
    success=sum(begin.values())==192 and sum(stops)==6
    minimal=separated=0
    for f in ("common","novel"):
        for edit in range(3):
            groups=initial=0
            contrast=both=0
            right=[0]*4
            wrong_change=wrong_stop=0
            for (form,j,d,e,p),c in panel.items():
                if (form,e)!=(f,edit):continue
                initial+=begin[f,j,d]
                correct=int(all(c[k]["ok"]for k in range(4)))
                groups+=correct*begin[f,j,d]
                for k in range(4):
                    right[k]+=c[k]["ok"]
                    wrong_change+=int(k!=0 and c[k]["picked"]==1)
                    wrong_stop+=int(k!=3 and c[k]["picked"]==2)
                for k in (1,2):
                    if c[0]["bag"]==c[k]["bag"]:
                        contrast+=1
                        both+=int(c[0]["ok"]and c[k]["ok"])
            local=min(right[:3])*100>=95*384 and right[3]==384 and (not edit or groups*10>=9*384)
            success=success and local
            minimal+=contrast
            separated+=both
            book["panels"].append(dict(**key,form=f,edit=edit,groups=groups,n=384,began=initial,
                **dict(zip(KIND,right)),errors_replace=wrong_change,errors_clear=wrong_stop,
                identical=contrast,pairs=both,passes_subtest=int(local)))
    assert minimal==1152
    book["decision"].append(dict(**key,initial=sum(begin.values()),pause=sum(stops),
        correct_unique=sum(x["ok"]for x in lookup),contrasts=minimal,both=separated,
        logits=results["logits"],changes=results["diff"],
        passed=int(success and results["logits"]<=2.e-5 and results["diff"]==0)))


def emit():
    book=defaultdict(list)
    shared=None
    for i in (1,2,3):
        p=Path("v2interlude"+str(i))
        if not(report.DATA/p/"replay.json").exists():continue
        def read(name):return report.read(p/(name+".json"))
        def code(name):return report.FILES[(p/(name+".json")).as_posix()]
        start,end=read("exam"),read("replay")
        info=start["proof"]
        assert info==end["proof"] and info["files"]==fkeys()and info["seed"]==i
        assert info["proofs"]["words"]==cases.summary()and info["method"]["count"]==basis.COUNT
        items=read("cases")
        assert code("cases")==info["cases"]
        if shared is None:
            shared=info["cases"]
            book["messages"].extend(items["unique"])
            book["histories"].extend(items["turns"])
        assert shared==info["cases"]
        orders=None
        for arm in basis.PRESSED:
            result=read(arm)
            assert info["runs"][arm]==code(arm)
            train=result["practice"]
            assert len(train["steps"])==1088 and w.digest(report.DATA/p/(arm+".f32"))==train["final"]
            assert (train["labels"]==info["proofs"]["targets"])==(arm!="sham")
            if orders is None:orders=train["orders"]
            assert orders==train["orders"] and len(orders)==16
            book["fits"].append(dict(seed=i,arm=arm,inputs=info["proofs"]["inputs"],
               labels=train["labels"],practice=info["proofs"]["practice"],start=train["start"],
               final=train["final"],run=code(arm),parameters=basis.COUNT,method=w.stamp(info["method"]),
               files=w.stamp(fkeys()),cases=shared,ordinary=code("exam"),again=code("replay"),
               seconds=start["elapsed"][arm],replay=end["elapsed"][arm],time=start["seconds"]))
            for j,(n,loss,norm,flow)in enumerate(train["steps"]):
                book["steps"].append(dict(seed=i,arm=arm,k=j+1,epoch=j//68+1,order=orders[j//68],
                                          n=n,loss=loss,norm=norm,flow=flow))
            grade(book,items,result["held"],i,arm)
    for name,v in book.items():
        for j in range(0,len(v),2300):
            report.output("interlude_%s_%02d.csv"%(name,1+j//2300),v[j:j+2300])
    print("INTERLUDE",{k:len(v)for k,v in book.items()})


if __name__=="__main__":emit()

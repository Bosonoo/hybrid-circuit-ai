"""HANGTAGR. Count matched role, association and earlier scores without assistance."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import TRIALS,rows,buckets,changed,pin,deck
ARMS=("guide","positive","relative","start","edges")
BITS=("opened","top","address","raw","opposite","contact","person","place","internal")
FIELDS=("runs","items","standard","earlier","curve")


def total(runs,items,standard,earlier,curve):
    assert runs
    prior=buckets((r for r in rows("items","bellwire")if r["source"]=="ballotboxrlive"),"seed")
    marked=buckets((r for r in rows("items","hangtag")if r["cut"]=="full"),"seed")
    original=buckets((r for r in rows("items","switchplate")if r["course"]=="guide"and r["arm"]=="both"),"seed")
    source=buckets(rows("runs","hangtag"),"seed")
    balanced=buckets(rows("items","ballotboxrlive"),"seed","panel")
    known=buckets(items,"seed","arm")
    normal=buckets(standard,"seed","arm")
    old=buckets(earlier,"seed","arm")
    logs=buckets(curve,"seed","arm")
    assert len(runs)==len(known)==len(normal)==len(old)
    summary=[];comparisons=[];transfer=[];gates=[]
    for (i,),trials in buckets(runs,"seed").items():
        assert tuple(r["arm"]for r in trials)==ARMS
        model0=trials[0]["model"]
        ref,=source[i,]
        for r in trials:
            a=r["arm"];tag=dict(seed=i,arm=a)
            assert r["source"]==pin(ref)
            k=i,a
            for y,m,n in ((known,"items",288),(normal,"standard",864),(old,"earlier",264)):
                assert pin(y[k])==r[m]and len(y[k])==n
            if a in ("positive","relative"):
                assert r["origin"]==model0 and r["steps"]==640 and r["replay"]==10 and r["adjust"]==891
                assert len(logs[k])==8 and r["curve"]==pin(logs[k])and logs[k][-1]["model"]==r["model"]
            assert old[k]==[dict(v,arm=a)for v in old[i,"guide"]]
            for left,base,z in zip(prior[i,],marked[i,],known[k],strict=True):
                assert all(z[m]==left[m]for m in ("case","j","order","wording","test","prompt","roleid","target","opened"))
                if a=="guide":
                    assert all(z[m]==left[m]for m in ("contact","person","place","internal"))
                    assert all(z[m]==base[m]for m in ("address","top"))and z["raw"]==base["triple"]
                assert z["internal"]==z["contact"]*z["person"]*z["place"]
            checks={}
            for (y,),data in sorted(buckets(known[k],"target").items()):
                account=buckets(data,"case")
                assert len(data)==96 and len(account)==12 and all(len(g)==8 for g in account.values())
                sums={b:sum(v[b]for v in data)for b in BITS}
                groups=sum(all(q["internal"]for q in g)for g in account.values())
                summary.append(dict(**tag,target=y,role=sum(v["roleid"]==y for v in data),groups=groups,**sums))
                diffs={}
                for control in ("guide","positive"):
                    left=[v for v in known[i,control]if v["target"]==y]
                    diffs[control]=changed(left,data,"internal")
                    comparisons.append(dict(**tag,target=y,control=control,**diffs[control]))
                checks[y]=(groups,sums,diffs)
            drops=[]
            for p in TRIALS:
                ref0=[z for z in original[i,]if z["panel"]==p]
                current=[z for z in normal[k]if z["panel"]==p]
                for v,w,scene in zip(current,ref0,deck(),strict=True):
                    assert v["request"]==w["request"]==pin(scene[-1][p])and v["cast"]==w["cast"]==pin(scene[5])
                    assert v["opened"]==w["opened"]and v["kept"]==w["kept"]
                control=[z for z in normal[i,"guide"]if z["panel"]==p]
                if a=="guide":
                    for v,w in zip(current,sorted(balanced[i,p],key=lambda z:z["j"]),strict=True):
                        assert v["request"]==w["prompt"]
                        for l,n in (("correct","internal"),("switch","tool_contact"),("holder","holder_contact"),
                                    ("place","site_contact"),("opened","active"),("kept","protect")):
                            assert v[l]==w[n],(p,l)
                for label,reference in (("balanced",control),("original",ref0)):
                    for m in ("correct","later"):
                        v=changed(reference[48:],current[48:],m)
                        transfer.append(dict(**tag,ref=label,panel=p,measure=m,**v))
                        if m=="later"or p in ("ask","act"):drops.append(v["spoils"])
            groups,sums,diff=checks[0]
            gain=diff["guide"]["after"]-diff["guide"]["before"]
            extra=diff["positive"]["after"]-diff["positive"]["before"]
            required=int(sums["internal"]>=80 and gain>=12 and diff["guide"]["spoils"]<=2 and
                         groups>=8 and checks[2][1]["internal"]>=80 and max(drops)<=2)
            gates.append(dict(**tag,groups=groups,gain=gain,increment=extra,**diff["guide"],
                    answer=checks[2][1]["internal"],worst=max(drops),passed=required,
                    specific=int(a=="relative"and required and extra>=8)))
    return dict(summary=summary,changes=comparisons,transfer=transfer,gate=gates)


def verify():
    d=total(*(list(rows(k,"hangtagr"))for k in FIELDS))
    for k,y in d.items():assert list(rows(k,"hangtagr"))==y,k
    for r in d["gate"]:
        if r["arm"]in ("positive","relative"):print("HANGTAGR",r)


if __name__=="__main__":verify()

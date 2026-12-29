"""BARTER. Held-site examiner accounts, separate from the unaided outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from barter_counts import rows, buckets, pin, tidy, exam, KEYS

MODES=("self","same","opposite","other")
KINDS=("left","amount")
STUDY="barterexchange"


def score(item,r,v):
    k=item["kind"]
    a=("silent",*exam.KEYS).index(k)
    wanted=r["answers"][a]
    actual=wanted
    if k=="left"and item["mode"]in ("opposite","other"):wanted=r["answers"][6]
    correct=pin(tidy(wanted))
    donor=pin(tidy(v["answers"][a]))
    assert item["request"]==pin(r["questions"][a])
    if item["mode"]!="self":assert donor!=correct
    assert item["ended"]in (0,1)and item["sent"]in (0,1)and 1<=item["pieces"]<=32
    ok=int(item["sent"] and item["ended"]and not item["bad"])
    return dict(goal=correct,evidence=donor,original=pin(tidy(actual)),ok=ok*int(correct==item["symbol"]),
                leaked=int(item["mode"]!="self"and donor==item["symbol"]))


def aggregate(runs,items):
    sources={(r["seed"],r["arm"]):r for r in rows("origin","barter")}
    baseline=buckets(rows("items","barter"),"seed","arm",*KEYS,"kind")
    seen=buckets(items,"seed","arm")
    assert len(runs)==len(seen)>0
    used={}
    report=[]
    gate=[]
    for m in runs:
        i,a=m["seed"],m["arm"]
        assert a in ("fork","swap","random")and m["site"]==6
        assert (i,a)not in used
        used[i,a]=True
        old=sources[i,a]
        assert m["model"]==old["author"]and m["replay"]==old["exam"]==old["repeat"]
        details=seen[i,a]
        assert pin(details)==m["items"] and len(details)==1536
        by=buckets(details,*KEYS,"kind","mode")
        assert len(by)==len(details)
        index={}
        for r in exam.all_cases():
            key=exam.key(r)
            for k in KINDS:
                original,=baseline[i,a,*key,k]
                sham,=by[*key,k,"self"]
                assert sham["before"]==sham["after"]==sham["peer"]
                assert sham["stamp"]==original["stamp"]and sham["ok"]==original["ok"]
                assert sham["difference"]==0 and sham["symbol"]==original["symbol"]
                assert sham["contact"]==original["before"]
                for mode in MODES:
                    row,=by[*key,k,mode]
                    v=r if mode=="self"else exam.partner(r,int(mode!="same"))
                    sender,=by[*exam.key(v),k,"self"]
                    assert row["exam"]==row["repeat"]
                    assert row["before"]==sham["before"] and row["peer"]==sender["before"]
                    assert row["contact"]==sham["contact"]
                    assert all(row[name]==value for name,value in score(row,r,v).items())
                    uid="/".join(map(str,key))
                    assert index.setdefault(uid,row["exam"])==row["exam"]
        assert m["exam"]==m["repeat"]==pin(index)
        table={}
        for p in exam.NAMESPACES:
            for k in KINDS:
                for mode in MODES:
                    chosen=[r for r in details if r["panel"]==p and r["kind"]==k and r["mode"]==mode]
                    assert len(chosen)==96
                    good=count=leaked=switched=changed=repairs=spoils=held=0
                    for sample in chosen:
                        selfrow,=by[*(sample[z]for z in KEYS),k,"self"]
                        good+=sample["ok"]
                        leaked+=sample["leaked"]
                        count+=selfrow["ok"]
                        changed+=int(sample["symbol"]!=selfrow["symbol"])
                        held+=int(sample["ok"]and selfrow["ok"])
                        goal=selfrow["goal"]if k!="left"or mode in ("self","same")else sample["goal"]
                        # A sham can meet the contrary goal by chance. Compare all arms to that same target.
                        switched+=int(selfrow["symbol"]==goal and selfrow["sent"]and selfrow["ended"]and not selfrow["bad"])
                        if selfrow["goal"]==sample["goal"]:
                            repairs+=int(sample["ok"] and not selfrow["ok"])
                            spoils+=int(selfrow["ok"] and not sample["ok"])
                    obj=dict(seed=i,arm=a,panel=p,kind=k,mode=mode,n=96,correct=good,leak=leaked,
                             changed=changed,prior=count,conditional=held,sham=switched,repairs=repairs,spoils=spoils,
                             bad=sum(r["bad"]for r in chosen),silent=sum(1-r["sent"]for r in chosen))
                    table[p,k,mode]=obj
                    report.append(obj)
        main=table["recast","left","opposite"]
        vs_self=main["correct"]-main["sham"]
        vs_other=main["correct"]-table["recast","left","other"]["correct"]
        lost=table["recast","left","same"]["spoils"]
        damage=max(table["recast","amount",q]["spoils"]for q in ("opposite","same"))
        gate.append(dict(seed=i,arm=a,over_self=vs_self,over_other=vs_other,lost=lost,operand_lost=damage,
               diagnostic=int(min(vs_self,vs_other)>=12 and max(lost,damage)<=2)))
    return dict(summary=report,decision=gate)


def verify():
    d=aggregate(list(rows("runs",STUDY)),list(rows("items",STUDY)))
    for key,z in d.items():assert z==list(rows(key,STUDY))
    for r in d["decision"]:print("BARTER diagnostic",r)
    return d


if __name__=="__main__":verify()

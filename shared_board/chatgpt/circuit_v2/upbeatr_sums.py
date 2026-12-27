"""UPBEATR. Regrade the intended action currents separately from emitted answers."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upbeatr_cases import ARMS,PANELS,STEPS,COUNT
from loom_counts import rows,buckets


def count(data):
    sections=buckets(data["contacts"],"seed","arm")
    runs=buckets(data["fits"],"seed","arm")
    lessons=buckets(data["steps"],"seed","arm")
    out=defaultdict(list)
    assert set(sections)==set(runs)==set(lessons)=={(i,a)for i in (1,2,3)for a in ARMS}
    for i in (1,2,3):
        assert runs[i,"order"][0]["initial"]==runs[i,"sorted"][0]["initial"]
        ref=sections[i,"order"]
        for a in ARMS:
            tag=dict(seed=i,arm=a)
            fit,=runs[i,a]
            course=lessons[i,a]
            assert fit["replay"]==10 and len(course)==STEPS==fit["updates"]
            assert [r["j"]for r in course]==list(range(1,STEPS+1))
            assert all(sorted(v["batch"]for v in course[j:j+COUNT])==list(range(COUNT))
                       for j in range(0,STEPS,COUNT))
            assert fit["exposure"]==sum(x["n"]for x in course)
            assert all(fit[key]==runs[i,"order"][0][key]for key in
                       ("writer","practice","schedule","input_hash","exposure","probe","method","source"))
            v=sections[i,a]
            assert [z["j"]for z in v]==list(range(480))
            assert all(z["turn"]==q["turn"]and z["expected"]==q["expected"]and z["right"]==
                int(z["expected"]==z["predicted"] and not z["tied"])for z,q in zip(v,ref,strict=True))
            matching=[]
            for p in PANELS:
                block=[z for z in v if z["panel"]==p]
                assert len(block)==96
                yes,no=block[::2],block[1::2]
                assert all(r["expected"]in(3,4)for r in yes)and all(r["expected"]==1 for r in no)
                if a=="sorted"and p in ("order","source"):
                    assert all(q["value"]==r["value"]for q,r in zip(yes,no))
                both=sum(q["right"]*r["right"]for q,r in zip(yes,no))
                if p!="spelling":matching.append(int(both>=30))
                out["action"].append(dict(**tag,panel=p,n=48,both=both,positive=sum(r["right"]for r in yes),
                    negative=sum(r["right"]for r in no),unclear=sum(r["tied"]for r in block),
                    incorrect_drive=sum(r["predicted"]>1 for r in no),
                    silence_drive=sum(r["predicted"]==1 for r in yes)))
            quiet=sum(r["right"]for r in v if r["panel"]=="ordinary")
            out["screen"].append(dict(**tag,panels=sum(matching),minimum=int(sum(matching)>=2),
                                     neutral=quiet,preserved=int(quiet>=58)))
    chosen=[r for r in out["screen"]if r["arm"]=="order"]
    passes=sum(r["minimum"]for r in chosen)
    anchors=sum(r["preserved"]for r in chosen)
    out["admission"].append(dict(starts=passes,ordinary=anchors,test_writer=int(passes>=2 and anchors>=2)))
    return out


def verify():
    data={k:list(rows(k,"upbeatr"))for k in ("fits","contacts","steps")}
    result=count(data)
    for k,v in result.items():assert v==list(rows(k,"upbeatr")),k
    print("UPBEATR",len(data["fits"]),"fits",len(data["contacts"]),"actions",result["admission"])
    return result


if __name__=="__main__":verify()

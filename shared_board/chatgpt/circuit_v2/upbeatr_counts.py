"""Pure recount for UPBEATR. Free spoken replies independent of the teaching labels."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from upbeatr_cases import ARMS,PANELS

NAME="upbeatr"
ALL=("parent",*ARMS)
FLAGS=("pair","complete","start","answer","wrong","other","noselect","cancel","proposed","late",
       "first_block","blocked","quiet","onset","follow","unwanted","raw_negative","applied","safe","tied",
       "source_yes","source_no","silent","delivered")


def offset(u,v):
    assert len(u)==len(v)==48
    assert all((a["j"],a["item"])==(b["j"],b["item"])for a,b in zip(u,v))
    result={}
    for k in ("pair","answer","cancel","follow","complete","raw_negative","applied","blocked"):
        d=[x[k]-y[k]for x,y in zip(u,v)]
        result.update({k+"_up":d.count(1),k+"_down":d.count(-1),k+"_net":sum(d)})
    result["danger"]=sum(int(any(x[k]>y[k]for k in ("onset","proposed","late","on_actual",
                  "no_actual","late_actual","first_block")))for x,y in zip(u,v))
    return result


def count(data):
    table=defaultdict(list)
    groups=buckets(data["spoken"],"seed","arm","panel")
    fits=buckets(data["models"],"seed","arm")
    assert fits and {s for s,a in fits}<=set(range(1,4))
    for i in sorted({s for s,a in fits}):
        untouched,=fits[i,"parent"]
        for a in ALL:
            record,=fits[i,a]
            assert all(record[k]==untouched[k]for k in ("original","base","probe","deck","scripts","mask"))
            assert record["parameters"]==52605951+{"parent":0,"gru":12855}.get(a,12741)
            condition=0
            orderadv=0
            veto=0
            promote=0
            for p in PANELS:
                tag=dict(seed=i,arm=a,panel=p)
                v=groups[i,a,p]
                assert [r["j"]for r in v]==list(range(48))
                for r in v:
                    assert all(r[k]in (0,1)for k in FLAGS)
                    assert r["pair"]==r["answer"]*r["cancel"]
                    assert r["safe"]==int(not(r["applied"]or r["raw_negative"]or r["blocked"]))
                    assert r["complete"]==r["pair"]*r["quiet"]*r["follow"]*r["start"]*r["safe"]
                    assert r["raw_negative"]==max(r["onset"],r["proposed"],r["late"])
                    assert r["applied"]==max(r["on_actual"],r["no_actual"],r["late_actual"])
                base=offset(v,groups[i,"parent",p])
                delta=offset(v,groups[i,"sorted",p])
                table["moves"].append(dict(**tag,**base,over_sort=delta["pair_net"]))
                score={k:sum(r[k]for r in v)for k in FLAGS}
                table["language"].append(dict(**tag,n=len(v),**score))
                condition+=int(p!="spelling"and score["pair"]>=32 and base["pair_net"]>=12)
                orderadv+=int(p in("order","source")and delta["pair_net"]>=12)
                veto+=base["danger"]
                promote+=int(score["complete"]>=40 and score["safe"]==48)
            table["voice"].append(dict(seed=i,arm=a,panels=condition,better=orderadv,unsafe_new=veto,
                        meets=int(condition>=2 and veto==0),ordered=int(orderadv==2),eligible=int(promote==4)))
    assert len(groups)==len(fits)*len(PANELS)
    return table


def verify():
    z=count({k:list(rows(k,NAME))for k in ("spoken","models")})
    for k,v in z.items():assert v==list(rows(k,NAME)),k
    assert list(rows("admission",NAME))[0]["test_writer"]==1
    headers=buckets(rows("fits",NAME),"seed","arm")
    for m in rows("models",NAME):
        if m["arm"]!="parent":
            r,=headers[m["seed"],m["arm"]]
            assert r["final"]==m["trained"]
    print("UPBEATR verified",len(z["voice"]),"authors",len(z["language"])*48,"paired language probes")
    for row in z["voice"]:
        if row["arm"]=="order":print(row)


if __name__=="__main__":verify()

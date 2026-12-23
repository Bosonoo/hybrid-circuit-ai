"""Public recalculation of INCHARACTER groups and release gates. No model imports."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import math

ROOT=Path(__file__).resolve().parent/"metrics"
ARMS=("frozen","aligned","shuffled")
FORMS=("common","novel")
TYPES=("story","job","tool","effect","remember","change","talk","stop")
N=24


def table(k):
    for j,p in enumerate(sorted(ROOT.glob("incharacter_"+k+"_*.csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def unique(k,extra=(),keys=("writer","seed","course")):
    out={}
    for r in table(k):
        key=tuple(r[z] for z in (*keys,*extra))
        assert key not in out
        out[key]=r
    return out


def train():
    decks=unique("decks",keys=("seed",))
    assert len(decks)==3
    for row in decks.values():
        assert int(row["flipped"])==int(row["story"])==2160
        assert row["aligned"]!=row["shuffled"]
        assert int(row["longest"])<=224 and int(row["turns"])==8640
        assert int(row["exposed"])==sum(int(row[k]) for k in TYPES)==5760
    for z in table("attempts"):
        if z.get("replay_signature"):
            assert z["section"]=="training" and z["phase"]=="fit" and z["status"]=="stop"
            assert z["replay_signature"]==z["pre_signature"] and len(z["pre_signature"])==64
            assert int(z["verified_steps"])==10 and int(z["replay_last"])==70
        if z.get("block_check"):
            assert int(z["disk_stop"])==(int(z["last_disk_mib"])<12288)
            assert int(z["heat_stop"])==(float(z["last_temperature"])>=82)
    training=unique("training")
    updates=unique("updates",("phase",))
    steps=unique("steps",("phase","step"))
    for key,s in training.items():
        w,i,v=key
        assert v!="frozen" and s["inputs"]==decks[i,][v]
        assert int(s["changed"])==dict(onceballadlarge=4524288,barebriefbase=886272,bareequalres=883200)[w]
        assert int(s["extra"])==0 and int(s["batch"])==16 and int(s["ticks"])==224
        for phase,begin,end in (("pre",1,70),("fit",61,360)):
            z=key+(phase,)
            if z not in updates:
                continue
            q=updates[z]
            assert int(q["first"])==begin and int(q["last"])==end
            assert int(q["updates"])==end-begin+1 and int(q["n"])==35840
            assert q["initial"]!=q["trained"]
            if phase=="fit":
                assert all(q[k]==updates[key+("pre",)][k] for k in
                           ("frozen","actions","initial","restart","proof"))
            for j in range(begin,end+1):
                r=steps[z+(str(j),)]
                if phase=="fit" and j<=70:
                    assert r==dict(steps[key+("pre",str(j))],phase=phase)
                assert all(math.isfinite(float(r[k])) for k in ("loss","rate","norm"))
                assert sum(int(r[k+"_n"]) for k in TYPES)==16
                assert all(0<=int(r[k+"_exact"])<=int(r[k+"_n"]) for k in TYPES)
    return len(updates),len(steps)


def verify():
    u,s=train()
    fits=unique("settings")
    parts=unique("parts",("group",))
    data=unique("stories",("form","j","change"))
    controls=unique("controls",("task","j"))
    summary=unique("summary",("form",))
    comparisons=unique("comparison",("form",),keys=("writer","seed"))
    for key,row in data.items():
        parent=key[:3]
        assert parent in fits
        assert int(row["change"])==2*int(row["swapped"])+int(row["usable"])
        assert int(row["job_id"])//3==int(row["device_id"])//3
        assert int(row["short_all"])==all(int(row["answer_"+k]) for k in TYPES[1:4])
        assert int(row["structure"])==bool(int(row["words"])>=25 and int(row["sentences"])>=3
                                      and int(row["ended"]) and int(row["name"]))
        assert int(row["success"])==all(int(row[k]) for k in ("role","tool","signal","detail","structure"))
        assert int(row["complete"])==all(int(row[k])for k in ("instant","delayed","short_all","success"))
        assert int(row["tokens"])<=192
        assert max(int(row[k]) for k in ("instant","delayed","reset"))<=int(row["valid_name"])
        assert int(row["overlap"])<=int(row["sixgrams"])
    closed=0
    for key,info in fits.items():
        if not int(info["closed"]):
            assert not int(info["replayed"])
            continue
        closed+=1
        assert sum(k[:3]==key for k in parts)==18
        for f in FORMS:
            doc=summary[key+(f,)]
            groups=[[data[key+(f,str(j),str(idx))] for idx in range(4)] for j in range(N)]
            assert all(len({(t["job_id"],t["device_id"])for t in block})==4 for block in groups)
            for k in ("success","short_all","complete","role","tool","signal","detail","structure","instant",
                         "delayed","answer_job","answer_tool","answer_effect"):
                assert int(doc["all_"+k])==sum(all(int(t[k]) for t in block) for block in groups)
            for k in doc:
                if k in groups[0][0] and k not in ("writer","seed","form","course","replayed","closed"):
                    assert int(doc[k])==sum(int(t[k])for block in groups for t in block)
            for k in TYPES[4:]:
                assert int(doc["old_"+k])==sum(int(controls[key+(k,str(j))]["exact"]) for j in range(N))
            assert int(doc["story_gate"])==(int(doc["all_success"])>=12)
            assert int(doc["brief_gate"])==(int(doc["all_short_all"])>=16)
            assert int(doc["name_gate"])==(int(doc["instant"])>=80 and int(doc["delayed"])>=72)
            assert int(doc["joint_gate"])==(int(doc["all_complete"])>=10)
    assert len(summary)==2*closed
    for (w,i,f),row in comparisons.items():
        b,z,n=[summary[w,i,v,f] for v in ARMS]
        lead=int(z["all_success"])-int(b["all_success"])
        change=int(z["all_success"])-int(n["all_success"])
        assert int(row["versus_frozen"])==lead and int(row["versus_shuffled"])==change
        loss=[int(b["old_"+k])-int(z["old_"+k]) for k in TYPES[4:]]
        assert all(int(row["lost_"+k])==q for k,q in zip(TYPES[4:],loss))
        assert int(row["retained"])==(max(loss)<=0)
        assert int(row["all_replayed"])==all(int(q["replayed"])for q in (b,z,n))
        assert int(row["passed"])==(min(lead,change)>=4 and max(loss)<=0 and
                 all(int(z[k+"_gate"])for k in ("story","brief","name","joint")))
    print("INCHARACTER 3 separate practice seeds",u,"checkpoints",s,"updates including replay",
            len(data),"story trials",closed,"complete panels",len(comparisons),"comparisons")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public",required=True,action="store_true")
    cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify()

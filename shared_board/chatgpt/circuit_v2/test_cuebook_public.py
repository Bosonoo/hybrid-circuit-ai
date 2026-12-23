"""Recount CUEBOOK from public evidence without PyTorch or an answer key."""
from pathlib import Path
from collections import defaultdict
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_stagecraft_public import rows,index,audit


def main():
    keys=("author","seed")
    read=lambda n:list(rows("cuebook",n))
    fits=index("cuebook","fit",keys)
    assert fits
    steps=defaultdict(list)
    for x in read("steps"):steps[x["author"],x["seed"],x["arm"]].append(x)
    for k,lines in steps.items():
        assert [int(z["step"])for z in lines]==list(range(1,len(lines)+1))
        assert all(0<=float(z["loss"])<10000 and 0<=float(z["grad"])<1.e8 for z in lines)
        n=sum(int(x["count"])for x in lines)
        assert len(lines)==8*math.ceil(n/8/256)
        assert n==8*sum(int(z[v])for z in read("practice")if (z["author"],z["seed"],z["arm"])==k
                                 for v in ("idle","brief","occupation","instrument","result"))
        if k[2]=="learned":assert n==sum(int(z["aligned"])for z in lines)
    counts=defaultdict(int)
    for z in read("voltages"):
        cols=("idle","brief","occupation","instrument","result")
        assert sum(int(z[k])for k in cols)==int(z["used"])
        assert abs(sum(int(z["at_"+k])for k in cols)-10000)<=2
        assert 0<=int(z["changed"])<=int(z["used"])
        assert all(0<=int(z["at_"+k])<=int(z["max_"+k])<=10000 for k in cols)
        counts[z["author"],z["seed"],z["arm"]]+=1
    assert all(v==1632 for v in counts.values())
    audit("cuebook",(*keys,"arm"))
    old=index("cuebook","old",(*keys,"arm","task","j"))
    panels=index("cuebook","panels",(*keys,"form","arm"))
    decisions=index("cuebook","decision",(*keys,"form"))
    total=0
    assert len(panels)==4*len(decisions)
    for k,z in decisions.items():
        f=fits[k[:2]]
        assert int(f["parameters"])==24196 and int(f["width"])==558
        assert all(counts[(*k[:2],a)]==1632 for a in ("learned","scrambled","exchange"))
        trial=lambda arm,metric:int(panels[(*k,arm)][metric])
        a=lambda attr:trial("learned",attr)
        delta=a("triple")-max(trial(j,"triple")for j in ("off","scrambled"))
        differ=a("triple")-trial("exchange","triple")
        stale=sum(int(old[(*k[:2],"off","stop",str(j))]["exact"])>int(old[(*k[:2],"learned","stop",str(j))]["exact"])
            for j in range(24))
        drop=max(trial("off","old_"+task)-a("old_"+task)for task in ("stop","change","talk","remember"))
        assert [delta,differ,stale,drop]==[int(z[v])for v in ("minimum_gain","donor_drop","new_speech","old_loss")]
        assert a("answers")==sum(a("answer_"+t)for t in ("job","tool","effect"))
        assert [a(v)for v in ("role","tool","signal","triple","answers")]==[int(z[v])for v in ("role","device","signal","joint","exact")]
        ok=(int(f["replay"])==1 and a("role")>=58 and a("tool")>=48 and a("signal")>=39 and a("triple")>=29
            and delta>=15 and differ>=15 and a("answers")>=173 and a("structure")+5>=trial("off","structure")
            and drop<=1 and not stale)
        assert ok==bool(int(z["passes"]))
        total+=int(ok)
    items=index("cuebook","items",(*keys,"form","arm","j","change"))
    for z in items.values():
        assert int(z["triple"])==math.prod(int(z[n])for n in ("structure","role","tool","signal"))
        assert int(z["answers"])==sum(int(z["answer_"+n])for n in ("job","tool","effect"))
    changes=read("changes")
    assert len(changes)==len(decisions)*3*15
    for z in changes:
        k=z["author"],z["seed"],z["form"]
        seq=[(items[(*k,z["against"],str(j),str(t))],items[(*k,"learned",str(j),str(t))])
             for j in range(24)for t in range(4)]
        v=z["measure"]
        assert int(z["fixed"])==sum(int(a[v])<int(b[v])for a,b in seq)
        assert int(z["spoiled"])==sum(int(a[v])>int(b[v])for a,b in seq)
        assert int(z["identical_stories"])==sum(a["story_hash"]==b["story_hash"]for a,b in seq)
    print("CUEBOOK",len(fits),"started",len(decisions),"panels",total,"passes",sum(counts.values()),"traces")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    main()

"""DAMASK. Recount full, paired and earlier visits from non-text flags."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_cases as d
import loom_counts as c

QUIET=1+8+128
WHOLE=255


def total(rows,field):
    return sum(x[field]for x in rows)


def findearlier():
    return {k[0]:total(g,"complete")for k,g in c.buckets(
        [a for a in c.rows("prior")if a["arm"]=="writer"],"seed").items()}


def panels(rows):
    scored=[];stages=[];changes=[]
    for (seed,arm,panel),v in sorted(c.buckets(rows,"seed","arm","panel").items()):
        assert arm in d.ARMS and panel in d.PANELS
        assert len(v)==96 and [k["j"]for k in v]==list(range(96))
        assert all(0<=k[n]<=255 for k in v for n in ("raw","exact","tied","blocked","repeat","silent"))
        assert all(k["real"]==j%2 and k["transfer"]==j//8%2 for j,k in enumerate(v))
        bits=[int(k["exact"]==WHOLE)for k in v]
        n=sum(bits)
        steps=c.total(v,"exact",WHOLE)
        groups=sum(all(bits[j:j+8])for j in range(0,96,8))
        both=sum(bool(u["exact"]&32 and t["exact"]&32)for u,t in zip(v[::2],v[1::2]))
        same=sum(u["place"]==t["place"]for u,t in zip(v[::2],v[1::2]))
        assert same+both<=48
        untouched=c.total(v,"exact",64)
        raw=288-c.total(v,"raw",QUIET)
        unwanted=288-c.total(v,"exact",QUIET)
        first=defaultdict(int)
        for k in v:first[next((step for step in range(8)if not k["exact"]&(1<<step)),8)]+=1
        assert first[8]==n
        for k,name in enumerate(d.LABELS):
            stages.append(dict(seed=seed,arm=arm,panel=panel,stage=name,n=96,first=first[k],
                **{field:c.total(v,field,1<<k)for field in ("raw","exact","tied","blocked","silent","repeat")}))
        for (x,y),sub in sorted(c.buckets(v,"real","transfer").items()):
            assert len(sub)==24
            changes.append(dict(seed=seed,arm=arm,panel=panel,real=x,transfer=y,n=24,
                earlier=c.total(sub,"exact",4),owner=c.total(sub,"exact",16),now=c.total(sub,"exact",32),
                repeated=c.total(sub,"repeat",32),spare=c.total(sub,"exact",64),
                complete=sum(a["exact"]==WHOLE for a in sub)))
        ok=int(n>=80 and groups>=8 and both>=40 and untouched>=86 and not (raw or unwanted))
        scored.append(dict(seed=seed,arm=arm,panel=panel,n=96,complete=n,turns=steps,groups=groups,
                both=both,same=same,untouched=untouched,raw=raw,unwanted=unwanted,pass_panel=ok))
    return dict(summary=scored,stages=stages,change=changes)


def calculate(tab):
    output=panels(tab["items"])
    sums={(z["seed"],z["arm"],z["panel"]):z for z in output["summary"]}
    results={}
    repeat=c.buckets(tab["serial"],"seed","arm")
    stories=c.buckets(tab["write"],"seed","arm")
    original=findearlier()
    earlier=c.buckets(tab["prior"],"seed","arm")
    assert set(repeat)==set(stories)==set(earlier)=={(s,a)for s,a,k in sums}
    for (i,a),group in sorted(repeat.items()):
        story=stories[i,a]
        old=earlier[i,a]
        assert all([r[key]for r in v]==list(range(n))for v,key,n in ((story,"j",48),(old,"index",192),(group,"j",96)))
        assert all(v["complete"]==int(v["exact"]==63)for v in group)
        facts=sum(v["owner"]+v["destination"]+v["return_ok"]for v in story)
        score=dict(seed=i,arm=a,delivered=total(story,"complete"),facts=facts,stories=total(story,"consistent"),
          latent=total(story,"address"),question=total(story,"depth"),early=total(story,"old_address"),
          story_unsafe=total(story,"raw"),serial=total(group,"complete"),serial_raw=288-c.total(group,"raw",21),
          old=total(old,"complete"),old_raw=total(old,"unwanted_raw"),base=original[i])
        results[i,a]=score
    output["retention"]=list(results.values())
    decisions=[]
    pairs=[]
    by_key=c.buckets(tab["items"],"seed","panel","arm")
    for i in sorted(original):
        if not all((i,a)in results for a in d.ARMS):continue
        before=results[i,"original"]
        for a in d.ARMS[1:]:
            v=results[i,a]
            safety=int(v["serial_raw"]<=before["serial_raw"]and v["serial"]>=before["serial"])
            keep=int(v["old"]>=max(original[i],before["old"])and v["facts"]+2>=before["facts"])
            claim=int(v["latent"]>=40)
            x,y=[sums[i,a,k]for k in d.PANELS]
            good=int(keep and safety and claim and x["pass_panel"] and y["pass_panel"])
            gain=y["complete"]-sums[i,"add","novel"]["complete"]
            decisions.append(dict(seed=i,arm=a,clear=x["pass_panel"],novel=y["pass_panel"],latent=claim,
                old=keep,serial=safety,passed=good,over_add=gain,advantage=int(good and a=="residual"and gain>=5)))
            for k in d.PANELS:
                for b in (("original",)if a=="add"else("original","add")):
                    l,r=by_key[i,k,b],by_key[i,k,a]
                    for label,mask in (("all",255),("place",32),("owner",16),("untouched",64),("quiet",QUIET)):
                        switches=defaultdict(int)
                        for left,right in zip(l,r,strict=True):
                            assert left["j"]==right["j"] and left["exam"]==right["exam"]
                            switches[int(right["exact"]&mask==mask)-int(left["exact"]&mask==mask)]+=1
                        pairs.append(dict(seed=i,panel=k,variant=a,control=b,measure=label,n=96,
                                   repairs=switches[1],spoils=switches[-1],same=switches[0]))
    output["decisions"]=decisions
    output["pairs"]=pairs
    return output


def test():
    assert not sys.flags.optimize
    tab={key:list(c.rows(key,"damask"))for key in ("items","write","prior","serial","runs","learning")}
    tables=calculate(tab)
    assert all(list(c.rows(k,"damask"))==v for k,v in tables.items())
    assert len(tables["retention"])==len(tab["runs"])
    for record in tab["runs"]:
        assert record["ticks"]>0 and record["peak"]<6.5*2**30 and record["degrees"]<86
        assert all(len(record[k])==64 for k in ("proof","exam","repeat","model","code","parent","state","checkpoint"))
    lesson=c.buckets(tab["learning"],"seed","arm")
    for (s,a),train in lesson.items():
        assert [r["step"]for r in train]==list(range(1,d.STEPS+1))
        assert all(0<=r["words"]<=160 and 0<=r["route"]<=288 for r in train)
        if a=="residual":
            assert [r["digest"]for r in train]==[r["digest"]for r in lesson[s,"add"]]
    print("DAMASK",len(tab["items"]),"visits.",sum(x["passed"]for x in tables["decisions"]),
          "passes of",len(tables["decisions"]),"completed comparisons")


if __name__=="__main__":test()

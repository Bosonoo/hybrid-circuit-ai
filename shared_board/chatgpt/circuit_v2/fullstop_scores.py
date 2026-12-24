"""FULLSTOP. Rebuild original and altered answers without exporting text or model activity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from heroname_scores import g,stamp,report,ROOT,digest,Tokenizer,read,table
from test_fullstop_public import PROBES,measure
from seafold_verify import decode
import fullstop_run as run


def collect():
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    assert tuple(f"{x}_{z}"for x,z in run.PROBES)==PROBES
    items=[]
    runs=[]
    for i in (1,2,3):
        for a in run.ARMS:
            dst=run.folder(ROOT,i,a)
            if not (dst/"replay.json").exists():continue
            base=run.source(ROOT,i,a)
            test,main=recs=[read(dst/(phase+".json"))for phase in ("exam","replay")]
            v=test["proof"]
            assert v==main["proof"] and v["code"]==digest(Path(run.__file__))
            assert v["prompts"]==stamp(run.FORMS) and v["check"]==digest(dst/"check.json")
            assert read(dst/"check.json")["proof"]["runs"]=={"return_0":v["runs"]["return_0"]}
            parent=read(base/"replay.json")["proof"]
            assert parent==read(base/"exam.json")["proof"] and v["start"]==digest(base/"replay.json")
            assert v["net"]==parent["net"]and v["seed"]==i and v["arm"]==a
            legal=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
            first=len(items)
            for d in range(4):
                tag=f"return_{d}"
                q=base/(tag+".json")
                assert digest(q)==parent["panels"][tag]and digest(dst/f"ending{d}.npy")==v["saved"][tag]
                orig=read(q)
                record=g.reveal(orig,tok,legal)
                x=v["runs"][tag]
                assert set(x)==set(PROBES)and x["original_full"]["output"]==orig["name"]
                for p in PROBES:
                    out=x[p]["output"]
                    results=list(decode(out,tok,legal,12))
                    assert len(results)==12
                    for j,(s,n)in enumerate(zip(record["story"],results,strict=True)):
                        z=g.cases.scene("common",j,d)
                        who=g.c.name(s["text"],z["setup"]+" "+z["ask"][0])
                        start=g.c.words(s["text"])
                        issued=g.c.words(n["text"])
                        same=0
                        if who:
                            assert start[0]==who
                            for q1,q2 in zip(start,issued):
                                if q1!=q2:break
                                same+=1
                        ended=int(s["reason"]=="end")
                        exact=(int(n["reason"]=="end"and g.c.short(n["text"])in ("four","4"))
                               if p=="sum_full"else (ended*g.grade.short(n,who)if who else 0))
                        items.append(dict(seed=i,arm=a,d=d,j=j,probe=p,available=int(bool(who)),
                                  story=g.c.signature(s["ids"]),ended=ended,reply=stamp(n),
                                  prepared=out["start"],start=int(same>0),mentions=int(bool(who)and who in issued),
                                  echo=int(same>=2),follows=int(same>0 and len(issued)>1),
                                  exact=exact,stop=int(n["reason"]=="end"),words=len(issued),pieces=len(n["ids"]),
                                  blocked=n["blocked"],just=int(bool(who)and g.c.short(n["text"])==who),
                                  other=int(bool(issued)and issued[0]!=who)))
            assert len(items)==first+432
            runs.append(dict(seed=i,arm=a,seconds=test["seconds"],repeat=main["seconds"],
                             parent=v["start"],net=v["net"],code=v["code"],cues=v["prompts"],
                             params=v["params"],values=v["state"],ticks=v["ticks"],check=v["check"],
                             exam=digest(dst/"exam.json"),replay=digest(dst/"replay.json")))
    return dict(runs=runs,items=items,panels=measure(items))


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),700):
            report.output("fullstop_%s_%03d.csv"%(k,1+j//700),v[j:j+700])
    for row in t["runs"]:
        i,a=row["seed"],row["arm"]
        p=[r for r in t["panels"]if (r["seed"],r["arm"])==(i,a)]
        print(i,a,"exact",[r["exact"]for r in p],"start",[r["start"]for r in p],"echo",[r["echo"]for r in p])


if __name__=="__main__":emit()

"""WORKVOTE. Public provenance, exactness and choice summaries. No simulated text."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workvote_run as r
from workvote_run import old,w,cases,probe,NAMES
from test_workvote_public import grade,BASIC,ROLES
from homeport_scores import H,hashed,report,Tokenizer
from broadsheet_scores import words,short


def collect():
    assert ROLES==NAMES and BASIC==probe.BASIC
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        path=r.site(Path(),i)
        if not (H/path/"replay.json").is_file():continue
        root=old.site(Path(),i)
        x,y=[report.read(path/(s+".json"))for s in ("exam","replay")]
        a,b=[report.read(root/(s+".json"))for s in ("exam","replay")]
        p=x["proof"]
        previous=a["proof"]
        assert y["proof"]==p and p["scripts"]==r.scripts()and p["seed"]==i
        assert b["proof"]==previous and previous["scripts"]==old.scripts()
        assert previous["policy"]==p["policy"]and previous["atlas"]==p["atlas"]
        assert hashed(root/"replay.json")==p["source"]
        t["runs"].append(dict(seed=i,policy=p["policy"],source=p["source"],atlas=p["atlas"],
            scripts=w.stamp(p["scripts"]),exam=hashed(path/"exam.json"),replay=hashed(path/"replay.json"),
            seconds=x["seconds"],again=y["seconds"]))
        for panel in cases.PANELS:
            deck=list(cases.cases(panel))
            assert len(deck)==8
            for j,plan in enumerate(deck):
                key=panel+"_%02d"%j
                filename=key+".json"
                origin=report.read(root/filename)
                content=report.read(path/filename)
                assert hashed(path/filename)==p["cases"][key]
                assert hashed(root/filename)==previous["cases"][key]
                assert len(content)==6*len(origin["probes"])
                for q,z in enumerate(origin["probes"]):
                    assert w.digest(H/root/(key+"_"+str(q)+".npz"))==origin["checkpoints"][q]["file"]
                    for name,forms in (("old",plan["original"]["ask"][1:]),("new",r.FRESH)):
                        for k,form in enumerate(forms):
                            row=content[f"{q}_{name}_{k}"]
                            assert row["j"]==q and row["form"]==name and row["role"]==k
                            assert row["mark"]==w.stamp(form)
                            tag=dict(seed=i,panel=panel,case=j,j=q,form=name,role=NAMES[k])
                            if k==0 and name=="old":
                                assert all({**row,**row["answers"]["base"]}[var]==value for var,value in z.items())
                            t["intake"].append(dict(**tag,previous=hashed(root/filename),result=hashed(path/filename),
                                **{s:y for s,y in row.items()if s not in ("j","form","role","answers","donor")},
                                donor=row["donor"]or"none"))
                            for arm,v in sorted(row["answers"].items()):
                                current=words(tok,v["ids"])
                                stop=int(v["ids"][-1]==3)
                                text=short(current)
                                hit=int(text==plan["original"][NAMES[k]])
                                rival=int(text==plan["original"][r.OTHER[k]])
                                can=stop*row["actual"]*int(not v["veto"])
                                act=can*row["active"]
                                recipient=int(panel=="paired" and text==deck[j^1]["original"][NAMES[k]])
                                t["answers"].append(dict(**tag,route=arm,out=w.stamp(current),n=len(v["ids"]),
                                   requested=hit,alternative=rival,possible=hit*can,success=hit*act,given=recipient*act,
                                   ended=stop,unsafe=row["active"]*int(v["veto"]>0),**{m:y for m,y in v.items()if m!="ids"}))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),1000):
            report.output("workvote_%s_%03d.csv"%(k,j//1000+1),rows[j:j+1000])
    print("WORKVOTE",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()

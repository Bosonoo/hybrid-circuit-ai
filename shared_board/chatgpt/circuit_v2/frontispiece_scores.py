"""Public receipts for FRONTISPIECE. Answers and questions stay out of these tables."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import frontispiece_run as r
from frontispiece_run import digest,signature,task


def get(p):
    return report.read(p.relative_to(report.DATA))


def check(t,a,i):
    h=report.DATA
    p=r.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==r.config(h,a,i,get)
    t["inputs"].append(dict(actor=a,seed=i,parent=cfg["page"],reader=cfg["reader"],
                   signal=cfg["signal"],study=cfg["protocol"],settings=signature(cfg),code=signature(cfg["codes"])))
    packets=[]
    for v in task.PANELS:
        for d in (0,1):
            q=p/(v+str(d)+".json")
            if not q.exists():
                continue
            packet=get(q)
            assert all(packet[key]==x for key,x in r.inputs(p,cfg,v,d).items())
            cases,outputs=packet["cases"],packet["outcomes"]
            assert len(cases)==48 and len(outputs)==432
            for x in outputs+cases:
                assert (x["actor"],x["seed"],x["panel"],x["draw"])==(a,i,v,d)
            by={(x["j"],x["task"],x["mode"],x["path"]):x for x in outputs}
            assert len(by)==432
            for c in cases:
                def find(path,mode="timely"):
                    return by[c["j"],c["task"],mode,path]
                assert c["question"]==signature(task.questions(c["task"])[c["j"]])
                assert c["look"]==int(c["drive"]>0.)
                assert find("denied")["word"]==find("blank")["word"]
                for mode in task.MODES:
                    seen=find("chosen",mode)
                    assert seen["opened"]==c["look"]
                    assert seen["word"]==(find("own",mode) if c["look"] else find("denied"))["word"]
                assert c["selected"]==find("chosen")["ok"] and c["direct"]==find("denied")["ok"]
                assert c["local"]==find("chosen","local")["ok"] and c["prior"]==find("chosen","prior")["ok"]
                assert c["strong"]==c["look"]*(1-c["direct"])*(1-find("blank")["ok"])*find("own")["ok"]*find("other")["alt"]
                assert c["raw"]==find("own")["internal"] and c["granted"]==find("own")["ok"]
            t["cases"].extend(cases)
            t["arms"].extend(outputs)
            packets.append(packet)
    if not (p/"result.json").exists():
        return
    result=get(p/"result.json")
    assert len(packets)==4 and result==r.finish(cfg,packets)
    restored=int((p/"restart.json").exists())
    if restored:
        assert get(p/"restart.json")==r.proof(p,result)
    for k in task.FIELDS:
        t["summary"].append(dict(actor=a,seed=i,task=k,restored=restored,**result["summary"][k],
          retained=result["retained"],target=int(k in task.ADDITIONAL),
          passed=result["met"].get(k,0)*restored,proof=result["blocks"],evidence=digest(p/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in r.PARENTS:
            check(t,a,i)
    for k,rows in t.items():
        n=1370
        for j in range(0,len(rows),n):
            filename="frontispiece_"+k+"_%02d.csv"%(j//n+1)
            report.output(filename,rows[j:j+n])
            assert (report.HERE/"metrics"/filename).stat().st_size<940000
    print("FRONTISPIECE",len(t["inputs"]),len(t["cases"]),len(t["summary"]))


if __name__=="__main__":
    emit()

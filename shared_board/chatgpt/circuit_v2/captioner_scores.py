"""CAPTIONER. Recheck all saved branches and publish counts without any writer text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
import captioner_run as run
import captioner_cases as c

H=report.DATA
LOCK="ed25a6290ed8e2e22ca185e434a3bb4bf9b3c544a9705ba70bf6c94b03ee0946"


def take(p):
    return report.read(p.relative_to(H))


def check(panel,pairs,codec,t,tag):
    for d,entry in enumerate(pairs):
        for page,x in entry["views"].items():
            label=dict(**tag,panel=panel,draw=d,page=page)
            for r in x["seen"]:
                assert r["valid"] in (0,1) and r["exact"] in (0,1)
                t["pages"].append(dict(**label,**r))
            t["forks"].append(dict(**label,start=entry["start"],before=x["entered"],
                                   output=run.signature(x["forks"]),active=sum(entry["active"])))
            for q in x["forks"].values():
                for ls in q.values():
                    for r in ls:
                        ids=r["ids"]
                        assert all(8<=j<4096 for j in ids) and len(ids)<=c.CAP
                        assert r["reason"]==("limit" if len(ids)==c.CAP else "end")
                        assert r["text"]==codec.decode([j-8 for j in ids])
                        assert 0<=r["blocked"]<=min(c.CAP,len(ids)+1)


def collect(a,i,k,t,codec):
    p=run.folder(H,a,i,k)
    if not (p/"settings.json").is_file():
        return
    root,setup=run.source(H,a,i,k,take)
    cfg=take(p/"settings.json")
    assert cfg==run.config(H,a,i,k,setup)
    exists=(p/"restart.json").is_file()
    tag=dict(actor=a,seed=i,course=k,restarted=int(exists))
    t["settings"].append(dict(**tag,setup=run.digest(p/"settings.json"),
        **{key:v for key,v in cfg.items() if key not in ("code","replay","actor","seed","course")}))
    tests={}
    retry=None
    for panel in c.PANELS:
        if not (p/(panel+".json")).is_file():
            continue
        pairs,lines,stats=run.verify(p,root,panel,take)
        datum=take(p/(panel+".json"))
        tests[panel]=stats
        label=dict(**tag,panel=panel)
        check(panel,pairs,codec,t,tag)
        if panel==run.REPLAY[0]:
            retry=pairs[run.REPLAY[1]]
        t["sources"].append(dict(**label,summary=run.digest(p/(panel+".json")),
                         **{x:y for x,y in datum.items() if x!="stats"}))
        for key,group in [("items",lines),*stats.items()]:
            t[key].extend(dict(**label,**r) for r in group)
    if not (p/"result.json").is_file():
        assert not exists
        return
    result=take(p/"result.json")
    assert result==run.finish(p,tests)
    if exists:
        assert retry is not None and take(p/"restart.json")==run.seal(p,retry)
    t["verdict"].append(dict(**tag,**result["decision"],summary=run.digest(p/"result.json"),
         replay=run.digest(p/"restart.json") if exists else "pending"))


def emit():
    assert c.seal()==LOCK
    t=defaultdict(list)
    alpha=H/"v2books/edition1/alphabet.json"
    if not alpha.exists():
        return
    codec=Tokenizer.from_file(str(alpha))
    for a in c.PARENTS:
        for i in (1,2,3):
            for k in c.COURSES:
                collect(a,i,k,t,codec)
    for name,batch in t.items():
        step=480 if name=="settings" else 1250
        for j in range(0,len(batch),step):
            report.output("captioner_"+name+"_%02d.csv"%(1+j//step),batch[j:j+step])
    print("CAPTIONER",len(t["settings"]),len(t["verdict"]),len(t["items"]))


if __name__=="__main__":
    emit()

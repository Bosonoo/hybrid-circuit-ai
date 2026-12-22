"""AUTHORSDESK. Reconstruct every score. No prose, images or tensors exported."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import authorsdesk_measure as m
import authorsdesk_run as r
from authorsdesk_run import build,task as c,checksum,signature,digest


def parent(k):
    if k=="intro":
        return None
    if k in ("check","keep","change"):
        return "intro"
    if k in ("resume","quiet"):
        return "read_own" if k=="resume" else "resume"
    t=k.split("_")[0]
    return t if t in ("change","keep") else "check"


def expected(k):
    if k=="intro":
        return ("check","keep","change")
    if k=="check":
        return tuple(t+"_"+arm for t in c.REQUESTS for arm in c.MODES)
    if k in ("keep","change"):
        return tuple(k+"_"+m for m in ("own","deny","blank","forced"))
    if k=="read_own":
        return ("resume",)
    if k=="resume":
        return ("quiet",)
    return ()


def audit(attempts,full,idx):
    for (j,d),row in attempts.items():
        for k,rec in row.items():
            old=parent(k)
            if old:
                prior=row[old]
                assert prior["record"]["complete"]
                assert rec["record"]["before"]==prior["record"]["review"]
                supplied=prior["doc"]
                if rec["mode"]=="blank":
                    supplied=checksum("")
                if rec["mode"]=="swap":
                    supplied=attempts[j,1-d]["intro"]["doc"]
                assert rec["source"]==supplied
            else:
                assert rec["source"]==checksum("")
            if j<2:
                for child in expected(k):
                    if full or child in row:
                        assert (child in row)==bool(rec["record"]["complete"])
        if full:
            assert "intro" in row
    if full:
        assert len(attempts)==7 and len(idx)==sum(map(len,attempts.values()))


def inspect(t,h,a,i,get):
    p=build.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert (cfg["actor"],cfg["seed"])==(a,i)
    assert cfg["lock"]==c.lock()==build.LOCK and cfg["files"]==build.files(build.CORE)
    ident=dict(actor=a,seed=i)
    book=cfg["writer"]
    t["parents"].append(dict(**ident,writer=book["sha256"],count=book["count"],
          course=book["fit"],hand=cfg["hand"],code=signature(cfg["files"]),
          seal=cfg["lock"],tokenizer=book["alphabet"],temperature=cfg["temperature"],
          editor=cfg["editor"],limit=cfg["limit"],movement=cfg["motion"],quiet=cfg["quiet"],
          route=cfg["route_weights"],route_size=cfg["route_size"],config=signature(cfg)))
    pre=p/"check.json"
    if not pre.exists():
        return
    checked=get(pre)
    assert checked["config"]==signature(cfg)
    for x in checked["checks"]:
        assert x["owner"] and x["restored"]==10 and (x["equal"]==x["ref"] or x["opened"]<0)
        t["parity"].append(dict(**ident,**x))
    me=p/"method.json"
    if not me.exists():
        return
    spec=get(me)
    assert spec==dict(config=digest(p/"settings.json"),check=digest(pre),files=build.files(("authorsdesk_run",)))
    lock=digest(me)
    live=(p/"result.json").exists()
    again=int((p/"restart.json").exists() and live)
    piv=defaultdict(dict)
    idx={}
    events=[]
    for path in sorted(p.glob("visit*.json")):
        start,d,k=path.stem.split("_",2)
        j,d=int(start[5:]),int(d)
        row=c.row(j,d,"keep" if k=="keep" else "change")
        saved,words,tape=r.collect(path,row,get)
        assert saved["method"]==lock and (saved["case"],saved["draw"])==(j,d)
        assert bool(saved["state"])==bool(k in ("intro","check") and saved["record"]["complete"])
        info=m.metrics(saved)
        rec=saved["record"]
        assert rec["ticks"]<=2*cfg["motion"]+c.EDITOR+32 and info["pieces"]<=c.LIMIT
        doc=rec["output"] if rec["submitted"] and rec["opened"]==0 else saved["source"]
        piv[j,d][k]=dict(**saved,metrics=info,text=words,doc=doc)
        idx[path.stem]=digest(path)
        events.append(dict(**ident,j=j,draw=d,segment=k,part=saved["part"],mode=saved["mode"],
                **info,source=idx[path.stem],motion=rec["moved"],review=rec["review"]))
    audit(piv,live,idx)
    if live:
        assert get(p/"result.json")==dict(method=lock,receipts=idx)
    if again:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),replay=len(idx),restored=1)
    drafts=[]
    controls=[]
    for (j,d),v in sorted(piv.items()):
        grade=m.assess(j,d,v,piv.get((j,1-d),{}))
        dest=controls if j>=2 else drafts
        dest.append(grade)
    t["events"].extend(events)
    for name,rows in (("drafts",drafts),("controls",controls)):
        t[name].extend(dict(**ident,**b) for b in rows)
    t["summary"].append(dict(**ident,finished=int(live),**m.total(drafts,controls,events,again)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.ACTORS:
            inspect(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for k,rows in t.items():
        for z in range(0,len(rows),720):
            f="authorsdesk_"+k+"_%02d.csv"%(1+z//720)
            report.output(f,rows[z:z+720])
            assert (report.HERE/"metrics"/f).stat().st_size<920000
    print("AUTHORSDESK",len(t["events"]),len(t["drafts"]),len(t["controls"]),sum(x["restarted"] for x in t["summary"]))


if __name__=="__main__":
    emit()

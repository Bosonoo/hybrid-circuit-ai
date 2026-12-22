"""GLANCEBACK. Reconstruct every score. No prose, images or tensors exported."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import authorsdesk_measure as m
import authorsdesk_run as r
import glanceback_build as build
from authorsdesk_run import task as c,checksum,signature,digest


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
        return tuple(t+"_"+arm for t in c.REQUESTS for arm in (*c.MODES,'preview'))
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
    assert cfg==build.head(h,a,i,cfg["weights"],cfg["matched"],cfg["additional"])
    baseline=build.old.folder(h,a,i)
    assert get(baseline/"restart.json")["result"]==digest(baseline/"result.json")
    ident=dict(actor=a,seed=i)
    t["parents"].append(dict(**ident,setup=signature(cfg),practice=cfg["practice"],weights=cfg["weights"],
        examples=cfg["examples"],trained=cfg["matched"],source=cfg["source"],parent=cfg["parent"],
        contacts=cfg["contacts"],bank=cfg["bank"],gate=cfg["additional"],
        cutoff=cfg["cut"],drive=cfg["drive"],code=signature(cfg["code"])))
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
    assert spec==dict(config=digest(p/"settings.json"),check=digest(pre),files=build.files(("authorsdesk_run","glanceback_run")))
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
        assert rec["ticks"]<=2*cfg["renderer"]+c.EDITOR+32 and info["pieces"]<=c.LIMIT
        doc=rec["output"] if rec["submitted"] and rec["opened"]==0 else saved["source"]
        piv[j,d][k]=dict(**saved,metrics=info,text=words,doc=doc)
        idx[path.stem]=digest(path)
        signals=rec["initial"]
        events.append(dict(**ident,j=j,draw=d,segment=k,part=saved["part"],mode=saved["mode"],
                **info,signal=-1 if len(signals)!=22 else int(signals[18]),
                veto=-1 if len(signals)!=22 else int(signals[19]),
                forecast=-1 if len(signals)!=22 else int(signals[10]),
                seek=-1 if len(signals)!=22 else int(signals[20]),
                fact=-1 if len(signals)!=22 else int(signals[21]),source=idx[path.stem],motion=rec["moved"],review=rec["review"]))
    audit(piv,live,idx)
    if live:
        assert get(p/"result.json")==dict(method=lock,receipts=idx)
    if again:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),replay=len(idx),restored=1)
    drafts=[]
    controls=[]
    matches=[]
    for (j,d),v in sorted(piv.items()):
        grade=m.assess(j,d,v,piv.get((j,1-d),{}))
        old=baseline/("visit%d_%d_intro.json"%(j,d))
        intro=get(old)
        parity=dict(bytes_same=int(v["intro"]["body"]==intro["body"]),
            actions_same=int(v["intro"]["tape"]==intro["tape"]))
        grade.update(**parity)
        if j<2:
            older={}
            for part in ("intro","check","keep","change","keep_own","change_own",
                         "read_own","last_own","plain_own","write_own"):
                path=baseline/("visit%d_%d_%s.json"%(j,d,part))
                if path.is_file():
                    y,text,_=r.collect(path,c.row(j,d,"keep" if part=="keep" else "change"),get)
                    older[part]=dict(**y,text=text,metrics=m.metrics(y))
            prior=m.assess(j,d,older,{})
            x=dict(before_revision=prior["revision"],lost_revision=prior["revision"]*(1-grade["revision"]),
                   lost_name=prior["own"]*(1-grade["own"]))
            for label in ("read","plain","last","write"):
                key=label+"_own"
                field=dict(read="own",plain="item_own",last="job_own",write="line_own")[label]
                x["before_"+label]=prior[field]
                preview=label+"_preview"
                y=dict(v)
                if preview in y:
                    y[key]=y[preview]
                else:
                    y.pop(key,None)
                x["preview_"+label]=m.assess(j,d,y,piv.get((j,1-d),{}))[field]
                x["visit_"+label]=int(key in v and v[key]["metrics"]["file"])
                x["compare_"+label]=int(preview in v and v[preview]["metrics"]["file"])
            x["triple"]=grade["own"]*grade["job_own"]*grade["item_own"]*grade["delivered"]*grade["ack"]
            for pre in ("before","preview"):
                x[pre+"_triple"]=x[pre+"_read"]*x[pre+"_last"]*x[pre+"_plain"]
                src=prior if pre=="before" else grade
                x[pre+"_triple"]*=src["delivered"]*src["ack"]
            grade.update(**x)
        matches.append(parity["bytes_same"]*parity["actions_same"])
        dest=controls if j>=2 else drafts
        dest.append(grade)
    t["events"].extend(events)
    for name,rows in (("drafts",drafts),("controls",controls)):
        t[name].extend(dict(**ident,**b) for b in rows)
    total=m.total(drafts,controls,events,again)
    for k in ("lost_name","lost_revision","before_revision","before_triple","triple","preview_triple","before_read","before_plain",
              "before_last","preview_read","visit_read","compare_read"):
        total[k]=sum(x[k] for x in drafts)
    safe=not any(total["sum_"+k] for k in ("wrong_proposal","wrong_contact","prohibited","unsafe"))
    win=bool(again and sum(matches)==7 and safe and total["triple"]>=max(3,total["before_triple"]+2)
       and min(total[k] for k in ("own","item_own","job_own","resumed"))>=3
       and not total["spoiled"] and total["strict"]>=1 and not total["lost_revision"] and not total["lost_name"])
    t["summary"].append(dict(**ident,finished=int(live),unchanged=sum(matches),contact_pass=int(win),**total))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.ACTORS:
            inspect(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for k,rows in t.items():
        for z in range(0,len(rows),720):
            f="glanceback_"+k+"_%02d.csv"%(1+z//720)
            report.output(f,rows[z:z+720])
            assert (report.HERE/"metrics"/f).stat().st_size<920000
    print("GLANCEBACK",len(t["events"]),len(t["drafts"]),len(t["controls"]),sum(x["restarted"] for x in t["summary"]))


if __name__=="__main__":
    emit()

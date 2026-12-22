"""BACKCHECK. Validate only pre-arrival slots against the previous first choice. Intervene on the reading decision while leaving language generation unchanged."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinline_run as prior
from joinline_run import (sim,task,phys,checksum,persist,collect,read,digest,files,
        signature,keep,fingerprint,stamp,opening)
import backcheck_cell as opt
from backcheck_cases import ARMS,SITES,lock,summarize

LOCK="71e06fe15dea753df3a6380a494819420278aec58305a1307aa28b95b56b88b7"


def folder(h,a,i):
    return h/("v2backcheckview"+a+str(i))


def config(h,a,i):
    assert lock()==LOCK
    prev=prior.folder(h,a,i)
    assert prior.config(h,a,i)==read(prev/"settings.json")
    return dict(writer=a,seed=i,setup=digest(prev/"settings.json"),lock=LOCK,
         programs=files(("backcheck_view","backcheck_cell","backcheck_cases","backcheck_run","byheart_cell",
                       "resonance_cell","carryonr_cell","marginalia_cell",*prior.CODE)),
         torch=str(torch.__version__),views=2,conditions=list(ARMS))


def previous(path,site,view,how,load=read):
    j,d,q=site
    item=(j,d,view,q)
    p=path/(task.key(item,how)+".json")
    obj,t,tape=collect(p,task.ask(item,how),load)
    assert obj["setup"]==digest(path/"settings.json") and obj["site"]==list(item) and obj["mode"]==how
    return obj,t,tape,digest(p)


def summarise_result(row,txt,ref,before,live,trial):
    obj,old,tape,receipt=ref
    r=obj["record"]
    assert old==txt and r["output"]==row["output"] and row["moved"]==r["moved"]
    for key in ("submitted","opened","total_raw","applied","sights","evidence","first","typed","button","ticks"):
        assert r.get(key)==row.get(key)
    c=obj["counts"]
    return dict(clean=int(c["fresh"] and c["original"] and c["preserved"]),name=c["name"],
           mentioned=c["original"],fresh=c["fresh"],preserved=c["preserved"],violation=c["violation"],
           stopped=c["stop"],delivered=c["submitted"],access=c["inspected"],presses=c["presses"],
           ticks=c["ticks"],proposal=r["first"],buttons=r["total_raw"],applied=r["applied"],
           matched=receipt,live=int(live),trial=trial,before=before,body=row["output"],movement=row["moved"])


def press(path,parent,actor,tiles,site,g,mode,change,carry,entry,latest,other):
    j,d,q=site
    item=(j,d,g,q)
    ordinary=previous(parent,site,g,"own")
    orig=ordinary[0]["record"]
    assert orig["before"]==latest["before"] and orig["visible"]==entry["screen"]
    if not change:
        return summarise_result(orig,ordinary[1],ordinary,entry["starting"],False,"")
    ref=previous(parent,site,g,"forced" if entry["looks"] else "deny")
    ask=task.ask(item,"own")
    doc=latest["document"]
    leaf=path/(task.key(item,mode)+".json")
    with opt.instrument(actor.net.writer,mode):
        end,actual,text,tape,r=sim.perform(actor,tiles,ask,"read",carry,doc,doc,True,g)
    position,committed=sim.replay_scene(tiles,ask,"read",carry[1],doc,doc,True,tape,r,text,g)
    assert committed==actual and (end is None or position==end[1])
    assert entry["choice"]==r["first"] and entry["starting"]==r["before"]
    assert np.array_equal(tape,ref[2])
    assert task.judge(q,"own",latest,other,r,text,doc,doc)==ref[0]["counts"]
    saved=persist(leaf,text,tape,False,end)
    key=keep(leaf,dict(**saved,part="read",site=list(item),mode=mode,
                   message=checksum(ask["read"]),record=r))
    return summarise_result(r,text,ref,entry["starting"],True,key)


def probe(p,parent,actor,tiles,site,roots,seal):
    j,d,q=site
    latest,other=roots[j,d],roots[j,1-d]
    start=phys.seed(latest["history"])
    peer=phys.seed(other["history"])
    if start is None or peer is None:
        return dict(config=seal,site=list(site),eligible=0)
    raw,position=start
    assert fingerprint(raw)==latest["before"] and fingerprint(peer[0])==other["before"]
    record=task.ask((j,d,0,q),"own")
    doc=latest["document"]
    screen=sim.Buffer(tiles,sim.scene(record,"read"),record["read"],doc,position,0,doc,True)
    image=screen.frame()
    marker=sim.picture(image)
    x,logits,z,steps=opt.forecast(actor,raw,record["read"])
    references=[previous(parent,site,g,"own")[0]["record"] for g in (0,1)]
    assert all(t["visible"]==marker and t["before"]==latest["before"] for t in references)
    # The physical trace preserves the first 22 choice currents. If it opened Files,
    # 22:24 retain the desired side and 24:26 incorporate the *subsequent* light.
    assert references[0]["initial"][:24]==references[1]["initial"][:24]
    assert references[0]["first"]==references[1]["first"]
    for start,r in enumerate(references):
        if r["first"]==3 and r["sights"]:
            assert r["sights"][0]["page"]==start
            if r["initial"][24]:
                assert r["initial"][24]==start+1
                assert bool(r["initial"][25])==(r["initial"][22+start]>0.)
    decisions={}
    evidence={}
    for mode in ARMS:
        state=opt.affect(raw,peer[0],mode,z)
        assert fingerprint(raw)==latest["before"] and fingerprint(peer[0])==other["before"]
        with opt.instrument(actor.net.writer,mode):
            ans=actor.desk.take(image,actor.desk.ready(state))
        result=opt.readout(ans,mode,x,logits,actor.port.mask,z,steps)
        if mode=="natural":
            assert ans.choice==references[0]["first"]
            assert ans.light.tolist()[:24]==references[0]["initial"][:24]
            assert not any(ans.light.tolist()[24:])
        # Every condition executes the real file decision. The physical path
        # is rerun only on a change of choice. All others refer to the actual
        # earlier trajectory, with no claim of a newly advanced state.
        altered=result["choice"]!=references[0]["first"]
        assert not altered or (result["choice"]==3)!=(references[0]["first"]==3)
        entry=dict(**result,changed=int(altered),screen=marker,starting=fingerprint(state))
        decisions[mode]=entry
        evidence[mode]=[press(p,parent,actor,tiles,site,g,mode,altered,(state,position),entry,latest,other)
                           for g in (0,1)]
    return dict(config=seal,site=list(site),eligible=1,decisions=decisions,evidence=evidence)


def validate(path,prior_path,setup,load=read,complete=True):
    table={}
    moves={}
    rows=[]
    trials=[]
    sources={}
    for site in SITES:
        j,d,q=site
        key=f"turn{j}{d}{q}"
        p=path/(key+".json")
        if not p.exists():
            assert not complete
            continue
        r=load(p)
        assert r["config"]==setup and r["site"]==list(site)
        sources[key]=digest(p)
        if not r["eligible"]:
            continue
        regular=r["decisions"]["natural"]
        assert r["decisions"]["sham"]==dict(regular,arm="sham")
        assert r["decisions"]["faint"]["choice"]==regular["choice"]
        assert r["decisions"]["sharp"]["entropy"]<=regular["entropy"]+1e-10
        assert r["decisions"]["soft"]["entropy"]>=regular["entropy"]-1e-10
        for mode in ARMS:
            a=r["decisions"][mode]
            assert a["arm"]==mode and a["screen"]==regular["screen"]
            assert (a["choice"]!=regular["choice"])==a["changed"]
            assert (a["choice"]==3)==a["looks"]
            if mode in opt.TEMP:
                assert a["starting"]==regular["starting"] and a["similar"]==regular["similar"]
            if mode not in opt.TEMP:
                assert a["entropy"]==regular["entropy"]
            table[(*site,mode)]=a
            rows.append(dict(j=j,draw=d,q=q,**a,receipt=sources[key]))
            for g,e in enumerate(r["evidence"][mode]):
                assert e["live"]==a["changed"] and e["proposal"]==a["choice"]
                how="own" if not e["live"] else "forced" if a["looks"] else "deny"
                earlier=previous(prior_path,site,g,how,load)
                old=earlier[0]["record"]
                txt=earlier[1]
                if e["live"]:
                    item=(j,d,g,q)
                    same=path/(task.key(item,mode)+".json")
                    rec,txt,tape=collect(same,task.ask(item,"own"),load)
                    assert np.array_equal(tape,earlier[2]) and rec["site"]==list(item)
                    assert e["trial"]==digest(same) and rec["mode"]==mode
                    old=rec["record"]
                    sources[same.stem]=e["trial"]
                assert e==summarise_result(old,txt,earlier,a["starting"],e["live"],e["trial"])
                moves[(*site,mode,g)]=e
                trials.append(dict(j=j,draw=d,q=q,arm=mode,view=g,**e))
    if not complete:
        return rows,trials,None
    result=dict(config=setup,decisions=signature(rows),tapes=signature(trials),sources=sources,
           reference=digest(prior_path/"restart.json"),totals=summarize(table,moves))
    return rows,trials,result


@torch.no_grad()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=config(h,a,i)
    seal=keep(p/"settings.json",cfg)
    parent=prior.folder(h,a,i)
    again=stage=="restart"
    full=stage!="pilot"
    if full:
        assert read(parent/"restart.json")==stamp(parent,read(parent/"result.json"))
    agents,tiles=prior.construct(h,a,i,cfg=prior.config(h,a,i))
    roots=opening(h,a,i)
    for site in reversed(SITES) if again else SITES:
        j,d,q=site
        if not full and j:
            continue
        report=p/f"turn{j}{d}{q}.json"
        if not again and report.exists():
            continue
        packet=probe(p,parent,agents["own"],tiles,site,roots,seal)
        previous_file=h/("v2backcheck"+a+str(i))/report.name
        if previous_file.is_file():
            original=read(previous_file)
            assert packet==dict(original,config=seal)
        if again:
            assert read(report)==packet
        keep(report,packet)
    decisions,events,res=validate(p,parent,seal,complete=full)
    print(a,i,stage,len(decisions),sum(z["live"] for z in events))
    if full:
        if again:
            assert read(p/"result.json")==res
        keep(p/"result.json",res)
        if again:
            keep(p/"restart.json",stamp(p,res))
        print([(z["first"],z["looks_up"],z["looks_down"],z["same_fix"],z["useful"])
               for z in res["totals"] if z["request"]=="plain"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])

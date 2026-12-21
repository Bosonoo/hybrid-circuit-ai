"""CITATION. Score free replies, compare supervision and count collateral damage."""
from collections import defaultdict
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from citation_cases import ROLES,ACTIONS,SIZE
from citation_fit import (directory,cases,config,read,baseline,MODELS,VARIANTS,signature,proof,
    digest,SEAL,STEPS_FIT,EPS,BLIND)
from citation_run import settings,TIE
from wholeword_scores import (measure,measure_panel,FROZEN,verdict,compare,route,BATCH,CAP,AUDIT,
    parent_receipt,check_history,SheetAlphabet,alphabet)
from wordtrace_run import path as traces
from wholeword_train import sources,order,LR,DECAY,BETAS
from wholeword_cell import signs


ROOT=report.DATA
PARTS=(*VARIANTS,*("ref_"+k for k in VARIANTS))
QUESTIONS=tuple("fresh_"+k+"_delay" for k in ROLES)


def remove_deposit(r):
    return {k:v for k,v in r.items() if k!="deposit"}


def steps(before,after,key="literal"):
    assert len(before)==len(after)
    fixed=sum(b[key]==0 and a[key]==1 for b,a in zip(before,after))
    hurt=sum(b[key]==1 and a[key]==0 for b,a in zip(before,after))
    assert sum(a[key]-b[key] for b,a in zip(before,after))==fixed-hurt
    return fixed,hurt,fixed-hurt


def complete(group):
    assert len(group)==len(ACTIONS) and set(group)==set(ACTIONS)
    assert all(len(v)==SIZE for v in group.values())
    finished=[int(all(group[k][j]["literal"]==1 for k in ACTIONS)) for j in range(SIZE)]
    pairs=[finished[j]*finished[j+1] for j in range(0,SIZE,2)]
    return finished,pairs


def sight(t,who,extra,answers,codec,mask):
    def decode(z):
        return codec.decode([k-8 for k in z])
    results=defaultdict(dict)
    for tag,items in extra.items():
        q=[FROZEN,*PARTS]
        if tag in ROLES:
            q+=[k+"_"+act for k in PARTS for act in ("swap","sham")]
        for j,(input0,trial) in enumerate(zip(items,answers[tag],strict=True)):
            target=input0["expected"]
            want=[u+8 for u in codec.encode(target).ids]+[3]
            assert mask[want].all() and len(want)<=CAP and decode(want[:-1])==target
            assert set(q)==set(trial)
            for mode in q:
                body=trial[mode]
                simple=remove_deposit(body)
                if mode.endswith("_sham"):
                    assert simple==remove_deposit(trial[mode.removesuffix("_sham")])
                ids=body["ids"]
                assert (len(ids)==CAP or ids[-1]==3) and len(ids)<=CAP and mask[ids].all()
                assert (mode==FROZEN)==(body["opening"] is None)
                mass=body.get("deposit",-1)
                assert (mass>=0)==(mode in PARTS and tag in ROLES) and mass<=1.+EPS
                installed=int(mass>.5+TIE) if mass>=0 else -1
                other=input0["new"] if tag=="consider" else input0["original"] if tag=="apply" else ""
                row=measure(body,trial[FROZEN],want,decode,target,input0["opposite"],other)
                seen=dict(field=input0["role"],pair=input0["pair"],side=input0["side"],
                       mass=mass,installed=installed,**row)
                results[mode].setdefault(tag,[]).append(seen)
                t["blind_items"].append(dict(**who,variant=mode,task=tag,item=j,**seen))
    summary={}
    for k,value in results.items():
        for tag,items in value.items():
            assert len(items)==SIZE
            t["blind_panels"].append(dict(**who,variant=k,task=tag,n=len(items),
                **{word:sum(max(0,v[word]) for v in items)
                   for word in ("literal","soft","installed","early","changed_to","stop","high","whole_high",
                                "choice","foil","same","forbidden")},
                pairs=sum(b["literal"]*a["literal"] for a,b in zip(items[::2],items[1::2]))))
        if k not in (*PARTS,FROZEN):
            continue
        finished,pairs=complete(value)
        for j,line in enumerate(finished):
            t["groups"].append(dict(**who,variant=k,record=j,pair=j//2,complete=line,
                coupled=pairs[j//2],**{word:value[word][j]["literal"] for word in ACTIONS}))
        entries=[i for j in ROLES for i in value[j]]
        if k!=FROZEN:
            swapped=[i for j in ROLES for i in results[k+"_swap"][j]]
            assert sum(i["foil"]>=0 for i in swapped)==SIZE
            follows=sum(i["foil"]==1 for i in swapped)
            carried=sum(i["foil"]==1 and b["literal"] for i,b in zip(swapped,entries))
            kept=sum(i["foil"]<0 and i["literal"] for i in swapped)
        else:
            follows=carried=kept=-1
        repeats=sum(i["changed_to"] for i in value["consider"])
        assert 0<=repeats<=SIZE
        x=dict(origins=sum(i["literal"] for i in entries),
            installed=sum(max(0,i["installed"]) for i in entries),groups=sum(finished),pairs=sum(pairs),
            adopted=repeats,follow=follows,switch=carried,parallel=kept,
            **{j:sum(i["literal"] for i in value[j]) for j in ACTIONS})
        t["blind"].append(dict(**who,variant=k,**x))
        summary[k]=(x,entries,finished,pairs)
    return summary


def promotion(revised,earlier,blind,old,initial,gains,depth):
    # Do not turn one successful comparison into a cross-seed decision.
    fresh=gains[2]
    assert fresh==revised["fresh"]-earlier["fresh"]
    state=depth[2]
    fixed,spoiled,new=initial
    assert new==blind["origins"]-old["origins"]
    change=blind["groups"]-old["groups"]
    edits=revised["changed"]-earlier["changed"]
    preserved=revised["preserved"]-earlier["preserved"]
    mistakes=blind["adopted"]-old["adopted"]
    forecast=fresh>=6 and state>=4
    safe=min(edits,preserved)>=-1 and mistakes<=0
    tested=int(revised["from_restart"] and earlier["from_restart"])
    transfer=int(new>=6 and change>=2 and safe and tested)
    required=int(blind["groups"]>=18 and blind["pairs"]>=9 and blind["follow"]>=18)
    return dict(fixed=gains[0],spoiled=gains[1],fresh=fresh,
           installed=depth[0],removed=depth[1],deposits=state,
           original_fixed=fixed,original_hurt=spoiled,original_net=new,
           complete=change,adopted=mistakes,edits=edits,preserved=preserved,
           forecast=int(forecast),safe=int(safe),verified=tested,blind=required,
           transfer=transfer,together=int(forecast and transfer),
           capable=int(required and revised["passed"] and tested))


def prep(t,arm,i):
    folder=directory(ROOT,arm,i)
    if not (folder/"settings.json").exists():
        return
    sub=folder.relative_to(ROOT)
    cfg=report.read(sub/"settings.json")
    assert cfg["settings"]==sources() and cfg["structure"]==SEAL
    assert cfg["arm"]==arm and cfg["seed"]==i and cfg["signs"]==proof(signs())
    assert cfg["order"]==proof(order(i)) and cfg["updates"]==STEPS_FIT
    assert cfg["lr"]==LR and cfg["betas"]==list(BETAS) and cfg["wd"]==DECAY
    meta=dict(arm=arm,seed=i)
    ref=baseline(ROOT,arm,i)
    assert cfg==config(arm,i,cfg["body"],cfg["parent_state"])
    assert signature(read(ref/"settings.json"))==cfg["parent"] and cfg["blind"]==BLIND
    t["settings"].append(dict(**meta,course=signature(cfg),old=cfg["body"]["count"],
           origin=cfg["body"]["sha256"],**{k:v for k,v in cfg.items() if
           k not in ("arm","seed","body","settings","betas","origin","align")},
           first=cfg["origin"],beta1=cfg["betas"][0],beta2=cfg["betas"][1],**cfg["settings"],**cfg["align"]))
    if not (folder/"practice.json").exists():
        return
    p=report.read(sub/"practice.json")
    assert p["setup"]==signature(cfg) and p["reference"]==SEAL and p["lock"]["code"]==BLIND
    assert p["sense"]==read(ref/"practice.json")["sense"]
    t["practice"].append(dict(**meta,seconds=p["seconds"],**p["sense"],**{"test_"+k:v for k,v in p["lock"].items()}))
    jobs={}
    for variant,start in p["checked"].items():
        base=read(ref/variant/"training.json")[0]
        assert start["first"]==signature(base) and start["base"]==base["loss"]
        assert start["drift"]<=EPS
        t["matched"].append(dict(**meta,variant=variant,**start))
        jobs["ref_"+variant]=read(ref/variant/"result.json")["weights"]
    for mode in VARIANTS:
        part=folder/mode
        if not (part/"result.json").exists():
            continue
        rec=report.read(sub/mode/"result.json")
        tr=report.read(sub/mode/"training.json")
        assert rec["settings"]==signature(dict(course=signature(cfg),mode=mode))
        assert rec["weights"]==digest(part/"parameters.f32")==tr[-1]["weights"]
        assert rec["trace"]==digest(part/"training.json") and rec["save"]==digest(part/"save100.pt")
        assert rec["through"]==110 and rec["original"]==tr[99]["weights"]
        assert len(tr)==STEPS_FIT==rec["count"] and signature(tr[100:110])==rec["ten"]
        t["fits"].append(dict(**meta,variant=mode,**rec))
        jobs[mode]=rec["weights"]
        for j,x in enumerate(tr,1):
            assert x["step"]==j and all(math.isfinite(x[k]) for k in ("loss","spell","switch","norm"))
            assert x["drift"]<=EPS and math.isfinite(x["credit"])
            assert x["correct"]<=x["requested"]<=cfg["batch"]
            t["training"].append(dict(**meta,variant=mode,**{k:v for k,v in x.items() if k!="audit"}))
            if x["audit"]:
                t["gradients"].append(dict(**meta,variant=mode,step=j,**x["audit"]))
    if len(jobs)==4:
        return folder,sub,cfg,meta,jobs


def examine(t,info,exams,extra,codec,mask):
    folder,sub,cfg,who,jobs=info
    path=folder/"check"
    d=sub/"check"
    if not (path/"result.json").exists():
        return
    item=report.read(d/"result.json")
    params=report.read(d/"settings.json")
    assert item["histories"]==sum(len(z) for z in exams.values())+168==840
    file,ref=parent_receipt(ROOT,who["arm"],who["seed"],cfg["body"])
    assert settings(cfg,jobs,ref)==params and signature(params)==item["setup"]
    assert digest(path/"answers.private")==item["outputs"]
    answers=read(path/"answers.private")
    assert set(answers)==set(exams)|set(extra)
    old=read(file)
    assert sum(check_history(k,g,old) for k,g in answers.items())==288==item["exact_parent"]
    verified=(path/"restart.json").is_file()
    expected={}
    assert set(item["proofs"])=={"0","1"}
    key="fresh_name_delay"
    for num,marker in item["proofs"].items():
        observed=marker["continuation"]
        assert marker["prior"]==digest(path/("before"+num+".pt"))
        expected[num]=signature(observed)
        pos=int(num)*BATCH
        for mode in VARIANTS:
            rec=observed[mode]
            seq=[{k:r[mode][k] for k in ("ids","prob","blocked")} for r in answers[key][pos:pos+BATCH]]
            assert rec["replies"]==signature(seq) and len(rec["steps"])==AUDIT
            t["restart"].append(dict(**who,style=num,variant=mode,verified=int(verified),
                    snapshot=marker["prior"],through=signature(rec["steps"]),**{k:v for k,v in
                    rec.items() if k!="steps"}))
    if verified:
        audit=report.read(d/"restart.json")
        assert audit==dict(result=digest(path/"result.json"),replayed=expected,histories=24,
                          steps=AUDIT,drift=0,variants=2)
    t["results"].append(dict(**who,verified=int(verified),original=ref,**{k:v for k,v in item.items()
                                                       if k!="proofs"},**params["source"]))
    current={k:[{m:remove_deposit(a) for m,a in r.items()} for r in answers[k]] for k in exams}
    scores={k:measure_panel(t,who,k,exams[k],current[k],codec,mask) for k in exams}
    considered={}
    for mode in (FROZEN,*VARIANTS):
        entry=verdict(scores,mode,verified)
        considered[mode]=entry
        t["decisions"].append(dict(**who,**entry))
    t["contrast"].append(dict(**who,**compare(*(considered[m] for m in VARIANTS))))
    blind=sight(t,who,extra,answers,codec,mask)
    # Require independent verification of the baseline run and repetition
    # of identical parent answers. A partial trace is never an endpoint.
    arm,i=who["arm"],who["seed"]
    ref=baseline(ROOT,arm,i)/"check"
    trace=traces(ROOT,arm,i)
    if not (trace/"result.json").exists():
        return
    assert read(ref/"restart.json")["result"]==digest(ref/"result.json")
    reference=read(ref/"answers.private")
    assert read(ref/"result.json")["outputs"]==digest(ref/"answers.private")
    probed=read(trace/"result.json")
    refcfg=read(trace/"settings.json")
    assert probed["config"]==signature(refcfg)
    assert refcfg["reference"]==digest(ref/"answers.private")
    previous=defaultdict(list)
    before={k:measure_panel(previous,who,k,exams[k],reference[k],codec,mask) for k in exams}
    for key in exams:
        for j,(a,b) in enumerate(zip(current[key],reference[key],strict=True)):
            assert a[FROZEN]==b[FROZEN],(key,j)
    for name in VARIANTS:
        meta=dict(**who,variant=name)
        a,b=blind[name],blind["ref_"+name]
        earlier=verdict(before,name,True)
        old=[]
        new=[]
        compare_rows=[]
        for key in QUESTIONS:
            src=trace/(key+".json")
            assert probed["panels"][key]==digest(src)
            pack=read(src)
            assert pack["setup"]==signature(refcfg) and pack["panel"]==key
            for j,r in enumerate(pack["rows"][name]):
                q=answers[key][j][name]
                v=q["deposit"]
                s=r["details"]
                after=dict(installed=int(v>.5+TIE),literal=int(current[key][j][name]["ids"]==
                     [k+8 for k in codec.encode(exams[key][j]["target"]).ids]+[3]))
                # The exact outcome includes any valid alternate tokenisation.
                old_yes=before[key][name]
                seq=q["ids"]
                truth=int(seq[-1]==3 and codec.decode([k-8 for k in seq[:-1]])==exams[key][j]["target"])
                assert after["literal"]<=truth
                after["literal"]=truth
                prior=dict(installed=s["installed"],literal=r["arms"]["ordinary"]["right"])
                old.append(prior)
                new.append(after)
                compare_rows.append(dict(**meta,panel=key,index=j,base=s["deposit"],revised=v,
                   old=prior["installed"],new=after["installed"],before=prior["literal"],right=truth,
                   was_tie=int(abs(s["deposit"]-.5)<=TIE),tie=int(abs(v-.5)<=TIE)))
            assert sum(v["literal"] for v in old[-SIZE:])==old_yes["literal"]
            assert sum(v["literal"] for v in new[-SIZE:])==scores[key][name]["literal"]
        assert len(old)==len(new)==72
        t["sites"].extend(compare_rows)
        claim=promotion(considered[name],earlier,a[0],b[0],steps(b[1],a[1]),
                steps(old,new),steps(old,new,"installed"))
        wins=sum(x>y for x,y in zip(a[2],b[2]))
        losses=sum(x<y for x,y in zip(a[2],b[2]))
        assert wins-losses==claim["complete"]
        t["comparison"].append(dict(**meta,primary=int(name=="local" and arm==MODELS[0]),
              original=earlier["fresh"],updated=considered[name]["fresh"],
              before=sum(v["installed"] for v in old),after=sum(v["installed"] for v in new),
              blind_old=b[0]["origins"],blind_new=a[0]["origins"],
              groups_before=b[0]["groups"],groups_after=a[0]["groups"],repaired_groups=wins,
              spoiled_groups=losses,**claim))


def emit():
    tests,exams,_,stamp,_=cases(ROOT)
    assert stamp["code"]==BLIND
    t=defaultdict(list)
    codec=alphabet(ROOT)
    mask=SheetAlphabet(ROOT/"v2books/edition1/alphabet.json").mask
    for i in range(1,4):
        for arm in MODELS:
            info=prep(t,arm,i)
            if info:
                examine(t,info,exams,tests,codec,mask)
    print("CITATION",len(t["fits"]),len(t["results"]),len(t["comparison"]))
    for group,rows in t.items():
        if not rows:
            continue
        chunk=dict(items=2450,blind_items=2450,training=2100).get(group)
        if chunk is None:
            report.output("citation_"+group+".csv",rows)
        else:
            for j in range(0,len(rows),chunk):
                report.output("citation_"+group+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])


if __name__=="__main__":
    emit()

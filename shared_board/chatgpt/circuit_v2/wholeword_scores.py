"""WHOLEWORD. Recheck private unaided continuations. Export numeric evidence only."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from wholeword_run import (MODELS,VARIANTS,VIEWS,digest,read,settings,signature,
                          definitions,directory,route,check_history,parent_receipt,
                          OTHER,CAP,AUDIT,BATCH)
from wholeword_course import SEAL,proof,signs,material,SEED
from wholeword_cases import ROLES
from wholeword_train import sources,order,STEPS_FIT,LR,DECAY,BETAS
from rollcall_cases import alphabet
from refrain_cases import simple
from ribbon_port import SheetAlphabet

FROZEN="parent"
CUTOFF=.9
ROOT=report.DATA


def measure(candidate,reference,wanted,decode,label,opposite="",other=""):
    # Evaluate text literally through stop. Give no credit for an unfinished
    # prefix or for surrounding spaces. Alternate encodings count on the text
    # metric and are recorded separately on contact accuracy.
    sequence=candidate["ids"]
    probs=candidate["prob"]
    assert len(probs)==len(sequence)>0 and all(0<p<=1 for p in probs)
    assert 3 not in sequence[:-1]
    copied=int(sequence==reference["ids"])
    finished=sequence[-1]==3
    answer=decode(sequence[:-1] if finished else sequence)
    opening=candidate["opening"]
    assert opening is None or 0<=opening<=1
    first=next((k for k,(a,b) in enumerate(zip(sequence,wanted)) if a!=b),-1)
    yes=int(finished and label==answer) if label else -1
    if label and not yes:
        assert first>=0
    wrong=int(first>=0 and yes==0)
    route=int(opening>=.5) if opening is not None else -1
    path=math.prod(probs)
    return dict(literal=yes,soft=int(finished and simple(answer)==simple(label)) if label else -1,
        match=int(sequence==wanted) if label else -1,same=copied,
        foil=int(finished and opposite==answer) if opposite else -1,
        changed_to=int(finished and other==answer) if other else -1,
        stop=int(finished),size=len(sequence),length=len(wanted),
        choice=route,allow=opening if opening is not None else -1,
        forbidden=candidate["blocked"],first=first+1 if wrong else 0,
        miss_probability=probs[first] if wrong else -1,
        confidence=path,high=int(wrong and probs[first]>=CUTOFF),
        whole_high=int(wrong and path>=CUTOFF),early=int(wrong and sequence[first]==3),
        late=int(wrong and wanted[first]==3),first_bad=int(wrong and first==0))


def measure_panel(table,who,tag,cases,given,codec,mask):
    assert len(cases)==len(given)
    trials=defaultdict(list)
    def decode(seq):
        return codec.decode([q-8 for q in seq])
    for j,(ex,answers) in enumerate(zip(cases,given,strict=True)):
        target=ex["target"]
        wanted=([q+8 for q in codec.encode(target).ids]+[3]) if target else []
        if wanted:
            assert mask[wanted].all() and len(wanted)<=CAP and decode(wanted[:-1])==target
        paired=tag.startswith(("fresh_","original_"))
        foil=cases[j^1]["target"] if paired else ""
        changed=cases[j^2]["target"] if tag=="change" and ex["index"]==0 else ""
        keys=[FROZEN,*VARIANTS]
        if route(tag):
            keys.extend(k+"_"+v for k in VARIANTS for v in VIEWS[1:])
        assert set(keys)==set(answers)
        for k in keys:
            r=answers[k]
            if k.endswith("_sham"):
                assert r==answers[k.split("_")[0]]
            seq=r["ids"]
            n=OTHER if tag=="other" else CAP
            assert mask[seq].all() and len(seq)<=n and (len(seq)==n or seq[-1]==3)
            assert (k==FROZEN)==(r["opening"] is None)
            x=measure(r,answers[FROZEN],wanted,decode,target,foil,changed)
            v=dict(field=ex["field"],trial=ex["trial"],style=ex["style"],side=ex["index"],**x)
            trials[k].append(v)
            table["items"].append(dict(**who,deck=tag,variant=k,item=j,**v))
    stats={}
    for k,rows in trials.items():
        n=len(rows)
        counts={j:sum(u[j] for u in rows if u[j]>=0)
                for j in ("literal","match","soft","same","choice","foil","changed_to","stop",
                          "high","whole_high","first_bad","early","late","forbidden")}
        g=h=-1
        if tag=="change":
            g=sum(all(x["literal"] for x in rows[j:j+4]) for j in range(0,n,4))
            h=n//4
            for ix,label in enumerate(("real","real_other","imagined","imagined_other")):
                part=rows[ix::4]
                table["changes"].append(dict(**who,variant=k,role=label,n=len(part),
                      literal=sum(x["literal"] for x in part),high=sum(x["high"] for x in part),
                      other=sum(x["changed_to"] for x in part if x["changed_to"]>=0)))
        elif tag=="other":
            for w,subset in enumerate(("conversation","arithmetic","opening")):
                part=rows[w*16:w*16+16]
                table["unchanged"].append(dict(**who,variant=k,task=subset,n=len(part),
                     same=sum(x["same"] for x in part),open_gate=sum(x["choice"]==1 for x in part)))
        elif tag.startswith(("original_","fresh_","extra_")):
            h=n//2
            g=sum(all(x["literal"]==1 for x in rows[j:j+2]) for j in range(0,n,2))
        old=trials[FROZEN]
        stats[k]=dict(n=n,**counts,groups=h,complete=g,
                 repairs=sum(x["literal"]==1 and b["literal"]==0 for x,b in zip(rows,old)),
                 losses=sum(x["literal"]==0 and b["literal"]==1 for x,b in zip(rows,old)))
        table["panels"].append(dict(**who,deck=tag,variant=k,**stats[k]))
    if route(tag):
        for m in VARIANTS:
            live=trials[m]
            without=trials[m+"_erase"]
            gone=sum(x["literal"]==1 and b["literal"]==0 and z["literal"]==0
                      for x,b,z in zip(live,trials[FROZEN],without))
            stats[m]["erased_repairs"]=gone
            table["exchange"].append(dict(**who,deck=tag,variant=m,fresh=len(live),
               repairs=stats[m]["repairs"],erased_repairs=gone,switched=stats[m+"_swap"]["foil"],
               changed=sum(x["literal"]==1 and t["foil"]==1 for x,t in zip(live,trials[m+"_swap"])),
               erase_right=stats[m+"_erase"]["literal"],sham=stats[m+"_sham"]["literal"]))
    return stats


def verdict(group,mode,verified):
    yes=mode!=FROZEN
    delayed=[group["fresh_"+s+"_delay"] for s in ROLES]
    hit=[v[mode]["literal"] for v in delayed]
    own=[v[FROZEN]["literal"] for v in delayed]
    gain=[a-b for a,b in zip(hit,own)]
    unseen=[group["extra_"+s][mode]["literal"] for s in ROLES]
    drops=[x[mode]["erased_repairs"] for x in delayed] if yes else [-1]
    switch=[x[mode+"_swap"]["foil"] for x in delayed] if yes else [-1]
    changed=group["change"][mode]["complete"]
    keep=group["other"][mode]["same"]
    fresh=sum(hit)
    hurts=sum(v[mode]["high"] for v in group.values())
    worse=sum(v[mode]["whole_high"] for v in group.values())
    extra=min(unseen)>=36
    edits=changed>=36
    old=keep>=46
    deployment=bool(verified and old and min(hit)>=18 and extra and edits)
    p0=min(gain)>=8 and min(drops)>=6 and min(switch)>=12
    return dict(variant=mode,**dict(zip(ROLES,hit)),fresh=fresh,minimum_gain=min(gain),
           minimum_lost=min(drops),minimum_other=min(switch),new_name=unseen[0],
           new_job=unseen[1],new_object=unseen[2],changed=changed,preserved=keep,
           first_confident=hurts,path_confident=worse,from_restart=int(verified),
           fresh_gate=int(min(hit)>=18),new_gate=int(extra),edits_gate=int(edits),
           quiet_gate=int(old),forecast_recall=int(p0),forecast_failure=int(not extra and not edits),
           passed=int(deployment))


def compare(a,b):
    change=b["changed"]-a["changed"]
    hold=b["preserved"]-a["preserved"]
    fresh=b["fresh"]-a["fresh"]
    # Count all three fields together, and report their worst change as well.
    low=min(b[r]-a[r] for r in ROLES)
    return dict(change=change,retained=hold,new=fresh,worst=low,
                prefer=int(b["from_restart"] and change>=4 and min(hold,fresh)>=-1),
                passes=b["passed"])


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
    t["settings"].append(dict(**meta,course=signature(cfg),old=cfg["body"]["count"],
           origin=cfg["body"]["sha256"],**{k:v for k,v in cfg.items() if
           k not in ("arm","seed","body","settings","betas","origin")},
           first=cfg["origin"],beta1=cfg["betas"][0],beta2=cfg["betas"][1],**cfg["settings"]))
    if not (folder/"practice.json").exists():
        return
    p=report.read(sub/"practice.json")
    assert p["setup"]==signature(cfg) and signature(p["lock"])==SEAL
    t["practice"].append(dict(**meta,seconds=p["seconds"],**p["sense"],
             **{j:p["lock"][j] for j in ("practice","panels","lesson_messages","holdout_messages")}))
    jobs={}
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
            assert x["correct"]<=x["requested"]<=cfg["batch"]
            t["training"].append(dict(**meta,variant=mode,**{k:v for k,v in x.items() if k!="audit"}))
            if x["audit"]:
                t["gradients"].append(dict(**meta,variant=mode,step=j,**x["audit"]))
    if len(jobs)==2:
        return folder,sub,cfg,meta,jobs


def examine(t,info,exams,codec,mask):
    folder,sub,cfg,who,jobs=info
    path=folder/"check"
    d=sub/"check"
    if not (path/"result.json").exists():
        return
    item=report.read(d/"result.json")
    params=report.read(d/"settings.json")
    assert item["histories"]==sum(len(z) for z in exams.values())==672
    file,ref=parent_receipt(ROOT,who["arm"],who["seed"],cfg["body"])
    assert settings(cfg,jobs,ref)==params and signature(params)==item["setup"]
    assert digest(path/"answers.private")==item["outputs"]
    answers=read(path/"answers.private")
    assert set(answers)==set(exams)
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
    scores={k:measure_panel(t,who,k,exams[k],answers[k],codec,mask) for k in exams}
    considered={}
    for mode in (FROZEN,*VARIANTS):
        entry=verdict(scores,mode,verified)
        considered[mode]=entry
        t["decisions"].append(dict(**who,**entry))
    t["contrast"].append(dict(**who,**compare(*(considered[m] for m in VARIANTS))))


def emit():
    base=Path("v2wholeword")
    if not (ROOT/base/"visibility.json").is_file():
        return
    t=defaultdict(list)
    tests,_,lock=definitions(ROOT)
    views=report.read(base/"visibility.json")
    proof0=views["settings"]
    assert proof0["code"]==sources()["wholeword_course"] and proof0["deck"]==signature(lock)==SEAL
    assert proof0["sources"]=={k+str(i):digest(p/"stream.u16") for i,k,p in material(ROOT)}
    assert len(views["fields"])==len(tests)*6 and all(r["exact"]==0 for r in views["fields"])
    t["exposure"]=views["fields"]
    codec=alphabet(ROOT)
    mask=SheetAlphabet(ROOT/"v2books/edition1/alphabet.json").mask
    for i in (1,2,3):
        for arm in MODELS:
            info=prep(t,arm,i)
            if info:
                examine(t,info,tests,codec,mask)
    print("WHOLEWORD",len(t["fits"]),len(t["results"]),len(t["items"]))
    for group,rows in t.items():
        if not rows:
            continue
        chunk=dict(items=3200,training=3900).get(group)
        if chunk is None:
            report.output("wholeword_"+group+".csv",rows)
        else:
            for j in range(0,len(rows),chunk):
                report.output("wholeword_"+group+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])


if __name__=="__main__":
    emit()

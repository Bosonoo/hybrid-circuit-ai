"""AUTHORSHIP. Publish only numeric traces. Retain attempts and both sides of every comparison."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import authorship_play as page
import portage_play as previous
import authorship_run as writer
from giftbox_cases import PAGES
import authorship_fit as fit
import authorship_data as deck
import violin_run as exam
import autograph_play as old
from autograph_scores import verify_words
from authorship_cases import lock,COURSES,ROWS,PARENTS,STEPS
from violin_cases import signature,AXES
from tokenizers import Tokenizer
H=report.DATA


def take(p,lines=False):
    return report.read(p.relative_to(H),lines=lines)


def inputs(t,i):
    p=deck.folder(H,i)
    if not (p/"settings.json").is_file():
        return False
    cfg=take(p/"settings.json")
    assert cfg["code"]==deck.code()
    assert cfg["lock"]==lock()==fit.SEAL and cfg["seed"]==i and cfg["overlap"]==0
    assert cfg["stream"]==deck.sha(p/"stream.u16") and cfg["contrasts"]==deck.sha(p/"against.u16")
    t["data"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","row_hashes","rows","counts")},
                 **{"count_"+k:v for k,v in cfg["counts"].items()},**{"code_"+k:v for k,v in cfg["code"].items()},source=deck.sha(p/"settings.json")))
    for idx,proof in enumerate(cfg["row_hashes"]):
        t["streams"].append(dict(seed=i,position=idx,transfer=int(idx in ROWS),proof=proof))
    return True


def phases(t,a,i,k):
    p=fit.folder(H,a,i,k,"home")
    if not p.is_dir():
        return
    tag=dict(arm=a,seed=i,version=k)
    for attempt in sorted(p.iterdir()):
        if not (attempt/"settings.json").exists():
            continue
        reg=take(attempt/"settings.json")
        assert reg["arm"]==a and reg["seed"]==i and reg["version"]==k and reg["held"]==lock()
        assert reg["course"]==fit.SEAL and reg["code"]==fit.code()
        phase=reg["phase"]
        assert attempt.name==phase+str(reg["attempt"])
        what=dict(**tag,phase=phase,attempt=reg["attempt"],receipt=fit.digest(attempt/"settings.json"))
        success=attempt/"verified.json"
        stop=attempt/"stopped.json"
        if not success.exists():
            bad=take(stop) if stop.exists() else {}
            t["runs"].append(dict(**what,status="stopped" if bad else "pending",**bad))
            continue
        assert not stop.exists()
        d=take(success)
        pth=fit.folder(H,a,i,k,phase)
        assert d==take(pth/"approved.json")
        assert d["phase"]==phase and d["attempt"]==reg["attempt"]
        src,_=fit.source(H,a,i)
        _,_,c=fit.data(H,i,k)
        cfg=take(pth/"settings.json")
        assert cfg==fit.method(H,a,i,k,src,c) and fit.signature(cfg)==d["settings"]
        progress=take(pth/"steps.jsonl",True)
        q=take(pth/"proof.json")
        pre=phase=="pre"
        ck=fit.verify(cfg,progress,q,pre)
        assert fit.digest(pth/"steps.jsonl")==d["steps"] and fit.signature(q)==d["proof"]
        assert ck["sha256"]==d["checkpoint"]==fit.digest(pth/("u%06d.pt"%ck["step"]))
        if not pre:
            ref=fit.folder(H,a,i,k,"pre")
            assert q==take(ref/"proof.json") and progress[0]["model"]==take(ref/"approved.json")["flat"]
        watch=take(attempt/"samples.jsonl",True)
        assert fit.digest(attempt/"samples.jsonl")==d["samples"] and len(watch)==d["checks"]
        assert min(s["disk"] for s in watch)>=12288 and max(s["celsius"] for s in watch)<82
        t["runs"].append(dict(**what,status="verified",updates=d["step"],from_step=progress[0]["step"],
             alpha=cfg["alpha"],margin=cfg["margin"],course=cfg["dataset"],parent=src["parent"],fixed=q["frozen"],coefficients=cfg["total"],delta=cfg["added"],active=cfg["trainable"],
             parity=progress[0]["parity"],live_delta=cfg["state_added"],settings=d["settings"],
             proof=d["proof"],signals=q["n"],steps=d["steps"],checkpoint=d["checkpoint"],
             trained=progress[-1]["weights"],resume=ck["flat"],losses=signature(q["losses"]),
             actions=q["decisions"],full_state=q["model_optimizer_state"],rate=progress[-1]["rate"],
             training=progress[-1]["seconds"],peak=progress[-1]["peak"],live=progress[0]["initial_scalars"],
             checks=d["checks"],samples=d["samples"],cooling=d["cooling"],wall=d["wall"],
             hottest=max(r["celsius"] for r in watch),least_disk=min(s["disk"] for s in watch),
             goal_lr=cfg["lr"][0],trace_lr=cfg["lr"][1],warm=cfg["warm"],clip=cfg["clip"],
             beta1=cfg["betas"][0],beta2=cfg["betas"][1],decay=cfg["decay"],backend=cfg["backend"],
             batch=cfg["batch"],ticks=cfg["ticks"],salt=cfg["salt"],framework=cfg["framework"],
             **{"code_"+s:v for s,v in cfg["code"].items()}))
        for r in progress:
            if r["kind"]=="train":
                losses={}
                for n,(cost,positions) in zip(("any","linked","brief","end"),r["costs"],strict=True):
                    losses[n+"_sum"]=cost
                    losses[n+"_n"]=int(positions)
                t["steps"].append(dict(**what,step=r["step"],count=r["n"],loss=r["loss"],ordinary=r["ordinary"],comparison=r["comparison"],mean=r["grad"],
                    maximum=r["max_grad"],rate=r["rate"],seconds=r["seconds"],goal_lr=r["lr"][0],
                    trace_lr=r["lr"][1],**losses))
            if r["kind"]=="flow":
                t["flow"].append(dict(**what,step=r["step"],goal=r["gradients"][0],trace=r["gradients"][1],inward=r["inward"],outward=r["outward"]))


def verify_exam(p,cfg,t,tag,h=H):
    score=p/"world"
    if not (score/"result.json").exists():
        return None
    assert take(score/"settings.json")==cfg
    data=take(score/"result.json")
    values=exam.verify(score,exam.encoding(h),data)
    for k,v in values.items():
        t[k].extend(dict(**tag,**r) for r in v)
    again=(score/"checked.json").is_file()
    if again:
        assert take(score/"checked.json")==exam.check(score,exam.read(score/"answers.private"))
    t["results"].append(dict(**tag,grade=data["grade"],proof=exam.digest(score/"result.json"),
        seconds=data["seconds"],verified=int(again),**data["score"]))
    if (score/"control.json").exists():
        check=take(score/"control.json")
        raw=score/"control.private"
        assert check["text"]==exam.digest(raw) and check["source"]==exam.digest(score/"result.json")
        familiar,stat=page.grade_familiar(exam.read(raw))
        assert check["grade"]==signature(familiar) and stat==check["score"]
        for key,records in familiar.items():
            t["control_"+key].extend(dict(**tag,**r) for r in records)
        t["control_results"].append(dict(**tag,**stat,grade=check["grade"],source=exam.digest(score/"control.json"),
                                  seconds=check["seconds"]))
    return values if again else None


def prior_panels(h,a,i,k):
    p=previous.folder(h,a,i,k) if k=="ordinary" else old.folder(h,a,i,k)
    if not (p/"restart.json").is_file():
        return
    cfg=take(p/"settings.json")
    assert take(p/"result.json")==old.finalize(p,cfg)
    assert take(p/"restart.json")["result"]==exam.digest(p/"result.json")
    return {v:old.paper(p,v,cfg)[1]["data"] for v in old.PANELS+old.OLD}


def earlier(t,h,a,i,new,tag):
    worst=0.
    for k in ("independent","fade","ordinary"):
        old_tests=prior_panels(h,a,i,k)
        if not old_tests:
            return
        for panel,before in old_tests.items():
            after=new[panel]
            n=before["totals"]["n"]
            assert after["totals"]["n"]==n
            cols=["valid","immediate","later","keep","edit","item","job","success"] if panel in old.PANELS else [
                  name for name in before["totals"] if name!="n"]
            if panel in old.PANELS and panel!="assigned":
                cols.append("line")
            for col in cols:
                x=before["totals"][col]
                y=after["totals"][col]
                paired=list(zip(before["trials"],after["trials"],strict=True))
                assert n==len(paired) and all(l["j"]==r["j"] for l,r in paired)
                fixed=sum((1-l[col])*r[col] for l,r in paired)
                lost=sum(l[col]*(1-r[col]) for l,r in paired)
                assert x+fixed-lost==y
                decline=100*(x-y)/n
                t["retention"].append(dict(**tag,baseline=k,panel=panel,metric=col,n=n,before=x,
                                      after=y,repairs=fixed,lost=lost,pp=decline))
                if k=="ordinary":
                    worst=max(worst,decline)
    return worst


def observe(t,h,a,i,k,codec):
    p=page.folder(h,a,i,k)
    if not (p/"settings.json").is_file():
        return None
    tag=dict(actor=a,seed=i,course=k)
    cfg=take(p/"settings.json")
    assert cfg["arm"]==a and cfg["seed"]==i and cfg["version"]==k
    assert cfg["loaded"]==take(fit.folder(h,a,i,k)/"approved.json")["flat"]
    assert cfg["seal"]==old.lock() and cfg["snapshot"]==lock() and cfg["clock"]==exam.SEAL
    assert cfg["signature"]==fit.signature(fit.code())
    assert all(exam.digest(Path(__file__).with_name(n+".py"))==v for n,v in cfg["audit"].items())
    t["execution"].append(dict(**tag,settings=exam.digest(p/"settings.json"),loaded=cfg["loaded"],
              parent=cfg["parent"],seal=cfg["snapshot"],clock=cfg["clock"],letters=cfg["alphabet"],
              **{"code_"+x:y for x,y in cfg["audit"].items()}))
    scores=verify_exam(p,cfg,t,tag)
    papers={}
    for v in old.PANELS+old.OLD:
        if not (p/(v+".json")).exists():
            continue
        text,meta=old.paper(p,v,cfg)
        assert meta==take(p/(v+".json"))
        if v in old.PANELS:
            verify_words(codec,text,v)
        papers[v]=meta["data"]
        t["old"].append(dict(**tag,test=v,seconds=meta["seconds"],checksum=meta["proof"],**meta["data"]["totals"]))
        t["old_trials"].extend(dict(**tag,test=v,**z) for z in papers[v]["trials"])
    if not (p/"restart.json").exists():
        return scores
    assert take(p/"result.json")==old.finalize(p,cfg)
    assert take(p/"restart.json")["result"]==exam.digest(p/"result.json")
    worst=earlier(t,h,a,i,papers,tag)
    if worst is not None and scores:
        full=take(p/"world"/"result.json")["score"]["passed"]
        old_ok=all(papers[v]["totals"]["passed"] for v in ("word","begin","assigned"))
        t["gate"].append(dict(**tag,events=full,earlier=worst,known=int(old_ok),
                      older_pass=int(full and worst<=2 and old_ok)))
    return scores



def choices(t,h,a,i,k):
    p=writer.folder(h,a,i,k)
    if not (p/"settings.json").exists():
        return {}
    cfg=take(p/"settings.json")
    run=fit.folder(h,a,i,k)
    info=take(run/"approved.json")
    train=take(run/"settings.json")
    assert cfg==writer.settings(a,i,k,dict(sha256=info["flat"],checkpoint=info["checkpoint"],
              count=train["total"],origin=train["parent"],fit=info["settings"],alphabet=train["alphabet"]))
    t["writers"].append(dict(**{key:v for key,v in cfg.items() if key not in ("code","variants")},
            traces=signature(cfg["variants"]),settings=fit.digest(p/"settings.json"),
            **{"code_"+key:v for key,v in cfg["code"].items()}))
    results={}
    for label in writer.LABELS:
        if not (p/(label+".json")).exists():
            continue
        doc,rows,proof=writer.verified(p,label,take)
        tag=dict(actor=a,seed=i,condition=k,mode=label)
        for name,batch in rows.items():
            t["case_"+name].extend(dict(**tag,**z) for z in batch)
        check=p/(label+"_restart.json")
        confirmed=check.exists()
        if confirmed:
            q=take(check)
            assert q==writer.receipt(p,label,doc) and q["answers"]==1728
            results[label]=proof["result"]
        t["decisions"].append(dict(**tag,**proof["result"],seconds=proof["seconds"],
                 grade=proof["data"],text=proof["transcript"],checkpoint=signature(proof["checkpoints"]),
                 evidence=fit.digest(p/(label+".json")),verified=int(confirmed),
                 proof=fit.digest(check) if confirmed else "pending"))
    return results


def contrast(t,h,a,i,experiments,out):
    owner=out["owner"]
    own=out["writer"]
    if not all(p in owner and p in own for p in PAGES):
        return
    x,y=owner["free"],own["free"]
    test=own["given"]
    assert test["eligible"]==576
    delta=(y["raw"]-x["raw"])*100/576
    gained=(y["initial"]-x["initial"])*100/192
    loss=(test["raw"]-test["erased"])*100/576
    # Destination with the acknowledgement requirement removed.
    def locations(condition):
        return sum(r["raw"] for r in t["case_forms"] if r["actor"]==a and r["seed"]==i
            and r["condition"]==condition and r["mode"]=="free" and r["q"]==2)
    destination=locations("writer")-locations("owner")
    narrow=int(min(delta,gained,loss)>=10 and destination>=0 and test["redirected"]>=144)
    t["matched"].append(dict(actor=a,seed=i,raw_gain=delta,initial_gain=gained,
         destination_gain=destination,erasure_loss=loss,redirected=test["redirected"],
         old_path=owner["given"]["redirected"],passed=narrow))
    p=previous.folder(h,a,i,"ordinary")/"world"
    if (p/"checked.json").is_file() and all(experiments.values()):
        before=take(p/"result.json")
        assert take(p/"checked.json")==exam.check(p,exam.read(p/"answers.private"))
        original=exam.verify(p,exam.encoding(h),before)["items"]
        for k in COURSES:
            after=experiments[k]["items"]
            assert len(after)==len(original)==2048
            declines=[]
            for d in exam.TELLINGS:
                for w in exam.WORDINGS:
                    def pick(data):
                        return [r for r in data if (r["telling"],r["wording"])==(d,w)]
                    olditems,newitems=pick(original),pick(after)
                    assert len(olditems)==len(newitems)==512
                    repair=spoil=0
                    for l,r in zip(olditems,newitems,strict=True):
                        assert (l["j"],l["question"],l["address"])==(r["j"],r["question"],r["address"])
                        repair+=int(r["correct"] and not l["correct"])
                        spoil+=int(l["correct"] and not r["correct"])
                    impact=100*(spoil-repair)/512
                    declines.append(impact)
                    t["comparisons"].append(dict(actor=a,seed=i,course=k,telling=d,wording=w,n=512,
                                        repairs=repair,spoiled=spoil,decline=impact))
            prior=[v for v in t["gate"] if (v["actor"],v["seed"],v["course"])==(a,i,k)]
            if prior:
                assert len(prior)==1
                worst=max(prior[0]["earlier"],*declines)
                t["qualified"].append(dict(actor=a,seed=i,course=k,passed=out[k]["free"]["passed"],
                    older_loss=worst,accepted=int(out[k]["free"]["passed"] and worst<=2)))


def emit():
    t=defaultdict(list)
    codec=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        if not inputs(t,i):
            continue
        for a in PARENTS:
            results={}
            out={}
            for k in COURSES:
                phases(t,a,i,k)
                results[k]=observe(t,H,a,i,k,codec)
                out[k]=choices(t,H,a,i,k)
            contrast(t,H,a,i,results,out)
    for name,batch in t.items():
        for j in range(0,len(batch),940):
            report.output("authorship_"+name+"_%02d.csv"%(1+j//940),batch[j:j+940])
    print("AUTHORSHIP",len(t["data"]),len(t["runs"]),len(t["results"]),len(t["decisions"]),
          len(t["matched"]),len(t["qualified"]))


if __name__=="__main__":
    emit()

"""CUEBOOKR. Numeric proof of each comparison, with all matched losses."""
from collections import defaultdict
import math
from hashlib import sha256
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cuebook_scores import (get,report,base,w,grade,r,c,Tokenizer,H,u,ACTORS,
                            LARGE,story_summary,COMPARE,gates)
from dramaturgy_scores import grade_action
from verbclock import features
from cuebookr_fit import ARMS
import cuebookr_read as reader

EXTRA=("mentioned","known","right","other","unknown","any_stem","late","observed",
       "applied","checked","phrase","consequence","good","rigorous","opposite")
TESTS=(*COMPARE,"any_stem","good","rigorous","applied","checked","phrase","consequence","opposite")


def extend(dest,key,tok,groups,traces):
    batch=dest["items"][-192:]
    for row in batch:
        form,k,j=row["form"],row["change"],row["j"]
        idx=form,k,j//12
        q=groups[idx]["story"]
        pieces=q["ids"][j%12]
        ids=pieces[:pieces.index(3)]if 3 in pieces else pieces
        assert all(8<=v<4096 for v in ids)
        clean=[v-8 for v in ids]
        text=tok.decode(clean)
        story=dict(ids=ids,text=text,reason="end" if len(ids)<192 else "limit",blocked=q["bad"][j%12])
        ref=c.trial(form,j,*c.DIRECTIONS[k])
        twin=c.trial(form,j,*c.DIRECTIONS[k^1])
        level=traces[idx]["story"]["gates"][j%12]
        select=lambda q:c.DEVICES[q["d"]][0]
        detail=features(tok,clean,level,select(ref))
        other=features(tok,clean,None,select(twin))
        action=grade_action(ref,story)
        assert action["facts"]==row["triple"] and action["consistent"]==row["strict"]
        extra=dict(**key,form=form,j=j,change=k,**detail)
        for name in ("applied","checked","phrase","consequence"):
            extra[name]=action[name]
        extra.update(good=row["triple"]*detail["any_stem"],rigorous=row["strict"]*detail["any_stem"],
                     opposite=other["any_stem"]*grade_action(twin,story)["facts"])
        row.update({k:extra[k]for k in EXTRA})
        dest["acts"].append(extra)
    for panel in dest["panels"][-2:]:
        rows=[z for z in dest["acts"][-192:]if z["form"]==panel["form"]]
        assert len(rows)==96
        for name in EXTRA:
            assert name not in panel
            panel[name]=sum(z[name]for z in rows)
        panel["all_good"]=sum(all(z["good"]for z in rows if z["j"]==j)for j in range(24))
        panel["all_rigorous"]=sum(all(z["rigorous"]for z in rows if z["j"]==j)for j in range(24))


def judge(dest,key,verified):
    old=dest["old"][-384:]
    z={(y["arm"],y["task"],y["j"]):y["exact"] for y in old}
    broken=sum(z["base","stop",j]>z["linked","stop",j] for j in range(24))
    data={(t["arm"],t["form"],t["j"],t["change"]):{**t,**a}
          for t,a in zip(dest["items"][-768:],dest["acts"][-768:],strict=True)}
    assert len(data)==768
    for form in c.FORMS:
        views={v["arm"]:v for v in dest["panels"][-8:]if v["form"]==form}
        a,b=views["linked"],views["base"]
        gain=a["good"]-max(b["good"],views["permuted"]["good"])
        effect=a["good"]-views["exchange"]["good"]
        drop=max(b["old_"+task]-a["old_"+task] for task in c.TYPES[4:])
        copy=(a["same_sentences"]/max(1,a["lines"])-b["same_sentences"]/max(1,b["lines"]))
        ok=int(verified and gain>=15 and effect>=10 and a["rigorous"]>=10 and a["structure"]>=b["structure"]-5
               and a["answers"]>=b["answers"]-3 and drop<=1 and broken==0 and a["delayed"]>=b["delayed"]-3
               and copy<=.1+1.e-12)
        dest["decision"].append(dict(**key,form=form,good=a["good"],sound=a["rigorous"],baseline=b["good"],
            permuted=views["permuted"]["good"],exchange=views["exchange"]["good"],gain=gain,effect=effect,
            loss=b["structure"]-a["structure"],answers_lost=b["answers"]-a["answers"],old_loss=drop,
            new_speech=broken,names_lost=b["delayed"]-a["delayed"],copy_gain=copy,verified=int(verified),passes=ok))
        for arm in ("base","permuted","exchange"):
            pairs=[(data[arm,form,j,d],data["linked",form,j,d]) for j in range(24)for d in range(4)]
            same=sum(t["story_hash"]==y["story_hash"]for t,y in pairs)
            for col in TESTS:
                fixes=sum(t[col]<y[col] for t,y in pairs)
                spoils=sum(t[col]>y[col] for t,y in pairs)
                assert fixes-spoils==a[col]-views[arm][col]
                dest["changes"].append(dict(**key,form=form,against=arm,measure=col,old=views[arm][col],
                    revised=a[col],fixed=fixes,spoiled=spoils,identical_stories=same))


def study(dest,actor,i,ref,tok,queries):
    key=dict(author=actor,seed=i)
    parent=H/("v2cuebook"+actor+str(i))
    if actor==LARGE:parent=parent/"cuebook"
    p=H/("v2cuebookr"+actor+str(i))
    if not(p/"training.json").exists():return
    settings=get(p/"settings.json")
    trained=get(p/"training.json")
    parent_fit=get(parent/"training.json")
    original=get(parent/"exam.json")["proof"]
    assert get(parent/"replay.json")["proof"]==original
    assert settings["seed"]==i and settings["arms"]==list(ARMS)and settings["rank"]==192
    assert trained["settings"]==w.digest(p/"settings.json")
    before=reader.provenance(parent)
    emitted=settings["prior"]
    # Worker-specific elapsed times may differ. Verify actual parent values.
    assert emitted["timing"]==before["timing"] and emitted["modules"]==before["modules"]
    if actor!=LARGE:
        assert emitted==before
    assert original["start"]==settings["author"]
    assert settings["reader"]==sha256((parent/"reader.f32").read_bytes()+(parent/"learned.f32").read_bytes()).hexdigest()
    assert w.digest(parent/"mixture.f32")==parent_fit["mixture"]
    assert parent_fit["records"]["learned"]["values"]==before["timing"]
    cols=settings["active"]
    assert cols==sorted(set(cols)) and cols[0]==3 and min(cols[1:])>=8 and max(cols)<4096
    assert settings["parameters"]==192*(2*len(cols)+395)
    audit=trained["audit"]
    assert audit["episodes"]==1152 and audit["error"]<=.00002
    fit=dict(**key,writer=settings["author"],reader=settings["reader"],source=trained["settings"],
        support=len(cols),vocabulary=w.stamp(cols),parameters=settings["parameters"],episodes=audit["episodes"],
        positions=audit["positions"],paired=audit["paired"],loss_gap=audit["error"],data=w.stamp(audit["values"]),
        training=w.digest(p/"training.json"),seconds=trained["wall"],extract=trained["extract"],
        exam="",wall=0,again=0,replay="",matches=0,ticks=0,reference="",device="",state=0)
    dest["fit"].append(fit)
    fits=trained["records"]
    for a in ("linked","permuted"):
        data=fits[a]
        assert data["first"]==fits["linked"]["first"]and data["last"]==w.digest(p/(a+".f32"))
        assert len(data["steps"])==12*math.ceil(audit["positions"]/256) and len(data["plans"])==12
        for j,(order,routing,correct)in enumerate(data["plans"]):
            assert order==fits["linked"]["plans"][j][0]
            dest["plans"].append(dict(**key,arm=a,epoch=j+1,order=order,assignment=routing,unchanged=correct,
                                start=data["first"],final=data["last"],seconds=data["seconds"]))
        for j,(n,loss,grad,da,db,dw)in enumerate(data["steps"]):
            dest["steps"].append(dict(**key,arm=a,step=j+1,n=n,loss=loss,grad=grad,activity=da,evidence=db,output=dw))
    if not(p/"exam.json").exists():return
    doc=get(p/"exam.json")
    proof=doc["proof"]
    assert proof["learnt"]==fit["training"]and proof["teacher"]==fit["writer"] and proof["deck"]==w.stamp(queries)
    fit.update(exam=w.digest(p/"exam.json"),wall=doc["wall"],state=proof["width"],
               device=proof["device"],ticks=sum(proof["ticks"].values()),reference=w.digest(parent/"exam.json"))
    if(p/"replay.json").exists():
        replay=get(p/"replay.json")
        assert replay["proof"]==proof
        fit.update(replay=w.digest(p/"replay.json"),again=replay["wall"])
    for arm in ARMS:
        groups={}
        traces={}
        for idx in r.EXAM:
            k=r.part(idx)
            path=p/(arm+"_"+k)
            assert w.digest(path)==proof["results"][arm][k]
            case=get(path)
            groups[idx]=case["output"]
            traces[idx]=case["trace"]
            if arm=="base":
                earlier=parent/("learned_"+k)
                assert w.digest(earlier)==original["results"]["learned"][k]
                previous=get(earlier)
                same=case==previous
                fit["matches"]+=int(same)
                dest["baseline"].append(dict(**key,form=idx[0],change=idx[1],group=idx[2],same=int(same),
                      early=w.digest(earlier),now=w.digest(path),output=int(case["output"]==previous["output"]),
                      trace=int(case["trace"]==previous["trace"])))
                if actor!=LARGE:assert same
            gates(dest,dict(**key,arm=arm),idx,case)
        branch=dict(**key,arm=arm)
        story_summary(dest,branch,ref,tok,queries["legal"],groups)
        extend(dest,branch,tok,groups,traces)
    judge(dest,key,bool(fit["replay"])and fit["matches"]==len(r.EXAM))


def emit():
    dest=defaultdict(list)
    file=H/"v2books/edition1/alphabet.json"
    assert w.digest(file)==w.ALPHABET
    tok=Tokenizer.from_file(str(file))
    for i in (1,2,3):
        ref=grade.corpus(i)
        queries=u.b.pack.prompts(H,i)
        for actor in ACTORS:study(dest,actor,i,ref,tok,queries)
    base.write_all("cuebookr",dest)


if __name__=="__main__":emit()

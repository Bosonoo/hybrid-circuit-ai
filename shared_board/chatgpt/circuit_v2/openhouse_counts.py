"""OPENHOUSE. Recompute whole histories, actual quiet and the earlier desk from numeric receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_counts as chat
import intermission_counts as prior
import openhouse_fresh as fresh
from teatime_counts import pin,rows,buckets,ROLES
from proscenium_counts import BITS

STUDY="openhouse"
RAW=("models","steps","visits","lines","original","speech")
ARMS=("parent","pupil")
PANELS=("fresh","earlier")


def judge(base,current):
    x,y=map(chat.combine,(base,current))
    parts=chat.contrast(base,current)
    same=lambda k:sum(k(v,w) for v,w in zip(base,current,strict=True)if chat.distinct(v["j"],v["k"]))
    assert same(lambda v,w:v["drive"]==w["drive"])==72
    extra=same(lambda v,w:max(0,w["bad"]-v["bad"]))
    lost=same(lambda v,w:int(v["ended"] and not w["ended"]))
    quiet=parts["quiet"]["spoiled"]
    net=y["both"]-x["both"]
    assert net==parts["active"]["repaired"]-parts["active"]["spoiled"]
    improving=net>=8 and parts["active"]["spoiled"]<=3 and y["reason"]>x["reason"]and y["later"]>x["later"]
    preserved=y["complete"]>=x["complete"]and not(quiet or extra or lost)
    return dict(net=net,gain=parts["active"]["repaired"],loss=parts["active"]["spoiled"],
                reason=y["reason"]-x["reason"],later=y["later"]-x["later"],
                speech=quiet,invalid=extra,capped=lost,progress=int(improving and preserved)),parts


def history(i,p,a,group,receipts,tags):
    q=fresh.deck()if p=="fresh"else fresh.tea()
    assert len(receipts)==16 and len(group)==96
    for j,(rec,asks)in enumerate(zip(receipts,q,strict=True)):
        turn=group[6*j:6*j+6]
        assert rec["j"]==j and pin(turn)==rec["logs"]and rec["exam"]==rec["repeat"]
        assert 0<rec["ms"]<3600000 and 0<rec["again"]<3600000 and len(rec["saved"])==64
        assert rec["whole"]==int(all(z["ok"]for z in turn))
        for k,(z,ask)in enumerate(zip(turn,asks,strict=True)):
            assert (z["j"],z["k"],z["role"],z["cue"])==(j,k,ROLES[k],pin(ask))
            assert z["ok"]==chat.outcome(z)
            assert z["before"]==("none"if not k else turn[k-1]["state"])
            if j%2 and k<3:assert dict(z,j=j-1)==group[6*(j-1)+k]
            if z["rank"]:
                val=str(z["natural"])+str(z["useful"])
                assert tags.setdefault(z["card"],val)==val
    result=chat.combine(group)
    if a=="parent"and p=="earlier":
        old,=[r for r in rows("scores","teatime")if r["seed"]==i and r["arm"]=="direct"]
        assert all(old[k]==result[k]for k in result)
    return result


def previous(i,a,vis,words,known):
    ids=prior.optical()
    assert [r["n"]for r in vis]==ids
    originals={v["n"]:v for v in rows("outcomes","intermission")if v["seed"]==i and v["arm"]=="coupled"}
    answer=[]
    for v in vis:
        n=v["n"]
        assert v["digest"]==v["repeat"] and len(v["state"])==64
        w=prior.event(dict(seed=i,arm=a),prior.deck(i)[n],v,words[i,a,n])
        if a=="parent":
            assert all(w[k]==originals[n][k]for k in w if k!="arm")
        if v["signature"]!="none":
            s="".join(str(v[k])for k in BITS)
            assert known.setdefault(v["signature"],s)==s
        answer.append(w)
    return answer


def total(models,steps,visits,lines,original,speech):
    fits=[m["seed"]for m in models]
    assert fits==sorted(set(fits)) and fits
    assert len(steps)==len(fits)*640 and len(visits)==len(fits)*64 and len(lines)==len(visits)*6
    assert len(original)==24*len(fits)
    groups=buckets(lines,"seed","panel","arm")
    notes=buckets(visits,"seed","panel","arm")
    sets=buckets(original,"seed","arm")
    word=buckets(speech,"seed","arm","n")
    scores=[]; contrasts=[]; checks=[]; events=[]; retain=[]; passes=[]
    for m in models:
        i=m["seed"]
        assert m["parent"]!=m["pupil"] and m["replay"]==10 and m["fresh"]==fresh.audit()
        for kind,data in zip(RAW[1:],(steps,visits,lines,original,speech),strict=True):
            assert m[kind]==pin([v for v in data if v["seed"]==i])
        tape=[r for r in steps if r["seed"]==i]
        assert [r["j"]for r in tape]==list(range(1,641))
        assert all(r["first"]>=0 and r["written"]<=r["chat"]<=r["pieces"]and
                   r["correct"]<=r["pieces"] and r["raw"]<=r["pieces"]for r in tape)
        assert m["warm"]<86 and m["peak"]<6.5*2**30 and m["total"]==52775357
        vocab={}
        marks={}
        progress=ready=1
        for p in PANELS:
            for a in ARMS:
                y=history(i,p,a,groups[i,p,a],notes[i,p,a],vocab)
                scores.append(dict(seed=i,panel=p,arm=a,**y))
                if a=="pupil":ready*=y["minimum"]
            r,detail=judge(*(groups[i,p,a]for a in ARMS))
            progress*=r["progress"]
            checks.append(dict(seed=i,panel=p,**r))
            contrasts.extend(dict(seed=i,panel=p,role=k,**v)for k,v in detail.items())
        desk={}
        for a in ARMS:
            events.extend(previous(i,a,sets[i,a],word,marks))
            desk[a]={r["n"]:r for r in events if r["seed"]==i and r["arm"]==a}
            assert len(desk[a])==12
            retain.append(dict(seed=i,arm=a,**{k:sum(r[k]for r in desk[a].values())
                for k in ("route","narrative","late","quiet","unsafe","complete","limits","invalid")}))
        comp=prior.comparison(desk["parent"],desk["pupil"],prior.optical())
        exposed=0
        for j in prior.optical():
            for x,y in zip(word[i,"parent",j],word[i,"pupil",j],strict=True):
                assert x["role"]==y["role"] and x["selected"]==y["selected"]
                exposed+=int(x["role"]in prior.NO and x["quiet"]and not y["quiet"])
        safe=int(not exposed and comp["complete_loss"]<=1 and all(comp[k+"_net"]>=0 for k in prior.DUTIES))
        assert m["rated"]==pin(sorted(vocab.items())) and m["review"]==pin(sorted(marks.items()))
        passes.append(dict(seed=i,**comp,new_unsafe=exposed,retain=safe,learn=progress,screen=ready,
                           advance=ready*progress*safe))
    return dict(scores=scores,changes=checks,contrasts=contrasts,events=events,retention=retain,decision=passes)


def verify():
    totals=total(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in totals.items():assert v==list(rows(k,STUDY)),k
    for k in ("scores","changes","retention","decision"):
        for r in totals[k]:print("OPENHOUSE",k,*r.values())


if __name__=="__main__":verify()

"""SUBTEXT. Rebuild selection, loss and earlier behaviour from public decisions and hashes."""
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as route
import subtext_cases as fresh
from subtext_cases import TRAIN
from chorus_counts import fc,deck,rows,pin,STYLES
from pitlight_counts import route_id,contrast,PANEL

ALL=("equal",*TRAIN)
MODES=("direct","original","control",*TRAIN)
RAW=(*route.RAW,"readers","quotes","extra")
TESTS=(("many","indirect"),("narrow","many"),*(("equal",a)for a in TRAIN))


def same_source(t):
    wanted={r["seed"] for r in t["runs"]}
    # These two frames contain digests of ALL outputs together. The per-reader
    # content must still match the earlier Equal report.
    for k,label,skip in (("items","mode",()),("queries","mode",()),("turns","mode",("activity",)),
                         ("opposed","mode",("choices",)),("commands","arm",()),("quotes","arm",())):
        original=[v for v in rows(k,"duologue")if v["seed"]in wanted and v[label]=="equal"]
        current=[v for v in t[k]if v[label]==("equal"if k=="quotes"else"control")]
        assert original
        for a,b in zip(current,original,strict=True):
            assert a.keys()==b.keys()
            assert all(a[n]==b[n]for n in a if n not in (*skip,label)),k
    parent={v["seed"]:v for v in rows("fits","duologue")if v["arm"]=="equal"}
    for u in t["fits"]:
        before=parent[u["seed"]]
        assert before["file"]==u["ordinary"]
        assert all(before[k]==u[k]for k in ("initial","order","practice","paths","reviews","material","base"))
        assert before["pieces"]==u["parent_words"]
    for u in t["steps"]:
        assert u["voice"]>0 and u["terms"]>=u["voice"]
        ordinary=u["objective"]+u["sweep"]+u["command2"]+.05*u["align"]
        assert abs(3*u["total"]-ordinary)<6


def outcomes(i,items):
    trial={}
    for p,study in zip(PANEL,(deck.prior,deck),strict=True):
        for a in ALL:
            source=[dict(v,panel="confirm")if v["panel"]==p else v for v in items
                    if v["panel"]in ("old","transfer","fresh",p)and v["arm"]==a]
            with patch.object(fc,"deck",study):
                trial[p,a]=fc.readout(source)
    return trial


def third(items):
    assert len(items)==len(fresh.KEYS)==24
    assert tuple(fresh.design())==fc.EVAL
    by=defaultdict(dict)
    wait=set();valid=set()
    for j,(f,sep,k)in enumerate(fresh.KEYS):
        row=items[j]
        assert (row["panel"],row["index"],row["text"])==("third",j,pin(fresh.held(f,sep,k)))
        y=fc.unpack(row)
        for r,(q,m,p)in enumerate(fc.EVAL):
            label=fresh.FAMILIES[m]
            target=by[f,q,label]
            for n in range(4):
                v=y[n][r]
                target[sep,k,p,n]=v
                if n%2:
                    if v[0]!=1:wait.add((label,j,r,n))
                elif v[0]==0:valid.add((label,j,r,n))
    done=set()
    records=[]
    for (f,q,label),bundle in by.items():
        vals=fc.scene(bundle)
        if vals["complete"]:done.add((label,f,q))
        records.append(dict(frame=f,opening=q,family=label,**vals))
    assert len(records)==72
    assert len(valid)+sum(z["go_missed"]for z in records)==1152
    assert len(wait)==sum(z["quiet_failed"]for z in records)
    return done,wait,valid,records


def of(s,t):return {q for q in s if q[0]==t or t=="all"}


def accept(done,wait,valid):
    low=min(len(of(done,s))for s in fresh.FAMILIES)
    return int(len(done)>=65 and low>=20 and len(valid)*100>=95*1152 and not wait)


def change(before,after):
    a,b,c=before[:3]
    u,v,w=after[:3]
    good=of(u,"indirect");ref=of(a,"indirect")
    old=of(b,"indirect");new=of(v,"indirect")
    first=of(c,"indirect");last=of(w,"indirect")
    pos=len(of(u,"positive"))-len(of(a,"positive"))
    passed=int(len(good)-len(ref)>=6 and len(u)-len(a)>=8 and len(old)-len(new)>=4
          and len(new)*4<=len(old)*3 and not first-last and pos>=0)
    return dict(before=len(a),after=len(u),repaired=len(u-a),spoiled=len(a-u),
           kept=len(good&ref),gain=len(good-ref),loss=len(ref-good),positive=pos,
           quiet=len(old),wrong=len(new),removed=len(old-new),added=len(new-old),
           heard=len(last-first),missed=len(first-last),all_new=len(v-b),all_fixed=len(b-v),better=passed)


def total(table):
    same_source(table)
    with patch.multiple(route,ARMS=TRAIN,MODES=MODES,STEPS=4096):
        path=route.total({k:table[k]for k in route.RAW})
    out=defaultdict(list,path)
    assert [r["seed"]for r in table["runs"]]==[r["seed"]for r in table["readers"]]
    info=fresh.audit()
    for z in table["readers"]:
        i=z["seed"]
        earlier=[r for r in table["quotes"]if r["seed"]==i]
        added=[r for r in table["extra"]if r["seed"]==i]
        assert len(earlier)==171*len(ALL)and pin(earlier)==z["quotes"]
        assert len(added)==24*len(ALL)and pin(added)==z["extra"]and z["test"]==info["test"]
        for fit in table["fits"]:
            if fit["seed"]!=i:continue
            entry,=[r for r in info["lessons"]if r[:2]==[i,fit["arm"]]]
            assert entry[2:4]==[fit["commands"],fit["revised_words"]]
            assert fit["pieces"]-fit["parent_words"]==8*(fit["revised_words"]-fit["previous_words"])
        checks=outcomes(i,earlier)
        test={};prior={}
        for a in ALL:
            for p,study in zip(PANEL,(deck.prior,deck),strict=True):
                old,groups,wrong,rates,detail,_=checks[p,a]
                novel=sum(q[-1]=="new"for q in groups)
                worst=min(sum(t[0]==m for t in groups)for m in study.FRAMES)
                original=min(sum(t[0]==m for t in old)for m in STYLES)
                prior[p,a]=int(len(groups)>=108 and novel>=36 and worst>=9 and min(rates)>=912 and
                               not wrong and len(old)>=66 and original>=20)
                out["audition"].append(dict(seed=i,arm=a,panel=p,old=len(old),novel=novel,worst=worst,
                       groups=len(groups),quiet=sum(t[0]=="confirm"for t in wrong),
                       period=rates[0],comma=rates[1],passed=prior[p,a]))
            test[a]=third([r for r in added if r["arm"]==a])
            done,wait,valid,detail=test[a]
            for scene in detail:out["cases"].append(dict(seed=i,arm=a,**scene))
            for name in (*fresh.FAMILIES,"all"):
                fields=of(done,name)
                t=[r for r in detail if r["family"]==name or name=="all"]
                out["families"].append(dict(seed=i,arm=a,category=name,n=len(t),groups=len(fields),
                    quiet=len(of(wait,name)),valid=len(of(valid,name)),other=sum(x["other"]for x in t),
                    ranked=sum(x["role_ranked"]for x in t),opposite=sum(x["role_pairs"]for x in t)))
        for b,a in TESTS:
            tag=dict(seed=i,base=b,arm=a)
            result=change(test[b],test[a])
            out["effects"].append(dict(**tag,**result))
            kept=True
            for p in PANEL:
                gap=contrast(checks[p,b],checks[p,a])
                out["changes"].append(dict(**tag,panel=p,**gap))
                kept=kept and gap["gain"]>=0 and gap["new"]>=0
            score=next(q for q in path["gates"]if q["seed"]==i and q["mode"]==route_id(a))
            harms=next(q for q in path["harm"]if (q["seed"],q["mode"],q["ref"])==(i,route_id(a),route_id(b)))
            voices=int(all(prior[p,a]for p in PANEL))
            paths=int(score["absolute"]and score["retained"]and not score["unsafe"]and score["held"]>=66
                      and score["worst"]>=20 and score["reply"]>=23)
            relative=int(result["better"]and kept and not harms["unsafe_gain"]and harms["mixed_lost"]<=2)
            absolute=accept(*test[a][:3])
            out["verdict"].append(dict(**tag,primary=int((b,a)==TESTS[0]),new=absolute,
                  early=voices,route=paths,mixed=score["mixing"],lost=harms["mixed_lost"],gained=harms["mixed_gain"],
                  danger=score["unsafe"],introduced=harms["unsafe_gain"],removed=harms["unsafe_lost"],
                  retained=int(kept),useful=relative,passed=relative*absolute*voices*paths))
    return out


def verify():
    t={k:list(rows(k,"subtext"))for k in RAW}
    for k,v in total(t).items():assert v==list(rows(k,"subtext")),k
    for v in rows("verdict","subtext"):print("SUBTEXT",*v.values())


if __name__=="__main__":verify()

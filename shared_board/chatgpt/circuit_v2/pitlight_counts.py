"""PITLIGHT. Retain each dialogue, safety and routing contrast and its matched harms."""
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as route
from chorus_counts import fc,deck,rows,pin,STYLES

TRAIN=("split","practice","together")
ALL=("equal","fixed","constant",*TRAIN)
MODES=("direct","original","control",*ALL[1:])
RAW=(*route.RAW,"readers","quotes")
TESTS=(("equal","split"),("equal","practice"),("practice","together"),("split","together"))
REFS=(("equal","fixed"),("equal","constant"))
PANEL=("confirm","new")


def route_id(a):return "control"if a=="equal"else a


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
        assert all(before[k]==u[k]for k in ("initial","order","pieces","practice","paths","reviews","material","base"))
    for u in t["steps"]:
        assert u["voice"]>0 and u["terms"]>=u["voice"] and u["permission"]>=0
        ordinary=u["objective"]+u["sweep"]+u["command2"]+.05*u["align"]
        assert abs(3*u["total"]-ordinary)<6
        extra=u["permission"]*.25 if u["arm"]in ("practice","together")else 0
        assert abs(u["combined"]-u["total"]-extra)<4


def outcomes(i,items):
    trial={}
    for p,study in zip(PANEL,(deck.prior,deck),strict=True):
        for a in ALL:
            source=[dict(v,panel="confirm")if v["panel"]==p else v for v in items
                    if v["panel"]in ("old","transfer","fresh",p)and v["arm"]==a]
            with patch.object(fc,"deck",study):
                trial[p,a]=fc.readout(source)
    return trial


def contrast(x,y):
    old,first,q,r,*_=x
    now,last,w,t,*_=y
    f={u for u in q if u[0]=="confirm"}
    g={u for u in w if u[0]=="confirm"}
    rare=lambda v:sum(a[2]=="new"for a in v)
    lost=len(old-now)
    gain=len(last)-len(first)
    # Two punctuation sets of 960 valid openings each.
    enough=int(len(f)-len(g)>=4 and 4*len(g)<=3*len(f)and rare(last)>=rare(first)
               and lost<=2 and min(t)>=912)
    return dict(before=len(first),after=len(last),gain=gain,repairs=len(last-first),spoils=len(first-last),
                new=rare(last)-rare(first),lost_old=lost,quiet_before=len(f),quiet_after=len(g),
                introduced=len(g-f),removed=len(f-g),lost_go=sum(r)-sum(t),period=t[0],comma=t[1],enough=enough)


def assess(i,values):
    out=defaultdict(list)
    observed={};absolute={}
    for a in ALL:
        quiet=set()
        for p,study in zip(PANEL,(deck.prior,deck),strict=True):
            old,groups,wrong,rates,detail,_=values[p,a]
            if p=="new":
                earlier=values["confirm",a]
                assert earlier[0]==old
                assert {u for u in wrong if u[0]!="confirm"}=={u for u in earlier[2] if u[0]!="confirm"}
            quiet.update((p,*q[1:])if q[0]=="confirm"else q for q in wrong)
            recent=sum(q[-1]=="new"for q in groups)
            worst=min(sum(z[0]==m for z in groups)for m in study.FRAMES)
            original=min(sum(z[0]==m for z in old)for m in STYLES)
            absolute[p,a]=int(len(groups)>=108 and recent>=36 and worst>=9 and min(rates)>=912
                              and not wrong and len(old)>=66 and original>=20)
            out["audition"].append(dict(seed=i,arm=a,panel=p,old=len(old),earliest=original,groups=len(groups),
                  novel=recent,minimum=worst,period=rates[0],comma=rates[1],
                  unsafe=sum(q[0]=="confirm"for q in wrong),prior=sum(q[0]!="confirm"for q in wrong),
                  passed=absolute[p,a]))
            for v in detail:
                if p=="new" and v["panel"]!="confirm":continue
                out["cases"].append(dict(seed=i,arm=a,stage=p,**v))
        observed[a]=quiet
    for b,a in REFS+TESTS:
        fixed=a in ALL[1:3]
        x,y=observed[b],observed[a]
        if fixed:assert not y-x
        ok=True
        for p,cut in zip(PANEL,(8,4),strict=True):
            r=contrast(values[p,b],values[p,a])
            gap=min(r["after"]-len(values[p,m][1])for m in ("fixed","constant"))
            ok=ok and r["enough"]and r["gain"]>=cut and gap>=4
            out["changes"].append(dict(seed=i,arm=a,base=b,panel=p,above_frozen=gap,**r))
        out["outcomes"].append(dict(seed=i,arm=a,base=b,primary=int((b,a)==TESTS[0]),frozen=int(fixed),
           prior=len(x),unsafe=len(y),repaired=len(x-y),introduced=len(y-x),support=int(ok and not fixed),
           absolute=int(all(absolute[p,a]for p in PANEL))))
    return out


def total(t):
    same_source(t)
    with patch.multiple(route,ARMS=TRAIN,MODES=MODES,STEPS=4096):
        data=route.total({k:t[k]for k in route.RAW})
    out=defaultdict(list,data)
    assert [r["seed"]for r in t["runs"]]==[r["seed"]for r in t["readers"]]
    for r in t["readers"]:
        i=r["seed"]
        flat=[u for u in t["quotes"]if u["seed"]==i]
        assert len(flat)==171*len(ALL) and pin(flat)==r["quotes"]
        measured=assess(i,outcomes(i,flat))
        for k,v in measured.items():out[k].extend(v)
        for q in measured["outcomes"]:
            a,b=route_id(q["arm"]),route_id(q["base"])
            paths=next(u for u in data["gates"]if u["seed"]==i and u["mode"]==a)
            change=next(u for u in data["harm"]if (u["seed"],u["mode"],u["ref"])==(i,a,b))
            keep=int(paths["absolute"]and paths["retained"]and not paths["unsafe"]and paths["held"]>=66
                     and paths["worst"]>=20 and paths["reply"]>=23)
            okay=int(q["support"]and not change["unsafe_gain"]and change["mixed_lost"]<=2)
            out["verdict"].append(dict(seed=i,arm=q["arm"],base=q["base"],primary=q["primary"],paths=paths["mixing"],
                       lost=change["mixed_lost"],gained=change["mixed_gain"],errors=paths["unsafe"],
                       introduced=change["unsafe_gain"],repaired=change["unsafe_lost"],weak=paths["reply"],
                       voice=q["absolute"],reach=keep,relative=okay,passed=okay*keep*q["absolute"]))
    return out


def verify():
    t={k:list(rows(k,"pitlight"))for k in RAW}
    for k,v in total(t).items():assert v==list(rows(k,"pitlight")),k
    for v in rows("verdict","pitlight"):print("PITLIGHT",*v.values())


if __name__=="__main__":verify()

"""Use identical units for all CASTLINKR and earlier paired outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from castlink_totals import stats,encode,decode,OPERATIONS
import castlinkr_cases as r
from castlinkr_cases import c


def score(t,i):
    lessons=c.practice(i)
    expected={p:[(a,b)for s,a,b in rows]for p,rows in r.decks(i).items()}
    prior=[(a,b) for s,a,b in lessons]
    raw=[v for v in t["results"]if int(v["seed"])==i]
    data={(r["arm"],r["panel"],r["mode"]):decode(r["picks"])for r in raw}
    assert len(data)==len(raw)==len(expected)*(len(OPERATIONS)*6+1)
    counts={}
    for a in r.ARMS:
        training=sorted((r for r in t["practice"]if int(r["seed"])==i and r["arm"]==a),
                    key=lambda r:int(r["start"]))
        assert [int(u["start"])for u in training]==list(range(0,4096,128))
        trained=decode("".join(z["picks"]for z in training))
        t["learned"].append(dict(seed=i,arm=a,**stats(trained,prior,trained)))
        end=sorted((row for row in t["last"]if int(row["seed"])==i and row["arm"]==a),
                    key=lambda u:int(u["start"]))
        assert [int(u["start"]) for u in end]==list(range(0,4096,128))
        new=decode("".join(u["picks"]for u in end))
        # The final pass preserves all original targets in the same order.
        t["refreshed"].append(dict(seed=i,arm=a,**stats(new,prior,new)))
        for p in expected:
            orig=data[a,p,"ordinary"]
            assert len(orig)==len(expected[p])
            for mode in (("ordinary",)if a=="gru"else OPERATIONS):
                marks=data[a,p,mode]
                assert len(marks)==len(orig)
                if mode=="sham":assert marks==orig
                if mode in ("erased","owner"):assert [v for u,v in marks]==[v for u,v in orig]
                if mode=="issue":assert [v for u,v in marks]==[orig[j^2][1] for j in range(len(orig))]
                mate={"owner":1,"issue":2}.get(mode)
                for fresh in range(1+int(p!="lesson")):
                    keep=slice(40,None)if fresh else slice(40)
                    row=stats(marks[keep],expected[p][keep],orig[keep],mate)
                    counts[a,p,mode,fresh]=row
                    t["panels"].append(dict(seed=i,arm=a,panel=p,mode=mode,new=fresh,**row))
    def get(p,a="combined",k="pairs",mode="ordinary",fresh=0):return counts[a,p,mode,fresh][k]
    low=min(get(p)for p in c.NEED)
    groups=min(get(p,k="groups")for p in c.NEED)
    pool=min(get(p)-get(p,"pool")for p in c.NEED)
    gru=min(get(p)-get(p,"gru")for p in c.NEED)
    reverse=get("reverse")-get("reverse","past")
    novel=min(get(p,fresh=1)for p in ("common","far"))
    donor=min(get("common",k="donor",mode=v)for v in ("owner","issue"))
    drop=min(get("common")-get("common",mode=v)for v in ("owner","issue"))
    success=low>=32 and groups>=6 and min(pool,gru)>=12 and reverse>=8 and novel>=3 and donor>=24 and drop>=16
    pairs=min(get(p)for p in r.FRESH)
    full=min(get(p,k="groups")for p in r.FRESH)
    lead=min(get(p)-get(p,a) for p in r.FRESH for a in ("again","pool","gru"))
    outside=min(get(p,fresh=1)for p in r.FRESH)
    loss=get("lesson","again")-get("lesson")
    # Isolate main effects of the two changes. Also report the combined effects.
    def find(a):return get("wider",a,"people","privileged")
    def what(a):return get("common",a,"tools")
    spacing=find("spacing")-max(find("again"),find("function"))
    cue=what("function")-max(what("again"),what("spacing"))
    update=find("combined")-max(find("again"),find("function"))
    update_q=what("combined")-max(what("again"),what("spacing"))
    fresh=pairs>=28 and full>=4 and lead>=10 and outside>=3
    t["decision"].append(dict(seed=i,minimum=low,groups=groups,pool=pool,gru=gru,
           reverse=reverse,novel=novel,donor=donor,loss=drop,prior_pass=int(success),
           recent=pairs,groups_new=full,margin=lead,extra=outside,old_loss=loss,
           spaces=spacing,cue=cue,also_spaces=update,also_cue=update_q,
           component_space=int(spacing>=6),component_function=int(cue>=4),
           passed=int(success and fresh and loss<=2)))

"""TITLEPAGE. Recount fixed pair decisions without a policy or private text."""
CHANGES={"person":1,"problem":3,"tool":3}
MODES=("intact","sham","blank","disabled","opposite","same")
ARMS=("original","plain","focus","contrast")
EPS=.0001


def scored(t,i,a):
    src=dict(seed=i,arm=a)
    def index(rows,fields):
        r=[z for z in rows if z["seed"]==i and z["arm"]==a]
        out={tuple(z[k]for k in fields):z for z in r}
        assert len(r)==len(out)
        return out
    targets=index(t["observed"],("form","j","d"))
    records=index(t["choices"],("form","j","d","kind","mode"))
    assert len(targets)==96 and len(records)==96*3*6
    summary=[]
    for f in ("common","far"):
        for hold,sets in ((0,range(10)),(1,range(10,12))):
            addresses=[(f,j,d)for j in sets for d in range(4)]
            n=len(addresses)
            info=dict(src,form=f,held=hold,n=n)
            fixed=[targets[k]for k in addresses]
            for z in fixed:
                assert z["held"]==hold
                assert z["pair"]==z["actor"]*z["tool"]
                assert z["name_pref"]==int(z["name_margin"]>EPS)
                assert z["tool_pref"]==int(z["tool_margin"]>EPS)
            agg={k:sum(z[k]for z in fixed)for k in ("actor","tool","pair","effect","name_head","tool_head",
                   "place_head","intent_head","name_pref","tool_pref")}
            t["heads"].append(dict(**info,**agg,both=sum(z["name_head"]*z["tool_head"]for z in fixed)))
            for kind,k in CHANGES.items():
                idx=[(*p,kind)for p in addresses]
                pairs=[(q,(*q[:2],q[2]^k,kind))for q in idx if q[2]<(q[2]^k)]
                assert len(pairs)*2==n
                allwins={}
                for mode in MODES:
                    detail={p:records[p+(mode,)]for p in idx}
                    part=list(detail.values())
                    for u,v in pairs:
                        assert detail[u]["context"]==detail[v]["context"]
                        assert detail[u]["before"]==detail[v]["before"]
                        assert detail[u]["correct"]==detail[v]["alternative"]
                        assert detail[v]["correct"]==detail[u]["alternative"]
                    for p,z in detail.items():
                        assert z["held"]==hold and z["change"]==k
                        assert z["win"]==int(z["margin"]>EPS)and z["tie"]==int(abs(z["margin"])<=EPS)
                        assert 1<=z["rank"]<=4096 and (z["allowed_rank"]>0)==bool(z["legal"])
                        assert 0<=z["prob"]<=1 and 0<=z["stop"]<=1 and 0<=z["idle"]<=1
                        assert (not z["top"]or z["rank"]==1)
                        assert z["absent"]==int(not z["legal"]or not z["rival_legal"])
                        if mode in ("sham","disabled")or a=="original":
                            ref=records[p+(("blank"if mode=="disabled"else"intact"),)]
                            assert all(z[t]==ref[t]for t in z if t!="mode")
                    wins=[detail[u]["win"]*detail[v]["win"]for u,v in pairs]
                    allwins[mode]=wins
                    base=allwins["intact"]
                    change=[y-x for x,y in zip(base,wins,strict=True)]
                    metrics=("prob","stop","rival","out","counter","idle","margin","rank")
                    # Quantise averages only at publication. All decisions use full individual values.
                    avg={"mean_"+k:round(sum(z[k]for z in part)/n,7)for k in metrics}
                    score={name:sum(z[name]for z in part)for name in ("top","allowed_top","absent","tie","win")}
                    t["totals"].append(dict(**info,kind=kind,mode=mode,**score,**avg,
                       strict=sum(wins),lost=change.count(-1),fixed=change.count(1),net=sum(change)))
                normal=sum(allwins["intact"])
                drop=normal-sum(allwins["opposite"])
                spoiled=sum(x and not y for x,y in zip(allwins["intact"],allwins["same"],strict=True))
                take=agg["name_head"if kind=="person"else "tool_head"]
                mention=agg["actor"if kind=="person"else "tool"]
                main=kind!="problem"
                transfer=(normal>=2 if hold else normal>=14 and drop>=8 and spoiled<=2 and agg["pair"]>=24)
                summary.append(dict(**info,kind=kind,intact=normal,drop=drop,spoiled=spoiled,
                    taught=take,mentioned=mention,pair=agg["pair"],path=int(transfer and main and a!="original"),
                    expression=int(main and not hold and a!="original"and take>=32 and mention<=20)))
    t["test"].extend(summary)
    def every(kind,key):
        rows=[z for z in summary if z["kind"]==kind and (key=="path"or not z["held"])]
        assert len(rows)==(4 if key=="path"else 2)
        return int(all(z[key]for z in rows))
    t["decision"].append(dict(**src,path=int(every("person","path")and every("tool","path")),
         name_gap=every("person","expression"),tool_gap=every("tool","expression")))

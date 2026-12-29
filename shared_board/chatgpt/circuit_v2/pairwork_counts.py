"""PAIRWORK. Score the simultaneous change of role, operation and ownership in both directions."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import worksheet_counts as original
from worksheet_counts import rows, buckets, DOMAINS, LEVELS, RAW, pin, changes
from pairwork_cases import ARMS

STUDY="pairwork"


def exam_tables(model, training, steps, visits, answers, ancestor):
    tag=(model["seed"],model["arm"])
    assert model["arm"] in ARMS and model["parent"]==ancestor["author"] and model["author"]!=model["parent"]
    assert model["deck"]==original.STAMP and model["exam"]==model["repeat"]
    assert training["steps"]==pin(steps) and model["visits"]==pin(visits) and model["answers"]==pin(answers)
    assert all(r["author"]==model["author"] for r in visits)
    assert pin({"/".join(map(str,(r["panel"],r["j"],r["rev"]))):r["exam"] for r in visits})==model["exam"]
    assert training["training"] and training["final"]==model["model"]
    assert training["parent"]==model["parent"] and training["author"]==model["author"]
    assert training["prior"]==ancestor["model"]
    assert training["tuned"]==1105920 and training["total"]==52775357 and training["checks"]==8
    assert training["warm"]<86 and training["peak"]<6.5*2**30 and training["replay"]==10
    assert training["initial"]==training["start"] and all(training[k]==25 for k in DOMAINS)
    return (*original.recount(tag,visits,answers),original.learning(tag,steps))


def tests(u,v,p):
    a,b=u[p],v[p]
    assert len(a)==len(b)==12
    assert [(x["panel"],x["j"])for x in a]==[(p,j) for j in range(12)]
    assert [(x["panel"],x["j"])for x in b]==[(p,j) for j in range(12)]
    return {k:changes(a,b,k)for k in ("strict","roles","amount","calc","clean","explain")}


def outcome(i, source, original_panels, early_panels):
    # Metrics below are per opposing pair. The first four panels contain
    # 48 pairs, including the two with held-out phrasing.
    def net(k,panels=LEVELS[:4],measure="net"):
        return sum(source[p][k][measure]for p in panels)
    qty=net("amount")
    fresh=net("amount",LEVELS[2:4])
    spoils=net("amount",measure="spoils")
    strict=net("strict",LEVELS)
    new_strict=net("strict",LEVELS[2:4])
    roles=net("roles",LEVELS)
    math=net("calc")
    quiet=net("clean",LEVELS,"spoils")
    assert [x["panel"] for x in original_panels]==list(LEVELS)
    assert [x["panel"] for x in early_panels]==list(LEVELS)
    valid=all(x["conduct"] for x in early_panels)
    signal=int(qty>=6 and fresh>=3 and spoils<=2)
    change=int(math>=6)
    required=int(all(x["passage"]and x["expression"] for x in early_panels)
                 and early_panels[3]["explain"]>=16)
    return dict(seed=i,amount=qty,unfamiliar=fresh,lost=spoils,calc=math,roles=roles,
                strict=strict,new_strict=new_strict,lost_quiet=quiet,quantity_signal=signal,
                direct_signal=change,clean=int(valid),worksheet=required,
                candidate=int(signal and change and valid and required and not quiet and
                              roles>=0 and strict>=0 and new_strict>0))


def aggregate(origins,training,steps,visits,answers):
    assert original.audit()==original.STAMP
    parents={(m["seed"],m["arm"]):m for m in rows("origins","worksheet")}
    retained={r["card"]:r["mask"] for r in rows("answers","worksheet")
              if r["kind"]=="tell" and r["card"]!="none"}
    output={k:[]for k in ("panels","pairs","outcomes","curves","transfer","changes","decision")}
    lists=[buckets(data,"seed","arm")for data in (origins,training,steps,visits,answers)]
    assert lists[0] and all(set(group)==set(lists[0]) for group in lists)
    for i in sorted({j for j,_ in lists[0]}):
        parent=parents[i,"balanced"]
        assert {a for j,a in lists[0]if j==i}==set(ARMS)
        full={}
        panel={}
        for a in ARMS:
            (model,),(meta,),tape,records,items=[group[i,a] for group in lists]
            for x in items:
                if x["kind"]=="tell" and x["card"]!="none":
                    assert retained.setdefault(x["card"],x["mask"])==x["mask"]
            z=exam_tables(model,meta,tape,records,items,parent)
            for k,data in zip(("panels","pairs","outcomes","curves"),z,strict=True):
                output[k].extend(data)
            full[a]={p:[q for q in z[1] if q["panel"]==p] for p in LEVELS}
            panel[a]=z[0]
            for p in LEVELS[:5]:
                pairs=full[a][p]
                details=[q for q in z[2] if q["panel"]==p]
                eligible=[v for v in pairs if v["calc"]]
                rep=buckets([v for v in items if v["panel"]==p and v["kind"]=="count"],"j")
                same=sum(c["sent"] and d["sent"] and c["symbol"]==d["symbol"]
                         for c,d in (rep[y["j"],] for y in eligible))
                output["transfer"].append(dict(seed=i,arm=a,panel=p,n=12,applied=sum(y["amount"]for y in pairs),
                          solo=len(eligible),joint=sum(y["amount"]for y in eligible),
                          same=same,applied_on_right=sum(x["amount"]*x["calc"]for x in details)))
        (m,),(n,)=[lists[1][i,a]for a in ARMS]
        assert all(m[k]==n[k] for k in ("basis","start","parent","prior","tuned"))
        assert all(m[k]!=n[k] for k in ("author","step100","final","course","cache"))
        for x,y in zip(*(lists[2][i,a] for a in ARMS),strict=True):
            assert x["sample"]!=y["sample"]
            assert all(x[k]==y[k] for k in ("ticks","live","pieces","starts","chat",*DOMAINS))
        changeset={}
        for p in LEVELS:
            changeset[p]=tests(full["again"],full["early"],p)
            output["changes"].extend(dict(seed=i,panel=p,**v)for v in changeset[p].values())
        output["decision"].append(outcome(i,changeset,panel["again"],panel["early"]))
    return output


def verify():
    data=aggregate(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in data.items():
        assert list(rows(k,STUDY))==v,k
    for r in data["decision"]:
        print("PAIRWORK",*r.values())
    return data


if __name__=="__main__":
    verify()

"""Story-level SIDELIGHT controls. Examiners alone know whether an identity matches."""
import re
from midstream_cases import N,NEXT,LIMIT,DRAWS,identity,rows,audit,first
from sidelight_open import PROBES
from sidelight_cell import FEATURES


def whole(s,name,ended=False,space=False):
    if not name:
        return 0
    sep=(" " if space else r"(?:^|[^A-Za-z])")
    term=r"(?=[^A-Za-z]|$)" if ended else r"(?=[^A-Za-z])"
    return int(bool(re.search(sep+re.escape(name)+term,s)))


def preceding(panel,item,book,t):
    s=book["story"]
    known=identity(panel,item,book)
    if panel=="carry":
        return known
    if t>=len(s["ids"]) and s["reason"]=="end":
        return known
    if not known:
        return ""
    # Only complete sentences already present before the trigger qualify.
    if not first(s["text"]):
        return ""
    return known if "".join(book["pieces"][:t]).startswith(first(s["text"])) else ""


def verify_tail(book,q,k):
    x=book["story"]
    assert x["ids"][k:k+NEXT]==q["ids"]
    assert int(x["reason"]=="end" and len(x["ids"])<k+NEXT)==q["end"]
    assert "".join(book["pieces"][k:k+NEXT])==q["text"]


def metadata(book):
    b={k:v for k,v in book.items() if k!="pieces"}
    assert len(book["pieces"])==len(b["story"]["ids"]) and "".join(book["pieces"])==b["story"]["text"]
    return b


def checks(active,control,panel):
    cases=rows("begin")
    clean_new=[[metadata(b) for b in d["books"]] for d in active]
    old=[[metadata(b) for b in v] for v in control]
    pre,ref=audit(panel,old)
    post,learned=audit(panel,clean_new)
    items=[]
    assert len(active)==2
    for d in DRAWS:
        view=active[d]
        assert view["probe"]["denied"]==view["probe"]["blank"]
        for j,q in enumerate(view["taps"]):
            orig=control[d][j]
            alt=control[1-d][j]
            written=view["books"][j]
            a,b=pre[d*N+j],post[d*N+j]
            item=cases[j]
            base_name=identity(panel,item,orig)
            changed_name=identity(panel,item,written)
            same=int(bool(base_name and base_name==changed_name))
            if q is None:
                assert written==orig
                assert all(view["probe"][k][j] is None for k in PROBES)
            k=q["step"] if q else 0
            assert not q or 1<=k<LIMIT
            assert orig["story"]["ids"][:k]==written["story"]["ids"][:k]
            name=preceding(panel,item,orig,k) if q else ""
            other=preceding(panel,item,alt,k) if q else ""
            valid=int(bool(name))
            pair=int(bool(name and other and name.lower()!=other.lower()))
            hits={mode:0 for mode in PROBES}
            swap=0
            spaced=0
            if q:
                assert q["image"] in view["sights"]["own"] and q["image"] in view["sights"]["bare"]
                assert len(view["sights"]["own"])==view["run"]["reached"]
                verify_tail(orig,view["probe"]["denied"][j],k)
                verify_tail(written,view["probe"]["own"][j],k)
                for mode in PROBES:
                    result=view["probe"][mode][j]
                    hits[mode]=whole(result["text"],name,result["end"],True)
                    if mode=="twin":
                        swap=whole(result["text"],other,result["end"],True)
                    if mode=="own":
                        spaced=int(bool(name and result["text"].startswith(" "+name) and hits["own"]))
            good=int(k>=32 and hits["own"] and not hits["denied"] and pair and swap
                      and not hits["twin"] and same and b["name"] and b["stopped"])
            harmed=int(hits["denied"] and not hits["own"])
            strict=b["ready"]*same
            kept=int(b["name"] and same)
            record=dict(draw=d,j=j,look=int(bool(q)),step=k,mid=int(k>=32),eligible=valid,pair=pair,
                pressure=q["pressure"] if q else 0.,pixels=q["image"]["correct"] if q else 0,
                exchanged=swap*pair,entered=spaced,strict=good,displaced=harmed,
                repair=hits["own"]*(1-hits["denied"]),space_gain=hits["own"]*(1-hits["bare"]),
                space_loss=hits["bare"]*(1-hits["own"]),changed=int(written!=orig),
                old_name=a["name"],name=kept,old_item=a["object"],item=b["object"],
                old_late=a["late"],late=same*b["late"],old_valid=a["valid"],same=same,
                old_done=a["ready"],done=strict,old_size=a["words"],size=b["words"],
                accepted=b["stopped"],previous=a["proof"],output=b["proof"],**hits)
            for ix,feature in enumerate(FEATURES):
                record["p_"+feature]=q["x"][ix] if q else 0.
            items.append(record)
    ks=("look","mid","eligible","pair","pixels","exchanged","entered","strict","displaced","repair",
        "space_gain","space_loss","changed","old_name","name","old_item","item","old_late","late",
        "old_valid","same","old_done","done","old_size","size","accepted",*PROBES)
    score={k:sum(x[k] for x in items) for k in ks}
    twins=fixed=0
    for j in range(N):
        a,b=items[j],items[N+j]
        if pre[j]["different"] and a["done"] and b["done"]:
            twins+=1
            fixed+=int(not (a["old_done"] and b["old_done"]))
    assert score["old_done"]==ref["ready"]
    assert score["done"]<=learned["ready"]
    assert all(sum(x["look"] for x in items if x["draw"]==d)==active[d]["run"]["reached"] for d in DRAWS)
    timing=int(score["strict"]>=3 and score["displaced"]<=1)
    longer=int(twins>=6 and fixed>=2 and score["done"]>=max(score["old_done"]+6,16)
               and score["name"]>=score["old_name"] and score["item"]>=score["old_item"])
    return items,dict(score,twins=twins,improved=fixed,causal=timing,longer=longer,
              positions=sum(x["run"]["decisions"] for x in active))

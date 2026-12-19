"""Recheck the first-turn audit against the complete GPU histories when present."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def fields(rows):
    assert len(rows)==12
    d={k:sum(r[k] for r in rows) for k in ("typed","aligned","read","echo_same","echo_prefix",
            "clock","confused","ticks","nonunit","idle_drift")}
    d["largest"]=max(r["max_input"] for r in rows)
    for k in ("voltage","shown","packed","onehot","dark","cold","warm"):
        d[k]=sum(r.get(k)==r["wanted"] for r in rows)
        if k in ("packed","onehot","dark"):
            d[k+"_flips"]=sum(r.get(k+"_flips",0) for r in rows)
    return d


def emit():
    from folio_origin import restored
    transitions=[]
    for p in sorted(report.DATA.glob("v2rel*/complete.json")):
        for kind in ("reline","relink"):
            side=p.with_name(kind+".json")
            if not side.exists():
                continue
            root=Path(p.parent.name)
            a=report.read(root/side.name)
            old=restored(a,lambda pt,key:report.read(Path(pt).parent/key))
            rows=report.read(root/"fixture.json")
            assert len(rows)==12 and a["parent_method"]==old["stage"].removeprefix("rehearse_")
            lost=sum(r["loss"] for r in rows)
            transitions.append(dict(run=root.name,model=kind,seed=a["seed"],source=a["source"],
                 checkpoint=a["checkpoint"],sha256=a["sha256"],old=sum(r["said"]==r["wanted"] for r in rows),
                 lost=lost,same=sum(r["parent"]==r["said"] for r in rows),route=a["route"],
                 neutral=max(a["neutral"]),parameters=a["weight_gap"],initial=a["initial_gap"],
                 additions=a["dimensions"]["additions"],state=sum(a["dimensions"]["state"].values()),**a["mixed"]))
    if transitions:
        report.output("reconnect.csv",transitions)
    summary=[]
    detail=[]
    cohort=None
    frame=None
    for path in sorted(report.DATA.glob("v2wire*/wire.json")):
        root=path.parent.name
        a=report.read(root+"/wire.json")
        kind,s=a["kind"],a["seed"]
        assert a["origin"]==20570149 and a["ticks"]==160 and a["device"]=="cpu"
        assert not (a["os_input"] or a["updates"] or a["usd"])
        fit=Path(a["checkpoint"]).parent
        baseline=report.read(fit/(kind+".json"))
        assert baseline["sha256"]==a["sha256"] and baseline["seed"]==s and baseline["verified"]
        profile=[(r["i"],r["prompt"],r["wanted"]) for r in a["rows"]]
        assert len({z[0] for z in profile})==12
        assert [z[0] for z in profile]==a["indices"]
        if cohort is None:
            cohort=profile
            frame=a["frame"]
        assert cohort==profile and frame==a["frame"]
        ident=dict(run=root,kind=kind,seed=s,sha256=a["sha256"])
        b=dict(**ident,seconds=a["seconds"],**fields(a["rows"]))
        partner=Path(f"v2penpal{s}{kind}")
        if (report.DATA/partner/"penpal.json").exists():
            ref=report.read(partner/"penpal.json")
            assert ref["sha256"]==a["sha256"]
            base=report.read(partner/"clean.json")
            src=base["turns"][0]
            b["partner"]=partner.name
            b["same_screen"]=base["light"][0]==a["frame"]
            for k in ("heard","voltage","seen","first"):
                col={"seen":"shown","first":"cause"}.get(k,k)
                b["same_"+k]=sum(v[col]==src[v["i"]][k] for v in a["rows"])
            assert all(v["wanted"]==src[v["i"]]["wanted"] for v in a["rows"])
        summary.append(b)
        detail.extend(dict(**ident,**row) for row in a["rows"])
    if summary:
        report.output("wire_summary.csv",summary)
        report.output("wire_turns.csv",detail)
    return summary


if __name__=="__main__":
    for z in emit():
        print(z["run"],*[z.get(k) for k in ("voltage","packed","onehot","dark","cold","warm","same_voltage")])

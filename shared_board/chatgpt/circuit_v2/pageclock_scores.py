"""Only compare complete, same-export evidence; never take a best-of across arms."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import document_scores
from scope_scores import instrument
from fold_scores import pull

ARMS=("slate","quartz","rebind","bindery")
OLD=(("ordinary",640),("fresh",320),("scope",384),("pad",256))
MORE=(("visits",32),("changed",32))


def stable(a,b,extra=False):
    terms=OLD+MORE if extra else OLD
    return all(a[k]-b[k]>=-.02*n for k,n in terms)


def check(a,b,changed):
    x,y=a["cfg"],b["cfg"]
    for k in ("seed","origin","count","size","precision","optimizer","peak","interval",
              "warm","length","clip","batch","brief","answers","parts","shares",
              "target","stop","dispatch","pad","bookmark","scrap","slate"):
        assert x[k]==y[k],k
    assert (x["data"]!=y["data"])==changed
    assert a["initial"]==b["initial"]
    return a["all_steps"] and b["all_steps"]


def adverse(a,b):
    return sum(len(ours-theirs) for ours,theirs in zip(a["risk"],b["risk"],strict=True))


def compare(mode,a,b,ref):
    extra=mode=="bindery"
    x,y,z=(v["joint"] for v in (a,b,ref))
    fair=check(a,b,extra)
    keep=stable(x,z,extra)
    literals=adverse(a,ref)
    # A new mistake in any suite cannot be offset by a gain elsewhere.
    action=all(x[f"{task}_{kind}"]<=y[f"{task}_{kind}"] for task in
               ("pad","courier","document","manuscript") for kind in ("wrong","held","blocked"))
    visits=x["short_visit"]-y["short_visit"]
    letters=x["courier"]-y["courier"]
    if extra:
        useful=visits>=2 and min(x[k] for k in ("short","short_read","ask","sum","wait"))>=4
    else:
        useful=visits>=1 and letters>=2 and action
    return dict(mode=mode,run=x["run"],control=y["run"],retention=z["run"],matched=fair,
                actions=action,new_literal=literals,retained=keep,gain_short=visits,
                gain_courier=letters,behaviour=useful,improvement=bool(fair and keep and not literals and useful),
                end_to_end=bool(x["complete"]>=6 and not literals and keep and not x["manuscript_wrong"]
                                and not x["manuscript_held"] and not x["manuscript_blocked"]))


def join(info,pad,keys,story):
    d=info["fields"]
    assert d["run"]==pad["model"]==keys["run"]==story["run"]
    assert pad["n"]==256 and story["n"]==8 and keys["sets"]==16
    assert all(k["seed"]==info["cfg"]["seed"] for k in (pad,keys,story))
    entry=dict(run=d["run"],seed=story["seed"],steps=d["steps"],ordinary=d["ordinary"],
               fresh=d["fresh"],scope=d["scope"],pad=pad["exact"],courier=keys["complete"],
               visits=d["visits"],changed=d["changed"],loaded=d["loaded"],
               **{k:story[k] for k in ("ask","sum","wait","long","short","short_read","short_visit","long_visit")},
               complete=story["all"],weights=story["weights"])
    for task,row in (("courier",keys),("document",d),("manuscript",story)):
        for k in ("wrong","held","blocked"):
            entry[task+"_"+k]=row[k]
    entry.update(pad_wrong=pad["wrong_edges"],pad_held=pad["held"]+pad["wait_held"],
                 pad_blocked=pad["proposals"]-pad["applied"])
    return entry


def emit(pads,detailed,writing):
    if not pads or not detailed or not writing:
        return
    import courier_scores
    from tokenizers import Tokenizer
    tables=({r["model"]:r for r in pads if r["mode"]=="clean" and r["n"]==256},
            {r["run"]:r for r in courier_scores.emit()},{r["run"]:r for r in writing})
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows=[]
    comparisons=[]
    for seed in (1,2,3):
        group={}
        for kind in ARMS:
            run=kind+"base"+str(seed)
            d=detailed.get(run)
            if not d or not d["all_tests"] or not all(run in t for t in tables):
                continue
            v=document_scores.companion(d,kind,"base",seed,codec)
            if not v:
                continue
            v["risk"]=(*pull(run,codec)[3:5],instrument(run,codec)[1])
            v["joint"]=join(v,*(t[run] for t in tables))
            group[kind]=v
            rows.append(v["joint"])
        for mode,contrast,prior in (("quartz","slate","slate"),("bindery","rebind","quartz")):
            if all(k in group for k in (mode,contrast,prior)):
                comparisons.append(compare(mode,group[mode],group[contrast],group[prior]))
    if rows:
        report.output("pageclock_trials.csv",rows)
    if comparisons:
        report.output("pageclock_matched.csv",comparisons)
    print("joint page trials",len(rows),"controls",len(comparisons))

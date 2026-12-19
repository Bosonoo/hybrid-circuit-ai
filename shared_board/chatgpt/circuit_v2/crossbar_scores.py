"""Counterfactual link accuracy and matched intervention checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_reply import norm
from afterword_scores import decode
from ballad_scores import initial
from bind_scores import row
from crossbar_cases import cases,proof
from crossbar_run import FROZEN,MODES,LIMIT

ARMS={"stock":"rivet","crossbar":"crossbar","parallel":"parallel"}


def measure(run,case,doc,codec,sha):
    assert doc["run"]==run and doc["cases"]==FROZEN==proof() and doc["weights"]==sha
    assert not doc["updates"] and not doc["device"] and doc["limit"]==LIMIT and doc["mode"]==case
    trial=doc["proofs"]
    n=512
    assert len(trial)==16 and all(t["size"]==32 and len(t["hash"])==64 and t["bytes"]>0 for t in trial)
    replay=all(t["max_before"]==t["max_after"]==t["changed"]==0 for t in trial)
    results=[]
    for q,v in zip(cases(),doc["results"],strict=True):
        a={k:decode(v[k],LIMIT,codec) for k in ("one","return","receipt","second")}
        def good(k,w):
            reply,end=a[k]
            return end and norm(reply)==w
        keys={x for pair in q["edges"] for x in pair}
        other=good("receipt","ok") and good("second",q["reply"])
        results.append(dict(d=q["depth"],unseen=q["novel"],position=q["changed"],
                            one=norm(a["one"][0]),delayed=norm(a["return"][0]),
                            first=good("one",q["target"]),last=good("return",q["target"]),
                            receipt=good("receipt","ok"),pause=good("second",q["reply"]),
                            valid=other and good("return",q["target"]),
                            member=a["one"][1] and norm(a["one"][0]) in keys,
                            source=good("one",q["start"]),ended=a["one"][1]))
    assert len(results)==n
    by_depth=[]
    for d in range(1,5):
        rows=[r for r in results if r["d"]==d]
        for novel in (-1,0,1):
            selected=[r for r in rows if novel==-1 or r["unseen"]==novel]
            pairs=list(zip(selected[::2],selected[1::2],strict=True))
            assert len(pairs)==(64 if novel==-1 else 32)
            out=dict(run=run,condition=case,depth=d,unseen=novel,n=len(selected),pairs=len(pairs),
                     replay=replay,seconds=round(doc["seconds"],3))
            for k in ("first","last","receipt","pause","valid","member","source","ended"):
                out[k]=sum(q[k] for q in selected)
            for k in ("first","last","valid"):
                out["pair_"+k]=sum(x[k] and y[k] for x,y in pairs)
            for k in ("one","delayed"):
                out["same_"+k]=sum(x[k]==y[k] for x,y in pairs)
            for changed in range(1,5):
                match=[(x,y) for x,y in pairs if x["position"]==changed]
                out["n_swap"+str(changed)]=len(match)
                out["right_swap"+str(changed)]=sum(x["first"] and y["first"] for x,y in match)
            by_depth.append(out)
    return by_depth


def read(stem,i,codec,archive):
    run=stem+"wide"+str(i)
    paths=list(report.DATA.glob("v2workspace*/paths_full_"+run+".json"))
    if not paths:
        return
    first,=paths
    folder=first.parent.relative_to(report.DATA)
    meta=report.read(folder/(run+".json"))
    cfg=meta["plan"]["config"]
    assert cfg["kind"]==ARMS[stem] and cfg["seed"]==i and cfg["size"]=="medium"
    assert cfg["target"]==16000 and cfg["shares"]==[5,3,8] and cfg["parts"]=="3,2,3"
    assert cfg["paths"] and cfg["weave"] and cfg["brief"] and cfg["answers"]
    assert cfg["batch"]==16 and cfg["length"]==256 and cfg["stop"]==3 and cfg["interval"]==1000
    assert cfg["peak"]==.00036 and cfg["warm"]==250 and cfg["clip"]==1
    prior=report.read(folder/("marathonwide"+str(i)+".json"))
    assert cfg["origin"]==prior["progress"][-1]["sha256"]
    sheet={}
    modes=MODES[:1] if stem=="stock" else MODES
    for mode in modes:
        ref=folder/("paths_"+mode+"_"+run+".json")
        if not (report.DATA/ref).exists():
            continue
        tab=measure(run,mode,report.read(ref),codec,meta["progress"][-1]["sha256"])
        archive.extend(tab)
        sheet[mode]={v["depth"]:v for v in tab if v["unseen"]==-1}
    x=row(run,codec)
    if not x or x["scope"] is None or x["north"] is None or len(sheet)!=len(modes):
        return
    x["initial"]=initial(folder,stem,"wide",meta)
    x["sheet"]=sheet
    return x


def decide(i,x,y,z):
    a,b,c=[u["config"] for u in (x,y,z)]
    for k in ("data","origin","alphabet","batch","parts","size","precision","optimizer",
              "length","shares","seed","clip","peak","warm","answers","brief","target","interval","stop"):
        assert a[k]==b[k]==c[k],k
    assert a["count"]==b["count"] and x["initial"]==y["initial"]==z["initial"]
    def deep(model,mode="full"):
        return sum(model["sheet"][mode][d]["pair_first"] for d in (3,4))
    exposure=all(u["info"]["last"]==16000 and (u["info"]["replay"]==40960 if i==1 else u["info"]["first"]==0)
                 and all(p[1]["replay"] for p in u["sheet"].values()) for u in (x,y,z))
    diff=dict(seed=i,exposure=exposure,crossbar=deep(x),parallel=deep(y),stock=deep(z),
              one_cycle=deep(x,"single"),no_rows=deep(x,"removed"),
              parallel_one=deep(y,"single"),parallel_no_rows=deep(y,"removed"),
              four=x["sheet"]["full"][4]["pair_first"],delayed=x["sheet"]["full"][4]["pair_valid"],
              unsafe=len(x["old"]-z["old"])+len(x["extra"]-z["extra"]),
              scope_unsafe=len(x["scope_risks"]-z["scope_risks"]))
    for k in ("mixed","fresh","scope","north"):
        diff[k]=x[k]-z[k]
    diff["retain"]=diff["mixed"]>=-.02*640 and diff["fresh"]>=-.02*320 and diff["unsafe"]==0
    diff["routing"]=exposure and deep(x)-deep(x,"single")>=8 and deep(x)>deep(x,"removed")
    diff["direct"]=(exposure and diff["retain"] and diff["four"]>=32 and deep(x)>=deep(y)+10
                    and deep(x)>=deep(z)+8 and diff["routing"])
    diff["reuse"]=exposure and diff["delayed"]>=32
    return diff


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    archive=[]
    joint=[]
    for i in (1,2,3):
        group={k:read(k,i,codec,archive) for k in ARMS}
        if all(group.values()):
            joint.append(decide(i,group["crossbar"],group["parallel"],group["stock"]))
    if archive:
        report.output("books_paths.csv",archive)
    if joint:
        report.output("books_crossbar.csv",joint)
    print(len(archive)//12,"intervention sets",len(joint),"matched runs")


if __name__=="__main__":
    emit()

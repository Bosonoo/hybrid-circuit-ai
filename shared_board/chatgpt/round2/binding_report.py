"""BN1. Compare interleaved and adjacent practice on exactly the same held stories."""
from pathlib import Path
import argparse
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from binding_eval import Codec,books,SHAPE,PANEL,SIZE,modes,make,STEPS,TAGS,NAMES
from world_report import check_meta,validate_answers,show
from lessons import HERE,WORK,load_json,save_json

ARM = "CFGP"
FORECAST = {("A",a):({"S"} if a=="C" else set()) for a in ARM}
FORECAST.update({("B",a):(set("SPCWTKM") if a=="C" else {"S"}) for a in ARM})


def prepare(c,i,b,copy):
    path = HERE/"checks"/"BN1"/f"BN1_input_{i}_result.json"
    rec = load_json(WORK/path.name if copy else path)
    assert rec["seed"]==int(i) and rec["vocab"]==c.hash and rec["steps"]==STEPS
    assert rec["panels"]=={k:v["inputs"] for k,v in b.items()}
    assert set(rec["orders"])=={"A","B"}
    left,right = rec["orders"].values()
    assert left["practice_count"]==right["practice_count"]
    for k in ["pool","last","practice"]:
        assert left[k]!=right[k] and len(left[k])==len(right[k])==32
    for a in ARM:
        n = a+i
        prior = load_json(HERE/"results"/"PW1"/f"PW1_{n}_result.json")["model"]
        assert prior["model_parent"][:32]==rec["parents"][n]
    if copy:
        save_json(path,rec)
    return rec


def evaluate(c,arm,k,book,raw):
    assert raw["inputs"]==book["inputs"] and set(raw["replies"])==set(modes(k))
    y = np.array(book["target"],dtype=object)
    assert y.shape==(2*SIZE,SHAPE[k]+1)
    last = np.array(book["recent"])
    recent = np.arange(SHAPE[k])[None,:]==last[:,None]
    assert recent.sum()==2*SIZE
    assert (y[::2]!=y[1::2]).any(1).all()
    replies = {j:np.array(validate_answers(row,c,y.size),dtype=object).reshape(y.shape)
               for j,row in raw["replies"].items()}
    if "links" in replies and arm in "FG":
        assert np.array_equal(replies["links"],replies["full"])
        assert np.array_equal(replies["both"],replies["cells"])
    out = {}
    for mode,r in replies.items():
        h = r==y
        named = h[:,:-1]
        metrics = [h.reshape(SIZE,-1).all(1),named,h[:,-1],named[recent],named[~recent],h.all(1)]
        out[mode] = [(int(u.sum()),int(u.size)) for u in metrics]
        if mode=="both" or (mode=="cells" and arm in "FG"):
            # With no memory each question must have identical answers in both worlds.
            assert np.array_equal(r[::2],r[1::2]) and out[mode][0][0]==0
    return out,replies["full"][:2].tolist()


def marks(scores,tag,n):
    a = n[0]
    q = scores[tag,n]
    x = "BN1B" if tag=="BN1A" else "BN1A"
    def group(t,p,label="full"):
        return t[p][label][0][0]
    def above(f,pct):
        num,den = f
        return num*100>=den*pct
    d = {}
    for k in PANEL:
        y = q[k]["full"]
        d[k] = above(y[0],80 if k in "SPCW" else 60) and above(y[1],90) and above(y[2],95)
    ok = d["P"] and d["C"]
    d["K"] = ok and (group(q,"C")-group(scores[x,n],"C"))*100>=SIZE*25
    if a in "CP":
        d["M"] = ok and all((group(q,k)-group(q,k,"links"))*100>=40*SIZE for k in "PC")
    d["H"] = (ok and d["W"] and all((group(q,k)-group(scores[tag,b+n[1]],k))*100>=10*SIZE
                                     for b in ARM if b!=a for k in "CW"))
    return d


def report(export=False,before=False):
    c = Codec()
    folder = HERE/("checks" if before else "results")/"BN1"
    lines = ["BN1 | A adjacent, B interleaved. Same declarations and exact same questions.",
             "New name-role pairs only. In P and C print removals beside ordinary results.",
             "Group = both stories, all queries right. Others count complete answers.",
             "Order run panel mode | group | named | unknown | latest | earlier | story"]
    records,examples,practice = {},[],[]
    for s in "123":
        z = books(c,int(s))
        rec = prepare(c,s,z,before and export)
        for tag in TAGS:
            e = rec["orders"][tag[-1]]
            practice.append(f"{tag} {s} visits in pool 98304 nonblank turns {e['practice_count']} "+
                            f"pool {e['pool']} sampled messages {e['practice']}")
            if before:
                continue
            sz = []
            for a in ARM:
                n = a+s
                fn = f"{tag}_{n}_result.json"
                obj = load_json((WORK if export else folder)/fn)
                if export:
                    assert obj["meta"]==load_json(WORK/f"{tag}_{n}_train.json")
                m = obj["meta"]
                check_meta(n,m,c,tag,make,STEPS)
                start = load_json(HERE/"results"/"PW1"/f"PW1_{n}_result.json")["model"]
                assert all(start[k]==m[k] for k in ("model_parent","total","state","vocabulary"))
                assert all(m[k]==v for k,v in e.items()) and m["graph"]
                sz.append(m["total"])
                p = obj["panels"]
                assert set(p)==set(PANEL)
                notes = records[tag,n] = {}
                for k in PANEL:
                    notes[k],u = evaluate(c,a,k,z[k],p[k])
                    for mode,row in notes[k].items():
                        lines.append(f"{tag} {n} {k} {mode} | "+" | ".join(show(v) for v in row))
                    if s=="1":
                        if a=="C":
                            examples.append(tag+" "+k+" "+repr(z[k]["example"]))
                        examples.append(tag+" "+n+" "+k+" "+repr(u))
                if export:
                    save_json(folder/fn,obj,compact=True)
            assert max(sz)/min(sz)<1.01
    if not before:
        for tag in TAGS:
            for arm in ARM:
                runs = [marks(records,tag,arm+i) for i in "123"]
                for i,d in enumerate(runs,1):
                    lines.append(f"{tag} {arm}{i} "+" ".join(k+("+" if v else "-") for k,v in d.items()))
                good = [k for k in runs[0] if all(d[k] for d in runs)]
                guess = FORECAST[tag[-1],arm]
                wrong = [k for k in runs[0] if (k in guess)!=(k in good)]
                lines.append(f"{tag} {arm} pass "+(" ".join(good) or "none")+"  wrong "+(" ".join(wrong) or "none"))
    prior = HERE/"checks"/"BN1"/"practice.txt"
    trace = "\n".join(practice)+"\n"
    if before and export:
        prior.write_text(trace,encoding="utf-8",newline="\n")
    assert prior.read_text(encoding="utf-8")==trace
    if before:
        print(trace)
        return
    for label,content in (("digest",lines),("examples",examples)):
        path = folder/(label+".txt")
        t = "\n".join(content)+"\n"
        if export:
            path.write_text(t,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==t
    print("\n".join(lines))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--before",action="store_true")
    ap.add_argument("--export",action="store_true")
    opt = ap.parse_args()
    report(opt.export,opt.before)

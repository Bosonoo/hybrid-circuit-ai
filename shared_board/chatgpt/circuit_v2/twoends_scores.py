"""Public, compact, independently countable TWOENDS records."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoends_totals as t
import twoends_cases as c
import report

ROOT=report.DATA.resolve()
HERE=Path(__file__).resolve().parent


def read(p):return report.read(p.relative_to(ROOT))
def digest(p):return c.prior.sha(p.read_bytes())


def study(data,i):
    scripts={s:digest(HERE/f"twoends_{s}.py")for s in ("run","cases","cell")}
    decks={p:c.stamp(list(c.held(p)))for p in c.ALL}
    for mode in c.MODES:
        arm=mode if mode in ("pooled","gru")else "both"
        key=dict(seed=i,mode=mode)
        old=ROOT/f"v2caesura{i}"/arm
        home=ROOT/f"v2twoends{i}"/mode
        ref=read(old/"replay.json")["proof"]
        fit=read(old/"fit.json")["proof"]
        assert ref==read(old/"exam.json")["proof"]
        assert digest(old/"model.pt")==fit["weight"]
        pairs=[read(home/entry)for entry in ("check.json","exam.json","replay.json")]
        check,proof,rep=[x["proof"]for x in pairs]
        assert proof==rep and proof["seed"]==i and proof["arm"]==mode and proof["source"]==arm
        assert proof["author"]==fit["trained"]==ref["model"] and proof["scripts"]==scripts
        assert proof["original"]==digest(old/"replay.json")
        assert proof["fit"]==ref["trained"]==digest(old/"fit.json")
        assert set(proof["records"])==set(proof["held"])==set(c.ALL)
        assert all(check[k]==proof[k]for k in proof if k!="records")
        worst=0.
        for p in c.ALL:
            assert proof["held"][p]["deck"]==decks[p]
            assert check["records"][p]=={"0":proof["records"][p]["0"]}
            assert len(proof["records"][p])==24
            for j in range(24):
                z=proof["records"][p][str(j)]
                if mode in ("normal","pooled","gru")and p in c.prior.TESTS:
                    assert z["reads"]==ref["records"][p][str(j)]["reads"]
                operations=set(t.modes(mode))
                if mode!="gru":operations.add("sham")
                assert set(z["reads"])==operations
                for group in z["reads"].values():
                    for one,two,d in zip(group["answer"],group["runner"],group["margin"],strict=True):
                        assert len(one)==3
                        for a,b,v in zip(one,two,d,strict=True):
                            assert 0<=a<12 and 0<=b<12 and a!=b and math.isfinite(v)and v>=0
                worst=max(worst,z["delta"])
                data["records"].append(dict(**key,panel=p,j=j,proof=c.stamp(z),diff=z["delta"],answers=t.compress(z)))
        assert worst<.001 and fit["settings"]["params"]==proof["params"] and fit["settings"]["state"]==proof["state"]
        data["runs"].append(dict(**key,source=arm,base=proof["original"],author=proof["author"],
               fit=proof["fit"],params=proof["params"],state=proof["state"],scripts=c.stamp(scripts),decks=c.stamp(decks),
               worst=worst,seconds=pairs[1]["elapsed"],repeat=pairs[2]["elapsed"],check=digest(home/"check.json"),
               exam=digest(home/"exam.json"),replay=digest(home/"replay.json")))
    t.summarize(data,i)


def emit():
    data=defaultdict(list)
    for i in (1,2,3):
        if all((ROOT/f"v2twoends{i}"/arm/"replay.json").is_file()for arm in c.MODES):study(data,i)
    for k,values in data.items():
        for n in range(0,len(values),1100):
            report.output("twoends_%s_%02d.csv"%(k,n//1100+1),values[n:n+1100])
    print("TWOENDS",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()

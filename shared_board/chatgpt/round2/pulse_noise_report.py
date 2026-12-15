"""Read paired CAQ data, using the CAT single-precision replay for comparison."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_noise import build, directions, TICKS, LEVELS, COUNT, PAIRS, ORDER
from lessons import HERE, WORK, load_json, save_json


def decode(s):
    assert len(s)==COUNT and set(s)<=set("012")
    return np.frombuffer(s.encode("ascii"),dtype=np.uint8).reshape(PAIRS,3)


def assess(n,obj,lines):
    seed = int(n[1])
    cat = load_json(HERE/"results"/"CAT"/f"CAT_CA1R_{n}_result.json")
    _,ref = build(seed,"12")
    v = obj["tests"]
    assert obj["meta"]==cat["meta"] and v["disturbance"]==directions(seed)[1]
    q = cat["panels"]["12"]
    for key in ("inputs","gold"):
        assert ref[key]==v[key]==q[key]
    out = v["series"]
    assert set(out)=={"clean",*LEVELS}
    target = decode(v["gold"])
    single = decode(q["answer"]["3"])
    answers = {k:np.stack([decode(x) for x in row["answers"]]) for k,row in out.items()}
    t = TICKS.index(15)
    assert all(len(a)==len(TICKS) for a in answers.values())
    anchor = answers["clean"]
    whole = {k:(a==target).all(2).sum(1) for k,a in answers.items()}
    changes = {k:(a!=anchor).sum((1,2)) for k,a in answers.items()}
    lines.append(f"{n} single {int((single==target).all(1).sum())} double {whole['clean'][t]} "+
                 f"changed replies {int((anchor[t]!=single).sum())}")
    lines.append("clean  whole   "+" ".join(str(x) for x in whole["clean"]))
    for level in LEVELS:
        row = out[level]
        gain,base,m = [np.array(row[k]) for k in ("node","base","links")]
        assert gain.shape==(len(TICKS),2) and base.shape==(2,) and (base>0).all()
        assert np.array_equal(gain[0],np.ones(2))
        assert not m.size if n[0]!="C" else m.shape==gain.shape
        for s in [gain,base]+([m] if m.size else []):
            assert np.isfinite(s).all() and (s>=0).all() and (s[...,0]<=s[...,1]).all()
        amp = row["amplified"]
        assert len(amp)==len(TICKS) and amp[0]==0
        assert all(isinstance(x,int) and 0<=x<=COUNT for x in [row["growth"],*amp])
        assert all((x*2>=COUNT)==(a>=10) for x,a in zip(amp,gain[:,0],strict=True))
        lines.append(f"{level:6s} initial {base[0]:.4g} {base[1]:.4g}  repeated {row['growth']}")
        for typ,seq in [("whole",whole[level]),("change",changes[level]),("x10",amp)]:
            lines.append(f"{level:6s} {typ:7s} "+" ".join(str(x) for x in seq))
        for typ,mat in [("gain",gain),("link",m)]:
            if mat.size:
                for j,cut in enumerate(("50","95")):
                    lines.append(f"{level:6s} {typ+cut:7s} "+" ".join("%.4g"%x for x in mat[:,j]))
    tiny = ("trace","tiny")
    a = all(2*out[key]["amplified"][TICKS.index(11)]>=COUNT for key in tiny)
    g = a and all(2*out[key]["growth"]>=COUNT for key in tiny)
    ok,small = whole["clean"][t],whole["small"][t]
    use = 5*min(ok,small)>=4*PAIRS and 100*(ok-small)<=2*PAIRS
    r = use and all(changes[k][t]*1000<=COUNT for k in tiny) and 20*changes["loud"][t]<=COUNT
    w = use and all(changes[k][t]*20>=COUNT for k in tiny)
    return dict(A=a,G=g,T=use,R=r,W=w)


def report(export=False):
    folder = HERE/"results"/"CAQ"
    lines = ["CAQ | Twelve quiet steps between question halves, one disturbance at 0.",
             "Keys trace 1e-7, tiny 1e-6, small .01, loud .1 in units of a full pulse.",
             "Columns after name   "+" ".join(map(str,TICKS)),
             "At 11 wait ends, at 12 final clue, at 15 ordinary answer.",
             "Whole out of 768. All other counts out of 2304. Change relative to clean.",
             "Initial absolute node RMS difference p50 p95. Gain relative to initial.",
             "Link values absolute RMS differences. Repeated x1.5 at all three intervals.",
             "Single double compare with original CAT by whole groups at 15.",""]
    decision = {}
    for n in ORDER:
        fn = f"CAQ_{n}_result.json"
        obj = load_json((WORK if export else folder)/fn)
        decision[n] = assess(n,obj,lines)
        if export:
            save_json(folder/fn,obj)
    lines.extend(["","A amplified. G repeated. T useful. R resistant. W wild."])
    for arm in "CFG":
        ds = [decision[arm+s] for s in "123"]
        for i,d in enumerate(ds,1):
            lines.append(arm+str(i)+"  "+" ".join(k+("+" if val else "-") for k,val in d.items()))
        lines.append(arm+" pass "+(" ".join(k for k in ds[0] if all(d[k] for d in ds)) or "none"))
    content = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)

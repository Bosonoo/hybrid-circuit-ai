"""CPB. Compare two questions under the same single-fact omission."""
from pathlib import Path
import numpy as np
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from chain_time_test import N
from branch_current_test import BANK,NAMES,panel,metadata,reconstruct,route

EXPECT = dict(C={"A2","A3","S2","S3","I2","W2","H"},F=set(),G=set(),P=set())


def vector(s,n):
    assert len(s)==n and re.fullmatch("[012]+",s)
    return np.frombuffer(s.encode(),np.uint8)-48


def count(z,prev,nm,k):
    d,o = int(k[0]),k[1]
    t = panel(int(nm[1]),d,o)
    reconstruct(t,d,d)
    for field,value in metadata(t).items():
        assert z[field]==prev[field]==value
    assert z["route"]==route(t,d,o)
    n = len(t.y)
    assert n==N*2**(d+1)
    answers = z["answer"]
    assert set(answers)=={"ordinary","clamp","rebuilt"}|{f"{j+1}-{b}" for j in range(d) for b in (0,1)}
    for key in ("ordinary","clamp","rebuilt"):
        assert answers[key]==prev["answer"][key]
    assert answers["clamp"]==answers["rebuilt"]
    errs = np.asarray(z["error"])
    assert errs.shape==(1+3*d,) and 0<=errs.min()<=errs.max()<.0001
    right = {name:vector(s,n)==t.y for name,s in answers.items()}
    base = right["clamp"]
    first = right["ordinary"]
    def groups(v):
        return int(v.reshape(N,-1).all(1).sum())
    if nm[0] in "FG":
        assert not errs.any() and len(set(answers.values()))==1
        assert all(s=="2"*n for s in z["win"])
    assert len(z["win"])==d
    layers = []
    for j in range(d):
        chosen = vector(z["route"][j],n)
        assert (chosen[::2]+chosen[1::2]==1).all()
        cmp = vector(z["win"][j],n)
        a,b = (right[f"{j+1}-{w}"] for w in (0,1))
        on = np.where(chosen==0,a,b)
        off = np.where(chosen==0,b,a)
        # The other question gets the SAME physical omission, hence
        # we want its off-route outcome. Two physical cuts per world.
        mate = np.arange(n)^1
        assert np.array_equal(off[mate],np.where(chosen==0,a[mate],b[mate]))
        only_on = int((~on & off[mate]).sum())
        only_off = int((on & ~off[mate]).sum())
        both = int((~on & ~off[mate]).sum())
        assert int(on.sum())+only_on+both==int(off.sum())+only_off+both==n
        weaker = (cmp!=chosen) & (cmp!=2)
        fragile = weaker & base & ~on & off
        layers.append(dict(weaker=int(weaker.sum()),fragile=int(fragile.sum()),
                           on=int(on.sum()),off=int(off.sum()),on_groups=groups(on),
                           off_groups=groups(off),only_on=only_on,only_off=only_off,both=both,
                           wins=int((cmp==chosen).sum()),ties=int((cmp==2).sum())))
    return dict(n=n,usual=int(first.sum()),base=int(base.sum()),usual_groups=groups(first),
                groups=groups(base),layers=layers,error=float(errs.max()))


def judge(r,d,live):
    n,b = r["n"],r["base"]
    a = b*100>=90*n and 100*r["groups"]>=(60 if d==2 else 40)*N
    if not live:
        return dict(A=a)
    s = a and all(100*(b-l["on"])>=15*n and 100*(l["off"]-l["on"])>=10*n for l in r["layers"])
    i = s and all(100*(b-l["off"])<=5*n for l in r["layers"])
    w = s and all(l["wins"]*100>=80*n for l in r["layers"])
    return dict(A=a,S=s,I=i,W=w)


def marks(rows,nm):
    live = nm[0] in "CP"
    out = {}
    for key in ("ASIW" if live else "A"):
        for d in (2,3):
            out[key+str(d)] = all(judge(rows[nm][str(d)+o],d,live)[key] for o in "fr")
    if live:
        out["H"] = out["S2"] and out["S3"] and all(
            100*(r["groups"]-rows[a+nm[1]][k]["groups"])>=10*N
            for k,r in rows[nm].items() for a in "CFGP" if a!=nm[0])
    return out


def digest(rows):
    lines = ["CPB | Two questions on one history, the same cut on both.",
             "Each header gives n questions, normal and clamped correct, then full groups /96, max error.",
             "Each row gives which layer and successes after removing the relevant or irrelevant term,",
             "then complete groups, then errors within the n paired tests of each identical physical cut.",
             "Paired error columns are only the on-route question wrong, only off-route wrong, both wrong.",
             "Current columns count stronger on-route current and exact ties, out of n.",
             "Descriptive addition after grading. Last two are weaker on-route current and, within those,",
             "correct under clamp and off-route cut but wrong under on-route cut. No extra marks.",
             "Three updates per layer under clamp. F G have no changing connection current.",
             "                          on  off   groups    pair errors        wins ties     weak  lost"]
    for name in NAMES:
        for k,r in rows[name].items():
            label = name+" "+k
            lines.append(f"{label}  n={r['n']:4}   {r['usual']:4} {r['base']:4}    {r['usual_groups']:2} {r['groups']:2}    {r['error']:.3g}")
            for j,val in enumerate(r["layers"]):
                def values(keys):
                    return " ".join(f"{val[t]:4}" for t in keys.split())
                lines.append(f"{label}           layer {j+1}   "+values("on off on_groups off_groups")+
                             "   "+values("only_on only_off both")+"   "+values("wins ties")+"   "+values("weaker fragile"))
    result = {n:marks(rows,n) for n in NAMES}
    for a in "CFGP":
        for m in result[a+"1"]:
            seq = "".join("P" if result[a+s][m] else "F" for s in "123")
            ok = (seq=="PPP")
            lines.append(" ".join((a,m,seq,"PASS" if ok else "FAIL","RIGHT" if ok==(m in EXPECT[a]) else "WRONG")))
    return "\n".join(lines)+"\n"


def report(export=False):
    target = HERE/"results"/"CPB"
    source = WORK if export else target
    rows = {}
    for nm in NAMES:
        fname = f"CPB_{nm}_result.json"
        obj = load_json(source/fname)
        ref = load_json(HERE/"results"/"CPD"/f"CPD_{nm}_result.json")
        assert obj["meta"]==ref["meta"] and obj["meta"]["name"]==nm
        assert set(obj["panels"])==set(ref["panels"])=={str(d)+o for d,o in BANK}
        rows[nm] = {k:count(z,ref["panels"][k],nm,k) for k,z in obj["panels"].items()}
        if export:
            save_json(target/fname,obj,compact=True)
    text = digest(rows)
    if export:
        (target/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    assert (target/"digest.txt").read_text(encoding="utf-8")==text
    print(text)


def fixture():
    for d in (2,3):
        r = dict(n=100,base=90,groups=N,layers=[dict(on=75,off=85,wins=80) for _ in range(d)])
        assert all(judge(r,d,True).values())
        last = r["layers"][-1]
        last["off"] = 84
        assert not judge(r,d,True)["S"]
        last["on"] = 74
        assert judge(r,d,True)==dict(A=True,S=True,I=False,W=True)
        last.update(wins=79,off=85)
        assert judge(r,d,True)==dict(A=True,S=True,I=True,W=False)
        last.update(on=76,off=89)
        assert not judge(r,d,True)["S"]
        assert judge(r,d,False)==dict(A=True)
    print("CPB cut, isolation and magnitude boundaries verified")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)

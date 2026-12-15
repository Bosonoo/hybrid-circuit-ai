"""CPD. Check every reconstructed choice and cross exposure with timing."""
import numpy as np
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from trace_parts_test import BANK,NAMES
from chain_time_test import N

EXPECT = dict(C={"A2","A3","M2","M3","D2"},F=set(),G=set(),P=set())


def count(z,prior,d,live):
    assert z["inputs"]==prior["inputs"] and z["gold"]==prior["gold"]
    ref = prior["answers"]
    out = z["answer"]
    assert {"ordinary","clamp","rebuilt","none"}|{f"{q}-{j}" for q in ("all",*range(1,d+1))
                                 for j in range(1,d+1)}==set(out)
    assert out["ordinary"]==ref["live-usual"]
    assert out["clamp"]==out["rebuilt"]==ref.get("clamp-usual",ref["live-usual"])
    err,rms = np.asarray(z["error"]),np.asarray(z["rms"])
    assert err.shape==(1+3*d,) and 0<=err.min()<=err.max()<.0001
    assert rms.shape==(3*d,d) and np.isfinite(rms).all() and (rms>=0.).all()
    if not live:
        assert not rms.any() and not err.any() and len(set(out.values()))==1
    else:
        assert rms.max()>0.
    gold = np.frombuffer(z["gold"].encode(),np.uint8)
    n = len(gold)
    assert n==N*2**(1+d)
    assert all(len(v)==n and re.fullmatch("[012]+",v) for v in out.values())
    ok = {k:(np.frombuffer(v.encode(),np.uint8)==gold) for k,v in out.items()}
    right = {k:int(v.sum()) for k,v in ok.items()}
    groups = {k:int(v.reshape(N,-1).all(1).sum()) for k,v in ok.items()}
    return dict(n=n,right=right,groups=groups,err=err,rms=rms)


def judge(row,d,live):
    n = row["n"]
    a,b = row["right"],row["groups"]
    baseline = a["clamp"]
    accurate = 100*baseline>=90*n and 100*b["clamp"]>=(60 if d==2 else 40)*N
    if not live:
        return dict(A=accurate)
    memory = accurate and 100*(baseline-a["none"])>=25*n
    timed = memory
    for j in range(1,d+1):
        direct = a[f"{j}-{j}"]
        timed &= 100*(baseline-direct)>=20*n
        for other in range(1,d+1):
            if j==other:
                continue
            nearest = min(a[f"{other}-{j}"],a[f"{j}-{other}"])
            timed &= (nearest-direct)*100>=10*n
    return dict(A=accurate,M=memory,D=timed)


def grade(z,n):
    live = n[0] in "CP"
    marks = {}
    for flag in ("AMD" if live else "A"):
        for d in (2,3):
            marks[flag+str(d)] = all(judge(z[n][str(d)+o],d,live)[flag] for o in "fr")
    if live:
        marks["H"] = marks["D2"] and marks["D3"] and all(
            (z[n][k]["groups"]["clamp"]-z[a+n[1]][k]["groups"]["clamp"])*100>=10*N
            for a in "CFGP" if a!=n[0] for k in z[n])
    return marks


def digest(z):
    lines = ["CPD | Withhold one component of the remembered current. n includes every switch.",
             "Usual CPX with live updates, then all fixed at query time, then without remembered current.",
             "Every rebuilt answer with updates fixed must be identical. Errors are maxima.",
             "First block sees the question and two quiet ticks. Each block has three updates.",
             "Columns are original associations in query order, independent of presentation order.",
             "Always = withhold that layer throughout. Other rows omit it during one block only.",
             "First half of each row is individual successes, second half full groups /96."]
    extra = ["CPD | RMS over all trials and receiving cells of each component of the uncut trace current.",
             "For P before multiplication by reset. No term on F G. A large current need not be essential.",
             "Steps from zero, the question. Components in query order. Last number is max reconstruction error."]
    for name in NAMES:
        for k,row in z[name].items():
            d = int(k[0])
            err = row["err"]
            r,b = row["right"],row["groups"]
            head = name+" "+k
            baselines = ["ordinary","clamp","none"]
            scores = " ".join(f"{t[s]:4}" for t in (r,b) for s in baselines)
            lines.append(f"{head}  n={row['n']:4}    {scores}   error {err[0]:.3g}  {err[1:].max():.3g}")
            for q in ("all",*range(1,d+1)):
                scores = " ".join(f"{t[f'{q}-{j}']:4}" for t in (r,b) for j in range(1,d+1))
                lines.append(head+"  "+("always " if q=="all" else f"block {q}")+"   "+scores)
            for step,v in enumerate(row["rms"]):
                extra.append(head+f"   {step}    "+" ".join(f"{x:.9f}" for x in v)+f"   {err[step+1]:.3g}")
    scores = {n:grade(z,n) for n in NAMES}
    for a in "CFGP":
        for k in scores[a+"1"]:
            seq = "".join("P" if scores[a+s][k] else "F" for s in "123")
            correct = (seq=="PPP")==(k in EXPECT[a])
            lines.append(" ".join((a,k,seq,"PASS" if seq=="PPP" else "FAIL","RIGHT" if correct else "WRONG")))
    return {"digest.txt":lines,"currents.txt":extra}


def report(export=False):
    target = HERE/"results"/"CPD"
    source = WORK if export else target
    z = {}
    for n in NAMES:
        path = f"CPD_{n}_result.json"
        obj = load_json(source/path)
        ref = load_json(HERE/"results"/"CPX"/f"CPX_{n}_result.json")
        assert obj["meta"]==ref["meta"] and obj["meta"]["name"]==n
        panels = obj["panels"]
        assert set(panels)==set(ref["panels"])=={str(d)+o for d,o in BANK}
        z[n] = {k:count(panels[k],ref["panels"][k],int(k[0]),n[0] in "CP") for k in panels}
        if export:
            save_json(target/path,obj,compact=True)
    for file,rows in digest(z).items():
        text = "\n".join(rows)+"\n"
        if export:
            (target/file).write_text(text,encoding="utf-8",newline="\n")
        assert (target/file).read_text(encoding="utf-8")==text
        if file=="digest.txt":
            print(text)


def fixture():
    for d in (2,3):
        r = dict(n=100,groups={"clamp":N},right={"clamp":95,"none":45})
        a = r["right"]
        for j in range(1,d+1):
            for k in range(1,d+1):
                a[f"{j}-{k}"] = 55 if j==k else 94
        assert all(judge(r,d,True).values())
        a["1-1"] = 75
        a["1-2"] = 85
        assert judge(r,d,True)["D"]
        a["1-2"] = 84
        assert not judge(r,d,True)["D"]
        a["1-2"],a["2-1"] = 95,84
        assert not judge(r,d,True)["D"]
        assert judge(r,d,False)=={"A":True}
    print("Matched time and layer omissions, both margins and control eligibility checked")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)

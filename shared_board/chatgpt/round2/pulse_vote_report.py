"""CPJ. Count agreement, competition and the external additive prediction separately."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from pulse_vote_test import panel,CONFIG,NAMES,N,WEIGHTS,LABELS,symbols


def additive(pure):
    # The baseline is external, computed only after the network emitted its answer.
    assert pure.shape==(3,N*3,3) and np.isfinite(pure).all()
    total = np.einsum("jk,knc->jnc",WEIGHTS,pure.astype(np.float64))
    return total.argmax(-1)


def split(raw):
    assert raw.shape==(len(LABELS),N*3) and ((raw>=0)&(raw<3)).all()
    return {k:v.reshape(N,3) for k,v in zip(LABELS,raw,strict=True)}


def masks(x,values):
    # Rows J X Y. Only J gives both weaker sources the same colour.
    table = values.reshape(N,3,-1)
    u,v = table[:,0,0],table[:,0,2]
    assert np.all(u!=v) and (table[:,0,0]==table[:,0,1]).all()
    assert (table[:,1:,0]!=table[:,1:,1]).all()
    assert (table[:,:,2]==v[:,None]).all()
    each = (np.stack([x[k] for k in "ABC"],axis=-1)==table[:,:,:3]).all((1,2))
    agree = x["AB"][:,0]==u
    high = x["hABC"][:,0]==u
    low = x["lABC"][:,0]==v
    out = dict(P=each,A=agree)
    for mode in "lph":
        left,right,both = (x[mode+k] for k in ("AC","BC","ABC"))
        lose = (left[:,0]==v)&(right[:,0]==v)
        win = both[:,0]==u
        remain = (both[:,1:]==v[:,None]).all(1)
        join = each & agree & lose & win
        selected = join & remain
        out.update({mode+k:m for k,m in zip(["W","u","v","both","J","X"],
                   [lose,win,both[:,0]==v,remain,join,selected],strict=True)})
    out["L"] = out["pX"] & high & low
    return out


def record(ref,values,data):
    assert set(data)=={"inputs","order","pure","answers"}
    assert ref["inputs"]==data["inputs"] and ref["order"]==data["order"]
    assert set(data["answers"])==set(LABELS)
    scores = np.array(data["pure"],np.float32)
    linear = additive(scores)
    actual = np.stack([np.frombuffer(data["answers"][k].encode(),np.uint8)-48 for k in LABELS])
    assert np.array_equal(actual[:3],linear[:3])
    a,b = split(actual),split(linear)
    test,control = masks(a,values),masks(b,values)
    assert (test["P"]==control["P"]).all()
    details = []
    for ratio in "lph":
        pick = ratio+"ABC"
        diff = (a[pick]!=b[pick])
        details.append([int(diff[:,0].sum()),int(diff.sum()),
                        int((test[ratio+"X"] & ~control[ratio+"X"]).sum()),
                        int((~test[ratio+"X"] & control[ratio+"X"]).sum())])
    return dict(ordinary={k:int(v.sum()) for k,v in test.items()},
                additive={k:int(v.sum()) for k,v in control.items()},compare=details,
                diff=int((actual!=linear).sum()))


def grade(z,n,k):
    r = z[n][k]["ordinary"]
    def ok(key,cut):
        return r[key]*100>=cut*N
    p = ok("P",75)
    a,w = p and ok("A",80),p and ok("pW",60)
    j = a and w and ok("pJ",40)
    x = j and ok("pX",30)
    h = x and all(100*(r["pX"]-z[peer+n[1]][k]["ordinary"]["pX"])>=10*N
                  for peer in "CFGP" if peer!=n[0])
    return dict(P=p,A=a,W=w,J=j,X=x,L=x and ok("L",25),H=h)


def verdicts(z):
    rows = []
    tests = {(n,k):grade(z,n,k) for k in CONFIG for n in NAMES}
    for arm in "CFGP":
        for k in CONFIG:
            want = ("PAW" if k in "SDR" else "PA") if arm=="C" else ""
            for key in "PAWJXLH":
                seq = "".join("P" if tests[arm+s,k][key] else "F" for s in "123")
                correct = (seq=="PPP")==(key in want)
                rows.append(" ".join((arm,k,key,seq,"PASS" if seq=="PPP" else "FAIL",
                                      "RIGHT" if correct else "WRONG")))
    return rows


def digest(z):
    rows = ["CPJ | 192 worlds per row. S direct. D/R forward/reverse. T/U also balance colour counts.",
            "J case A B agree. X and Y cases disagree. All choices made after five blank steps.",
            "P all nine single choices right. A both weak alone vote u in J. W loud v wins both duels.",
            "u and v = choices on all three signals in J. Both = v on X and Y. J = P A W u together.",
            "X = J plus Both. L = X plus v for low and u for high strength on the J case.",
            "Only 0.65 scored. Sum is a post hoc calculation, not part of the model.",
            "run set type    P   A   W   u   v both   J   X   L"]
    details = ["CPJ | All conditions. Blanks of five on every arm. Diff J /192 and all /576",
               "count three-signal disagreements with additive. Alone shows exclusive X wins either way.",
               "Last is the number of differing choices across all strengths and queries /7488.",
               "run set ratio  W   u   v both  J   X    W   u   v both  J   X  diffJ all aloneNet aloneSum total",
               "               simultaneous           summed after reading"]
    for n in NAMES:
        for k in CONFIG:
            m = z[n][k]
            for label,code in (("ordinary","net"),("additive","sum")):
                r = m[label]
                row = [r[x] for x in ["P","A","pW","pu","pv","pboth","pJ","pX","L"]]
                rows.append(f"{n}   {k}   {code}  "+" ".join(f"{v:3}" for v in row))
            for i,ratio in enumerate("lph"):
                numbers = [m[task][ratio+x] for task in ("ordinary","additive") for x in ("W","u","v","both","J","X")]
                raw = " ".join(f"{v:3}" for v in numbers)
                compare = " ".join(f"{v:5}" for v in [*m["compare"][i],m["diff"]])
                details.append(f"{n}   {k}  {(0.4,0.65,0.8)[i]:.2f}  {raw} {compare}")
    rows += ["Marks by seed on actual outputs only."]+verdicts(z)
    return {"digest.txt":rows,"ratios.txt":details}

def report(export=False):
    target = HERE/"results"/"CPJ"
    source = WORK if export else target
    z = {}
    for seed in "123":
        refs = {k:panel(int(seed),k)[2:] for k in CONFIG}
        for a in "CFGP":
            n = a+seed
            path = f"CPJ_{n}_result.json"
            data = load_json(source/path)
            parent = load_json(HERE/"results"/"CP1"/f"CP1_{n}_result.json")["meta"]
            assert data["meta"]==parent and parent["name"]==n and set(data["panels"])==set(CONFIG)
            z[n] = {k:record(*ref,data["panels"][k]) for k,ref in refs.items()}
            if export:
                save_json(target/path,data,compact=True)
    for file,rows in digest(z).items():
        text = "\n".join(rows)+"\n"
        if export:
            (target/file).write_text(text,encoding="utf-8",newline="\n")
        assert (target/file).read_text(encoding="utf-8")==text
    print("\n".join(verdicts(z)))


def fixture():
    z = {n:{} for n in NAMES}
    for k in CONFIG:
        _,_,ref,values = panel(1,k)
        true = np.eye(3,dtype=np.float32)[values[:,:3]].transpose(1,0,2)
        for name in NAMES:
            p = true if name[0]=="C" else np.zeros_like(true)
            row = dict(**ref,pure=p.tolist(),answers={k:symbols(r) for k,r in zip(LABELS,additive(p))})
            z[name][k] = record(ref,values,row)
            assert z[name][k]["diff"]==0
            if name[0]=="C":
                g = z[name][k]["ordinary"]
                assert g["lX"]==0 and g["pX"]==g["hX"]==N
    assert all(grade(z,"C1","T").values()) and not any(grade(z,"F2","D").values())
    assert "C U X PPP PASS WRONG" in verdicts(z)
    z["C1"]["R"]["ordinary"]["pX"] = 57
    assert not grade(z,"C1","R")["X"] and grade(z,"C1","R")["J"]
    assert "C R X FPP FAIL RIGHT" in verdicts(z)
    assert len(verdicts(z))==140
    print("Exact linear voter, weaker and stronger controls, conjunction and boundaries checked")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)

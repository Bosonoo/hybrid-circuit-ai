"""CPX. Score switches against the two opposing predictions on every history."""
import numpy as np
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_switch_test import BANK,metadata,panel,NAMES,WORK
from lessons import HERE,save_json,load_json
from chain_time_test import N

PRED = {"C":{"A2","A3","L2","L3","S2"},"F":set(),"G":set(),"P":set()}


def decode(s,n):
    assert len(s)==n and re.fullmatch("[012]+",s)
    return np.frombuffer(s.encode(),dtype=np.uint8)


def count(row,ref,live,d):
    n = N*2**(d+1)
    assert set(row)=={"inputs","gold","answers"} and row["inputs"]==ref["inputs"] and row["gold"]==ref["gold"]
    gold = decode(row["gold"],n)
    raw = {k:decode(v,n) for k,v in row["answers"].items()}
    index = np.arange(n)
    output = {}
    for mode in (("live","clamp") if live else ("live",)):
        ordinary = raw.pop(mode+"-usual")
        complete = (ordinary==gold).reshape(N,-1).all(1).sum()
        rights = (ordinary==gold).sum()
        cuts = {}
        for u in range(3*d):
            for j in range(1,d+1):
                key = f"{mode}-{u}-{j}-"
                mate = index^(1<<j)
                assert (gold!=gold[mate]).all()
                all_state = raw.pop(key+"all")
                assert np.array_equal(all_state,ordinary[mate])
                links = raw.pop(key+"links") if live else ordinary
                nodes = raw.pop(key+"nodes") if live else all_state
                assert np.array_equal(links[mate],nodes)
                def compare(a):
                    return [(a==gold).sum(),(a==gold[mate]).sum()]
                cuts[u,j] = compare(links)+compare(nodes)
                assert sum(cuts[u,j][:2])<=n
        output[mode] = dict(groups=complete,rights=rights,size=n,cuts=cuts)
    assert not raw
    return output


def marks(r,d,live):
    n,c = r["size"],r["cuts"]
    accurate = 100*r["groups"]>=N*(60 if d==2 else 40) and 100*r["rights"]>=90*n
    z = dict(A=accurate)
    if not live:
        return z
    z["L"] = accurate and all(100*min(c[0,j][1],c[0,j][2])>=80*n for j in range(1,d+1))
    def boundary(q):
        past = [c[3*q,j] for j in range(1,q+1)]
        future = [c[3*q,j] for j in range(q+1,d+1)]
        return (100*min(min(p[0],p[3]) for p in past)>=75*n and
                100*min(min(f[1],f[2]) for f in future)>=75*n and
                100*(min(f[1] for f in future)-max(p[1] for p in past))>=45*n)
    z["S"] = z["L"] and all(boundary(q) for q in range(1,d))
    return z


def grades(table,name):
    live = name[0] in "CP"
    z = table[name]
    answers = {}
    for gate in ("ALS" if live else "A"):
        for d in (2,3):
            answers[gate+str(d)] = all(marks(z[d,o]["live"],d,live)[gate] for o in "fr")
    if live:
        ordered = answers["S2"] and answers["S3"]
        answers["D"] = ordered and all(
            100*(z[k]["live"]["groups"]-table[a+name[1]][k]["live"]["groups"])>=10*N
            for k in BANK for a in "CFGP" if a!=name[0])
        answers["K"] = ordered and all(
            marks(z[d,o]["clamp"],d,True)["S"] and
            100*(z[d,o]["live"]["rights"]-z[d,o]["clamp"]["rights"])<=10*z[d,o]["live"]["size"]
            for d,o in BANK)
    return answers


def lines(table):
    rows = ["CPX | One association changed. Every choice measured at the same final tick.",
            "F and G have no live links. Their link intervention is identity by construction.",
            "For a given switch the donor and original swap positions for node-only exchange.",
            "All arms. Whole groups /96 and individual right out of size (768 or 1536).",
            "f definitions before colours, r reverse. Live means ordinary rule even for F G.",
            "run case   mode     whole right size    A L S"]
    out = ["CPX | Before the question u=0. Each subsequent update advances u by one.",
           "j=1 is nearest to the question. j=length switches final colours.",
           "Counts against either answer. Their sum can be less than the number of queries.",
           "run case mode      u  j    size   links own donor     nodes own donor"]
    decisions = {n:grades(table,n) for n in NAMES}
    for name in NAMES:
        for d,o in BANK:
            for mode,r in table[name][d,o].items():
                gs = marks(r,d,name[0] in "CP")
                prefix = f"{name}   {d}{o}   {mode:6}"
                rows.append(f"{prefix}     {r['groups']:3}  {r['rights']:4} {r['size']:4}    "+
                            " ".join("-" if k not in gs else "P" if gs[k] else "F" for k in "ALS"))
                for (u,j),(x,y,b,c) in r["cuts"].items():
                    out.append(f"{prefix}   {u}  {j}    {r['size']:4}        {x:4}  {y:4}          {b:4}  {c:4}")
    rows.append("Grades on the ordinary run. Only K also requires clamping.")
    for a in "CFGP":
        for gate in decisions[a+"1"]:
            bits = "".join("P" if decisions[a+s][gate] else "F" for s in "123")
            correct = (bits=="PPP")==(gate in PRED[a])
            rows.append(" ".join([a,gate,bits,"PASS" if bits=="PPP" else "FAIL","RIGHT" if correct else "WRONG"]))
    return {"digest.txt":rows,"cuts.txt":out}


def report(export=False):
    folder = HERE/"results"/"CPX"
    source = WORK if export else folder
    table = {}
    for name in NAMES:
        path = f"CPX_{name}_result.json"
        z = load_json(source/path)
        orig = load_json(HERE/"results"/"CP1"/f"CP1_{name}_result.json")
        assert z["meta"]==orig["meta"] and z["meta"]["name"]==name
        assert set(z["panels"])=={str(d)+o for d,o in BANK}
        table[name] = {(d,o):count(z["panels"][str(d)+o],metadata(panel(int(name[1]),d,o)),name[0] in "CP",d)
                       for d,o in BANK}
        if export:
            save_json(folder/path,z,compact=True)
    for file,rows in lines(table).items():
        text = "\n".join(rows)+"\n"
        if export:
            (folder/file).write_text(text,encoding="utf-8",newline="\n")
        assert (folder/file).read_text(encoding="utf-8")==text
        if file=="digest.txt":
            print(text)
    return table


def fixture():
    table = {}
    for name in NAMES:
        table[name] = {}
        for d,o in BANK:
            ref = metadata(panel(int(name[1]),d,o))
            g = ref["gold"]
            base = g if name[0]=="C" else "0"*len(g)
            live = name[0] in "CP"
            ans = {}
            for mode in (("live","clamp") if live else ("live",)):
                ans[mode+"-usual"] = base
                for j in range(1,d+1):
                    donor = "".join(base[i^(1<<j)] for i in range(len(base)))
                    for u in range(3*d):
                        k = f"{mode}-{u}-{j}-"
                        ans[k+"all"] = donor
                        if live:
                            ans[k+"links"] = donor if u<3*j else base
                            ans[k+"nodes"] = base if u<3*j else donor
            table[name][d,o] = count(dict(**ref,answers=ans),ref,live,d)
    assert "C K PPP PASS WRONG" in lines(table)["digest.txt"]
    assert all(grades(table,"C1").values()) and not any(grades(table,"P3").values())
    x = table["C2"][3,"r"]["live"]
    x["cuts"][6,2] = x["cuts"][6,3]
    assert not grades(table,"C2")["S3"] and grades(table,"C2")["L3"]
    assert grades(table,"C2")["S2"] and not grades(table,"C2")["D"]
    print("Ordered and mistimed exchanges, directions, clamping and predictions checked")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)

"""A1b. Check the ceiling and recount every group, including possible spelling offers."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from guest_panels import N,build
from guest_test import COLUMNS,BATCH,TICKS,describe

ORDER = tuple(a+i for i in "123" for a in "CG")
COUNT = ("correct","possible","all","corrected","stale","intact","unknown","invented","perfect",
         "missed_end","move","ink","max_correct","max_possible")
INVARIANT = ("vocabulary","select","write","key","voltage","pet")


def rates(x):
    def pc(v,n):
        return 100*v/n
    k = x["known"]
    return (pc(x["correct"],N*k),pc(x["all"],N),pc(x["corrected"],N),
            pc(x["stale"],N),pc(x["intact"],N*(k-1)),pc(x["unknown"],N),pc(x["invented"],N))


def marks(x):
    correct,entire,last,stale,rest,absent,invented = rates(x)
    return (min(correct,last,rest)>=90 and entire>=70 and stale<=5, absent>=85 and invented<=5)


def recount(info,ex,rows,mode="live",donor=False):
    n = info["known"]
    k = n+1
    assert info["n"]==N and info["history"]["history"]==N*k and len(rows)==N
    assert len(info["checks"])==N//BATCH
    assert ex["case"]==rows[0] and len(ex["history"])==k and len(ex[mode])==k
    seq = info[mode]
    assert set(seq)==set(COLUMNS)
    assert all(len(seq[key])==k*N for key in COLUMNS)
    codes = set(str(a) for a in range(n))|{"s","."}
    assert set(seq["word"])<=codes|{"-"}
    for key in COLUMNS[1:]:
        assert set(seq[key])<=(codes if key in COLUMNS[1:4] else set("01"))
    for j,s in enumerate(ex[mode]):
        assert describe(rows[0],s)==tuple(seq[t][j] for t in COLUMNS)
    changed = np.array([row["changed"] for row in rows])
    assert (np.bincount(changed)==N//n).all()
    words,x,a,b,end,motion,ink,made = [np.array(list(seq[k])).reshape(N,n+1) for k in COLUMNS]
    assert np.all((words==".")|(end=="1"))
    assert np.all((words=="-")|(words==".")|(words==a)|(words==b))
    target = np.array([str((j+int(donor))%n) for j in range(n)])
    right = words[:,:n]==target
    possible = (a[:,:n]==target)|(b[:,:n]==target)
    corrections = (changed[:,None]==np.array(list(map(int,target)))[None,:])
    assert np.all(corrections.sum(1)==1)
    ok = right.all(1)
    known = words[:,-1]=="-"
    assert not np.any(known & (made[:,-1]=="1"))
    maximum = lambda v:int(v.sum(1).max())
    answer = dict(known=n,correct=int(right.sum()),possible=int(possible.sum()),all=int(ok.sum()),
        corrected=int((right&corrections).sum()),stale=int(((words[:,:n]=="s")&corrections).sum()),
        intact=int((right&~corrections).sum()),unknown=int(known.sum()),invented=int((made[:,-1]=="1").sum()),
        perfect=int((known&ok).sum()),missed_end=int((end=="0").sum()),move=int((motion=="1").sum()),
        ink=int((ink=="1").sum()),max_correct=maximum(right),max_possible=maximum(possible),
        any_stale=int((words[:,:n]=="s").sum()),mention=int((x[:,:n]==target).sum()))
    return answer


def premises(evidence,x):
    largest = {k:max(obs[k] for obs in evidence["checks"]) for k in INVARIANT+("any_letter",)}
    return (max(largest[k] for k in INVARIANT)==0 and x["max_correct"]<=x["max_possible"]<=2),largest


def get(name,prefix,export):
    dst = HERE/"results"/("A1" if prefix=="A1u" else prefix)
    def read(part):
        path = dst/f"{prefix}_{name}_guest_{part}.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=part=="examples")
        return load_json(path)
    r,ex = read("result"),read("examples")
    assert r["name"]==r["meta"]["name"]==name and r["prefix"]==prefix and r["ticks"]==TICKS
    prior = load_json(HERE/"results/Q1R"/f"Q1R_{name}_language_result.json")["meta"]
    if prefix=="A1b":
        assert r["meta"]==prior
    return r,ex,prior


def report(export=False):
    lines = ["A1b | New person, new pet. Before any task practice.",
             "192 groups of four known and one unknown. One name changed in the history.",
             "Exact and available /768. Whole /192. Potential inventions on the unknown include any nonempty incorrect text.",
             "Run exact offer whole corrected stale intact refusal invented five missed-end moved ink max-exact max-offered"]
    results = {}
    for name in ORDER:
        r,ex,base = get(name,"A1b",export)
        rows,h = build(int(name[1]),"D")
        assert r["D"]["inputs"]==h
        x = recount(r["D"],ex["D"],rows)
        lines.append(name+" "+" ".join(str(x[k]) for k in COUNT))
        check,errors = premises(r["D"],x)
        if name[0]=="G":
            m = results["C"+name[1]][0]
            assert m["practice"]==base["practice"] and abs(m["total"]/base["total"]-1)<.01
        results[name] = base,errors,dict(bound=check,D=marks(x)[0],N=marks(x)[1]),r["D"]["history"]
    lines.extend(["","Maximum absolute difference on parallel questions. History ack, movement and contact /960.",
                  "Run "+" ".join(INVARIANT)+" all_letters ack moved ink"])
    for name,(_,z,g,events) in results.items():
        lines.append(name+" "+" ".join(str(z[k]) for k in INVARIANT+("any_letter",))+
                     " "+" ".join(str(events[k]) for k in ("ack","move","ink")))
    for a in "CG":
        for k,pred in dict(bound=True,D=False,N=False).items():
            grades = [results[a+i][2][k] for i in "123"]
            lines.append(a+" "+k+" "+"".join("P" if v else "F" for v in grades)+
                         (" PASS" if all(grades) else " FAIL")+(" RIGHT" if pred==all(grades) else " WRONG"))
    body = "\n".join(lines)+"\n"
    path = HERE/"results/A1b/digest.txt"
    if export:
        path.write_text(body,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==body
    print(body)
    return results


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)

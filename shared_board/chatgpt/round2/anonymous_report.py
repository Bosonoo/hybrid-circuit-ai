"""TA. Verify the matrix exchange counts and the counterbalanced scores."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from anonymous_test import SALT,LABELS,signature,vectors,anonymous
from project_report import ORDER
from lessons import WORK,HERE,load_json,save_json
from assess import names

PROMPTS = "01183d00ff3a1d9e809172b8a0cd804b"
EXPECT = {a:dict(C=a=="C",F=False,D=False,M=False) for a in "CG"}


def score(row,n,m):
    def values(k):
        data = row[k]
        assert set(data)<=set("01") and len(data)==2*n
        return np.fromiter(map(int,data),dtype=bool)
    def numbers(k):
        v = np.array(row[k])
        assert v.shape==(2*m,) and np.isfinite(v).all() and (v<=1.e-4).all()
        return v.reshape(2,m)
    topic,reverse,ok = [values(k) for k in ("topic","other","done")]
    matched = topic&~reverse&ok
    donor = reverse&~topic&ok
    d = (numbers("own")-numbers("other_score")).sum(0)
    return dict(n=2*n,right=int(matched.sum()),donor=int(donor.sum()),end=int(ok.sum()),
                pair=int((matched[:n]&matched[n:]).sum()),m=m,
                correct=int((d>.0001).sum()),opposite=int((d<-.0001).sum()),
                ties=int((np.abs(d)<=.0001).sum()),median=float(np.median(d)),first=float(d[0]))


def grade(scores):
    def get(k,metric):
        return sum(s[k][metric] for s in scores)
    n,good = get("N","n"),get("N","right")
    def attribution(a,b):
        return (2*good>=n and
                all(5*get(k,"donor")>=4*good and 5*get(k,"right")<=good for k in ("A",a)) and
                all(100*(good-get(k,"right"))<=5*n for k in ("V",b)))
    test = all(row["N"]["m"]>=50 and 5*row["N"]["correct"]>=3*row["N"]["m"]
               and row["N"]["median"]>0 for row in scores)
    carry = test and all(5*row[k]["opposite"]>=3*row[k]["m"] for row in scores for k in "AF")
    carry &= all(100*row[k]["correct"]>=55*row[k]["m"] for row in scores for k in "LV")
    return dict(C=attribution("L","F"),F=attribution("F","L"),D=test,M=carry)


def report(export=False):
    folder = HERE/"results"/"TA"
    def take(key):
        path = folder/f"TA_{key}.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        return load_json(path)
    rows = take("prompts")
    paired,y = vectors(rows)
    n,m = len(rows),len(y)//2
    assert n==109 and signature(rows)==PROMPTS and m==44
    assert sum(x["repeated"] for x in rows)==6
    first = int(y[0])
    for i,row in enumerate(rows):
        both = row["both"]
        for j,x in enumerate(both):
            z = dict(words=x["words"],answer=x["reference"],follow=row["question"])
            assert anonymous(z,both[1-j])==x["stripped"]
            if row["eligible"]:
                assert x["stripped"] and not any(names(x["stripped"],t) for t in both)
    lines = ["TA | 109 pairs per opening, 6 repeat TH subject pairings. 218 individual follow-ups per row.",
             "Content test only 44 qualifying pairs, below the 50 required. D and M cannot pass.",
             "N live, L letter columns swapped, F all other columns, A all columns, V language voltage.",
             "Content match compares the paired log likelihoods of the name-free reference answers.",
             "Differences within 0.0001 are ties. Median and first difference in natural log units.",
             "Run intro edit   right donor pairs end   match reverse tie     median       first"]
    results = {}
    for name in ORDER:
        z = take(name+"_result")
        source = load_json(HERE/"results"/"I1R"/f"I1R_{name}_language_result.json")
        assert z["name"]==name and z["source"]=="I1R" and z["meta"]==source["meta"]
        assert z["inputs"]==PROMPTS and z["salt"]==SALT and z["started"]<=z["ended"]
        if name[0]=="G":
            twin = results["C"+name[1]][0]["meta"]
            assert twin["practice"]==z["meta"]["practice"]
            assert all(abs(twin[k]/z["meta"][k]-1.)<.01 for k in ("total","trainable"))
        assert len(z["examples"])==len(z["measure"])==2
        summary = []
        for l,(entries,example) in enumerate(zip(z["measure"],z["examples"])):
            summary.append({})
            for k in LABELS:
                rec = entries[k]
                assert len(example)==2
                for j,idx in enumerate((first,n+first)):
                    ex = example[j]
                    assert ex["index"]==first and ex["opening"]==paired[idx]["first"][l]
                    text,ok = ex["outputs"][k]
                    assert ok==bool(int(rec["done"][idx]))
                    assert names(text,paired[idx])==bool(int(rec["topic"][idx]))
                summary[-1][k] = x = score(rec,n,m)
                keys = ("right","donor","pair","end","correct","opposite","ties")
                lines.append(f"{name}    {l+1}   {k}     "+" ".join(f"{x[b]:4}" for b in keys)+
                             f"   {x['median']:11.5f} {x['first']:11.5f}")
        results[name] = z,summary,grade(summary)
    for arm,pred in EXPECT.items():
        for k,expected in pred.items():
            flags = [results[arm+s][-1][k] for s in "123"]
            state = " RIGHT" if all(flags)==expected else " WRONG"
            if k in "DM" and m<50:
                state = " UNDERPOWERED, predicted fail, no claim of prediction success"
            lines.append(f"{arm} {k} "+"".join("P" if v else "F" for v in flags)+
                         (" PASS" if all(flags) else " FAIL")+state)
    content = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return results


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    opt = ap.parse_args()
    report(opt.export)

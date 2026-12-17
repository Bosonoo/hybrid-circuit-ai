"""R3HEAR. Portable reproduction of the supplied exploratory JEPA diagnostic.

Python 3.9+ and NumPy. No network, GPU, other files or trained weights
required for the embedded probe. The optional recount reads the original
public tables. Operation labels and terminal arity are privileged here.
Snapshot e62350d86118d14f0f004848f5b44e5ffbef87d0 on chatgpt-v1.
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean
import numpy as np

SETS=("practice","development","transfer","distinct")
EMBEDDED=[ [
    ["go","{} leads to {}."],
    ["go","{} points to {}."],
    ["go","from {} go to {}."],
    ["go","go from {} to {}."],
    ["back","{} follows {}."],
    ["back","{} comes after {}."],
    ["back","to {} go from {}."],
    ["back","go to {} from {}."],
    ["plus","{} also leads to {}."],
    ["plus","{} also points to {}."],
    ["plus","from {} also go to {}."],
    ["plus","also go from {} to {}."],
    ["other","{} also follows {}."],
    ["other","{} also comes after {}."],
    ["other","to {} also go from {}."],
    ["other","also go to {} from {}."],
    ["ignore","ignore {} and {}."],
    ["ignore","do not link {} to {}."],
    ["ignore","never mind {} and {}."],
    ["ignore","skip {} and {}."],
    ["ignore","imagine {} leads to {}."],
    ["ignore","suppose {} follows {}."],
    ["begin","consider {}."],
    ["begin","begin with {}."],
    ["begin","take the clue {}."],
    ["begin","start with {}."],
    ["join","and {}."],
    ["join","combine with {}."],
    ["join","also consider {}."],
    ["join","add the clue {}."],
    ["change","instead follow {}."],
    ["change","switch to {}."],
    ["change","forget that and follow {}."],
    ["change","replace it with {}."],
    ["single","follow {}."],
    ["single","where is {}?"],
    ["single","find {}."],
    ["single","trace from {}."],
], [
    ["go","{} leads straight to {}."],
    ["go","now {} points to {}."],
    ["go","from {} go straight to {}."],
    ["go","kindly go from {} to {}."],
    ["back","{} directly follows {}."],
    ["back","{} comes right after {}."],
    ["back","to {} please go from {}."],
    ["back","kindly go to {} from {}."],
    ["plus","{} also leads straight to {}."],
    ["plus","now {} also points to {}."],
    ["plus","from {} also go straight to {}."],
    ["plus","kindly also go from {} to {}."],
    ["other","{} also directly follows {}."],
    ["other","{} also comes right after {}."],
    ["other","to {} also go straight from {}."],
    ["other","kindly also go to {} from {}."],
    ["ignore","ignore both {} and {}."],
    ["ignore","do not link {} with {}."],
    ["ignore","never mind both {} and {}."],
    ["ignore","please skip {} and {}."],
    ["ignore","imagine {} points to {}."],
    ["ignore","suppose {} comes after {}."],
    ["begin","kindly consider {}."],
    ["begin","now begin with {}."],
    ["begin","take this clue {}."],
    ["begin","please start with {}."],
    ["join","and now {}."],
    ["join","combine that with {}."],
    ["join","also consider this {}."],
    ["join","add this clue {}."],
    ["change","instead please follow {}."],
    ["change","now switch to {}."],
    ["change","forget that and just follow {}."],
    ["change","replace that with {}."],
    ["single","kindly follow {}."],
    ["single","please find {}."],
    ["single","can you find {}?"],
    ["single","trace it from {}."],
], [
    ["go","{} plainly points to {}."],
    ["go","from {} head to {}."],
    ["go","from {} directly go to {}."],
    ["go","go immediately from {} towards {}."],
    ["back","directly to {} go from {}."],
    ["back","{} clearly follows {}."],
    ["back","{} comes immediately after {}."],
    ["back","go directly to {} from {}."],
    ["plus","{} also plainly points to {}."],
    ["plus","from {} also head to {}."],
    ["plus","from {} also directly go to {}."],
    ["plus","also go immediately from {} towards {}."],
    ["other","directly to {} also go from {}."],
    ["other","{} also clearly follows {}."],
    ["other","{} also comes immediately after {}."],
    ["other","also go directly to {} from {}."],
    ["ignore","briefly ignore {} and {}."],
    ["ignore","do not link {} with that {}."],
    ["ignore","never mind those {} and {}."],
    ["ignore","skip over {} and {}."],
    ["ignore","imagine {} leads directly to {}."],
    ["ignore","suppose {} directly follows {}."],
    ["begin","first consider {}."],
    ["begin","start off with {}."],
    ["begin","begin right here with {}."],
    ["begin","consider the clue {}."],
    ["join","add that clue {}."],
    ["join","and consider {}."],
    ["join","combine it with {}."],
    ["join","consider also {}."],
    ["change","switch immediately to {}."],
    ["change","please instead follow {}."],
    ["change","replace the clue with {}."],
    ["change","forget it and follow {}."],
    ["single","find me {}."],
    ["single","please trace from {}."],
    ["single","where exactly is {}?"],
    ["single","simply follow {}."],
], [
    ["go","{} points to the {}."],
    ["go","from the {} go to {}."],
    ["go","from {} go to the {}."],
    ["go","go from {} to this {}."],
    ["back","{} follows the {}."],
    ["back","{} comes after that {}."],
    ["back","go to the {} from {}."],
    ["back","to {} go from the {}."],
    ["plus","{} also points to the {}."],
    ["plus","from the {} also go to {}."],
    ["plus","from {} also go to the {}."],
    ["plus","also go from {} to this {}."],
    ["other","{} also follows the {}."],
    ["other","{} also comes after that {}."],
    ["other","also go to the {} from {}."],
    ["other","to {} also go from the {}."],
    ["ignore","ignore the link from {} to {}."],
    ["ignore","do not go from {} to {}."],
    ["ignore","never mind the link from {} to {}."],
    ["ignore","skip the link from {} to {}."],
    ["ignore","imagine {} follows {}."],
    ["ignore","suppose {} leads to {}."],
    ["begin","first consider this {}."],
    ["begin","start with that {}."],
    ["begin","begin with the clue {}."],
    ["begin","consider the first clue {}."],
    ["join","add that second clue {}."],
    ["join","combine with this {}."],
    ["join","and consider the clue {}."],
    ["join","also take the clue {}."],
    ["change","switch instead to {}."],
    ["change","instead follow this {}."],
    ["change","replace this clue with {}."],
    ["change","forget it and instead follow {}."],
    ["single","follow the clue {}."],
    ["single","where is the {}?"],
    ["single","find this {}."],
    ["single","trace from that {}."],
] ]


def tokens(s):
    return re.findall("[a-z']+",s.lower())


def vocabulary(train):
    names={p+t for i,p in enumerate("da wu me ki so la fo nu".split())
           for j,t in enumerate("xbtgfkzp") if (i+j)%4}
    return names.union(tokens("this is meet "+" ".join(fmt for _,fmt in train)))


def fields(sentence,known):
    # Before learned compression. Identify the productive three-letter
    # terminals by their practice prefix and suffix frequencies.
    words=tokens(sentence)
    assert 1<=len(words)<=10 and max(map(len,words))<=12
    three=[w for w in known if len(w)==3]
    left=Counter(w[:2] for w in three)
    right=Counter(w[-1] for w in three)
    operands=[]
    counts=Counter()
    for j,word in enumerate(words):
        if len(word)==3 and left[word[:2]]>=4 and right[word[-1]]>=4:
            operands.append((j,word))
        elif word in known:
            counts[len(operands),word]+=1
            counts[3,word]+=1
    return sentence.strip().lower()[-20:].rjust(20),operands,counts


def probe(lines,arity,x,penalty=1.):
    """Stratify by the recovered arity. Count ties as errors."""
    labels=np.array([q[1] for q in lines])
    split=np.array([q[0] for q in lines])
    results=[dict() for _ in range(4)]
    for n in (1,2):
        fit=(arity==n)&(split==0)
        a=x[fit].astype(np.float64)
        names=np.unique(labels[fit])
        b=(names[None]==labels[fit,None]).astype(np.float64)
        weights=a.T @ np.linalg.solve(a @ a.T+penalty*np.eye(len(a)),b)
        active=(a!=0).any(0)
        for i in np.where(arity==n)[0]:
            q=x[i].astype(np.float64)
            prediction=q @ weights
            best=np.flatnonzero(np.abs(prediction-prediction.max())<=1.e-9)
            label=str(names[best[0]]) if len(best)==1 else "tie"
            hit=np.equal(q,a)
            results[split[i]][i]=dict(correct=int(label==labels[i]),predicted=label,
                       match=int(hit.all(1).any()),seen=int(hit[:,active].all(1).any()))
    return results


def total(r,i):
    batch=list(r[i].values())
    n=len(batch)
    assert n==38
    fresh=[a["correct"] for a in batch if not a["seen"]]
    return (sum(a["correct"] for a in batch),sum(a["match"] for a in batch),
            n-len(fresh),sum(fresh),len(fresh))


def classify(blocks,add):
    known=vocabulary(blocks[0])
    cols=[(i,w) for i in range(4) for w in sorted(known)]
    lines=[(i,role,fmt) for i,block in enumerate(blocks) for role,fmt in block]
    sample=[fields(fmt.format("dax","wux"),known) for _,_,fmt in lines]
    n=np.array([len(v[1]) for v in sample])
    assert all(num==fmt.count("{}") in (1,2) for num,(_,_,fmt) in zip(n,lines))
    x=np.array([[r[2][k] for k in cols] for r in sample],dtype=float)
    a,b=(fields(v+" the link from dax to wux.",known) for v in ("accept","reject"))
    assert a==b and a[1]==[(4,"dax"),(6,"wux")]
    add("constructed","accept vs reject","same structural inputs",1,1)
    for i,name in enumerate(SETS[1:],1):
        for strength in (.1,.5,1.,2.,10.):
            t,m,s,v,k=total(probe(lines,n,x,strength),i)
            add("label probe",name,"all ridge="+format(strength,"g"),t,38)
            if strength==1.:
                add("overlap",name,"full count matches",m,38)
                add("overlap",name,"matches on training-active columns",s,38)
                add("label probe",name,"novel on training-active columns",v,k)
        t=total(probe(lines,n,x[:,3*x.shape[1]//4:]),i)[0]
        add("label probe",name,"global ridge=1",t,38)


def recount(root,add):
    def panel(name,file="per_panel"):
        with (root/name/(file+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    xr=panel("R3XR")
    for group in "CG":
        for i,name in enumerate(SETS):
            for depth in (1,4):
                data=[r for r in xr if r["family"]==group and int(r["depth"])==depth and int(r["fresh"])==i]
                what=f"{group} {name} depth {depth}"
                add("R3XR",what,"mean pair_point (%)",mean(float(r["pair_point"]) for r in data),len(data))
                add("R3XR",what,"panels passed",sum(int(r["passed"]) for r in data),len(data))
    old=panel("R3TRD")
    for i in (1,2):
        for seed in "123":
            for lab,code in zip(("raw","nouns","freeze","rate"),("000","100","010","001")):
                z=[float(r["individual"]) for r in old if r["seed"]==seed and r["family"]=="C"
                   and int(r["fresh"])==i and (r["hint"]+r["keep"]+r["full"])==code]
                add("R3TRD","C"+seed+" "+SETS[i],lab+" individual (%)",mean(z),len(z))
    errors=[r for r in panel("R3YR","errors") if r["model"]=="CY" and r["site"].endswith("_title")]
    for phrase,size in Counter(r["raw"] for r in errors).most_common():
        add("R3YR",phrase,"CY title logged errors",size,len(errors))
    ex=[r for r in errors if r["raw"]=="Tell me what I called them."]
    add("R3YR","Tell me…","rewritten as name is Them",sum(r["heard"].endswith("name is Them.") for r in ex),len(ex))
    row,=[r for r in panel("R3O") if (r["model"],r["seed"],r["salt"],r["style"])==("C","2","187987","closed")]
    for measure in ("start","finished","coverage1","stray1","success1"):
        add("R3O","C2 salt 187987 closed",measure+" (%)",float(row[measure]),1)


def report(root=None):
    blocks=EMBEDDED
    if root is not None:
        raw=json.loads((root/"R3XR"/"cue_overlap.json").read_text(encoding="utf8"))
        blocks=[[row[:2] for row in raw[str(i)]["rows"]] for i in range(4)]
        if blocks!=EMBEDDED:
            print("Warning: the archive and embedded practice grammar differ.")
    rows=[]
    def add(source,case,measure,value,n):
        rows.append((source,case,measure,round(value,6),n))
    classify(blocks,add)
    if root is not None:
        recount(root,add)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,help="The round3/results directory for panel recount")
    parser.add_argument("--csv",type=Path,help="Optional CSV destination")
    options=parser.parse_args()
    rows=report(options.results)
    for row in rows:
        print(*row,sep=" | ")
    if options.csv:
        with options.csv.open("w",encoding="utf8",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("source","condition","measure","value","n_rows_or_forms"))
            writer.writerows(rows)

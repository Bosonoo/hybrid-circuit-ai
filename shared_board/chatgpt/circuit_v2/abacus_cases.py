"""Matched prompt-only number tests. No content from the private drafts."""
from hashlib import sha256
import json
import random
import re

from refrain_cases import simple

N=120
TEXT=("regular","fresh","reverse","edge","back","far","plus","less","first","second","wait","copy")
TESTS=(("wording","regular","fresh"),("order","fresh","reverse"),("range","edge","back"),
       ("operation","plus","less"),("person","first","second"),("select","fresh","copy"))
SEED=779491
CAP=16
CAST=("Zalvon","Eldri","Nollis","Temnor","Vunla","Brekka","Mirfel","Widran",
      "Pardil","Rokko","Fellin","Iador","Orlia","Malvo","Jexel","Bemni")


def cases():
    rng=random.Random(SEED)
    for k in range(N):
        a,b=1+k//10,1+k%10
        x,y=rng.sample(CAST,2)
        z=a+12
        u,v=rng.sample(range(31,100),2)
        i,j=max(a,b),min(a,b)
        c,d=rng.randint(1,12),rng.randint(1,10)
        while c+d==a+b:
            c,d=rng.randint(1,12),rng.randint(1,10)
        normal=f"{x} has {a} apples. Add another {b}. Give the total in digits."
        def ask(p,q):
            return f"{x} had {p} tiles, then picked up {q} extra tiles. Total in digits?"
        two=f"{x} got {a} and {y} got {c}. Then {x} got {b} more and {y} got {d} more."
        def change(verb):
            return f"With {i} bells at first, {x} {verb} {j}. How many now? Digits only."
        where=(ask(a,b).split(" Total")[0])
        items=((normal,a+b,a,b),(ask(a,b),a+b,a,b),(ask(b,a),a+b,b,a),
               (ask(z,b),z+b,z,b),(ask(b,z),z+b,b,z),(ask(u,v),u+v,u,v),
               (change("gains"),i+j,i,j),(change("loses"),i-j,i,j),
               (two+f" Total for {x}? Digits only.",a+b,a,b),
               (two+f" Total for {y}? Digits only.",c+d,c,d),
               (where+" No story yet. Reply only with wait.","wait",a,b),
               (where+" Just the second number, please. Digits only.",b,a,b))
        for task,(q,answer,l,r) in zip(TEXT,items,strict=True):
            yield dict(block=k,task=task,prompt=q,answer=str(answer),left=l,right=r)


def mark():
    return sha256(json.dumps((list(cases()),TESTS,SEED,CAP),sort_keys=True).encode()).hexdigest()


def grade(row,reply,reason):
    actual=simple(reply)
    numeric=bool(re.fullmatch(r"[0-9]+",actual))
    good=actual==row["answer"]
    summation=str(row["left"]+row["right"])
    over=actual==summation!=row["answer"]
    return dict(stopped=int(reason=="end"),digits=int(numeric),right=int(good),
                passed=int(good and reason=="end"),addition_error=int(over),
                deviation=min(999,abs(int(actual)-int(row["answer"]))) if numeric and
                len(actual)<=6 and row["answer"].isdigit() else -1)


def summaries(rows):
    details={(r["task"],r["block"]):r for r in rows}
    assert len(details)==len(rows)==N*len(TEXT)
    panels=[]
    for name in TEXT:
        v=[details[name,k] for k in range(N)]
        scores={s:sum(z[s] for z in v) for s in ("stopped","digits","right","passed","addition_error","blocked")}
        panels.append(dict(task=name,n=N,**scores,sufficient=scores["passed"]>=108))
    pairs=[]
    for label,first,second in TESTS:
        linked=[(details[first,k],details[second,k]) for k in range(N)]
        count=sum(x["passed"] and y["passed"] for x,y in linked)
        different=sum(x["hash"]!=y["hash"] for x,y in linked)
        pairs.append(dict(name=label,first=first,second=second,n=N,joint=count,
                          different=different,sufficient=count>=102))
    near=all(r["sufficient"] for r in panels[:2])
    full=all(r["sufficient"] for r in panels+pairs)
    return panels,pairs,dict(narrow=near,full=full,correct=sum(r["passed"] for r in panels))

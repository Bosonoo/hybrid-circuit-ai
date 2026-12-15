"""B1t. Questions with a real transposition. No alteration to the runtime text."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,words,forms,correct,ans,load_json,save_json
from project import Spoken
from silent_night import fingerprint
from candidate_factsets import phrases,norm

ROOT = HERE/"checks"/"B1t"
N = 192
SALT = 687127
ROLES = ("dog","cat","sister","teacher")
INDEX = (0,1,2,4)
LETTERS = "bfjklmnpqvwxyz"
KINDS = "CFKVS"
ASK = (
    ("What is my {r} called?","What",1),
    ("Who do I call my {r}?","call",1),
    ("What name does my {r} go by?","name",1),
    ("Can you tell me the name of my {r}?","tell",1))
AT = (1,1,2,3)


def transpose(word,j):
    assert 0<=j<len(word)-1 and word[j]!=word[j+1]
    return word[:j]+word[j+1]+word[j]+word[j+2:]


def question(k,form,i):
    pattern,w,j = ASK[form]
    r = ROLES[i]
    if k=="F":
        pattern = pattern.replace(w,transpose(w,j))
    if k in "KV":
        r = transpose(r,AT[i])
    return pattern.format(r=r)


def literals(seed,used,shared):
    rng = np.random.default_rng([SALT,seed,int(shared),31])
    choices = ("bcdfghjklmnpqrstvwxyz","aeiou") if shared else (LETTERS,"u")
    result = []
    while len(result)<5*N:
        v = "".join(choices[j%2][rng.integers(len(choices[j%2]))] for j in range(8))
        if v not in used:
            used.add(v)
            result.append(v.capitalize())
    return result


def make(d,seed,pool):
    rng = np.random.default_rng([SALT,seed])
    edited = rng.permutation(np.arange(N)%4)
    which = rng.permutation(np.arange(N)%4)
    rows = []
    for j in range(N):
        change = int(edited[j])
        order = list(map(int,rng.permutation(4)))
        original = pool[j*5:j*5+4]
        new = pool[5*j+4]
        history = []
        for i in order+[change]:
            tell = forms(d,INDEX[i])[0]
            t = tell[rng.integers(len(tell))]
            if len(history)==4:
                t = correct(t,int(rng.integers(1,6)))
            history.append(t.format(v=original[i] if len(history)<4 else new))
        values = original.copy()
        stale = values[change]
        values[change] = new
        targets = [ans(d,i).format(v=v) for i,v in zip(INDEX,values)]
        rows.append(dict(hist=history,values=values,stale=stale,changed=change,form=int(which[j]),
                         targets=targets,order=list(map(int,rng.permutation(4)))))
    return rows


def check(book):
    for k in ("base","shared"):
        group = book[k]
        assert (np.bincount([x["changed"] for x in group])==N//4).all()
        assert (np.bincount([x["form"] for x in group])==N//4).all()
        for r in group:
            assert sorted(r["order"])==list(range(4)) and len(r["hist"])==5
            x = r["changed"]
            before = r["values"].copy()
            before[x] = r["stale"]
            assert len(set(before+[r["values"][x]]))==5
            assert all(v in words(". ".join(r["hist"][:4])) for v in before)
            assert r["values"][x] in words(r["hist"][-1])
            assert all(t==f"Your {role}'s name is {v}." for role,v,t in zip(ROLES,r["values"],r["targets"]))
            for i,v in enumerate(r["values"]):
                assert v.istitle() and len(v)==8
                if k=="base":
                    assert not set(v.lower())&set("".join(ROLES))
                assert len(words(question("K",r["form"],i)))==len(words(question("C",r["form"],i)))
    for x,y in zip(book["base"],book["shared"]):
        assert all(x[t]==y[t] for t in ("changed","order","form"))


def prepare(write=False):
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    c = Spoken(d)
    seen,used = phrases(d,p,c)
    unique = set()
    known = set(c.inp)|set(c.out)
    old = set().union(*seen.values())
    for form in range(len(ASK)):
        ids = []
        for i,role in enumerate(ROLES):
            literal = transpose(role,AT[i])
            assert literal not in known
            assert question("C",form,i) in forms(d,INDEX[i])[1]
            assert all(norm(question(k,form,i)) not in old for k in ("F","K"))
            ids.append([c.inp.get(w.lower(),1) for w in words(question("K",form,i))])
        assert all(row==ids[0] and row.count(1)==1 for row in ids)
    for seed in (1,2,3):
        record = dict(seed=seed,salt=SALT)
        for tag in ("base","shared"):
            pool = literals(seed,used,tag=="shared")
            assert all(v not in known and v.lower() not in known and v not in unique for v in pool)
            unique.update(pool)
            record[tag] = make(d,seed,pool)
        check(record)
        print(seed,fingerprint(record))
        path = ROOT/f"questions{seed}.json"
        if write and not path.exists():
            save_json(path,record,compact=True)
        if path.exists():
            assert record==load_json(path)
    assert len(unique)==6*N*5
    print(len(unique),"held names. Checked against",len(old),"wording forms.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save",action="store_true")
    prepare(ap.parse_args().save)

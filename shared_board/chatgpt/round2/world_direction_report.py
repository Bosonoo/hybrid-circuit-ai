"""DPY. Count where the first movement went, independently from the rest of the reply."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_report import Codec,Text,BENCH,NAMES,validate_answers,load_json,HERE
from world_more import NEW

DIR = "6842"
KINDS = ("named","remembered","namedNew","recallNew","namedOld","recallOld")
MAIN = KINDS[:2]
TAGS = ("DW1","DW1R")
HELD = (7200,7201,7600,7601)


def movement(goal,actual):
    assert len(goal)>=3 and goal.endswith("\n") and set(goal[:-1])<=set(DIR)
    i = DIR.index(goal[0])
    j = DIR.index(actual[0]) if actual and actual[0] in DIR else 4
    shift = (j-i)%4 if j<4 else 4
    return i,j,shift,goal[1:]==actual[1:],actual==goal


def measures(b,y,fixed=None):
    take = b.masks["named"]|b.masks["remembered"]
    assert len(take)==len(y)
    v = [movement(g,z) for g,z,ok in zip(b.y,y,take,strict=True) if ok]
    want,said,delta,tail,whole = map(np.asarray,zip(*v))
    assert (whole==((delta==0)&tail)).all()
    freq = np.bincount(delta,minlength=5)
    if fixed is None:
        fixed = int(freq[:4].argmax())
    counts = {}
    for k in KINDS:
        use = b.masks[k][take]
        assert use.sum()>0
        agrees = delta==fixed
        counts[k] = dict(n=int(use.sum()),exact=int(whole[use].sum()),first=int((delta[use]==0).sum()),
                         tail=int(tail[use].sum()),alone=int((~whole & tail & use).sum()),
                         offset=int(agrees[use].sum()),joint=int((tail & agrees & use).sum()))
    for k,team in zip(MAIN,(("namedOld","namedNew"),("recallOld","recallNew")),strict=True):
        for q,total in counts[k].items():
            assert total==sum(counts[t][q] for t in team)
    matrix = np.bincount(5*want+said,minlength=20).reshape(4,5)
    assert matrix.sum()==len(v) and matrix[:,:4].trace()==freq[0]
    return fixed,counts,matrix


def grade(records):
    def ok(z,k,r):
        return 100*z[k]>=r*z["n"]
    def every(groups,k,r):
        return all(ok(records[b][g],k,r) for b in HELD for g in groups)
    def bad(z):
        wrong = z["n"]-z["exact"]
        return wrong>0 and 100*z["alone"]>=75*wrong
    early = records[7000]["named"]
    return dict(F=every(MAIN,"first",95),L=every(MAIN,"tail",90),
                A=every(MAIN,"offset",90) and every(MAIN,"joint",85),
                J=every(("namedNew","recallNew"),"joint",75),
                E=not ok(early,"exact",75) and all(bad(records[b]["named"]) for b in HELD))


def fixture():
    assert movement("666\n","866\n")==(0,1,1,True,False)
    assert movement("666\n","666")==(0,0,0,False,False)
    assert movement("222\n","622\n")==(3,0,1,True,False)
    assert movement("222\n","")==(3,4,4,False,False)
    assert movement("222\n","a22\n")==(3,4,4,True,False)
    z = {b:{k:dict(n=100,first=0,tail=90,exact=4,alone=86,offset=90,joint=85)
            for k in KINDS} for b in (7000,*HELD)}
    assert grade(z)==dict(F=False,L=True,A=True,J=True,E=True)
    z[7601]["recallNew"]["joint"]=74
    z[7200]["named"].update(offset=89,exact=100,alone=0)
    assert grade(z)==dict(F=False,L=True,A=False,J=False,E=False)
    print("First symbol, cyclic wrap, incomplete reply and limits verified")


def report(export=False):
    c = Codec()
    books = [(k,b,Text(c,k,seed=b),False) for k,b in BENCH.items()]
    books.extend((k,b,Text(c,k,seed=b),True) for k,b in NEW.items())
    assert books[0][1]==7000
    root = HERE/"results"
    lines = ["DPY | No answer changed. All entries are counts.",
             "One offset fitted by the examiner on 7000 only, per run. Directions 6 8 4 2.",
             "Tail includes exact length and termination. Alone means tail right, first wrong.",
             "Offset counts the earlier first-step shift. Joint needs this and exact tail.",
             "Only exact counts as a correct drawing. Other columns describe errors."]
    matrices = ["DPY | All drawings. Rows desired 6 8 4 2, columns generated 6 8 4 2 other."]
    for tag in TAGS:
        lines.extend(["",tag+" | run reader group shift      n  exact first  tail alone offset joint"])
        flags = {}
        for n in NAMES:
            old = load_json(root/tag/f"{tag}_{n}_result.json")
            new = load_json(root/"DW1R"/f"{tag}_{n}_later.json")
            assert old["model"]==new["model"] and old["model"]["name"]==n
            reference,records = None,{}
            for k,b,book,later in books:
                data = (new if later else old)["scores"][k]
                assert data["stream"]==book.summary()
                stage = data["modes"]["full"]
                actual = validate_answers(stage["answers"],c,len(book.y))
                assert book.first_right(actual)==stage["counts"]
                reference,records[b],matrix = measures(book,actual,reference)
                matrices.append(f"{tag} {n} {b} "+" | ".join(" ".join(f"{v:4d}" for v in row) for row in matrix))
                for group,r in records[b].items():
                    assert [r["exact"],r["n"]]==stage["counts"][group]
                    lines.append(f"{n}   {b} {group:<10} {reference:3d} "+" ".join(f"{z:5d}" for z in r.values()))
            flags[n] = grade(records)
        for n,f in flags.items():
            lines.append(tag+" "+n+" "+" ".join(k+("+" if v else "-") for k,v in f.items()))
        for arm in "CG":
            expected = set("FL" if tag=="DW1" else "LAJ")
            passed = [k for k in flags[arm+"1"] if all(flags[arm+s][k] for s in "123")]
            missed = [k for k in flags[arm+"1"] if (k in passed)!=(k in expected)]
            lines.append(tag+" "+arm+" pass "+(" ".join(passed) or "none")+" wrong "+(" ".join(missed) or "none"))
    output = root/"DPY"
    if export:
        output.mkdir(parents=True,exist_ok=True)
    for name,values in (("digest",lines),("directions",matrices)):
        text = "\n".join(values)+"\n"
        path = output/(name+".txt")
        if export:
            path.write_text(text,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==text
    print("\n".join(lines))


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check",action="store_true")
    a.add_argument("--export",action="store_true")
    arg = a.parse_args()
    if arg.check:
        fixture()
    else:
        report(arg.export)

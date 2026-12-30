"""TURNWIRE. Verify published polynomials and complete decision records."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire_grade as g

S=2**160


def independent(poly,a,b,c,r):
    # Use exact rational arithmetic, with no binary scale rounding here.
    if not r:
        assert a==b and Q(S,a)==c
        x=y=Q(0)
    else:
        x,y=(Q(S,b)-c)/r,(Q(S,a)-c)/r
    assert -1<=x<=y<=1
    l,h=poly[-2]
    for w,t in poly[-3::-1]:
        choices=[x*l,x*h,y*l,y*h]
        l,h=w+min(choices),t+max(choices)
    return l+poly[-1][0],h+poly[-1][1]


def expansions(coefs,leaves,e):
    loc=1536
    terms=0
    pos=0
    for k in range(0,len(coefs),13):
        piece=coefs[k:k+13]
        assert len(piece)==13 and [int(x["order"]) for x in piece]==list(range(13))
        first,last,c,r=(int(piece[0][q])for q in ("a","b","center","radius"))
        assert all((int(v["a"]),int(v["b"]),int(v["center"]),int(v["radius"]))==
                   (first,last,c,r)for v in piece)
        block=[(int(v["low"]),int(v["high"]))for v in piece]
        assert all(low<=high for low,high in block) and block[-1][0]==-block[-1][1]
        assert first==loc<=last
        while loc<=last:
            test=leaves[pos]
            a,b=int(test["a"]),int(test["b"])
            assert a==loc<=b<=last
            lower,upper=independent(block,a,b,c,r)
            assert int(test["low"])<=lower<=upper<=int(test["high"])
            loc=b+1
            pos+=1
        terms+=1
    assert pos==len(leaves) and loc==2**e
    return terms


def phases(bands,tail,checks,e,r):
    # These files assert the same correctness vector on every domain.
    code=bands[0]["word"]
    assert len(code)==2*r+1 and set(code)<=set("01")
    x=1536
    for b in bands:
        assert int(b["a"])==x<=int(b["b"]) and b["word"]==code
        x=int(b["b"])+1
    assert x==1<<e
    assert len(tail)==len(code)
    for j,(bit,t)in enumerate(zip(code,tail,strict=True)):
        assert int(t["start"])==x and t["ok"]==bit and int(t["t"])==j
        bound=int(t["gap"])
        assert bound>=10**6 if bit=="1" else bound<=10**6
    assert [int(c["n"])for c in checks]==[1536,x-1]
    for c in checks:
        diag="".join(str(int(u==v))for u,v in zip(c["actual"],c["goal"],strict=True))
        assert c["word"]==code==diag
    return code


def audit():
    groups=g.inputs()
    entries={(i,a,r,j):e for (i,a),(r,e,b) in groups.items() for j in range(1<<r)}
    files={}
    for name in ("turnjet_models","turnjet_leaves","turnjet_work",
                 "turnall_panels","turnall_tail","turnall_references","turnall_steps"):
        parts={k:[]for k in entries}
        for v in g.read(name):
            parts[int(v["seed"]),v["arm"],int(v["r"]),int(v["j"])].append(v)
        assert all(parts.values())
        files[name]=parts
    out={}
    for key,e in sorted(entries.items()):
        get=lambda n:files[n][key]
        r=key[2]
        blocks=expansions(get("turnjet_models"),get("turnjet_leaves"),e)
        work,=get("turnjet_work")
        assert blocks==int(work["retained"])<=int(work["attempts"])<=64
        steps,=get("turnall_steps")
        assert int(steps["unknown"])==0 and int(steps["visits"])<=8000
        out[key]=phases(get("turnall_panels"),get("turnall_tail"),get("turnall_references"),e,r)
    return out


def witnesses():
    tags=("seed","arm","r","j","a","b")
    scores={}
    for row in g.read("turnall_margins"):
        key=tuple(row[x] for x in tags)
        k=int(row["i"])
        line=scores.setdefault(key,{})
        assert k not in line and int(row["lo"])<=int(row["hi"])
        line[k]=(int(row["lo"]),int(row["hi"]))
    pos={}
    total=0
    for t in g.read("turnall_witness"):
        key=tuple(t[x] for x in tags)
        group=key[:4]
        line=scores.pop(key)
        total+=len(line)
        r,j,first,stop=(int(t[n])for n in ("r","j","a","b"))
        assert first==pos.get(group,1536)
        pos[group]=stop+1
        goal=2*r+(j.bit_count()%2)
        assert int(t["t"])==goal and set(line)==set(range(2*r+3))-{goal}
        assert max(l for l,h in line.values())==int(t["bound"])
        assert line[2*r+2]==(int(t["empty_l"]),int(t["empty_h"]))
        word=[]
        for i in range(2*r+3):
            if i==goal:
                word.append("t")
            else:
                l,h=line[i]
                word.append("h" if l*10**6>S else "l" if h*10**6< -S else "u")
        assert "".join(word)==t["mask"]
        if r==1:assert line[2*r+2][0]*100>392*S
        else:assert r==3 and line[1-j%2][0]*1000>9*S
    assert not scores and len(pos)==10 and set(pos.values())=={1}
    return total


def main():
    print(witnesses(),"rival intervals")
    g.run(False,"turnjet_")
    codes=audit()
    print("Complete paths",sorted(Counter(codes.values()).items()))
    assert all(c[-1]=="0" for c in codes.values()) and len(codes)==10
    print("Every final all-site comparison fails over the full domain")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    main()

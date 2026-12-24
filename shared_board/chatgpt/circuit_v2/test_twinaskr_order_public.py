"""Descriptive matched reversal count on the TWINASKR panel. No fitting or selection."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import ast,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_twinaskr_public import ARMS,table


def forms():
    # Read only the literal practice-independent lists. No model imports.
    source=Path(__file__).with_name("twinaskr_cell.py").read_text(encoding="utf8")
    fixed={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(source).body
           if isinstance(node,ast.Assign)and isinstance(node.targets[0],ast.Name)and
           node.targets[0].id in ("BACKGROUNDS","PAIRS","REQUESTS")}
    for p,(b,names,frame)in enumerate(product(fixed["BACKGROUNDS"],fixed["PAIRS"],fixed["REQUESTS"])):
        for rev in (False,True):
            for y in (0,1,2):
                clauses=[frame[int(j!=y)].format(n)for j,n in enumerate(names,1)]
                order=clauses[::-1]if rev else clauses
                sentence=" ".join([b,*order])
                stamp=sha256(json.dumps(sentence).encode()).hexdigest()[:24]
                yield p*2+int(rev),y,stamp,order


def count():
    assert not sys.flags.optimize
    sets=defaultdict(list)
    for q in table("twinaskr","trials"):
        if q["panel"]=="branch":sets[q["seed"]].append(q)
    refs={(q["seed"],q["arm"]):q for q in table("twinaskr","panels")if q["panel"]=="branch"}
    for i,rows in sorted(sets.items()):
        assert len(rows)==1536
        groups=list(forms())
        for q,(p,y,h,_)in zip(rows,groups,strict=True):
            assert (q["pair"],q["want"],q["prompt"])==(p,y,h)
        for j in range(0,len(rows),6):
            for k in (0,1,2):assert groups[j+k][3]==groups[j+3+k][3][::-1]
        for a in ARMS:
            c=Counter()
            for j in range(0,1536,6):
                x=rows[j:j+6]
                hit=[z[a]==z["want"]for z in x]
                c["all"]+=all(hit)
                c["old"]+=int(all(hit[:3]))+int(all(hit[3:]))
                for one,two in ((1,4),(5,2)):
                    assert x[one]["want"]==x[two]["want"]!=0
                    c["first"]+=hit[one]
                    c["last"]+=hit[two]
                    c["lost"]+=hit[one]and not hit[two]
                    c["saved"]+=hit[two]and not hit[one]
                    c["both"]+=hit[one]and hit[two]
                    c["neither"]+=not hit[one]and not hit[two]
                c["flips"]+=sum(x[k][a]!=x[k+3][a]for k in range(3))
            assert c["first"]+c["last"]==refs[i,a]["valid"]
            assert c["old"]==refs[i,a]["all"]
            assert c["first"]+c["saved"]==c["last"]+c["lost"]
            assert sum(c[n]for n in ("both","neither","saved","lost"))==512
            yield dict(seed=i,arm=a,**c)


if __name__=="__main__":
    for row in count():print("TWINASKR paired clauses",row)

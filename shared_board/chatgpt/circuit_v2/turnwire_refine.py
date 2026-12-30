"""TURNWIRE supplementary traversal. Validated order-12 expansions in size."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire as v
import turnwire_model as z
from turnwire_grade import states,run
from pairwire import table

D=12


def middle(a,b):
    # Balance in the reciprocal variable. Integer bisection of the
    # polynomial range inside each accepted model is cheaper.
    assert a<b
    return 2*a*b//(a+b)


def lane(plan,net,r,lo,hi,reverse,guard):
    visits=0
    models=0
    archive=[]
    def attempt(a,b):
        nonlocal models,visits
        good=True
        leaves=[]
        if models>=64 or visits>=8000:
            return None
        axis=z.axis(a,b)
        models+=1
        guard()
        visits+=1
        try:
            code=z.formula(plan,net,r,D,axis)
        except ArithmeticError:
            return None
        guard()
        stack=[(a,b)]
        while stack and good:
            if visits>=8000:return None
            c,d=stack.pop()
            visits+=1
            var=z.segment(c,d,axis) if axis[1] else z.O
            low,high=z.evaluate(code,var)
            kind=states(low,high)
            if kind=="u":
                if c==d:
                    good=False
                    break
                m=(c+d)//2
                q=[(c,m),(m+1,d)]
                # Canonical probe order even if this model is rejected.
                stack.extend(q[::-1])
                continue
            leaves.append(dict(a=c,b=d,kind=kind,low=low,high=high))
        if not good:return None
        for i,(l,h) in enumerate(code):
            archive.append(dict(a=a,b=b,center=axis[0],radius=axis[1],
                                order=i,low=l,high=h))
        return leaves
    stack=[(lo,hi)]
    all_rows=[]
    while stack:
        a,b=stack.pop()
        part=attempt(a,b)
        if part is not None:
            all_rows.extend(part)
        elif a==b or models>=64 or visits>=8000:
            all_rows.append(dict(a=a,b=b,kind="u",low=-12*z.S,high=12*z.S))
        else:
            m=middle(a,b)
            q=[(a,m),(m+1,b)]
            stack.extend(q if reverse else q[::-1])
    return sorted(all_rows,key=lambda o:o["a"]),visits,archive,models


def study(opt):
    prefix="turnjet_"
    full=[]
    counts=[]
    def cover(options,tag,learner,r,j,e):
        plan=v.arguments(learner,r,j)
        net=v.slope.v.Interval(learner)
        rows,probes,coeff,attempts=lane(plan,net,r,1536,(1<<e)-1,
                                         options.reverse,lambda:v.cfg.guard(opt,3600))
        full.extend(dict(**tag,r=r,j=j,**a) for a in coeff)
        counts.append(dict(**tag,r=r,j=j,attempts=attempts,
                           retained=len(coeff)//(D+1)))
        return [dict(**tag,r=r,j=j,**a) for a in rows],probes
    v.walk(opt,cover,prefix)
    for name,records in [("models",full),("work",counts)]:
        records.sort(key=lambda x:(x["seed"],x["arm"],x["r"],x["j"],x.get("a"),x.get("order")))
        table(prefix+name,records,opt.write)
    run(opt.write,prefix)
    v.cfg.guard(opt,3600)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    study(v.cfg.parse(__doc__))

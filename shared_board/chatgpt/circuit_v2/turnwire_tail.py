"""TURNWIRE. A separate check of all-site decisions on the remaining tails."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire as c
from turnwire_grade import inputs
import tideway_slope as s
from pairwire import table


def run(opts):
    assert opts.group=="rep"
    chosen=inputs()
    ans=[]
    for tag,learner in c.cfg.models(opts):
        who=tag["seed"],tag["arm"]
        if who not in chosen:continue
        r,e,side=chosen[who]
        unit=s.v.Interval(learner)
        for j in sorted(range(1<<r),reverse=opts.reverse):
            c.cfg.guard(opts,3600)
            plan=c.arguments(learner,r,j)
            _,target=c.cues(r,[j],len(plan[0]))
            target=target[:,0].tolist()
            box=s.Box(2**e,0)
            steps=box.steps(unit,plan)
            word,y=s.classify(steps,target,box)
            l,h=box.trim(s.factor(s.sub(steps[-1][2*r],steps[-1][2*r+1]),12))[0]
            scale=s.original.SCALE
            assert (l*10**6>s.S if side>0 else h*10**6< -s.S)
            for k,(flag,bound) in enumerate(zip(word,y,strict=True)):
                if flag=="1":assert bound>=scale//10**6
                elif flag=="0":assert bound<=scale//10**6
                else:assert flag=="u" and bound==0
                ans.append(dict(**tag,r=r,j=j,start=2**e,t=k,ok=flag,gap=bound))
    ans.sort(key=lambda d:(d["seed"],d["arm"],d["j"],d["t"]))
    table("turnall_tail",ans,opts.write)
    c.cfg.guard(opts,3600)
    print(len(ans),"prefixes",sum(t["ok"]=="u" for t in ans),"unresolved",
          round(c.time.monotonic()-c.cfg.old.START,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    run(c.cfg.parse(__doc__))

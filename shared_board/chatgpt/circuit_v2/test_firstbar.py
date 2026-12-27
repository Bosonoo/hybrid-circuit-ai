"""FIRSTBAR. Candidate tamper, tie and branch scope checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from firstbar_run import torch,exchange,numbers,deck,pin,rows,PAIRS,BRANCH,original,c,ARMS,DECK


def check():
    torch.manual_seed(127)
    u,v=torch.randn(12,1220),torch.randn(12,1220)
    x,y=u.clone(),v.clone()
    section=slice(714,842)
    for mode in c.KINDS:
        w=exchange(u,v,section,mode)
        assert torch.equal(u,x)and torch.equal(v,y)
        assert torch.equal(u[:,:714],w[:,:714])and torch.equal(u[:,842:],w[:,842:])
        if mode=="blank":assert not w[:,section].any()
        if mode=="swap":assert torch.equal(w[:,section],v[:,section])
        if mode in ("own","sham"):assert torch.equal(u,w)
    allowed=torch.ones(41,dtype=torch.bool)
    allowed[2]=False
    z=torch.zeros(41)
    z[2]=9.
    z[11]=1.e-6
    assert not any(numbers(z,11,22,allowed)[k]for k in ("win","loss","sole"))
    z[32],z[11]=2.,1.
    q=numbers(z,11,22,allowed)
    assert q["win"]and not q["sole"]and q["rank"]==2 and q["best"]==32
    z[11]=3.
    q=numbers(z,11,22,allowed)
    assert q["win"]and q["sole"]and q["rank"]==1 and q["best"]==11
    assert numbers(z,22,11,allowed)["loss"]
    print("FIRSTBAR passed swaps, tie and logit checks")


def validate(home,i):
    lex=c.Lexicon(home,i)
    assert pin(c.cases(lex))==DECK
    for a in ARMS:
        old=original(home,i,a)
        results=[q for q in rows("items","foyer")if q["seed"]==i and q["arm"]==a]
        assert len(results)==216 and old["prompts"]==pin(deck())
        for r in results:
            q=deck()[r["j"]][2][BRANCH.index(r["branch"])]
            assert r["target"]==q[1]and r["cue"]==pin(q[0])
        print(i,a,"prior identity confirmed")


if __name__=="__main__":
    check()
    for a in sys.argv[2:]:validate(Path(sys.argv[1]),int(a))

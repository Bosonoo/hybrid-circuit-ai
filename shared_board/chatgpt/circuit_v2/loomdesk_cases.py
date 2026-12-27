"""Frozen simulated histories for LOOMDESK. No prompts are sent to any host."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c

PANELS=("familiar","wording","values","updates","goal")
MIX=("ordinary", "drop","withdraw","exchange")
SALT=2845013


def history(i,j):
    assert i in (1,2,3)and 0<=j<13
    v=0 if j>=10 else j
    kind=MIX[0 if j<10 else j-9]
    panel=PANELS[v//2]
    idx=(v%2)*(1 if panel=="updates"else 3)
    setup,requests,roles,second,code=c.exam(i,panel)[idx]
    labels=[("account"if k==0 else "amend",a)for k,a in enumerate(setup)]
    labels.extend((k,requests[k])for k in ("holder","place","story"))
    labels.extend((("follow",second),("stop",requests["stop"])))
    lines=[]
    for k,(name,prompt)in enumerate(labels):
        assert 0<len(prompt)<=256 and prompt.isascii()
        case=dict(scene=SALT+113*v+13*k,face=(v+k)%2,delay=16*((v+k)%2),
                  scatter=True,phrase="",cancel=False,drop=kind=="drop"and name=="holder")
        lines.append((name,prompt,case))
        if j>=10 and name=="holder":break
    return dict(index=j,kind=kind,panel=panel,row=idx,roles=roles,turns=lines)


def plans(i):
    return [history(i,j)for j in range(13)]


if __name__=="__main__":
    for seed in (1,2,3):
        sample=plans(seed)
        assert all(r["turns"][:-1]==sample[0]["turns"][:1]for r in sample[10:])
        print("LOOMDESK",seed,c.pin(sample)[:16],sum(len(x["turns"])for x in sample),
              max(len(t)for x in sample for _,t,_ in x["turns"]))

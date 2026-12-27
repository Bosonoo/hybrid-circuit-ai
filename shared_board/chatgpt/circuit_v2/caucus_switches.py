"""Additional CAUCUS attribution count. No loading weights or inspecting responses."""
import sys, csv
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caucus_grade as parent
import report


def rows():
    d=defaultdict(list)
    for r in parent.table("pairs"):
        if r["split"]!="independent":continue
        key=int(r["seed"]),r["arm"],r["course"]
        assert int(r["group"])==len(d[key])//8
        flags=[bytes.fromhex(r[k][1:])[1::2] for k in ("keys","previous","exchange","intention","native")]
        d[key].extend(zip(*flags,strict=True))
    assert len(d)==18
    marks={(int(r["seed"]),r["arm"],r["course"]):r for r in parent.table("summary")
           if r["split"]=="independent" and r["mode"]=="exchange"}
    for key,obs in sorted(d.items()):
        assert len(obs)==1944
        use=[(p,x,q,n)for k,p,x,q,n in obs if k&128]
        def count(fn):return sum(bool(fn(*t))for t in use)
        m=marks[key]
        assert count(lambda p,x,q,n:x&4)==int(m["e_donor"]) and len(use)==int(m["e_eligible"])
        d0=count(lambda p,x,q,n:p&2)
        swaps=count(lambda p,x,q,n:p&2 and x&4)
        changed=count(lambda p,x,q,n:p&2 and q&4)
        exact=count(lambda p,x,q,n:p&1)
        row=dict(seed=key[0],arm=key[1],course=key[2],events=len(obs),enabled=len(use),
                original_actor=d0,turned=swaps,correct_stayed=count(lambda p,x,q,n:p&2 and x&2),
                correct_to_neither=count(lambda p,x,q,n:p&2 and not x&6),
                other_stayed=count(lambda p,x,q,n:p&4 and x&4),
                other_to_correct=count(lambda p,x,q,n:p&4 and x&2),
                neither_to_other=count(lambda p,x,q,n:not p&6 and x&4),
                goal_turned=changed,both_turned=count(lambda p,x,q,n:p&2 and q&4 and x&4),
                original_event=exact,turned_and_kept_tail=count(lambda p,x,q,n:p&1 and x&4 and x&16 and x&32),
                event_repairs=count(lambda p,x,q,n:p&1 and not n&1),
                repaired_then_turned=count(lambda p,x,q,n:p&1 and not n&1 and x&4))
        assert d0==swaps+row["correct_stayed"]+row["correct_to_neither"]
        assert int(m["e_donor"])==swaps+row["other_stayed"]+row["neither_to_other"]
        assert row["both_turned"]<=min(changed,swaps) and row["turned_and_kept_tail"]<=min(swaps,exact)
        # In CAUCUS, unlike CAUCUSR, stop is bit 4. Check the compound field independently.
        assert row["turned_and_kept_tail"]==sum(1 for p,x,q,n in use if p&1 and x==52)
        yield row


def main(mode):
    name="caucus_switches_001.csv"
    out=list(rows())
    if mode=="write":report.output(name,out)
    assert [{k:str(v)for k,v in r.items()}for r in out]==parent.table("switches")
    print(len(out),"CAUCUS event switch counts verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:] in (["write"],["test"])
    main(sys.argv[1])

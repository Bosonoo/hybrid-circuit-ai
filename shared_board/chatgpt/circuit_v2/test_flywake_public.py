"""FLYWAKE. Recount post-stop paired evidence and stringent attribution tests."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyloop_public import DIGEST,ARMS

FIELDS="hushed still active relevant retain flip old recur strong during apart".split()
MODES="normal copy rotate donor uniform zero empty".split()
SETS=["long","new","dense"]


def aggregate(t):
    trials={}
    runs={}
    for u in t["runs"]:
        i,a=u["seed"],u["arm"]
        assert i in (1,2,3) and a in ARMS and (i,a) not in runs
        for f in ("parent","last","exam","replay","source"):assert DIGEST.fullmatch(u[f])
        runs[i,a]=u
    for v in t["tags"]:
        i,a,s,q=[v[k] for k in ("seed","arm","schedule","mode")]
        assert (i,a) in runs and s in SETS and q in MODES and (i,a,s,q) not in trials
        assert all(DIGEST.fullmatch(v[k]) for k in ("start","deck","output"))
        flags={}
        for k in FIELDS:
            assert re.fullmatch("x[0-9a-f]{32}",v[k])
            flags[k]=int.from_bytes(bytes.fromhex(v[k][1:]),"little")
        for small,big in (("retain","relevant"),("flip","relevant"),("relevant","active"),
                          ("old","active"),("during","hushed"),("strong","recur"),
                          ("recur","hushed"),("still","hushed")):
            assert not (flags[small]&~flags[big])
        assert not (flags["retain"]&flags["flip"]) and not(flags["active"]&flags["still"])
        trials[i,a,s,q]=flags
        z=flags["still"]
        pairs=(z&(z>>1)&int("55"*16,16)).bit_count()
        t["panels"].append(dict(seed=i,arm=a,schedule=s,mode=q,
                **{k:x.bit_count() for k,x in flags.items()},
                pairs=pairs,ms=v["ms"],millivolts=v["millivolts"]))
    for i,a in runs:
        for s in SETS:
            normal,copy,neg,donor,flat,zero,empty=[trials[i,a,s,q] for q in MODES]
            active=normal["active"]
            sham=copy["apart"].bit_count()
            quiet=(active & flat["still"]).bit_count()
            flip=neg["flip"].bit_count()
            keep=donor["retain"].bit_count()
            original=normal["old"].bit_count()
            n=active.bit_count()
            persist=flat["retain"].bit_count()
            reverse=donor["flip"].bit_count()
            sensory=sham<=4 and min(n,quiet,flip,keep)>=96
            prior=sham<=4 and min(n,original,persist,reverse)>=96
            t["decision"].append(dict(seed=i,arm=a,schedule=s,n=128,awake=n,
                drops=quiet,flips=flip,keep=keep,prior=original,persist=persist,
                reverse=reverse,sham=sham,sensory=int(sensory),residual=int(prior)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","tags"):t[k]=list(table("flywake",k))
    aggregate(t)
    for k in ("panels","decision"):assert t[k]==list(table("flywake",k))
    runs={(v["seed"],v["arm"]):v for v in table("flyloop","runs")}
    for v in t["runs"]:
        q=runs[v["seed"],v["arm"]]
        assert q["replay"]==v["parent"] and q["last"]==v["last"]
    reference={(v["seed"],v["arm"],v["schedule"]):v for v in table("flyloop","tasks")
               if v["mode"]=="normal" and v["task"]=="cancel"}
    for v,x in zip(t["tags"],t["panels"],strict=True):
        if v["mode"]=="normal":
            q=reference[v["seed"],v["arm"],v["schedule"]]
            assert v["deck"]==q["deck"] and v["output"]==q["output"] and x["pairs"]==q["both"]
    print("FLYWAKE",len(t["runs"]),[v for v in t["decision"] if v["arm"]=="local" and v["schedule"]=="long"])


if __name__=="__main__":check()

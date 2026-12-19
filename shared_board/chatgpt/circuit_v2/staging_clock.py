"""Matched, opposite-order graph timings. No screen or real device input."""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import device_clock as dev
from fit_mature import parent_check
import pinned_graph as fast
from trainer import now
import wall_clock as wall


ARMS={"baseline":dev.Replay,"pinned":fast.Pinned}
SMALL=1000
ORIGIN=14210977
WARM=64


def prior(seed,digest):
    small=ck.private(f"v2clockround{seed}")
    large=ck.private(f"v2wallround{seed}")
    for directory in (small,large):
        cfg=json.loads((directory/"settings.json").read_bytes())
        assert cfg["digest"]==digest and cfg["seed"]==seed
        proof=json.loads((directory/"transfer_check.json").read_bytes())
        assert proof["byte_equal"] and proof["ticks"]==10
    assert all(v["passed"] for v in json.loads((small/"validation.json").read_bytes()).values())
    matched=json.loads((large/"wall_comparison.json").read_bytes())
    assert len(matched)==2 and all(s["repeated"] and s["eager"]["passed"] for s in matched)
    return [row["reference"] for row in matched]


def examples(net,size):
    if size=="large":
        cases=[wall.deck(k) for k in (0,2)]
        ex=cases[0]
        s=wall.pages.initial(dev.Eager(net),ex.surfaces[0])._replace(body=dev.io.rest(ex.start))
        obs=ex.pad.observe(ex.surfaces[0],s)[0]
        assert obs.pixels.shape==(1,3,720,1280)
    else:
        cases=None
        init=dev.world.make(761111,[dev.world.EMPTY],"cpu","dev")
        obs=dev.world.picture(init,init.kind,dev.io.rest(init.start))
        assert obs.pixels.shape[-2:]==(128,128)
    return cases,obs


def initial(net,size):
    cases,obs=examples(net,size)
    route={k:cls(net,obs) for k,cls in ARMS.items()}
    assert len({v.meta["state_bytes"] for v in route.values()})==1
    probe=fast.Pair(*route.values())
    start=net.initial(1)
    for _ in range(10):
        _,_,start=probe(obs,start)
    meta=dict(shape=list(obs.pixels.shape),ticks=probe.rows,comparisons=probe.count,
              builds={k:arm.meta for k,arm in route.items()})
    return cases,obs,route,meta


def small_test(net,step,root):
    root.mkdir(exist_ok=False)
    traced=fast.Tape(step)
    result=dev.motion(net,traced,ORIGIN,SMALL,root)
    assert len(traced.commands)==SMALL+WARM
    panels=[json.loads(line) for line in (root/"progress.jsonl").read_bytes().splitlines()]
    assert len(panels)==SMALL//125
    outcomes=dict(effects=[{k:v for k,v in x.items() if k!="time_ms"} for x in panels],
        tape=wall.fingerprint(traced.commands[WARM:]),state=wall.fingerprint(traced.last),
        attempts=result["attempts"],hits=result["hits"],quiet=result["quiet"])
    return outcomes,{k:result[k] for k in ("host","including_render")}


def large_test(net,step,obs,cases,previous):
    st=net.initial(1)
    for _ in range(WARM):
        _,_,st=step(obs,st)
    times=[]
    recorded=[]
    for case,ref in zip(cases,previous,strict=True):
        trace=wall.Trace(step,net,False)
        record,_=wall.execute(case,trace)
        assert record==ref and record["ticks"]==wall.LENGTH
        times.extend(trace.latency)
        recorded.append(record)
    return dict(stories=recorded),wall.summary(times)


def panel(root,net,seed,size,previous):
    samples,frame,methods,initial_check=initial(net,size)
    ck.record(root/(size+"_setup.json"),initial_check)
    trial=[]
    expected=None
    for pair,order in enumerate((list(methods),list(methods)[::-1])):
        for position,label in enumerate(order):
            stamp=perf_counter()
            tag=f"{size}_{pair}_{label}"
            if size=="small":
                observed,latency=small_test(net,methods[label],root/tag)
            else:
                observed,latency=large_test(net,methods[label],frame,samples,previous)
            if expected is None:
                expected=observed
            assert observed==expected
            elapsed=perf_counter()-stamp
            line=dict(seed=seed,size=size,pair=pair,position=position,arm=label,elapsed=elapsed,
                      observed=observed,latency=latency)
            ck.record(root/(tag+".json"),line)
            trial.append(tag)
            print(seed,tag,round(elapsed,2),latency["host"],flush=True)
    return (trial,methods,expected,frame,samples)


def audit(root,net,seed,size,previous,runs):
    labels,methods,expected,frame,cases=runs
    both=fast.Pair(*methods.values())
    observed=(small_test(net,both,root/"small_audit")[0] if size=="small"
              else large_test(net,both,frame,cases,previous)[0])
    assert observed==expected and both.rows==WARM+(SMALL if size=="small" else 2*wall.LENGTH)
    data=dict(seed=seed,size=size,trials=labels,ticks=both.rows,comparisons=both.count,bitwise=True,observed=observed)
    ck.record(root/(size+"_audit.json"),data)
    print(seed,size,"byte-checked",both.rows,both.count,flush=True)
    return data


def model(seed):
    pt=f"v2roundtrip{seed}/u001000.pt"
    proof=parent_check(pt,"roundtrip.json")
    net,info=assembly.load(pt,"cuda")
    assert net.core.seed==seed==proof["seed"] and proof["neutral"]==0.
    assert info["config"]["stage"]=="rehearse_roundtrip"
    net.requires_grad_(False).eval()
    net.core.refresh()
    return net,pt,proof


@torch.no_grad()
def run(opt):
    root=ck.private(opt.name)
    root.mkdir(exist_ok=False)
    settings=dict(os_input=False,usd=0.,at=now(),origin=ORIGIN,warm=WARM,small=SMALL,
                  indices=[0,2],large=wall.LENGTH*2,device="cuda",setup_only=opt.check)
    ck.record(root/"settings.json",dict(**settings,sources=ck.source()))
    seeds=(1,) if opt.check else (1,2,3)
    queue=[]
    for seed in seeds:
        net,pt,proof=model(seed)
        source=prior(seed,proof["sha256"])
        group=root/f"trial{seed}"
        group.mkdir()
        ref=dict(checkpoint=pt,sha256=proof["sha256"],seed=seed)
        ck.record(group/"parent.json",ref)
        for size in ("small","large"):
            if opt.check:
                details=initial(net,size)[-1]
                ck.record(group/(size+"_setup.json"),details)
                print(size,details,flush=True)
            else:
                runs=panel(group,net,seed,size,source)
                queue.append((group,net,seed,size,source,runs))
        gc.collect()
    if not opt.check:
        print("Timing finished. Unmeasured exact comparisons now.",flush=True)
        summary=[audit(*args) for args in queue]
        assert len(summary)==6
    ck.record(root/"stage_done.json",settings)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--check",action="store_true")
    run(cli.parse_args())

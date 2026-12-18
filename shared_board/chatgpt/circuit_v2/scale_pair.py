"""Compare just the pre-interruption movement and accumulator at the saved cut."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import checkpoint as ck
from duet import D
from fit_mature import parent_check
from seam_match import load
from trainer import now
from visit_full import fp


def audit(root,other,origin):
    a,p,t=load(root,origin)
    b,q,v=load(other,origin)
    same=all(a[k]==b[k] for k in ("board","requests","prompt","choices","ink","all_up"))
    i,j=[json.loads((f/f"workspace_{origin}.json").read_bytes()) for f in (root,other)]
    same=bool(same and i==j and i["completed"]==i["n"] and i["hidden"]==0)
    keys=("world","cut_body","initial","stopped","original","paint","events","links","slow","streams")
    gap={k:ck.differences(p[k],q[k]) for k in keys}
    actions=torch.equal(t["events"][:,:,12:],v["events"][:,:,12:])
    z,y=p["sim"],q["sim"]
    prior=z.live.slow.flatten(1)
    later=y.live.slow.flatten(1)
    delta=(later[:,D+3:D+5]-prior[:,D+3:D+5])
    # The only expected carry difference is physical translation in
    # the two travel channels. Quantify all others as a separate check.
    remaining=torch.cat((later[:,:D+3],prior[:,D+3:D+5],later[:,D+5:]),1)
    normal=y._replace(live=y.live._replace(slow=remaining.reshape_as(y.live.slow)))
    state=ck.differences(z,normal)
    two=delta.norm(dim=1)
    return dict(origin=origin,same=same,prefix=gap,actions=actions,other=state,
             motion=delta.tolist(),sizes=two.tolist(),n=len(delta),largest=float(two.max()),
             passed=bool(same and not any(gap.values()) and actions))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    left,right=ck.private(a.control),ck.private(a.candidate)
    old,new=(json.loads((p/"settings.json").read_bytes()) for p in (left,right))
    for k in ("task","mode","style","origins","seed","device","stops","split","frames","max_prefix",
              "finish","turn","step_ms","wait","os_input","usd","chooser"):
        assert old[k]==new[k]
    assert old["task"]=="cut" and old["mode"]=="mural" and not old["usd"] and not old["os_input"]
    stage=new["stage"].removeprefix("rehearse_")
    assert stage in ("scaleback","scaleland","roundtrip")
    proof=parent_check(new["checkpoint"],stage+".json")
    assert new["digest"]==proof["sha256"]
    if stage!="roundtrip":
        assert old["digest"]==proof["source"]==fp(old["checkpoint"])
    else:
        assert old["stage"]=="rehearse_scaleback" and old["digest"]==fp(old["checkpoint"])
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(controls=a.control,candidate=a.candidate,stage=stage,
           os_input=False,usd=0.,at=now(),sources=ck.source(),seed=new["seed"],origins=new["origins"]))
    for origin in new["origins"]:
        q=audit(left,right,origin)
        ck.record(folder/f"prefix_{origin}.json",q)
        print(origin,q["passed"],q["other"],q["largest"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--control",required=True)
    p.add_argument("--candidate",required=True)
    run(p.parse_args())

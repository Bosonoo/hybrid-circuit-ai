"""Branch the restored third-turn state. No replies are fed back or typed here."""
from pathlib import Path
from time import monotonic
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageturnr_run import (w,policy,page,post,panel,desk,trials,actor,gap,original,payload,place,
                            retrieve,room,scripts,ARMS)
from broadsheet_run import recovered
import incharacter_cases as facts

CONDITIONS=("intact","same","blank","exchange","edit")


def speak(net,s):
    tape=[]
    masked=0
    for _ in range(192):
        z,active,bad,_=actor.propose(net.readout,s,net.mask)
        if int(z[0])<0:break
        masked+=int(bad[0])
        tape.append(int(z[0]))
        s=actor.advance(net.clock,net.readout,s,z,active)
        if tape[-1]==3:break
    return tape,masked


def swap(own,other,name):
    assert name in CONDITIONS
    if name=="blank":return ""
    if name=="exchange":return other
    if name=="edit":
        if not own:return ""
        return ("T"if own[0]!="T"else"Y")+own[1:]
    return own


def twin(net,atlas,path,record,plan,donor,face):
    assert w.digest(path)==record["late"]
    with np.load(path,allow_pickle=False)as obj:arrays=dict(obj)
    s,p,log=recovered(arrays,atlas)
    assert original.stamp(payload(s,p,log))==record["record"]["latest"]
    assert log==record["record"]["through"][:3]
    s=gap(net,s,p)
    post(p,atlas,*page(atlas,face,plan,3))
    leaf=p.leaf
    assert w.stamp(leaf)==record["record"]["through"][3]["page"]
    message=p.message
    item=policy.receive(net,p.frame(),s.working.impression,False)
    assert item is not None
    speech=s.working.speech
    init=policy.begin(net,speech,item)
    result=[]
    first=w.stamp([original.stamp(payload(s,p,log)),w.stamp(leaf)])
    for kind in CONDITIONS:
        observed=swap(leaf,donor,kind)
        p.leaf=observed
        visible=panel(atlas,p)
        if kind=="same":
            # Change hidden metadata after rendering and require equality.
            p.message="alternative"
        state=policy.collect(net,visible,s.working.impression,init,item,speech)
        signal=dict(zip(policy.LABELS,state.detected[0,policy.ORIGINAL:policy.SPLIT].tolist(),strict=True))
        seq,blocked=speak(net,state)
        text=net.sensor.tokenizer.decode([k-8 for k in seq if k>=8])
        # Only after proposing, score against the name from this visit's own story.
        who=facts.name(log[2]["sent"],plan["original"]["setup"]+" "+plan["posts"][2][0])
        ok=int(bool(seq) and seq[-1]==3 and bool(who) and facts.short(text)==who)
        result.append(dict(origin=first,page=w.stamp(observed),different=int(observed!=leaf),
                   ask=int(signal["offered"]),admitted=int(signal["accept"]),length=int(signal["length"]),
                   matching=int(signal["trace_ok"]),range_ok=int(signal["range_ok"]),
                   delta=signal["delta"],peak=signal["strength"],where=int(signal["where"]),
                   route=signal["mode"],answer=w.stamp(text),tape=w.stamp(seq),n=len(seq),
                   blocked=blocked,ended=int(bool(seq) and seq[-1]==3),correct=ok,
                   issued=int(seq==record["record"]["through"][3]["issued"])))
        p.leaf=leaf
        p.message=message
        assert w.stamp([original.stamp(payload(s,p,log)),w.stamp(leaf)])==first
    assert result[0]==result[1]
    return result


@torch.no_grad()
def run(h,i,a,group,phase):
    assert not sys.flags.optimize and sys.flags.isolated
    assert i in (1,2,3) and a in ARMS and phase in ("branch","verify")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=monotonic()
    room(h)
    root=place(h,i,a)/group
    main=w.read(root/"exam.json")["proof"]
    assert main==w.read(root/"replay.json")["proof"] and main["files"]==scripts()
    net,pair,bundle=retrieve(h,i,a)
    atlas,idn=desk.surface.atlas(h)
    plans=trials.panels(group)
    assert idn==main["atlas"] and main["desk"]==w.stamp(plans) and main["policy"]==bundle["policy"]
    rows=[]
    for j in range(4):
        key=f"case{j:02d}"
        f=root/(key+".json")
        assert main["records"][key]==w.digest(f)
        rows.append(w.read(f))
    data={}
    for j in range(4)if phase=="branch"else reversed(range(4)):
        other=rows[(j+1)%4]["record"]["through"][2]["sent"][:policy.lens.VIEW]
        data[str(j)]=twin(net,atlas,root/f"case{j:02d}.again.npz",rows[j],plans[j],other,bundle["face"])
    proof=dict(seed=i,arm=a,panel=group,cases=data,conditions=list(CONDITIONS),policy=main["policy"],
               scripts={**scripts(),"pageturnr_swap":w.digest(Path(__file__))},receipt=w.digest(root/"replay.json"))
    if phase=="verify":assert w.read(root/"branch.json")["proof"]==proof
    out=root/(phase+".json")
    if out.exists():assert w.read(out)["proof"]==proof
    else:w.write(out,dict(proof=proof,seconds=monotonic()-t))
    print("PAGETURNR",i,a,group,phase,[sum(v[k]["admitted"] for v in data.values())for k in range(5)],flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])

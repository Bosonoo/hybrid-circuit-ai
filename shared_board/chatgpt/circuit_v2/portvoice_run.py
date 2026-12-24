"""PORTVOICE, frozen simulated post contacts. Prints decisions only to private receipts."""
from pathlib import Path
from time import monotonic
import sys,os
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontstep_run as ref
import twinholdr_run as staged
from frontstep_run import hp,cases,actor,live,w,Desk,room
from portvoice_cases import messages,TASKS,SLOTS,WANT
from twinholdr_run import base,c
from lampdesk_cell import retina
import mandate_cell as line


def site(h,i):return h/f"v2portvoice{i}"


def scripts():
    return {**ref.scripts(),**staged.scripts(),**{a:w.digest(Path(__file__).with_name(a+".py"))
                     for a in ("portvoice_run","portvoice_cases")}}


def restore(h,i):
    path=staged.site(h,i)
    fit=w.read(path/"fit.json")["proof"]
    assert fit==w.read(path/"repeat.json")["proof"] and fit["scripts"]==staged.scripts()
    old=base.old.cell.old
    joint,indices,changed=old.make(i,old.panel())
    choices,_=c.courses(old,joint["joint"],changed)
    training=set()
    modules={}
    hashes={}
    for course in ("original","revision"):
        labels=choices[course]
        training.update(s.lower()for s,_ in labels)
        assert staged.code(labels)==fit["inputs"][course]["words"]
        for a in c.READERS:
            key=course+"_"+a
            net=line.create(i,a)if a in base.prior.ARMS else base.cell.Node(i,a)
            item=fit["runs"][key]
            payload=bytearray((path/(key+".f32")).read_bytes())
            assert staged.stamp_from_bytes(payload)==item["after"]
            assert w.digest(path/(key+".json"))==item["record"]
            torch.nn.utils.vector_to_parameters(torch.frombuffer(payload,dtype=torch.float32),net.parameters())
            assert staged.f.weights(net)==payload
            modules[key]=net.eval().requires_grad_(False)
            hashes[key]=item["after"]
    assert fit["schedule"]==staged.stamp(indices.numpy())
    return modules,training,hashes


def sense(net,models,pair,rgb,age):
    # No examiner case, scene, label, text or expected activity argument.
    if age or not actor.older.marker(rgb)or actor.older.colour(rgb)!=0:return None
    perceived=retina.observe(net.sensor.old,rgb,pair)
    item=net.sensor.encode(perceived)
    if item is None:return None
    rows=line.encode([perceived])
    currents=torch.from_numpy(item.lag[131:643]).view(1,-1)
    assert torch.equal(rows.amax(1).float(),currents)
    # Baseline activity is independent of the device evidence. Confirm it
    # on opposite inputs. Neither device output reaches a candidate.
    evidence=torch.zeros(1,actor.choice.N)
    x,_=net.choice(currents,evidence)
    assert torch.equal(x,net.choice(currents,1.-evidence)[0])
    def distribution(x):
        assert x.shape==(1,3)and x.isfinite().all()
        return x.softmax(1)[0].tolist()
    values={"reference":distribution(x)}
    for label,m in models.items():values[label]=distribution(m(rows))
    return dict(volts=values,heard=w.stamp(perceived),ordered=staged.stamp(rows.numpy()),
                contacts=w.stamp(currents.numpy().ravel().tolist()))


def proofsource(h,i):
    a=hp.site(h,i)/"off"
    b=ref.root(h,i)
    rows=[]
    for p,m in ((a,hp),(b,ref)):
        q=w.read(p/"exam.json")["proof"]
        assert q==w.read(p/"replay.json")["proof"]and q["scripts"]==m.scripts()
        rows.append(q)
    assert rows[0]["policy"]==rows[1]["policy"]
    def case(k):
        for p,q in zip((a,b),rows):
            assert w.digest(p/(k+".json"))==q["cases"][k]
        original=w.read(a/(k+".json"))
        first=w.read(b/(k+".json"))["cases"]
        assert first["usual"]["row"]==original["visits"][0]
        tests=original["probes"]
        return [*original["visits"][:3],tests.get("name"),tests.get("delayed"),
                tests.get("hold"),first["fresh"]["row"],first["quiet"]["row"]]
    return rows,case


@torch.inference_mode()
def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and phase in ("check","exam","replay")
    room(h)
    t=monotonic()
    models,seen,hashes=restore(h,i)
    old,at=proofsource(h,i)
    net,pair,meta=hp.system.retrieve(h,i,"off")
    atlas,seal=hp.desk.surface.atlas(h)
    face=meta["earlier"]["face"]
    assert seal==old[0]["atlas"]and meta["policy"]==old[0]["policy"]
    rev=phase=="replay"
    sources={tag:w.digest(path/(name+".json"))for key,path in (
        ("trial",hp.site(h,i)/"off"),("speech",ref.root(h,i)),("models",staged.site(h,i)))
        for name in (("fit","repeat")if key=="models"else ("exam","replay"))for tag in (key+"_"+name,)}
    proof=dict(seed=i,policy=meta["policy"],atlas=seal,sources=sources,hashes=hashes,scripts=scripts(),examples={})
    items=[(f,j,p)for f in cases.PANELS for j,p in enumerate(cases.cases(f))]
    for form,j,plan in reversed(items)if rev else items:
        if phase=="check"and j not in (0,6):continue
        q=form+"_%02d"%j
        previous=at(q)
        assert len(previous)==8
        choices=messages(form,j,plan)
        assert not {x.lower() for x in choices[1]}&seen
        data={}
        for n in reversed(range(16))if rev else range(16):
            d,k=divmod(n,8)
            cfg,_=hp.page(atlas,face,plan,SLOTS[k])
            msg=choices[d][k]
            world=Desk(atlas,cfg,msg)
            frame=world.frame().copy()
            assert sense(net,models,pair,frame,1)is None
            v=sense(net,models,pair,frame,0)
            world.wish="none"
            world.message="changed"
            world.button=(7,9)
            world.frame_at=(15,22,14)
            assert sense(net,models,pair,frame.copy(),0)==v
            matched=0
            if not d and previous[k]is not None:
                earlier=previous[k]
                assert earlier["target"]==w.stamp(msg)
                if earlier["accepted"]:
                    assert v and earlier["decision"]==v["volts"]["reference"]
                    matched=1
            if v is None:v=dict(heard="",ordered="",contacts="",volts={})
            data[str(n)]=dict(**v,input=w.stamp(msg),label=WANT[k],name=TASKS[k],
                              old=int(msg.lower()in seen),matched=matched,frame=hp.original.stamp({"shown":frame}))
        proof["examples"][q]=data
        print("PORTVOICE",i,phase,q,sum(v["matched"]for v in data.values()),round(monotonic()-t,2),flush=True)
    if phase=="check":return
    root=site(h,i)
    root.mkdir(exist_ok=True)
    if rev:assert w.read(root/"exam.json")["proof"]==proof
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,seconds=monotonic()-t))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])

"""A second language lesson after or before route practice. Local only."""
from pathlib import Path
import sys,time,math,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_run as sources
import carriage_cases as c
import study_reload as reload_step
import study_paced as paced
import briar_core as k
from briar_core import torch,w,proof,detach
import calicor_train as m
from calicor_train import t
from study_volumes import split


def scripts():
    return {v:w.digest(Path(__file__).with_name(v+".py"))for v in
      ("carriage_train","carriage_run","carriage_cases","campfire_cases","routebook_cases","briar_scenes",
       "tramline_cases","grover_cases","seafold_trial","briar_core","study_reload","study_paced",
       "study_writes","study_buffer","worldschool_train","quickstep","calicor_train","calico_train")}


def material(src,i):
    raw,deck=c.make(src,i)
    assert deck["manifest"]==sources.COURSES[i-1]and deck["exam"]==sources.PANEL
    x,y,stage=[torch.from_numpy(v).long()for v in raw]
    area=src/f"v2seafoldcourse{i}"
    old_x,old_y=w.stream(area,"aligned","cpu")
    # Four successive independent examples per update, no offset selected on scores.
    def part(z):return z.flatten(0,1)[:4*c.STEPS].reshape(c.STEPS,4,c.WIDTH)
    x=torch.cat((x,part(old_x)),1)
    y=torch.cat((y,part(old_y)),1)
    stage=torch.cat((stage,4*part(old_y).ne(-100).long()),1)
    assert x.shape==y.shape==stage.shape==(1024,16,224)
    assert (x[:,:,0]==0).all() and (stage.eq(0)==y.eq(-100)).all()
    for j in range(1,5):
        used=stage.eq(j)
        assert (used.sum(-1)>0).sum()==(4 if j==4 else 12)*c.STEPS
        # Check every supervised next input except an answer at the final position.
        # The end symbol can be omitted from the padded input after the final target.
        if j<=3:
            match=used[:,:12,:-1] & y[:,:12,:-1].ne(3)
            assert (x[:,:12,1:][match]==y[:,:12,:-1][match]).all()
    deck.update(old=w.digest(area/"aligned.i16"),labels=w.digest(area/"supervision.i16"),
          review=int((stage==4).sum()),batches=[hashlib.sha256(q.numpy().tobytes()).hexdigest()for q in (x,y,stage)])
    return deck,x,y,stage


def metadata(deck,i,a,parent,fixed):
    return dict(seed=i,arm=a,course=deck,source=parent,fixed=fixed,train=w.CHANGE,size=w.AMOUNT,
        code=scripts(),start=100,state=28197,steps=c.STEPS,lr=k.RATE,clip=1.,adam=[.9,.999,1e-8],
        weights=[.25,.25,.50],earlier=.25,version=str(torch.__version__),model=w.stamp(w.code()))


def costs(phase):
    rows=[]
    for j,share in enumerate((.25,.25,.50,1.),1):
        active=(phase==j).float()
        rows.append(active*share/active.sum(-1,keepdim=True).clamp(min=1))
    return sum(rows)/16


def loss(net,x,y,f):
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        scores,tail=net(x,net.initial(len(x)))
        penalty=k.piece(scores,y)
    val=(penalty*costs(f)).sum()
    detail=torch.stack([(penalty*(f==j)).sum()/(f==j).sum()for j in range(1,5)])
    return val,detail.detach(),detach(tail)


class Graph:
    def __init__(self,net,part,opt,data):
        self.part=part
        self.opt=opt
        self.g=torch.cuda.CUDAGraph()
        self.inputs=tuple(v[0].clone()for v in data)
        def evaluate(fail):
            opt.zero_grad(set_to_none=True)
            value,means,st=loss(net,*self.inputs)
            value.backward()
            n=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=fail)
            return value.detach(),means,st,n
        own=torch.cuda.Stream()
        own.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(own):
            for _ in range(3):ref=evaluate(True)
            expected=[p.grad.clone()for p in part.parameters()]
        torch.cuda.current_stream().wait_stream(own)
        torch.cuda.synchronize()
        with torch.cuda.graph(self.g,stream=own):
            self.val,self.means,self.tail,self.norm=evaluate(False)
        self.grads=[p.grad for p in part.parameters()]
        for _ in range(2):
            self.g.replay()
            assert torch.equal(self.val,ref[0])and torch.equal(self.means,ref[1]) and torch.equal(self.norm,ref[3])
            assert k.tape(self.tail)==k.tape(ref[2])
            assert all(torch.equal(a,b)for a,b in zip(expected,self.grads,strict=True))
        assert all(not p.requires_grad and p.grad is None or p.requires_grad for p in net.parameters())
        assert sum(q.numel()for q in self.grads)==w.CHANGE

    def step(self,j,rows):
        self.opt.param_groups[0]["lr"]=k.fade(j)
        for arg,actual in zip(self.inputs,rows,strict=True):arg.copy_(actual)
        self.g.replay()
        detail=self.means.tolist()
        norm=float(self.norm)
        val=float(self.val)
        assert all(math.isfinite(v)for v in (norm,val,*detail))
        z=dict(step=j,rate=k.fade(j),loss=val,norm=norm,detail=detail)
        assert all(v.grad is g for v,g in zip(self.part.parameters(),self.grads,strict=True))
        if j in (1,100,110,c.STEPS):
            z["grad"]=[int(g.count_nonzero())for g in self.grads]
            assert sum(z["grad"])>0
        self.opt.step()
        if j==1 or 100<=j<=110 or j==c.STEPS:z["proof"]=proof(self.part,self.opt,self.tail)
        return z,self.tail


@torch.no_grad()
def prefix(net,x):
    index=31
    other=x.clone()
    other[:,index]=8+(other[:,index]+1)%4000
    assert (other[:,index]!=x[:,index]).all()
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        first=net(x)[0]
        last=net(other)[0]
    assert torch.equal(first[:,:index],last[:,:index])
    assert (first[:,index]!=last[:,index]).any() and torch.isfinite(first).all()
    return hashlib.sha256(first[:,:index].float().cpu().numpy().tobytes()).hexdigest()


def run(src,out,i,a,phase):
    start=time.monotonic()
    home=split(src,out)
    heat=m.a.Thermal()
    heat.sample(home)
    root=sources.location(out,i,a)
    root.mkdir(exist_ok=True,parents=True)
    path=root/(phase+".json")
    paced.sw.Sequential=paced.Sequential
    paced.sw.install(t,out)
    net,part,fixed,pin=sources.writer(src,out,i,a)
    t.fast.enable()
    net.train()
    assert not net.base.embedding.weight.requires_grad
    deck,*rows=material(src,i)
    spec=metadata(deck,i,a,pin,fixed)
    if path.is_file():
        assert w.read(path)["spec"]==spec
        return
    opt=torch.optim.Adam(part.parameters(),lr=k.RATE,foreach=False)
    torch.cuda.reset_peak_memory_stats()
    data=[v.cuda()for v in rows]
    del rows
    assert torch.allclose(costs(data[2][0]).sum(-1),torch.ones(16,device="cuda")/16)
    hist,durations=[],[]
    if phase=="fit" or (phase=="pre"and (root/"step100.json").exists()):
        restored,hist,durations=reload_step.restore(root,100,spec,part,opt)
        assert all(data[0][100,:,0]==0)and k.tape(restored)
    if phase=="fit":
        original=w.read(root/"pre.json")
        assert original["spec"]==spec and hist==original["history"][:100]
    before=w.flat(net)
    causal=prefix(net,data[0][0])
    engine=Graph(net,part,opt,data)
    assert w.flat(net)==before
    assert torch.cuda.max_memory_allocated()<=k.LIMIT
    heat.sample(home)
    print("CARRIAGE",i,a,phase,"checked graph, causal mask and state",len(hist),round(time.monotonic()-start,2),flush=True)
    if phase=="check":
        assert not opt.state and before==pin
        t.note(path,dict(spec=spec,prefix=causal,peak=torch.cuda.max_memory_allocated()))
        return
    total=c.STEPS if phase=="fit"else 110
    for j in range(len(hist)+1,total+1):
        if j%25==1:heat.sample(home)
        timer=time.monotonic()
        entry,tail=engine.step(j,[x[j-1]for x in data])
        if phase=="fit"and j<=110:assert entry==original["history"][j-1]
        assert torch.cuda.max_memory_allocated()<=k.LIMIT
        hist.append(entry)
        torch.cuda.synchronize()
        durations.append(time.monotonic()-timer)
        if j==100:t.capture(root,j,spec,part,opt,tail,hist,durations)
        if j%128==0 or j in (1,100,110):
            print(i,a,j,round(entry["loss"],5),heat.top,round(sum(durations),1),flush=True)
    assert len(hist)==len(durations)==total and w.flat(net,part)==fixed
    delta=w.flat(part)
    if phase=="fit":
        assert original["history"]==hist[:110] and hist[-1]["rate"]==k.fade(c.STEPS)
        path_final=root/"changed.f32"
        if not path_final.exists():
            temp=root/"changed.partial"
            assert w.dump_flat(temp,part)==delta
            assert not path_final.exists()
            temp.rename(path_final)
        assert delta==w.digest(path_final) and path_final.stat().st_size==w.CHANGE*4
    heat.sample(home)
    final=dict(spec=spec,history=hist,durations=durations,prefix=causal,high=heat.top,
               changed=delta,combined=w.flat(net),total=total,resumed=10 if phase=="fit"else 0,
               peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start)
    assert final["elapsed"]<8*3600
    print(t.note(path,final),flush=True)

"""Frozen CAUCUS. One saved state, one muted response and one committed response."""
from pathlib import Path
import os, sys, time, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinship_run as k
from kinship_run import c, torch, sha, read, save
from crewcall_run import cut, F
from caucus_grade import ARMS, scores, verify_pairing


def code():
    return {**k.scripts(), **{n:sha(Path(__file__).with_name(n+".py"))
                              for n in ("caucus","caucus_grade")}}


def norm(z):
    return F.normalize(z,dim=-1,eps=1.e-8)


def rollout(model, first, state):
    tail = []
    chosen = first
    stop = torch.zeros_like(chosen,dtype=torch.bool)
    for t in range(4):
        if t:
            out,state = model(chosen.masked_fill(stop,c.END)[:,None],state)
            chosen = cut(out[:,0]).masked_fill(stop,c.END)
        tail.append(chosen)
        stop = stop | (chosen>=c.END)
    return torch.stack(tail,dim=-1)


def tape(y):
    return (y*torch.tensor([1,34,34**2,34**3])).sum(1).tolist()


def contacts(e,x):
    current = e[x]
    matrix = torch.bmm(current[:,:-1].transpose(1,2),current[:,1:])/5.
    return matrix,norm(current.sum(dim=1))


def key(e,preview):
    # Only terminated, untied drafts with at least two pieces qualify.
    stopped = preview.ge(c.END)
    n = (~stopped).sum(-1)
    good = preview.eq(c.END).any(-1)&preview.ne(33).all(-1)
    j = (n-1).clamp_min(0)
    code0 = preview.gather(1,j[:,None]).squeeze(-1).clamp_max(c.END)
    return e[code0],good&(n>=2),good&(n>=1)


def recall(memory,query):
    return norm(torch.bmm(memory,query.unsqueeze(2)).squeeze(-1))


@torch.no_grad()
def trial(net,x,back):
    """No target, output label, or tool identity is an argument."""
    assert x.shape[1]==6 and len(x)%16==0
    e = norm(net.embedding.weight)
    if net.gru: assert net.layer.num_layers==1
    clean,state = net(x)
    z = clean[:,-1]
    assert torch.isfinite(z).all()
    # Fixed temporal adjacency only. Never index on a target or class of word.
    memory,present = contacts(e,x)
    proposal = rollout(net,cut(z),state)
    q,review,always = key(e,proposal)
    first = e[proposal[:,0].clamp_max(c.END)]
    evidence = recall(memory,q)
    normal = (z-z.mean(-1,keepdim=True))/(z.amax(-1,keepdim=True)-z.amin(-1,keepdim=True)).clamp_min(1.e-6)
    # These two maps refer to balanced, examiner-paired histories exclusively.
    ids = torch.arange(len(x))
    vectors = dict(sham=torch.zeros_like(q), strengthen=first, presence=present,
                   next=recall(memory.transpose(1,2),q), first=recall(memory,first),
                   inhibit=-first, previous=evidence, error=evidence-first, always=evidence,
                   exchange=recall(memory[ids^12],q), intention=recall(memory,q[ids^2]))
    assert set(vectors)==set(ARMS)-{"native"}
    result = {"native":tape(proposal)}
    for name in (reversed(vectors) if back else vectors):
        r = vectors[name]
        vector = torch.where((always if name=="always" else review)[:,None],r,0.)
        assert torch.isfinite(vector).all()
        v = normal+F.linear(vector,e)
        # No numerical scale change on an inactive path. A tie also vetoes review.
        use = ((always if name=="always" else review)&(name!="sham"))
        revised = torch.where(use,cut(v),proposal[:,0])
        answer = rollout(net,revised,state)
        assert torch.equal(answer[~use],proposal[~use])
        result[name]=tape(answer)
    assert result["sham"]==result["native"]
    return result,review.tolist(),z


def panel(net,rows,back,original):
    verify_pairing(rows)
    x,y = k.arrays(rows)
    results = {}
    batches=list(range(0,len(rows),432))
    for i in (reversed(batches) if back else batches):
        block=x[i:i+432]
        vals,review,z=trial(net,block,back)
        assert vals["native"]==original[i:i+432]
        # Diagnostic only. True person and both visible identities are read here.
        k0 = y[i:i+432,0,None]
        values = z.gather(1,k0)
        rival = (block[:,0]+block[:,2]-k0[:,0])[:,None]
        rank = 1+(z>values+1.e-6).sum(-1)
        close = (z>=values-1.e-6).sum(-1)
        lead = (values>z.gather(1,rival)+1.e-6).flatten()
        results[i] = dict(outputs=vals,review=review,rank=rank.tolist(),
                          tied=(rank!=close).tolist(),beats=lead.tolist())
    merged = {n:sum((results[i][n] for i in batches),[]) for n in ("rank","review","beats","tied")}
    merged["outputs"] = {a:sum((results[i]["outputs"][a]for i in batches),[])for a in ARMS}
    assert scores(rows,merged)
    return merged


def examine(home,i,kind,course,back):
    cfg,net,opt,_,_,sets,_,_,_,allcases = k.make(i,kind,course)
    src=k.site(home,i,kind,course)
    snap=k.restore(src,cfg,net,opt,c.N)
    fit=read(src/"fit.json")
    exam=read(src/"exam.json")["proof"]
    assert cfg==fit["config"] and snap["curve"]==fit["curve"]
    assert exam==read(src/"repeat.json")["proof"] and exam["original"]==sha(src/"fit.json")
    net.eval().requires_grad_(False)
    original=k.digest(net.state_dict())
    data=dict(trained=allcases,independent=sets[k.z.SPLITS.index("independent")])
    views={name:panel(net,data[name],back,exam["cases"][name])
           for name in (reversed(data)if back else data)}
    assert k.digest(net.state_dict())==original
    return dict(pin=original, reference=c.seal(exam), stimuli=c.seal(data), views=views,
                parameters=sum(t.numel()for t in net.parameters()),
                width=net.embedding.weight.shape[1], code=code())


def checks():
    k.parent.c.check()
    for i in (1,2,3):
        for name in k.z.VERSIONS:
            lessons=k.z.make(i)
            rows=k.z.panels(i,name,lessons)[2]
            verify_pairing(rows)
            verify_pairing(k.z.flatten(sorted(set(k.z.chain.from_iterable(lessons[name])))))
    # Identity codebook as an independent test of direction and permutation.
    x,_=k.arrays(rows[:32])
    e=torch.eye(33)
    m,_=contacts(e,x)
    g=torch.stack([e[x[:,1]],e[x[:,3]]],1)
    for j in (0,1):
        assert torch.equal(recall(m,g[:,j]).argmax(1),x[:,j*2])
        swapped=m[torch.arange(32)^12]
        assert torch.equal(recall(swapped,g[:,j]).argmax(1),x[:,2-2*j])
    fake=torch.tensor([[0,32,32,32],[1,2,3,32],[1,2,3,4],[2,33,32,32],[32]*4])
    q,b,d=key(e,fake)
    assert b.tolist()==[False,True,False,False,False]
    assert d.tolist()==[True,True,False,False,False] and q[1].argmax()==3
    for gru in (True,False):
        torch.manual_seed(13)
        net=k.parent.Actor(gru).eval()
        a,v,_=trial(net,x,False)
        z,t,_=trial(net,x,True)
        assert a==z and t==v and a["native"]==k.generate(net,x)
    print("CAUCUS geometry, stop, both families, order and output checks passed")


def run(home,mode):
    assert mode in ("exam","repeat")
    assert home==home.resolve()==Path(os.environ["CIRCUIT_V2_HOME"])
    assert not any((p/".git").exists()for p in (home,*home.parents))
    back=mode=="repeat"
    dest=home/"v2caucus"
    dest.mkdir(exist_ok=True)
    jobs=[(i,a,h)for i in (1,2,3)for a in ("rc","gru")for h in k.z.VERSIONS]
    start=time.monotonic()
    for i,a,h in (reversed(jobs)if back else jobs):
        assert time.monotonic()-start<7200 and shutil.disk_usage(home).free>=17*2**30
        f=dest/f"{i}_{a}_{h}_{mode}.json"
        checked=time.monotonic()
        if f.exists():
            val=read(f)["proof"]
            assert val["code"]==code()
        else:
            val=examine(home,i,a,h,back)
            if back: assert val==read(dest/f"{i}_{a}_{h}_exam.json")["proof"]
            save(f,dict(proof=val,seconds=time.monotonic()-checked))
        print(mode,i,a,h,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["check"]:checks()
    else:run(Path(sys.argv[1]),sys.argv[2])

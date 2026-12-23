"""FOOTLIGHT. Fixed examiner mixtures from practice. No changes to the author."""
from pathlib import Path
from hashlib import sha256
import sys
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridgework_cases as bridge
import knotwork_run as prior
from knotwork_run import save,digest,stamp,read,cell
import knotwork_cases as old
from incharacter_cases import DIRECTIONS
from incharacter_cases import trial,held,descriptions,REQUEST,signature

ARMS=("recent","uniform","pool","mispaired","gru")
PANELS=("common","novel","challenge")
TOPICS=("job","tool","effect")
LAST="Please make a story out of this. Give the main character a name."


def situations(k):
    for j in range(0,24,3 if k=="challenge"else 1):
        for a,b in DIRECTIONS:
            if k=="challenge":
                z=descriptions(*held()[j],a,b,bridge.EXTRA[j%2])
                suffix=LAST
            else:
                z=trial(k,j,a,b)
                suffix=z["ask"][0]
            yield z["setup"],z["setup"]+" "+suffix,[z[x]for x in TOPICS]


def contacts(lines,words):
    # The canonical append can be longer than ten clauses. Advance the same
    # recurrence without truncation. Never give a role, target or index to it.
    bank={w:j for j,w in enumerate(words)}
    x=old.before.c.encode(lines,bank)
    r=np.zeros((len(x),len(words)),np.float32)
    for i,t in enumerate(lines):
        for phrase in old.before.c.clauses(t):
            for word in phrase:
                if word in bank:
                    r[i]*=np.float32(old.FADE)
                    r[i,bank[word]]=1.
    return torch.from_numpy(x),torch.from_numpy(r)


def query(net,presence,r):
    v=presence
    if net.recent:
        near=r+.1*v
        v=near*(v.sum(-1,keepdim=True)/near.sum(-1,keepdim=True).clamp_min(1.e-7))
    return torch.mm(v,net.query).softmax(1)


def average(net,practice,words):
    prompts=[x[1]for x in practice]
    groups=[]
    for text,*rest in practice:
        t,=[j for row in REQUEST for j,phrase in enumerate(row[1:])if text.endswith(phrase)]
        groups.append(t)
    x,r=contacts(prompts,words)
    assert torch.equal(x.amax(1).bool(),r.bool())
    q=query(net,x.amax(1),r)
    assert all(groups.count(t)==720 for t in range(3))
    return torch.stack([q[torch.tensor(groups)==j].mean(0)for j in range(3)])


def retrieval(net,state,q,one=False):
    u=state[:,0]
    m=u[:,:,None]*u[:,None]if net.pooled else state[:,1:]
    m=m-torch.diag_embed(m.diagonal(dim1=1,dim2=2))
    first=torch.bmm(m,net.drive.tanh().expand(len(m),-1,-1)).tanh()
    next_=torch.bmm(m,first*net.relay.tanh()).tanh()
    acts=torch.cat((first,first if one else next_),2)
    y=(acts*q[:,None]).sum(-1)
    return 9.*(y+torch.mm(y,net.mix))


def decoded(L,logits):
    ids,tie,margin,_=L.decode(logits)
    table={tuple(row):j for j,row in enumerate(L.words.tolist())}
    return dict(top=logits.argmax(1).tolist(),issued=[table.get(tuple(row),-1)for row in ids.tolist()],
             raw=[sha256(np.asarray(row,dtype="<i4").tobytes()).hexdigest()[:24]for row in ids.tolist()],
             stop=ids.eq(3).any(1).int().tolist(),tie=tie.int().tolist(),
             score=[round(t,6)for t in margin.tolist()])


def panel(net,words,L,queries,inputs):
    # From here to output this routine receives only visible strings and the
    # pre-indicated examiner questions. Opposing twins differ in the working tool.
    prompts=[z for u,z in inputs]
    count=len(prompts)
    def ask(lines):
        x,r=contacts(lines,words)
        st=net.hear(x)
        return st,r,cell.read(net,st,r)
    state,r,raw=ask(prompts)
    pos=torch.arange(count).repeat_interleave(3)
    which=torch.arange(3).repeat(count)
    results={"plain":decoded(L,raw[pos])}
    for index,name in ((1,"append"),(0,"replace")):
        lines=[item[index]+" "+word for item in inputs for word in REQUEST[0][1:]]
        results[name]=decoded(L,ask(lines)[-1])
    if queries is None:return results
    same=query(net,state[:,0],r)
    torch.testing.assert_close(retrieval(net,state,same),raw,rtol=1.e-5,atol=2.e-6)
    mean=queries.mean(0,keepdim=True).expand(3,-1)
    for mode,src,head in (("probe",pos,queries),("one",pos,queries),("all",pos,mean),
                           ("cyclic",pos,queries[[1,2,0]]),("exchange",pos^1,queries)):
        results[mode]=decoded(L,retrieval(net,state[src],head[which],mode=="one"))
    return results


def signatures():
    return {k:digest(Path(__file__).with_name(k+".py"))for k in
            ("footlight_run","bridgework_cases")+prior.SOURCE}


@torch.no_grad()
def run(h,i,mode):
    assert mode in ("record","replay")and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=h/("v2knotwork"+str(i))
    d=h/("v2footlight"+str(i))
    d.mkdir(exist_ok=True)
    source=read(p/"settings.json")
    assert read(p/"restart.json")==dict(result=digest(p/"result.json"),settings=digest(p/"settings.json"))
    files=signatures()
    assert source["files"]=={name:files[name] for name in prior.SOURCE}
    practice,words,letters=old.contacts(h,i)
    L=cell.Letters(torch.from_numpy(letters))
    assert signature(practice)==source["training"] and signature(words)==source["alphabet"]
    config=dict(seed=i,files=signatures(),replay=digest(p/"restart.json"),
       source=digest(p/"settings.json"),held=signature([list(situations(k))for k in PANELS]),
       torch=str(torch.__version__))
    seal=save(d/"settings.json",config)
    data={}
    for a in ARMS if mode=="record"else reversed(ARMS):
        net=cell.make(i,a,len(words))
        archive=p/(a+".npz")
        record=read(p/(a+".json"))
        assert record["model"]==digest(archive)and record["settings"]==config["source"]
        prior.restore(archive,net)
        assert stamp(net)==record["learned"]
        q=average(net,practice,words)if a!="gru"else None
        panels={}
        for k in PANELS:
            inputs=[(s,prompt)for s,prompt,_ in situations(k)]
            panels[k]=panel(net,words,L,q,inputs)
        assert stamp(net)==record["learned"]
        data[a]=dict(learned=record["learned"],query=q.tolist()if q is not None else [],panels=panels)
    out=dict(settings=seal,arms=data)
    if mode=="replay":assert read(d/"result.json")==out
    main=save(d/"result.json",out)
    if mode=="replay":save(d/"restart.json",dict(result=main,settings=seal))
    print(i,mode,main[:16],flush=True)


if __name__=="__main__":
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for i in map(int,sys.argv[3:]):run(h,i,sys.argv[2])

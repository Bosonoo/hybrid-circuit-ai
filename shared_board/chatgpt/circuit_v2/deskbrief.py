"""DESKBRIEF. Can a fitted two-surface contact follow roles in real draft material?"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as physical
import foreleaf_run as fore
import scriptorium_cases as cases
import verso_run as verso
import duplexr_run as revised
from duplexr_run import r,cell,digest,signature,read,put

FILES=("deskbrief","duplexr_run","duplexr_cases","duplex_run","duplex_cell","inset_cell",
       "authorsdesk_cases","foreleaf_run","verso_run","scriptorium_cases","foldback_run","foldback_cases")
MODES=("original","oldplain","joint","plain","sham","reverse","zero","no_page","no_request","request","twin")
ROLES=("name","job","item")
PAPER=("return","single")
DIAGNOSTICS=("paper","desk")


def folder(h,a,i,k,part):
    assert part in DIAGNOSTICS
    return h/("v2deskbrief"+part+k+a+str(i))


def restart(p):
    assert read(p/"restart.json")["result"]==digest(p/"result.json")
    return digest(p/"restart.json")


def parents(h,a,i,k,part):
    orig,rev=[c.folder(h,a,i,k) for c in (r,revised)]
    ff=fore.folder(h,a,i,"open")
    assert read(ff/"restart.json")==fore.proof(ff)
    roots=dict(first=restart(orig),second=restart(rev),book=restart(ff))
    if part=="desk":
        roots.update(mouse=restart(h/("v2authorsdesk"+a+str(i))))
    return roots


def capture(h,a,i,part):
    if part=="desk":
        p=h/("v2authorsdesk"+a+str(i))
        cfg=read(p/"settings.json")
        assert cfg["lock"]==physical.lock() and cfg["actor"]==a and cfg["seed"]==i
        for d in range(2):
            rows=[]
            for j in range(2):
                path=p/("visit%d_%d_intro.json"%(j,d))
                x=read(path)
                assert x["method"]==digest(p/"method.json")
                assert (x["case"],x["draw"],x["part"])==(j,d,"intro")
                q=path.with_suffix(".private")
                assert digest(q)==x["record"]["output"]==x["body"]
                page=q.read_bytes().decode("ascii")
                assert len(page)==x["record"]["ink"]
                req,job,item=physical.STARTS[j]
                rows.append((req,page,(physical.chosen(j,page),job,item)))
            yield "desk",d,rows,tuple(physical.LATER[t] for t in ("read","last","plain"))
        return
    assert part=="paper"
    for panel in PAPER:
        for d in range(2):
            _,_,docs,pages,_=verso.sources(h,a,i,"open",panel,d)
            rows=[]
            for j,t in enumerate(cases.cases(panel)):
                req=t["request"] if cases.carry(panel) else cases.prompts(panel)[j]
                key=cases.named(panel,t,docs[d][j])
                rows.append((req,pages[d][j],(key,t["job"],t["item"])))
            asks=fore.c.prompts(panel)
            yield panel,d,rows,tuple(asks[k] for k in ("name","job","object"))


def fit(h,a,i,k,pins,ref):
    orig,rev=[c.folder(h,a,i,k) for c in (r,revised)]
    c=read(orig/"settings.json")
    assert c==r.config(a,i,k,c["inputs"])
    s=read(rev/"settings.json")
    assert s==revised.config(c)
    assert c["inputs"]["sha256"]==ref["weights"] and c["inputs"]["alphabet"]==ref["alphabet"]
    return dict(original=r.restored(orig,c,"signed"),oldplain=r.restored(orig,c,"plain"),
         **{j:r.restored(rev/j,s,revised.TAGS[j]) for j in ("joint","plain","sham")})


def eyes(pins,light,tiles):
    cache={}
    def readout(j,content):
        key=(j,content)
        if key not in cache:
            raw=fore.base.library.observation(light,tiles,j,content)
            good=raw is not None
            if not good:
                raw=np.empty(0,np.int16)
            exact=raw.tolist()==[ord(z)-32 for z in content]
            meta=dict(valid=int(good),exact=int(exact),n=len(content),
                      source=signature(content),observed=signature(raw.tolist()))
            cache[key]=pins.encode(raw),meta
        return cache[key]
    return readout


def code(pins,name):
    if not name:
        return [0]*cell.DIGITS
    token=pins.lexeme(cell.ascii_light(name))+[3]
    assert len(token)<=cell.DIGITS
    return token+[0]*(cell.DIGITS-len(token))


def study(groups,eye,pins):
    docs=[]
    keys=[]
    verdict=[]
    links={}
    inputs=[]
    for panel,d,rows,asks in groups:
        for j,(req,txt,target) in enumerate(rows):
            assert len(asks)==len(target)==3
            b=[eye(j,s) for s in (req,fore.excerpt(txt,"own",j),*asks)]
            docs.append([v[0] for v in b])
            inputs.append([v[1] for v in b])
            keys.append((panel,d,j,len(rows)))
            links[panel,d,j]=len(docs)-1
            verdict.append([code(pins,z) for z in target])
    neighbor=[links[p,d,(j+1)%n] for p,d,j,n in keys]
    twin=[links[p,1-d,j] for p,d,j,n in keys]
    assert all(neighbor[j]!=twin[j]!=j and twin[twin[j]]==j for j in range(len(twin)))
    contacts=[cell.sheets(col) for col in zip(*docs)]
    questions=torch.stack([q.x for q in contacts[2:]],1)
    keys=torch.tensor(verdict)
    assert torch.equal(questions[twin],questions)
    for t in contacts[0]:
        assert torch.equal(t[twin],t)
    assert torch.equal(keys[twin,1:],keys[:,1:])
    return contacts[:2],questions,torch.tensor(neighbor),torch.tensor(twin),keys,inputs


def charge(net,inputs,queries,mode,neighbor,twin):
    # Neither the labels nor a role code reach the read or contact update.
    sign=None if mode in ("oldplain","plain") else torch.ones(len(queries))
    if mode=="reverse":
        sign=-sign
    elif mode=="zero":
        sign*=0
    elif mode=="sham":
        sign=torch.randint(0,2,sign.shape,generator=torch.Generator().manual_seed(4718851))*2.-1
    a,b=inputs
    if mode=="request":
        a=cell.Sheet(*(x[neighbor] for x in a))
    elif mode=="twin":
        b=cell.Sheet(*(x[twin] for x in b))
    elif mode=="no_page":
        b=cell.Sheet(*(torch.zeros_like(x) for x in b))
    elif mode=="no_request":
        a=cell.Sheet(*(torch.zeros_like(x) for x in a))
    state=net.load_pair((a,b),sign)
    saved=state.clone()
    readout=net.hear(state,queries)
    assert torch.equal(state,saved)
    v,ix=(4*F.linear(readout.value,net.alphabet)).topk(2,-1)
    pieces=ix[...,0].view(*queries.shape[:2],cell.DIGITS)
    clear=(v[...,0]-v[...,1]>1.e-6).view_as(pieces)
    weights=readout.evidence.view(*queries.shape[:2],cell.ROWS)
    return pieces,clear,weights,torch.cat((a.pieces[:,:cell.SPAN],b.pieces[:,:cell.SPAN]),1)


def exact(ids,clear,target):
    return target[...,0].ne(0)&((ids.eq(target)&clear)|target.eq(0)).all(-1)


def target_for(y,neighbor,twin,mode):
    label=y.clone()
    if mode=="twin":
        label[:,0]=y[twin,0]
    if mode=="request":
        label[:,1:]=y[neighbor,1:]
    return label


def count(mode,obs,base,y,neighbor,twin):
    key=target_for(y,neighbor,twin,mode)
    ids,ok,power,slots=obs
    got=exact(ids,ok,key)
    old=exact(ids,ok,y)
    normal=exact(*base[:2],y)
    visible=exact(slots[:,None],torch.ones_like(slots[:,None],dtype=torch.bool),key[:,:,None])
    leader=power.argmax(-1)
    hottest=visible.gather(2,leader.unsqueeze(-1)).squeeze(-1)
    winner=power.max(2).values.gt(0.)
    own=(power[:,:,:cell.SPAN].sum(-1)-power[:,:,cell.SPAN:].sum(-1))
    located=own.mul(torch.tensor([-1.,1.,1.])).gt(1.e-6)
    same_name=exact(ids,ok,key[:,0:1])
    swaps=key[:,0,0].ne(0)&y[:,0,0].ne(0)&key[:,0].ne(y[:,0]).any(1)
    detail=dict(all3=got.all(1),eligible=swaps,moved=swaps&got[:,0],both=swaps&got.all(1),
      stable_jobs=got[:,1:].all(1),no_spelling=key[:,0,0].eq(0))
    for j,field in enumerate(ROLES):
        for tag,flag in dict(hit=got,prior=old,side=located,peak=hottest&winner,
              visible=visible.any(2),repair=got&~normal,spoil=normal&~got,
              returned_name=same_name).items():
            detail[field+"_"+tag]=flag[:,j]
    fields={k:x.int().tolist() for k,x in detail.items()}
    return dict(counts={k:sum(x) for k,x in fields.items()},rows=fields,
           proof=signature([ids.tolist(),ok.int().tolist(),leader.tolist()]))


def passed(report):
    x=report["joint"]["counts"]
    c=report["twin"]["counts"]
    return int(x["all3"]>=36 and all(5*x[k+"_hit"]>=4*48 for k in ROLES)
           and x["all3"]>=6+max(report[k]["counts"]["all3"] for k in ("plain","sham"))
           and report["request"]["counts"]["all3"]>=36 and c["eligible"]>=6
           and 4*c["both"]>=3*c["eligible"])


def compare(bundle,nets):
    inputs,q,neighbor,twin,y,meta=bundle
    baseline=charge(nets["joint"],inputs,q,"joint",neighbor,twin)
    scores={}
    for mode in MODES:
        obs=baseline if mode=="joint" else charge(nets.get(mode,nets["joint"]),inputs,q,mode,neighbor,twin)
        scores[mode]=count(mode,obs,baseline,y,neighbor,twin)
        if mode=="twin":
            for x,z in zip(obs,baseline):
                assert torch.equal(x,z[twin])
    return scores


def setup(a,i,k,part,roots):
    return dict(actor=a,seed=i,kind=k,part=part,parents=roots,original=r.LOCK,revision=revised.LOCK,
        study=physical.lock(),scriptorium=cases.lock(),options=list(MODES),
        code={f:digest(Path(__file__).with_name(f+".py")) for f in FILES})


@torch.inference_mode()
def run(h,a,i,k,part,replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i,k,part)
    cfg=setup(a,i,k,part,parents(h,a,i,k,part))
    p.mkdir(exist_ok=True)
    q=fore.folder(h,a,i,"open")
    ref=read(q/"settings.json")
    assert ref==fore.design(h,a,i,"open")
    reader,port,light,tiles=fore.optic.writer(h,a,i,"open",ref)
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    nets=fit(h,a,i,k,pins,ref)
    bundle=study(capture(h,a,i,part),eyes(pins,light,tiles),pins)
    assert len(bundle[1])==(48 if part=="paper" else 4)
    scores=compare(bundle,nets)
    decisions=passed(scores) if part=="paper" else -1
    res=dict(summary=scores,images=bundle[-1],decision=decisions,setup=signature(cfg))
    put(p/"settings.json",cfg,replay)
    sha=put(p/"result.json",res,replay)
    if replay:
        put(p/"restart.json",dict(verified=1,result=sha))
    for name in MODES:
        x=scores[name]["counts"]
        print(name,x["all3"],x["name_hit"],x["job_hit"],x["item_hit"],x["both"],x["eligible"])
    print(part,decisions,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],"--restart" in sys.argv)

"""HANGTAG. Privileged decompositions of original decisions. None can issue an answer."""
from pathlib import Path
import sys,time,math,re,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotbox_live as base
import ballotboxr_fit as command
import switchplate_run as previous
from switchplate_run import (fit,c,cell,torch,pin,read,save,contact,order,decode,yes,sha,fingerprint)
from switchplate_counts import rows
from foundry_cases import POINT

ROOT="v2hangtag28"
CUTS=("full","plain","focus","rows","both","disconnect","wrong","sham")


def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and d.resolve()==d and i in (1,2,3)
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def check(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def code():
    return dict(previous=pin(previous.code()),command=pin(command.code()),source=pin(base.code()),run=sha(Path(__file__)))


def inputs(h,out,i):
    floor,layer,s,origin=fit.source(h,out,i)
    vote,f=command.load(h,i,"guide")
    assert f["cfg"]["source"]["threader"]==fingerprint(layer.state_dict())
    reader,trained=fit.load(h,i,"guide")
    assert trained["cfg"]["source"]==origin
    holder=command.Receiver(layer,vote)
    vr,=[z for z in rows("runs","ballotboxr")if z["seed"]==i and z["arm"]=="guide"]
    sr,=[z for z in rows("runs","switchplate")if z["seed"]==i and z["course"]=="guide"]
    br,=[z for z in rows("runs","bellwire")if z["seed"]==i and z["source"]=="ballotboxrlive"]
    assert vr["model"]==fingerprint(holder.state_dict())and vr["final"]==f["mark"]["file"]
    assert sr["endpoint"]==fingerprint(reader.state_dict())and sr["checkpoint"]==trained["mark"]["file"]
    return (floor,holder,s,reader),dict(vote=pin(vr),reader=pin(sr),trace=pin(br),source=origin)


def positions(z):
    line,=z[-1]["ask"]
    suffix,=[p for p in POINT if line.endswith(" "+p)]
    common=line[:-len(suffix)].rstrip()
    words=re.findall("[a-z]+",common.lower())
    _,_,site,anchor,links=c.labels((line,None,"tool",z[6][0],None))
    other,=[p for p,_ in links if words[p]!=words[anchor]]
    assert words[site]==z[6][0][0]and len(links)==2
    return common,len(words),site,anchor,links,other


def readout(seen,attention,p):
    n,t=attention.shape
    v=seen[1]
    keys=v[:,:,:cell.ADDR]/math.sqrt(cell.ADDR)
    align=(keys@keys.transpose(1,2)).clamp(0.,1.).square().square()
    align=align.masked_fill(torch.eye(t,dtype=torch.bool),0.)
    votes=(attention[:,None]@align).squeeze(1)
    links=(votes[:,None]@p).squeeze(1)
    weights=links/links.sum(1,True).clamp_min(1.e-8)
    return (weights[:,None]@v).squeeze(1),weights


def block(stack,before,markers,setup,task):
    floor,layer,s,reader=stack
    rows0=[base.prompt(j,*task)for j in base.IDS]
    lines,role=zip(*rows0,strict=True)
    assert all(line.startswith(v[0]+" ")for line,v in zip(lines,setup,strict=True))
    current,_=contact(stack,lines,before)
    gate,start,scores,sites,evidence,read0,hold,sig=current[-1]
    roles=[z[6][0]for z in markers];other=[z[6][1]for z in markers]
    received=yes(s,decode(s,current[1][0]),roles)
    choice=current[5][0].argmax(1)
    seen=s.lines(lines)
    n,t=start.shape
    ideal=torch.zeros(n,t,t)
    for j,z in enumerate(setup):
        for x,y in z[4]:ideal[j,x,y]=1.
    length,correct,wanted,rival=[torch.tensor([z[k]for z in setup])for k in (1,2,3,5)]
    index=torch.arange(n)
    actual=start.softmax(1)
    selected=scores.softmax(2)[:,:,:t]
    quiet=selected*(torch.arange(t)[None,:,None]<length[:,None,None])
    plain=s.lines([z[-1]["ask"][0]for z in markers])
    _,p0,q0,_,h0=reader(plain)
    table={}
    for cut in CUTS:
        where,attn,edges=seen,actual,selected
        if cut=="plain":where,attn,edges=plain,p0.softmax(1),q0.softmax(2)[:,:,:-1]
        if cut in ("focus","both","wrong"):
            attn=cell.F.one_hot(rival if cut=="wrong"else wanted,t).float()
        if cut in ("rows","both"):edges=ideal
        if cut=="disconnect":edges=quiet
        if cut=="sham":attn,edges=attn.clone(),edges.clone()
        value,weights=readout(where,attn,edges)
        if cut in ("full","sham"):assert torch.equal(value,evidence)
        if cut=="plain":assert torch.equal(value,h0)
        triple=cell.apply(floor,before[0],value)
        if cut=="full":assert torch.equal(triple,sig)
        answer=decode(s,triple)
        hits=yes(s,answer,roles)
        false=yes(s,answer,other)
        item=attn.argmax(1)
        data=dict(top=item==wanted,before=item<wanted,following=(item>wanted)&(item<length),
                  suffix=item>=length,address=weights.argmax(1)==correct,holder=hits[:,1],
                  word=hits[:,0],place=hits[:,2],triple=hits.all(1),opposite=false.all(1))
        table[cut]=[{**{k:int(v[j])for k,v in data.items()},
                    "goal":round(float(attn[j,wanted[j]])*1.e6),
                    "mass":round(float(weights[j,correct[j]])*1.e6)}for j in index]
        if cut=="sham":assert table[cut]==table["full"]
    return [dict(j=j,case=b,wording=task[0],test=task[1],order=task[2],prompt=pin((lines[j],)),
             target=role[j],roleid=int(choice[j]),opened=int(read0[j,0]>0),contact=int(received[j,0]),
             person=int(received[j,1]),place=int(received[j,2]),measures={k:table[k][j]for k in CUTS})
             for j,b in enumerate(base.IDS)]


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and c.validate()==fit.DECK
    start=time.monotonic()
    check(h,start)
    d=folder(h,i);d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    stack,origin=inputs(h,out,i)
    markers=[c.deck()[j]for j in base.IDS]
    setup=[positions(z)for z in markers]
    _,before=contact(stack,[z[5]for z in markers])
    cfg=dict(seed=i,source=origin,pre=fingerprint(before),code=code(),engine=str(torch.__version__))
    reverse=phase=="repeat"
    results={t:block(stack,before,markers,setup,t)for t in order(base.BRANCH,reverse)}
    assert cfg["pre"]==fingerprint(before)
    flat=[u for t in base.BRANCH for u in results[t]]
    from bellwire_counts import SOURCES
    ref=[v for v in rows("items","bellwire")if v["seed"]==i and v["source"]==SOURCES[0]]
    assert len(flat)==len(ref)==288
    for p,q in zip(flat,ref,strict=True):
        assert all(p[k]==q[k]for k in p if k!="measures"),(p["case"],[k for k in p if k!="measures"and p[k]!=q[k]])
    proof=dict(cfg=cfg,items=flat)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    check(h,start)
    if dest.exists():assert read(dest)["proof"]==proof and read(dest)["stamp"]==stamp
    else:save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    print("HANGTAG",phase,i,stamp[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for s in sys.argv[4:]:run(h,out,int(s),sys.argv[3])

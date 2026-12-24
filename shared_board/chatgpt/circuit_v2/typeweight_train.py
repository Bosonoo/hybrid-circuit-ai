"""TYPEWEIGHT. Which part of a practice reply actually teaches the writer?"""
from pathlib import Path
import sys,re
from collections import Counter
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import braid_train as b
from braid_train import data,c,w,fit,ref

ARMS={"focus":"twice","rotate":"twice","once":"once","gru":"gru"}
MASS=.5


def home(h,i,a="audit"):
    p=h/f"v2typeweight{i}"/a
    p.mkdir(parents=True,exist_ok=True)
    return p


def scripts():
    return dict(b.scripts(),typeweight_train=w.digest(Path(__file__)))


def align(tok,ids,word):
    # Training labels only. No access to this function in the model.
    text=tok.decode([x-8 for x in ids])
    span=re.search(r"\b"+re.escape(word)+r"\b",text,flags=re.I)
    if span is None:return [],"absent"
    track=tok.encode(text)
    if [x+8 for x in track.ids]!=ids:return [],"tokenization"
    start,end=span.span()
    positions=[j for j,(a,z)in enumerate(track.offsets)if a<end and z>start and z>a]
    used={p for j in positions for p in range(*track.offsets[j])}
    if (not positions or positions!=list(range(min(positions),max(positions)+1))
            or not set(range(start,end)).issubset(used)):
        return [],"ambiguous"
    return positions,"ok"


def course(h,i):
    link,rows,info,port,words=b.lesson(h,i)
    root=b.root(h,i)
    audit=w.read(root/"check.json")["proof"]
    assert audit["plan"]==info and audit["identity"]==336 and audit["labels"]==audit["causal"]==1
    _,folder,_,_=ref.pack.package.paths(h,i)
    settings=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    src=folder/"forecast.i16"
    assert w.digest(src)==info["label"]
    label=torch.from_numpy(np.fromfile(src,dtype="<i2").reshape(1024,16,4,5)[settings["picks"]].astype("int64"))
    assert len(rows)==len(label)==128
    index=b.ordering(i)
    assert Counter(index)==dict.fromkeys(range(128),8)
    tok=b.tokenizer(h)
    table=[]
    mark=[]
    arms={"focus":[],"rotate":[]}
    for j,(row,tape)in enumerate(zip(rows,label,strict=True)):
        buf,pos,idx,u,y,s,target=row
        hit=tape.reshape(64,5)[pos]
        expected=link.cols[buf["y"]]
        mapping={k:s.clone()for k in arms}
        for choice in torch.where(hit[:,4]==2)[0].tolist():
            word=words[target[choice,0].item()]
            assert word==b.JOBS[hit[choice,1]][0]
            k=torch.where(idx==choice)[0]
            ids=expected[k].tolist()
            assert ids[-1]==3 and min(ids[:-1])>=8
            pieces,reason=align(tok,ids[:-1],word)
            total=s[k].sum()
            L=len(k)
            assert L>2 and abs(total.item()*len(pos)-1)<1.e-5
            shifted=[(p+L//2)%L for p in pieces]
            def share(x):return float(x[k[pieces]].sum()/total)
            if pieces:
                for name,sites in (("focus",pieces),("rotate",shifted)):
                    control=mapping[name]
                    control[k]*=(1.-MASS)
                    control[k[sites]]+=total*(MASS/len(sites))
                    assert abs(float(control[k].sum()-total))<1.e-7
            table.append(dict(batch=j,turn=choice,length=L,result=reason,pieces=len(pieces),
                     first=min(pieces)if pieces else -1,overlap=len(set(shifted)&set(pieces)),
                     total=float(total),before=share(s),focus=share(mapping["focus"]),
                     rotate=share(mapping["rotate"])))
        for arm,new in mapping.items():
            assert abs(float(new.sum()-s.sum()))<1.e-5 and (new>0).all()
            assert torch.equal(new[hit[:,4][idx]!=2],s[hit[:,4][idx]!=2])
            arms[arm].append((*row[:5],new,target))
        mark.append([ref.r.freeze(z)for z in (s,*mapping.values())])
    valid=[z for z in table if z["pieces"]]
    assert valid
    inspect=dict(lessons=len(table),aligned=len(valid),overlap=sum(bool(z["overlap"])for z in table),
                 posts=sum(len(r[1])for r in rows),records=table,
                 mean=sum(z["before"]for z in valid)/len(valid),
                 overall=sum(z["before"]*z["total"]for z in valid)/len(rows),
                 changed=sum(z["focus"]*z["total"]for z in valid)/len(rows))
    assert inspect["posts"]==3968
    plan=dict(program=scripts(),parent=w.digest(root/"check.json"),origin=w.stamp(info),
             exposure=w.stamp(index),mark=w.stamp(mark),evidence=w.stamp(table),labels=info["label"],
             seed=i,mass=MASS,fit=b.STEPS,reading=info["stamp"],author=audit["driver"])
    return link,rows,arms,plan,inspect,port


def check(h,i,link,rows,arms,plan,review):
    path=home(h,i)
    old=b.root(h,i,"twice")
    early=w.read(old/"pre.json")["proof"]
    later=w.read(old/"fit.json")["proof"]
    assert early["plan"]==later["plan"] and later["origin"]==w.digest(old/"pre.json")
    assert later["trained"]==w.digest(old/"extra.f32")
    order=b.ordering(i)
    layer=c.create(i,"twice",link.cols)
    assert w.flat(layer)==early["plan"]["entry"]
    opt=b.optimiser(layer)
    for j in range(110):
        metrics=b.update(layer,link,rows[order[j]],opt)
        assert metrics==early["trace"][j],j
        if j==99:assert w.flat(layer)==early["anchor"]
    assert w.flat(layer)==early["restart"]==later["restart"]
    assert early["trace"][100:]==later["trace"][:10]
    tests={}
    for a,t in ARMS.items():
        net=c.create(i,t,link.cols)
        panel=arms["rotate"if a=="rotate"else"focus"][order[0]]
        buf,pos,idx,u,y,s,target=panel
        other=(*panel[:-2],s.roll(1,0),target.roll(3,0))
        original=torch.cat((buf["fixed"],buf["base"]),1)
        assert torch.equal(b.adjust(net,link,panel)[0],original)
        opt=b.optimiser(net)
        r=b.update(net,link,panel,opt)
        z=b.update(net,link,panel,opt)
        v,f=b.adjust(net,link,panel)
        p,g=b.adjust(net,link,other)
        assert r[5]==0 and z[5]>0 and not torch.equal(v,original)
        assert torch.equal(v,p) and torch.equal(f,g)
        shifted=u.clone()
        shifted[pos%4>0]*=-1
        later=b.adjust(net,link,(buf,pos,idx,shifted,y,s,target))[0]
        start=pos[idx]%4==0
        assert torch.equal(later[start],v[start])and not torch.equal(later,v)
        tests[a]=dict(first=r,second=z,count=net.count)
    proof=dict(plan=plan,audit=review,controls=tests,parity=110,old=w.digest(old/"fit.json"),
               restart=w.flat(layer),causal=1)
    dest=path/"check.json"
    if dest.exists():assert proof==w.read(dest)["proof"]
    else:fit.write(dest,dict(proof=proof))
    print("TYPEWEIGHT audit",i,{k:v for k,v in review.items()if k!="records"},flush=True)


def train(h,i,phase):
    data.check(h)
    t=monotonic()
    link,rows,arms,plan,review,port=course(h,i)
    if phase=="check":
        check(h,i,link,rows,arms,plan,review)
        return
    checks=[]
    for seed in (1,2,3):
        source=h/f"v2typeweight{seed}"/"audit"/"check.json"
        record=w.read(source)["proof"]
        assert record["parity"]==110 and record["plan"]["program"]==scripts()
        if i==seed:assert record["plan"]==plan and record["audit"]==review
        assert record["audit"]["mean"]<.1
        checks.append(w.digest(source))
    order=b.ordering(i)
    for name,variant in ARMS.items():
        data.free(h)
        folder=home(h,i,name)
        net=c.create(i,variant,link.cols)
        opt=b.optimiser(net)
        meta=dict(plan=plan,checks=checks,arm=name,variant=variant,entry=w.flat(net),count=net.count)
        early=phase=="pre"
        file=folder/"point100.pt"
        dest=folder/(phase+".json")
        if dest.exists():
            old=w.read(dest)["proof"]
            assert old["spec"]==meta
            if early:assert w.digest(file)==old["point"]
            else:assert w.digest(folder/"extra.f32")==old["trained"]
            continue
        start=monotonic()
        if not early:
            receipt=folder/"pre.json"
            pre=w.read(receipt)["proof"]
            assert pre["spec"]==meta and w.digest(file)==pre["point"]
            checkpoint=torch.load(file,map_location="cpu",weights_only=True)
            assert checkpoint["spec"]==meta
            net.load_state_dict(checkpoint["model"],strict=True)
            opt.load_state_dict(checkpoint["opt"])
            assert w.flat(net)==pre["anchor"]
        log=[]
        proof=dict(spec=meta)
        panels=arms["rotate"if name=="rotate"else"focus"]
        for j in range(0 if early else 100,110 if early else b.STEPS):
            if j%128==0:data.free(h)
            row=b.update(net,link,panels[order[j]],opt)
            if j<2:assert row[1]>0 and (row[5]>0)==bool(j)
            log.append(row)
            if j==99:
                proof["anchor"]=w.flat(net)
                proof["point"]=b.weights(file,dict(spec=meta,model=net.state_dict(),opt=opt.state_dict()))
            if j==109:
                proof["restart"]=w.flat(net)
                if not early:assert proof["restart"]==pre["restart"] and log==pre["trace"][100:]
        proof["trace"]=log
        if not early:
            proof.update(origin=w.digest(receipt),trained=w.flat(net))
            assert proof["trained"]!=meta["entry"]
            fit.save(folder/"extra.f32",fit.native_bytes(net))
            assert w.digest(folder/"extra.f32")==proof["trained"]
        assert w.flat(port)==plan["reading"]
        fit.write(dest,dict(proof=proof,seconds=monotonic()-start,elapsed=monotonic()-t))
        print("TYPEWEIGHT",i,name,phase,len(log),round(monotonic()-t,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("check","pre","fit")
    train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])

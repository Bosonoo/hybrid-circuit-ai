"""SALTER. Freeze every author, remove the request or switch components."""
import sys
from pathlib import Path
from time import monotonic
import os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickerr_run as job
from wickerr_run import base as w,c,cell
from willow_run import codes


def factors(mask):
    assert 0<=mask<16
    for j,(jobs,tools)in enumerate(c.c.held()):
        versions=c.c.SETUP[j%4],c.f.RESERVE[j%2]
        shape=tuple(versions[int(bool(mask&(1<<k)))][k]for k in range(3))
        rows=[]
        for k,(a,b)in enumerate(c.c.DIRECTIONS):
            ref=c.f.scene("far"if mask&8 else "common",j,k)
            z=c.c.descriptions(jobs,tools,a,b,shape)
            assert c.target(z)==c.target(ref)
            if mask in (0,15):assert z["setup"]==ref["setup"]
            for request in ref["ask"]:rows.append((z["setup"]+" "+request,c.target(z)))
        yield rows


def prefix(panel):
    for j,rows in enumerate(c.held(panel)):
        early=[]
        for n,(text,y)in enumerate(rows):
            if panel in c.f.MODES:ask=c.f.scene(panel,j,n//4)["ask"]
            elif panel in ("qualifier","negated"):ask=c.f.scene("common",j,n//4)["ask"]
            else:ask=c.w.ASK
            tail=" "+ask[n%4]
            assert text.endswith(tail)
            early.append((text[:-len(tail)],y))
            if n%4:assert early[n]==early[n-1]
        yield early


def layers(v):
    return dict(hit=v["hit"],ties=v["ties"],raw=v["raw"],predicted=c.stamp(v["prediction"]))


def original(h,i,arm,course):
    root=job.previous(h,i,course,arm)
    new=job.path_for(h,i,course,arm)
    read=w.read(new/"replay.json")["proof"]
    assert read==w.read(new/"exam.json")["proof"]
    net=cell.make(i,arm)
    assert job.configure(i,net,arm,course)==read["config"]
    path=root/"model.pt"
    fit=w.read(root/"fit.json")["proof"]
    assert w.digest(path)==fit["weight"]and w.digest(root/"fit.json")==read["trained"]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    assert w.mass(net)==fit["trained"]==read["model"]
    return net.eval(),read,w.digest(new/"replay.json")


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and phase in ("exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=h/f"v2salter{i}"
    folder.mkdir(exist_ok=True)
    def order(xs):return list(reversed(list(xs)))if phase=="replay"else xs
    def dataset(source):
        table,packs,stats=w.data(source)
        return [w.inputs(table,p)for p in packs],stats["deck"]
    current={k:dataset(c.held(k))for k in c.TESTS}
    stop={k:dataset(prefix(k))for k in c.TESTS}
    mix={k:dataset(factors(k))for k in range(16)}
    assert current["common"][1]==mix[0][1]and current["far"][1]==mix[15][1]
    for course in order(c.COURSE):
        for arm in order(c.ARMS):
            net,earlier,identity=original(h,i,arm,course)
            script={name:w.digest(Path(__file__).with_name(name+".py"))for name in ("willow_run","salter_run")}
            proof=dict(seed=i,course=course,arm=arm,identity=identity,author=w.mass(net),code=script,
                       messages={},forms={})
            start=monotonic()
            for p in order(c.TESTS):
                full,top=current[p]
                short,low=stop[p]
                assert earlier["held"][p]["deck"]==top
                result=dict(source=top,prefix=low,rows={})
                for j in order(range(24)):
                    x,n,y=full[j]
                    before,length,b=short[j]
                    assert torch.equal(b,y)
                    z=codes(net(x,n),y)
                    old=earlier["records"][p][str(j)]["reads"]["ordinary"]
                    assert z["raw"]==old["fingerprint"]and z["prediction"]==old["answer"]
                    u=codes(net(before,length),y)
                    record=dict(full=layers(z),early=layers(u))
                    if arm!="gru":
                        m,q=net.signals(x,n)
                        a,r=net.signals(before,length)
                        assert codes(net.read(m,q),y)==z and codes(net.read(a,r),y)==u
                        record.update(query=layers(codes(net.read(m,r),y)),matrix=layers(codes(net.read(a,q),y)))
                    result["rows"][str(j)]=record
                proof["messages"][p]=result
            for mask in order(range(16)):
                batches,deck=mix[mask]
                z={}
                for j in order(range(24)):
                    x,n,y=batches[j]
                    z[str(j)]=layers(codes(net(x,n),y))
                    if mask in (0,15):
                        p="far"if mask else "common"
                        assert z[str(j)]==proof["messages"][p]["rows"][str(j)]["full"]
                proof["forms"][str(mask)]=dict(deck=deck,rows=z)
            assert w.mass(net)==proof["author"]
            dest=folder/(course+"_"+arm)
            dest.mkdir(exist_ok=True)
            if phase=="replay":assert proof==w.read(dest/"exam.json")["proof"]
            w.save(dest/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
            print(i,course,arm,phase,round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    with torch.inference_mode():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])

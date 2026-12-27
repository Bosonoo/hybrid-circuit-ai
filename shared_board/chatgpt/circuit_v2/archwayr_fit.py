"""ARCHWAYR. Reuse the frozen sensor, lesson extraction, joint loss and initialisation."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_cases as w
import archway_fit as before
from archway_fit import (Gate,PARAMETERS,ARMS,torch,cell,F,base,parent,make,stream,update,guard,studio,
        checkpoint,snapshot,read,save,fingerprint,sha,pin)

LESSONS=("0d9319ac76c6bd91391c750db34982fc20abfadf59770109f59a1380ec044205",
         "c9093a10aa03c8a97ec193d136ef3318c516b0c8d65a4167d5190f4d1dea926b",
         "6bb94b6a4d2b5beeb8abf0757ed29b5aac1e9b0682282910a77f3e8d89dee3b6")
DECK="f155869b78445bbc73996b567e68c15102785be31043e6beb995d0269c2e38aa"


def code():
    return {**before.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("archwayr_fit","archwayr_cases")}}


def root(home):
    d=home/"v2archwayr27"
    assert d.resolve()==d and d==home/"v2archwayr27"
    d.mkdir(exist_ok=True)
    return d


def path(home,i,arm=None):
    return before.path(root(home),i,arm)


def source(home,i,a,layer,s):
    encoder,old=parent.load(home,i,cell.PRE[a])
    work=[w.study(i,t)for t in range(w.COUNT)]
    program=stream(i)
    assert pin(work)==LESSONS[i-1]and len(program)==w.STEPS
    enc=fingerprint(encoder.state_dict())
    pre=fingerprint(layer.state_dict())
    packed=[make(layer,s,encoder,t)for t in work]
    assert enc==fingerprint(encoder.state_dict())and pre==fingerprint(layer.state_dict())
    return packed,dict(writer=studio.evidence(i,"mixed")["model"],code=code(),practice=pin(work),
              test=DECK,order=pin(program),steps=w.STEPS,batch=w.PER,lr=.004,clip=1,
              engine=str(torch.__version__),i=i,view=fingerprint(s.body),payload=fingerprint(packed),
              floor=pre,encoder=enc,previous=old["mark"])


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==arm and cfg["i"]==i
    assert cfg["code"]==code()and cfg["added"]==PARAMETERS[arm]and end["replay"]==10
    assert cfg["writer"]==studio.evidence(i,"mixed")["model"]and cfg["practice"]==LESSONS[i-1]
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==w.STEPS
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==w.STEPS and len(pre["rows"])==110 and pre["rows"]==end["rows"][:110]
    for f,j in ((pre,100),(end,w.STEPS)):
        r=checkpoint(d,j,cfg,f["mark"])
        assert r["log"]==pin(f["rows"][:j])and fingerprint(r["net"])==f["rows"][j-1]["model"]
    model=Gate(arm)
    model.load_state_dict(r["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def phase(home,i,key,arms=ARMS):
    start=time.monotonic()
    assert w.manifest()==DECK
    old,s=base.load_base(home,i)
    layer=base.load(home,i,"keep",old)[0]
    for a in arms:
        packet,first=source(home,i,a,layer,s)
        _,ref=before.load(home,i,a)
        assert all(first[k]==ref["cfg"][k]for k in
            ("writer","view","order","steps","batch","lr","clip","floor","encoder","previous"))
        # The original optimiser always uses identical seeds for the same index.
        before.fit(root(home),i,a,key,packet,first)
        v=read(path(home,i,a)/(key+".json"))
        assert v["cfg"]["first"]==ref["cfg"]["first"]
        assert all(q["index"]==ref["rows"][q["j"]-1]["index"]for q in v["rows"])
        del packet
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:
        bits=tag.split("/")
        assert len(bits)in (1,2)
        phase(Path(sys.argv[1]),int(bits[0]),sys.argv[2],bits[1:]or ARMS)

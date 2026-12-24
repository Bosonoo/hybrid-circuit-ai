"""FLYLINING. Frozen input-to-contact reproduction, then examiner-only interventions."""
import sys,json,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flygap_run as g
from flygap_run import old,train,seal,c,lib
MODES=("hard","cross")
CLOCKS=("ordinary","both")
PANELS=("fresh","broken","after","burst")
NUMBER=dict(raw=0,bag=13,coat=14)
BRANCHES=tuple(a+"_"+b for a in ("bag","coat")for b in NUMBER)+("perfect",)



def script():
    return dict(gap=g.script(),self=seal(Path(__file__).read_bytes()))


def site(h,i):
    assert i in (1,2,3)
    return h/f"v2flylining{i}"


def swap(x):
    r=x.clone()
    r[...,13]=x[...,14]
    r[...,14]=x[...,13]
    return r


def scrub(x,w,k):
    if not k:return x
    t=x.clone()
    t[...,6:12]=torch.where(w[...,k,None].bool(),w[...,6:12],x[...,6:12])
    return t


def changed(contacts,want,key):
    if key=="perfect":return swap(want)
    face,fix=key.split("_")
    signal=scrub(contacts,want,NUMBER[fix])
    return signal if face=="bag"else swap(signal)


def summary(out,target,point,end):
    # No hidden person appears anywhere on the input side of the real reader.
    j=torch.arange(len(point[0]))
    truth=target[point,j]
    seen=out[point,j]
    assert len(point)==13 and len(j)==48
    def total(x):return int(x.long().sum())
    info=[]
    for ix in (13,14):
        is_kind=truth[1:,:,ix].bool()
        # First event in group h varies clause order with h, the first
        # four groups start with the move and the retained item in turn.
        t=torch.arange(1,13)[:,None]
        who=(j//12)[None,:]
        for order in (0,1):
            keep=is_kind&((t+who)%2==order)
            a=truth[1:,:,6:12]
            b=seen[1:,:,6:12]
            dropped=(a>b).any(-1)
            extra=(a<b).any(-1)
            bad=(dropped|extra)
            kind=seen[1:,:,ix]==0
            wrong=(truth[1:]!=seen[1:]).any(-1)
            info.append(dict(kind=ix,order=order,n=total(keep),lost=total(keep&dropped&~extra),
              new=total(keep&extra&~dropped),both=total(keep&extra&dropped),
              people=total(keep&bad),miss=total(keep&kind),fault=total(keep&wrong)))
    bad=(target!=out).any(-1)
    return dict(opening=total((truth[0]!=seen[0]).any(-1)),extra=total(bad&target[...,15].bool()),
                faults=info)


def code(answers):
    s=lambda v:"".join("abcdefx"[i]for i in v)
    return ["".join(s(row[j:j+12])for row in answers.tolist())for j in range(0,48,12)]


def one(obs,model,holder,ref,rev):
    x,want,y,end,dots=obs
    z,h=model.flow(x)
    contact=c.contacts(z)
    assert ref["seen"]==seal(x)and ref["reader"]==seal(z,h)and ref["levels"]==seal(contact)
    assert ref["judge"]==seal(want,y,end,dots)
    assert torch.equal(swap(swap(contact)),contact)
    record=summary(contact,want,dots,end)
    record.update(seen=seal(x),reader=seal(z,h),levels=seal(contact),judge=ref["judge"],out={})
    j=torch.arange(x.size(1))
    for name in BRANCHES[::rev]:
        drive=changed(contact,want,name)
        logits,states=holder.flow(drive)
        assert torch.isfinite(states).all()
        a=old.labels(logits[dots,j])
        b=old.labels(logits[end,j])
        mark=seal(logits,b,a[-1])
        if name=="bag_raw":
            assert mark==ref["answers"]and seal(states)==ref["states"]
            assert all([int(s),int(v),int(f)]==r[:3]for s,v,f,r in zip(y[-1],b[-1],a[-1],ref["data"],strict=True))
        record["out"][name]=dict(signal=seal(drive),history=seal(states),result=mark,
                                choices=code(torch.cat((a,b[-1:]),0)))
    return record


@torch.no_grad()
def run(h,i,again):
    start=time.monotonic()
    root=site(h,i)
    root.mkdir(exist_ok=True)
    target=root/"exam.json"
    assert target.exists()==again and not (root/"replay.json").exists()
    base=g.folder(h,i,"slots")
    x,y=[json.loads((base/(k+".json")).read_bytes())["proof"]for k in ("exam","replay")]
    assert x==y and y["seed"]==i and y["code"]==g.script() and y["arm"]=="slots"
    writer={k:train.load(h,i,k,"joint")[0]for k in c.READERS}
    relay,rel,_=old.history.load(h,i,"slots")
    def verify():
        assert {k:lib.digest(m)for k,m in writer.items()}==y["readers"]
        assert lib.digest(relay)==y["relay"]==rel["last"]
    verify()
    proof=dict(seed=i,source=seal((base/"replay.json").read_bytes()),code=script(),
               holder=y["relay"],readers=y["readers"],tables={})
    if again:original=json.loads(target.read_bytes())["proof"]
    rev=-1 if again else 1
    for panel in PANELS[::rev]:
        for m in MODES[::rev]:
            for clock in CLOCKS[::rev]:
                key="_".join((m,clock,panel))
                net=g.Lexical(writer["rc"if m=="hard"else"gru"],clock)
                data=[one(v,net,relay,y["views"][key][j],rev)for j,v in enumerate(g.blocks(panel))]
                proof["tables"][key]=data
                if again:assert original["tables"][key]==data
        print("FLYLINING",i,panel,round(time.monotonic()-start,1),flush=True)
    if again:assert proof==original
    verify()
    lib.save(root/"replay.json"if again else target,dict(proof=proof,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[3]in ("exam","replay")
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=="replay")

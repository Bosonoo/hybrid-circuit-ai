"""SKEIN. Offline interventions. No assistance to the acting BATISTE models."""
from pathlib import Path
import math,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batiste_run as base
from batiste_run import read,save,torch,pin,b,sha,old,fit,SHORTER,freeze
from loom_cell import ADDR

ARMS=("sham","carry","switch","given","other")


class Point(torch.nn.Module):
    """Retain the current-line focus, values and writes, vary only retrieval."""
    def __init__(self,floor):
        super().__init__()
        self.floor=floor
        self.intervene=None

    def initial(self,n):return self.floor.initial(n)
    def activity(self,x):return self.floor.activity(x)
    def address(self,q):return self.intervene if self.intervene is not None else q.clone()
    def evidence(self,m,q,v):return self.floor.evidence(m,self.address(q),v)
    def return_signal(self,m,q,v):return self.floor.return_signal(m,self.address(q),v)


def path(home,i):
    assert i in (1,2,3)
    d=home/"v2skein27"/str(i)
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def scripts():
    return {**base.scripts(),"skein_run":sha(Path(__file__))}


def measure(talker,back,logs,watch):
    lens=talker.net.floor
    assert isinstance(lens,Point)
    deck=b.deck(talker.lex)
    assert pin(deck)==base.DECK
    def device(lines):
        return tuple(v.to(talker.allowed.device)for v in talker.surface.lines(lines))
    table={}
    for j in old.order(range(0,24,12),back):
        watch()
        section=deck[j:j+12]
        check=logs[str(j)]
        opening,h=talker.say([r[0]for r in section],limit=SHORTER)
        assert opening==check["pre"]and fit.fingerprint(h)==check["start"]
        choices={}
        for k in old.order(range(4),back):
            lines,targets=zip(*(b.command(account,j+m,k)for m,account in enumerate(section)))
            z,picked=talker.say(list(lines),h,limit=SHORTER)
            actual=check["arms"][str(k)]
            assert z==actual["ask"]and fit.fingerprint(picked)==actual["pick"]
            _,_,q,_=lens.activity(device(lines))
            assert freeze(q)==z["input"]
            choices[k]=(picked,q,targets)
        assert fit.fingerprint(h)==check["start"]
        for k in old.order(range(4),back):
            actual=check["arms"][str(k)]
            picked,q,targets=choices[k]
            flip=choices[k^1]
            assert all(a!=y for a,y in zip(targets,flip[2],strict=True))
            roles=[row[1][t]for row,t in zip(section,targets,strict=True)]
            def requested(twin):
                nouns=[row[1][t^twin][0]for row,t in zip(section,targets,strict=True)]
                return device(nouns)[1][:,0,:ADDR]/math.sqrt(ADDR)
            override=dict(sham=None,carry=q,switch=flip[1],given=requested(0),other=requested(1))
            assert not torch.equal(override["given"],override["other"])
            outcomes={}
            for mode in old.order(ARMS,back):
                watch()
                state=picked
                lens.intervene=override[mode]
                replies=[]
                marks=[]
                for m,u in enumerate((*b.NEXT,b.QUIET),1):
                    if m==3:lens.intervene=None
                    words=[u]*12
                    rec,tail=talker.say(words,state,limit=SHORTER)
                    origin=actual["returned"]["free"+str(m)]
                    if mode=="sham":assert rec==origin
                    # The injected address cannot change who wrote or what words were in the question.
                    assert rec["bank"]==origin["bank"]and rec["input"]==origin["input"]
                    if m==1:assert rec["marker"]==origin["marker"]and rec["drive"]==origin["drive"]
                    replies.append(rec)
                    if m<3:marks.append(base.observe(talker,state,words,roles,m,rec))
                    state=tail
                assert fit.fingerprint(picked)==actual["pick"]
                outcomes[mode]=dict(replies=replies,marks=marks,end=fit.fingerprint(state),
                   addr=freeze(override[mode])if mode!="sham"else "")
            table[str(j+k)]=outcomes
    assert lens.intervene is None
    return table


def parent(home,i):
    folder=base.path(home,i,"both")
    a,h=[read(folder/(k+".json"))for k in ("exam","repeat")]
    assert a["proof"]==h["proof"]and a["hash"]==h["hash"]==pin(a["proof"])
    assert a["proof"]["files"]==base.scripts()and a["proof"]["deck"]==base.DECK
    return a


@torch.no_grad()
def run(home,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    root=path(home,i)
    root.mkdir(exist_ok=True,parents=True)
    warm=[]
    def watch():
        assert sum(f.stat().st_size for f in root.iterdir()if f.is_file())<96*2**20
        warm.append(fit.old.status(home,t))
    watch()
    dest=root/(phase+".json")
    p=parent(home,i)
    back=phase=="repeat"
    if dest.exists():
        prior=read(dest)
        assert prior["proof"]["files"]==scripts()and prior["proof"]["original"]==p["hash"]
        assert pin(prior["proof"])==prior["hash"]
        if back:assert read(root/"exam.json")["proof"]==prior["proof"]
        return
    net,lex,s,config,n=base.ready(home,out,i,"both")
    before=fit.fingerprint(net.state_dict())
    assert before==p["proof"]["weights"]and config==p["proof"]["base"]and n==p["proof"]["n"]
    actor=base.Talk(net,lex,s,fit.PORT)
    old_floor=net.floor
    net["floor"]=Point(old_floor)
    try:table=measure(actor,back,p["proof"]["logs"],watch)
    finally:net["floor"]=old_floor
    assert fit.fingerprint(net.state_dict())==before
    proof=dict(seed=i,weights=before,original=p["hash"],files=scripts(),arms=list(ARMS),limit=SHORTER,
               engine=str(torch.__version__),ticks=actor.clock.ticks,logs=table)
    if back:assert read(root/"exam.json")["proof"]==proof
    watch()
    save(dest,dict(hash=pin(proof),proof=proof,seconds=time.monotonic()-t,
                   peak=torch.cuda.max_memory_allocated(),temp=max(warm)))
    print("SKEIN",i,phase,actor.clock.ticks,pin(proof)[:16],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for tag in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(tag),sys.argv[3])

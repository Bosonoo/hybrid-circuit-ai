"""BATISTE. Cross two previous changes without retraining. No answer injection."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batiste_cases as b
import farthreadr_fit as wide
import treadle_run as tr
from treadle_run import fit,torch,read,save,old,sha,freeze,Talk,cell,SHORTER
from batiste_cases import pin

TASK="batiste"
DECK="4ff024219dba1428fdbc193f2a0fafa81d817308344e33786b59141dde35028e"
QUESTIONS="5a803bd38a6f0a388bd8cf248f71561eb9bb048e3049a978f15eab609f4c3cbf"


def path(home,i,a):
    assert i in (1,2,3)and a in b.ARMS
    d=home/"v2batiste27"/(a+str(i))
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def scripts():
    return {**tr.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("batiste_run","batiste_cases","farthreadr_cases","farthreadr_fit","farthread_cell","farthread_fit")}}


def ready(home,out,i,a):
    assert a in b.ARMS
    lab,identity,_=tr.source(home,i,"mixed")
    base=identity["weights"]
    assert wide.ref(i)["writer"]==base==tr.ref(i)["earlier"]["writer"]
    net,lex,s,_=lab.ready(home,out,i,"mixed")
    assert fit.fingerprint(net.state_dict())==base
    config=dict(parent=base,wide="",carry="")
    if a in ("wide","both"):
        delta,lesson=wide.load(home,i,"wide","cuda")
        net["floor"]=wide.fit.Insert(net.floor,delta)
        config["wide"]=pin(lesson)
    if a in ("carry","both"):
        step,t=tr.load(home,i,"carry","cuda")
        net["treadle"]=step
        config["carry"]=sha(tr.path(home,i,"carry")/"fit.json")
    count=sum(p.numel()for p in net.parameters())
    assert count==52605371+wide.EXTRA*int(bool(config["wide"]))+580*int(bool(config["carry"]))
    return net,lex,s,config,count


def observe(talker,state,lines,roles,slot,rec):
    # Rerun the contacts on the *pre-response* state after the whole free
    # trajectory is complete. This is an examiner check only.
    obs=tuple(v.to(state[1].device)for v in talker.surface.lines(lines))
    after,(sig,mode),(_,focus,query)=cell.contact(talker.net.floor,state[1],obs)
    assert freeze(sig)==rec["signals"]and freeze(query)==rec["input"]and freeze(after)==rec["bank"]
    score=sig[:,slot*5:slot*5+5]@talker.net.relay.book.t()
    top=score.topk(2,-1)
    marks=[]
    for j,r in enumerate(roles):
        expected=list(talker.lex.ids(r[slot]))+[3]
        assert len(expected)<=5
        rank=top.indices[j,:len(expected),0].tolist()
        tied=top.values[j,:len(expected),0].eq(top.values[j,:len(expected),1]).any()
        address=-1
        if slot==0:
            words=b.pattern.findall(lines[j])
            assert words.count(r[0])==1
            live=focus[j,:len(words)]
            assert len(words)==int(obs[2][j].sum())
            address=int(live[words.index(r[0])]>live[[k for k in range(len(words))if words[k]!=r[0]]].max())
        marks.append(dict(query=freeze(query[j:j+1]),signal=freeze(sig[j:j+1]),
                     available=int(rank==expected and not tied),focus=address))
    return marks


def visit(talker,home,i,back,watch):
    deck=b.deck(talker.lex)
    assert pin(deck)==DECK
    trials={(j,k):b.command(row,j,k)for j,row in enumerate(deck)for k in range(4)}
    assert pin(sorted(s for s,_ in trials.values()))==QUESTIONS
    evidence={}
    for j in old.order(range(0,24,12),back):
        watch()
        section=deck[j:j+12]
        pre,base=talker.say([r[0]for r in section],limit=SHORTER)
        start=fit.fingerprint(base)
        arms={}
        for k in old.order(range(4),back):
            watch()
            text,ix=zip(*(trials[n,k]for n in range(j,j+12)))
            roles=[r[1][t]for r,t in zip(section,ix,strict=True)]
            ask,picked=talker.say(list(text),base,limit=SHORTER)
            choice=fit.fingerprint(picked)
            answered={}
            probes=[(base,list(text),0,ask,"ask")]
            for branch in old.order(("free","direct","named"),back):
                now=base if branch=="direct"else picked
                lines=(list(zip(*(b.direct(row[0])for row in roles)))if branch!="free"else
                       [[u]*12 for u in (*b.NEXT,b.QUIET)])
                for m,turn in enumerate(lines,1):
                    key=branch+str(m)
                    rec,state=talker.say(list(turn),now,limit=SHORTER)
                    if m<3:probes.append((now,list(turn),m,rec,key))
                    now=state
                    answered[key]=rec
            marks={key:observe(talker,previous,turn,roles,m,rec)for previous,turn,m,rec,key in probes}
            assert fit.fingerprint(base)==start and fit.fingerprint(picked)==choice
            arms[str(k)]=dict(ask=ask,pick=choice,returned=answered,mark=marks)
        evidence[str(j)]=dict(pre=pre,start=start,arms=arms)
    return evidence


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    now=time.monotonic()
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<64*2**20
        temps.append(fit.old.status(home,now))
    watch()
    dest=d/(phase+".json")
    back=phase=="repeat"
    if dest.exists():
        q=read(dest)
        assert q["hash"]==pin(q["proof"])and q["proof"]["files"]==scripts()
        if back:assert read(d/"exam.json")["proof"]==q["proof"]
        return
    net,lex,s,config,n=ready(home,out,i,a)
    talker=Talk(net,lex,s,fit.PORT)
    before=fit.fingerprint(net.state_dict())
    logs=visit(talker,home,i,back,watch)
    assert fit.fingerprint(net.state_dict())==before
    proof=dict(seed=i,arm=a,files=scripts(),engine=str(torch.__version__),limit=SHORTER,
              weights=before,n=n,base=config,deck=DECK,commands=QUESTIONS,mask=freeze(talker.allowed),
              ticks=talker.clock.ticks,logs=logs)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(dest,dict(hash=pin(proof),proof=proof,seconds=time.monotonic()-now,peak=torch.cuda.max_memory_allocated(),
                   temp=max(temps)))
    print("BATISTE",i,a,phase,talker.clock.ticks,pin(proof)[:18],round(time.monotonic()-now,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])

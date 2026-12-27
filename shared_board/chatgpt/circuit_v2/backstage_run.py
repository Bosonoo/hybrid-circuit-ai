"""BACKSTAGE. One frozen author, its own words and a later question. No page."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backstage_say as voice
import playhouse_read as parent
from backstage_cases import DRAFTS,PHASES,QUESTIONS,pin
from playhouse_read import sha,read,rows,torch,fingerprint,w,tr,save,LIMIT
from keystone_read import old
ARM="linked"


def scripts():
    return {**parent.scripts(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
                      ("backstage_cases","backstage_say","backstage_run")}}


def folder(home,i):
    d=home/"v2backstage28"/str(i)
    assert i in (1,2,3)and home.is_dir()and d.resolve()==d
    assert not any((h/".git").exists()for h in (d,*d.parents))
    return d


def original(home,i):
    r,=[v for v in rows("writers","playhouse")if v["seed"]==i and v["arm"]==ARM]
    d=parent.path(home,i,ARM)
    assert sha(d/"repeat.json")==r["repeat"]
    a,b=[read(d/(name+".json"))for name in ("exam","repeat")]
    p=a["proof"]
    assert b["proof"]==p and p["scripts"]==parent.scripts()
    assert pin(p)==r["exam"]==a["stamp"]==b["stamp"]
    assert p["model"]["model"]==r["model"]and p["deck"]==tr.PIN==pin(w.deck())
    return p,r


def examine(t,i,record,rev,watch):
    def emit(lines,state,u=None):
        digest=fingerprint(state)if state is not None else None
        out=t.say(lines,state,limit=LIMIT,uniform=u)
        if state is not None:assert fingerprint(state)==digest
        return out
    def ask(start,first):
        rows={}
        quiet=(k for k in QUESTIONS if not first or k in ("now","thanks"))
        for k in old.order(list(quiet),rev):
            watch()
            reply,across=emit([QUESTIONS[k]]*12,start)
            rows[k]=reply
            if k=="thanks":
                rows["later"],_=emit([QUESTIONS["now"]]*12,across)
                rows["between"]=fingerprint(across)
        return rows
    visits=w.deck()
    result={}
    assert set(QUESTIONS)=={"now","other","thanks","stop","person","site"}
    for j in old.order(range(0,48,12),rev):
        watch()
        ref=record[str(j)]["both"]
        batch=visits[j:j+12]
        anchor=None
        for k in range(4):
            greeting,anchor=emit([v[0][k]for v in batch],anchor)
            assert greeting==ref["opening"][k]
        assert fingerprint(anchor)==ref["origin"]
        prompts=[v[1][w.BRANCH.index("story")]for v in batch]
        trials={}
        for a in old.order(PHASES,rev):
            if a=="initial":
                trials[a]=ask(anchor,True)
                continue
            watch()
            u=voice.draws(i,j)if a=="draw"else None
            story,end=emit(prompts,anchor,u)
            mark=fingerprint(end)
            if a=="greedy":
                baseline=ref["branches"]["story"]
                assert story==baseline["log"]and mark==baseline["end"]
            # These are structure checks. No question depends on story content.
            assert torch.equal(end[1],end[1].clamp(-1.,1.))
            trials[a]=dict(story=story,mark=mark,bank=fingerprint(end[1:]),**ask(end,False))
        assert trials["greedy"]["bank"]==trials["draw"]["bank"]
        assert fingerprint(anchor)==ref["origin"]
        result[str(j)]=dict(origin=ref["origin"],trials=trials)
    return result


@torch.no_grad()
def run(home,out,i,stage):
    assert stage in ("exam","repeat")
    d=folder(home,i)
    d.mkdir(parents=True,exist_ok=True)
    f=d/(stage+".json")
    if f.exists():
        a=read(f)
        assert pin(a["proof"])==a["stamp"]and a["proof"]["source"]==scripts()
        if stage=="repeat":assert a["proof"]==read(d/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(parent.fit.old.status(home,start))
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert torch.cuda.max_memory_allocated()<6.5*2**30 and time.monotonic()-start<3600
    watch()
    p,r=original(home,i)
    policy,model=parent.act(home,out,i,ARM)
    assert model==p["model"]
    actor=object.__new__(voice.Talk)
    actor.__dict__.update(vars(policy))
    assert actor.net is policy.net and actor.clock is policy.clock
    clock=actor.clock.ticks
    data=examine(actor,i,p["records"],stage=="repeat",watch)
    assert fingerprint(actor.net.state_dict())==r["model"]
    proof=dict(seed=i,base=r["exam"],model=r["model"],probes=pin(QUESTIONS),source=scripts(),
               limit=LIMIT,results=data,ticks=actor.clock.ticks-clock,engine=str(torch.__version__))
    if stage=="repeat":assert proof==read(d/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,warm=max(temps),
              peak=torch.cuda.max_memory_allocated()))
    print("BACKSTAGE",i,stage,pin(proof)[:14],proof["ticks"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for x in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(x),sys.argv[3])

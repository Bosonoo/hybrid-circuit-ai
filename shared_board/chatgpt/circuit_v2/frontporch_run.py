"""FRONTPORCH. Frozen uninterrupted conversations on new role assignments."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_cases as cases
import playhouse_read as parent
import bookcloth_read as start
from playhouse_read import pin,torch,sha,read,save,fingerprint,rows,LIMIT
from frontporch_cases import deck,WRITERS,STYLES,PANELS,ORDER
PIN="33b96e4556f200160772cc78505c635cad1126486215f912cf3d8532c27732e5"


def scripts():
    return {**parent.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                                  ("frontporch_cases","frontporch_run")}}


def folder(home,i,a):
    assert i in cases.STARTS and a in WRITERS
    d=home/"v2frontporch28"/(a+str(i))
    assert d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    return d


def reference(i,a):
    orig=a=="original"
    r,=[q for q in rows("writers","bookcloth"if orig else "playhouse")
         if q["seed"]==i and q["arm"]==("rc"if orig else a)]
    return r


def actor(home,out,i,a):
    r=reference(i,a)
    if a=="original":
        path=start.path(home,i,"rc")
        policy,info=start.act(home,out,i,"rc")
    else:
        path=parent.path(home,i,a)
        policy,info=parent.act(home,out,i,a)
    x,y=[read(path/(w+".json"))for w in ("exam","repeat")]
    assert x["proof"]==y["proof"]and pin(x["proof"])==x["stamp"]==y["stamp"]==r["exam"]
    assert sha(path/"repeat.json")==r["repeat"]
    assert info["model"]==r["model"]==fingerprint(policy.net.state_dict())
    assert info["n"]==sum(p.numel()for p in policy.net.parameters())==52631190
    assert policy.clock.buf.shape[0]==12
    return policy,r


def examine(t,rev,watch):
    assert pin(deck())==PIN
    logs={}
    for panel in PANELS[::-1]if rev else PANELS:
        histories={style:[r for r in deck()if r["wording"]==style and r["panel"]==panel]for style in STYLES}
        def prompts(style,k):return [x["lines"][k]for x in histories[style]]
        msg=prompts(STYLES[0],0)
        assert len(msg)==12 and msg==prompts(STYLES[1],0)and msg[::2]==msg[1::2]
        watch()
        heard,origin=start.voice.Talk.say(t,msg,None,LIMIT,"both")
        assert all(torch.equal(v[::2],v[1::2])for v in origin)
        saved=fingerprint(origin)
        branches={}
        for style in STYLES[::-1]if rev else STYLES:
            s=origin
            serial=[]
            for k in range(1,len(ORDER[panel])):
                watch()
                turn,s=start.voice.Talk.say(t,prompts(style,k),s,LIMIT,"both")
                serial.append(turn)
            assert fingerprint(origin)==saved
            branches[style]=dict(replies=serial,end=fingerprint(s))
        logs[panel]=dict(opening=heard,after=saved,visits=branches)
    return logs


@torch.no_grad()
def run(home,out,i,a,stage):
    assert stage in ("exam","repeat")
    d=folder(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    f=d/(stage+".json")
    if f.is_file():
        p=read(f)
        assert pin(p["proof"])==p["stamp"] and p["proof"]["scripts"]==scripts()
        if stage=="repeat":assert p["proof"]==read(d/"exam.json")["proof"]
        return
    begin=time.monotonic()
    temps=[]
    def watch():
        temps.append(parent.fit.old.status(home,begin))
        assert time.monotonic()-begin<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(q.stat().st_size for q in d.parent.rglob("*")if q.is_file())<2**30
    watch()
    t,r=actor(home,out,i,a)
    before=t.clock.ticks
    seen=examine(t,stage=="repeat",watch)
    assert fingerprint(t.net.state_dict())==r["model"]
    proof=dict(seed=i,arm=a,limit=LIMIT,deck=PIN,model=r["model"],parent=r["exam"],engine=str(torch.__version__),
               scripts=scripts(),ticks=t.clock.ticks-before,logs=seen)
    if stage=="repeat":assert proof==read(d/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
    print("FRONTPORCH",i,a,stage,proof["ticks"],pin(seen)[:12],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    ids=sys.argv[4:]
    rev=sys.argv[3]=="repeat"
    for s in ids[::-1]if rev else ids:
        for a in WRITERS[::-1]if rev else WRITERS:
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(s),a,sys.argv[3])

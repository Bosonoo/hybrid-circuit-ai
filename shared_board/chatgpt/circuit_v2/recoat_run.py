"""RECOAT. Single-policy replies at three independently verified parameter settings."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recoat_cases as cases
from recoat_cases import ORDER,STYLES,PANELS,deck,WRITERS as ARMS
import jacket_run as prior
import bookcloth_read as first
import playhouse_read as later
from playhouse_read import fit,voice,DEPTH
from jacket_run import torch,save,read,sha,pin,fingerprint,rows,LIMIT,install,recover
PIN="c1b927877368500230a631f798c97c7072dff54b7efa9382256c79af3482e561"


def scripts():
    return {**prior.scripts(),**{n:sha(Path(__file__).with_name(n+".py"))for n in ("recoat_cases","recoat_run")}}


def folder(home,i,a):
    assert i in (1,2,3)and a in ARMS
    d=home/"v2recoat28"/(a+str(i))
    assert d==d.resolve()and all(not(f/".git").exists()for f in (d,*d.parents))
    return d


def examine(t,rev,watch):
    assert pin(deck())==PIN
    logs={}
    for panel in PANELS[::-1]if rev else PANELS:
        histories={style:[r for r in deck()if r["wording"]==style and r["panel"]==panel]for style in STYLES}
        def prompts(style,k):return [x["lines"][k]for x in histories[style]]
        msg=prompts(STYLES[0],0)
        assert len(msg)==12 and msg==prompts(STYLES[1],0)and msg[::2]==msg[1::2]
        watch()
        heard,origin=voice.Talk.say(t,msg,None,LIMIT,"both")
        assert all(torch.equal(v[::2],v[1::2])for v in origin)
        saved=fingerprint(origin)
        branches={}
        for style in STYLES[::-1]if rev else STYLES:
            s=origin
            serial=[]
            for k in range(1,len(ORDER[panel])):
                watch()
                turn,s=voice.Talk.say(t,prompts(style,k),s,LIMIT,"both")
                serial.append(turn)
            assert fingerprint(origin)==saved
            branches[style]=dict(replies=serial,end=fingerprint(s))
        logs[panel]=dict(opening=heard,after=saved,visits=branches)
    return logs


def expected(home,i,a):
    r,=[x for x in rows("runs","jacket")if x["seed"]==i and x["arm"]=="w101"]
    receipt=prior.folder(home,i,"w101")/"repeat.json"
    assert sha(receipt)==r["repeat"]and read(receipt)["stamp"]==r["exam"]
    return r[dict(w111="new",w000="old",w101="model")[a]]


def preceding(home,i,a,ident,records,goals):
    if a=="w101":return
    orig=a=="w000"
    folder=first.path(home,i,"rc")if orig else later.path(home,i,"linked")
    x=prior.prior.reference(i,"original"if orig else "linked")
    previous=read(folder/"repeat.json")
    assert sha(folder/"repeat.json")==x["repeat"]and x["model"]==ident
    p=previous["proof"]
    assert previous["stamp"]==pin(p)==x["exam"]
    if orig:
        # BOOKCLOTH has four versions, auxiliary comparisons on base only
        # and no separate held-purpose exercise. Match all shared branches.
        for k in records:
            v=p["records"][k]["both"]
            assert not v["parity"]
            assert dict(v,parity=[v["origin"]])==records[k]["both"]
    else:
        assert p["records"]==records and p["goals"]==goals


@torch.no_grad()
def run(home,out,i,phase,arms=ARMS):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    start=time.monotonic()
    fit.old.status(home,start)
    net,lex,s,part,old,new,ref=recover(home,out,i)
    setup=time.monotonic()-start
    for a in (arms[::-1]if rev else arms):
        d=folder(home,i,a)
        d.mkdir(parents=True,exist_ok=True)
        f=d/(phase+".json")
        if f.is_file():
            loaded=read(f)
            assert pin(loaded["proof"])==loaded["stamp"]and loaded["proof"]["scripts"]==scripts()
            assert loaded["proof"]["source"]==ref
            if rev:assert loaded["proof"]==read(d/"exam.json")["proof"]
            continue
        began=time.monotonic()
        temps=[]
        def watch():
            temps.append(fit.old.status(home,began))
            assert time.monotonic()-start<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
            assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<1536*2**20
        watch()
        groups=install(part,old,new,a)
        assert fit.frozen(net,part)==ref["anchor"]
        ident=fingerprint(net.state_dict())
        assert ident==expected(home,i,a)
        actor=voice.Talk(net,lex,s,fit.PORT,DEPTH["linked"])
        before=actor.clock.ticks
        logs=examine(actor,rev,watch)
        records,goals=later.record(actor,i,rev,watch)
        assert fingerprint(net.state_dict())==ident
        proof=dict(seed=i,arm=a,limit=LIMIT,deck=PIN,model=ident,source=ref,groups=groups,
                   parent=pin(ref),engine=str(torch.__version__),scripts=scripts(),ticks=actor.clock.ticks-before,logs=logs,
                   records=records,goals=goals,purpose=pin(later.goal(i)))
        preceding(home,i,a,ident,records,goals)
        if rev:assert proof==read(d/"exam.json")["proof"]
        del actor
        watch()
        save(f,dict(proof=proof,stamp=pin(proof),setup=setup,seconds=time.monotonic()-began,
                    peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
        print("RECOAT",i,a,phase,proof["ticks"],pin(logs)[:12],round(time.monotonic()-began,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    reverse=sys.argv[3]=="repeat"
    for val in (sys.argv[4:][::-1]if reverse else sys.argv[4:]):
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(val),sys.argv[3])

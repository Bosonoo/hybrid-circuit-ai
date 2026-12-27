"""Diagnostic. Actual utterances and a matched split of the prior state, text only."""
from pathlib import Path
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import changeover_counts as cc
import brocade_report as br
import bobbin_read as bo
from brocade_train import wire,torch,fingerprint,old,c,sha,read,save,ctl
from loom_scores import export

PIN="e8a827119fefb0fb436844faa3086f90f50c830bd56755189184b77ecf0666d1"
STUDIES={"brocade":(br.runner,br.t,"coupled"),"bobbin":(bo,bo.fit,"focus")}


def proof(home,i,k):
    run,school,a=STUDIES[k]
    stamp,=[r for r in cc.rows("runs",k)if r["seed"]==i and r["arm"]==a]
    d=school.place(home,i,a)
    p=read(d/"repeat.json")["proof"]
    assert c.pin(run.evidence())==stamp["read"]
    assert wire.stamp(p)==stamp["exam"]and sha(d/"repeat.json")==stamp["replay"]
    assert p==read(d/"exam.json")["proof"]
    assert c.pin((cc.cases(),cc.PRE,cc.FORMS))==PIN
    files={name:sha(Path(__file__).with_name(name+".py"))for name in
        ("changeover_counts","changeover_run","brocade_report","blueleaf_cases")}
    return a,dict(study=k,i=i,arm=a,code=files,reference=stamp["exam"],deck=PIN,
                  weights=stamp["model"],source=stamp["read"]),p["legacy"]["book"]


def folder(home,i,k):
    assert home.resolve()==home and i in (1,2,3)and k in STUDIES
    p=home/"v2changeover27"/(k+str(i))
    assert p.resolve()==p and not any((s/".git").exists()for s in (p,*p.parents))
    return p


@torch.no_grad()
def run(home,out,i,k,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")
    back=phase=="repeat"
    runner,fit,_=STUDIES[k]
    place=folder(home,i,k)
    place.mkdir(exist_ok=True,parents=True)
    old.status(home,t)
    a,pin,earlier=proof(home,i,k)
    f=place/(phase+".json")
    if f.exists():
        assert read(f)["proof"]["pin"]==pin
        return
    net,lex,s,source=fit.ready(home,out,i,a)
    assert fingerprint(net.state_dict())==pin["weights"]
    trial=runner.Talk(net,lex,s,a)
    deck=cc.cases()
    before={}
    for mode in old.order(("account","preface"),back):
        rec,after=trial.say([cc.PRE[int(mode=="account")]]*12,limit=32)
        before[mode]=(rec,after)
    account,bank=before["account"][1]
    # Use the REAL init plus the single boundary-0 tick used by a new visit.
    # Clock.advance normally receives a whole prefix, including the 2 marker.
    # Remove previous drive before taking an isolated reset tick.
    if hasattr(trial.clock,"current"):
        trial.clock.current.zero_()
    _,blank=trial.clock.advance([[0]]*12,None)
    starts={"cold":None,"preface":before["preface"][1],"account":(account,bank),
            "writer":(account,net.floor.initial(12)),"links":(blank,bank)}
    start=fingerprint(starts)
    visits={}
    for m in old.order(cc.FORMS,back):
        outrows={}
        for b in old.order(range(18),back):
            if not b%6:old.status(home,t)
            lines=[row[1]for row in deck[12*b:12*b+12]]
            rec,_=trial.say(lines,starts[m],limit=12 if b<16 else 32)
            if m=="cold" and b<16:assert rec==earlier[str(b)]["steps"][0]
            if m=="cold"and b in (0,9,16,17):
                copy,_=trial.say(lines,(blank,net.floor.initial(12)),limit=12 if b<16 else 32)
                assert copy==rec
            outrows[str(b)]=rec
        visits[m]=outrows
        print("CHANGEOVER",i,k,phase,m,trial.clock.ticks,flush=True)
    assert start==fingerprint(starts)and fingerprint(net.state_dict())==pin["weights"]
    result=dict(pin=pin,checked=start,visits=visits,prefix={b:v[0]for b,v in before.items()},ticks=trial.clock.ticks)
    if back:assert result==read(place/"exam.json")["proof"]
    old.status(home,t)
    save(f,dict(proof=result,elapsed=time.monotonic()-t,hash=wire.stamp(result)))


def collect(home,i,study,table):
    a,pin,oldvis=proof(home,i,study)
    d=folder(home,i,study)
    base,pair=(read(d/(k+".json"))for k in ("exam","repeat"))
    proof0=base["proof"]
    assert proof0==pair["proof"]and base["hash"]==pair["hash"]==wire.stamp(proof0)
    assert pin==proof0["pin"]
    table["runs"].append(dict(study=study,seed=i,arm=a,deck=PIN,raw=pin["reference"],model=pin["weights"],
        source=pin["source"],code=c.pin(pin["code"]),test=base["hash"],repeat=sha(d/"repeat.json"),
        ticks=proof0["ticks"],first_s=round(base["elapsed"],2),second_s=round(pair["elapsed"],2)))
    lex=ctl.Lexicon(home,i)
    deck=cc.cases()
    for m in cc.FORMS:
        pre=None if m=="cold"else proof0["prefix"]["preface"if m=="preface"else "account"]
        for b in range(18):
            rec=proof0["visits"][m][str(b)]
            if m=="cold"and b<16:assert rec==oldvis[str(b)]["steps"][0]
            cap=12 if b<16 else 32
            output=old.old.decode(rec["tape"],lex.t,lex.legal,cap)
            for n,item in enumerate(output):
                j=b*12+n
                kind,q,ref=deck[j]
                raw=int(rec["attempt"][n][0]!=3)
                said=int(bool(item["ids"])or item["reason"]!="end")
                if not ref:ok=1-said
                elif b<16:ok=old.old.score.grade.short(item,ref)
                else:ok=int(item["text"]==ref and item["reason"]=="end")
                p=int(pre is not None and pre["tape"]["ids"][n][0]!=3)
                r=int(pre is not None and pre["attempt"][n][0]!=3)
                gate=rec["routes"][n][0]
                table["items"].append(dict(study=study,seed=i,arm=a,mode=m,j=j,group=kind,line=c.pin(q),
                        ask=int(bool(ref)),attempt=raw,said=said,right=ok,vocab=int(rec["solo"][n][0]!=3),
                        stopgate=int(gate==1),lexical=int(gate>=2),limited=int(item["reason"]!="end"),
                        masked=item["blocked"],prefix_bad=p,prefix_attempt=r,whole=ok*(1-p),hash=c.pin(item)))


def grade(home):
    items=defaultdict(list)
    for i in (1,2,3):
        for k in STUDIES:
            if (folder(home,i,k)/"repeat.json").is_file():collect(home,i,k,items)
    assert items["runs"]
    items.update(cc.count(items["items"]))
    export(items,"changeover")
    cc.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    if phase=="grade":grade(home)
    else:
        for name in sys.argv[4:]:
            i,k=name.split("/")
            run(home,out,int(i),k,phase)

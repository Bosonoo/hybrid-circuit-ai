"""FOREDECK. A frozen examiner can select one word that was already in the request.

The selected word is a privileged location only. The bank, speaker, language
drive, mask, questions and outcome criteria are untouched. Never a deployment path.
"""
from pathlib import Path
import sys,time,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seedbed_run as prev
import switchplate_cell as plate
from seedbed_run import parent,brain,torch,rows,read,sha,save,pin,DECK,LIMIT,fingerprint,seal
from seedbed_cases import cases

ROOT="v2foredeck28"
PANELS=("select","recast","cancel")
ARMS=("natural","relay","drive","together","wrongrelay","wrongdrive","wrongtogether")


class Diagnostic(brain.Talk):
    def signals(self,net,layer,bank,features,past):
        rec=super().signals(net,layer,bank,features,past)
        after,(base,mode),*other=rec
        if self.site is None:
            self.raw=base
            self.injected=None
            return rec
        assert self.site.shape==(len(base),)
        i=torch.arange(len(base))
        assert features[2][i,self.site].all()
        current=features[1][i,self.site]
        self.injected=plate.apply(net.floor,bank,current)
        self.raw=base
        signal=self.injected if self.action in ("relay","together")else self.raw
        return after,(signal,mode),*other

    def drive(self,signals,features,telemetry):
        return super().drive(self.injected if self.action in ("drive","together")else self.raw,features,telemetry)


def config():
    return dict(parent=pin(prev.code()),extra=[sha(Path(f).resolve())for f in (prev.__file__,plate.__file__,__file__)])


def path(h,i):
    v=h/ROOT/str(i)
    assert v==v.resolve()and i in (1,2,3)and h==h.resolve()and not any((q/".git").exists()for q in v.parents)
    return v


def checked(h,i):
    x,y=[read(prev.place(h,i)/(p+".json"))for p in ("exam","repeat")]
    r,=[s for s in rows("runs","seedbed")if s["seed"]==i]
    assert x["proof"]==y["proof"]and pin(x["proof"])==x["stamp"]==y["stamp"]==r["exam"]
    assert sha(prev.place(h,i)/"repeat.json")==r["repeat"]
    assert x["proof"]["cfg"]["code"]==prev.code()and x["proof"]["cfg"]["model"]==r["model"]
    return r,x["proof"]["trace"]


def positions(deck,key):
    def position(line,word):
        sites=re.findall("[A-Za-z]+",line)
        assert sites.count(word)==1
        return sites.index(word)
    return torch.tensor([position(q["cue"],q[key][0])for q in deck])


def session(t,ref,reverse,watch):
    def order(v):return v[::-1]if reverse else v
    t.action="natural";t.site=None
    start,origin=t.say([u["base"]for u in cases("open")],limit=LIMIT)
    assert ref["opening"]==start and fingerprint(origin)==ref["initial"]
    origin=tuple(x[::4].repeat_interleave(4,0)for x in origin)
    assert fingerprint(origin)==ref["anchor"]
    output={}
    for p in order(PANELS):
        tasks=cases(p)
        cue=[v["cue"]for v in tasks]
        correct,foil=positions(tasks,"role"),positions(tasks,"other")
        assert (correct!=foil).all()and torch.equal(correct[torch.arange(12)^2],correct)
        assert torch.equal(foil[torch.arange(12)^2],foil)
        for j,u in enumerate(tasks):
            twin=tasks[j^2]
            assert u["role"]==twin["other"] and u["other"]==twin["role"]
            assert re.findall("[A-Za-z]+",cue[j])[correct[j]]==re.findall("[A-Za-z]+",cue[j^2])[foil[j^2]]
        parent=ref["results"][p]
        assert pin(cue)==parent["cue"]
        group={}
        for a in order(ARMS):
            watch()
            t.action=a.removeprefix("wrong")
            t.site=None if a=="natural"else foil if a.startswith("wrong")else correct
            z,tail=t.say(cue,origin,limit=LIMIT)
            assert fingerprint(origin)==ref["anchor"]
            base=parent["base"]
            if a=="natural":assert z==base and fingerprint(tail)==parent["saved"]
            for tag in ("input","bank","subject","trace_word","mass","prime","choice","read","hold","score","force"):
                assert z[tag]==base[tag],tag
            if t.action=="relay":assert z["drive"]==base["drive"]and z["marker"]==base["marker"]
            if t.action=="drive":assert z["signals"]==base["signals"]and z["lexical"]==base["lexical"]
            group[a]=dict(record=z,end=fingerprint(tail),point=-1 if t.site is None else t.site.tolist())
        for pref in ("","wrong"):
            for arm,test in (("drive","drive"),("relay","signals")):
                r=group[pref+arm]["record"]
                s=group[pref+"together"]["record"]
                assert r[test]==s[test]
        output[p]=group
        print("FOREDECK",p,t.clock.ticks,flush=True)
    return output


@torch.no_grad()
def run(h,out,i,phase):
    d=path(h,i)
    start=time.monotonic()
    def watch():
        assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<256*2**20
    assert phase in ("exam","repeat")and seal()==DECK
    watch()
    reverse=phase=="repeat"
    r,ref=checked(h,i)
    cfg=dict(seed=i,model=r["model"],parent=r["exam"],deck=DECK,scripts=config(),engine=str(torch.__version__))
    d.mkdir(parents=True,exist_ok=True)
    dst=d/(phase+".json")
    if dst.exists():
        v=read(dst)
        assert v["proof"]["cfg"]==cfg and v["stamp"]==pin(v["proof"])
        if reverse:assert read(d/"exam.json")["proof"]==v["proof"]
        return
    net,lex,s=prev.setup(h,out,i,prev.reference(h,i))
    assert fingerprint(net.state_dict())==cfg["model"]
    with parent.lab.routed(net,"slow"):
        t=Diagnostic(brain.speaker(net,lex,s),"both")
        output=session(t,ref,reverse,watch)
    assert fingerprint(net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,turns=output,ticks=t.clock.ticks)
    if reverse:assert read(d/"exam.json")["proof"]==proof
    stamp=pin(proof)
    watch()
    save(dst,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    print("FOREDECK",i,phase,stamp,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])

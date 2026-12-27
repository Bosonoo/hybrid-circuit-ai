"""MILEPOST. Train the second visit with one printed stop or one reference to it.
python -I -B milepost.py INPUTS TRIALS 1 named check pre fit exam repeat
python -I -B milepost.py INPUTS TRIALS 1 implied check pre fit exam repeat
Retain the whole CARRIAGE and WAYFARER examination, append two-leg free trials.
The optional MIDLINE_COPY is a verified local byte duplicate. No second policy.
"""
import sys,time,os,subprocess
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import milepost_cases as visit
from milepost_cases import ARMS,previous as o
import midline as m

PINS=dict(named=(
    "7f6467d7151803024502a3ab33c9b19e07a5b9a8a936cb82d7fe393571dc472d",
    "009a3f43e6dd476c743ff9d319c7f9c4b72f7ed3bf6ff4f997a947f6b6a4359f",
    "ec1930eeadd0a98985a1fed0b17871bba2dd3ffae8638b80d06a2aa6cace2741"),
    implied=(
    "d62e519c794d20bf446827366d8b02b84c54bf93f91758c7726df3220a5707c0",
    "b187d74c391c7915da4050ebc4bb8a2fa0b055b876948d5e18e25af3ead9489b",
    "b1f8997aac7cae45f19529c860c0cfbe6bf9d001c046f519a4999804fe7c9be7"))
FRESH=("seen","next","place")
LIMIT=32


def dest(out,i,lesson):
    assert i in (1,2,3)and lesson in ARMS
    d=out/f"v2milepost{i}"/lesson
    assert d.resolve()==d and d.is_relative_to(out)
    return d


class Input(m.Input):
    def __init__(self,lesson):
        super().__init__("combined")
        assert lesson in ARMS
        self.lesson=lesson

    @property
    def COURSES(self):
        return PINS[self.lesson]

    def location(self,out,i,kind):
        assert kind=="after"and self.a=="combined"
        return dest(out,i,self.lesson)

    def make(self,src,i):
        both,summary=visit.build(src,i)
        assert summary["original"]==m.base.COURSES[i-1]
        assert summary["exam"]==self.PANEL
        assert summary["manifests"]=={k:seq[i-1]for k,seq in PINS.items()}
        data=both[self.lesson]
        x,y,g=data
        examples=len({row.tobytes()for row in data.transpose(1,2,0,3).reshape(-1,3,visit.c.WIDTH)})
        return data,dict(summary,manifest=self.COURSES[i-1],lesson=self.lesson,
                 examples=examples,tasks=[int((g==j).sum())for j in (1,2,3)])


def install(source):
    t,r=m.install(source)
    w=r.w
    a,b=t.scripts,r.scripts
    def extra():
        names=("milepost","milepost_cases","onward","seafold_read")
        return {v:w.digest(Path(__file__).with_name(v+".py"))for v in names}
    t.scripts=lambda:{**a(),**extra()}
    r.scripts=lambda:{**b(),**extra()}
    old=t.material
    def material(src,i):
        assert t.c is visit.c
        try:
            t.c=SimpleNamespace(make=source.make,STEPS=visit.c.STEPS,WIDTH=visit.c.WIDTH)
            return old(src,i)
        finally:t.c=visit.c
    t.material=material
    return t,r


def write(clock,mask,prompts,state):
    """Greedy until the first stop. Keep a tape of raw and permitted proposals."""
    from seafold_read import torch,WIDTH,N
    from tramline_read import choice
    prob,st=clock.advance(prompts,state.clone())
    alive=torch.ones(N,dtype=torch.bool)
    rows=[[]for _ in range(N)]
    for step in range(LIMIT):
        if not alive.any():break
        raw,rt=choice(prob)
        chosen,tt=choice(prob.masked_fill(~mask,-torch.inf))
        assert torch.isfinite(prob).all()and mask[chosen].all()
        for q,line in enumerate(torch.stack([raw,rt,chosen,tt],1).tolist()):
            if alive[q]:rows[q].append(line)
        clock.x[:,0].copy_(chosen)
        nxt=clock.one()
        st=torch.where(alive[:,None].to(st.device),nxt[:,WIDTH:],st)
        clock.buf.copy_(st)
        prob=nxt[:,:WIDTH].cpu().clone()
        clock.ticks+=1
        alive=alive & chosen.ne(3)
    return rows


def new_batch(clock,mask,ids,letters,block,tickets,reverse):
    from seafold_read import freeze
    lines=o.t.pack(ids,2,0)
    first=[list(lines[i])for i,j in block]
    initial,_,state=o.reply(clock,mask,first)
    assert initial==[tickets[i]for i,j in block]
    before=freeze(state)
    result=[{}for _ in block]
    for lane in reversed(FRESH)if reverse else FRESH:
        requests=[o.prompt(ids,visit.follow(pair,lane))for pair in block]
        assert all(p==requests[k^1]for k,p in enumerate(requests))
        following,_,nextstate=o.reply(clock,mask,requests,state.clone())
        snap=freeze(nextstate)
        branches={}
        groups=(("account",visit.STORY),("cancel",visit.SILENT))
        for name,text in reversed(groups)if reverse else groups:
            branches[name]=write(clock,mask,[o.prompt(ids,text)for _ in block],nextstate)
            assert freeze(nextstate)==snap
        for k,data in enumerate(result):
            data[lane]=dict(first=initial[k],second=following[k],post=freeze(nextstate[k]),
                       account=branches["account"][k],cancel=branches["cancel"][k])
    assert freeze(state)==before and all(set(v)==set(FRESH)for v in result)
    return result


def examine(study,src,out,i,phase):
    from seafold_read import torch
    t,r=study
    d=t.sources.location(out,i,"after")
    w=r.w
    models=[]
    orig=r.identify
    def record(*args):
        answer=orig(*args)
        assert not models
        models.append(answer)
        return answer
    r.identify=record
    start=time.monotonic()
    reverse=phase=="repeat"
    with torch.no_grad():
        m.forms(study,src,out,i,phase)
        file=d/("trips_"+phase+".json")
        prior=w.read(d/("forms_"+phase+".json"))
        main=w.read(d/(phase+".json"))["proof"]
        if not file.exists():
            if not models:record(src,out,i,"after",d)
            (net,ref),=models
            assert main["ref"]==ref and prior["whole"]==ref["whole"]
            _,mask,letters,_,_=r.make_views(src,i)
            ids=r.blue.b.encoder(src)
            tickets=prior["panels"]["0"]["reply"]
            clock=r.Clock(net,"cuda")
            assert clock.proof==main["layout"]
            data={}
            heat=[r.guard(out)]
            for key,items,fn in (("new",visit.held(),new_batch),("original",o.cases(),o.batch)):
                tests=[None]*len(items)
                slots=list(range(0,len(items),12))
                for j in reversed(slots)if reverse else slots:
                    group=items[j:j+12]
                    n=len(group)
                    assert n in (6,12)
                    block=group+group[:2]*((12-n)//2)
                    reply=fn(clock,mask,ids,letters,block,tickets,reverse)
                    tests[j:j+n]=reply[:n]
                    if not j%60:
                        heat.append(r.guard(out))
                        assert time.monotonic()-start<7200
                assert all(tests)and w.flat(net)==ref["whole"]
                data[key]=tests
            proof=dict(source=w.stamp(prior),writer=ref["whole"],trips=w.stamp(o.cases()),
                  fresh=w.stamp(visit.held()),alphabet=letters,code=r.scripts(),ticks=clock.ticks,
                  mask=w.stamp(mask.tolist()),records=data)
            assert max(heat)<86 and torch.cuda.max_memory_allocated()<=t.k.LIMIT
            if reverse:assert proof==w.read(d/"trips_exam.json")["proof"]
            r.s.note(file,dict(proof=proof,seconds=time.monotonic()-start,maximum=max(heat)))
        q=w.read(file)["proof"]
        assert q["source"]==w.stamp(prior)and q["code"]==r.scripts()and q["writer"]==main["ref"]["whole"]
        if reverse:assert q==w.read(d/"trips_exam.json")["proof"]
        print("MILEPOST",i,t.sources.lesson,phase,q["ticks"],w.stamp(q),flush=True)


def run(src,out,i,lesson,stages):
    assert stages and set(stages)<=set(m.base.PHASES)
    raw=m.inputs(out,i,"combined")
    for phase in stages:
        path=Path(__file__).resolve()
        args=[sys.executable,"-I","-B",str(path),str(src),str(out),str(i),lesson,"single",phase]
        subprocess.run(args,input=raw,check=True,timeout=7200 if phase in ("exam","repeat")else 28800)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and out==Path(os.environ["CIRCUIT_V2_HOME"])
    m.split(src,out)
    i,a=int(sys.argv[3]),sys.argv[4]
    directory=dest(out,i,a)
    if sys.argv[5]=="single":
        assert len(sys.argv)==7 and sys.argv[6]in m.base.PHASES
        study=install(Input(a))
        phase=sys.argv[6]
        if phase in ("exam","repeat"):examine(study,src,out,i,phase)
        else:study[0].run(src,out,i,"after",phase)
    else:run(src,out,i,a,sys.argv[5:])

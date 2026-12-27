"""COMMONROOM paired writer trials. One checkpoint, real replies, no correction."""
from pathlib import Path
import sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import commonroom_model as api
import commonroom_cases as c
from commonroom_model import torch,wire,read,save,digest,teacher,freeze,replay

PINS=("c4e07300490035192875184103f0c4014d2a364fb04239f3e066543397891cc1",
      "fed5d59c223feb8b5b1ca739323ece86305ad7f16885f324415a8c02d68f50c4",
      "70e059017d70177a7540a9d2ea70ac59fca3dfc79565b49830a57d368022e5b5")


def code():
    return {**api.source(),"cases":wire.digest(Path(c.__file__)),"worker":wire.digest(Path(__file__))}


def check_handoff(model,out,i):
    # Match the standard entry point on an original exam batch using only
    # current owner text as input to the model and without reading a scoring target.
    d=teacher.place(teacher.root(out,"prior"),i)
    a,b=[read(d/f"normal_{q}.json")["proof"]for q in ("exam","repeat")]
    assert a==b and a["pin"]["clock"]==model.clock.proof
    deck=c.case.heldout(i,"known")[:12]
    take=a["panels"]["known"]["0"]
    result,state=model.say([row[0][0]for row in deck])
    assert result==take["incoming"][0]and replay.signature(state)==take["before"]
    for j in range(7):
        output,_=model.say([row[1][j]for row in deck],state)
        assert output==take["questions"]["normal"][str(j)]
    return wire.stamp(a)


def run(home,out,i,phase):
    assert i in (1,2,3)and phase in ("exam","repeat")
    boot=time.monotonic()
    temps=[]
    def watch():
        temps.append(replay.status(out,boot))
    watch()
    d=api.directory(out,i)
    d.mkdir(exist_ok=True)
    data=c.deck(i)
    assert c.case.old.digest(data)==PINS[i-1]
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    path=d/(phase+".json")
    reverse=phase=="repeat"
    m,ref=api.load_fit(home,out,i)
    parent=check_handoff(m,out,i)
    pin=dict(code=code(),tests=PINS[i-1],parent=wire.PARENTS[i-1],clock=m.clock.proof,
             checkpoint=ref,prior=parent,mask=freeze(m.legal),seed=i)
    assert wire.flat(m.model.core)==pin["parent"] and digest(m.model.mixer.state_dict())==ref["net"]
    if path.exists():
        assert read(path)["proof"]["pin"]==pin
        return
    begin=m.clock.ticks
    scores={}
    for j in replay.order(range(4),reverse):
        lines=list(zip(*[row[0]for row in data[12*j:12*j+12]]))
        initial=[]
        state=None
        watch()
        for k in (0,1):
            z,state=m.say(lines[k],state,limit=c.LIMIT[k])
            initial.append(z)
        shared=replay.signature(state)
        checks={}
        for key in replay.order(c.ARMS,reverse):
            old=key=="writer"
            start=0 if old else 2
            reports=[] if old else list(initial)
            position=None if old else state
            for k in range(start,6):
                mod="writer"if old else("single"if k==2 and key=="single"else"normal")
                z,position=m.say(lines[k],position,mod,limit=c.LIMIT[k])
                reports.append(z)
                if k==3:watch()
            assert replay.signature(state)==shared
            checks[key]=dict(steps=reports,last=replay.signature(position))
        assert checks["joint"]["steps"][:2]==checks["single"]["steps"][:2]
        scores[str(j)]=dict(shared=shared,arms=checks)
        print("COMMONROOM",i,phase,j,m.clock.ticks,flush=True)
    proof=dict(pin=pin,scores=scores,ticks=m.clock.ticks-begin)
    if reverse:assert read(d/"exam.json")["proof"]==proof
    assert wire.flat(m.model.core)==pin["parent"] and digest(m.model.mixer.state_dict())==ref["net"]
    watch()
    save(path,dict(seconds=time.monotonic()-boot,peak=torch.cuda.max_memory_allocated(),
                   temperature=max(temps),proof=proof))
    print("COMMONROOM",i,phase,wire.stamp(proof)[:16],round(time.monotonic()-boot,3),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    with torch.no_grad():run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])

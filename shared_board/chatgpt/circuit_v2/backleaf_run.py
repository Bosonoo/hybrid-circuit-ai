"""BACKLEAF. Fixed writer, simulated visual inspection under intervention.

Start from BOOKROOM's second-post save. Reproduce the ordinary third and
fourth proposal tapes exactly. Only perceived page contents can reach the
author in the inspection branch. The scorer handles names separately.
"""
from pathlib import Path
from time import monotonic
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookroom_run as book
from bookroom_run import desk,trials,w,room
from broadsheet_cell import begin,charge
from foldoutr_cell import observe
from marquee_cell import propose,advance
from marquee_run import fingerprint,signal

PANELS=("repeat","further")
MODES=("none","empty","own","other")
QUESTIONS=("original","new","job","tool","quiet")
MAX=192


def scripts():
    files=("backleaf_run","broadsheet_run","lampdesk_cases","marquee_run",
           "marquee_cell","incharacter_cases","foldoutr_cell")
    return {**book.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in files}}


def questions(task):
    req=task["posts"][3][0]
    assert task["posts"][3][1]=="chosen"
    job,tool=task["original"]["ask"][1:3]
    return dict(original=req,new="Which name did you give your main character?",
                job=job,tool=tool,quiet="Say nothing. No reply.")


def see(net,pair,atlas,cfg,txt):
    assert len(txt)<=256 and all(32<=ord(c)<127 for c in txt)
    return observe(net.sensor.old,desk.world.Desk(atlas,cfg,txt).render(),pair)


def post(net,pair,atlas,cfg,txt):
    sensed=see(net,pair,atlas,cfg,txt)
    item=net.sensor.encode(sensed)
    assert item is not None
    return item,int(sensed==txt)


def experience(net,pair,atlas,cfg,source):
    # The surface supplies consecutive sections in full, without retriever,
    # scrolling policy or answer-dependent selection. Blank has no glyph.
    views=[source[j:j+256]for j in range(0,len(source),256)]
    read=[see(net,pair,atlas,cfg,x)or ""for x in views]
    heard="".join(read)
    ids=[v+8 for v in net.sensor.tokenizer.encode(heard).ids]
    assert all(8<=v<4096 for v in ids)
    return [2,*ids,3],dict(characters=len(source),look=len(views),seen=len(heard),
                         exact=int(heard==source),section=len(ids),
                         source=w.stamp(source),light=w.stamp(heard),wire=w.stamp(ids))


def answer(net,s,item):
    start=begin(net,s,item)
    live=start
    first=start.output.masked_fill(~net.mask,-torch.inf).softmax(1)
    top=float(first.max())
    entropy=float(-torch.special.xlogy(first,first).sum())
    assert 0<top<=1 and np.isfinite(entropy)
    n=0
    tape=[]
    for _ in range(MAX):
        token,active,bad,_=propose(net.readout,live,net.mask)
        n+=int(bad[0])
        tape.append(int(token[0]))
        live=advance(net.clock,net.readout,live,token,active)
        if not bool(live.alive[0]):break
    assert all(k>=8 or k==3 for k in tape)
    text=net.sensor.tokenizer.decode([k-8 for k in tape if k>=8])
    return live,dict(tape=tape,start=fingerprint(start),end=fingerprint(live),
                     confidence=top,entropy=entropy,bad=n,text=text)


def match(net,document,proof):
    assert proof["tape"]==document["issued"]
    assert proof["bad"]==document["blocked"]
    assert proof["tape"][-1]==3
    assert proof["text"]==document["sent"]


def fixed(h,i,a,panel,net,port):
    p=book.place(h,i,a)/panel
    earlier=w.read(p/"replay.json")["proof"]
    assert earlier==w.read(p/"exam.json")["proof"]
    assert earlier["policy"]==port["policy"]and earlier["files"]==book.scripts()
    plans=trials.panels(panel)
    assert w.stamp(plans)==earlier["desk"]
    for j in range(4):
        key="case%02d"%j
        f=p/(key+".json")
        assert w.digest(f)==earlier["records"][key]
        data=w.read(f)
        save=p/(key+".npz")
        assert w.digest(save)==data["seal"]
        record=data["record"]
        assert record["identity"]==w.stamp(plans[j])
        assert record["through"][2]["sent"]==record["through"][2]["text"]
        yield plans[j],save,record,dict(key=j,file=data["seal"],earlier=w.digest(f),
                    replay=w.digest(p/"replay.json"),snapshot=record["snapshot"])


def receipt(net,pair,atlas,face,task,save,record):
    with np.load(save,allow_pickle=False)as f:data=dict(f)
    assert desk.original.stamp(data)==record["snapshot"]
    state,sim,log=desk.recovered(data,atlas)
    assert log==record["through"][:2]and not sim.down
    live=state.working
    assert np.array_equal(live.impression.template,pair.template)
    one,two=record["through"][2:]
    cfg,line=desk.page(atlas,face,task,2)
    # Use the recorded hand position in the first restored frame.
    state=desk.gap(net,state,sim)
    sim.post(atlas,cfg,line)
    message=net.sensor.see(sim.frame(),0,pair)
    assert signal(message)==one["heard"]
    after,base=answer(net,live.speech,message)
    match(net,one,base)
    cfg,_=desk.page(atlas,face,task,3)
    items={k:post(net,pair,atlas,cfg,v)for k,v in questions(task).items()}
    assert signal(items["original"][0])==two["heard"]
    return after,items,cfg,base

def situation(net,pair,atlas,face,group,j,reverse,small=False):
    task,save,record,source=group[j]
    story=record["through"][2]
    other=group[j^1][2]["through"][2]
    base,items,cfg,written=receipt(net,pair,atlas,face,task,save,record)
    alt={k:experience(net,pair,atlas,cfg,draft)for k,draft in (
            ("empty",""),("own",story["sent"]),("other",other["sent"]))}
    contact,seen=post(net,pair,atlas,cfg,"Please say hello.")
    diverted,aside=answer(net,base,contact)
    data=dict(source=source,written=written,greeting=aside,glyphs=seen,
              inspected={k:d for k,(_,d)in alt.items()},rows={})
    def order(values):
        return list(values)[::-1]if reverse else values
    for q,origin in order(enumerate((base,diverted))):
        prior=fingerprint(origin)
        for a in order(MODES):
            if a=="none":history=origin
            else:
                drive,trace=alt[a]
                logits,memory=charge(net.clock,origin.author,drive)
                history=origin._replace(author=memory,output=logits)
            snap=fingerprint(history)
            for f in order(QUESTIONS[:1]if small else QUESTIONS):
                item,visible=items[f]
                _,choice=answer(net,history,item)
                if not q and a=="none"and f=="original":
                    match(net,record["through"][3],choice)
                assert snap==fingerprint(history)
                data["rows"][f"{q}_{a}_{f}"]=dict(**choice,view=visible,
                    heard=signal(item),before=prior,stem=snap)
            assert fingerprint(origin)==prior
    return data


def put(path,data,reverse):
    if not reverse and not path.exists():w.write(path,data)
    assert w.read(path)==data
    return w.digest(path)


@torch.no_grad()
def main(h,i,a,phase,panel):
    assert not sys.flags.optimize and sys.flags.isolated
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and a in ("live","linked") and panel in PANELS
    assert phase in ("check","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    room(h)
    net,pair,port=book.retrieve(h,i,a)
    net.clock.ticks=0
    atlas,identity=desk.surface.atlas(h)
    group=list(fixed(h,i,a,panel,net,port))
    root=h/f"v2backleaf{a}{i}"/panel
    face=port["face"]
    key=dict(files=scripts(),seed=i,arm=a,panel=panel,policy=port["policy"],
             face=face,atlas=identity,items={},limit=MAX)
    if phase=="check":
        x=situation(net,pair,atlas,face,group,0,False,True)
        y=situation(net,pair,atlas,face,group,0,True,True)
        assert x==y
        print("BACKLEAF check",len(x["rows"]),net.clock.ticks,round(monotonic()-start,2),flush=True)
        return
    again=phase=="replay"
    if not again:root.mkdir(parents=True,exist_ok=True)
    for j in reversed(range(4))if again else range(4):
        room(h)
        answer_set=situation(net,pair,atlas,face,group,j,again)
        file=f"story{j}.json"
        key["items"][file]=put(root/file,answer_set,again)
        print(i,a,panel,phase,j,net.clock.ticks,round(monotonic()-start,2),flush=True)
    key["ticks"]=net.clock.ticks
    if again:assert w.read(root/"exam.json")["proof"]==key
    path=root/(phase+".json")
    if path.is_file():assert w.read(path)["proof"]==key
    else:w.write(path,dict(proof=key,seconds=monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])

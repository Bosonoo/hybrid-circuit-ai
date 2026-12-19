"""Only observe numeric fields at an interrupted ATLAS drawing. No policy intervention."""
from pathlib import Path
import argparse
import sys
import json
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import atlas_test as atlas
import round_test as test
from round_test import round_ui as ui,desktop,ck,assembly
from visit_full import TOTAL
import pending
from well import neighbours
from gamut_world import SWATCH


def vertical(rgb,agreement):
    # Also usable on the earlier sterile evaluation bundle.
    x=rgb[:,:,:23]
    pad=F.pad(x,(0,0,7,0),mode="replicate")
    y=x[:,:,:16]
    top=(y-pad[:,:,:16]).abs().amax(1)
    bottom=(y-x[:,:,7:23]).abs().amax(1)
    contrast=(255.*torch.minimum(top,bottom)).clamp(0.,1.)
    return F.pad(agreement[:,:16]*contrast,(0,0,0,112))


def peaks(field,hand):
    x=neighbours(F.pad(field[:,:16,10:74],(10,54,0,112)),hand)
    m=F.avg_pool2d(x[:,None,:24],7,stride=1,padding=3)[:,0]*49.
    best,where=m.flatten(1).max(1)
    u,v=where%128,where//128
    gx=torch.arange(128,device=u.device)
    gy=torch.arange(24,device=u.device)
    around=((u[:,None]-gx).abs()<=6)[:,None]&((v[:,None]-gy).abs()<=6)[:,:,None]
    rival=m.masked_fill(around,0.).flatten(1).amax(1)
    return torch.stack((u,v,best,rival),1)


def resume(net,meta):
    origin=meta["origin"]
    layouts=meta["layouts"]
    saved,item,comp=test.load_live(meta["previous"],origin,meta,"cuda")
    stage=desktop.Desktop(origin,8,"cuda")
    pad=desktop.Pad(stage)
    reader,at10,trace,screen,lines=test.wide.candidate(net,pad,layouts,origin,item["sim"])
    assert saved["choices"]==test.proof(screen.frame)
    delta=ck.differences(dict(state=at10,events=trace),comp)
    assert delta<=1.e-6 and torch.equal(at10.body.keys,comp["state"].body.keys)
    assert torch.equal(trace[:,:,12:],comp["events"][:,:,12:])
    state,_=reader.run(screen,at10,TOTAL-10)
    entry=test.use_pane(test.world.quadruple(item["sim"]),state)
    board=test.world.quadruple(item["world"])
    pack=test.world.quadruple(test.tray.deck(origin+test.tray.OFFSET,8,"cuda","standard"))
    b,st,deck=[ui.take(x,slice(0,8)) for x in (board,entry,pack)]
    return delta,b,st,deck,stage.hand


class Sample:
    def __init__(self,net):
        self.net=net

    def tick(self,obs,live):
        cache=[]
        original=self.net.ribbon_field
        def tap(expected,light):
            field=original(expected,light)
            cache.append((expected,light,field))
            return field
        self.net.ribbon_field=tap
        try:
            result=self.net.tick(obs,live)
        finally:
            del self.net.ribbon_field
        self.obs=obs
        self.cache=cache
        return result

    def inspect(self,old,new,ground):
        obs=self.obs
        lens=new.lens
        image=self.net.patch(obs.pixels,lens[:,:6])
        cursor=obs.cursor-lens[:,:2]
        local=obs._replace(pixels=image,cursor=cursor)
        _,started,hold,tune,shown=pending.release(local,old)
        assert len(self.cache)<=1
        wanted,light,selected=(self.cache[0] if self.cache else
                (old.pause.talk.offer[:,1:],image,image[:,0]*0.))
        high=self.net.compare(wanted,light)
        exact=self.net.compare(ground,light)
        return dict(visible=shown,consent=old.pause.talk.consent,started=started,hold=hold,tune=tune,
               seek=new.pause.seek,pending=new.pause.pending,checked=new.pause.checked,
               fresh=obs.fresh,permit=new.arm.permit,proof=new.arm.proof,
               offer=wanted,error=(ground-wanted).norm(dim=1),
               tapped=torch.full_like(hold,bool(self.cache)),local=cursor,
               old=peaks(high,cursor),vertical=peaks(vertical(light,high),cursor),
               active=peaks(selected,cursor),ideal=peaks(vertical(light,exact),cursor),
               eye=new.retina.centre,strength=new.retina.strength)


class CompetitionSample(Sample):
    def tick(self,obs,live):
        self.cache=[]
        self.raw=[]
        older=not hasattr(self.net,"ribbon_field")
        name="compare" if older else "ribbon_field"
        original=getattr(self.net,name)
        confidence=self.net.confidence
        def gate(source,state):
            value=confidence(source,state)
            self.raw.append((source,state.pause.talk.offer[:,1:],value))
            return value
        def tap(expected,light):
            field=original(expected,light)
            self.cache.append((expected,light,field))
            return field
        setattr(self.net,name,tap)
        self.net.confidence=gate
        try:
            result=self.net.tick(obs,live)
        finally:
            delattr(self.net,name)
            del self.net.confidence
        self.obs=obs
        if older:
            self.cache=self.cache[-1:]
        return result

    def inspect(self,old,new,ground):
        from unique_light import field,moments
        result=super().inspect(old,new,ground)
        assert len(self.raw)==len(self.cache)==1
        obs,wanted,level=self.raw[0]
        assert torch.equal(wanted,self.cache[0][0])
        high=field(obs.pixels,wanted)
        enhanced=vertical(obs.pixels,high)
        spectra=enhanced[:,:16,10:74]
        charge=(moments(spectra,obs.cursor)@self.net.isolated).sigmoid()
        return dict(**result,before=peaks(high,obs.cursor),enhanced=peaks(enhanced,obs.cursor),
                    confidence=level,adjusted=charge)


@torch.no_grad()
def measure(stage,seed,first=False):
    torch.set_num_threads(1)
    assert stage in ("greet","lantern") and seed in (1,2,3)
    start=time.monotonic()
    label=f"v2atlas{stage}{seed}p04join"
    meta=json.loads((ck.private(label)/"settings.json").read_bytes())
    assert meta["panel"]==4 and meta["stage"]=="rehearse_"+stage and meta["seed"]==seed
    assert meta["checkpoint"]==f"v2{stage}{seed}/deploy.pt"
    net,d=assembly.load(meta["checkpoint"],"cuda")
    assert d["stamp"]==meta["stamp"] and not net.training
    with torch.serialization.safe_globals([atlas.test.Live,atlas.test.Return,atlas.test.Stitch,
                                    atlas.test.Focus,atlas.test.Timed,atlas.test.Loaded]):
        delta,board,st,deck,glass=resume(net,meta)
    sample=(Sample if first else CompetitionSample)(net)
    course=ui.field.reset(deck)
    closed=torch.zeros_like(deck.start,dtype=torch.bool)
    drop=torch.zeros_like(closed)
    rgb=SWATCH[[r["alt"] for r in meta["layouts"]]]
    ground=torch.as_tensor(rgb,device="cuda").float()/255.
    stream=[]
    for j in range(48):
        values=ui.advance(sample,board,st,deck,course,closed,drop,glass)
        after,course2,last,log,detail,audit=values
        assert not audit[:,[6,7,8,10]].any() and audit[:,1].all()
        if j==0:
            baseline=ui.advance(net,board,st,deck,course,closed,drop,glass)
            assert ck.differences(values,baseline)==0.
        recorded=sample.inspect(st.live,after.live,ground)
        recorded.update(proposed=audit[:,2],motion=audit[:,9],applied=audit[:,3])
        stream.append(recorded)
        st,course,closed=after,course2,last
    trace={k:torch.stack([s[k].float().reshape(8,-1) for s in stream],1).cpu().tolist() for k in stream[0]}
    return dict(stage=stage,seed=seed,seconds=time.monotonic()-start,delta=delta,
                ticks=len(stream),check=True,os_input=False,updates=0,reference=meta["digest"],trace=trace)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=("greet","lantern"),required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--first",action="store_true")
    args=cli.parse_args()
    print(json.dumps(measure(args.model,args.seed,args.first),allow_nan=False,separators=(",",":")))

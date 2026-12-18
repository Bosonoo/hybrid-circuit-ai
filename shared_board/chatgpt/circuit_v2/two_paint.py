"""Per-word binding and two-button paint pressure in the existing transition.

Only pixels, measured time, body feedback and numerical state enter.
Language roles, the use of two held spectra, comparison at a supplied
second light aperture and common pressure routing are structural priors.
All colour, noun, ordered support and motion coefficients are fitted.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F
from alias_memory import archive,START,STOP,signals
from desk import currents
from duet import clock,D,IMPEDANCE
from fine import local
from house import LENGTH
from page import PaperState,header
from rearm import WEAR
from series_order import K,rotate,residual,LIMIT
import twin
from weave import M,GAIN
from word_clock import Cadence
from word_contact import identify,unpack


Arm=namedtuple("Arm","candidate first second features phrase routing permit proof charge")
Active=namedtuple("Active",PaperState._fields+("arm",))
COUNTS=(4,4,4,8,K,1,1,1,1)


def start(st):
    return Active(*st,Arm(*(st.held.new_zeros((len(st.held),n)) for n in COUNTS)))


def bind(arm,word,separator,measured,hit,rgb,previous,delimiter,role):
    # Measured spelling of the just completed word. The active spelling
    # trace already carries its own order. No character index at runtime.
    literal=measured[:,:1]>.8
    known=literal|hit
    colour=torch.where(literal,measured[:,1:4],rgb)
    candidate=torch.cat((known,colour*known),1)
    features=((measured[:,4:]-.80)*6.).clamp(0.,1.)
    a,b=features.split(4,1)
    left=a.amax(1,keepdim=True)>.5
    right=b.amax(1,keepdim=True)>.5
    closed=previous&delimiter
    first=torch.where(closed&left,arm.candidate,arm.first)
    second=torch.where(closed&right,arm.candidate,arm.second)
    now=torch.where(closed,candidate,arm.candidate)
    picked=torch.maximum(arm.features,features*closed)
    token=torch.where(known,role[0],word[:,:K])
    token=torch.where(left,role[1],torch.where(right,role[2],token))
    light=separator+torch.where(previous,token,0.)
    ordered=torch.where(delimiter,rotate(arm.phrase,light),arm.phrase)
    return arm._replace(candidate=now,first=first,second=second,features=picked,phrase=ordered)


def capture(arm,basis):
    both=(arm.first[:,:1]>.5)&(arm.second[:,:1]>.5)
    partial=(arm.first[:,:1]>.5)|(arm.second[:,:1]>.5)
    has=(arm.features.reshape(-1,2,4).amax(2)>.5).all(1,keepdim=True)
    plausible=residual(arm.phrase,basis)<=LIMIT
    distinct=(arm.first[:,1:]-arm.second[:,1:]).norm(dim=1,keepdim=True)>.11
    return has&partial,both&has&plausible&distinct


def lamp(pixels,goal):
    # A visible second sample. Neither its presence nor its colour is
    # guaranteed and a mismatch must not stand in for confirmation.
    hi=pixels[:,:,2:4,80:100].mean((1,2,3))[:,None]
    lo=pixels[:,:,14:16,80:100].mean((1,2,3))[:,None]
    estimate=pixels[:,:,6:12,84:96].mean((2,3))
    return (hi-lo)>.65,(estimate-goal).norm(dim=1,keepdim=True)<=.11


def surround(pixels,visible):
    # Use the same local paper approximation for the second light as
    # for the primary. The actual receipt is measured before attenuation.
    p=pixels.clone()
    mask=visible[:,:,None,None]
    p[:,:,2:16,80:100]=torch.where(mask,pixels[:,:,:1,80:81],pixels[:,:,2:16,80:100])
    field=pixels[:,:,16:]
    sample=pixels[:,:,6:12,84:96].mean((2,3))
    match=(field-sample[:,:,None,None]).abs().amax(1)
    same=((.05-match)*25.).clamp(0.,1.)*visible[:,:,None]
    green=field[:,1]
    p[:,1,16:]=green+(green.mean((1,2),keepdim=True)-green)*same
    return p


def stamp(st,arm,blocked):
    raw=signals(st)
    active=arm.routing>.5
    permit=(arm.permit>.5)&~blocked
    signals_now=torch.cat((arm.routing,permit,arm.first),1)
    updated=torch.where(active,signals_now,raw)
    live=st.slow.flatten(1)
    return st._replace(slow=torch.cat((live[:,:START],updated,live[:,STOP:]),1).reshape_as(st.slow))


class Two(Cadence):
    def __init__(self,seed):
        super().__init__(seed)
        self.recognise=nn.Linear(M,12,bias=False)
        self.roles=nn.Parameter(torch.zeros(3,K),requires_grad=False)
        self.syntax=nn.Parameter(torch.zeros(4,K),requires_grad=False)
        self.form=nn.Linear(8,LENGTH*4,bias=False)
        self.finger=nn.Linear(2,1,bias=False)
        for projection in (self.form,self.recognise,self.finger):
            nn.init.zeros_(projection.weight)
            projection.requires_grad_(False)

    def initial(self,batch):
        return start(super().initial(batch))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["binding"]=sum(COUNTS)
        return d

    def predict(self,st):
        base=super().predict(st)
        seeking=(st.arm.routing>.5)&(st.arm.proof<.5)
        return torch.where(seeking,st.arm.second[:,1:],base)

    def phrase(self,st,new,obs,p):
        old=unpack(st.retina)
        _,symbol,_,ready,_=unpack(new.retina)
        owner=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        entering=owner&(old[4]<.5)
        previous=((old[1] @ self.spelling_active)>.5)&~entering
        delimiter=owner&(p.optical[:,34:35]>.5)&((symbol @ self.spelling_active)<.5)
        word=old[0][:,:M]/GAIN
        measured=self.recognise(F.normalize(word,dim=1))
        hit,colour,_,_=self.field.response(archive(st),twin.contacts(old[0]))
        before=Arm(*(torch.where(entering,0.,z) for z in st.arm))
        arm=bind(before,word,symbol @ self.spelling_signs[:,:K],measured,hit,colour,
                 previous,delimiter,self.roles)
        active,permitted=capture(arm,self.syntax)
        edge=owner&(ready>.5)&(old[3]<.5)&obs.fresh[:,None]
        family=torch.where(edge,active.float(),arm.routing)*ready
        permit=torch.where(edge,permitted.float(),arm.permit)*ready
        return arm._replace(routing=family,permit=permit)

    def current(self,obs,st,active):
        # Retain the learned single-ink response and the same physical
        # travel integral and clock. Bind the new noun currents before
        # the common clock, without choosing locations or stroke IDs.
        old=st.slow.flatten(1)
        elapsed=old[:,D+5:D+6].clamp(0.,1.)
        engaged=active>.5
        total=(old[:,D+3:D+5]+obs.displacement)*(elapsed>0.)*engaged
        total=total.clamp(-128.,128.)
        x,span=self.excitation(st)
        present=st.arm.routing>.5
        span=torch.where(present,self.interval[1],span)
        normal=self.retina.trace(x).reshape(len(old),LENGTH,3)
        learned=self.form(st.arm.features).reshape(len(old),LENGTH,4)
        coeff=torch.where(present[:,:,None],learned[:,:,:3],normal)

        def evaluate(p):
            return (clock(p,self.spectrum)[:,:,None]*coeff).sum(1)

        lag=(evaluate(elapsed)[:,:2]-total).norm(dim=1,keepdim=True)
        change=active*obs.elapsed[:,None]/(span*(1.+(lag/IMPEDANCE).pow(6)))
        stage=(elapsed+change).clamp(0.,1.)*engaged
        if self.freeze_track:
            stage=stage*0.
        predicted=evaluate(stage)
        correction=0. if self.cut_motion else self.return_gain[1]
        error=self.return_gain[0]*predicted[:,:2]+correction*total
        projected=obs.cursor+local(error)
        point=(3.-(self.strip-projected[:,:,None]).abs()).clamp(0.,1.)
        pulse=point[:,1,:,None]*point[:,0,None,:]*active[:,:,None]
        if self.cut_field:
            pulse=pulse*0.
        pressure=predicted[:,2:3].sigmoid()*active
        return pulse,pressure,total,stage

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            y,new,p=super().tick(obs,st,text,valid,cut)
            return y,Active(*new,st.arm),p
        arm=st.arm
        requested=arm.routing>.5
        shown,match=lamp(obs.pixels,arm.second[:,1:])
        seen=requested&shown
        correct=seen&match&obs.fresh[:,None]
        confirmed=correct&(arm.charge>.5)
        proof=(arm.proof>.5)|confirmed
        refreshed=confirmed&(arm.proof<.5)
        blocked=(seen|proof)&~confirmed
        arm=arm._replace(proof=proof.float(),charge=correct.float())
        live=stamp(st._replace(arm=arm),arm,blocked)
        # A changed and confirmed visual consequence reduces the existing
        # refractory voltage. It cannot create a contact or aim the hand.
        activity=live.retina.activity
        wear=activity[:,WEAR:WEAR+1]*~refreshed
        activity=torch.cat((activity[:,:WEAR],wear,activity[:,WEAR+1:]),1)
        live=live._replace(retina=live.retina._replace(activity=activity))
        # The same pressure receptor is active on either physical button
        # during a two-pigment task. Preserve all actual applied levels.
        main=torch.maximum(obs.buttons[:,:1],obs.buttons[:,1:2]*requested)
        pressed=torch.cat((main,obs.buttons[:,1:]),1)
        scene=obs._replace(pixels=surround(obs.pixels,seen),buttons=pressed)
        y,new,p=super().tick(scene,live,text,valid,cut)
        new=new._replace(held=torch.cat((obs.buttons,obs.keys),1))
        next_arm=self.phrase(live,new,obs,p)
        new=stamp(new,next_arm,blocked)
        palette,canvas=currents(new)[4:6]
        stage=new.slow.flatten(1)[:,D+5:D+6]
        coeff=self.form(arm.features).reshape(len(stage),LENGTH,4)[:,:,3]
        side=(coeff*clock(stage,self.spectrum)).sum(1,keepdim=True).sigmoid()
        finger=self.finger(torch.cat((palette*~proof,canvas*side),1))
        right=requested&(finger>.5)
        a,b=y.pressure[:,:2].split(1,1)
        pressure=torch.cat((torch.where(right,b,a),torch.where(right,a,b),y.pressure[:,2:]),1)
        return y._replace(pressure=pressure),Active(*new,next_arm),p

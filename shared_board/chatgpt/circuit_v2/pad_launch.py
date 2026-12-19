"""The disposable, entirely simulated PAD launcher. No answer access."""
from typing import NamedTuple
import torch
import contract as io
from typeset_trial import Device,World
from pad_sheet import PHYSICAL

TAB,ENTER,ESC=PHYSICAL


class State(NamedTuple):
    world:World
    screen:torch.Tensor
    dropped:torch.Tensor
    lines:torch.Tensor
    counts:torch.Tensor


def buttons(screen,key,miss):
    # 0/1 are the highlighted shortcuts. 2/3 are their open pages.
    # A shortcut press has no effect in a field.
    launcher=screen<2
    tab=(key==TAB)&launcher
    dropped=tab&miss
    change=torch.where(tab&~dropped,1-screen,screen)
    change=torch.where((key==ENTER)&launcher,screen+2,change)
    change=torch.where((key==ESC)&~launcher,screen-2,change)
    return change,dropped


def lamps(image,z,mode):
    a,b=z%2,z//2
    # The reference patch occupies columns 40..47 and each bar spans four.
    if mode=="erased":
        return image
    if mode=="exchange":
        a,b=1-a,1-b
    image[:,1:5,44:48]=1.
    image[:,1:5,48:52]=a[:,None,None].float()
    image[:,1:5,52:56]=b[:,None,None].float()
    return image


class Launcher(Device):
    def __init__(self,device,n):
        super().__init__(device,n)
        # Cycle through the four display combinations independent of both
        # destination and starting window. Each row is scored once per mode.
        self.dark=torch.where(self.rows//8%2==0,.12,.88)
        self.light=torch.where(self.rows//8%2==0,.70,-.70)
        self.font=self.rows//16%2

    def start(self,net,views):
        w=self.reset(net)
        return State(w,views,torch.zeros_like(views).bool(),w.echoes.new_zeros((self.n,2,16)),
                     w.step.new_zeros((self.n,2)))

    def see(self,base,s,mode):
        z=s.screen
        patch=lamps(torch.zeros_like(base),z,mode)
        panel=base+patch*self.light[:,None,None]
        # The actual field is visible. No text is echoed while on the launcher.
        w=s.world
        text=s.lines[self.rows,z%2]*(z>=2)[:,None].long()
        total=s.counts[self.rows,z%2]*(z>=2).long()
        frame=w._replace(echoes=text,total=total)
        return self.observe(panel,frame,mode)

    def tick(self,net,base,s,mode):
        old,z=s.world,s.screen
        obs,image,permit=self.see(base,s,mode)
        y,sheet,d=net.tick_sheet(obs,old.sheet,mode=="cut")
        cmd=io.propose(y,old.body)
        keys=cmd.keys[:,:io.K]
        mods=cmd.keys[:,io.K:]
        key=keys.argmax(1)
        rising=(keys>old.body.keys[:,:io.K]).any(1)
        special=(key==TAB)|(key==ENTER)|(key==ESC)
        glyph=self.layout[mods[:,0].long(),key]
        raw=cmd.keys.bool().any(1)
        invalid=(rising&~special&(glyph<0))|mods[:,1:].bool().any(1)|(rising&special&mods[:,0].bool())
        forbidden=raw&~permit
        other=cmd.move|(cmd.wheel!=0)|cmd.buttons.bool().any(1)
        applied=io.veto(cmd,permit&~invalid&~other)
        body=io.apply(old.body,applied)
        event=(body.keys[:,:io.K]>old.body.keys[:,:io.K]).any(1)
        action=torch.where(event,key,-1)
        new,drop=buttons(z,action,~s.dropped&(mode=="miss"))
        write=event&~special&(z>=2)
        hit=write[:,None]&(z[:,None]==z.new_tensor([2,3]))
        new_lines=torch.cat((s.lines[:,:,1:],glyph[:,None,None].expand(-1,2,1)),2)
        lines=torch.where(hit[:,:,None],new_lines,s.lines)
        counts=s.counts+hit.long()
        # Render updated text on the next frame, never on a prospective event.
        w=World(sheet,body,image,old.echoes,old.total,old.attempted+event.long(),drop,old.step+1)
        result=State(w,new,s.dropped|drop,lines,counts)
        d.update(key=torch.where(rising,key,-1),action=action,special=special,rising=rising,write=write,
                 code=glyph,failed=invalid|other|forbidden,forbidden=forbidden,other=other,invalid=invalid,
                 previous=z,screen=new,dropped=drop,keys=cmd.keys)
        return result,d

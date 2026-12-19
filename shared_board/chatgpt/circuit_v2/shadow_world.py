"""Synthetic recordings for a view-only camera. Never emit a file of pixels."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
import contract as io
import room_world as room
from shadow_port import Recording,HEIGHT,WIDTH
import world


START=22800113
SIZES=(128,160,192)
CONDITIONS=("ordinary","hidden","far","stale","empty","duplicate","missing")
NEGATIVE=("empty","duplicate","missing")
TICKS=16


@dataclass(frozen=True)
class Case:
    index:int
    layout:int
    arm:str
    side:int
    appear:int
    cursor:torch.Tensor
    target:torch.Tensor
    expected:torch.Tensor
    empty:torch.Tensor
    visible:torch.Tensor

    def source(self,step):
        return min(self.appear,step) if self.arm=="stale" else step


def deck(block):
    origin=START+20011*block
    side=SIZES[block]
    factor=side/128.
    glass,_=room.texture(8,origin,"cpu")
    cases=world.make(origin+911,[world.COLD]*8,"cpu","dev",low=False)
    for j in range(8):
        left,top=map(int,glass.place[j])
        other=left+215 if left<WIDTH//2 else left-215
        base=glass.wall[j].view(3,HEIGHT,WIDTH)
        title=base[:,top-20:top,left:left+128]
        cursor=torch.tensor([[left,top]],dtype=torch.float32)+(cases.start[j]*factor*4).round()/4
        target=torch.tensor([left,top])+(cases.target[j,0]+.5)*factor-.5
        expected=torch.tensor([left,top,16*factor])
        for arm in CONDITIONS:
            pos=cursor.clone()
            if arm=="far":
                pos[0,0]=left-150.25 if j%2 else left+side+150.25
            def draw(plane):
                tag=title if arm!="missing" else title[:,:,:1].expand_as(title)
                local=torch.cat((tag,cases.light[j,plane].float()/255.),1)
                bar=round(20*factor)
                tile=F.interpolate(local[None],size=(bar+side,side),mode="nearest")[0]
                image=base.clone()
                for x in ((left,other) if arm=="duplicate" else (left,)):
                    image[:,top-bar:top+side,x:x+side]=tile
                if arm!="hidden":
                    x,y=map(int,pos[0].round())
                    image[:,y-1:y+2,x-1:x+2]=.98
                return (image.clamp(0.,1.).mul(255.).round().byte().permute(1,2,0).contiguous())
            initial=draw(0)
            final=draw(1) if arm!="empty" else initial
            yield Case(block*8+j,origin,arm,side,4*(j%2),pos,target,expected,initial,final)


def images(scene):
    # Two independent representations of exactly the same recorded light.
    def unpack(rgb):
        pad=torch.full((HEIGHT,WIDTH+5,4),173,dtype=torch.uint8)
        replacement=pad[:,:WIDTH]
        replacement[:,:,:3]=rgb
        regular=torch.empty((HEIGHT,WIDTH,4),dtype=torch.uint8)
        regular[:,:,:3]=rgb.flip(2)
        regular[:,:,3]=255
        return regular,replacement
    return [unpack(frame) for frame in (scene.empty,scene.visible)]


def recording(scene,pixels,t,swap):
    origin=((-1479,108) if scene.index%2 else (260,-72)) if not swap else (1917,440)
    cursor=scene.cursor+scene.cursor.new_tensor([origin])
    now=900000000+20000000*t
    captured=900000000+20000000*scene.source(t)
    tile=pixels[int(t>=scene.appear)][int(swap)]
    # The stationary recorded body, with all levels released, is
    # independent of the proposals obtained during replay.
    return Recording(tile,"RGBA" if swap else "BGRA",origin,io.rest(cursor),now,captured)

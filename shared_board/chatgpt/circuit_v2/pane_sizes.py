"""Test scale in one pooled field, with one learned set of receptive weights."""
import torch
import torch.nn.functional as F
from pane_field import Frame,WIDTH,HEIGHT,NATIVE,locations,remeasure,strongest


def joint_view(light,marker):
    overview=F.avg_pool2d(light,2)
    sites=[]
    weights=[]
    widths=[]
    for k in (16,20,24):
        receptor=marker if k==16 else F.interpolate(marker,size=(k,k),mode="nearest")
        candidates=locations(overview,F.avg_pool2d(receptor,2))
        points,score=remeasure(light,candidates,receptor)
        sites.append(points)
        weights.append(score)
        widths.append(torch.full_like(points[:,:,0],k))
    values=torch.cat(weights,1)
    kinds=torch.cat(widths,1)
    selected=kinds.gather(1,values.argmax(1,keepdim=True))[:,0]
    return strongest(torch.cat(sites,1),values,selected)


def resample(pixels,view):
    """First sample on or beyond the leading boundary of each optical bin."""
    start=view[:,:2].long()
    k=view[:,2:3].long()
    u=torch.arange(NATIVE,device=start.device)
    delta=(k*u+15)//16
    x=(start[:,:1]+delta).clamp(0,WIDTH-1)
    y=(start[:,1:2]+delta).clamp(0,HEIGHT-1)
    index=(x[:,None,:]+WIDTH*y[:,:,None]).flatten(1)
    values=pixels.flatten(2).gather(2,index[:,None].expand(-1,3,-1))
    return values.reshape(len(view),3,NATIVE,NATIVE)


class Sized(Frame):
    def locate(self,light):
        return joint_view(light,self.marker)

    def patch(self,pixels,view):
        return resample(pixels,view)

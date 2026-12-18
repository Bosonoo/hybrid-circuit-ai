"""A scale-dependent field and diagnostics of finite peak competition."""
import torch
import torch.nn.functional as F
from focal import Focal
from pane_field import remeasure
from phase_field import pooled,local_candidates,choice


def response(image,marker,k):
    full=marker if k==16 else F.interpolate(marker,size=(k,k),mode="nearest")
    return full,pooled(image,F.avg_pool2d(full,2))


def contacts(light,template,points):
    xy,w=remeasure(light,points,template)
    return xy,w,torch.full_like(xy[:,:,0],template.size(-1))


def width(k):
    return 3 if k//4%2 else 9


def find(light,marker):
    half=F.avg_pool2d(light,2)
    evidence=[]
    for k in (16,20,24):
        full,v=response(half,marker,k)
        evidence.append(contacts(light,full,local_candidates(v,width(k))))
    return choice(evidence)


class Sites(Focal):
    def locate(self,light):
        return find(light,self.marker)

"""An independent comparison of where neighbouring field extrema compete."""
import torch
import torch.nn.functional as F
from pane_field import unit,PEAKS,remeasure,strongest
from pane_sizes import Sized


def local_candidates(z,width):
    assert width in (3,9)
    peak=F.max_pool2d(z,width,1,width//2)
    score=z.masked_fill(z<peak,-1.)
    idx=score.flatten(1).topk(PEAKS,1).indices
    return 2*torch.stack((idx%z.size(-1),idx//z.size(-1)),-1)


def pooled(image,small):
    k=small.size(-1)
    mu=F.avg_pool2d(image,k,1)
    variance=(F.avg_pool2d(image.square(),k,1)-mu.square()).clamp_min(.015**2)
    return F.conv2d(image,unit(small)).abs()/(k*variance.sqrt())


def choice(signals):
    place,weight,width=zip(*signals,strict=True)
    flat=torch.cat(weight,1)
    sizes=torch.cat(width,1)
    k=sizes.gather(1,flat.argmax(1,keepdim=True))[:,0]
    return strongest(torch.cat(place,1),flat,k)


def compare(light,marker,widths=(9,3)):
    # Same pooled evidence for the two interventions, both of which
    # pay for 8 candidates times 9 offsets per tested size.
    overview=F.avg_pool2d(light,2)
    signals={width:[] for width in widths}
    for side in (16,20,24):
        full=marker if side==16 else F.interpolate(marker,size=(side,side),mode="nearest")
        response=pooled(overview,F.avg_pool2d(full,2))
        for width in widths:
            shortlist=local_candidates(response,width)
            pos,w=remeasure(light,shortlist,full)
            signals[width].append((pos,w,torch.full_like(pos[:,:,0],side)))
    return tuple(choice(signals[width]) for width in widths)


class Neighbour(Sized):
    def locate(self,light):
        return compare(light,self.marker,(3,))[0]

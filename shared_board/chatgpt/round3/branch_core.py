"""R3XL. A single live R3XR pulse, with an external deck of short lessons."""
import hashlib
import json
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pulse_core import Current,Display,TAG,MODELS,snapshot_files
from overlap_rails import factory


class Branch(Current):
    def __init__(self,tag=TAG):
        if tag not in MODELS:
            raise ValueError("Unknown model")
        super().__init__(tag,factory(tag,"cpu"))

    def local(self,index,writing):
        if type(index) is not int or index not in range(1,9):
            raise ValueError("Unknown deck")
        key,temp=snapshot_files("branches",self.tag+"_"+str(index))
        dest=key.with_suffix(".state")
        if dest.is_symlink() or temp.is_symlink():
            raise ValueError("Use a regular local file.")
        if writing:
            with temp.open("xb") as output:
                output.write(self.record())
            temp.replace(dest)
        else:
            with dest.open("rb") as stream:
                self.restore(stream.read(self.size()+1))


class Room:
    """The screen and scripts supply only raw text and images. The room
    is never consulted by the network to recall, compare or output a card.
    """
    def __init__(self,seed):
        self.screen=Display(seed)
        r=random.Random(seed+45937)
        self.names=r.sample(self.screen.options,16)
        tasks=range(3)
        self.demo=[("this is "+self.names[i]+".",self.screen.layout(i)) for i in r.sample(tasks,3)]
        self.screen.shuffle()
        self.image=self.screen.layout()
        self.dark=torch.zeros_like(self.image)
        # Three tails of three edges. The first edge chooses two tails.
        # Each source excludes one different picture. Permute the edge
        # statements, enforcing only that "also" follows its initial claim.
        links=[]
        for j in tasks:
            for a,b in [(6+j,9+j),(9+j,12+j),(12+j,j)]:
                links.append((r.random(),self.assign(a,b)))
            targets=[6+i for i in tasks if i!=j]
            r.shuffle(targets)
            low,high=sorted([r.random(),r.random()])
            links.extend([(low,self.assign(3+j,targets[0])),(high,self.assign(3+j,targets[1],True))])
        self.teacher=[line for _,line in sorted(links)]
        self.first="consider "+self.names[3]+"."
        self.filler="ignore "+self.names[3+r.randrange(3)]+" and "+self.names[15]+"."
        self.choice=["and "+self.names[i+3]+"." for i in tasks]
        self.redirect="instead follow "+self.names[6]+"."

    def assign(self,a,b,additional=False):
        return self.names[a]+(" also" if additional else "")+" leads to "+self.names[b]+"."

    def lesson(self,net):
        for text,pixels in self.demo:
            net.hear(text,pixels)
        for text in self.teacher:
            net.hear(text,self.image)

    def stamp(self):
        h=hashlib.blake2b(digest_size=16)
        for text,frame in self.demo:
            h.update(text.encode())
            h.update(frame.numpy().tobytes())
        h.update(self.image.numpy().tobytes())
        h.update(json.dumps((self.teacher,self.first,self.filler,self.choice,self.redirect)).encode())
        return h.hexdigest()

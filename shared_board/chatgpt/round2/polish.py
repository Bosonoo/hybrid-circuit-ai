"""W1R. Only slopes change in the step rule. Same state and learned tensors."""
import torch
from project import Project,WORK


class Precise(Project):
    def __init__(self,arm,c,seed,initial=True):
        super().__init__(arm,c,seed,False)
        if initial:
            old = torch.load(WORK/f"W1_{arm}{seed}.pt",map_location="cpu",weights_only=True)
            self.load_state_dict(old["model"],strict=True)
            assert old["meta"]["updates"]==4800
        self.edit.selection = 1.65
        self.edit.location = 1.5
        self.edit.commit = 2.6


def precise(name,c,device,prefix="W1R"):
    if prefix=="W1Rf":
        prefix = "W1R"
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    net = Precise(name[0],c,int(name[1]),False)
    net.load_state_dict(obj["model"],strict=True)
    assert name==obj["meta"]["name"]
    return net.to(device).eval(),obj["meta"]

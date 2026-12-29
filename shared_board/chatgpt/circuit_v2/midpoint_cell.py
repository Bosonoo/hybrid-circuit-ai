"""MIDPOINT. The same sixth-layer voltage tap with three choices of plasticity."""
from pathlib import Path
import sys, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from torch import nn
from torch.nn import functional as F
import book_cell as circuit
import seesaw_cell as sensor
from midpoint_material import torch, ARMS, fingerprint
from vocative_cell import ATOL

DEPTH = 6
H = 640
COUNTS = dict(fixed=0,outlet=1_228_800,layer=4_097_280)
OUT = ("port.weight","back.weight")


def tick(cell,x,reset):
    zero = x.new_zeros((len(x),H))
    return cell(x,(zero,zero),reset)[0]


class Prefix(nn.Module):
    """Prefix before the late associative echo. Used only for fresh owner messages."""
    def __init__(self, provider):
        super().__init__()
        self.embedding = nn.Embedding(4096,H)
        self.layers = nn.ModuleList(circuit.Contacts(H,12,False) for _ in range(DEPTH))
        self.load_state_dict(provider["prefix"],strict=True)
        self.requires_grad_(False).eval()

    def forward(self,ids):
        reset = ids.eq(0).unsqueeze(-1)
        x = self.embedding(ids)*math.sqrt(H)
        for c in self.layers[:-1]:
            x = tick(c,x,reset)
        return x


def names(layer,arm):
    assert arm in ARMS
    return () if arm=="fixed" else OUT if arm=="outlet" else tuple(dict(layer.named_parameters()))


class Reader(nn.Module):
    def __init__(self,i,base,provider,arm):
        super().__init__()
        self.arm = arm
        self.layer = circuit.Contacts(H,12,False)
        self.layer.load_state_dict(base.layers[-1].state_dict(),strict=True)
        self.head = sensor.create(i,"middlecov")
        assert fingerprint(self.head.state_dict())==fingerprint(provider["head"])
        self.register_buffer("project",provider["projection"].clone(),persistent=False)
        self.adjust = names(self.layer,arm)
        assert sum(p.numel() for p in self.mutable())==COUNTS[arm]

    def mutable(self):
        params = dict(self.layer.named_parameters())
        return [params[k] for k in self.adjust]

    def features(self,z,reset,sites,body):
        # Only the simulated camera's current word contacts and the voltage of
        # the final piece of that same word enter the authority reader.
        y = tick(self.layer,z,reset)
        valid = sites>0
        local = y.gather(1,sites[:,:,None].expand(-1,-1,H))
        r = F.normalize(local@self.project,dim=-1,eps=1.e-8)*math.sqrt(96)
        x = torch.cat((body,body.new_zeros(*valid.shape,1),r*valid.unsqueeze(-1)),2)
        return x,None,valid

    def forward(self,obs):
        return self.head(self.features(*obs))[0]

    def kept(self):
        return fingerprint({k:v for k,v in self.layer.state_dict().items() if k not in self.adjust})

    def changes(self):
        return {k:v for k,v in self.layer.state_dict().items() if k in self.adjust}

    def apply_changes(self,values,arm):
        assert set(values)==set(names(self.layer,arm))
        self.layer.load_state_dict({**self.layer.state_dict(),**values},strict=True)


class Evidence:
    """Store one deterministic prefix per distinct input, never a decision or label."""
    @torch.no_grad()
    def __init__(self,net,packet,watch,ids=None):
        device = net.embedding.weight.device
        if ids is None: ids = packet["index"]
        self.lookup = ids.reshape(-1,32).to(device)
        self.body = packet["body"].to(device)
        self.sites = packet["site"].to(device)
        tok = packet["ids"].to(device)
        self.reset = tok.eq(0).unsqueeze(-1)
        assert self.body.shape[:2]==self.sites.shape and len(tok)==len(self.sites)
        self.z = self.body.new_empty(*tok.shape,H)
        self.totals = (self.sites>0).sum(1)[self.lookup].sum(1).tolist()
        for pos in range(0,len(tok),64):
            s = slice(pos,pos+64)
            self.z[s] = net(tok[s])
            if pos%1024==0: watch()
        assert torch.isfinite(self.z).all()
        watch()

    def batch(self,index):
        take = self.lookup[index]
        return tuple(v.index_select(0,take) for v in (self.z,self.reset,self.sites,self.body))


@torch.no_grad()
def parity(reader,provider,batch):
    x,_,valid = reader.features(*batch)
    width = provider["mask"].size(1)
    assert torch.equal(valid[:,:width].cpu(),provider["mask"]) and not valid[:,width:].any()
    gap = float((x[:,:width].cpu()-provider["features"]).abs().max())
    y = reader.head((x,None,valid))[0]
    assert torch.isfinite(y).all() and gap<=ATOL
    assert torch.equal(y.argmax(1).cpu(),provider["scores"].argmax(1))
    return gap,float((y.cpu()-provider["scores"]).abs().max())

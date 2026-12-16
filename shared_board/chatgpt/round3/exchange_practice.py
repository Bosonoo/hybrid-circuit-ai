"""Inspect the command currents on the *practice* examples after R3B."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exchange_train import settings
from exchange import create
from exchange_world import prepare, batch
from gesture_train import save, OUT


@torch.inference_mode()
def audit(tag, code="R3B", factory=create):
    system = factory(tag, "cpu", code=code)
    book, cards, panels, stamp = prepare(int(tag[-1]), "cpu", steps=4)
    observations = []
    for data in panels:
        panel, _ = batch(book, cards, data)
        msg = data[0]
        pair, gate = system.control(panel.tokens.long())
        # Identify the two intended terminal positions in practice only.
        # Compare the spellings with the three introduced in this history.
        raw = panel.tokens.long()
        i = (raw[:, :3, :, 0]!=0).sum(2)-1
        words = raw[torch.arange(len(raw))[:,None], torch.arange(3)[None], i]
        yes = (raw[...,None,:] == words[:,None,None,:,:]).all(-1).any(-1)
        both = yes.unsqueeze(-1)&yes.unsqueeze(-2)
        selected = (pair*both).sum((-2,-1))*.5
        _, introduced = system(type(panel)(*(x[:,:3] for x in panel)))
        _, st = system(panel)
        with torch.no_grad():
            access = system.terminals(raw[:,4:5])[:,0]
            presence = (access @ introduced.body.links[..., -1:]).squeeze(-1)
            valid = both[:,4] & ~torch.eye(raw.shape[2], dtype=torch.bool)
            joint = presence.unsqueeze(-1)*presence.unsqueeze(-2)
            product = joint.masked_select(valid[:,None])
            occupied = presence.masked_select(yes[:,4,None])
            occupancy = dict(low=float(occupied.min()), high=float(occupied.max()),
                             mean=float(occupied.mean()), effective=float(product.mean()),
                             sub_half=float((product<=.5).float().mean()))
        energy = float(st.body.links[..., :16].square().sum()/len(raw))
        measures = {}
        for task, (start, n, count) in book.lookup.items():
            which = (msg>=start) & (msg<start+count*book.size**n)
            if which.any():
                measures[task]=dict(n=int(which.sum()), modes=gate[which].mean(0).tolist(),
                                    pair=float(selected[which].mean()))
        observations.append(dict(energy=energy, currents=measures, first_pair=occupancy))
    save(OUT/code/(tag+"_practice.json"),dict(tag=tag, sample=stamp, blocks=observations))
    print(tag, {k: ([round(x,3) for x in v["modes"]], round(v["pair"],3))
                for k,v in observations[0]["currents"].items()})


if __name__ == "__main__":
    settings()
    for seed in "123":
        for family in "CG":
            audit(family+"PE"+seed)

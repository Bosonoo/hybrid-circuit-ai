"""Load a complete motor contact array before disabling its gradients.

The shared parameter count includes trainable values only. Checking the
size against a frozen contact would incorrectly require zero bytes.
"""
from motive_train import assign,new,digest,raw_weights,load


def from_file(i,path,expected):
    assert digest(path)==expected
    weights=new(i)
    assign(path,weights)
    assert raw_weights(weights)==expected
    return weights.eval().requires_grad_(False)


def replace(prior,root,family,i,phase,study):
    assert study in ("motiver","stationery") and phase in ("before","after")
    actor,bank,origin=prior(root,family,i,"before")
    if phase=="before":
        return actor,bank,origin
    folder=root/("v2"+study+"fit"+family+str(i))
    tag="opposedselect" if study=="motiver" else "mediaselect"
    sha=load(folder/(tag+".json"))["sha"]
    actor.net.goal=from_file(i,folder/(tag+".f32"),sha)
    assert not any(p.requires_grad for p in actor.net.parameters())
    return actor,bank,dict(origin,weights=sha,phase="after")

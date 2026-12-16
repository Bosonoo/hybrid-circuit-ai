"""R3PORT. Verify agreement of the offline and the live word contacts."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_cell import Port,letters,name_code,vocab,trained
from folio_words import language
from glyph_words import encode


def check():
    torch.set_num_threads(1)
    z=Port.__new__(Port)
    z.dev="cpu"
    z.plate=trained("CW1")
    z.contacts=name_code(list(vocab()))
    z.letters=letters(z.contacts)
    labels=["helixp","wug","dax","nonword","foog","dint"]
    bank=torch.zeros(5,6,1024)
    bank[:,:,:756]=letters(name_code(labels))
    bank[:,:,1012]=1
    lines=["Yesterday I saw a wug.", "What did we choose for your print?", "Use dint for Sam's sign.","Name helixp.","This looks like dax and foog."]
    a,r,h=z.currents(encode(lines),bank)
    k,m=language(lines,labels)
    assert np.array_equal(h.numpy(),m)
    assert torch.equal(a.place,z.plate.locate(torch.from_numpy(k)[:,None]))
    assert not r.any()
    print("Encoded contact and address agree, including paired names, unknowns and possessives")


if __name__=="__main__":
    check()

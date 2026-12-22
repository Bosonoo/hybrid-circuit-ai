"""JOINLINE. Only the echo at launch changes. No access to any backing document."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_cell import header,colour,align,lattice,return_cap,observe,symbols,RETURN
from pageflipr_cell import Place


class Occupied(Place):
    def join(self,rgb,s):
        """Read the occupied echo from light on Write. Chat still requires an empty line."""
        if header(rgb)!=1 or colour(rgb)!=0 or s.closed!=5 or s.choice not in (0,1):
            return None
        label=align(self.w,rgb[14:30,30:38,1][None])[0]
        if label!=(ord("W")-32,ord("C")-32)[s.choice]:
            return None
        grid=lattice(rgb)
        enter=return_cap(rgb)
        row=observe(self.w,rgb)
        if grid is None or enter is None or row is None or (s.choice!=0 and (row[0] or len(row[1]))):
            return None
        keys=symbols(self.w,rgb,grid)
        if keys is None:
            return None
        page=s.page
        p=self.initial()._replace(place=np.vstack((grid,enter)),memory=page.memory.memory,
                                 keys=np.append(keys,np.int16(RETURN)),phase=1,expected=row[1])
        val,history=self.net(torch.tensor([[2]]),page.language)
        return self.propose(page._replace(language=history,opening=False,memory=p,row=row[0]),val[0,-1])

"""Hold a finished raster until the sheet disappears. No reader for symbols here."""
import torch
from clause import ClauseCore
from folio import Folio


def end_of_sheet(before,after):
    # The fourth-row request scanner uses a signed pair and is excluded.
    exhausted=(after.abs().sum(1,keepdim=True)==0.)
    return (before[:,-1:]==1.)&(before.abs().sum(1,keepdim=True)==1.)&exhausted


class PageStop(Folio):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,next_state,packet=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,next_state,packet
        latch=end_of_sheet(st.scan,next_state.scan)
        state=next_state._replace(spent=torch.where(latch,1.,next_state.spent))
        return out,state,packet


class Rollback(Folio):
    core_type=ClauseCore


class Leaf(PageStop):
    core_type=ClauseCore


TESTS={"pagestop":PageStop,"rollback":Rollback,"leaf":Leaf}

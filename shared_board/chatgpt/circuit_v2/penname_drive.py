"""Connect the electrical print readout to an active character port."""
import numpy as np
from penname_cell import Print


class Outlet(Print):
    def tick(self,rgb,s,c):
        # No pending drive at the language end marker. Release all contacts.
        if c is None:
            assert s.beat in (-1,0) and s.contact==-1
            return np.zeros(3,np.float32),s
        return super().tick(rgb,s,c)

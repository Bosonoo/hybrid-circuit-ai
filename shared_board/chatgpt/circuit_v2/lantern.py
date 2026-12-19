"""Two independently removable optical changes. The inherited key and hand circuits are fixed."""
import ocular
from ribbon_optics import vertical
from salute import Salute


class Lantern(Salute):
    def ribbon_field(self,expected,light):
        return vertical(light,super().ribbon_field(expected,light))


class Halo(Lantern):
    def launch_view(self,light,obs,live):
        # Position must be relative to the sampled patch, allowing off-pane cursors.
        xy=obs.cursor
        if obs.pixels.shape[-1]!=128:
            scale=(live.lens[:,2:3]/16.).clamp_min(1.)
            xy=(xy-live.lens[:,:2])/scale
        return ocular.measure(light,self.filters,xy)

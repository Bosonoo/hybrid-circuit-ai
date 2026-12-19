"""One loaded AXIS contact on the shared speaking currents."""
from axis_voice import Axis
from lantern import Halo


class Spectra(Halo):
    def __init__(self,seed):
        super().__init__(seed)
        self.voice=Axis()


def transplant(original,voice):
    """Exchange only the clarification population, leaving every other rail untouched."""
    inherited={k[6:] for k in original if k.startswith("voice.")}
    if set(voice)!=inherited|{"axis"} or "axis" in inherited or voice["axis"].shape!=(3,):
        raise ValueError("Comparison projection does not match the inherited voice")
    if any(original["voice."+k].shape!=voice[k].shape for k in inherited):
        raise ValueError("Incompatible shapes in the voice projection")
    return {**original,**{"voice."+k:v for k,v in voice.items()}}

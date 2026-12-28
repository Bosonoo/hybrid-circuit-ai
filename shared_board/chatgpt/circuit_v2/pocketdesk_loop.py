"""POCKETDESK. One verified author, simulated optics and hand, no real input events."""
from pathlib import Path
import sys,copy,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_cell as model
from streetcar_cell import torch
from reed_run import arrays,unpack,turn,gap,Desk,atlas,fingerprint_arrays
from townhall_trial import preflight

START=1
PACK="769920acde42f562b4803705ddf5b5e4be66e820a7d71b469e5549bf48f4d55b"
MODEL="c799d9cb9f70bb71c313b768c198b524c7715826f65974daf3d76026d0fcd7ea"
ATLAS="080bcd1113b65c31e08fb5e433d3cad4c7f5dbf2f68e5c495033be31f6ce7106"
# First held scene in STREETCAR follows twelve familiar account groups.
ORIGIN=2823973+193*12


class Stopped(Exception):
    pass


class Unsupported(Exception):
    pass


def verify(h):
    if h!=h.resolve()or not h.is_dir():raise ValueError("local folder")
    for name in ("letters.npy","letters.json"):
        p=h/name
        if p.resolve()!=p or p.stat().st_size>2**20:raise ValueError("invalid local glyph set")
    pixels,stamp=atlas(h)
    if stamp!=ATLAS:raise ValueError("unverified glyphs")
    actor=model.load(h/"v2streetcar28"/str(START)/"desk.pt",PACK)
    if model.fingerprint(actor.author.net.state_dict())!=MODEL:raise ValueError("author mismatch")
    return actor,pixels


def cancel_if(stop):
    if stop():raise Stopped()


def layout(k):
    return dict(scene=ORIGIN+23*k,face=k%2,delay=16*(k%2),drop=False,scatter=True,
                phrase="",cancel=False)


class Feed:
    """View-only simulator monitor. The actor cannot read these counters."""
    def __init__(self,actor,p,watch,stop):
        self.actor=actor
        self.screen=p
        self.watch=watch
        self.stop=stop

    def step(self,rgb,s):
        cancel_if(self.stop)
        output=self.actor.step(rgb,s)
        cancel_if(self.stop)
        self.watch(self.screen,rgb)
        return output


class Trial:
    def __init__(self,loaded):
        self.actor,self.pixels=loaded
        self.clear()

    def clear(self):
        self.last=None
        self.kept=None
        self.n=0

    def keep(self):
        if self.last is None:raise Unsupported()
        self.kept=(self.n,copy.deepcopy(self.last))
        return fingerprint_arrays(self.kept[1])

    def recall(self):
        if self.kept is None:raise Unsupported()
        self.n,self.last=copy.deepcopy(self.kept)
        return fingerprint_arrays(self.last)

    def validate(self,line):
        if (not isinstance(line,str)or not line.strip()or len(line)>256 or not line.isascii()or
            not line.isprintable()):raise Unsupported()
        try:
            # Input validation only. Neither these pieces nor the line go into the policy.
            preflight(self.actor.author,line)
        except (ValueError,AssertionError,IndexError,KeyError)as e:
            raise Unsupported()from e

    @torch.no_grad()
    def post(self,line,watch,stop):
        self.validate(line)
        start=time.perf_counter()
        cancel_if(stop)
        with model.routed(self.actor.author.net,"slow"):
            if self.last is None:
                s=self.actor.origin()
                p=Desk(self.pixels,layout(self.n),line)
            else:
                s,p,_=unpack(copy.deepcopy(self.last),self.pixels)
                s=gap(self.actor,s,p)
                cancel_if(stop)
                p.post(self.pixels,layout(self.n),line)
            # A private copy of the world, including the mouse, is discarded on interruption.
            try:
                monitor=Feed(self.actor,p,watch,stop)
                s,p,result=turn(monitor,s,p,None,self.pixels,False)
                cancel_if(stop)
                if p.down or p.pending or result["timeout"]or not result["up"]:
                    raise Stopped()
                if result["recognised"]!=1 or result["heard"]!=line:
                    raise Unsupported()
                if s.working.speech is None:raise Unsupported()
                next_state=arrays(s,p,[])
                cancel_if(stop)
                self.last=next_state
                self.n+=1
            finally:
                # This only affects the discarded virtual desk, never a real device.
                p.down=False
                p.shift=False
                p.pending.clear()
        return result,time.perf_counter()-start


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

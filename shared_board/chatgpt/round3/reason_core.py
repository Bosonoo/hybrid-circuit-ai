"""Reason Lab. One active R3TURN pulse. No answer or history is kept by the view."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pulse_core import Current,TAG,MODELS,snapshot_files
from branch_core import Room
from turn_core import Turn,WAIT,ASK,REPORT,DECLINE,NAMES,TICKS
from gesture_world import words

START=378041
CODE="R3REASON"


class Reason(Current):
    def __init__(self,tag=TAG):
        super().__init__(tag,Turn(tag))

    @torch.inference_mode()
    def decision(self):
        output=self.net(self.state)
        action=int(output.action[0])
        p=output.probabilities[0].tolist()
        if action!=REPORT:
            return action,p,None
        column,*pen=output.physical[0].tolist()
        return action,p,(column,words(pen[:3]),tuple(pen[3:]))

    def local(self,index,writing):
        if type(index) is not int or index not in range(1,9):
            raise ValueError("Unknown deck")
        key,temp=snapshot_files("reason",self.tag+"_"+str(index))
        path=key.with_suffix(".state")
        if path.is_symlink() or temp.is_symlink():
            raise ValueError("Use a regular local file.")
        if writing:
            with temp.open("xb") as stream:
                stream.write(self.record())
            temp.replace(path)
        else:
            with path.open("rb") as stream:
                self.restore(stream.read(self.size()+1))

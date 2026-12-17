"""Reply Lab. Show two conditional reads from one pulse. No answer or history is kept by the view."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pulse_core import Current,TAG,MODELS,snapshot_files
from branch_core import Room
from ask_cell import Settled,options,formatted
from turn_core import WAIT,ASK,REPORT,DECLINE,NAMES,TICKS
from gesture_world import words

START=581741
CODE="R3REASONR"
DISPLAY="motion"


class Reply(Current):
    def __init__(self,tag=TAG):
        super().__init__(tag,Settled(tag,DISPLAY))

    @torch.inference_mode()
    def question(self):
        response=self.net(self.state)
        action=int(response.action[0])
        if action!=ASK:
            return "",None
        rows=options(self.net,self.state,response.probabilities)[0]
        prompt=formatted(rows,action)
        return prompt,rows.tolist() if " or " in prompt else None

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
        key,temp=snapshot_files("reply",self.tag+"_"+str(index))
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

"""The simulated owner speaks via a marked strip. No task label reaches the policy."""
from keyway_world import Screen
from frieze_world import Strip


class Trip(Strip):
    label=Screen.label

    def __init__(self,bank,layout,face,message):
        super().__init__(layout)
        assert 0<len(message)<=72
        self.ink=255-bank[face]
        self.image[15:43,69:680]=255
        Screen.line(self,self.image,20,message)
        self.surface[:]=self.image

"""R3IR. A calibrated voltage for the same learned hand from B1."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from intent_live import Intent, LOCAL, separate, streams, attach, load_agent
from reuse_train import load


class Calibrated(Intent):
    def sense(self, state, rgb, command_fixed, shuffle=None):
        # Earlier stock B1 sensory stages run before the extra currents are
        # attached. They serve the original voice. At a full step the same
        # eye and same hand read the combined drive from this state.
        if state.motion.shape[1] != self.field + 1 + self.pressure.r + self.intent.n:
            return super().sense(state, rgb, command_fixed, shuffle)
        _, signal = self.unpack_motion(state)
        _, gate, hue, _ = signal.split((self.intent.c, 4, 3, self.intent.p), 1)
        level = gate[:, 2:].sum(1, keepdim=True)
        z = self.activation(state.intention, command_fixed) + state.influence
        normal = self.to_hand(z)
        requested = torch.cat((8.*(2.*hue-1.), self.intent.amplitude.expand_as(level)), 1)
        drive = torch.lerp(normal, requested, level)
        colour, light = separate(rgb)
        vision = self.hand.sense(colour, drive if shuffle is None else drive[shuffle])
        return streams(vision, light)

    def event(self, state, hand, eye, motor_weights=None, visual=None):
        # A visible chromatic target has strong colour in the same patch
        # already chosen by the eye. On a blank image, reduce this action's
        # motor and pressure drive. Never use the simulator's visibility.
        signal = state.motion[:, -self.intent.n:]
        focus = signal[:, self.intent.c+2:self.intent.c+4].sum(-1)
        strength = eye.appearance[:,:3].amax(-1)
        dark = focus*(1.-((strength-.10)*1.6).clamp(0.,1.))
        mass = eye.appearance[:,3:]*(1.-dark[:,None])
        live = eye._replace(appearance=torch.cat((eye.appearance[:,:3],mass),1))
        m, velocity, p, changed = super().event(state,hand,live,motor_weights,visual)
        return m-20.*dark, velocity, p-20.*dark, changed


def install(net, tag, dev, revised=False, loader=load):
    attach(net,tag,dev,revised,loader)
    if revised:
        net.__class__ = Calibrated
    return net


def system(tag, dev, revised=False, loader=load):
    stream, _, data = load_agent(tag, dev)
    install(stream.net, tag, dev, revised, loader)
    return stream, data

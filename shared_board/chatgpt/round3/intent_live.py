"""R3I. One enlarged motion vector. No outside cancellation or action rule."""
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Import this before loading R2, which selects its own private root.
LOCAL = Path(os.environ.get("CIRCUIT_WORK", Path.home()/"Documents/data/chatgpt-v1/round3")).resolve()
assert not LOCAL.is_relative_to(HERE.parents[2].resolve())
from hand_evidence import Evidence, load_agent, change
from companion import separate, streams
from intent_train import restore


class Intent(Evidence):
    def start(self, n):
        state = super().start(n)
        return state._replace(motion=torch.cat((state.motion, self.intent.start(n)), 1))

    def unpack_motion(self, state):
        signals = state.motion[:, -self.intent.n:]
        return state._replace(motion=state.motion[:, :-self.intent.n]), signals

    def listen_once(self, q, state, rgb, fixed, command_fixed, ink_fixed, geometry=None,
                    shuffle=None, params=None, spatial_fixed=None):
        previous, signal = self.unpack_motion(state)
        turn, _ = super().listen_once(q, previous, rgb, fixed, command_fixed, ink_fixed,
                                     geometry, None, params, spatial_fixed)
        voltage = self.intent.advance(q[..., 2:], signal)
        motion = torch.cat((turn.state.motion, voltage), 1)
        next_state = turn.state._replace(motion=motion)
        return turn._replace(state=next_state), self.sense(next_state, rgb, command_fixed, shuffle)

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
        requested = torch.cat((8.*(2.*hue-1.), torch.full_like(level, 4.)), 1)
        drive = torch.lerp(normal, requested, level)
        colour, light = separate(rgb)
        vision = self.hand.sense(colour, drive if shuffle is None else drive[shuffle])
        return streams(vision, light)

    def event(self, state, hand, eye, motor_weights=None, visual=None):
        short, signal = self.unpack_motion(state)
        z, gate, hue, press = signal.split((self.intent.c, 4, 3, self.intent.p), 1)
        rest, inhibit, point, touch = gate.unbind(-1)
        move, v, pen, result = super().event(short, hand, eye, motor_weights, visual)
        old = short.motion[:, :self.hand.width]
        # Both projections use the same hand cell parameters and initial
        # voltages. Competition selects one update to the same population.
        toward, speed, cells = self.hand.step(eye, hand[:, None], old, motor_weights)
        distance = torch.linalg.vector_norm(eye.point-hand, dim=1)[:, None, None]
        contact, charge = self.intent.contact(distance, eye.appearance[:, None, 3:], press, self.constants)
        active = point + touch
        updated = torch.lerp(result.motion[:, :self.hand.width], cells, active[:, None])
        motion = torch.cat((updated, result.motion[:, self.hand.width:], z, gate, hue, charge), 1)
        on = rest*move + active*toward[:, 0] - 20.*inhibit
        velocity = rest[:, None]*v + active[:, None]*speed[:, 0]
        current = rest*pen + touch*contact[:, 0] - 16.*(inhibit+point)
        return on, velocity, current, result._replace(motion=motion)


def attach(net, tag, dev, revised=False, loader=restore):
    change(net, 12)
    if revised:
        net.__class__ = Intent
        net.intent = loader(tag, dev, LOCAL)
        net.constants = net.intent.pressure.physical()
    return net


def system(tag, dev, revised=False, loader=restore):
    stream, _, data = load_agent(tag, dev)
    attach(stream.net, tag, dev, revised, loader)
    return stream, data

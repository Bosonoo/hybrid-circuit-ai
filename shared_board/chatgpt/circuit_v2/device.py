"""Fail-closed virtual device and event audit.

No native handle, clipboard, operating-system controller, network,
capture or foreground API exists in this module. A guard can release
or stop only. It never picks a coordinate or a replacement key.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
import contract as io


@dataclass(frozen=True)
class Permit:
    surface: str = ""
    focus: bool = False
    expected: bool = False
    heartbeat: bool = False
    unlocked: bool = False
    takeover: bool = False
    dialog: bool = False
    frame_age: float = float("inf")
    allowed_mouse: bool = False
    allowed_text: bool = False
    owner_channel: bool = False


class LogRow(NamedTuple):
    attempt: io.Command
    allowed: bool
    reason: str
    applied: io.Command
    pressed: torch.Tensor
    released: torch.Tensor
    key_down: torch.Tensor
    key_up: torch.Tensor


def scalar(flag):
    if flag.numel()!=1:
        raise ValueError("An operator guard handles a single virtual surface")
    return bool(flag)


def reject(cmd,permit):
    if permit.takeover or not permit.heartbeat or not permit.unlocked:
        return "stop"
    if not permit.expected or not permit.focus or permit.dialog:
        return "focus"
    if permit.surface not in ("virtual-canvas","virtual-owner","virtual-practice"):
        return "allowlist"
    if not 0.<=permit.frame_age<=.04:
        return "stale"
    if not all(bool(torch.isfinite(x).all()) for x in cmd):
        return "nonfinite"
    if cmd.keys.shape!=(1,io.LINES) or cmd.buttons.shape!=(1,3) or cmd.velocity.shape!=(1,2):
        return "shape"
    if cmd.wheel.shape!=(1,) or cmd.move.shape!=(1,):
        return "shape"
    if any(bool(((x!=0.) & (x!=1.)).any()) for x in (cmd.keys,cmd.buttons)):
        return "levels"
    if scalar(cmd.velocity.norm(dim=1)>io.CAP+1.e-5) or scalar(cmd.wheel.abs()>1.):
        return "bounds"
    if not scalar(cmd.move) and bool(cmd.velocity.any()):
        return "motion"
    if bool(cmd.keys.any()):
        if not permit.allowed_text or not permit.owner_channel or permit.surface!="virtual-owner":
            return "text"
        if bool(cmd.keys[:,io.K+1:].any()) or int(cmd.keys[:,:io.K].sum())>1:
            return "chord"
        for key in ("Enter","Esc","Tab","Insert","Delete","PgUp","PgDown"):
            if scalar(cmd.keys[:,io.KEYS.index(key)]):
                return "key"
    if scalar(cmd.move) or bool(cmd.buttons.any()) or scalar(cmd.wheel!=0):
        if not permit.allowed_mouse or permit.surface=="virtual-owner":
            return "mouse"
        if scalar(cmd.buttons.sum(-1)>1.):
            return "multiple"
    return ""


def neutral(body):
    return io.Command(torch.zeros_like(body.cursor[:,0],dtype=torch.bool),torch.zeros_like(body.cursor),
                      torch.zeros_like(body.buttons),torch.zeros_like(body.keys),
                      torch.zeros_like(body.cursor[:,0]))


def integer_step(body,cmd):
    # Subpixel debt is kept only while moving. Choose the nearest point
    # on the bounded integer lattice, including at the diagonal limit.
    v=(body.residual+cmd.velocity)*cmd.move[:,None]
    x=torch.arange(-6,7,device=v.device,dtype=v.dtype)
    lattice=torch.cartesian_prod(x,x)
    lattice=lattice[lattice.square().sum(-1)<=io.CAP**2]
    delta=lattice[(lattice[None]-v[:,None]).square().sum(-1).argmin(1)]
    destination=(body.cursor+delta).clamp(1.,126.)
    moved=destination-body.cursor
    residual=torch.where((moved-delta).abs()<1.e-5,(v-delta).clamp(-1.,1.),0.)
    return io.Body(destination,moved,cmd.buttons,cmd.keys,residual)


class VirtualDevice:
    def __init__(self,position,integer=False):
        if position.shape!=(1,2):
            raise ValueError("one virtual body required")
        self.body=io.rest(position.detach().clone())
        self.integer=integer
        self.history=[]
        self.stopped=False

    def restore_released(self,position):
        # Never use a checkpoint to press a previously held physical key.
        self.body=io.rest(position.detach().clone())
        self.stopped=True

    def deliver(self,attempt,permit):
        cmd=io.detach(attempt,copy=True)
        reason="latched" if self.stopped else reject(cmd,permit)
        apply=neutral(self.body) if reason else cmd
        old=self.body
        self.body=integer_step(old,apply) if self.integer else io.apply(old,apply)
        self.stopped=bool(reason)
        row=LogRow(cmd,not reason,reason,apply,apply.buttons>old.buttons,apply.buttons<old.buttons,
                   apply.keys>old.keys,apply.keys<old.keys)
        self.history.append(row)
        return row

    def stop(self):
        self.stopped=True
        return self.deliver(neutral(self.body),Permit())

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.stop()
        return False

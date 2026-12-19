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
    if not isinstance(permit,Permit) or type(permit.surface) is not str:
        return "context"
    flags=(permit.focus,permit.expected,permit.heartbeat,permit.unlocked,permit.takeover,
           permit.dialog,permit.allowed_mouse,permit.allowed_text,permit.owner_channel)
    if any(type(x) is not bool for x in flags):
        return "context"
    if type(permit.frame_age) not in (int,float) or not 0.<=permit.frame_age<=.04:
        return "stale"
    if permit.takeover or not permit.heartbeat or not permit.unlocked:
        return "stop"
    if not permit.expected or not permit.focus or permit.dialog:
        return "focus"
    if permit.surface not in ("virtual-canvas","virtual-owner","virtual-practice"):
        return "allowlist"
    if not isinstance(cmd,io.Command) or not all(isinstance(x,torch.Tensor) for x in cmd):
        return "types"
    if any(x.layout!=torch.strided or x.device.type=="meta" for x in cmd):
        return "types"
    if cmd.move.dtype!=torch.bool or any(x.dtype not in (torch.float32,torch.float64) for x in cmd[1:]):
        return "types"
    if any(x.device!=cmd.velocity.device for x in cmd):
        return "device"
    if any(x.dtype!=cmd.velocity.dtype for x in cmd[1:]):
        return "types"
    if cmd.keys.shape!=(1,io.LINES) or cmd.buttons.shape!=(1,3) or cmd.velocity.shape!=(1,2):
        return "shape"
    if cmd.wheel.shape!=(1,) or cmd.move.shape!=(1,):
        return "shape"
    if not all(bool(torch.isfinite(x).all()) for x in cmd):
        return "nonfinite"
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
        self.body=self._released(position)
        self.surface=None
        self.integer=integer
        self.history=[]
        self.stopped=False

    @staticmethod
    def _released(position):
        if (not isinstance(position,torch.Tensor) or position.layout!=torch.strided
                or position.device.type=="meta" or position.shape!=(1,2)
                or position.dtype not in (torch.float32,torch.float64)
                or not bool(((position>=1.) & (position<=126.)).all())):
            raise ValueError("one finite virtual position inside the practice surface required")
        return io.rest(position.detach().clone())

    def restore_released(self,position):
        # Stop first. An invalid reacquisition must never leave a held level.
        self.stop()
        self.body=self._released(position)
        self.surface=None

    def deliver(self,attempt,permit):
        old=self.body
        reason="latched" if self.stopped else reject(attempt,permit)
        if not reason and (attempt.velocity.device!=old.cursor.device or attempt.velocity.dtype!=old.cursor.dtype):
            reason="device"
        if not reason and self.surface is not None and permit.surface!=self.surface:
            if any(bool(x.any()) for x in (old.buttons,old.keys,old.residual)):
                reason="surface"
        cmd=(io.Command(*(v.detach().clone() if isinstance(v,torch.Tensor) and v.layout==torch.strided
                          else v for v in attempt)) if isinstance(attempt,io.Command) else attempt)
        apply=neutral(old) if reason else cmd
        state=integer_step(old,apply) if self.integer else io.apply(old,apply)
        self.body=io.detach(state,copy=True)
        self.surface=None if reason else permit.surface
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

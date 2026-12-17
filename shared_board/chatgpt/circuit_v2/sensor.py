"""Retina for the first colour-mark pilot. No simulator import.

An opponent-colour field estimates optical locations. This is strong
feature engineering. The same shared local projection processes
the overview, the hand, the gaze and all three verification patches.
"""
from typing import NamedTuple

import torch
from contract import LINES
from torch import nn
import torch.nn.functional as F


class Vision(NamedTuple):
    surface: torch.Tensor
    seen: torch.Tensor
    centre: torch.Tensor
    gaze: torch.Tensor
    strength: torch.Tensor
    trace: torch.Tensor
    clock: torch.Tensor
    start: torch.Tensor
    peaks: torch.Tensor


class Packet(NamedTuple):
    local: torch.Tensor
    optical: torch.Tensor
    body: torch.Tensor


def offsets(side):
    u = torch.arange(side)
    y, x = torch.meshgrid(u, u, indexing="ij")
    return torch.stack((x, y), -1).reshape(-1, 2) - side//2


def held(mask, new, old):
    return torch.where(mask.reshape(-1, *([1] * (new.ndim - 1))), new, old)


class Retina(nn.Module):
    def __init__(self):
        super().__init__()
        grid = (offsets(32) + 16).float() * 4. + 1.5
        self.register_buffer("grid", grid)
        self.register_buffer("checks", torch.cat([offsets(24), offsets(16)]+[offsets(8)]*3))
        self.register_buffer("groups", torch.repeat_interleave(torch.arange(5),
                                                       torch.tensor([576, 256, 64, 64, 64])))
        self.register_buffer("coords", torch.arange(24).float())
        self.receptors = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.Tanh(),
                              nn.Conv2d(16, 32, 3, padding=1), nn.Tanh(), nn.AvgPool2d(2),
                              nn.Flatten(), nn.Linear(512, 16), nn.Tanh())
        self.eye = nn.Linear(96 + 32, 96)
        self.muscle = nn.Linear(2+2+3+LINES+2, 32)
        self.register_buffer("scale", torch.tensor([1., 4., 16., 64.]))
        self.register_buffer("times", torch.tensor([.04, .12, .25, .50]))

    def start(self, n):
        z = self.grid.new_zeros
        return Vision(z(n, 4, 32, 32), z(n), z(n, 2), z(n, 2)+63.5, z(n), z(n,32,32),
                      z(n), z(n,2), z(n,10,6))

    def aperture(self, obs, centres):
        xy = centres.round().long()[:, self.groups] + self.checks
        x, y = xy.unbind(-1)
        valid = (x>=0) & (x<128) & (y>=0) & (y<128)
        idx = (y*128+x).clamp(0, 16383)
        patch = obs.pixels.flatten(2).gather(-1, idx[:,None].expand(-1,3,-1))
        patch = torch.where(valid[:,None], patch, .5)
        return (patch[:,:,:576].reshape(-1,3,24,24), patch[:,:,576:832].reshape(-1,3,16,16),
                patch[:,:,832:].reshape(-1,3,3,8,8).transpose(1,2))

    def location(self, patch, centre, side):
        # An opaque grey cursor can erase part of a coloured square.
        # Profiles recover positions from the remaining rows and columns.
        weight = (patch[:,0]-patch[:,2]).abs()
        profiles = torch.stack((weight.amax(-2), weight.amax(-1)), 1)
        span = profiles.sum(-1)
        offset = (profiles @ (self.coords[:side]-side//2)) / span.clamp_min(.0001)
        inside = (torch.maximum(profiles[:,:,0],profiles[:,:,-1]).amax(1) < .008) & (span.amin(-1) > .015)
        return centre.round()+offset, inside, span.mean(-1)

    def sample(self, obs, prev):
        n = len(obs.cursor)
        rgb = obs.pixels
        fresh = obs.fresh
        rgb_small = F.avg_pool2d(rgb,4)
        chroma = (rgb[:,0:1]-rgb[:,2:3]).abs()
        light = torch.cat((rgb_small,F.avg_pool2d(chroma,4)),1)
        first = prev.seen==0
        diff = held(fresh & ~first, light-prev.surface, torch.zeros_like(light))
        field = held(fresh, held(first, light, prev.surface+.8*diff), prev.surface)
        # Surface and transients share coordinates. A repeated camera
        # sample cannot accumulate support or manufacture motion.
        energy = light[:,3]
        strength = energy.flatten(1).amax(1)
        priority = (energy+.1*field[:,3]+.04*diff[:,3].clamp_min(0))*(1.-.025*prev.trace)
        high = F.max_pool2d(priority[:,None], 5, 1, 2)[:,0]
        scores = priority.masked_fill(priority < high, 0.)
        levels, sites = scores.flatten(1).topk(10,1)
        xy = self.grid[sites]
        present = strength > .008
        mass = energy.flatten(1)
        coarse = (mass @ self.grid)/mass.sum(1,keepdim=True).clamp_min(.0001)
        # Distinct likely sites are retained together even for a tie.
        apart = (xy - xy[:,:1]).abs().amax(-1) > 12.
        rival = (levels * apart).amax(1) / levels[:,0].clamp_min(.0001)
        tone = light[:, :3].flatten(2).transpose(1,2).gather(1, sites[...,None].expand(-1,-1,3))
        peaks = torch.cat((xy,levels[...,None],tone),-1)
        centres = torch.cat((obs.cursor[:,None],prev.gaze[:,None],xy[:,:3]),1)
        hand, gaze, test = self.aperture(obs, centres)
        hxy, hok, hspan = self.location(hand, obs.cursor, 24)
        gxy, gok, gspan = self.location(gaze, prev.gaze, 16)
        distance = lambda p: (coarse-p).abs().amax(-1)
        hok = hok & (distance(hxy)<6.)
        gok = gok & (distance(gxy)<6.)
        point = held(present, held(hok,hxy,held(gok,gxy,coarse)),obs.cursor)
        point = held(fresh, point, prev.centre)
        strength = held(fresh, strength, prev.strength)
        active = strength>.008
        shift = fresh & (first | (active!=(prev.strength>.008)) |
                         ((point-prev.centre).norm(dim=-1)>5.) & active)
        timer = torch.where(shift, 0., prev.clock + obs.elapsed).clamp_max(4.)
        start = held(shift, point-obs.cursor, prev.start)
        rel = (point-obs.cursor) * active[:,None]
        radius = rel.norm(dim=-1,keepdim=True)
        magnitude = start.norm(dim=-1,keepdim=True)
        visit = (self.grid[None]-prev.gaze[:,None]).abs().amax(-1).lt(8.).view(n,32,32)
        trace = held(fresh,torch.maximum(.86*prev.trace,visit.float()),prev.trace)
        v = Vision(field,torch.ones_like(prev.seen),point,prev.gaze,strength,trace,timer,start,
                   held(fresh,peaks,prev.peaks))
        # Multiple gains allow local and long-range error on the same rails.
        optical = torch.cat(((rel[:,:,None]/self.scale).tanh().flatten(1),
            rel/radius.clamp_min(1.), (radius/self.scale).tanh(),
            (timer[:,None]/self.times).tanh(), start/128., magnitude/128.,
            torch.stack((active.float(),(strength*12.).clamp_max(1.),rival,hspan/6.,gspan/6.,
                hok.float(),gok.float(),fresh.float(),shift.float(),obs.age/.1,
                (diff[:,3].abs().flatten(1).amax(1)*8.).clamp_max(1.)),1)),1).clamp(-1.,1.)
        body = torch.cat((obs.cursor/64.-1.,obs.displacement/6.,obs.buttons,obs.keys,
                          obs.elapsed[:,None]/.02,obs.age[:,None]/.1),-1)
        views = torch.cat((F.avg_pool2d(field[:,:3],4)[:,None],F.avg_pool2d(hand,3)[:,None],
                          F.avg_pool2d(gaze,2)[:,None],test),1)
        r,g,b = views.unbind(2)
        y = (r+2*g+b)*.25
        local = torch.stack((y-.5,r-g,b-(r+g)*.5,(r-b).abs(),
                          y-F.avg_pool2d(y,3,1,1,count_include_pad=False)),2)
        return Packet(local,optical,body),v

    def project_packet(self, p):
        x = self.receptors(p.local.reshape(-1,5,8,8)).view(*p.optical.shape[:-1],96)
        high = self.eye(torch.cat((x,p.optical),-1)).tanh()
        body = self.muscle(p.body).tanh()
        # Keep measured phase, displacement and subpixel location available.
        return torch.cat((p.optical, high, body), -1)

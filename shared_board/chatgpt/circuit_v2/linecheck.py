"""A scalar relation between familiar and experienced optical contacts.

A correct key assignment preserves some cross-key optical structure even
when mean brightness or stroke weight changes. This assumption is testable.
"""
import torch
from torch.nn.functional import normalize


def spatial(bank):
    # Subtract the common part of each of eight brightness channels.
    # One pattern per visitor. No key from one visitor can affect another.
    return normalize((bank-bank.mean(-2,keepdim=True)).flatten(-2),dim=-1,eps=1.e-5)


def alignment(known,bank):
    return (spatial(bank) @ spatial(known).T).amax(-1,keepdim=True)


def energy(bank):
    return bank.square().mean((-1,-2)).sqrt().unsqueeze(-1)


def voltage(signal,coeff):
    return (signal*coeff[1]+coeff[0]).sigmoid()

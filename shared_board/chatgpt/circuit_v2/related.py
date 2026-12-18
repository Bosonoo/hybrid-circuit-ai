"""Widen only the two approved contact subspaces. No new online rule."""
import torch
from torch import nn
from distinguish import Distinguish
from width import RANK


class Related(Distinguish):
    def __init__(self,seed):
        super().__init__(seed)
        layers,rank,k=self.tool_words.shape
        assert rank==RANK
        self.tool_words=nn.Parameter(torch.zeros(layers,rank+1,k),requires_grad=False)

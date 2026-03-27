"""Differentiable Neural Computer — external memory with neural read/write.

Based on Graves et al. (Nature, 2016). A fully differentiable memory that
learns WHAT to store, WHERE to store, and WHEN to retrieve — via backprop.
NOT a vector database. An end-to-end trained memory matrix.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryState:
    def __init__(self, memory, usage, precedence, read_weights, write_weights):
        self.memory = memory
        self.usage = usage
        self.precedence = precedence
        self.read_weights = read_weights
        self.write_weights = write_weights

    @staticmethod
    def initial(B, N, W, R, device):
        return MemoryState(
            memory=torch.zeros(B, N, W, device=device),
            usage=torch.zeros(B, N, device=device),
            precedence=torch.zeros(B, N, device=device),
            read_weights=torch.zeros(B, R, N, device=device),
            write_weights=torch.zeros(B, N, device=device),
        )


class DNC(nn.Module):
    """Differentiable Neural Computer.

    Usage:
        dnc = DNC(input_dim=64, output_dim=32)
        state = None
        for x in sequence:
            output, state = dnc(x, state)
    """

    def __init__(self, input_dim=64, output_dim=32, hidden_dim=256,
                 n_slots=128, mem_width=64, n_read_heads=4):
        super().__init__()
        self.n_slots = n_slots
        self.mem_width = mem_width
        self.n_read_heads = n_read_heads
        self.hidden_dim = hidden_dim

        controller_in = input_dim + n_read_heads * mem_width
        self.controller = nn.LSTMCell(controller_in, hidden_dim)

        # Interface: read keys, write key, erase, write, gates
        iface_size = (
            mem_width * n_read_heads  # read keys
            + n_read_heads            # read strengths
            + mem_width               # write key
            + 1                       # write strength
            + mem_width               # erase
            + mem_width               # write
            + 1                       # alloc gate
            + 1                       # write gate
        )
        self.interface = nn.Linear(hidden_dim, iface_size)
        self.output_layer = nn.Linear(hidden_dim + n_read_heads * mem_width, output_dim)
        self.h0 = nn.Parameter(torch.zeros(1, hidden_dim))
        self.c0 = nn.Parameter(torch.zeros(1, hidden_dim))

    def forward(self, x, state=None, ctrl_state=None):
        B = x.shape[0]
        device = x.device
        R, N, W = self.n_read_heads, self.n_slots, self.mem_width

        if state is None:
            state = MemoryState.initial(B, N, W, R, device)
        if ctrl_state is None:
            h = self.h0.expand(B, -1).contiguous()
            c = self.c0.expand(B, -1).contiguous()
        else:
            h, c = ctrl_state

        # Previous reads
        prev_reads = (state.read_weights @ state.memory).reshape(B, -1)

        # Controller
        h, c = self.controller(torch.cat([x, prev_reads], -1), (h, c))

        # Parse interface
        iface = self.interface(h)
        idx = 0
        def sl(n):
            nonlocal idx; r = iface[:, idx:idx+n]; idx += n; return r

        read_keys = sl(W * R).reshape(B, R, W)
        read_str = F.softplus(sl(R)).unsqueeze(-1)
        write_key = sl(W)
        write_str = F.softplus(sl(1))
        erase = torch.sigmoid(sl(W))
        write_vec = sl(W)
        alloc_gate = torch.sigmoid(sl(1))
        write_gate = torch.sigmoid(sl(1))

        # Content-based addressing
        def content_addr(memory, key, strength):
            k = F.normalize(key, dim=-1)
            m = F.normalize(memory, dim=-1)
            if k.dim() == 2:
                k = k.unsqueeze(1)
            if strength.dim() == 1:
                strength = strength.unsqueeze(-1).unsqueeze(-1)
            elif strength.dim() == 2:
                strength = strength.unsqueeze(-1)
            sim = torch.bmm(k, m.transpose(1, 2))
            return F.softmax(sim * strength, dim=-1)

        # Write
        write_content = content_addr(state.memory, write_key, write_str).squeeze(1)
        # Allocation (simplified: prefer least-used)
        sorted_usage, indices = torch.sort(state.usage)
        alloc = (1 - sorted_usage) * torch.cumprod(
            torch.cat([torch.ones(B, 1, device=device), sorted_usage[:, :-1]], 1), 1
        )
        allocation = torch.zeros_like(state.usage).scatter_(1, indices, alloc)

        ww = write_gate * (alloc_gate * allocation + (1 - alloc_gate) * write_content)

        # Erase + write
        memory = state.memory * (1 - ww.unsqueeze(2) * erase.unsqueeze(1))
        memory = memory + ww.unsqueeze(2) * write_vec.unsqueeze(1)

        # Read
        read_w = content_addr(memory, read_keys, read_str)
        read_vecs = (read_w @ memory).reshape(B, -1)

        # Update usage
        usage = state.usage + ww - state.usage * ww

        new_state = MemoryState(
            memory=memory, usage=usage, precedence=ww,
            read_weights=read_w, write_weights=ww,
        )
        output = self.output_layer(torch.cat([h, read_vecs], -1))
        return output, new_state, (h, c)

"""Heat kernel attention bias for the transformers Longformer.

`w` below is the one-sided window (your old `attention_window`), which is half of
the transformers `attention_window`. Written against transformers 5.27.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.longformer.modeling_longformer import LongformerSelfAttention

HEAT_SCALE = 0.005
THETA_SCALE = 300

class HeatKernelSelfAttention(LongformerSelfAttention):
    def init_heat(self, order: int, theta: float, use_global: bool = True):
        assert order > 0
        self.w = self.one_sided_attn_window_size  # neighbourhood of the graph
        self.order = order
        self.radius = self.w * order
        self.one_sided_attn_window_size = self.radius  # attention must cover the kernel
        device = self.query.weight.device
        self.theta = nn.Parameter(torch.full((self.num_heads,), theta, device=device))
        self.use_global_heat = use_global
        if use_global:
            self.theta_global = nn.Parameter(torch.full((self.num_heads,), theta, device=device))

    def forward(self, hidden_states, attention_mask=None, is_index_masked=None,
                is_index_global_attn=None, is_global_attn=None, output_attentions=False):
        self._add_local = True
        self._global_heat = None
        if is_global_attn and self.use_global_heat:
            self._global_heat = self.global_heat(is_index_global_attn)  # (1, H, m, N)
        return super().forward(hidden_states, attention_mask, is_index_masked,
                               is_index_global_attn, is_global_attn, output_attentions)

    def _sliding_chunks_query_key_matmul(self, query, key, window_overlap):
        scores = super()._sliding_chunks_query_key_matmul(query, key, window_overlap)
        if self._add_local:  # first call: q·k scores. The second call builds the padding mask.
            self._add_local = False
            scores = scores + HEAT_SCALE * self.local_heat(query.size(1), query.device).to(scores.dtype)
        return scores

    def _concat_with_global_key_attn_probs(self, *args, **kwargs):
        scores = super()._concat_with_global_key_attn_probs(*args, **kwargs)  # (B, N, H, m)
        if self._global_heat is None:
            return scores
        return scores + HEAT_SCALE * self._global_heat.permute(0, 3, 1, 2).to(scores.dtype)

    def _compute_global_attn_output_from_hidden(
        self, hidden_states, max_num_global_attn_indices, is_local_index_global_attn_nonzero,
        is_index_global_attn_nonzero, is_local_index_no_global_attn_nonzero, is_index_masked,
    ):
        if self._global_heat is None:  # global heat is off: the built-in computation
            return super()._compute_global_attn_output_from_hidden(
                hidden_states, max_num_global_attn_indices, is_local_index_global_attn_nonzero,
                is_index_global_attn_nonzero, is_local_index_no_global_attn_nonzero, is_index_masked)
        seq_len, bsz = hidden_states.shape[:2]
        m = max_num_global_attn_indices
        selected = hidden_states.new_zeros(m, bsz, self.embed_dim)
        selected[is_local_index_global_attn_nonzero[::-1]] = hidden_states[is_index_global_attn_nonzero[::-1]]

        def split(x):  # (length, B, E) -> (B, H, length, head_dim)
            return x.view(x.size(0), bsz, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        q = split(self.query_global(selected) / math.sqrt(self.head_dim))
        k = split(self.key_global(hidden_states))
        v = split(self.value_global(hidden_states))

        scores = q @ k.transpose(-1, -2)  # (1, H, m, N)
        scores = scores + HEAT_SCALE * self._global_heat.to(scores.dtype)
        lowest = torch.finfo(scores.dtype).min
        padded_rows = torch.ones(bsz, m, dtype=torch.bool, device=scores.device)
        padded_rows[is_local_index_global_attn_nonzero] = False
        scores = scores.masked_fill(padded_rows[:, None, :, None], lowest)
        scores = scores.masked_fill(is_index_masked[:, None, None, :], lowest)

        probs = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(scores)
        probs = F.dropout(probs, p=self.dropout, training=self.training)
        return probs @ v, probs

    def local_heat(self, seq_len: int, device) -> torch.Tensor:
        """Log of the order-R truncated heat kernel, shape (1, seq_len, heads, 2*radius+1)."""
        w, R, radius = self.w, self.order, self.radius
        band = 2 * radius + 1
        positions = torch.arange(seq_len, device=device)
        absolute = positions[:, None] + torch.arange(-radius, radius + 1, device=device)
        in_bounds = (absolute >= 0) & (absolute < seq_len)
        safe = absolute.clamp(0, seq_len - 1)
        degree = (positions + w + 1).clamp(max=seq_len) - (positions - w).clamp(min=0) - 1
        stay = 1.0 - degree[safe].float() / (2 * w)

        theta = F.relu(THETA_SCALE * self.theta).float().clamp_min(1e-3)
        orders = torch.arange(R + 1, device=device, dtype=torch.float32)
        coefficients = (orders * theta.log()[:, None] - torch.lgamma(orders + 1) - theta[:, None]).exp()

        columns = torch.arange(band, device=device)
        left = (columns - w).clamp(min=0)
        right = (columns + w + 1).clamp(max=band)

        A = torch.zeros(seq_len, band, device=device, dtype=torch.float32)  # band of P^r
        A[:, radius] = 1.0
        heat = coefficients[:, 0, None] * A[:, None, :]
        for r in range(1, R + 1):
            cumulative = F.pad(A.cumsum(dim=-1), (1, 0))
            A = (cumulative[:, right] - cumulative[:, left] - A) / (2 * w) + A * stay
            A = A.clamp_min(0.0) * in_bounds
            heat = heat + coefficients[:, r, None] * A[:, None, :]
        return heat.clamp_min(torch.finfo(heat.dtype).tiny).log()[None]

    def global_heat(self, is_global: torch.Tensor) -> torch.Tensor:
        """Log heat kernel of the complete graph from each global token, shape (1, heads, m, N).

        Like your version, assumes global tokens are at the same positions in every sample.
        """
        N = is_global.size(1)
        m = int(is_global.sum(dim=1).max())
        global_positions = torch.full((m,), -1, dtype=torch.long, device=is_global.device)
        rows, columns = is_global.nonzero(as_tuple=True)
        slots = (is_global.long().cumsum(dim=1) - 1)[rows, columns]
        global_positions[slots] = columns

        theta = F.relu(THETA_SCALE * self.theta_global).float().clamp_min(1e-3)
        rate = theta * N / (N - 1)
        log_diag = torch.log1p((N - 1) * torch.exp(-rate)) - math.log(N)
        log_offdiag = torch.log(-torch.expm1(-rate)) - math.log(N)
        is_diagonal = global_positions[:, None] == torch.arange(N, device=is_global.device)
        return torch.where(is_diagonal[None], log_diag[:, None, None], log_offdiag[:, None, None])[None]


def add_heat_kernel(model, order: int = 1, theta: float = 1e-3, global_heat: bool = True):
    """Turn on the heat kernel in a loaded LongformerModel, keeping its pretrained weights.

    global_heat=False keeps the local heat only (use it when many tokens have global attention).
    """
    for layer in model.encoder.layer:
        attention = layer.attention.self
        attention.__class__ = HeatKernelSelfAttention
        attention.init_heat(order, theta, global_heat)
    # the model pads inputs to a multiple of this value
    model.config.attention_window = [2 * layer.attention.self.radius for layer in model.encoder.layer]
    print(f"heat kernel: attention window {model.config.attention_window[0]} "
          f"(base {2 * model.encoder.layer[0].attention.self.w} x order {order})")
    return model
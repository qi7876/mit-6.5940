import utils as _utils  # noqa: F401  # ensure transformers patches in utils.config run first

import functools
import math
from typing import Optional

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import maybe_autocast


class GELUTanh(nn.Module):
    def __init__(self, use_gelu_tanh_python: bool = False):
        super().__init__()
        self.act = functools.partial(nn.functional.gelu, approximate="tanh")

    def forward(self, input):
        return self.act(input)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Gemma3MLP(nn.Module):
    def __init__(self, config: Gemma3TextConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = GELUTanh()

    def forward(self, x):
        with torch.profiler.record_function("gate_proj"):
            gate = self.gate_proj(x)
        with torch.profiler.record_function("up_proj"):
            up_x = self.up_proj(x)
        with torch.profiler.record_function("act_fn"):
            gate_up = self.act_fn(gate) * up_x
        with torch.profiler.record_function("down_proj"):
            down_proj = self.down_proj(gate_up)
        return down_proj


class Gemma3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Gemma3Attention(nn.Module):
    def __init__(self, config: Gemma3TextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = (
            config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        )
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = config.query_pre_attn_scalar**-0.5
        self.attention_dropout = self.config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.attn_logit_softcapping = None
        self.sliding_window = None
        self.is_sliding = False

        self.q_norm = Gemma3RMSNorm(dim=config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Gemma3RMSNorm(dim=config.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_kv_cache: bool = True,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        prefill_hidden_states: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        with torch.profiler.record_function("q_proj"):
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states = self.q_norm(query_states)

        if use_kv_cache:
            with torch.profiler.record_function("k_proj"):
                key_states = (
                    self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                )
            with torch.profiler.record_function("v_proj"):
                value_states = (
                    self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                )
            key_states = self.k_norm(key_states)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            assert past_key_values is not None, (
                "past_key_values should not be None when use_kv_cache is True"
            )
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_cache, value_cache = (
                past_key_values.layers[self.layer_idx].keys,
                past_key_values.layers[self.layer_idx].values,
            )
            if key_cache is not None:
                key_states = torch.cat([key_cache, key_states], dim=2)
                value_states = torch.cat([value_cache, value_states], dim=2)
            else:
                past_key_values.layers[self.layer_idx].keys = key_states
                past_key_values.layers[self.layer_idx].values = value_states

        else:
            assert prefill_hidden_states is not None, (
                "prefill_hidden_states should not be None when use_kv_cache is False"
            )
            all_hidden_states = torch.cat([prefill_hidden_states, hidden_states], dim=1)
            full_shape = (*all_hidden_states.shape[:-1], -1, self.head_dim)
            key_states = self.k_proj(all_hidden_states).view(full_shape).transpose(1, 2)
            value_states = (
                self.v_proj(all_hidden_states).view(full_shape).transpose(1, 2)
            )
            key_states = self.k_norm(key_states)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

        # we will use flash attention by default
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        with torch.profiler.record_function("attn_op"):
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output


class Gemma3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config, device=None, layer_type=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_type = {}
        rope_params = self.config.rope_parameters[layer_type]
        self.rope_type[layer_type] = rope_params["rope_type"]
        rope_init_fn = self.compute_default_rope_parameters
        curr_inv_freq, curr_attention_scaling = rope_init_fn(
            self.config, device, layer_type=layer_type
        )
        self.register_buffer(f"{layer_type}_inv_freq", curr_inv_freq, persistent=False)
        setattr(self, f"{layer_type}_original_inv_freq", curr_inv_freq)
        setattr(self, f"{layer_type}_attention_scaling", curr_attention_scaling)

    @staticmethod
    def compute_default_rope_parameters(
        config: Optional[Gemma3TextConfig] = None,
        device: Optional["torch.device"] = None,
        seq_len: Optional[int] = None,
        layer_type: Optional[str] = None,
    ) -> tuple["torch.Tensor", float]:
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )

        attention_factor = 1.0
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device=device, dtype=torch.float
                )
                / dim
            )
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    def forward(self, x, position_ids, layer_type=None):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")

        inv_freq_expanded = (
            inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Gemma3DecoderLayer(nn.Module):
    def __init__(self, config: Gemma3TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.attention_type = "full_attention"
        self.self_attn = Gemma3Attention(config=config, layer_idx=layer_idx)
        self.mlp = Gemma3MLP(config)
        self.input_layernorm = Gemma3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = Gemma3RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = Gemma3RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[
        torch.FloatTensor, Optional[tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        residual = hidden_states

        with torch.profiler.record_function("input_norm"):
            hidden_states = self.input_layernorm(hidden_states)

        with torch.profiler.record_function("self_attn"):
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        with torch.profiler.record_function("post_attn_norm"):
            hidden_states = self.post_attention_layernorm(hidden_states)
        with torch.profiler.record_function("res"):
            hidden_states = residual + hidden_states

        residual = hidden_states

        with torch.profiler.record_function("pre_ffn_norm"):
            hidden_states = self.pre_feedforward_layernorm(hidden_states)
        with torch.profiler.record_function("mlp"):
            hidden_states = self.mlp(hidden_states)
        with torch.profiler.record_function("post_ffn_norm"):
            hidden_states = self.post_feedforward_layernorm(hidden_states)
        with torch.profiler.record_function("res"):
            hidden_states = residual + hidden_states

        return hidden_states


def latency(fn, *args, warmup=10, repeat=100, **kwargs):
    """
    Args:
        fn (Callable): Target function to be benchmarked.
        *args: Positional inputs forwarded to fn.
        warmup (int): Number of warmup invocations to stabilize kernels.
        repeat (int): Number of timed iterations to average.
        **kwargs: Keyword inputs forwarded to fn.
    Returns:
        float: Mean latency in seconds computed from CUDA event timings.
    """

    # Warmup the function for the number of 'warmup' times. Make sure to call `torch.cuda.synchronize()` at the end of warmup.

    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    # Measure the time of each execution for the number of 'repeat' times. Record the time of each execution in the 'times' list.
    times = []

    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args, **kwargs)
        end.record()
        # Don't forget to synchronize the device
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    # Return the average time of the repeated executions in seconds
    times = torch.tensor(times)
    return times.mean().item() / 1000


def gemm_mac(x: torch.Tensor, y: torch.Tensor):
    """
    Args:
        x (torch.Tensor): Left matrix shaped (N, K).
        y (torch.Tensor): Right matrix shaped (K, M).
    Returns:
        int: Multiply-accumulate count for computing x @ y.
    """
    return x.size(0) * y.size(1) * x.size(1)


def gemm_io(A, B):
    """
    Args:
        A (torch.Tensor): Left matrix shaped (N, K).
        B (torch.Tensor): Right matrix shaped (K, M).
    Returns:
        int: Total bytes read/written (assuming fp32) for computing A @ B.
    """
    return (
        (A.size(0) * A.size(1) + B.size(0) * B.size(1) + A.size(0) * B.size(1)) * 32 / 8
    )


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Args:
        q (torch.Tensor): Query tensor of shape (B, H, L_q, D_h).
        k (torch.Tensor): Key tensor of shape (B, H, L_kv, D_h).
        v (torch.Tensor): Value tensor of shape (B, H, L_kv, D_h).
        attn_mask (torch.Tensor, optional): Attention mask of shape (B, H, L_q, L_kv).
    Returns:
        torch.Tensor: Attention output of shape (B, H, L_q, D_h).
    """
    score = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            score = score.masked_fill(~attn_mask, float("-inf"))
        else: 
            score += attn_mask
    attn = torch.softmax(score, -1)
    return torch.matmul(attn, v)

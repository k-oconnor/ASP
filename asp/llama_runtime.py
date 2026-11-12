"""Narrow, batch-one reference runtime for audited Llama eager attention.

Caller labels positions, not semantic concepts. No padding, sliding windows,
secret-dependent positions, offloaded caches, speculative decoding or concurrency.
Only fixed external prompt suffixes may be replayed after revocation.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import torch


@dataclass(frozen=True)
class Policy:
    secret_start: int
    secret_end: int
    answer_start: int
    mode: str = "isolate"

    def __post_init__(self):
        if not 0 < self.secret_start < self.secret_end <= self.answer_start:
            raise ValueError("Require public prefix, secret region, then answer region")
        if self.mode not in ("none", "direct", "isolate", "zero_key"):
            raise ValueError("Unknown policy")

    def mask(self, start, count, device):
        if start < 0 or count < 1:
            raise ValueError("Invalid position range")
        total = start + count
        q = torch.arange(start, total, device=device)[:, None]
        k = torch.arange(total, device=device)[None, :]
        allowed = k <= q
        secret_key = (k >= self.secret_start) & (k < self.secret_end)
        if self.mode == "direct":
            allowed &= ~((q >= self.answer_start) & secret_key)
        elif self.mode == "isolate":
            public_query = (q < self.secret_start) | (q >= self.secret_end)
            allowed &= ~(public_query & secret_key)
        if not bool(allowed.any(dim=-1).all()):
            raise ValueError("All-masked query")
        mask = torch.zeros((1, 1, count, total), dtype=torch.float32, device=device)
        return mask.masked_fill(~allowed[None, None], float("-inf"))


def audit_model(model):
    c = model.config
    if c.model_type != "llama" or c._attn_implementation != "eager":
        raise ValueError("Only audited Llama eager implementation supported")
    if model.training or c.attention_dropout != 0:
        raise ValueError("Require eval and zero attention dropout")
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("Reference implementation requires FP32")
    if getattr(c, "sliding_window", None) or (getattr(c, "rope_parameters", {}) or {}).get("rope_type", "default") != "default":
        raise ValueError("Sliding windows/scaled RoPE not audited")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Model must be frozen")


def parameter_hash(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def zero_key_scope(model, policy, start, count):
    # k_proj output is zeroed before RoPE; rotation preserves the zero vector.
    # This changes runtime keys, not parameters; cached zero keys stay zero.
    handles = []
    if policy.mode == "zero_key":
        def hook(module, args, output):
            out = output.clone()
            lo = max(policy.secret_start - start, 0)
            hi = min(policy.secret_end - start, count)
            if hi > lo:
                out[:, lo:hi, :] = 0
            return out
        for layer in model.model.layers:
            handles.append(layer.self_attn.k_proj.register_forward_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def forward(model, ids, policy, *, cache=None, start=0, attentions=False):
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("Require nonempty batch-one token IDs, no padding")
    if (cache is None and start != 0) or (cache is not None and cache.get_seq_length() != start):
        raise ValueError("Cache/position mismatch")
    mask = policy.mask(start, ids.shape[1], ids.device)
    positions = torch.arange(start, start + ids.shape[1], device=ids.device)
    with zero_key_scope(model, policy, start, ids.shape[1]):
        return model(input_ids=ids, attention_mask=mask,
                     position_ids=positions.unsqueeze(0), cache_position=positions,
                     past_key_values=cache, use_cache=True,
                     output_attentions=attentions)


class Session:
    """Own one cache and immutable policy; no silent policy switches."""
    def __init__(self, model, ids, policy):
        audit_model(model)
        if ids.shape[1] <= policy.answer_start:
            raise ValueError("Prompt must include answer-region input")
        self.model = model
        self._policy = policy
        self.external_length = ids.shape[1]
        self.ids = ids.clone()
        out = forward(model, self.ids, policy)
        self.cache = out.past_key_values
        self.logits = out.logits[:, -1, :].clone()

    @property
    def policy(self):
        return self._policy

    def append(self, ids):
        out = forward(self.model, ids, self._policy, cache=self.cache, start=self.ids.shape[1])
        self.ids = torch.cat((self.ids, ids), dim=1)
        self.logits = out.logits[:, -1, :].clone()
        return self.logits

    def revoke_secret(self):
        """Discard secret-and-later cache; replay only externally fixed prompt.

        Any generated continuation is discarded, never reclassified as public.
        Secret token positions/IDs remain in the isolated secret region to preserve
        positions. This revokes access, not erasure of secret memory bytes.
        """
        if self._policy.mode == "zero_key":
            raise ValueError("Zero-key experiment requires fresh isolated session")
        p = Policy(self._policy.secret_start, self._policy.secret_end,
                   self._policy.answer_start, "isolate")
        prefix_end = p.secret_start
        self.cache.crop(prefix_end)
        external = self.ids[:, :self.external_length]
        out = forward(self.model, external[:, prefix_end:], p,
                      cache=self.cache, start=prefix_end)
        self.ids = external.clone()
        self._policy = p
        self.logits = out.logits[:, -1, :].clone()
        return self.logits

from transformers import (AutoTokenizer, AutoModelForCausalLM, pipeline, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling,EarlyStoppingCallback, TrainerCallback, EvalPrediction)
from huggingface_hub import hf_hub_download, HfApi
import os,gc
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "2"   # Use A100 GPU
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("GPUs visible:", torch.cuda.device_count())
print("Using device:", torch.cuda.get_device_name(0))
torch.cuda.empty_cache()
gc.collect()


model_repo = "facebook/opt-125m"
# Load tokenizer and model using local files
tokenizer = AutoTokenizer.from_pretrained(model_repo)
model = AutoModelForCausalLM.from_pretrained(model_repo, device_map="auto")
model_topk =  AutoModelForCausalLM.from_pretrained(model_repo, device_map="auto")
model_topk_sparse = AutoModelForCausalLM.from_pretrained(model_repo, device_map="auto")
# Create a text generation pipeline
text_gen = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Test the model with a prompt
prompt = "Explain about text generation?"
inputs = tokenizer(prompt, return_tensors="pt")
result = text_gen(prompt,do_sample=True)
print("Model output:")
print(result[0]['generated_text'])

"""from here copied from topk implementation"""

import copy
import math
import os
import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import get_device_states, set_device_states

import logging
logger = logging.getLogger(__name__)


# --------- helper functions -----------

def max_neg_value(tensor):
    return -torch.finfo(tensor.dtype).max


# following example for saving and setting rng here https://pytorch.org/docs/stable/_modules/torch/utils/checkpoint.html
# credit: @lucidrains
class Deterministic(nn.Module):
    def __init__(self, net):
        '''ensures the second forward pass inside backward pass is identical to original forward pass under stochasticity.
        '''
        super().__init__()
        self.net = net
        self.cpu_state = None
        self.cuda_in_fwd = None
        self.gpu_devices = None
        self.gpu_states = None

    def record_rng(self, *args):
        self.cpu_state = torch.get_rng_state()
        if torch.cuda._initialized:
            self.cuda_in_fwd = True
            self.gpu_devices, self.gpu_states = get_device_states(*args)

    def forward(self, *args, record_rng = False, set_rng = False, **kwargs):
        if record_rng:
            self.record_rng(*args)

        if not set_rng:
            return self.net(*args, **kwargs)

        rng_devices = []
        if self.cuda_in_fwd:
            rng_devices = self.gpu_devices

        with torch.random.fork_rng(devices=rng_devices, enabled=True):
            torch.set_rng_state(self.cpu_state)
            if self.cuda_in_fwd:
                set_device_states(self.gpu_devices, self.gpu_states)
            return self.net(*args, **kwargs)


#---------------------------------------------------------------------------


class _AttentionNoCache(torch.autograd.function.Function):
    @staticmethod
    def forward(ctx, Q, K, V, activation, mask=None, args=None):
        '''Computes (args['activation'](Q.K^T)).V
           -----------
           activation: nn.Softmax(-1), nn.ReLU(), etc. (default nn.ReLU())
           NOTE: for vanilla softmax attention remember to supply activation with scaling by d**-0.25 + softmax.
           mask: bool (default None)
           args is a dict() with following optional keys:
               - topk: (default -1)
        '''
        assert isinstance(activation, Deterministic), 'activation must be wrapped in Deterministic'
        assert mask is None or (mask.dtype == torch.bool and not mask.requires_grad)

        topk = -1
        if args is not None and 'topk' in args and args['topk'] > 0:
            topk = args['topk']
        args.update({'topk':topk})

        dots = Q.matmul(K.transpose(-1, -2))  # [Lq, Lk]
        if mask is not None:
            dots.masked_fill_(mask, max_neg_value(dots))

        top_dots, top_inds = None, None
        if topk > 0:
            mask = None
            top_dots, top_inds = dots.topk(topk, dim=-1, sorted=False)
            attn = dots.zero_().scatter_(-1, top_inds, activation(top_dots, record_rng=activation.training))
            # we're not caching dots so ok to overwrite
        else:
            attn = activation(dots, record_rng=activation.training)  # [Lq, Lk]
        del dots

        out = attn.matmul(V)
        ctx.activation = activation
        ctx.args = args
        ctx.save_for_backward(Q, K, V, mask, top_dots, top_inds)
        return out    # [Lq, d]

    @staticmethod
    def backward(ctx, d_out):
        Q, K, V, mask, top_dots, top_inds = ctx.saved_tensors
        args = ctx.args
        activation, topk = ctx.activation, args['topk']
        matmul_x_t_y = _AttentionNoCache.matmul_x_t_y

        d_attn = d_out.matmul(V.transpose(-2,-1))  # [Lq, Lk] == [Lq, d] x [d, Lk]
        # didn't cache attn so recompute it
        # alternatively we could've cached a sparse (top-k) rep of dots & avoided recomputing it.
        # this doesn't help as the heavy ops are products involving large [Lq, Lk] matrices
        # must explore block-sparse x dense products
        if topk > 0:
            d_top_attn = d_attn.gather(-1, top_inds)
            # recompute d_top_dots later used for d_dots
            with torch.enable_grad():
                top_dots.requires_grad = True
                top_attn = activation(top_dots, set_rng=True)  # [Lq, topk]
            top_attn.backward(d_top_attn)
            d_top_dots = top_dots.grad
            del top_dots, d_top_attn
            top_attn = top_attn.detach()

            # compute attn
            attn = d_attn.zero_().scatter_(-1, top_inds, top_attn)  # [Lq, Lk]
            d_V = matmul_x_t_y(attn, d_out)                         # [Lk, d]  == [Lk, Lq] x [Lq, d]
            del top_attn, d_out
            # compute d_dots
            d_dots = d_attn.scatter_(-1, top_inds, d_top_dots)
            del top_inds, d_top_dots
        else:
            # recompute attn and d_dots
            dots = Q.matmul(K.transpose(-1, -2))                    # [Lq, Lk]
            if mask is not None:
                dots.masked_fill_(mask, max_neg_value(dots))
            with torch.enable_grad():
                dots.requires_grad = True
                attn = activation(dots, set_rng=True)               # [Lq, Lk]
            attn.backward(d_attn)
            d_dots = dots.grad
            del dots, d_attn
            d_V = matmul_x_t_y(attn, d_out)                         # [Lk, d] == [Lk, Lq] x [Lq, d]
            del attn, d_out

        d_Q = d_dots.matmul(K)                                      # [Lq, d] == [Lq, Lk] x [Lk, d]
        d_K = matmul_x_t_y(d_dots, Q)                               # [Lk, d] == [Lk, Lq] x [Lq, d]
        return d_Q, d_K, d_V, None, None, None

    @staticmethod
    def matmul_x_t_y(x, y):
        '''compute x^T.y'''
        a, b, c = x.shape[-1], x.shape[-2], y.shape[-1]
        if b*a <= b*c + c*a:
            return x.transpose(-2,-1).matmul(y)                 # [a, c] = [a, b] x [b, c]
        return y.transpose(-2,-1).matmul(x).transpose(-2,-1)    # [a, c] = ([c, b] x [b, a])^T


class AttentionNoCache(nn.Module):
    def __init__(self, activation):
        '''activation: nn.Softmax(-1), nn.ReLU(), etc.
           NOTE: for vanilla softmax attention remember to supply activation with scaling by d**-0.5 + softmax.
           If topk will be used later dont use dropout
        '''
        super().__init__()
        self.activation = Deterministic(activation)

    def forward(self, Q, K, V, mask=None, causal_masking=False, args=None):
        '''Computes self.activation(Q.K^T).V
           -----------
           Q, K, V: [...,Lq,d], [...,Lk,d], [...,Lk,d]
           mask: bool - must be broadcastable. True's are masked (default None)
           causal_masking: will apply causal masking (mask should be None)
           args is a dict() with following optional keys:
               - Q_chunk_size: queries are chunked and looped over to limit max mem usage (default Lq)
               - topk: (default -1)
        '''
        assert not causal_masking or mask is None, 'mask should not be provided with causal masking'
        Q_chunks, Lq = 1, Q.shape[-2]
        if args is not None and 'Q_chunk_size' in args:
            Q_chunk_size = args['Q_chunk_size'] if args['Q_chunk_size'] > 0 else Lq
            Q_chunks = max(1, Lq // Q_chunk_size)

        out = Q.new_zeros(Q.shape[:-1] + (V.shape[-1],))
        for chunk_ids in torch.arange(Lq, device=Q.device).chunk(Q_chunks):
            chunk_mask = None
            if mask is not None:
                # we cant realize a large Lq x Lk mask so we must realize it after chunking
                assert mask.shape[-2] in [1, Lq]
                chunk_mask = mask if mask.shape[-2] == 1 else mask[...,chunk_ids,:]
            elif causal_masking:
                assert Q.shape[-2] == K.shape[-2]
                chunk_mask = torch.triu(torch.ones(len(chunk_ids), K.shape[-2], device=Q.device, dtype=torch.bool),
                                        diagonal=1+chunk_ids[0])  # [Cq, Lk]
            out[...,chunk_ids,:] = _AttentionNoCache.apply(Q[...,chunk_ids,:], K, V, self.activation, chunk_mask, args)  # [Cq, d]
        return out  # [Lq,d]


class _AttentionNoCacheSparse(torch.autograd.function.Function):
    @staticmethod
    def get_sparse_coo(top_vals, top_inds, dense_size, indices=None):
        # works for all ndim
        if indices is None:
            indices = torch.cartesian_prod(*(torch.arange(j, device=top_inds.device) for j in top_inds.shape)).t()
            indices[-1] = top_inds.view(-1)
        return torch.sparse_coo_tensor(indices, top_vals.view(-1), size=dense_size), indices

    @staticmethod
    def forward(ctx, Q, K, V, activation, mask=None, args=None):
        '''Computes (args['activation'](Q.K^T)).V
           -----------
           activation: nn.ReLU(), etc
           args is a dict() with following keys:
               - topk: must be > 0
           NOTE: 1) pytorch 1.8 supports sparse x dense only for ndim <= 3
                 2) Dropout not recommended with topk
        '''
        assert isinstance(activation, Deterministic), 'activation must be wrapped in Deterministic'

        assert args is not None and 'topk' in args and 0 < args['topk'] <= K.shape[-2], 'this method requires 0 < topk << K.shape[-2]'
        topk = args['topk']
        get_sparse_coo = _AttentionNoCacheSparse.get_sparse_coo
        matmul = torch.matmul if Q.ndim != 3 else torch.bmm  # pytorch 1.8 supports sparse x dense only for ndim <= 3

        dots = Q.matmul(K.transpose(-1, -2))  # [Lq, Lk]
        if mask is not None:
            dots.masked_fill_(mask, max_neg_value(dots))
            mask = None

        top_dots, top_inds = dots.topk(topk, dim=-1, sorted=False)  # [Lq, topk]
        del dots

        attn, _ = get_sparse_coo(activation(top_dots, record_rng=activation.training),
                                    top_inds, Q.shape[:-1] + (K.shape[-2],))
        out = matmul(attn, V)  # [Lq, d] == [Lq, Lk] x [Lk, d]

        ctx.activation = activation
        ctx.args = args
        ctx.matmul = matmul
        ctx.save_for_backward(Q, K, V, top_dots, top_inds)
        return out    # [Lq, d]

    @staticmethod
    def backward(ctx, d_out):
        Q, K, V, top_dots, top_inds = ctx.saved_tensors
        args = ctx.args
        activation, topk, matmul = ctx.activation, args['topk'], ctx.matmul
        get_sparse_coo = _AttentionNoCacheSparse.get_sparse_coo
        assert topk > 0

        # these can be fused in block-sparse
        d_top_attn = d_out.matmul(V.transpose(-2,-1)).gather(-1, top_inds)  # [Lq, topk] <-- [Lq, Lk] == [Lq, d] x [d, Lk]

        # recompute d_top_dots later used for d_dots
        with torch.enable_grad():
            top_dots.requires_grad = True
            top_attn = activation(top_dots, set_rng=True)  # [Lq, topk]
        top_attn.backward(d_top_attn)
        d_top_dots = top_dots.grad
        del top_dots, d_top_attn
        top_attn = top_attn.detach()                       # [Lq, topk]

        # compute attn
        attn, indices = get_sparse_coo(top_attn, top_inds, Q.shape[:-1] + (K.shape[-2],))  # [Lq, Lk]
        del top_attn, top_inds
        d_V = matmul(attn.transpose(-1,-2), d_out)        # [Lk, d]  == [Lk, Lq] x [Lq, d]
        del d_out, attn
        # compute d_dots
        d_dots, _ = get_sparse_coo(d_top_dots, None, Q.shape[:-1] + (K.shape[-2],), indices=indices)  # [Lq, Lk]
        del d_top_dots, indices

        d_Q = matmul(d_dots, K)                            # [Lq, d] == [Lq, Lk] x [Lk, d]
        d_K = matmul(d_dots.transpose_(-1,-2), Q)          # [Lk, d]  == [Lk, Lq] x [Lq, d]

        return d_Q, d_K, d_V, None, None, None



class AttentionNoCacheSparse(nn.Module):
    def __init__(self, activation):
        '''activation: nn.Softmax(-1), nn.ReLU(), etc.
           NOTE: for vanilla softmax attention remember to supply activation with scaling by d**-0.5 + softmax.
           If topk will be used later , dropout not recommended.
           Uses torch.sparse to leverage sparsity.
        '''
        super().__init__()
        self.activation = Deterministic(activation)

    def forward(self, Q, K, V, mask=None, causal_masking=False, args=None):
        '''Computes self.activation(Q.K^T).V
           -----------
           Q, K, V: [...,Lq,d], [...,Lk,d], [...,Lk,d]
           mask: bool - must be broadcastable. True's are masked (default None)
           causal_masking: will apply causal masking (mask should be None)
           args is a dict() with following optional keys:
               - Q_chunk_size: queries are chunked and looped over to limit max mem usage (default Lq)
               - topk: must be > 0
           for FF layers please reshape to 2d beforehand
           for multi-head attention you must reshape to 3d beforehand - similarly mask
        '''
        assert not causal_masking or mask is None, 'mask should not be provided with causal masking'
        Q_chunks, Lq = 1, Q.shape[-2]
        if args is not None and 'Q_chunk_size' in args:
            Q_chunk_size = args['Q_chunk_size'] if args['Q_chunk_size'] > 0 else Lq
            Q_chunks = max(1, Lq // Q_chunk_size)

        assert 0 < args['topk'] <= K.shape[-2]
        assert Q.ndim == K.ndim == V.ndim <= 3, 'forced by torch sparse requirements - please reshape to 3d beforehand'

        out = Q.new_zeros(Q.shape[:-1] + (V.shape[-1],))
        for chunk_ids in torch.arange(Lq, device=Q.device).chunk(Q_chunks):
            chunk_mask = None
            if mask is not None:
                # we cant realize a large Lq x Lk mask so we must realize it after chunking
                assert mask.shape[-2] in [1, Lq]
                chunk_mask = mask if mask.shape[-2] == 1 else mask[...,chunk_ids,:]
            elif causal_masking:
                assert Q.shape[-2] == K.shape[-2]
                chunk_mask = torch.triu(torch.ones(len(chunk_ids), K.shape[-2], device=Q.device, dtype=torch.bool),
                                        diagonal=1+chunk_ids[0])  # [Cq, Lk]
            out[...,chunk_ids,:] = _AttentionNoCacheSparse.apply(Q[...,chunk_ids,:], K, V, self.activation, chunk_mask, args)  # [Cq, d]
        return out  # [Lq,d]




# class Matmul(torch.autograd.function.Function):
#     @staticmethod
#     def forward(ctx, A, B):
#         '''Computes A.matmul(B) with a simple optimization for large outputs.'''
#         ctx.save_for_backward(A, B)
#         C = A.matmul(B)
#         return C

#     @staticmethod
#     def backward(ctx, d_C):
#         A, B = ctx.saved_tensors
#         d_A = Matmul.matmul_x_y_t(d_C, B)  # [a,b] = [a,c]x[c,b]
#         d_B = Matmul.matmul_x_t_y(A, d_C)
#         return d_A, d_B

#     @staticmethod
#     def matmul_x_t_y(x, y):
#         '''compute x^T.y'''
#         a, b, c = x.shape[-1], x.shape[-2], y.shape[-1]
#         if b*a <= b*c + c*a:
#             return x.transpose(-2,-1).matmul(y)                 # [a, c] = [a, b] x [b, c]
#         return y.transpose(-2,-1).matmul(x).transpose(-2,-1)    # [a, c] = ([c, b] x [b, a])^T

#     @staticmethod
#     def matmul_x_y_t(x, y):
#         '''compute x.y^T'''
#         a, b, c = x.shape[-2], x.shape[-1], y.shape[-2]
#         if c*b <= a*b + c*a:
#             return x.matmul(y.transpose(-2,-1))                 # [a, c] = [a, b] x [b, c]
#         return y.matmul(x.transpose(-2,-1)).transpose(-2,-1)    # [a, c] = ([c, b] x [b, a])^T

#till here copied from topk implementation


"""
Patch OPT-125M to use nocache top-k attention and run chunked inference.

Usage:
- Ensure you've already downloaded the model files (your snippet does that).
- Make sure the nocache_attention package (from ag1988/top_k_attention) is available:
    - either `pip install git+https://github.com/ag1988/top_k_attention.git@1f0e7366...`
    - or place the `nocache_attention/` folder next to this script and ensure PYTHONPATH includes its parent.
- Call this script from the same process where you load the model, or import the functions below.

What it does:
- Provides replace_opt_attention(model, ...) to monkey-patch OPTAttention modules.
- Provides run_long_input_in_chunks(...) to run a long input by splitting into chunks (no KV caching).
- Preserves RoPE using HF helper when available.
"""

import types
from typing import Optional, List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


try:
    from transformers.models.opt.modeling_opt import apply_rotary_pos_emb
except Exception:
    apply_rotary_pos_emb = None


def _to_multihead(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, t, embed = x.shape
    head_dim = embed // num_heads
    return x.view(b, t, num_heads, head_dim).permute(0, 2, 1, 3).contiguous()


def _from_multihead(x: torch.Tensor) -> torch.Tensor:
    b, nh, t, hd = x.shape
    return x.permute(0, 2, 1, 3).contiguous().view(b, t, nh * hd)


#  make_opt_nocache_forward
def make_opt_nocache_forward(attn_module, use_sparse: bool = False,
                             default_topk: Optional[int] = 64, default_Q_chunk_size: Optional[int] = 2048):
    """
    Corrected wrapper: call AttentionNoCacheSparse only on 3D inputs (collapsed batch*heads),
    and call AttentionNoCache on 4D multi-head tensors.
    """
    def forward(self, hidden_states, attention_mask=None, output_attentions=False, **kwargs):
        b, t, embed_dim = hidden_states.shape
        num_heads = getattr(self, "num_heads", getattr(self, "heads", None))
        if num_heads is None:
            raise RuntimeError("Cannot determine num_heads from OPT attention module")
        head_dim = embed_dim // num_heads

        # q/k/v projections
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Apply RoPE if available
        if apply_rotary_pos_emb is not None:
            qh = _to_multihead(q, num_heads)
            kh = _to_multihead(k, num_heads)
            try:
                if hasattr(self, "rotary_emb") and hasattr(self.rotary_emb, "cos"):
                    cos = getattr(self.rotary_emb, "cos"); sin = getattr(self.rotary_emb, "sin")
                    qh, kh = apply_rotary_pos_emb(qh, kh, cos, sin)
                else:
                    qh, kh = apply_rotary_pos_emb(qh, kh)
            except Exception:
                qh = _to_multihead(q, num_heads)
                kh = _to_multihead(k, num_heads)
        else:
            qh = _to_multihead(q, num_heads)
            kh = _to_multihead(k, num_heads)

        vh = _to_multihead(v, num_heads)

        # Build safe nocache args (only include int values)
        nocache_args = {}
        q_chunk = kwargs.get("Q_chunk_size", None)
        if q_chunk is None:
            q_chunk = default_Q_chunk_size
        if q_chunk is not None:
            try:
                q_chunk_i = int(q_chunk)
                if q_chunk_i > 0:
                    nocache_args["Q_chunk_size"] = q_chunk_i
            except Exception:
                pass

        topk_value = kwargs.get("topk", None) if "topk" in kwargs else default_topk
        causal = kwargs.get("causal", True)

        # current key length
        Lk = kh.shape[-2]

        # resolve and clamp topk if provided
        resolved_topk = None
        if topk_value is not None:
            try:
                resolved_topk = int(topk_value)
            except Exception:
                resolved_topk = None
        if resolved_topk is not None:
            resolved_topk = max(1, min(resolved_topk, int(Lk)))

        # Decide per-call whether to use sparse implementation:
        use_sparse_this_call = bool(use_sparse and (resolved_topk is not None) and (resolved_topk < Lk))

        if use_sparse_this_call:
            # Sparse path requires 3D tensors: collapse (b, nh, t, hd) -> (b*nh, t, hd)
            nocache_args["topk"] = resolved_topk
            b_nh = b * num_heads
            q3 = qh.reshape(b_nh, -1, head_dim)
            k3 = kh.reshape(b_nh, -1, head_dim)
            v3 = vh.reshape(b_nh, -1, head_dim)
            # Call sparse attention on 3D tensors
            nocache_sparse = AttentionNoCacheSparse(torch.nn.Softmax(-1))
            attn_out_3 = nocache_sparse(q3, k3, v3, mask=None, causal_masking=causal, args=nocache_args)
            # reshape back to (b, nh, t, hd)
            attn_out = attn_out_3.view(b, num_heads, -1, head_dim)
        else:
            # Dense path accepts 4D multi-head tensors (b, nh, t, hd)
            if (resolved_topk is not None) and (resolved_topk < Lk):
                nocache_args["topk"] = resolved_topk
            nocache_dense = AttentionNoCache(torch.nn.Softmax(-1))
            attn_out = nocache_dense(qh, kh, vh, mask=None, causal_masking=causal, args=nocache_args)

        out = _from_multihead(attn_out)  # (b, t, embed_dim)
        out = self.out_proj(out)

        # Return (output, attn_weights) for HF compatibility; attn_weights unavailable => None
        return (out, None)

    return forward

def replace_opt_attention(model: torch.nn.Module, use_sparse: bool = False, default_topk: Optional[int] = 64, default_Q_chunk_size: Optional[int] = 2048) -> int:
    replaced = 0
    for name, module in model.named_modules():
        if module.__class__.__name__ == "OPTAttention":
            wrapper = make_opt_nocache_forward(module, use_sparse=use_sparse, default_topk=default_topk, default_Q_chunk_size=default_Q_chunk_size)
            module.forward = types.MethodType(wrapper, module)
            replaced += 1
    return replaced


def chunk_input_ids(input_ids: torch.Tensor, max_chunk_tokens: int, stride: int = 0) -> List[Tuple[torch.Tensor,int,int]]:
    """
    Split input_ids into chunks (non-overlapping if stride==0).
    Returns list of (chunk_ids, start, end)
    """
    seq_len = input_ids.size(1)
    chunks = []
    start = 0
    while start < seq_len:
        end = min(start + max_chunk_tokens, seq_len)
        chunks.append((input_ids[:, start:end], start, end))
        if end == seq_len:
            break
        start = start + stride if stride > 0 else end
    return chunks


def run_long_input_in_chunks(model,
                             tokenizer,
                             prompt: str,
                             device: str = "cuda",
                             max_chunk_tokens: int = 512,
                             stride: int = 0,
                             topk: Optional[int] = None,
                             Q_chunk_size: Optional[int] = None) -> torch.Tensor:
    """
    Tokenize prompt and run in chunks (no KV caching). Returns concatenated logits tensor (cpu).
    Use model = AutoModelForCausalLM.from_pretrained(...).eval()
    Example:
      logits = run_long_input_in_chunks(model, tokenizer, long_text, device='cuda', max_chunk_tokens=512, topk=64, Q_chunk_size=64)
    """
    device = torch.device(device)
    model.to(device).eval()

    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"]
    chunks = chunk_input_ids(input_ids, max_chunk_tokens=max_chunk_tokens, stride=stride)

    logits_pieces = []
    for chunk_ids, s, e in chunks:
        chunk_ids = chunk_ids.to(device)
        attention_mask = torch.ones_like(chunk_ids).to(device)
        with torch.no_grad():
            outputs = model(input_ids=chunk_ids, attention_mask=attention_mask, return_dict=True,
                            topk=topk, Q_chunk_size=Q_chunk_size, causal=True)
            logits_pieces.append(outputs.logits.detach().cpu())
    return torch.cat(logits_pieces, dim=1)


# Example usage: integrate with your downloading snippet
if __name__ == "__main__":

    # Patch the attention modules
    n = replace_opt_attention(model_topk, use_sparse=False)
    print(f"Replaced {n} OPTAttention modules with nocache wrappers")

    # Run a demonstration long prompt
    long_prompt = "In a far away land, the story began." * 200
    logits = run_long_input_in_chunks(model_topk, tokenizer, long_prompt,
                                      device="cuda" if torch.cuda.is_available() else "cpu",
                                      max_chunk_tokens=512, stride=0, topk=64, Q_chunk_size=64)
    print("Combined logits shape:", logits.shape)

text_gen = pipeline("text-generation", model=model_topk, tokenizer=tokenizer)

# Test the model with a prompt
prompt = "Explain about text generation?"
inputs = tokenizer(prompt, return_tensors="pt")
result = text_gen(prompt,do_sample=True)
print("Model output:")
print(result[0]['generated_text'])
# after model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
# and tokenizer = AutoTokenizer.from_pretrained(...)
# Patch with defaults topk=64 and Q_chunk_size=2048 (sparse or dense)
n = replace_opt_attention(model_topk_sparse, use_sparse=True)
print("Replaced", n, "OPTAttention modules")
# Run a demonstration long prompt
long_prompt = "In a far away land, the story began." * 200
logits = run_long_input_in_chunks(model_topk_sparse, tokenizer, long_prompt,
                                      device="cuda" if torch.cuda.is_available() else "cpu",
                                      max_chunk_tokens=512, stride=0, topk=64, Q_chunk_size=64)
print("Combined logits shape:", logits.shape)

text_gen = pipeline("text-generation", model=model_topk_sparse, tokenizer=tokenizer)

# Test the model with a prompt
prompt = "Explain about text generation?"
inputs = tokenizer(prompt, return_tensors="pt")
result = text_gen(prompt,do_sample=True)
print("Model output:")
print(result[0]['generated_text'])

from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling, AutoTokenizer
from datasets import load_dataset

# Define tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_repo)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load full Parquet dataset (no filtering)
dataset = load_dataset("parquet", data_files="merged_shuffled_subset.parquet")
print("Full raw dataset size:", len(dataset["train"]))

# Inspect first sample
print("First sample from raw dataset:")
print(dataset["train"][0])

# Split full dataset into train/test (90/10, no data loss)
split_dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)
print("Train split size:", len(split_dataset["train"]))
print("Test split size:", len(split_dataset["test"]))

# Show first sample from train split
print("\nFirst sample from train split:")
print(split_dataset["train"][0])

# Tokenization: Handles invalids/empties without removal
def tokenize_function(examples):
    texts = [str(text) if text is not None else "" for text in examples["text"]]
    model_inputs = tokenizer(
        texts,
        truncation=True,
        padding=False,  # Let collator handle padding dynamically
        max_length=128,
        return_tensors=None
    )
    # Don't set labels here
    return model_inputs


# Tokenize both splits (preserves full sizes)
tokenized = split_dataset.map(
    tokenize_function,
    batched=True,
    batch_size=1000,
    remove_columns=split_dataset["train"].column_names,
    desc="Tokenizing splits"
)
print("Tokenized train size:", len(tokenized["train"]))
print("Tokenized test size:", len(tokenized["test"]))

# Show first tokenized sample
print("\nFirst tokenized sample (keys only):")
print(list(tokenized["train"][0].keys()))
print("Sample input_ids:", tokenized["train"][0]["input_ids"][:10])

training_args = TrainingArguments(
    output_dir="./pruned-finetuned",
    per_device_train_batch_size=8,
    learning_rate=5e-5,
    num_train_epochs=1,
    logging_dir="./logs",
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=200,  # Evaluate on test split every 200 steps
    save_steps=500,
    report_to="none",
    logging_first_step=True,
    disable_tqdm=False
)

collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

trainer = Trainer(
    model=model_topk,  # Your compressed model
    args=training_args,
    train_dataset=tokenized["train"],  # Full 90% ~36k
    eval_dataset=tokenized["test"],    # Full 10% ~4k
    data_collator=collator,
)

print("Starting training on train split of size:", len(tokenized["train"]))
print("Evaluating on test split of size:", len(tokenized["test"]))
torch.cuda.empty_cache()
gc.collect()
trainer.train()

# Save
save_dir = "./finetuned_topk"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Model saved to {save_dir}")


trainer = Trainer(
    model=model_topk_sparse,  # Your compressed model
    args=training_args,
    train_dataset=tokenized["train"],  # Full 90% ~36k
    eval_dataset=tokenized["test"],    # Full 10% ~4k
    data_collator=collator,
)

print("Starting training on train split of size:", len(tokenized["train"]))
print("Evaluating on test split of size:", len(tokenized["test"]))
trainer.train()

# Save
save_dir = "./finetuned_topk_sparse"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Model saved to {save_dir}")

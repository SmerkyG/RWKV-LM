########################################################################################################
# The RWKV Language Model - https://github.com/BlinkDL/RWKV-LM
########################################################################################################

import os, math, gc
import torch
import torch.nn as nn
from torch.nn import functional as F

def __nop(ob):
    return ob


MyModule = nn.Module
MyFunction = __nop
if os.environ["RWKV_JIT_ON"] == "1":
    MyModule = torch.jit.ScriptModule
    MyFunction = torch.jit.script_method


########################################################################################################
# CUDA Kernel
########################################################################################################

from src.models.rwkv_kernels import RUN_CUDA_RWKV7g

########################################################################################################

def rms_norm(x, eps:float = 1e-8):
    #return x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    rms_norm = (x.size(-1) ** -0.5) * x.norm(2, dim=-1, keepdim=True)
    return x / (rms_norm + eps)

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim:int=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

# def generate_rotary_embedding(max_seqlen:int, dim:int, theta:float = 10000.0, scale:float = 1):
#     angular_velocity = theta ** -(torch.arange(0, dim, 2, dtype=torch.float) / dim) / scale # frequencies from 1.0 ... 1/theta
#     angles = torch.outer(torch.arange(max_seqlen), angular_velocity)
#     return torch.polar(torch.ones_like(angles), angles)

# def generate_rotary_embedding(max_seqlen:int, dim:int, theta:float = 10000.0, scale:float = 1):
#     #inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float).to(device) / dim))

#     angular_velocity = theta ** -(torch.arange(0, dim, 2, dtype=torch.float) / dim) / scale # frequencies from 1.0 ... 1/theta
#     angles = torch.outer(torch.arange(max_seqlen), angular_velocity)
#     # Different from paper, but it uses a different permutation in order to obtain the same calculation
#     emb = torch.cat((angles, angles), dim=-1)
#     return torch.stack([emb.cos(), emb.sin()], dim=0)
#     #return torch.polar(torch.ones_like(angles), angles)

def rope_init_fn(args, device):
    #return generate_rotary_embedding(args.max_position_embeddings, args.head_size, args.rope_base)
    theta = args.rope_base
    dim = args.head_size
    inv_freq = theta ** -(torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim) #/ scale # frequencies from 1.0 ... 1/theta
    attn_scaling = 1.0
    return inv_freq, attn_scaling

class Qwen3RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = rope_init_fn #ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    #@dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

class GoldAttention(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id
        self.n_layer = args.n_layer

        self.k_head_size = self.v_head_size = self.head_size = args.head_size
        self.n_kv_head = self.n_head = args.dim_att // self.head_size
        assert args.dim_att % self.n_head == 0

        with torch.no_grad():
            ratio_0_to_1 = layer_id / (args.n_layer - 1)  # 0 to 1
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)  # 1 to ~0
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd

            self.time_maa_x = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_q = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * ratio_1_to_almost0))

            self.time_maa_v_cache = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_v = nn.Parameter(1.0 - (torch.pow(ddd, ratio_1_to_almost0) + 0.3 * ratio_0_to_1))
            D_MIX_LORA = max(1, args.n_embd // 768) * 32
            self.time_maa_q_w1 = nn.Parameter(torch.zeros(args.n_embd, D_MIX_LORA))
            self.time_maa_q_w2 = nn.Parameter(torch.empty(D_MIX_LORA, args.n_embd).uniform_(-0.01, 0.01))
            self.time_maa_kv_w1 = nn.Parameter(torch.zeros(args.n_embd, D_MIX_LORA*2))
            self.time_maa_kv_w2 = nn.Parameter(torch.empty(2, D_MIX_LORA, args.n_embd).uniform_(-0.01, 0.01))

            D_VALUE_LORA = max(args.n_embd // 16, 64)
            self.time_key_w1 = nn.Parameter(torch.zeros(args.n_embd, D_VALUE_LORA))
            self.time_key_w2 = nn.Parameter(torch.zeros(D_VALUE_LORA, args.dim_att).uniform_(-0.01, 0.01))
            self.time_value_w1 = nn.Parameter(torch.zeros(args.n_embd, D_VALUE_LORA))
            self.time_value_w2 = nn.Parameter(torch.zeros(D_VALUE_LORA, args.dim_att).uniform_(-0.01, 0.01))

            D_MISS = max(32, int(round(  (10*(args.n_embd**0.5))  /32)*32)) # suggestion
            self.miss = nn.Parameter(torch.zeros(D_MISS, args.n_embd * 4))
            self.miss_k = nn.Parameter(torch.zeros(args.n_embd // 8, args.n_embd))
            self.miss_v = nn.Parameter(torch.zeros(args.n_embd // 8, args.n_embd))

        self.query = nn.Linear(args.n_embd, args.dim_att, bias=False)
        self.output = nn.Linear(args.dim_att, args.n_embd, bias=False)
        self.ln_q = nn.LayerNorm(args.dim_att)
        self.ln_k = nn.LayerNorm(args.dim_att)
        self.ln_v = nn.LayerNorm(args.dim_att)
        self.ln_x = nn.LayerNorm(args.dim_att)

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

    def forward(self, x, xo, k_cache, position_embeddings:tuple[torch.Tensor, torch.Tensor]):
        B, T, C = x.size()
        H = self.n_head
        K = C // H
        V = C // H

        #shift_state = x[:, -1].clone()
        #dxprev = torch.concat((last_state.shift_state.unsqueeze(1), x[:, :-1]), dim=1) - x
        dxprev = self.time_shift(x) - x

        #xxx = x + dxprev * self.time_maa_x
        #mq = torch.tanh(xxx @ self.time_maa_q_w1) @ self.time_maa_q_w2
       
        #xo = rms_norm(xo)
        
        #dxo_prev = self.time_shift(xo) - xo
        #shifted_xo = xo + dxo_prev * self.time_maa_v_cache
        #xxx = torch.tanh(shifted_xo @ self.time_maa_kv_w1).view(B*xo.size(1), self.time_maa_kv_w2.size(0), -1).transpose(0, 1)
        #xxx = torch.bmm(xxx, self.time_maa_kv_w2).view(self.time_maa_kv_w2.size(0), B, xo.size(1), C)
        #mk, mv = xxx.unbind(dim=0)

        mq, mk, mv, g = (xo[:,:,:self.miss.shape[0]] @ self.miss).split(C, dim=-1)
        # g = 1 + g

        k = k_cache
        v = rms_norm(xo)

        dkprev = self.time_shift(k) - k
        dvprev = self.time_shift(v) - v
        k = k + dkprev * (self.time_maa_k + mk)
        v = v + dvprev * (self.time_maa_v + mv)
        # k = k + dkprev * self.time_maa_k
        # v = v + dvprev * self.time_maa_v
        xq = x + dxprev * (self.time_maa_q + mq)

        #k = k + torch.tanh(k @ self.time_key_w1) @ self.time_key_w2
        #v = v + torch.tanh(v @ self.time_value_w1) @ self.time_value_w2     

        k_delta = k.view(B,T,self.miss_k.shape[0],C//self.miss_k.shape[0]).sum(dim=-1) @ self.miss_k
        #k_delta = k.view(B,T,C)[...,:self.miss_k.shape[0]] @ self.miss_k
        k = k + k_delta
        
        v_delta = v.view(B,T,self.miss_v.shape[0],C//self.miss_v.shape[0]).sum(dim=-1) @ self.miss_v
        #v_delta = v.view(B,T,C)[...,:self.miss_v.shape[0]] @ self.miss_v
        v = v + v_delta

        # dkprev = self.time_shift(k) - k
        # dvprev = self.time_shift(v) - v
        # k = k + dkprev * (self.time_maa_k + mk)
        # v = v + dvprev * (self.time_maa_v + mv)

        # if self.layer_id > 0:
        #     dxo_prev = self.time_shift(xo) - xo
        #     shifted_xo = xo + dxo_prev * self.time_maa_v_cache # x_v
        #     v = v + (self.value(shifted_xo) - v) * torch.sigmoid(self.v0 + v_delta)

        q = self.query(xq)
        
        q = self.ln_q(q)
        k = self.ln_k(k)
        v = self.ln_v(v)

        q = q.view(B,-1,H,K).transpose(1,2)
        k = k.view(B,-1,H,K).transpose(1,2)
        v = v.view(B,-1,H,V).transpose(1,2)

        # cos, sin = position_embeddings
        # q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # causality MUST be enforced for longer runs because even though we won't use the results at t-1 the next chanmix WILL for its tokenshift!
        # this is also why we must allow through the last MANY time-steps if we have that many, so chanmix receives both of these and can lerp between those results!
        # the results can tokenshift their way forward up to one full timestep each layer via chanmix, so we really have to keep up to all N goldfinch layers around

        y = nn.functional.scaled_dot_product_attention(q,k,v,is_causal=q.size(-2)>1)

        y = y.transpose(1,2).reshape(B,-1,C)
       
        y = self.ln_x(y)
        #y = F.layer_norm(y.float(), self.ln_x.normalized_shape, self.ln_x.weight.float(), self.ln_x.bias.float()).to(y.dtype)

        y = self.output(y)
        #y = self.output(y * g)

        out = x + y

        return out
    

class YocoAttention(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id
        self.n_layer = args.n_layer

        self.k_head_size = self.v_head_size = self.head_size = args.head_size
        self.n_kv_head = self.n_head = args.dim_att // self.head_size
        assert args.dim_att % self.n_head == 0

        with torch.no_grad():
            ratio_0_to_1 = layer_id / (args.n_layer - 1)  # 0 to 1
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)  # 1 to ~0
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd

            self.time_maa_x = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_q = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * ratio_1_to_almost0))

            self.time_maa_v_cache = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
            self.time_maa_v = nn.Parameter(1.0 - (torch.pow(ddd, ratio_1_to_almost0) + 0.3 * ratio_0_to_1))
            D_MIX_LORA = max(1, args.n_embd // 768) * 32
            self.time_maa_q_w1 = nn.Parameter(torch.zeros(args.n_embd, D_MIX_LORA))
            self.time_maa_q_w2 = nn.Parameter(torch.empty(D_MIX_LORA, args.n_embd).uniform_(-0.01, 0.01))
            self.time_maa_kv_w1 = nn.Parameter(torch.zeros(args.n_embd, D_MIX_LORA*2))
            self.time_maa_kv_w2 = nn.Parameter(torch.empty(2, D_MIX_LORA, args.n_embd).uniform_(-0.01, 0.01))

            D_VALUE_LORA = max(args.n_embd // 16, 64)
            self.time_key_w1 = nn.Parameter(torch.zeros(args.n_embd, D_VALUE_LORA))
            self.time_key_w2 = nn.Parameter(torch.zeros(D_VALUE_LORA, args.dim_att).uniform_(-0.01, 0.01))
            self.time_value_w1 = nn.Parameter(torch.zeros(args.n_embd, D_VALUE_LORA))
            self.time_value_w2 = nn.Parameter(torch.zeros(D_VALUE_LORA, args.dim_att).uniform_(-0.01, 0.01))

            D_MISS = max(32, int(round(  (10*(args.n_embd**0.5))  /32)*32)) # suggestion
            self.miss = nn.Parameter(torch.zeros(D_MISS, args.n_embd * 4))
            self.miss_k = nn.Parameter(torch.zeros(args.n_embd // 8, args.n_embd))
            self.miss_v = nn.Parameter(torch.zeros(args.n_embd // 8, args.n_embd))

        self.query = nn.Linear(args.n_embd, args.dim_att, bias=False)
        self.key = nn.Linear(args.n_embd, args.dim_att, bias=False)
        self.value = nn.Linear(args.n_embd, args.dim_att, bias=False)
        self.output = nn.Linear(args.dim_att, args.n_embd, bias=False)
        self.ln_q = nn.LayerNorm(args.dim_att)
        self.ln_k = nn.LayerNorm(args.dim_att)
        self.ln_v = nn.LayerNorm(args.dim_att)
        self.ln_x = nn.LayerNorm(args.dim_att)

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

    def forward(self, x, xo, k_cache, position_embeddings:tuple[torch.Tensor, torch.Tensor]):
        B, T, C = x.size()
        H = self.n_head
        K = C // H
        V = C // H

        #shift_state = x[:, -1].clone()
        #dxprev = torch.concat((last_state.shift_state.unsqueeze(1), x[:, :-1]), dim=1) - x
        dxprev = self.time_shift(x) - x

        xxx = x + dxprev * self.time_maa_x
        mq = torch.tanh(xxx @ self.time_maa_q_w1) @ self.time_maa_q_w2
       
        #xo = rms_norm(xo)
        
        mq_, mk, mv, g = (xo[:,:,:self.miss.shape[0]] @ self.miss).split(C, dim=-1)
        # g = 1 + g

        xk = k_cache
        dxk = self.time_shift(xk) - xk
        xk = xk + dxk * (self.time_maa_k + mk)

        xv = xo #rms_norm(xo)
        dxv = self.time_shift(xv) - xv
        xv = xv + dxv * (self.time_maa_v + mv)

        xq = x + dxprev * (self.time_maa_q + mq)

        k = self.key(xk)
        v = self.value(xv)
        q = self.query(xq)
        
        q = self.ln_q(q)
        k = self.ln_k(k)
        v = self.ln_v(v)

        q = q.view(B,-1,H,K).transpose(1,2)
        k = k.view(B,-1,H,K).transpose(1,2)
        v = v.view(B,-1,H,V).transpose(1,2)

        # cos, sin = position_embeddings
        # q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # causality MUST be enforced for longer runs because even though we won't use the results at t-1 the next chanmix WILL for its tokenshift!
        # this is also why we must allow through the last MANY time-steps if we have that many, so chanmix receives both of these and can lerp between those results!
        # the results can tokenshift their way forward up to one full timestep each layer via chanmix, so we really have to keep up to all N goldfinch layers around

        y = nn.functional.scaled_dot_product_attention(q,k,v,is_causal=q.size(-2)>1)

        y = y.transpose(1,2).reshape(B,-1,C)
       
        y = self.ln_x(y)
        #y = F.layer_norm(y.float(), self.ln_x.normalized_shape, self.ln_x.weight.float(), self.ln_x.bias.float()).to(y.dtype)

        y = self.output(y)
        #y = self.output(y * g)

        return y
        
# class GoldAttention(MyModule):
#     def __init__(self, args, layer_id):
#         super().__init__()
#         self.args = args
#         self.layer_id = layer_id

#         self.head_size = args.head_size
#         self.n_head = args.dim_att // self.head_size
#         assert args.dim_att % self.n_head == 0
#         H = self.n_head
#         N = self.head_size
#         C = args.n_embd

#         with torch.no_grad():
#             ratio_0_to_1 = layer_id / (args.n_layer - 1)  # 0 to 1
#             ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)  # 1 to ~0
#             ddd = torch.ones(1, 1, C)
#             for i in range(C):
#                 ddd[0, 0, i] = i / C

#             self.x_q = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
#             self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
#             self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))

#             www = torch.zeros(C)
#             zigzag = torch.zeros(C)
#             linear = torch.zeros(C)
#             for n in range(C):
#                 linear[n] = n / (C-1) - 0.5
#                 zigzag[n] = ((n % N) - ((N-1) / 2)) / ((N-1) / 2)
#                 zigzag[n] = zigzag[n] * abs(zigzag[n])
#                 www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

#             def ortho_init(x, scale):
#                 with torch.no_grad():
#                     shape = x.shape
#                     if len(shape) == 2:
#                         gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
#                         nn.init.orthogonal_(x, gain=gain * scale)
#                     elif len(shape) == 3:
#                         gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1
#                         for i in range(shape[0]):
#                             nn.init.orthogonal_(x[i], gain=gain * scale)
#                     else:
#                         assert False
#                     return x

#             D_MV_LORA = max(32, int(round(  (1.7*(C**0.5))  /32)*32)) # suggestion
#             self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
#             self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
#             self.v0 = nn.Parameter(torch.zeros(1,1,C)+0.73 - linear*0.4)

#             self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
#             self.q_proj = nn.Linear(C, C, bias=False)
#             self.k_proj = nn.Linear(C, C, bias=False)
#             self.v_proj = nn.Linear(C, C, bias=False)
#             self.o_proj = nn.Linear(C, C, bias=False)
#             self.ln_x = nn.GroupNorm(H, C, eps=64e-5) # !!! notice eps value !!!

#             self.q_proj.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
#             self.k_proj.weight.data.uniform_(-0.05/(C**0.5), 0.05/(C**0.5))
#             self.v_proj.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
#             self.o_proj.weight.data.zero_()

#     @MyFunction
#     def forward(self, x, xo, k_cache, position_embeddings:tuple[torch.Tensor, torch.Tensor]):
#         B, T, C = x.size()
#         H = self.n_head
#         dxprev = self.time_shift(x) - x

#         k = k_cache
#         dkprev = self.time_shift(k) - k
#         v = xo
#         dvprev = self.time_shift(v) - v

#         mq = 

#         xq = x + dxprev * (self.x_q + mq)
#         k = k + dkprev * (self.x_k + mk)
#         v = v + dvprev * (self.x_v + mv)

#         k = k + torch.tanh(k @ self.time_key_w1) @ self.time_key_w2
#         v = v + torch.tanh(v @ self.time_value_w1) @ self.time_value_w2     


#         xq = x + dxprev * self.x_q
#         xk = x + dxprev * self.x_k
#         xv = x + dxprev * self.x_v

#         q = self.q_proj(xq)
#         k = self.k_proj(xk)
#         v = self.v_proj(xv)
#         # FIXME
#         # if self.layer_id == 0:
#         #     xo = v # store the v of the first layer
#         # else:
#         #     v = v + (xo - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2) # add value residual

#         q, k, v = [z.view(B, T, H, C//H).transpose(1, 2) for z in [q, k, v]]

#         cos, sin = position_embeddings
#         q, k = apply_rotary_pos_emb(q, k, cos, sin)

#         x = F.scaled_dot_product_attention(q, k, v, is_causal=True)
#         x = x.transpose(1,2).reshape(B,T,C)

#         # x = torch.sigmoid(x * g) # FIXME - maybe try gated attention

#         x = self.o_proj(x)
#         return x

class RWKV_Tmix_x070b(MyModule):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id

        self.head_size = args.head_size
        self.n_head = args.dim_att // self.head_size
        assert args.dim_att % self.n_head == 0
        H = self.n_head
        N = self.head_size
        C = args.n_embd

        with torch.no_grad():
            ratio_0_to_1 = layer_id / (args.n_layer - 1)  # 0 to 1
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)  # 1 to ~0
            ddd = torch.ones(1, 1, C)
            for i in range(C):
                ddd[0, 0, i] = i / C

            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))

            www = torch.zeros(C)
            zigzag = torch.zeros(C)
            linear = torch.zeros(C)
            for n in range(C):
                linear[n] = n / (C-1) - 0.5
                zigzag[n] = ((n % N) - ((N-1) / 2)) / ((N-1) / 2)
                zigzag[n] = zigzag[n] * abs(zigzag[n])
                www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

            self.w0 = nn.Parameter(www.reshape(1,1,C) + 0.5 + zigzag*2.5) # !!! 0.5 comes from F.softplus !!!
            self.a0 = nn.Parameter(torch.zeros(1,1,C)-0.19 + zigzag*0.3 + linear*0.4)
            self.v0 = nn.Parameter(torch.zeros(1,1,C)+0.73 - linear*0.4)

            # Note: for some data, you can reduce D_GATE_LORA or even remove this gate
            D_MISS = max(32, int(round(  (10*(C**0.5))  /32)*32)) # suggestion
            self.miss = nn.Parameter(torch.zeros(D_MISS, C * 4))

            self.r_k = nn.Parameter(torch.zeros(H,N)-0.04)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            self.receptance = nn.Linear(C, C, bias=False)
            self.key = nn.Linear(C, C, bias=False)
            self.value = nn.Linear(C, C, bias=False)
            self.output = nn.Linear(C, C, bias=False)

            self.receptance.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.key.weight.data.uniform_(-0.05/(C**0.5), 0.05/(C**0.5))
            self.value.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.output.weight.data.zero_()

            if self.layer_id == self.args.n_layer * 5 // 6 - 1:
                self.w_kv_cache_a = nn.Linear(args.n_embd, int(args.n_embd / args.kv_cache_compression_ratio), bias=False)
                self.w_kv_cache_b = nn.Linear(int(args.n_embd / args.kv_cache_compression_ratio) + args.n_embd, args.dim_att, bias=False)

    @MyFunction
    def forward(self, x, xo, k_cache, position_embeddings:tuple[torch.Tensor, torch.Tensor]):
        B, T, C = x.size()
        H = self.n_head
        N = self.head_size

        w_delta, v_delta, a_delta, g = (x[:,:,:self.miss.shape[0]] @ self.miss).split(C, dim=-1)

        xx = self.time_shift(x) - x

        xr = x + xx * self.x_r
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v

        r = self.receptance(xr)
        log_neglog_w = -F.softplus(-(self.w0 + w_delta)) - 0.5 # soft-clamp to (-inf, -0.5)
        k = self.key(xk)
        v = self.value(xv)

        cos, sin = position_embeddings
        r = r.view(B,-1,H,N).transpose(1,2)
        k = k.view(B,-1,H,N).transpose(1,2)
        r, k = apply_rotary_pos_emb(r, k, cos, sin)
        r = r.transpose(1,2)
        k = k.transpose(1,2)

        if self.layer_id > 0:
            dxo_prev = self.time_shift(xo) - xo
            shifted_xo = xo + dxo_prev * self.x_v
            v = v + (self.value(shifted_xo) - v) * torch.sigmoid(self.v0 + v_delta)
        a = torch.sigmoid(self.a0 + a_delta) # a is "in-context learning rate"
        a = a.view(B,T,H,N)
        g = 1 + g

        kk = F.normalize(k.view(B,T,H,-1), dim=-1, p=2.0)
        k = k * a
        z = -kk
        b = kk * a

        r,log_neglog_w,k,v,z,b = [i.to(torch.bfloat16).view(B,T,H,-1) for i in [r,log_neglog_w,k,v,z,b]]
        s = None
        y = RUN_CUDA_RWKV7g(r, log_neglog_w, k, v, z, b, s)
        #y = self.ln_x(y.view(B * T, C))
        y = y.view(B, T, C)
        y = y * (r.size(-1) ** -0.5)

        u = 1.0 - torch.linalg.vector_norm(y.view(B,T,H,-1), dim=-1, keepdim=True) / (torch.linalg.vector_norm(v.view(B,T,H,-1), dim=-1, keepdim=True) + 1e-12)
        u = u * self.r_k.sigmoid()
        y = (y.view(B,T,H,-1) + v*u).view(B,T,C)
        y = y * g
        y = self.output(y)

        return y
    
########################################################################################################

class RWKV_CMix_x070(MyModule):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)  # 1 to ~0
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0**4))

        self.key = nn.Linear(args.n_embd, args.n_embd * 4, bias=False)
        self.value = nn.Linear(args.n_embd * 4, args.n_embd, bias=False)

        self.key.weight.data.uniform_(-0.5/(args.n_embd**0.5), 0.5/(args.n_embd**0.5))
        self.value.weight.data.zero_()

    @MyFunction
    def forward(self, x):
        xx = self.time_shift(x) - x
        
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        return self.value(k)


########################################################################################################
# The RWKV Model with our blocks
########################################################################################################

class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id

        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)

        if self.layer_id == 0:
            self.ln0 = nn.LayerNorm(args.n_embd)

        if self.layer_id >= args.n_layer * 5 // 6:
            self.att = YocoAttention(args, layer_id) # GoldAttention(args, layer_id)
        else:
            self.att = RWKV_Tmix_x070b(args, layer_id)
        self.ffn = RWKV_CMix_x070(args, layer_id)
        
    def forward(self, x, xo, k_cache, position_embeddings):
        x = x + self.att(self.ln1(x), self.ln1(xo), self.ln1(k_cache), position_embeddings)
        x = x + self.ffn(self.ln2(x))
        return x


class Model_rwkv7gold(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        assert args.n_embd % 32 == 0
        assert args.dim_att % 32 == 0
        assert args.dim_ffn % 32 == 0

        self.emb = nn.Embedding(args.vocab_size, args.n_embd)

        self.rotary_emb = Qwen3RotaryEmbedding(args)
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])

        self.ln_out = nn.LayerNorm(args.n_embd)
        self.head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

    def get_optim_groups(self):
        args = self.args
        
        lr_decay = set()
        lr_1x = set()
        lr_2x = set()
        for n, p in self.named_parameters():
            if ("att.w0" in n):
                lr_2x.add(n)
            elif (len(p.squeeze().shape) >= 2) and (args.weight_decay > 0) and (".weight" in n):
                lr_decay.add(n)
            else:
                lr_1x.add(n)

        lr_decay = sorted(list(lr_decay))
        lr_1x = sorted(list(lr_1x))
        lr_2x = sorted(list(lr_2x))

        # FIXME - change print to only print on rank 0
        # print('decay', lr_decay, '\n')
        # print('1x', lr_1x, '\n')
        # print('2x', lr_2x, '\n')

        param_dict = {n: p for n, p in self.named_parameters()}
        
        optim_groups = [
            {"params": [param_dict[n] for n in lr_1x], "weight_decay": 0.0, "my_lr_scale": 1.0},
            {"params": [param_dict[n] for n in lr_2x], "weight_decay": 0.0, "my_lr_scale": 2.0},
        ]

        if args.weight_decay > 0:
            optim_groups += [{"params": [param_dict[n] for n in lr_decay], "weight_decay": args.weight_decay, "my_lr_scale": 1.0}]

        return optim_groups

    def forward(self, idx, batch_idx:int = 0, current_epoch:int = 0):
        args = self.args
        B, T = idx.size()
        assert T <= args.ctx_len, "Cannot forward, model ctx_len is exhausted."

        x = self.emb(idx)
        xo = x = self.blocks[0].ln0(x)

        position_ids = torch.arange(T, device=x.device).view(1, T)
        position_embeddings = self.rotary_emb(x, position_ids)

        k_cache = torch.empty_like(x)
        for block in self.blocks:
            if block.layer_id == self.args.n_layer * 5 // 6:
                #compressed_k_cache = self.w_kv_cache_a(out)
                #k_tokencat = torch.cat([xo, compressed_k_cache], dim=-1)
                #k_cache = rms_norm(self.w_kv_cache_b(k_tokencat))
                k_cache = block.ln1(x)

            if args.grad_cp == 1:
                #x = deepspeed.checkpointing.checkpoint(block, x, xo)
                # NOTE - both deepspeed.checkpointing.checkpoint and use_reentrant=True failed miserably (bad loss) when used in conjunction with requires_grad=False params and grad_cp with deepspeed
                x = torch.utils.checkpoint.checkpoint(block, x, xo, k_cache, position_embeddings, use_reentrant=False)
            else:
                x = block(x, xo, k_cache, position_embeddings)

        x = self.ln_out(x)
        x = self.head(x)
        return x

    def generate_init_weight(self):
        print(
            f"""
############################################################################
#
# Init model weight (slow for large models)...
#
############################################################################
"""
        )
        m = {}
        n_params = 0
        for n in self.state_dict():
            p = self.state_dict()[n]
            shape = p.shape

            s0 = str(shape[0]) if len(shape) > 0 else ""
            s1 = str(shape[1]) if len(shape) > 1 else ""
            s2 = str(shape[2]) if len(shape) > 2 else ""
            s3 = str(shape[3]) if len(shape) > 3 else ""
            print(f"{s0.ljust(5)} {s1.ljust(5)} {s2.ljust(5)} {s3.ljust(5)} {n}", end="")

            scale = 1.0
            if "ln_" in n or ".ln" in n or "time_" in n or "_mask" in n or "pos_emb" in n or '.mask.' in n or n.endswith('_w') or n.endswith('_w1') or n.endswith('_w2') or n.endswith('_bias') or (".weight" not in n):
                if 'ln_x.weight' in n:
                    layer_scale = (1+int(n.split('.')[1])) / self.args.n_layer
                    m[n] = (p * 0.0) + (layer_scale ** 0.7)
                else:
                    m[n] = p
                print()
            elif n == "emb.weight":
                m[n] = p
                scale = -1e-4
                nn.init.uniform_(m[n], a=scale, b=-scale)
                print(f" [scale {scale}]")
            elif n == "head.weight":
                m[n] = p
                if self.args.vocab_size > self.args.n_embd:
                    scale = 0.5 * math.sqrt(self.args.vocab_size / self.args.n_embd)
                else:
                    scale = 0.5
                nn.init.orthogonal_(m[n], gain=scale)
                print(f" [scale {scale}]")
            else:
                assert n.endswith('.weight') # should always be true

                zero = [".att.output.", ".ffn.value.", ".ffn.receptance.", ".ffnPre.value.", ".ffnPre.receptance.", "head_q.", '.oo.', '.rr.']

                for kk in zero:
                    if kk in n:
                        scale = 0

                for kk in [".att.key."]:
                    if kk in n:
                        scale = 0.1
                for kk in [".att.gate."]:
                    if kk in n:
                        scale = 0.1

                print(f" [scale {scale}]")

                if self.args.accelerator.upper() == "GPU":
                    m[n] = torch.empty((shape[0], shape[1]), device="cuda")
                else:
                    m[n] = torch.empty((shape[0], shape[1]))

                if scale == 0:
                    nn.init.zeros_(m[n])
                elif scale < 0:
                    nn.init.uniform_(m[n], a=scale, b=-scale)
                else:
                    nn.init.orthogonal_(m[n], gain=scale)

            m[n] = m[n].cpu()
            if os.environ["RWKV_FLOAT_MODE"] == "fp16":
                m[n] = m[n].half()
            elif os.environ["RWKV_FLOAT_MODE"] == "bf16":
                m[n] = m[n].bfloat16()
            n_params += m[n].numel()

        print('model params', n_params)
        gc.collect()
        torch.cuda.empty_cache()
        return m

import os, math, gc
import torch
import torch.nn as nn
from torch.nn import functional as F

from torch.nn.attention.flex_attention import create_block_mask, flex_attention, create_mask, BlockMask, _convert_mask_to_block_mask, _create_sparse_block_from_block_mask

compiled_flex_attention = None
def get_flex_attention():
    global compiled_flex_attention
    if compiled_flex_attention == None:
        compiled_flex_attention = torch.compile(flex_attention)
    return compiled_flex_attention

swa_window_length = 256
block_mask = None

def causal_mask_mod(b,h,q_idx,kv_idx):
    return kv_idx <= q_idx

def swa_mask_mod(b,h,q_idx,kv_idx):
    return (kv_idx > q_idx - swa_window_length) & (kv_idx <= q_idx)

def create_score_mod_for_mask_mod(mask_mod):
    def score_mod(score,b,h,q_idx,kv_idx):
        return torch.where(mask_mod(b,h,q_idx,kv_idx), score, float('-inf'))
    return score_mod

def __nop(ob):
    return ob

MyModule = nn.Module
MyFunction = __nop
# if os.environ["RWKV_JIT_ON"] == "1":
#     MyModule = torch.jit.ScriptModule
#     MyFunction = torch.jit.script_method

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

class Attention(MyModule):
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

            self.x_q = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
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

            def ortho_init(x, scale):
                with torch.no_grad():
                    shape = x.shape
                    if len(shape) == 2:
                        gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
                        nn.init.orthogonal_(x, gain=gain * scale)
                    elif len(shape) == 3:
                        gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1
                        for i in range(shape[0]):
                            nn.init.orthogonal_(x[i], gain=gain * scale)
                    else:
                        assert False
                    return x

            D_MV_LORA = max(32, int(round(  (1.7*(C**0.5))  /32)*32)) # suggestion
            self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
            self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
            self.v0 = nn.Parameter(torch.zeros(1,1,C)+0.73 - linear*0.4)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            self.q_proj = nn.Linear(C, C, bias=False)
            self.k_proj = nn.Linear(C, C, bias=False)
            self.v_proj = nn.Linear(C, C, bias=False)
            self.o_proj = nn.Linear(C, C, bias=False)
            self.ln_x = nn.GroupNorm(H, C, eps=64e-5) # !!! notice eps value !!!

            self.q_proj.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.k_proj.weight.data.uniform_(-0.05/(C**0.5), 0.05/(C**0.5))
            self.v_proj.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.o_proj.weight.data.zero_()

    @MyFunction
    def forward(self, x, v_first, position_embeddings:tuple[torch.Tensor, torch.Tensor]):
        B, T, C = x.size()
        H = self.n_head
        xx = self.time_shift(x) - x

        xq = x + xx * self.x_q
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v

        q = self.q_proj(xq)
        k = self.k_proj(xk)
        v = self.v_proj(xv)
        if self.layer_id == 0:
            v_first = v # store the v of the first layer
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2) # add value residual

        q, k, v = [z.view(B, T, H, C//H).transpose(1, 2) for z in [q, k, v]]

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        global block_mask
        if block_mask is None:
            if self.args.sliding_window > 0:
                swa_window_length = self.args.sliding_window
                block_mask = create_block_mask(mask_mod=swa_mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=q.device)
            else:
                block_mask = create_block_mask(mask_mod=causal_mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=q.device)

        x = get_flex_attention()(query=q, key=k, value=v, block_mask=block_mask, enable_gqa=False).transpose(1, 2)

        #x = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        #x = x.transpose(1,2)
        x = x.reshape(B,T,C)

        # x = torch.sigmoid(x * g) # FIXME - maybe try gated attention

        x = self.o_proj(x)
        return x, v_first
    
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

        # self.key2 = nn.Linear(args.n_embd, args.n_embd * 4, bias=False)
        # self.value2 = nn.Linear(args.n_embd * 4, args.n_embd, bias=False)

        # self.key2.weight.data.uniform_(-0.5/(args.n_embd**0.5), 0.5/(args.n_embd**0.5))
        # self.value2.weight.data.zero_()

    @MyFunction
    def forward(self, x):
        xx = self.time_shift(x) - x
        
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2

        return self.value(k)

    @MyFunction
    def forward2(self, x):
        xx = self.time_shift(x) - x
        
        k = x + xx * self.x_k
        k = torch.relu(self.key2(k)) ** 2

        return self.value2(k)

def batched_randperm(batch_size, seq_len, device):
    out = torch.randperm(batch_size * seq_len, dtype=torch.int64, device=device)
    out = out.view(batch_size, seq_len)
    out = out.argsort(dim=1)
    return out

class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.args = args
        self.layer_id = layer_id

        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)

        self.att = Attention(args, layer_id)
        self.ffn = RWKV_CMix_x070(args, layer_id)
        
    def forward(self, x, v_first, position_embeddings, use_ffn2:bool = False):
        if use_ffn2:
            x_attn, v_first = self.att(self.ln1(x), v_first, position_embeddings)
            x = x + x_attn
            x = x + self.ffn.forward2(self.ln2(x))
        else:
            x_attn, v_first = self.att(self.ln1(x), v_first, position_embeddings)
            x = x + x_attn

            x = x + self.ffn(self.ln2(x))
        return x, v_first


class Model_qwen3(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        assert args.n_embd % 32 == 0
        assert args.dim_att % 32 == 0
        assert args.dim_ffn % 32 == 0

        self.emb = nn.Embedding(args.vocab_size, args.n_embd)
        self.ln_emb = nn.LayerNorm(args.n_embd)

        self.rotary_emb = Qwen3RotaryEmbedding(args)
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])

        if args.use_sprint:
            self.sprint_proj = nn.Linear(args.n_embd * 2, args.n_embd, bias=False)

        if args.use_tread_ffn:
            self.ln_ffn = nn.LayerNorm(args.n_embd)
            self.ffn = RWKV_CMix_x070(args, args.tread_start_layer)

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
        x = self.ln_emb(x)
        B, T, C = x.shape
        N = self.args.head_size

        position_ids = torch.arange(T, device=x.device).view(1, T)
        position_embeddings = self.rotary_emb(x, position_ids)

        tread_training = False #self.training #and current_epoch < 6

        v_first = torch.empty_like(x)
        x2 = None
        for block in self.blocks:
            if args.use_tread_per_layer:
                do_tread_start = block.layer_id >= args.tread_start_layer and block.layer_id <= args.tread_end_layer
                do_tread_end = block.layer_id >= args.tread_start_layer and block.layer_id <= args.tread_end_layer
            else:
                do_tread_start = block.layer_id == args.tread_start_layer
                do_tread_end = block.layer_id == args.tread_end_layer - 1

            if do_tread_start:
                x_at_keep_point = x
                v_first_at_keep_point = v_first
                position_embeddings_at_keep_point = position_embeddings

                if tread_training:
                    # seq_keep_count = 
                    # seq_keep_mask_idx = batched_randperm(B, T, x.device)[:seq_keep_count]
                    # seq_keep_mask = torch.scatter(torch.zeros([B,T], dtype=torch.bool, device=x.device), indices, True)
                    ratio = args.tread_routed_ratio
                    seq_keep_mask = (torch.rand([T], device=x.device) > ratio)

                    # random_bits = torch.randint(0, 2, (T//4,), dtype=torch.bool, device=x.device)
                    # seq_keep_mask = torch.stack([random_bits, ~random_bits, random_bits, ~random_bits], dim=1).flatten()
                    
                    seq_keep_mask = seq_keep_mask | (torch.arange(T, device=x.device) < T//8)

                    seq_keep_mask = seq_keep_mask.view(1, T, 1)

                    # x2 = torch.masked_select(x, ~seq_keep_mask).view(B, -1, C)
                    # v_first2 = torch.masked_select(v_first, ~seq_keep_mask).view(B, -1, C)
                    # position_embeddings2 = (
                    #     torch.masked_select(position_embeddings[0], ~seq_keep_mask).view(1, -1, N),
                    #     torch.masked_select(position_embeddings[1], ~seq_keep_mask).view(1, -1, N)
                    # )

                    x = torch.masked_select(x, seq_keep_mask).view(B, -1, C)
                    v_first = torch.masked_select(v_first, seq_keep_mask).view(B, -1, C)
                    position_embeddings = (
                        torch.masked_select(position_embeddings[0], seq_keep_mask).view(1, -1, N),
                        torch.masked_select(position_embeddings[1], seq_keep_mask).view(1, -1, N)
                    )

            if args.grad_cp == 1:
                #x, v_first = deepspeed.checkpointing.checkpoint(block, x, v_first)
                # NOTE - both deepspeed.checkpointing.checkpoint and use_reentrant=True failed miserably (bad loss) when used in conjunction with requires_grad=False params and grad_cp with deepspeed
                x, v_first = torch.utils.checkpoint.checkpoint(block, x, v_first, position_embeddings, use_reentrant=False)
                if x2 is not None:
                    x2, _ = torch.utils.checkpoint.checkpoint(block, x2, v_first2, position_embeddings2, use_ffn2=False, use_reentrant=False)
            else:
                x, v_first = block(x, v_first, position_embeddings)
                if x2 is not None:
                    x2, _ = block(x2, v_first2, position_embeddings2, use_ffn2=False)

            if do_tread_end:
                if tread_training:
                    if args.use_tread_ffn:
                        x_at_keep_point = x_at_keep_point + self.ffn(self.ln_ffn(x_at_keep_point))
                    x = torch.masked_scatter(x_at_keep_point, seq_keep_mask, x)
                    if x2 is not None:
                        x = torch.masked_scatter(x, ~seq_keep_mask, x2)
                        x2 = None
                
                v_first = v_first_at_keep_point
                position_embeddings = position_embeddings_at_keep_point

                if args.use_sprint:
                    x = torch.cat([x_at_keep_point, x], dim=-1)
                    x = self.sprint_proj(x)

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

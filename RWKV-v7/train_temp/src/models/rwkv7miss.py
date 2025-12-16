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

class RWKV_Tmix_x070(MyModule):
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
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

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

            www = torch.zeros(C)
            zigzag = torch.zeros(C)
            linear = torch.zeros(C)
            for n in range(C):
                linear[n] = n / (C-1) - 0.5
                zigzag[n] = ((n % N) - ((N-1) / 2)) / ((N-1) / 2)
                zigzag[n] = zigzag[n] * abs(zigzag[n])
                www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

            D_DECAY_LORA = max(32, int(round(  (2.5*(C**0.5))  /32)*32)) # suggestion
            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            D_DECAY_MISS = D_DECAY_LORA * 2
            #assert C % D_DECAY_MISS == 0
            self.w_miss_mix = nn.Parameter(torch.ones(C))
            self.w_miss = nn.Parameter(torch.zeros(D_DECAY_MISS, C))
            self.w0 = nn.Parameter(www.reshape(1,1,C) + 0.5 + zigzag*2.5) # !!! 0.5 comes from F.softplus !!!

            D_AAA_LORA = max(32, int(round(  (2.5*(C**0.5))  /32)*32)) # suggestion
            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1,1,C)-0.19 + zigzag*0.3 + linear*0.4)
            D_AAA_MISS = D_AAA_LORA * 2
            #assert C % D_AAA_MISS == 0
            # self.a_miss_mix = nn.Parameter(torch.ones(C))
            # self.a_miss = nn.Parameter(torch.zeros(D_AAA_MISS, C))

            D_MV_LORA = max(32, int(round(  (1.7*(C**0.5))  /32)*32)) # suggestion
            self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
            self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
            self.v0 = nn.Parameter(torch.zeros(1,1,C)+0.73 - linear*0.4)
            D_MV_MISS = D_MV_LORA * 2
            #assert C % D_MV_MISS == 0
            # self.v_miss_mix = nn.Parameter(torch.ones(C))
            # self.v_miss = nn.Parameter(torch.zeros(D_MV_MISS, C))

            # Note: for some data, you can reduce D_GATE_LORA or even remove this gate
            D_GATE_LORA = max(32, int(round(  (5*(C**0.5))  /32)*32)) # suggestion
            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))
            D_GATE_MISS = D_GATE_LORA * 2
            #assert C % D_GATE_MISS == 0
            # self.g_miss_mix = nn.Parameter(torch.ones(C))
            # self.g_miss = nn.Parameter(torch.zeros(D_GATE_MISS, C))

            self.miss = nn.Parameter(torch.zeros(D_GATE_MISS, C * 4))

            self.k_k = nn.Parameter(torch.zeros(1,1,C)+0.71 - linear*0.1)
            self.k_a = nn.Parameter(torch.zeros(1,1,C)+1.02)
            self.r_k = nn.Parameter(torch.zeros(H,N)-0.04)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            self.receptance = nn.Linear(C, C, bias=False)
            self.key = nn.Linear(C, C, bias=False)
            self.value = nn.Linear(C, C, bias=False)
            self.output = nn.Linear(C, C, bias=False)
            self.ln_x = nn.GroupNorm(H, C, eps=64e-5) # !!! notice eps value !!!

            self.receptance.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.key.weight.data.uniform_(-0.05/(C**0.5), 0.05/(C**0.5))
            self.value.weight.data.uniform_(-0.5/(C**0.5), 0.5/(C**0.5))
            self.output.weight.data.zero_()

    @MyFunction
    def forward(self, x, v_first):
        B, T, C = x.size()
        H = self.n_head
        N = self.head_size

        w_delta, v_delta, a_delta, g = (x[:,:,:self.miss.shape[0]] @ self.miss).split(C, dim=-1)

        xx = self.time_shift(x) - x

        xr = x + xx * self.x_r
        #xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        #xa = x + xx * self.x_a
        #xg = x + xx * self.x_g

        # if self.layer_id == 0:
        #     v_first = x
        # else:
        #     xx_first = self.time_shift(v_first) - v_first
        #     xv_first = v_first + xx_first * self.x_v
        #     xv = xv + (xv_first - xv) * torch.sigmoid(self.v0 + v_delta)

        r = self.receptance(xr)
        #w_delta = torch.tanh(xw @ self.w1) @ self.w2
        #xw = xw * self.w_miss_mix
        #w_delta = xw.view(B,T,self.w_miss.shape[0],C//self.w_miss.shape[0]).sum(-1) @ self.w_miss
        #offset2 = 0
        #offset = offset2
        #offset2 += self.w_miss.shape[0]
        #w_delta = xw[:,:,offset:offset2] @ self.w_miss
        #w_delta = xw.view(B,T,self.w_miss.shape[0],C//self.w_miss.shape[0]).sum(-1).tanh() @ self.w_miss
        log_neglog_w = -F.softplus(-(self.w0 + w_delta)) - 0.5 # soft-clamp to (-inf, -0.5)
        k = self.key(xk)
        v = self.value(xv)

        # if self.layer_id == 0:
        #     v_first = v
        # r = r + (self.time_shift(r) - r) * self.x_r
        # k = k + (self.time_shift(k) - k) * self.x_k
        # v = v + (self.time_shift(v) - v) * self.x_v
        # if self.layer_id != 0:
        #     vv_first = v_first + (self.time_shift(v_first) - v_first) * self.x_v
        #     v = v + (vv_first - v) * torch.sigmoid(self.v0 + v_delta)

        if self.layer_id == 0:
            v_first = x
        else:
            xx_first = self.time_shift(v_first) - v_first
            xv_first = v_first + xx_first * self.x_v
            v = v + (self.value(xv_first) - v) * torch.sigmoid(self.v0 + v_delta)
        # if self.layer_id == 0:
        #     v_first = v # store the v of the first layer
        # else:
        #     #v_delta = (xv @ self.v1) @ self.v2
        #     #xv = xv * self.v_miss_mix
        #     #v_delta = xv.view(B,T,self.v_miss.shape[0],C//self.v_miss.shape[0]).sum(-1) @ self.v_miss
        #     #offset = offset2
        #     #offset2 += self.v_miss.shape[0]
        #     #v_delta = xv[:,:,offset:offset2] @ self.v_miss
        #     v = v + (v_first - v) * torch.sigmoid(self.v0 + v_delta) # add value residual
        #a_delta = (xa @ self.a1) @ self.a2
        #xa = xa * self.a_miss_mix
        #a_delta = xa.view(B,T,self.a_miss.shape[0],C//self.a_miss.shape[0]).sum(-1) @ self.a_miss
        #offset = offset2
        #offset2 += self.a_miss.shape[0]
        #a_delta = xa[:,:,offset:offset2] @ self.a_miss
        a = torch.sigmoid(self.a0 + a_delta) # a is "in-context learning rate"
        #g = torch.sigmoid(xg @ self.g1) @ self.g2
        #xg = xg * self.g_miss_mix
        #g = 1.0 + xg.view(B,T,self.g_miss.shape[0],C//self.g_miss.shape[0]).sum(-1) @ self.g_miss
        #g = xg.view(B,T,C//self.g_miss.shape[0],self.g_miss.shape[0]).sum(-2) @ self.g_miss
        #offset = offset2
        #offset2 += self.g_miss.shape[0]
        #g = xg[:,:,offset:offset2] @ self.g_miss
        g = 1 + g

        k2 = k

        #kk = k * self.k_k
        #kk = F.normalize(kk.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,C)
        #k = k * (1 + (a-1) * self.k_a)
        
        #k = k * a
        #r = F.normalize(r.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,-1)
        
        #kk = F.normalize(k.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,-1)
        
        #kk = k * N**-0.5
        #v = F.normalize(v.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,-1)
        #log_w = -log_neglog_w.exp()
        #w = log_w.exp()
        #w = (-log_neglog_w.exp()).exp()
        #k = k * (1-w)
        #k = k * (1-w+a)
        #w = 1-kk.abs()
        #log_w = w.log()
        #tplus1 = torch.arange(1,T+1,device=x.device,dtype=torch.float).view(1,T,1)
        #a = a + (1-a) / tplus1
        #a = a + (1-a) ** tplus1

        #k = k.tanh()
        #k = k.view(B,T,H,-1) * a.view(B,T,H,-1)
        #k = k.view(B,T,H,-1) * a.view(B,T,H,-1) * (self.head_size**-0.5)
        #k = k.view(B,T,H,-1) * a.view(B,T,H,-1) * (self.head_size**-0.5)
        #k = k.view(B,T,H,-1) * (self.head_size**-0.5)
        #beta = a.view(B,T,H,-1)[:,:,:,0:1]
        #k = k * a
        #k_len = torch.linalg.vector_norm(k.float().view(B,T,H,-1), dim=-1, keepdim=True)
        #kk = (k.view(B,T,H,-1) / (k_len + 1e-12))

        #k = k.view(B,T,H,-1) * beta
        #k = kk * (self.head_size**0.5 * beta)
        #beta = a.view(B,T,H,-1)
        #beta = (k_len * (self.head_size**-0.5)).clamp(0, 1)
        #beta = torch.linalg.vector_norm(a.view(B,T,H,-1), dim=-1, keepdim=True) * (self.head_size**-0.5)
        #k = k * w.view(B,T,H,-1)
        #r = r / w
        #k = kk * beta
        #k = k * (self.head_size**-0.5) * a
        #k = k * (self.head_size**-0.5) * a * w
        #k = k * (self.head_size**-0.5) * w
        #kk = F.normalize(k.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,-1)
        #k = k * w
        #r = r / w
        #k = torch.sigmoid(kclamp(k * self.head_size**-0.5 * a, -1, 1)

        #k = k * a * w
        #k = k * w*(1-w+a)
        #k = k * w
        #k = k * (a*w + 1-w)

        kk = F.normalize(k.view(B,T,H,-1), dim=-1, p=2.0).view(B,T,C)
        k = k * a
        z = -kk
        b = kk * a

        #a = a**0.5
        #z = -kk * a
        #beta = torch.clamp(k * (self.head_size ** -0.5) / (kk + 1e-12), 0, 1)
        #b = kk.view(B,T,H,-1) * beta
        #b = kk * beta
        #b = kk
        #b = kk * a.view(B,T,H,-1)
        #b = k * w.view(B,T,H,-1)
        #b = k * (self.head_size ** -0.5)
        #b = kk * (N**-0.5)
        #b = kk * w
        #b = kk * a * w
        # recurrence: s = s * w + s @ z.mT * b + v.mT @ k # vk*1k+vk@k1*1k+vk
        #a = self.a0 + a_delta
        #r,log_neglog_w,k,v,z,a,b = [i.to(torch.bfloat16).view(B,T,H,-1) for i in [r,log_neglog_w,k,v,z,a,b]]
        r,log_neglog_w,k,v,z,b = [i.to(torch.bfloat16).view(B,T,H,-1) for i in [r,log_neglog_w,k,v,z,b]]
        #b = b * a.view(B,T,H,-1)[:,:,:,0:1]
        #b = b * a.view(B,T,H,-1).mean(-1, keepdim=True)
        #a = torch.sigmoid(-3 + a[..., N//2:N//2+1])
        # tplus1 = torch.arange(1,T+1,device=x.device,dtype=torch.float).view(1,T,1,1)
        # #a = a + (1-a) * (1.0/tplus1)
        # a = a + (1-a) ** tplus1
        #a = a.to(k.dtype)
        #log_w = -log_neglog_w.exp()
        #w = log_w.exp()
        #b = b * a
        #k = k * a
        #k = k * a + 1 - w
        #k = k * a / w
        #k = k * (a*w + 1-w)
        #k = k * (1 - w + a[..., :1].expand(-1,-1,-1,z.shape[-1]))
        #b = b * (torch.linalg.vector_norm(a.view(B,T,H,-1), dim=-1, keepdim=True) * (b.shape[-1] ** -0.5))
        #s = v[:,0,:,:].view(B,H,N,1) @ k[:,0,:,:].view(B,H,1,N) # create starting state so we don't end up with nearly zero state in early sequence positions
        s = None
        x = RUN_CUDA_RWKV7g(r, log_neglog_w, k, v, z, b, s)
        #x = self.ln_x(x.view(B * T, C))
        x = x.view(B, T, C)
        x = x * (r.size(-1) ** -0.5)

        #x = x / w # this is the wrong transposition relative to the value ;(
        #x = x / w.mean(-1, keepdim=True)
        #x = x / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) * w.shape[-1]**-0.5)

        #x = x + ((r.view(B,T,H,-1)*k2.view(B,T,H,-1)*self.r_k).sum(dim=-1, keepdim=True) * v.view(B,T,H,-1)).view(B,T,C)
        #u = (r.view(B,T,H,-1)*k2.view(B,T,H,-1)*self.r_k).sum(dim=-1, keepdim=True) * 0.5
        #u = (r.view(B,T,H,-1)*k2.view(B,T,H,-1)*(torch.clamp(self.r_k+0.04,0,1))).sum(dim=-1, keepdim=True) * 0.5
        #u = (F.normalize(r.view(B,T,H,-1),dim=-1,p=2).view(B,T,H,1,N) @ F.normalize(k2.view(B,T,H,-1),dim=-1,p=2).view(B,T,H,N,1)).view(B,T,H,1)
        #x = (x.view(B,T,H,-1) + (v - x.view(B,T,H,-1)) * u).view(B,T,C)
        #x = x + ((r.view(B,T,C)*k2*(1-a)).view(B,T,H,-1).sum(dim=-1, keepdim=True) * v.view(B,T,H,-1)).view(B,T,C)
        #x = x + ((r.view(B,T,H,-1)*k2.view(B,T,H,-1)).sum(dim=-1, keepdim=True) * v.view(B,T,H,-1)).view(B,T,C)
        u = 1.0 - torch.linalg.vector_norm(x.view(B,T,H,-1), dim=-1, keepdim=True) / (torch.linalg.vector_norm(v.view(B,T,H,-1), dim=-1, keepdim=True) + 1e-12)
        u = u * self.r_k.sigmoid()
        x = (x.view(B,T,H,-1) + v*u).view(B,T,C)
        #x = (x.view(B,T,H,-1) + (v - x.view(B,T,H,-1)) * u).view(B,T,C)
        x = self.output(x * g)
        #x = self.output(x)
        return x, v_first
    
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

        self.att = RWKV_Tmix_x070(args, layer_id)
        self.ffn = RWKV_CMix_x070(args, layer_id)
        
    def forward(self, x, v_first):
        if self.layer_id == 0:
            x = self.ln0(x)

        x_attn, v_first = self.att(self.ln1(x), v_first)
        x = x + x_attn

        x = x + self.ffn(self.ln2(x))
        return x, v_first


class Model_rwkv7miss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        assert args.n_embd % 32 == 0
        assert args.dim_att % 32 == 0
        assert args.dim_ffn % 32 == 0

        self.emb = nn.Embedding(args.vocab_size, args.n_embd)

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

        v_first = torch.empty_like(x)
        for block in self.blocks:
            if args.grad_cp == 1:
                #x, v_first = deepspeed.checkpointing.checkpoint(block, x, v_first)
                # NOTE - both deepspeed.checkpointing.checkpoint and use_reentrant=True failed miserably (bad loss) when used in conjunction with requires_grad=False params and grad_cp with deepspeed
                x, v_first = torch.utils.checkpoint.checkpoint(block, x, v_first, use_reentrant=False)
            else:
                x, v_first = block(x, v_first)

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

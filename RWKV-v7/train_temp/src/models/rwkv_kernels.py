import os
import torch

from torch.utils.cpp_extension import load

HEAD_SIZE = int(os.environ["RWKV_HEAD_SIZE"])

ATTENTION_TYPE = os.environ["RWKV_ATTENTION_TYPE"]
if 'rwkv7' in os.environ["RWKV_MODEL_TYPE"]:
    if ATTENTION_TYPE == 'rwkv7_fla_chunk':
        from fla.ops.rwkv7.chunk import chunk_rwkv7
        def RUN_CUDA_RWKV7g(r, log_neglog_w, k, v, a, b, s=None) -> torch.Tensor:
            log_w = -log_neglog_w.float().exp()
            return chunk_rwkv7(r=r, w=log_w, k=k, v=v, a=a, b=b, initial_state=s, output_final_state=False)[0].to(r.dtype)
        # def RUN_CUDA_RWKV7g(r, log_w, k, v, a, b) -> torch.Tensor:
        #     return chunk_rwkv7(r=r, w=log_w, k=k, v=v, a=a, b=b, output_final_state=False)[0].to(r.dtype)
    elif ATTENTION_TYPE == 'rwkv7_wind_triton':
        from src.triton.rwkv7_attn_triton import TritonRWKV7
        def RUN_CUDA_RWKV7g(r, log_neglog_w, k, v, a, b, s=None) -> torch.Tensor:
            B,T,H,C = r.shape
            if s is None:
                s = torch.zeros(B,H,C,C,dtype=r.dtype,device=r.device)
            return TritonRWKV7.apply(log_neglog_w, r, k, v, a, b, s, 'fp32')[0]
    elif ATTENTION_TYPE == 'rwkv7_wind_triton_bighead':
        from src.triton.rwkv7_attn_triton_bighead import TritonRWKV7
        def RUN_CUDA_RWKV7g(r, log_neglog_w, k, v, a, b, s=None) -> torch.Tensor:
            B,T,H,C = r.shape
            if s is None:
                s = torch.zeros(B,H,C,C,dtype=r.dtype,device=r.device)
            return TritonRWKV7.apply(log_neglog_w, r, k, v, a, b, s, 'fp32')[0]
    elif ATTENTION_TYPE == 'default' or ATTENTION_TYPE == 'rwkv7_cuda':
        CHUNK_LEN = 16

        flags = [f'-D_C_={HEAD_SIZE}', f"-D_CHUNK_LEN_={CHUNK_LEN}", "-O3"]
        if torch.cuda.is_available():
            if torch.version.hip:
                flags += ["--save-temps", '-ffast-math', '-DAMD']
            else:
                flags += ["-res-usage", "--use_fast_math", "-Xptxas -O3", "--extra-device-vectorization"]

        load(name="wind_backstepping", sources=[f'cuda/wkv7_cuda.cu', 'cuda/wkv7_op.cpp'], is_python_module=False, verbose=True, extra_cuda_cflags=flags)

        class WindBackstepping(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w,q,k,v,z,b):
                B,T,H,C = w.shape 
                assert T%CHUNK_LEN == 0 # if T%CHUNK_LEN != 0: pad your input to T%CHUNK_LEN == 0, or change CHUNK_LEN (will be slower)
                assert all(i.dtype==torch.bfloat16 for i in [w,q,k,v,z,b])
                assert all(i.is_contiguous() for i in [w,q,k,v,z,b])
                y = torch.empty_like(v)
                s = torch.empty(B,H,T//CHUNK_LEN,C,C, dtype=torch.float32,device=w.device)
                sa = torch.empty(B,T,H,C, dtype=torch.float32,device=w.device)
                torch.ops.wind_backstepping.forward(w,q,k,v,z,b, y,s,sa)
                ctx.save_for_backward(w,q,k,v,z,b,s,sa)
                return y
            @staticmethod
            def backward(ctx, dy):
                assert all(i.dtype==torch.bfloat16 for i in [dy])
                assert all(i.is_contiguous() for i in [dy])
                w,q,k,v,z,b,s,sa = ctx.saved_tensors
                dw,dq,dk,dv,dz,db = [torch.empty_like(x) for x in [w,q,k,v,z,b]]
                torch.ops.wind_backstepping.backward(w,q,k,v,z,b, dy,s,sa, dw,dq,dk,dv,dz,db)
                return dw,dq,dk,dv,dz,db

        def RUN_CUDA_RWKV7g(q,w,k,v,a,b,s=None):
            assert s is None, "initial state unimplemented for this version of wind backstepping"
            B,T,H,C = q.shape
            return WindBackstepping.apply(w,q,k,v,a,b).view(B,T,H*C)
    else:
        assert False, f"Unsupported attention_type specified: {ATTENTION_TYPE}"


import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/model/cache/head-off/tmpl4_kpsiu'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/model/cache/head-off/tmpl4_kpsiu/triton'
os.environ['TORCH_COMPILE_DEBUG_DIR'] = '/artifact/work/model/cache/debug'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
import math
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/model/runs/head-off-trace-0-64/trace-B'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.selective_decompose = False




isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.15.0+cu132
# torch cuda version: 13.2
# torch git version: d0f2af8b66b20da4baa50644c0cd3f887a2eae2e


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2025 NVIDIA Corporation 
# Built on Wed_Jul_16_07:30:01_PM_PDT_2025 
# Cuda compilation tools, release 13.0, V13.0.48 
# Build cuda_13.0.r13.0/compiler.36260728_0 

# GPU Hardware Info: 
# NVIDIA RTX PRO 4500 Blackwell : 1 

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1):
        view = torch.ops.aten.view.default(arg2_1, [128, 512]);  arg2_1 = None
        permute = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        addmm = torch.ops.aten.addmm.default(arg1_1, view, permute);  arg1_1 = view = permute = None
        view_1 = torch.ops.aten.view.default(addmm, [2, 64, 512]);  addmm = None
        relu = torch.ops.aten.relu.default(view_1);  view_1 = None
        var_mean = torch.ops.aten.var_mean.correction(relu, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(relu, getitem_1);  relu = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None
        permute_1 = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        cat = torch.ops.aten.cat.default([permute_1, arg6_1]);  permute_1 = arg6_1 = None
        view_2 = torch.ops.aten.view.default(add_1, [-1, 512]);  add_1 = None
        mm = torch.ops.aten.mm.default(view_2, cat);  view_2 = cat = None
        add_2 = torch.ops.aten.add.Tensor(mm, arg7_1);  mm = arg7_1 = None
        view_3 = torch.ops.aten.view.default(add_2, [2, 64, 30522]);  add_2 = None
        return (view_3,)

def load_args(reader):
    buf0 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf0, (512, 512), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf1, (512,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf2, (2, 64, 512), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf3, (512,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf4, (512,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 15627264, device=device(type='cuda', index=0))
    reader.tensor(buf5, (30522, 128), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 46881792, device=device(type='cuda', index=0))
    reader.tensor(buf6, (384, 30522), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 122088, device=device(type='cuda', index=0))
    reader.tensor(buf7, (30522,), is_leaf=True)  # arg7_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
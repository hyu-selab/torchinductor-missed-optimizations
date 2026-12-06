
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/cases2/cache/inductor/tmpyrr37qme'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/cases2/cache/inductor/tmpyrr37qme/triton'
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
torch._inductor.config.max_autotune = False
torch._inductor.config.compile_threads = 1
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/cases2/raw/activation/ablation-trace-0/A-on/trace'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1):
        split = torch.ops.aten.split.Tensor(arg0_1, 58, 1);  arg0_1 = None
        getitem = split[0]
        getitem_1 = split[1];  split = None
        convolution = torch.ops.aten.convolution.default(getitem_1, arg1_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_1 = arg1_1 = None
        add = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        gt = torch.ops.aten.gt.Scalar(add_1, 0)
        full_default = torch.ops.aten.full.default([2, 58, 28, 28], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(gt, add_1, full_default);  gt = add_1 = full_default = None
        cat = torch.ops.aten.cat.default([getitem, where], 1);  getitem = where = None
        convolution_1 = torch.ops.aten.convolution.default(cat, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat = arg6_1 = None
        return (convolution_1,)

def load_args(reader):
    buf0 = reader.storage(None, 727552, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 116, 28, 28), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 13456, device=device(type='cuda', index=0))
    reader.tensor(buf1, (58, 58, 1, 1), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 232, device=device(type='cuda', index=0))
    reader.tensor(buf2, (58,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 232, device=device(type='cuda', index=0))
    reader.tensor(buf3, (58,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 232, device=device(type='cuda', index=0))
    reader.tensor(buf4, (58,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 232, device=device(type='cuda', index=0))
    reader.tensor(buf5, (58,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 53824, device=device(type='cuda', index=0))
    reader.tensor(buf6, (116, 116, 1, 1), is_leaf=True)  # arg6_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
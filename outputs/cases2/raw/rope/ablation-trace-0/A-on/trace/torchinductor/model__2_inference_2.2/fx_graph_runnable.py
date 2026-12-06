
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/cases2/cache/inductor/tmp3do5xje2'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/cases2/cache/inductor/tmp3do5xje2/triton'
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
torch._inductor.config.trace.debug_dir = '/artifact/outputs/cases2/raw/rope/ablation-trace-0/A-on/trace'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1):
        iota = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(arg1_1, 0);  arg1_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze, 1);  unsqueeze = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_3, torch.float32);  unsqueeze_3 = None
        expand = torch.ops.aten.expand.default(unsqueeze_2, [1, 32, 1]);  unsqueeze_2 = None
        expand_1 = torch.ops.aten.expand.default(convert_element_type, [1, 1, 128]);  convert_element_type = None
        mul = torch.ops.aten.mul.Tensor(expand, expand_1);  expand = expand_1 = None
        permute = torch.ops.aten.permute.default(mul, [0, 2, 1]);  mul = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(permute, 2);  permute = None
        expand_2 = torch.ops.aten.expand.default(unsqueeze_4, [1, 128, 2, 32]);  unsqueeze_4 = None
        clone = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view_3 = torch.ops.aten.view.default(clone, [1, 128, 64]);  clone = None
        cos = torch.ops.aten.cos.default(view_3)
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None
        sin = torch.ops.aten.sin.default(view_3);  view_3 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None
        permute_1 = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        view_4 = torch.ops.aten.view.default(arg0_1, [256, 512])
        mm = torch.ops.aten.mm.default(view_4, permute_1);  view_4 = permute_1 = None
        view_5 = torch.ops.aten.view.default(mm, [2, 128, 512]);  mm = None
        view_6 = torch.ops.aten.view.default(view_5, [2, 128, 8, 64]);  view_5 = None
        permute_2 = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None
        permute_3 = torch.ops.aten.permute.default(arg3_1, [1, 0]);  arg3_1 = None
        view_7 = torch.ops.aten.view.default(arg0_1, [256, 512])
        mm_1 = torch.ops.aten.mm.default(view_7, permute_3);  view_7 = permute_3 = None
        view_8 = torch.ops.aten.view.default(mm_1, [2, 128, 256]);  mm_1 = None
        view_9 = torch.ops.aten.view.default(view_8, [2, 128, 4, 64]);  view_8 = None
        permute_4 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None
        permute_5 = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        view_10 = torch.ops.aten.view.default(arg0_1, [256, 512]);  arg0_1 = None
        mm_2 = torch.ops.aten.mm.default(view_10, permute_5);  view_10 = permute_5 = None
        view_11 = torch.ops.aten.view.default(mm_2, [2, 128, 256]);  mm_2 = None
        view_12 = torch.ops.aten.view.default(view_11, [2, 128, 4, 64]);  view_11 = None
        permute_6 = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None
        split = torch.ops.aten.split.Tensor(permute_2, 32, -1);  permute_2 = None
        getitem = split[0]
        getitem_1 = split[1];  split = None
        split_1 = torch.ops.aten.split.Tensor(unsqueeze_5, 32, -1)
        getitem_2 = split_1[0];  split_1 = None
        split_2 = torch.ops.aten.split.Tensor(unsqueeze_6, 32, -1)
        getitem_4 = split_2[0];  split_2 = None
        mul_3 = torch.ops.aten.mul.Tensor(getitem, getitem_2)
        mul_4 = torch.ops.aten.mul.Tensor(getitem_1, getitem_4)
        sub = torch.ops.aten.sub.Tensor(mul_3, mul_4);  mul_3 = mul_4 = None
        mul_5 = torch.ops.aten.mul.Tensor(getitem_1, getitem_2);  getitem_1 = getitem_2 = None
        mul_6 = torch.ops.aten.mul.Tensor(getitem, getitem_4);  getitem = getitem_4 = None
        add = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        cat = torch.ops.aten.cat.default([sub, add], -1);  sub = add = None
        split_3 = torch.ops.aten.split.Tensor(permute_4, 32, -1);  permute_4 = None
        getitem_6 = split_3[0]
        getitem_7 = split_3[1];  split_3 = None
        split_4 = torch.ops.aten.split.Tensor(unsqueeze_5, 32, -1);  unsqueeze_5 = None
        getitem_8 = split_4[0];  split_4 = None
        split_5 = torch.ops.aten.split.Tensor(unsqueeze_6, 32, -1);  unsqueeze_6 = None
        getitem_10 = split_5[0];  split_5 = None
        mul_7 = torch.ops.aten.mul.Tensor(getitem_6, getitem_8)
        mul_8 = torch.ops.aten.mul.Tensor(getitem_7, getitem_10)
        sub_1 = torch.ops.aten.sub.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        mul_9 = torch.ops.aten.mul.Tensor(getitem_7, getitem_8);  getitem_7 = getitem_8 = None
        mul_10 = torch.ops.aten.mul.Tensor(getitem_6, getitem_10);  getitem_6 = getitem_10 = None
        add_1 = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        cat_1 = torch.ops.aten.cat.default([sub_1, add_1], -1);  sub_1 = add_1 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(cat_1, 2);  cat_1 = None
        expand_3 = torch.ops.aten.expand.default(unsqueeze_7, [2, 4, 2, 128, 64]);  unsqueeze_7 = None
        clone_2 = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_13 = torch.ops.aten.view.default(clone_2, [2, 8, 128, 64]);  clone_2 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(permute_6, 2);  permute_6 = None
        expand_4 = torch.ops.aten.expand.default(unsqueeze_8, [2, 4, 2, 128, 64]);  unsqueeze_8 = None
        clone_3 = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_14 = torch.ops.aten.view.default(clone_3, [2, 8, 128, 64]);  clone_3 = None
        permute_7 = torch.ops.aten.permute.default(view_13, [0, 1, 3, 2]);  view_13 = None
        expand_5 = torch.ops.aten.expand.default(cat, [2, 8, 128, 64]);  cat = None
        view_15 = torch.ops.aten.view.default(expand_5, [16, 128, 64]);  expand_5 = None
        expand_6 = torch.ops.aten.expand.default(permute_7, [2, 8, 64, 128]);  permute_7 = None
        view_16 = torch.ops.aten.view.default(expand_6, [16, 64, 128]);  expand_6 = None
        bmm = torch.ops.aten.bmm.default(view_15, view_16);  view_15 = view_16 = None
        view_17 = torch.ops.aten.view.default(bmm, [2, 8, 128, 128]);  bmm = None
        mul_tensor = torch.ops.aten.mul.Tensor(view_17, 0.125)
        mul_tensor_1 = torch.ops.aten.mul.Tensor(view_17, 1);  view_17 = None
        amax_default = torch.ops.aten.amax.default(mul_tensor_1, [-1], True)
        sub_tensor = torch.ops.aten.sub.Tensor(mul_tensor_1, amax_default);  mul_tensor_1 = amax_default = None
        mul_tensor_2 = torch.ops.aten.mul.Tensor(sub_tensor, 0.125);  sub_tensor = None
        amax_default_1 = torch.ops.aten.amax.default(mul_tensor, [-1], True)
        sub_tensor_1 = torch.ops.aten.sub.Tensor(mul_tensor, amax_default_1);  amax_default_1 = None
        abs_default = torch.ops.aten.abs.default(mul_tensor)
        ne_scalar = torch.ops.aten.ne.Scalar(abs_default, inf);  abs_default = None
        eq_tensor = torch.ops.aten.eq.Tensor(mul_tensor, mul_tensor);  mul_tensor = None
        mul_tensor_3 = torch.ops.aten.mul.Tensor(eq_tensor, ne_scalar);  eq_tensor = ne_scalar = None
        logical_not_default = torch.ops.aten.logical_not.default(mul_tensor_3);  mul_tensor_3 = None
        any_dims = torch.ops.aten.any.dims(logical_not_default, [-1], True);  logical_not_default = None
        logical_not_default_1 = torch.ops.aten.logical_not.default(any_dims);  any_dims = None
        where_self = torch.ops.aten.where.self(logical_not_default_1, mul_tensor_2, sub_tensor_1);  logical_not_default_1 = mul_tensor_2 = sub_tensor_1 = None
        exp = torch.ops.aten.exp.default(where_self);  where_self = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        expand_7 = torch.ops.aten.expand.default(div, [2, 8, 128, 128]);  div = None
        view_18 = torch.ops.aten.view.default(expand_7, [16, 128, 128]);  expand_7 = None
        expand_8 = torch.ops.aten.expand.default(view_14, [2, 8, 128, 64]);  view_14 = None
        view_19 = torch.ops.aten.view.default(expand_8, [16, 128, 64]);  expand_8 = None
        bmm_1 = torch.ops.aten.bmm.default(view_18, view_19);  view_18 = view_19 = None
        view_20 = torch.ops.aten.view.default(bmm_1, [2, 8, 128, 64]);  bmm_1 = None
        permute_8 = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3]);  view_20 = None
        clone_4 = torch.ops.aten.clone.default(permute_8, memory_format = torch.contiguous_format);  permute_8 = None
        view_21 = torch.ops.aten.view.default(clone_4, [2, 128, 512]);  clone_4 = None
        permute_9 = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        view_22 = torch.ops.aten.view.default(view_21, [256, 512]);  view_21 = None
        mm_3 = torch.ops.aten.mm.default(view_22, permute_9);  view_22 = permute_9 = None
        view_23 = torch.ops.aten.view.default(mm_3, [2, 128, 512]);  mm_3 = None
        return (view_23,)

def load_args(reader):
    buf0 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf0, (2, 128, 512), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf1, (32,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf2, (512, 512), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf3, (256, 512), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf4, (256, 512), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf5, (512, 512), is_leaf=True)  # arg5_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
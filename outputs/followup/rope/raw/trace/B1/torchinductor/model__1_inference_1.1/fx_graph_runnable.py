
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/followup/rope/cache/tmpr8bv_6st'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/followup/rope/cache/tmpr8bv_6st/triton'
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
torch._inductor.config.compile_threads = 2
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/followup/rope/raw/trace/B1'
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
        self.register_buffer('_tensor_constant0', tensor([-1], device='cuda:0').to("cuda:0"))



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1):
        embedding = torch.ops.aten.embedding.default(arg1_1, arg0_1);  arg0_1 = None
        slice_1 = torch.ops.aten.slice.Tensor(arg2_1, 0, 0, 128);  arg2_1 = None
        slice_2 = torch.ops.aten.slice.Tensor(arg3_1, 0, 0, 128);  arg3_1 = None
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(embedding, 2)
        mean = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        mul = torch.ops.aten.mul.Tensor(embedding, rsqrt);  rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg4_1);  mul = arg4_1 = None
        permute = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        view = torch.ops.aten.view.default(mul_1, [256, 288])
        mm = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1 = torch.ops.aten.view.default(mm, [2, 128, 288]);  mm = None
        permute_1 = torch.ops.aten.permute.default(arg6_1, [1, 0]);  arg6_1 = None
        view_2 = torch.ops.aten.view.default(mul_1, [256, 288])
        mm_1 = torch.ops.aten.mm.default(view_2, permute_1);  view_2 = permute_1 = None
        view_3 = torch.ops.aten.view.default(mm_1, [2, 128, 288]);  mm_1 = None
        permute_2 = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        view_4 = torch.ops.aten.view.default(mul_1, [256, 288]);  mul_1 = None
        mm_2 = torch.ops.aten.mm.default(view_4, permute_2);  view_4 = permute_2 = None
        view_5 = torch.ops.aten.view.default(mm_2, [2, 128, 288]);  mm_2 = None
        view_6 = torch.ops.aten.view.default(view_1, [2, 128, 6, 48]);  view_1 = None
        view_7 = torch.ops.aten.view.default(view_3, [2, 128, 6, 48]);  view_3 = None
        view_8 = torch.ops.aten.view.default(view_5, [2, 128, 6, 48]);  view_5 = None
        view_9 = torch.ops.aten.view.default(view_6, [2, 128, 6, 24, 2]);  view_6 = None
        unbind = torch.ops.aten.unbind.int(view_9, -1)
        getitem = unbind[0]
        getitem_1 = unbind[1];  unbind = None
        neg = torch.ops.aten.neg.default(getitem_1);  getitem_1 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(neg, 4);  neg = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(getitem, 4);  getitem = None
        cat = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_10 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24, 1])
        view_11 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24, 1])
        mul_2 = torch.ops.aten.mul.Tensor(view_9, view_10);  view_9 = view_10 = None
        mul_3 = torch.ops.aten.mul.Tensor(cat, view_11);  cat = view_11 = None
        add_1 = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        view_12 = torch.ops.aten.view.default(add_1, [2, 128, 6, 48]);  add_1 = None
        view_13 = torch.ops.aten.view.default(view_7, [2, 128, 6, 24, 2]);  view_7 = None
        unbind_1 = torch.ops.aten.unbind.int(view_13, -1)
        getitem_2 = unbind_1[0]
        getitem_3 = unbind_1[1];  unbind_1 = None
        neg_1 = torch.ops.aten.neg.default(getitem_3);  getitem_3 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(neg_1, 4);  neg_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(getitem_2, 4);  getitem_2 = None
        cat_1 = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_14 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24, 1])
        view_15 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24, 1])
        mul_4 = torch.ops.aten.mul.Tensor(view_13, view_14);  view_13 = view_14 = None
        mul_5 = torch.ops.aten.mul.Tensor(cat_1, view_15);  cat_1 = view_15 = None
        add_2 = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        view_16 = torch.ops.aten.view.default(add_2, [2, 128, 6, 48]);  add_2 = None
        permute_3 = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None
        permute_4 = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3]);  view_16 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_3, permute_4, permute_5, None, False, 0.0, True);  permute_3 = permute_4 = permute_5 = None
        getitem_4 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        view_17 = torch.ops.aten.view.default(permute_6, [2, 128, -1]);  permute_6 = None
        permute_7 = torch.ops.aten.permute.default(arg8_1, [1, 0]);  arg8_1 = None
        view_18 = torch.ops.aten.view.default(view_17, [256, 288]);  view_17 = None
        mm_3 = torch.ops.aten.mm.default(view_18, permute_7);  view_18 = permute_7 = None
        view_19 = torch.ops.aten.view.default(mm_3, [2, 128, 288]);  mm_3 = None
        add_3 = torch.ops.aten.add.Tensor(embedding, view_19);  embedding = view_19 = None
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(add_3, 2)
        mean_1 = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None
        add_4 = torch.ops.aten.add.Tensor(mean_1, 1e-05);  mean_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_6 = torch.ops.aten.mul.Tensor(add_3, rsqrt_1);  rsqrt_1 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_6, arg9_1);  mul_6 = arg9_1 = None
        permute_8 = torch.ops.aten.permute.default(arg10_1, [1, 0]);  arg10_1 = None
        view_20 = torch.ops.aten.view.default(mul_7, [256, 288])
        mm_4 = torch.ops.aten.mm.default(view_20, permute_8);  view_20 = permute_8 = None
        view_21 = torch.ops.aten.view.default(mm_4, [2, 128, 768]);  mm_4 = None
        neg_2 = torch.ops.aten.neg.default(view_21)
        exp = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_5 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div = torch.ops.aten.div.Tensor(view_21, add_5);  view_21 = add_5 = None
        permute_9 = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        view_22 = torch.ops.aten.view.default(mul_7, [256, 288]);  mul_7 = None
        mm_5 = torch.ops.aten.mm.default(view_22, permute_9);  view_22 = permute_9 = None
        view_23 = torch.ops.aten.view.default(mm_5, [2, 128, 768]);  mm_5 = None
        mul_8 = torch.ops.aten.mul.Tensor(div, view_23);  div = view_23 = None
        permute_10 = torch.ops.aten.permute.default(arg12_1, [1, 0]);  arg12_1 = None
        view_24 = torch.ops.aten.view.default(mul_8, [256, 768]);  mul_8 = None
        mm_6 = torch.ops.aten.mm.default(view_24, permute_10);  view_24 = permute_10 = None
        view_25 = torch.ops.aten.view.default(mm_6, [2, 128, 288]);  mm_6 = None
        add_6 = torch.ops.aten.add.Tensor(add_3, view_25);  add_3 = view_25 = None
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(add_6, 2)
        mean_2 = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None
        add_7 = torch.ops.aten.add.Tensor(mean_2, 1e-05);  mean_2 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_9 = torch.ops.aten.mul.Tensor(add_6, rsqrt_2);  rsqrt_2 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg13_1);  mul_9 = arg13_1 = None
        permute_11 = torch.ops.aten.permute.default(arg14_1, [1, 0]);  arg14_1 = None
        view_26 = torch.ops.aten.view.default(mul_10, [256, 288])
        mm_7 = torch.ops.aten.mm.default(view_26, permute_11);  view_26 = permute_11 = None
        view_27 = torch.ops.aten.view.default(mm_7, [2, 128, 288]);  mm_7 = None
        permute_12 = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        view_28 = torch.ops.aten.view.default(mul_10, [256, 288])
        mm_8 = torch.ops.aten.mm.default(view_28, permute_12);  view_28 = permute_12 = None
        view_29 = torch.ops.aten.view.default(mm_8, [2, 128, 288]);  mm_8 = None
        permute_13 = torch.ops.aten.permute.default(arg16_1, [1, 0]);  arg16_1 = None
        view_30 = torch.ops.aten.view.default(mul_10, [256, 288]);  mul_10 = None
        mm_9 = torch.ops.aten.mm.default(view_30, permute_13);  view_30 = permute_13 = None
        view_31 = torch.ops.aten.view.default(mm_9, [2, 128, 288]);  mm_9 = None
        view_32 = torch.ops.aten.view.default(view_27, [2, 128, 6, 48]);  view_27 = None
        view_33 = torch.ops.aten.view.default(view_29, [2, 128, 6, 48]);  view_29 = None
        view_34 = torch.ops.aten.view.default(view_31, [2, 128, 6, 48]);  view_31 = None
        view_35 = torch.ops.aten.view.default(view_32, [2, 128, 6, -1, 2]);  view_32 = None
        unbind_2 = torch.ops.aten.unbind.int(view_35, -1);  view_35 = None
        getitem_8 = unbind_2[0]
        getitem_9 = unbind_2[1];  unbind_2 = None
        view_36 = torch.ops.aten.view.default(view_33, [2, 128, 6, -1, 2]);  view_33 = None
        unbind_3 = torch.ops.aten.unbind.int(view_36, -1);  view_36 = None
        getitem_10 = unbind_3[0]
        getitem_11 = unbind_3[1];  unbind_3 = None
        view_37 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24])
        view_38 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24])
        mul_11 = torch.ops.aten.mul.Tensor(getitem_8, view_37)
        mul_12 = torch.ops.aten.mul.Tensor(getitem_9, view_38)
        sub = torch.ops.aten.sub.Tensor(mul_11, mul_12);  mul_11 = mul_12 = None
        mul_13 = torch.ops.aten.mul.Tensor(getitem_8, view_38);  getitem_8 = None
        mul_14 = torch.ops.aten.mul.Tensor(getitem_9, view_37);  getitem_9 = None
        add_8 = torch.ops.aten.add.Tensor(mul_13, mul_14);  mul_13 = mul_14 = None
        mul_15 = torch.ops.aten.mul.Tensor(getitem_10, view_37)
        mul_16 = torch.ops.aten.mul.Tensor(getitem_11, view_38)
        sub_1 = torch.ops.aten.sub.Tensor(mul_15, mul_16);  mul_15 = mul_16 = None
        mul_17 = torch.ops.aten.mul.Tensor(getitem_10, view_38);  getitem_10 = view_38 = None
        mul_18 = torch.ops.aten.mul.Tensor(getitem_11, view_37);  getitem_11 = view_37 = None
        add_9 = torch.ops.aten.add.Tensor(mul_17, mul_18);  mul_17 = mul_18 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(sub, 4);  sub = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(add_8, 4);  add_8 = None
        cat_2 = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5], -1);  unsqueeze_4 = unsqueeze_5 = None
        view_39 = torch.ops.aten.view.default(cat_2, [2, 128, 6, 48]);  cat_2 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(sub_1, 4);  sub_1 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(add_9, 4);  add_9 = None
        cat_3 = torch.ops.aten.cat.default([unsqueeze_6, unsqueeze_7], -1);  unsqueeze_6 = unsqueeze_7 = None
        view_40 = torch.ops.aten.view.default(cat_3, [2, 128, 6, 48]);  cat_3 = None
        permute_14 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        permute_15 = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None
        permute_16 = torch.ops.aten.permute.default(view_34, [0, 2, 1, 3]);  view_34 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, permute_15, permute_16, None, False, 0.0, True);  permute_14 = permute_15 = permute_16 = None
        getitem_12 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_17 = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None
        view_41 = torch.ops.aten.view.default(permute_17, [2, 128, -1]);  permute_17 = None
        permute_18 = torch.ops.aten.permute.default(arg17_1, [1, 0]);  arg17_1 = None
        view_42 = torch.ops.aten.view.default(view_41, [256, 288]);  view_41 = None
        mm_10 = torch.ops.aten.mm.default(view_42, permute_18);  view_42 = permute_18 = None
        view_43 = torch.ops.aten.view.default(mm_10, [2, 128, 288]);  mm_10 = None
        add_10 = torch.ops.aten.add.Tensor(add_6, view_43);  add_6 = view_43 = None
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(add_10, 2)
        mean_3 = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None
        add_11 = torch.ops.aten.add.Tensor(mean_3, 1e-05);  mean_3 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_19 = torch.ops.aten.mul.Tensor(add_10, rsqrt_3);  rsqrt_3 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, arg18_1);  mul_19 = arg18_1 = None
        permute_19 = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        view_44 = torch.ops.aten.view.default(mul_20, [256, 288])
        mm_11 = torch.ops.aten.mm.default(view_44, permute_19);  view_44 = permute_19 = None
        view_45 = torch.ops.aten.view.default(mm_11, [2, 128, 768]);  mm_11 = None
        neg_3 = torch.ops.aten.neg.default(view_45)
        exp_1 = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_12 = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1 = torch.ops.aten.div.Tensor(view_45, add_12);  view_45 = add_12 = None
        permute_20 = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        view_46 = torch.ops.aten.view.default(mul_20, [256, 288]);  mul_20 = None
        mm_12 = torch.ops.aten.mm.default(view_46, permute_20);  view_46 = permute_20 = None
        view_47 = torch.ops.aten.view.default(mm_12, [2, 128, 768]);  mm_12 = None
        mul_21 = torch.ops.aten.mul.Tensor(div_1, view_47);  div_1 = view_47 = None
        permute_21 = torch.ops.aten.permute.default(arg21_1, [1, 0]);  arg21_1 = None
        view_48 = torch.ops.aten.view.default(mul_21, [256, 768]);  mul_21 = None
        mm_13 = torch.ops.aten.mm.default(view_48, permute_21);  view_48 = permute_21 = None
        view_49 = torch.ops.aten.view.default(mm_13, [2, 128, 288]);  mm_13 = None
        add_13 = torch.ops.aten.add.Tensor(add_10, view_49);  add_10 = view_49 = None
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(add_13, 2)
        mean_4 = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None
        add_14 = torch.ops.aten.add.Tensor(mean_4, 1e-05);  mean_4 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_13, rsqrt_4);  rsqrt_4 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, arg22_1);  mul_22 = arg22_1 = None
        permute_22 = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        view_50 = torch.ops.aten.view.default(mul_23, [256, 288])
        mm_14 = torch.ops.aten.mm.default(view_50, permute_22);  view_50 = permute_22 = None
        view_51 = torch.ops.aten.view.default(mm_14, [2, 128, 288]);  mm_14 = None
        permute_23 = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        view_52 = torch.ops.aten.view.default(mul_23, [256, 288])
        mm_15 = torch.ops.aten.mm.default(view_52, permute_23);  view_52 = permute_23 = None
        view_53 = torch.ops.aten.view.default(mm_15, [2, 128, 288]);  mm_15 = None
        permute_24 = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        view_54 = torch.ops.aten.view.default(mul_23, [256, 288]);  mul_23 = None
        mm_16 = torch.ops.aten.mm.default(view_54, permute_24);  view_54 = permute_24 = None
        view_55 = torch.ops.aten.view.default(mm_16, [2, 128, 288]);  mm_16 = None
        view_56 = torch.ops.aten.view.default(view_51, [2, 128, 6, 48]);  view_51 = None
        view_57 = torch.ops.aten.view.default(view_53, [2, 128, 6, 48]);  view_53 = None
        view_58 = torch.ops.aten.view.default(view_55, [2, 128, 6, 48]);  view_55 = None
        view_59 = torch.ops.aten.view.default(view_56, [2, 128, 6, -1, 2]);  view_56 = None
        unbind_4 = torch.ops.aten.unbind.int(view_59, -1);  view_59 = None
        getitem_16 = unbind_4[0]
        getitem_17 = unbind_4[1];  unbind_4 = None
        view_60 = torch.ops.aten.view.default(view_57, [2, 128, 6, -1, 2]);  view_57 = None
        unbind_5 = torch.ops.aten.unbind.int(view_60, -1);  view_60 = None
        getitem_18 = unbind_5[0]
        getitem_19 = unbind_5[1];  unbind_5 = None
        view_61 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24])
        view_62 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24])
        mul_24 = torch.ops.aten.mul.Tensor(getitem_16, view_61)
        mul_25 = torch.ops.aten.mul.Tensor(getitem_17, view_62)
        sub_2 = torch.ops.aten.sub.Tensor(mul_24, mul_25);  mul_24 = mul_25 = None
        mul_26 = torch.ops.aten.mul.Tensor(getitem_16, view_62);  getitem_16 = None
        mul_27 = torch.ops.aten.mul.Tensor(getitem_17, view_61);  getitem_17 = None
        add_15 = torch.ops.aten.add.Tensor(mul_26, mul_27);  mul_26 = mul_27 = None
        mul_28 = torch.ops.aten.mul.Tensor(getitem_18, view_61)
        mul_29 = torch.ops.aten.mul.Tensor(getitem_19, view_62)
        sub_3 = torch.ops.aten.sub.Tensor(mul_28, mul_29);  mul_28 = mul_29 = None
        mul_30 = torch.ops.aten.mul.Tensor(getitem_18, view_62);  getitem_18 = view_62 = None
        mul_31 = torch.ops.aten.mul.Tensor(getitem_19, view_61);  getitem_19 = view_61 = None
        add_16 = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(sub_2, 4);  sub_2 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(add_15, 4);  add_15 = None
        cat_4 = torch.ops.aten.cat.default([unsqueeze_8, unsqueeze_9], -1);  unsqueeze_8 = unsqueeze_9 = None
        view_63 = torch.ops.aten.view.default(cat_4, [2, 128, 6, 48]);  cat_4 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(sub_3, 4);  sub_3 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(add_16, 4);  add_16 = None
        cat_5 = torch.ops.aten.cat.default([unsqueeze_10, unsqueeze_11], -1);  unsqueeze_10 = unsqueeze_11 = None
        view_64 = torch.ops.aten.view.default(cat_5, [2, 128, 6, 48]);  cat_5 = None
        permute_25 = torch.ops.aten.permute.default(view_63, [0, 2, 1, 3]);  view_63 = None
        permute_26 = torch.ops.aten.permute.default(view_64, [0, 2, 1, 3]);  view_64 = None
        permute_27 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_25, permute_26, permute_27, None, False, 0.0, True);  permute_25 = permute_26 = permute_27 = None
        getitem_20 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_28 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_65 = torch.ops.aten.view.default(permute_28, [2, 128, -1]);  permute_28 = None
        permute_29 = torch.ops.aten.permute.default(arg26_1, [1, 0]);  arg26_1 = None
        view_66 = torch.ops.aten.view.default(view_65, [256, 288]);  view_65 = None
        mm_17 = torch.ops.aten.mm.default(view_66, permute_29);  view_66 = permute_29 = None
        view_67 = torch.ops.aten.view.default(mm_17, [2, 128, 288]);  mm_17 = None
        add_17 = torch.ops.aten.add.Tensor(add_13, view_67);  add_13 = view_67 = None
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(add_17, 2)
        mean_5 = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None
        add_18 = torch.ops.aten.add.Tensor(mean_5, 1e-05);  mean_5 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_32 = torch.ops.aten.mul.Tensor(add_17, rsqrt_5);  rsqrt_5 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg27_1);  mul_32 = arg27_1 = None
        permute_30 = torch.ops.aten.permute.default(arg28_1, [1, 0]);  arg28_1 = None
        view_68 = torch.ops.aten.view.default(mul_33, [256, 288])
        mm_18 = torch.ops.aten.mm.default(view_68, permute_30);  view_68 = permute_30 = None
        view_69 = torch.ops.aten.view.default(mm_18, [2, 128, 768]);  mm_18 = None
        neg_4 = torch.ops.aten.neg.default(view_69)
        exp_2 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_19 = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2 = torch.ops.aten.div.Tensor(view_69, add_19);  view_69 = add_19 = None
        permute_31 = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        view_70 = torch.ops.aten.view.default(mul_33, [256, 288]);  mul_33 = None
        mm_19 = torch.ops.aten.mm.default(view_70, permute_31);  view_70 = permute_31 = None
        view_71 = torch.ops.aten.view.default(mm_19, [2, 128, 768]);  mm_19 = None
        mul_34 = torch.ops.aten.mul.Tensor(div_2, view_71);  div_2 = view_71 = None
        permute_32 = torch.ops.aten.permute.default(arg30_1, [1, 0]);  arg30_1 = None
        view_72 = torch.ops.aten.view.default(mul_34, [256, 768]);  mul_34 = None
        mm_20 = torch.ops.aten.mm.default(view_72, permute_32);  view_72 = permute_32 = None
        view_73 = torch.ops.aten.view.default(mm_20, [2, 128, 288]);  mm_20 = None
        add_20 = torch.ops.aten.add.Tensor(add_17, view_73);  add_17 = view_73 = None
        pow_7 = torch.ops.aten.pow.Tensor_Scalar(add_20, 2)
        mean_6 = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None
        add_21 = torch.ops.aten.add.Tensor(mean_6, 1e-05);  mean_6 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_35 = torch.ops.aten.mul.Tensor(add_20, rsqrt_6);  rsqrt_6 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg31_1);  mul_35 = arg31_1 = None
        permute_33 = torch.ops.aten.permute.default(arg32_1, [1, 0]);  arg32_1 = None
        view_74 = torch.ops.aten.view.default(mul_36, [256, 288])
        mm_21 = torch.ops.aten.mm.default(view_74, permute_33);  view_74 = permute_33 = None
        view_75 = torch.ops.aten.view.default(mm_21, [2, 128, 288]);  mm_21 = None
        permute_34 = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        view_76 = torch.ops.aten.view.default(mul_36, [256, 288])
        mm_22 = torch.ops.aten.mm.default(view_76, permute_34);  view_76 = permute_34 = None
        view_77 = torch.ops.aten.view.default(mm_22, [2, 128, 288]);  mm_22 = None
        permute_35 = torch.ops.aten.permute.default(arg34_1, [1, 0]);  arg34_1 = None
        view_78 = torch.ops.aten.view.default(mul_36, [256, 288]);  mul_36 = None
        mm_23 = torch.ops.aten.mm.default(view_78, permute_35);  view_78 = permute_35 = None
        view_79 = torch.ops.aten.view.default(mm_23, [2, 128, 288]);  mm_23 = None
        view_80 = torch.ops.aten.view.default(view_75, [2, 128, 6, 48]);  view_75 = None
        view_81 = torch.ops.aten.view.default(view_77, [2, 128, 6, 48]);  view_77 = None
        view_82 = torch.ops.aten.view.default(view_79, [2, 128, 6, 48]);  view_79 = None
        view_83 = torch.ops.aten.view.default(view_80, [2, 128, 6, -1, 2]);  view_80 = None
        unbind_6 = torch.ops.aten.unbind.int(view_83, -1);  view_83 = None
        getitem_24 = unbind_6[0]
        getitem_25 = unbind_6[1];  unbind_6 = None
        view_84 = torch.ops.aten.view.default(view_81, [2, 128, 6, -1, 2]);  view_81 = None
        unbind_7 = torch.ops.aten.unbind.int(view_84, -1);  view_84 = None
        getitem_26 = unbind_7[0]
        getitem_27 = unbind_7[1];  unbind_7 = None
        view_85 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24])
        view_86 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24])
        mul_37 = torch.ops.aten.mul.Tensor(getitem_24, view_85)
        mul_38 = torch.ops.aten.mul.Tensor(getitem_25, view_86)
        sub_4 = torch.ops.aten.sub.Tensor(mul_37, mul_38);  mul_37 = mul_38 = None
        mul_39 = torch.ops.aten.mul.Tensor(getitem_24, view_86);  getitem_24 = None
        mul_40 = torch.ops.aten.mul.Tensor(getitem_25, view_85);  getitem_25 = None
        add_22 = torch.ops.aten.add.Tensor(mul_39, mul_40);  mul_39 = mul_40 = None
        mul_41 = torch.ops.aten.mul.Tensor(getitem_26, view_85)
        mul_42 = torch.ops.aten.mul.Tensor(getitem_27, view_86)
        sub_5 = torch.ops.aten.sub.Tensor(mul_41, mul_42);  mul_41 = mul_42 = None
        mul_43 = torch.ops.aten.mul.Tensor(getitem_26, view_86);  getitem_26 = view_86 = None
        mul_44 = torch.ops.aten.mul.Tensor(getitem_27, view_85);  getitem_27 = view_85 = None
        add_23 = torch.ops.aten.add.Tensor(mul_43, mul_44);  mul_43 = mul_44 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(sub_4, 4);  sub_4 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(add_22, 4);  add_22 = None
        cat_6 = torch.ops.aten.cat.default([unsqueeze_12, unsqueeze_13], -1);  unsqueeze_12 = unsqueeze_13 = None
        view_87 = torch.ops.aten.view.default(cat_6, [2, 128, 6, 48]);  cat_6 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(sub_5, 4);  sub_5 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(add_23, 4);  add_23 = None
        cat_7 = torch.ops.aten.cat.default([unsqueeze_14, unsqueeze_15], -1);  unsqueeze_14 = unsqueeze_15 = None
        view_88 = torch.ops.aten.view.default(cat_7, [2, 128, 6, 48]);  cat_7 = None
        permute_36 = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None
        permute_37 = torch.ops.aten.permute.default(view_88, [0, 2, 1, 3]);  view_88 = None
        permute_38 = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_36, permute_37, permute_38, None, False, 0.0, True);  permute_36 = permute_37 = permute_38 = None
        getitem_28 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_39 = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None
        view_89 = torch.ops.aten.view.default(permute_39, [2, 128, -1]);  permute_39 = None
        permute_40 = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        view_90 = torch.ops.aten.view.default(view_89, [256, 288]);  view_89 = None
        mm_24 = torch.ops.aten.mm.default(view_90, permute_40);  view_90 = permute_40 = None
        view_91 = torch.ops.aten.view.default(mm_24, [2, 128, 288]);  mm_24 = None
        add_24 = torch.ops.aten.add.Tensor(add_20, view_91);  add_20 = view_91 = None
        pow_8 = torch.ops.aten.pow.Tensor_Scalar(add_24, 2)
        mean_7 = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None
        add_25 = torch.ops.aten.add.Tensor(mean_7, 1e-05);  mean_7 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_45 = torch.ops.aten.mul.Tensor(add_24, rsqrt_7);  rsqrt_7 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_45, arg36_1);  mul_45 = arg36_1 = None
        permute_41 = torch.ops.aten.permute.default(arg37_1, [1, 0]);  arg37_1 = None
        view_92 = torch.ops.aten.view.default(mul_46, [256, 288])
        mm_25 = torch.ops.aten.mm.default(view_92, permute_41);  view_92 = permute_41 = None
        view_93 = torch.ops.aten.view.default(mm_25, [2, 128, 768]);  mm_25 = None
        neg_5 = torch.ops.aten.neg.default(view_93)
        exp_3 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_26 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(view_93, add_26);  view_93 = add_26 = None
        permute_42 = torch.ops.aten.permute.default(arg38_1, [1, 0]);  arg38_1 = None
        view_94 = torch.ops.aten.view.default(mul_46, [256, 288]);  mul_46 = None
        mm_26 = torch.ops.aten.mm.default(view_94, permute_42);  view_94 = permute_42 = None
        view_95 = torch.ops.aten.view.default(mm_26, [2, 128, 768]);  mm_26 = None
        mul_47 = torch.ops.aten.mul.Tensor(div_3, view_95);  div_3 = view_95 = None
        permute_43 = torch.ops.aten.permute.default(arg39_1, [1, 0]);  arg39_1 = None
        view_96 = torch.ops.aten.view.default(mul_47, [256, 768]);  mul_47 = None
        mm_27 = torch.ops.aten.mm.default(view_96, permute_43);  view_96 = permute_43 = None
        view_97 = torch.ops.aten.view.default(mm_27, [2, 128, 288]);  mm_27 = None
        add_27 = torch.ops.aten.add.Tensor(add_24, view_97);  add_24 = view_97 = None
        pow_9 = torch.ops.aten.pow.Tensor_Scalar(add_27, 2)
        mean_8 = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None
        add_28 = torch.ops.aten.add.Tensor(mean_8, 1e-05);  mean_8 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_48 = torch.ops.aten.mul.Tensor(add_27, rsqrt_8);  rsqrt_8 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg40_1);  mul_48 = arg40_1 = None
        permute_44 = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        view_98 = torch.ops.aten.view.default(mul_49, [256, 288])
        mm_28 = torch.ops.aten.mm.default(view_98, permute_44);  view_98 = permute_44 = None
        view_99 = torch.ops.aten.view.default(mm_28, [2, 128, 288]);  mm_28 = None
        permute_45 = torch.ops.aten.permute.default(arg42_1, [1, 0]);  arg42_1 = None
        view_100 = torch.ops.aten.view.default(mul_49, [256, 288])
        mm_29 = torch.ops.aten.mm.default(view_100, permute_45);  view_100 = permute_45 = None
        view_101 = torch.ops.aten.view.default(mm_29, [2, 128, 288]);  mm_29 = None
        permute_46 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        view_102 = torch.ops.aten.view.default(mul_49, [256, 288]);  mul_49 = None
        mm_30 = torch.ops.aten.mm.default(view_102, permute_46);  view_102 = permute_46 = None
        view_103 = torch.ops.aten.view.default(mm_30, [2, 128, 288]);  mm_30 = None
        view_104 = torch.ops.aten.view.default(view_99, [2, 128, 6, 48]);  view_99 = None
        view_105 = torch.ops.aten.view.default(view_101, [2, 128, 6, 48]);  view_101 = None
        view_106 = torch.ops.aten.view.default(view_103, [2, 128, 6, 48]);  view_103 = None
        view_107 = torch.ops.aten.view.default(view_104, [2, 128, 6, -1, 2]);  view_104 = None
        unbind_8 = torch.ops.aten.unbind.int(view_107, -1);  view_107 = None
        getitem_32 = unbind_8[0]
        getitem_33 = unbind_8[1];  unbind_8 = None
        view_108 = torch.ops.aten.view.default(view_105, [2, 128, 6, -1, 2]);  view_105 = None
        unbind_9 = torch.ops.aten.unbind.int(view_108, -1);  view_108 = None
        getitem_34 = unbind_9[0]
        getitem_35 = unbind_9[1];  unbind_9 = None
        view_109 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24])
        view_110 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24])
        mul_50 = torch.ops.aten.mul.Tensor(getitem_32, view_109)
        mul_51 = torch.ops.aten.mul.Tensor(getitem_33, view_110)
        sub_6 = torch.ops.aten.sub.Tensor(mul_50, mul_51);  mul_50 = mul_51 = None
        mul_52 = torch.ops.aten.mul.Tensor(getitem_32, view_110);  getitem_32 = None
        mul_53 = torch.ops.aten.mul.Tensor(getitem_33, view_109);  getitem_33 = None
        add_29 = torch.ops.aten.add.Tensor(mul_52, mul_53);  mul_52 = mul_53 = None
        mul_54 = torch.ops.aten.mul.Tensor(getitem_34, view_109)
        mul_55 = torch.ops.aten.mul.Tensor(getitem_35, view_110)
        sub_7 = torch.ops.aten.sub.Tensor(mul_54, mul_55);  mul_54 = mul_55 = None
        mul_56 = torch.ops.aten.mul.Tensor(getitem_34, view_110);  getitem_34 = view_110 = None
        mul_57 = torch.ops.aten.mul.Tensor(getitem_35, view_109);  getitem_35 = view_109 = None
        add_30 = torch.ops.aten.add.Tensor(mul_56, mul_57);  mul_56 = mul_57 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(sub_6, 4);  sub_6 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(add_29, 4);  add_29 = None
        cat_8 = torch.ops.aten.cat.default([unsqueeze_16, unsqueeze_17], -1);  unsqueeze_16 = unsqueeze_17 = None
        view_111 = torch.ops.aten.view.default(cat_8, [2, 128, 6, 48]);  cat_8 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(sub_7, 4);  sub_7 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(add_30, 4);  add_30 = None
        cat_9 = torch.ops.aten.cat.default([unsqueeze_18, unsqueeze_19], -1);  unsqueeze_18 = unsqueeze_19 = None
        view_112 = torch.ops.aten.view.default(cat_9, [2, 128, 6, 48]);  cat_9 = None
        permute_47 = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None
        permute_48 = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None
        permute_49 = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_47, permute_48, permute_49, None, False, 0.0, True);  permute_47 = permute_48 = permute_49 = None
        getitem_36 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_50 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_113 = torch.ops.aten.view.default(permute_50, [2, 128, -1]);  permute_50 = None
        permute_51 = torch.ops.aten.permute.default(arg44_1, [1, 0]);  arg44_1 = None
        view_114 = torch.ops.aten.view.default(view_113, [256, 288]);  view_113 = None
        mm_31 = torch.ops.aten.mm.default(view_114, permute_51);  view_114 = permute_51 = None
        view_115 = torch.ops.aten.view.default(mm_31, [2, 128, 288]);  mm_31 = None
        add_31 = torch.ops.aten.add.Tensor(add_27, view_115);  add_27 = view_115 = None
        pow_10 = torch.ops.aten.pow.Tensor_Scalar(add_31, 2)
        mean_9 = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None
        add_32 = torch.ops.aten.add.Tensor(mean_9, 1e-05);  mean_9 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        mul_58 = torch.ops.aten.mul.Tensor(add_31, rsqrt_9);  rsqrt_9 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg45_1);  mul_58 = arg45_1 = None
        permute_52 = torch.ops.aten.permute.default(arg46_1, [1, 0]);  arg46_1 = None
        view_116 = torch.ops.aten.view.default(mul_59, [256, 288])
        mm_32 = torch.ops.aten.mm.default(view_116, permute_52);  view_116 = permute_52 = None
        view_117 = torch.ops.aten.view.default(mm_32, [2, 128, 768]);  mm_32 = None
        neg_6 = torch.ops.aten.neg.default(view_117)
        exp_4 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_33 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(view_117, add_33);  view_117 = add_33 = None
        permute_53 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        view_118 = torch.ops.aten.view.default(mul_59, [256, 288]);  mul_59 = None
        mm_33 = torch.ops.aten.mm.default(view_118, permute_53);  view_118 = permute_53 = None
        view_119 = torch.ops.aten.view.default(mm_33, [2, 128, 768]);  mm_33 = None
        mul_60 = torch.ops.aten.mul.Tensor(div_4, view_119);  div_4 = view_119 = None
        permute_54 = torch.ops.aten.permute.default(arg48_1, [1, 0]);  arg48_1 = None
        view_120 = torch.ops.aten.view.default(mul_60, [256, 768]);  mul_60 = None
        mm_34 = torch.ops.aten.mm.default(view_120, permute_54);  view_120 = permute_54 = None
        view_121 = torch.ops.aten.view.default(mm_34, [2, 128, 288]);  mm_34 = None
        add_34 = torch.ops.aten.add.Tensor(add_31, view_121);  add_31 = view_121 = None
        pow_11 = torch.ops.aten.pow.Tensor_Scalar(add_34, 2)
        mean_10 = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None
        add_35 = torch.ops.aten.add.Tensor(mean_10, 1e-05);  mean_10 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_61 = torch.ops.aten.mul.Tensor(add_34, rsqrt_10);  rsqrt_10 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, arg49_1);  mul_61 = arg49_1 = None
        permute_55 = torch.ops.aten.permute.default(arg50_1, [1, 0]);  arg50_1 = None
        view_122 = torch.ops.aten.view.default(mul_62, [256, 288])
        mm_35 = torch.ops.aten.mm.default(view_122, permute_55);  view_122 = permute_55 = None
        view_123 = torch.ops.aten.view.default(mm_35, [2, 128, 288]);  mm_35 = None
        permute_56 = torch.ops.aten.permute.default(arg51_1, [1, 0]);  arg51_1 = None
        view_124 = torch.ops.aten.view.default(mul_62, [256, 288])
        mm_36 = torch.ops.aten.mm.default(view_124, permute_56);  view_124 = permute_56 = None
        view_125 = torch.ops.aten.view.default(mm_36, [2, 128, 288]);  mm_36 = None
        permute_57 = torch.ops.aten.permute.default(arg52_1, [1, 0]);  arg52_1 = None
        view_126 = torch.ops.aten.view.default(mul_62, [256, 288]);  mul_62 = None
        mm_37 = torch.ops.aten.mm.default(view_126, permute_57);  view_126 = permute_57 = None
        view_127 = torch.ops.aten.view.default(mm_37, [2, 128, 288]);  mm_37 = None
        view_128 = torch.ops.aten.view.default(view_123, [2, 128, 6, 48]);  view_123 = None
        view_129 = torch.ops.aten.view.default(view_125, [2, 128, 6, 48]);  view_125 = None
        view_130 = torch.ops.aten.view.default(view_127, [2, 128, 6, 48]);  view_127 = None
        view_131 = torch.ops.aten.view.default(view_128, [2, 128, 6, -1, 2]);  view_128 = None
        unbind_10 = torch.ops.aten.unbind.int(view_131, -1);  view_131 = None
        getitem_40 = unbind_10[0]
        getitem_41 = unbind_10[1];  unbind_10 = None
        view_132 = torch.ops.aten.view.default(view_129, [2, 128, 6, -1, 2]);  view_129 = None
        unbind_11 = torch.ops.aten.unbind.int(view_132, -1);  view_132 = None
        getitem_42 = unbind_11[0]
        getitem_43 = unbind_11[1];  unbind_11 = None
        view_133 = torch.ops.aten.view.default(slice_1, [1, 128, 1, 24]);  slice_1 = None
        view_134 = torch.ops.aten.view.default(slice_2, [1, 128, 1, 24]);  slice_2 = None
        mul_63 = torch.ops.aten.mul.Tensor(getitem_40, view_133)
        mul_64 = torch.ops.aten.mul.Tensor(getitem_41, view_134)
        sub_8 = torch.ops.aten.sub.Tensor(mul_63, mul_64);  mul_63 = mul_64 = None
        mul_65 = torch.ops.aten.mul.Tensor(getitem_40, view_134);  getitem_40 = None
        mul_66 = torch.ops.aten.mul.Tensor(getitem_41, view_133);  getitem_41 = None
        add_36 = torch.ops.aten.add.Tensor(mul_65, mul_66);  mul_65 = mul_66 = None
        mul_67 = torch.ops.aten.mul.Tensor(getitem_42, view_133)
        mul_68 = torch.ops.aten.mul.Tensor(getitem_43, view_134)
        sub_9 = torch.ops.aten.sub.Tensor(mul_67, mul_68);  mul_67 = mul_68 = None
        mul_69 = torch.ops.aten.mul.Tensor(getitem_42, view_134);  getitem_42 = view_134 = None
        mul_70 = torch.ops.aten.mul.Tensor(getitem_43, view_133);  getitem_43 = view_133 = None
        add_37 = torch.ops.aten.add.Tensor(mul_69, mul_70);  mul_69 = mul_70 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(sub_8, 4);  sub_8 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(add_36, 4);  add_36 = None
        cat_10 = torch.ops.aten.cat.default([unsqueeze_20, unsqueeze_21], -1);  unsqueeze_20 = unsqueeze_21 = None
        view_135 = torch.ops.aten.view.default(cat_10, [2, 128, 6, 48]);  cat_10 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(sub_9, 4);  sub_9 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(add_37, 4);  add_37 = None
        cat_11 = torch.ops.aten.cat.default([unsqueeze_22, unsqueeze_23], -1);  unsqueeze_22 = unsqueeze_23 = None
        view_136 = torch.ops.aten.view.default(cat_11, [2, 128, 6, 48]);  cat_11 = None
        permute_58 = torch.ops.aten.permute.default(view_135, [0, 2, 1, 3]);  view_135 = None
        permute_59 = torch.ops.aten.permute.default(view_136, [0, 2, 1, 3]);  view_136 = None
        permute_60 = torch.ops.aten.permute.default(view_130, [0, 2, 1, 3]);  view_130 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_58, permute_59, permute_60, None, False, 0.0, True);  permute_58 = permute_59 = permute_60 = None
        getitem_44 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_61 = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None
        view_137 = torch.ops.aten.view.default(permute_61, [2, 128, -1]);  permute_61 = None
        permute_62 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        view_138 = torch.ops.aten.view.default(view_137, [256, 288]);  view_137 = None
        mm_38 = torch.ops.aten.mm.default(view_138, permute_62);  view_138 = permute_62 = None
        view_139 = torch.ops.aten.view.default(mm_38, [2, 128, 288]);  mm_38 = None
        add_38 = torch.ops.aten.add.Tensor(add_34, view_139);  add_34 = view_139 = None
        pow_12 = torch.ops.aten.pow.Tensor_Scalar(add_38, 2)
        mean_11 = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None
        add_39 = torch.ops.aten.add.Tensor(mean_11, 1e-05);  mean_11 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_71 = torch.ops.aten.mul.Tensor(add_38, rsqrt_11);  rsqrt_11 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, arg54_1);  mul_71 = arg54_1 = None
        permute_63 = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        view_140 = torch.ops.aten.view.default(mul_72, [256, 288])
        mm_39 = torch.ops.aten.mm.default(view_140, permute_63);  view_140 = permute_63 = None
        view_141 = torch.ops.aten.view.default(mm_39, [2, 128, 768]);  mm_39 = None
        neg_7 = torch.ops.aten.neg.default(view_141)
        exp_5 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_40 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(view_141, add_40);  view_141 = add_40 = None
        permute_64 = torch.ops.aten.permute.default(arg56_1, [1, 0]);  arg56_1 = None
        view_142 = torch.ops.aten.view.default(mul_72, [256, 288]);  mul_72 = None
        mm_40 = torch.ops.aten.mm.default(view_142, permute_64);  view_142 = permute_64 = None
        view_143 = torch.ops.aten.view.default(mm_40, [2, 128, 768]);  mm_40 = None
        mul_73 = torch.ops.aten.mul.Tensor(div_5, view_143);  div_5 = view_143 = None
        permute_65 = torch.ops.aten.permute.default(arg57_1, [1, 0]);  arg57_1 = None
        view_144 = torch.ops.aten.view.default(mul_73, [256, 768]);  mul_73 = None
        mm_41 = torch.ops.aten.mm.default(view_144, permute_65);  view_144 = permute_65 = None
        view_145 = torch.ops.aten.view.default(mm_41, [2, 128, 288]);  mm_41 = None
        add_41 = torch.ops.aten.add.Tensor(add_38, view_145);  add_38 = view_145 = None
        pow_13 = torch.ops.aten.pow.Tensor_Scalar(add_41, 2)
        mean_12 = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None
        add_42 = torch.ops.aten.add.Tensor(mean_12, 1e-05);  mean_12 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_74 = torch.ops.aten.mul.Tensor(add_41, rsqrt_12);  add_41 = rsqrt_12 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, arg58_1);  mul_74 = arg58_1 = None
        _tensor_constant0 = self._tensor_constant0;  _tensor_constant0 = None
        full_default = torch.ops.aten.full.default([1], -1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index = torch.ops.aten.index.Tensor(mul_75, [None, full_default]);  mul_75 = full_default = None
        permute_66 = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        view_146 = torch.ops.aten.view.default(index, [2, 288]);  index = None
        mm_42 = torch.ops.aten.mm.default(view_146, permute_66);  view_146 = permute_66 = None
        view_147 = torch.ops.aten.view.default(mm_42, [2, 1, 32000]);  mm_42 = None
        return (view_147,)

def load_args(reader):
    buf0 = reader.storage(None, 2048, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 128), dtype=torch.int64, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 36864000, device=device(type='cuda', index=0))
    reader.tensor(buf1, (32000, 288), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf2, (256, 24), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf3, (256, 24), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf4, (288,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf5, (288, 288), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf6, (288, 288), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf7, (288, 288), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf8, (288, 288), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf9, (288,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf10, (768, 288), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf11, (768, 288), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf12, (288, 768), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf13, (288,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf14, (288, 288), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf15, (288, 288), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf16, (288, 288), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf17, (288, 288), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf18, (288,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf19, (768, 288), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf20, (768, 288), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf21, (288, 768), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf22, (288,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf23, (288, 288), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf24, (288, 288), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf25, (288, 288), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf26, (288, 288), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf27, (288,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf28, (768, 288), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf29, (768, 288), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf30, (288, 768), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf31, (288,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf32, (288, 288), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf33, (288, 288), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf34, (288, 288), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf35, (288, 288), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf36, (288,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf37, (768, 288), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf38, (768, 288), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf39, (288, 768), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf40, (288,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf41, (288, 288), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf42, (288, 288), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf43, (288, 288), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf44, (288, 288), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf45, (288,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf46, (768, 288), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf47, (768, 288), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf48, (288, 768), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf49, (288,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf50, (288, 288), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf51, (288, 288), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf52, (288, 288), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 331776, device=device(type='cuda', index=0))
    reader.tensor(buf53, (288, 288), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf54, (288,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf55, (768, 288), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf56, (768, 288), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf57, (288, 768), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf58, (288,), is_leaf=True)  # arg58_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
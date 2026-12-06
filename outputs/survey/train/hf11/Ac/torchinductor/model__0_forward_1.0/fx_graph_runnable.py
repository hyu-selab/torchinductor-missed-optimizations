
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/workspace/work/survey/cache'
os.environ['TRITON_CACHE_DIR'] = '/workspace/work/survey/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '3'
os.environ['TORCH_HOME'] = '/workspace/work/survey/torch'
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
torch._inductor.config.fx_graph_cache = False
torch._inductor.config.fx_graph_remote_cache = False
torch._inductor.config.max_autotune = False
torch._inductor.config.freezing = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train/hf11/Ac'
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
torch._functorch.config.enable_remote_autograd_cache = False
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



    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78):
        embedding = torch.ops.aten.embedding.default(primals_2, primals_1);  primals_2 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        expand = torch.ops.aten.expand.default(unsqueeze, [2, -1])
        slice_1 = torch.ops.aten.slice.Tensor(expand, 1, 0, 1)
        sub = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None
        cat = torch.ops.aten.cat.default([sub, expand], -1);  sub = None
        slice_2 = torch.ops.aten.slice.Tensor(cat, -1, 0, 32)
        slice_3 = torch.ops.aten.slice.Tensor(cat, -1, 1, 33);  cat = None
        sub_1 = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None
        ne = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum = torch.ops.aten.cumsum.default(ne, -1);  ne = None
        iota_1 = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(iota_1, 1);  iota_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze, 1)
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(unsqueeze_5, 3)
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_5, 2);  unsqueeze_5 = None
        full_default = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_6])
        index_1 = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_9]);  expand = None
        le = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default, le);  full_default = le = None
        index_2 = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_6]);  unsqueeze_6 = None
        index_3 = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_9]);  cumsum = unsqueeze_3 = unsqueeze_9 = None
        eq = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None
        expand_2 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul = torch.ops.aten.mul.Tensor(convert_element_type, primals_3);  convert_element_type = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_3 = torch.ops.aten.expand.default(unsqueeze_11, [1, 32, 2, 8]);  unsqueeze_11 = None
        clone = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view = torch.ops.aten.view.default(clone, [1, 32, 16]);  clone = None
        cos = torch.ops.aten.cos.default(view)
        sin = torch.ops.aten.sin.default(view);  view = None
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_3 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        sub_2 = torch.ops.aten.sub.Tensor(embedding, getitem_1)
        mul_3 = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, primals_4)
        add_4 = torch.ops.aten.add.Tensor(mul_4, primals_5);  mul_4 = primals_5 = None
        view_1 = torch.ops.aten.view.default(add_4, [64, 512]);  add_4 = None
        permute = torch.ops.aten.permute.default(primals_6, [1, 0])
        addmm = torch.ops.aten.addmm.default(primals_7, view_1, permute);  primals_7 = permute = None
        view_2 = torch.ops.aten.view.default(addmm, [2, 32, 1536]);  addmm = None
        view_3 = torch.ops.aten.view.default(view_2, [2, 32, -1, 192]);  view_2 = None
        permute_1 = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        split = torch.ops.aten.split.Tensor(permute_1, 64, -1);  permute_1 = None
        getitem_2 = split[0]
        getitem_3 = split[1]
        getitem_4 = split[2];  split = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None
        slice_4 = torch.ops.aten.slice.Tensor(getitem_2, 3, 0, 16)
        slice_5 = torch.ops.aten.slice.Tensor(getitem_2, 3, 16, 9223372036854775807);  getitem_2 = None
        slice_6 = torch.ops.aten.slice.Tensor(getitem_3, 3, 0, 16)
        slice_7 = torch.ops.aten.slice.Tensor(getitem_3, 3, 16, 9223372036854775807);  getitem_3 = None
        mul_5 = torch.ops.aten.mul.Tensor(slice_4, unsqueeze_12)
        slice_8 = torch.ops.aten.slice.Tensor(slice_4, 3, 0, 8)
        slice_9 = torch.ops.aten.slice.Tensor(slice_4, 3, 8, 9223372036854775807);  slice_4 = None
        neg = torch.ops.aten.neg.default(slice_9);  slice_9 = None
        cat_1 = torch.ops.aten.cat.default([neg, slice_8], -1);  neg = slice_8 = None
        mul_6 = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_13);  cat_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        mul_7 = torch.ops.aten.mul.Tensor(slice_6, unsqueeze_12)
        slice_10 = torch.ops.aten.slice.Tensor(slice_6, 3, 0, 8)
        slice_11 = torch.ops.aten.slice.Tensor(slice_6, 3, 8, 9223372036854775807);  slice_6 = None
        neg_1 = torch.ops.aten.neg.default(slice_11);  slice_11 = None
        cat_2 = torch.ops.aten.cat.default([neg_1, slice_10], -1);  neg_1 = slice_10 = None
        mul_8 = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_13);  cat_2 = None
        add_6 = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        cat_3 = torch.ops.aten.cat.default([add_5, slice_5], -1);  add_5 = slice_5 = None
        cat_4 = torch.ops.aten.cat.default([add_6, slice_7], -1);  add_6 = slice_7 = None
        full_default_1 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_2, full_default_1);  expand_2 = full_default_2 = full_default_1 = None
        expand_4 = torch.ops.aten.expand.default(where, [2, 8, 32, 32])
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_3, cat_4, getitem_4, expand_4, True, scale = 0.125)
        getitem_5 = _scaled_dot_product_efficient_attention[0]
        getitem_6 = _scaled_dot_product_efficient_attention[1]
        getitem_7 = _scaled_dot_product_efficient_attention[2]
        getitem_8 = _scaled_dot_product_efficient_attention[3];  _scaled_dot_product_efficient_attention = None
        permute_2 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5 = torch.ops.aten.view.default(permute_2, [2, 32, -1]);  permute_2 = None
        view_6 = torch.ops.aten.view.default(view_5, [64, 512]);  view_5 = None
        permute_3 = torch.ops.aten.permute.default(primals_8, [1, 0])
        addmm_1 = torch.ops.aten.addmm.default(primals_9, view_6, permute_3);  primals_9 = view_6 = permute_3 = None
        view_7 = torch.ops.aten.view.default(addmm_1, [2, 32, 512]);  addmm_1 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_3, primals_10);  mul_3 = None
        add_8 = torch.ops.aten.add.Tensor(mul_10, primals_11);  mul_10 = primals_11 = None
        view_8 = torch.ops.aten.view.default(add_8, [64, 512]);  add_8 = None
        permute_4 = torch.ops.aten.permute.default(primals_12, [1, 0])
        addmm_2 = torch.ops.aten.addmm.default(primals_13, view_8, permute_4);  primals_13 = permute_4 = None
        view_9 = torch.ops.aten.view.default(addmm_2, [2, 32, 2048])
        mul_11 = torch.ops.aten.mul.Tensor(view_9, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476);  view_9 = None
        erf = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_9);  mul_11 = add_9 = None
        view_10 = torch.ops.aten.view.default(mul_13, [64, 2048]);  mul_13 = None
        permute_5 = torch.ops.aten.permute.default(primals_14, [1, 0])
        addmm_3 = torch.ops.aten.addmm.default(primals_15, view_10, permute_5);  primals_15 = permute_5 = None
        view_11 = torch.ops.aten.view.default(addmm_3, [2, 32, 512]);  addmm_3 = None
        add_10 = torch.ops.aten.add.Tensor(view_11, view_7);  view_11 = view_7 = None
        add_11 = torch.ops.aten.add.Tensor(add_10, embedding);  add_10 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_11, getitem_12);  getitem_12 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, primals_16)
        add_13 = torch.ops.aten.add.Tensor(mul_15, primals_17);  mul_15 = primals_17 = None
        view_12 = torch.ops.aten.view.default(add_13, [64, 512]);  add_13 = None
        permute_6 = torch.ops.aten.permute.default(primals_18, [1, 0])
        addmm_4 = torch.ops.aten.addmm.default(primals_19, view_12, permute_6);  primals_19 = permute_6 = None
        view_13 = torch.ops.aten.view.default(addmm_4, [2, 32, 1536]);  addmm_4 = None
        view_14 = torch.ops.aten.view.default(view_13, [2, 32, -1, 192]);  view_13 = None
        permute_7 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None
        split_1 = torch.ops.aten.split.Tensor(permute_7, 64, -1);  permute_7 = None
        getitem_13 = split_1[0]
        getitem_14 = split_1[1]
        getitem_15 = split_1[2];  split_1 = None
        slice_12 = torch.ops.aten.slice.Tensor(getitem_13, 3, 0, 16)
        slice_13 = torch.ops.aten.slice.Tensor(getitem_13, 3, 16, 9223372036854775807);  getitem_13 = None
        slice_14 = torch.ops.aten.slice.Tensor(getitem_14, 3, 0, 16)
        slice_15 = torch.ops.aten.slice.Tensor(getitem_14, 3, 16, 9223372036854775807);  getitem_14 = None
        mul_16 = torch.ops.aten.mul.Tensor(slice_12, unsqueeze_12)
        slice_16 = torch.ops.aten.slice.Tensor(slice_12, 3, 0, 8)
        slice_17 = torch.ops.aten.slice.Tensor(slice_12, 3, 8, 9223372036854775807);  slice_12 = None
        neg_2 = torch.ops.aten.neg.default(slice_17);  slice_17 = None
        cat_5 = torch.ops.aten.cat.default([neg_2, slice_16], -1);  neg_2 = slice_16 = None
        mul_17 = torch.ops.aten.mul.Tensor(cat_5, unsqueeze_13);  cat_5 = None
        add_14 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        mul_18 = torch.ops.aten.mul.Tensor(slice_14, unsqueeze_12)
        slice_18 = torch.ops.aten.slice.Tensor(slice_14, 3, 0, 8)
        slice_19 = torch.ops.aten.slice.Tensor(slice_14, 3, 8, 9223372036854775807);  slice_14 = None
        neg_3 = torch.ops.aten.neg.default(slice_19);  slice_19 = None
        cat_6 = torch.ops.aten.cat.default([neg_3, slice_18], -1);  neg_3 = slice_18 = None
        mul_19 = torch.ops.aten.mul.Tensor(cat_6, unsqueeze_13);  cat_6 = None
        add_15 = torch.ops.aten.add.Tensor(mul_18, mul_19);  mul_18 = mul_19 = None
        cat_7 = torch.ops.aten.cat.default([add_14, slice_13], -1);  add_14 = slice_13 = None
        cat_8 = torch.ops.aten.cat.default([add_15, slice_15], -1);  add_15 = slice_15 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_7, cat_8, getitem_15, expand_4, True, scale = 0.125)
        getitem_16 = _scaled_dot_product_efficient_attention_1[0]
        getitem_17 = _scaled_dot_product_efficient_attention_1[1]
        getitem_18 = _scaled_dot_product_efficient_attention_1[2]
        getitem_19 = _scaled_dot_product_efficient_attention_1[3];  _scaled_dot_product_efficient_attention_1 = None
        permute_8 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3])
        view_16 = torch.ops.aten.view.default(permute_8, [2, 32, -1]);  permute_8 = None
        view_17 = torch.ops.aten.view.default(view_16, [64, 512]);  view_16 = None
        permute_9 = torch.ops.aten.permute.default(primals_20, [1, 0])
        addmm_5 = torch.ops.aten.addmm.default(primals_21, view_17, permute_9);  primals_21 = view_17 = permute_9 = None
        view_18 = torch.ops.aten.view.default(addmm_5, [2, 32, 512]);  addmm_5 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_14, primals_22)
        add_17 = torch.ops.aten.add.Tensor(mul_21, primals_23);  mul_21 = primals_23 = None
        view_19 = torch.ops.aten.view.default(add_17, [64, 512]);  add_17 = None
        permute_10 = torch.ops.aten.permute.default(primals_24, [1, 0])
        addmm_6 = torch.ops.aten.addmm.default(primals_25, view_19, permute_10);  primals_25 = permute_10 = None
        view_20 = torch.ops.aten.view.default(addmm_6, [2, 32, 2048])
        mul_22 = torch.ops.aten.mul.Tensor(view_20, 0.5)
        mul_23 = torch.ops.aten.mul.Tensor(view_20, 0.7071067811865476);  view_20 = None
        erf_1 = torch.ops.aten.erf.default(mul_23);  mul_23 = None
        add_18 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_22, add_18);  mul_22 = add_18 = None
        view_21 = torch.ops.aten.view.default(mul_24, [64, 2048]);  mul_24 = None
        permute_11 = torch.ops.aten.permute.default(primals_26, [1, 0])
        addmm_7 = torch.ops.aten.addmm.default(primals_27, view_21, permute_11);  primals_27 = permute_11 = None
        view_22 = torch.ops.aten.view.default(addmm_7, [2, 32, 512]);  addmm_7 = None
        add_19 = torch.ops.aten.add.Tensor(view_22, view_18);  view_22 = view_18 = None
        add_20 = torch.ops.aten.add.Tensor(add_19, add_11);  add_19 = add_11 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_21 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_20, getitem_23);  getitem_23 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, primals_28)
        add_22 = torch.ops.aten.add.Tensor(mul_26, primals_29);  mul_26 = primals_29 = None
        view_23 = torch.ops.aten.view.default(add_22, [64, 512]);  add_22 = None
        permute_12 = torch.ops.aten.permute.default(primals_30, [1, 0])
        addmm_8 = torch.ops.aten.addmm.default(primals_31, view_23, permute_12);  primals_31 = permute_12 = None
        view_24 = torch.ops.aten.view.default(addmm_8, [2, 32, 1536]);  addmm_8 = None
        view_25 = torch.ops.aten.view.default(view_24, [2, 32, -1, 192]);  view_24 = None
        permute_13 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        split_2 = torch.ops.aten.split.Tensor(permute_13, 64, -1);  permute_13 = None
        getitem_24 = split_2[0]
        getitem_25 = split_2[1]
        getitem_26 = split_2[2];  split_2 = None
        slice_20 = torch.ops.aten.slice.Tensor(getitem_24, 3, 0, 16)
        slice_21 = torch.ops.aten.slice.Tensor(getitem_24, 3, 16, 9223372036854775807);  getitem_24 = None
        slice_22 = torch.ops.aten.slice.Tensor(getitem_25, 3, 0, 16)
        slice_23 = torch.ops.aten.slice.Tensor(getitem_25, 3, 16, 9223372036854775807);  getitem_25 = None
        mul_27 = torch.ops.aten.mul.Tensor(slice_20, unsqueeze_12)
        slice_24 = torch.ops.aten.slice.Tensor(slice_20, 3, 0, 8)
        slice_25 = torch.ops.aten.slice.Tensor(slice_20, 3, 8, 9223372036854775807);  slice_20 = None
        neg_4 = torch.ops.aten.neg.default(slice_25);  slice_25 = None
        cat_9 = torch.ops.aten.cat.default([neg_4, slice_24], -1);  neg_4 = slice_24 = None
        mul_28 = torch.ops.aten.mul.Tensor(cat_9, unsqueeze_13);  cat_9 = None
        add_23 = torch.ops.aten.add.Tensor(mul_27, mul_28);  mul_27 = mul_28 = None
        mul_29 = torch.ops.aten.mul.Tensor(slice_22, unsqueeze_12)
        slice_26 = torch.ops.aten.slice.Tensor(slice_22, 3, 0, 8)
        slice_27 = torch.ops.aten.slice.Tensor(slice_22, 3, 8, 9223372036854775807);  slice_22 = None
        neg_5 = torch.ops.aten.neg.default(slice_27);  slice_27 = None
        cat_10 = torch.ops.aten.cat.default([neg_5, slice_26], -1);  neg_5 = slice_26 = None
        mul_30 = torch.ops.aten.mul.Tensor(cat_10, unsqueeze_13);  cat_10 = None
        add_24 = torch.ops.aten.add.Tensor(mul_29, mul_30);  mul_29 = mul_30 = None
        cat_11 = torch.ops.aten.cat.default([add_23, slice_21], -1);  add_23 = slice_21 = None
        cat_12 = torch.ops.aten.cat.default([add_24, slice_23], -1);  add_24 = slice_23 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_11, cat_12, getitem_26, expand_4, True, scale = 0.125)
        getitem_27 = _scaled_dot_product_efficient_attention_2[0]
        getitem_28 = _scaled_dot_product_efficient_attention_2[1]
        getitem_29 = _scaled_dot_product_efficient_attention_2[2]
        getitem_30 = _scaled_dot_product_efficient_attention_2[3];  _scaled_dot_product_efficient_attention_2 = None
        permute_14 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3])
        view_27 = torch.ops.aten.view.default(permute_14, [2, 32, -1]);  permute_14 = None
        view_28 = torch.ops.aten.view.default(view_27, [64, 512]);  view_27 = None
        permute_15 = torch.ops.aten.permute.default(primals_32, [1, 0])
        addmm_9 = torch.ops.aten.addmm.default(primals_33, view_28, permute_15);  primals_33 = view_28 = permute_15 = None
        view_29 = torch.ops.aten.view.default(addmm_9, [2, 32, 512]);  addmm_9 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_25, primals_34)
        add_26 = torch.ops.aten.add.Tensor(mul_32, primals_35);  mul_32 = primals_35 = None
        view_30 = torch.ops.aten.view.default(add_26, [64, 512]);  add_26 = None
        permute_16 = torch.ops.aten.permute.default(primals_36, [1, 0])
        addmm_10 = torch.ops.aten.addmm.default(primals_37, view_30, permute_16);  primals_37 = permute_16 = None
        view_31 = torch.ops.aten.view.default(addmm_10, [2, 32, 2048])
        mul_33 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_34 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_2 = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_27 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_33, add_27);  mul_33 = add_27 = None
        view_32 = torch.ops.aten.view.default(mul_35, [64, 2048]);  mul_35 = None
        permute_17 = torch.ops.aten.permute.default(primals_38, [1, 0])
        addmm_11 = torch.ops.aten.addmm.default(primals_39, view_32, permute_17);  primals_39 = permute_17 = None
        view_33 = torch.ops.aten.view.default(addmm_11, [2, 32, 512]);  addmm_11 = None
        add_28 = torch.ops.aten.add.Tensor(view_33, view_29);  view_33 = view_29 = None
        add_29 = torch.ops.aten.add.Tensor(add_28, add_20);  add_28 = add_20 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_29, getitem_34);  getitem_34 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_6);  sub_8 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, primals_40)
        add_31 = torch.ops.aten.add.Tensor(mul_37, primals_41);  mul_37 = primals_41 = None
        view_34 = torch.ops.aten.view.default(add_31, [64, 512]);  add_31 = None
        permute_18 = torch.ops.aten.permute.default(primals_42, [1, 0])
        addmm_12 = torch.ops.aten.addmm.default(primals_43, view_34, permute_18);  primals_43 = permute_18 = None
        view_35 = torch.ops.aten.view.default(addmm_12, [2, 32, 1536]);  addmm_12 = None
        view_36 = torch.ops.aten.view.default(view_35, [2, 32, -1, 192]);  view_35 = None
        permute_19 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        split_3 = torch.ops.aten.split.Tensor(permute_19, 64, -1);  permute_19 = None
        getitem_35 = split_3[0]
        getitem_36 = split_3[1]
        getitem_37 = split_3[2];  split_3 = None
        slice_28 = torch.ops.aten.slice.Tensor(getitem_35, 3, 0, 16)
        slice_29 = torch.ops.aten.slice.Tensor(getitem_35, 3, 16, 9223372036854775807);  getitem_35 = None
        slice_30 = torch.ops.aten.slice.Tensor(getitem_36, 3, 0, 16)
        slice_31 = torch.ops.aten.slice.Tensor(getitem_36, 3, 16, 9223372036854775807);  getitem_36 = None
        mul_38 = torch.ops.aten.mul.Tensor(slice_28, unsqueeze_12)
        slice_32 = torch.ops.aten.slice.Tensor(slice_28, 3, 0, 8)
        slice_33 = torch.ops.aten.slice.Tensor(slice_28, 3, 8, 9223372036854775807);  slice_28 = None
        neg_6 = torch.ops.aten.neg.default(slice_33);  slice_33 = None
        cat_13 = torch.ops.aten.cat.default([neg_6, slice_32], -1);  neg_6 = slice_32 = None
        mul_39 = torch.ops.aten.mul.Tensor(cat_13, unsqueeze_13);  cat_13 = None
        add_32 = torch.ops.aten.add.Tensor(mul_38, mul_39);  mul_38 = mul_39 = None
        mul_40 = torch.ops.aten.mul.Tensor(slice_30, unsqueeze_12)
        slice_34 = torch.ops.aten.slice.Tensor(slice_30, 3, 0, 8)
        slice_35 = torch.ops.aten.slice.Tensor(slice_30, 3, 8, 9223372036854775807);  slice_30 = None
        neg_7 = torch.ops.aten.neg.default(slice_35);  slice_35 = None
        cat_14 = torch.ops.aten.cat.default([neg_7, slice_34], -1);  neg_7 = slice_34 = None
        mul_41 = torch.ops.aten.mul.Tensor(cat_14, unsqueeze_13);  cat_14 = None
        add_33 = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None
        cat_15 = torch.ops.aten.cat.default([add_32, slice_29], -1);  add_32 = slice_29 = None
        cat_16 = torch.ops.aten.cat.default([add_33, slice_31], -1);  add_33 = slice_31 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_15, cat_16, getitem_37, expand_4, True, scale = 0.125)
        getitem_38 = _scaled_dot_product_efficient_attention_3[0]
        getitem_39 = _scaled_dot_product_efficient_attention_3[1]
        getitem_40 = _scaled_dot_product_efficient_attention_3[2]
        getitem_41 = _scaled_dot_product_efficient_attention_3[3];  _scaled_dot_product_efficient_attention_3 = None
        permute_20 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3])
        view_38 = torch.ops.aten.view.default(permute_20, [2, 32, -1]);  permute_20 = None
        view_39 = torch.ops.aten.view.default(view_38, [64, 512]);  view_38 = None
        permute_21 = torch.ops.aten.permute.default(primals_44, [1, 0])
        addmm_13 = torch.ops.aten.addmm.default(primals_45, view_39, permute_21);  primals_45 = view_39 = permute_21 = None
        view_40 = torch.ops.aten.view.default(addmm_13, [2, 32, 512]);  addmm_13 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_36, primals_46)
        add_35 = torch.ops.aten.add.Tensor(mul_43, primals_47);  mul_43 = primals_47 = None
        view_41 = torch.ops.aten.view.default(add_35, [64, 512]);  add_35 = None
        permute_22 = torch.ops.aten.permute.default(primals_48, [1, 0])
        addmm_14 = torch.ops.aten.addmm.default(primals_49, view_41, permute_22);  primals_49 = permute_22 = None
        view_42 = torch.ops.aten.view.default(addmm_14, [2, 32, 2048])
        mul_44 = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_45 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_3 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_36 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_44, add_36);  mul_44 = add_36 = None
        view_43 = torch.ops.aten.view.default(mul_46, [64, 2048]);  mul_46 = None
        permute_23 = torch.ops.aten.permute.default(primals_50, [1, 0])
        addmm_15 = torch.ops.aten.addmm.default(primals_51, view_43, permute_23);  primals_51 = permute_23 = None
        view_44 = torch.ops.aten.view.default(addmm_15, [2, 32, 512]);  addmm_15 = None
        add_37 = torch.ops.aten.add.Tensor(view_44, view_40);  view_44 = view_40 = None
        add_38 = torch.ops.aten.add.Tensor(add_37, add_29);  add_37 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_38, getitem_45);  getitem_45 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_8);  sub_10 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, primals_52)
        add_40 = torch.ops.aten.add.Tensor(mul_48, primals_53);  mul_48 = primals_53 = None
        view_45 = torch.ops.aten.view.default(add_40, [64, 512]);  add_40 = None
        permute_24 = torch.ops.aten.permute.default(primals_54, [1, 0])
        addmm_16 = torch.ops.aten.addmm.default(primals_55, view_45, permute_24);  primals_55 = permute_24 = None
        view_46 = torch.ops.aten.view.default(addmm_16, [2, 32, 1536]);  addmm_16 = None
        view_47 = torch.ops.aten.view.default(view_46, [2, 32, -1, 192]);  view_46 = None
        permute_25 = torch.ops.aten.permute.default(view_47, [0, 2, 1, 3]);  view_47 = None
        split_4 = torch.ops.aten.split.Tensor(permute_25, 64, -1);  permute_25 = None
        getitem_46 = split_4[0]
        getitem_47 = split_4[1]
        getitem_48 = split_4[2];  split_4 = None
        slice_36 = torch.ops.aten.slice.Tensor(getitem_46, 3, 0, 16)
        slice_37 = torch.ops.aten.slice.Tensor(getitem_46, 3, 16, 9223372036854775807);  getitem_46 = None
        slice_38 = torch.ops.aten.slice.Tensor(getitem_47, 3, 0, 16)
        slice_39 = torch.ops.aten.slice.Tensor(getitem_47, 3, 16, 9223372036854775807);  getitem_47 = None
        mul_49 = torch.ops.aten.mul.Tensor(slice_36, unsqueeze_12)
        slice_40 = torch.ops.aten.slice.Tensor(slice_36, 3, 0, 8)
        slice_41 = torch.ops.aten.slice.Tensor(slice_36, 3, 8, 9223372036854775807);  slice_36 = None
        neg_8 = torch.ops.aten.neg.default(slice_41);  slice_41 = None
        cat_17 = torch.ops.aten.cat.default([neg_8, slice_40], -1);  neg_8 = slice_40 = None
        mul_50 = torch.ops.aten.mul.Tensor(cat_17, unsqueeze_13);  cat_17 = None
        add_41 = torch.ops.aten.add.Tensor(mul_49, mul_50);  mul_49 = mul_50 = None
        mul_51 = torch.ops.aten.mul.Tensor(slice_38, unsqueeze_12)
        slice_42 = torch.ops.aten.slice.Tensor(slice_38, 3, 0, 8)
        slice_43 = torch.ops.aten.slice.Tensor(slice_38, 3, 8, 9223372036854775807);  slice_38 = None
        neg_9 = torch.ops.aten.neg.default(slice_43);  slice_43 = None
        cat_18 = torch.ops.aten.cat.default([neg_9, slice_42], -1);  neg_9 = slice_42 = None
        mul_52 = torch.ops.aten.mul.Tensor(cat_18, unsqueeze_13);  cat_18 = None
        add_42 = torch.ops.aten.add.Tensor(mul_51, mul_52);  mul_51 = mul_52 = None
        cat_19 = torch.ops.aten.cat.default([add_41, slice_37], -1);  add_41 = slice_37 = None
        cat_20 = torch.ops.aten.cat.default([add_42, slice_39], -1);  add_42 = slice_39 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_19, cat_20, getitem_48, expand_4, True, scale = 0.125)
        getitem_49 = _scaled_dot_product_efficient_attention_4[0]
        getitem_50 = _scaled_dot_product_efficient_attention_4[1]
        getitem_51 = _scaled_dot_product_efficient_attention_4[2]
        getitem_52 = _scaled_dot_product_efficient_attention_4[3];  _scaled_dot_product_efficient_attention_4 = None
        permute_26 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3])
        view_49 = torch.ops.aten.view.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_50 = torch.ops.aten.view.default(view_49, [64, 512]);  view_49 = None
        permute_27 = torch.ops.aten.permute.default(primals_56, [1, 0])
        addmm_17 = torch.ops.aten.addmm.default(primals_57, view_50, permute_27);  primals_57 = view_50 = permute_27 = None
        view_51 = torch.ops.aten.view.default(addmm_17, [2, 32, 512]);  addmm_17 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_47, primals_58)
        add_44 = torch.ops.aten.add.Tensor(mul_54, primals_59);  mul_54 = primals_59 = None
        view_52 = torch.ops.aten.view.default(add_44, [64, 512]);  add_44 = None
        permute_28 = torch.ops.aten.permute.default(primals_60, [1, 0])
        addmm_18 = torch.ops.aten.addmm.default(primals_61, view_52, permute_28);  primals_61 = permute_28 = None
        view_53 = torch.ops.aten.view.default(addmm_18, [2, 32, 2048])
        mul_55 = torch.ops.aten.mul.Tensor(view_53, 0.5)
        mul_56 = torch.ops.aten.mul.Tensor(view_53, 0.7071067811865476);  view_53 = None
        erf_4 = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_45 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_55, add_45);  mul_55 = add_45 = None
        view_54 = torch.ops.aten.view.default(mul_57, [64, 2048]);  mul_57 = None
        permute_29 = torch.ops.aten.permute.default(primals_62, [1, 0])
        addmm_19 = torch.ops.aten.addmm.default(primals_63, view_54, permute_29);  primals_63 = permute_29 = None
        view_55 = torch.ops.aten.view.default(addmm_19, [2, 32, 512]);  addmm_19 = None
        add_46 = torch.ops.aten.add.Tensor(view_55, view_51);  view_55 = view_51 = None
        add_47 = torch.ops.aten.add.Tensor(add_46, add_38);  add_46 = add_38 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_47, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_47, getitem_56);  getitem_56 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_10);  sub_12 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, primals_64)
        add_49 = torch.ops.aten.add.Tensor(mul_59, primals_65);  mul_59 = primals_65 = None
        view_56 = torch.ops.aten.view.default(add_49, [64, 512]);  add_49 = None
        permute_30 = torch.ops.aten.permute.default(primals_66, [1, 0])
        addmm_20 = torch.ops.aten.addmm.default(primals_67, view_56, permute_30);  primals_67 = permute_30 = None
        view_57 = torch.ops.aten.view.default(addmm_20, [2, 32, 1536]);  addmm_20 = None
        view_58 = torch.ops.aten.view.default(view_57, [2, 32, -1, 192]);  view_57 = None
        permute_31 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        split_5 = torch.ops.aten.split.Tensor(permute_31, 64, -1);  permute_31 = None
        getitem_57 = split_5[0]
        getitem_58 = split_5[1]
        getitem_59 = split_5[2];  split_5 = None
        slice_44 = torch.ops.aten.slice.Tensor(getitem_57, 3, 0, 16)
        slice_45 = torch.ops.aten.slice.Tensor(getitem_57, 3, 16, 9223372036854775807);  getitem_57 = None
        slice_46 = torch.ops.aten.slice.Tensor(getitem_58, 3, 0, 16)
        slice_47 = torch.ops.aten.slice.Tensor(getitem_58, 3, 16, 9223372036854775807);  getitem_58 = None
        mul_60 = torch.ops.aten.mul.Tensor(slice_44, unsqueeze_12)
        slice_48 = torch.ops.aten.slice.Tensor(slice_44, 3, 0, 8)
        slice_49 = torch.ops.aten.slice.Tensor(slice_44, 3, 8, 9223372036854775807);  slice_44 = None
        neg_10 = torch.ops.aten.neg.default(slice_49);  slice_49 = None
        cat_21 = torch.ops.aten.cat.default([neg_10, slice_48], -1);  neg_10 = slice_48 = None
        mul_61 = torch.ops.aten.mul.Tensor(cat_21, unsqueeze_13);  cat_21 = None
        add_50 = torch.ops.aten.add.Tensor(mul_60, mul_61);  mul_60 = mul_61 = None
        mul_62 = torch.ops.aten.mul.Tensor(slice_46, unsqueeze_12);  unsqueeze_12 = None
        slice_50 = torch.ops.aten.slice.Tensor(slice_46, 3, 0, 8)
        slice_51 = torch.ops.aten.slice.Tensor(slice_46, 3, 8, 9223372036854775807);  slice_46 = None
        neg_11 = torch.ops.aten.neg.default(slice_51);  slice_51 = None
        cat_22 = torch.ops.aten.cat.default([neg_11, slice_50], -1);  neg_11 = slice_50 = None
        mul_63 = torch.ops.aten.mul.Tensor(cat_22, unsqueeze_13);  cat_22 = unsqueeze_13 = None
        add_51 = torch.ops.aten.add.Tensor(mul_62, mul_63);  mul_62 = mul_63 = None
        cat_23 = torch.ops.aten.cat.default([add_50, slice_45], -1);  add_50 = slice_45 = None
        cat_24 = torch.ops.aten.cat.default([add_51, slice_47], -1);  add_51 = slice_47 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_23, cat_24, getitem_59, expand_4, True, scale = 0.125);  expand_4 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0]
        getitem_61 = _scaled_dot_product_efficient_attention_5[1]
        getitem_62 = _scaled_dot_product_efficient_attention_5[2]
        getitem_63 = _scaled_dot_product_efficient_attention_5[3];  _scaled_dot_product_efficient_attention_5 = None
        permute_32 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3])
        view_60 = torch.ops.aten.view.default(permute_32, [2, 32, -1]);  permute_32 = None
        view_61 = torch.ops.aten.view.default(view_60, [64, 512]);  view_60 = None
        permute_33 = torch.ops.aten.permute.default(primals_68, [1, 0])
        addmm_21 = torch.ops.aten.addmm.default(primals_69, view_61, permute_33);  primals_69 = view_61 = permute_33 = None
        view_62 = torch.ops.aten.view.default(addmm_21, [2, 32, 512]);  addmm_21 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_58, primals_70)
        add_53 = torch.ops.aten.add.Tensor(mul_65, primals_71);  mul_65 = primals_71 = None
        view_63 = torch.ops.aten.view.default(add_53, [64, 512]);  add_53 = None
        permute_34 = torch.ops.aten.permute.default(primals_72, [1, 0])
        addmm_22 = torch.ops.aten.addmm.default(primals_73, view_63, permute_34);  primals_73 = permute_34 = None
        view_64 = torch.ops.aten.view.default(addmm_22, [2, 32, 2048])
        mul_66 = torch.ops.aten.mul.Tensor(view_64, 0.5)
        mul_67 = torch.ops.aten.mul.Tensor(view_64, 0.7071067811865476);  view_64 = None
        erf_5 = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_54 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_66, add_54);  mul_66 = add_54 = None
        view_65 = torch.ops.aten.view.default(mul_68, [64, 2048]);  mul_68 = None
        permute_35 = torch.ops.aten.permute.default(primals_74, [1, 0])
        addmm_23 = torch.ops.aten.addmm.default(primals_75, view_65, permute_35);  primals_75 = permute_35 = None
        view_66 = torch.ops.aten.view.default(addmm_23, [2, 32, 512]);  addmm_23 = None
        add_55 = torch.ops.aten.add.Tensor(view_66, view_62);  view_66 = view_62 = None
        add_56 = torch.ops.aten.add.Tensor(add_55, add_47);  add_55 = add_47 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_56, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_57 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_56, getitem_67);  add_56 = getitem_67 = None
        mul_69 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_12);  sub_14 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_69, primals_76)
        add_58 = torch.ops.aten.add.Tensor(mul_70, primals_77);  mul_70 = primals_77 = None
        permute_36 = torch.ops.aten.permute.default(primals_78, [1, 0])
        view_67 = torch.ops.aten.view.default(add_58, [64, 512]);  add_58 = None
        mm = torch.ops.aten.mm.default(view_67, permute_36);  permute_36 = None
        view_68 = torch.ops.aten.view.default(mm, [2, 32, 50304]);  mm = None
        div = torch.ops.aten.div.Tensor(rsqrt_12, 512);  rsqrt_12 = None
        div_1 = torch.ops.aten.div.Tensor(rsqrt_10, 512);  rsqrt_10 = None
        div_3 = torch.ops.aten.div.Tensor(rsqrt_8, 512);  rsqrt_8 = None
        div_5 = torch.ops.aten.div.Tensor(rsqrt_6, 512);  rsqrt_6 = None
        div_7 = torch.ops.aten.div.Tensor(rsqrt_4, 512);  rsqrt_4 = None
        div_9 = torch.ops.aten.div.Tensor(rsqrt_2, 512);  rsqrt_2 = None
        return (view_68, primals_1, primals_3, primals_4, primals_6, primals_8, primals_10, primals_12, primals_14, primals_16, primals_18, primals_20, primals_22, primals_24, primals_26, primals_28, primals_30, primals_32, primals_34, primals_36, primals_38, primals_40, primals_42, primals_44, primals_46, primals_48, primals_50, primals_52, primals_54, primals_56, primals_58, primals_60, primals_62, primals_64, primals_66, primals_68, primals_70, primals_72, primals_74, primals_76, primals_78, embedding, getitem_1, rsqrt, view_1, getitem_4, cat_3, cat_4, where, getitem_5, getitem_6, getitem_7, getitem_8, view_8, addmm_2, view_10, mul_14, view_12, getitem_15, cat_7, cat_8, getitem_16, getitem_17, getitem_18, getitem_19, view_19, addmm_6, view_21, mul_25, view_23, getitem_26, cat_11, cat_12, getitem_27, getitem_28, getitem_29, getitem_30, view_30, addmm_10, view_32, mul_36, view_34, getitem_37, cat_15, cat_16, getitem_38, getitem_39, getitem_40, getitem_41, view_41, addmm_14, view_43, mul_47, view_45, getitem_48, cat_19, cat_20, getitem_49, getitem_50, getitem_51, getitem_52, view_52, addmm_18, view_54, mul_58, view_56, getitem_59, cat_23, cat_24, getitem_60, getitem_61, getitem_62, getitem_63, view_63, addmm_22, view_65, mul_69, view_67, div, div_1, div_3, div_5, div_7, div_9)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 103022592, device=device(type='cuda', index=0))
    reader.tensor(buf1, (50304, 512), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf2, (8,), is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf3, (512,), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf4, (512,), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf5, (1536, 512), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf6, (1536,), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf7, (512, 512), is_leaf=True)  # primals_8
    buf8 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf8, (512,), is_leaf=True)  # primals_9
    buf9 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf9, (512,), is_leaf=True)  # primals_10
    buf10 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf10, (512,), is_leaf=True)  # primals_11
    buf11 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf11, (2048, 512), is_leaf=True)  # primals_12
    buf12 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf12, (2048,), is_leaf=True)  # primals_13
    buf13 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf13, (512, 2048), is_leaf=True)  # primals_14
    buf14 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf14, (512,), is_leaf=True)  # primals_15
    buf15 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf15, (512,), is_leaf=True)  # primals_16
    buf16 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf16, (512,), is_leaf=True)  # primals_17
    buf17 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf17, (1536, 512), is_leaf=True)  # primals_18
    buf18 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf18, (1536,), is_leaf=True)  # primals_19
    buf19 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf19, (512, 512), is_leaf=True)  # primals_20
    buf20 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf20, (512,), is_leaf=True)  # primals_21
    buf21 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf21, (512,), is_leaf=True)  # primals_22
    buf22 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf22, (512,), is_leaf=True)  # primals_23
    buf23 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf23, (2048, 512), is_leaf=True)  # primals_24
    buf24 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf24, (2048,), is_leaf=True)  # primals_25
    buf25 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf25, (512, 2048), is_leaf=True)  # primals_26
    buf26 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf26, (512,), is_leaf=True)  # primals_27
    buf27 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf27, (512,), is_leaf=True)  # primals_28
    buf28 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf28, (512,), is_leaf=True)  # primals_29
    buf29 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf29, (1536, 512), is_leaf=True)  # primals_30
    buf30 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf30, (1536,), is_leaf=True)  # primals_31
    buf31 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf31, (512, 512), is_leaf=True)  # primals_32
    buf32 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf32, (512,), is_leaf=True)  # primals_33
    buf33 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf33, (512,), is_leaf=True)  # primals_34
    buf34 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf34, (512,), is_leaf=True)  # primals_35
    buf35 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf35, (2048, 512), is_leaf=True)  # primals_36
    buf36 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf36, (2048,), is_leaf=True)  # primals_37
    buf37 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf37, (512, 2048), is_leaf=True)  # primals_38
    buf38 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf38, (512,), is_leaf=True)  # primals_39
    buf39 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf39, (512,), is_leaf=True)  # primals_40
    buf40 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf40, (512,), is_leaf=True)  # primals_41
    buf41 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf41, (1536, 512), is_leaf=True)  # primals_42
    buf42 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf42, (1536,), is_leaf=True)  # primals_43
    buf43 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf43, (512, 512), is_leaf=True)  # primals_44
    buf44 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf44, (512,), is_leaf=True)  # primals_45
    buf45 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf45, (512,), is_leaf=True)  # primals_46
    buf46 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf46, (512,), is_leaf=True)  # primals_47
    buf47 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf47, (2048, 512), is_leaf=True)  # primals_48
    buf48 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf48, (2048,), is_leaf=True)  # primals_49
    buf49 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf49, (512, 2048), is_leaf=True)  # primals_50
    buf50 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf50, (512,), is_leaf=True)  # primals_51
    buf51 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf51, (512,), is_leaf=True)  # primals_52
    buf52 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf52, (512,), is_leaf=True)  # primals_53
    buf53 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf53, (1536, 512), is_leaf=True)  # primals_54
    buf54 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf54, (1536,), is_leaf=True)  # primals_55
    buf55 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf55, (512, 512), is_leaf=True)  # primals_56
    buf56 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf56, (512,), is_leaf=True)  # primals_57
    buf57 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf57, (512,), is_leaf=True)  # primals_58
    buf58 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf58, (512,), is_leaf=True)  # primals_59
    buf59 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf59, (2048, 512), is_leaf=True)  # primals_60
    buf60 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf60, (2048,), is_leaf=True)  # primals_61
    buf61 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf61, (512, 2048), is_leaf=True)  # primals_62
    buf62 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf62, (512,), is_leaf=True)  # primals_63
    buf63 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf63, (512,), is_leaf=True)  # primals_64
    buf64 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf64, (512,), is_leaf=True)  # primals_65
    buf65 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf65, (1536, 512), is_leaf=True)  # primals_66
    buf66 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf66, (1536,), is_leaf=True)  # primals_67
    buf67 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf67, (512, 512), is_leaf=True)  # primals_68
    buf68 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf68, (512,), is_leaf=True)  # primals_69
    buf69 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf69, (512,), is_leaf=True)  # primals_70
    buf70 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf70, (512,), is_leaf=True)  # primals_71
    buf71 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf71, (2048, 512), is_leaf=True)  # primals_72
    buf72 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf72, (2048,), is_leaf=True)  # primals_73
    buf73 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf73, (512, 2048), is_leaf=True)  # primals_74
    buf74 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf74, (512,), is_leaf=True)  # primals_75
    buf75 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf75, (512,), is_leaf=True)  # primals_76
    buf76 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf76, (512,), is_leaf=True)  # primals_77
    buf77 = reader.storage(None, 103022592, device=device(type='cuda', index=0))
    reader.tensor(buf77, (50304, 512), is_leaf=True)  # primals_78
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)
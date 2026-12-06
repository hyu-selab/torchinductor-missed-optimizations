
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train-retry/hf04/Ac'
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



    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42):
        slice_1 = torch.ops.aten.slice.Tensor(primals_2, 1, 0, 32)
        expand = torch.ops.aten.expand.default(primals_3, [1, -1]);  primals_3 = None
        gather = torch.ops.aten.gather.default(expand, 1, slice_1);  expand = None
        expand_1 = torch.ops.aten.expand.default(gather, [2, 32]);  gather = None
        embedding = torch.ops.aten.embedding.default(primals_4, primals_1, 0);  primals_4 = None
        embedding_1 = torch.ops.aten.embedding.default(primals_5, expand_1);  primals_5 = None
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        embedding_2 = torch.ops.aten.embedding.default(primals_6, slice_1);  primals_6 = slice_1 = None
        add_1 = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_2 = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, primals_7)
        add_3 = torch.ops.aten.add.Tensor(mul_1, primals_8);  mul_1 = primals_8 = None
        inductor_seeds_default = torch.ops.prims.inductor_seeds.default(5, device(type='cuda', index=0))
        inductor_lookup_seed_default = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0)
        inductor_random_default_4 = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        gt = torch.ops.aten.gt.Scalar(inductor_random_default_4, 0.1);  inductor_random_default_4 = None
        mul_2 = torch.ops.aten.mul.Tensor(gt, add_3);  add_3 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, 1.1111111111111112);  mul_2 = None
        full_default = torch.ops.aten.full.default([2, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        full_default_1 = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default_1, ge);  full_default_1 = ge = None
        index = torch.ops.aten.index.Tensor(full_default, [unsqueeze_2, unsqueeze_8]);  full_default = unsqueeze_2 = unsqueeze_8 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None
        expand_2 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        view = torch.ops.aten.view.default(mul_3, [64, 128])
        permute = torch.ops.aten.permute.default(primals_9, [1, 0])
        addmm = torch.ops.aten.addmm.default(primals_10, view, permute);  primals_10 = permute = None
        view_1 = torch.ops.aten.view.default(addmm, [2, 32, 128]);  addmm = None
        view_2 = torch.ops.aten.view.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        permute_2 = torch.ops.aten.permute.default(primals_11, [1, 0])
        addmm_1 = torch.ops.aten.addmm.default(primals_12, view, permute_2);  primals_12 = permute_2 = None
        view_4 = torch.ops.aten.view.default(addmm_1, [2, 32, 128]);  addmm_1 = None
        view_5 = torch.ops.aten.view.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        permute_4 = torch.ops.aten.permute.default(primals_13, [1, 0])
        addmm_2 = torch.ops.aten.addmm.default(primals_14, view, permute_4);  primals_14 = permute_4 = None
        view_7 = torch.ops.aten.view.default(addmm_2, [2, 32, 128]);  addmm_2 = None
        view_8 = torch.ops.aten.view.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 2, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, True, 0.1, scale = 0.125)
        getitem_2 = _scaled_dot_product_efficient_attention[0]
        getitem_3 = _scaled_dot_product_efficient_attention[1]
        getitem_4 = _scaled_dot_product_efficient_attention[2]
        getitem_5 = _scaled_dot_product_efficient_attention[3];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3])
        view_10 = torch.ops.aten.view.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.view.default(view_10, [64, 128]);  view_10 = None
        permute_7 = torch.ops.aten.permute.default(primals_15, [1, 0])
        addmm_3 = torch.ops.aten.addmm.default(primals_16, view_11, permute_7);  primals_16 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.view.default(addmm_3, [2, 32, 128]);  addmm_3 = None
        inductor_lookup_seed_default_1 = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 1)
        inductor_random_default_3 = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_1, 'rand');  inductor_lookup_seed_default_1 = None
        gt_1 = torch.ops.aten.gt.Scalar(inductor_random_default_3, 0.1);  inductor_random_default_3 = None
        mul_4 = torch.ops.aten.mul.Tensor(gt_1, view_12);  view_12 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, 1.1111111111111112);  mul_4 = None
        add_6 = torch.ops.aten.add.Tensor(mul_5, mul_3);  mul_5 = mul_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_1[0]
        getitem_7 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        mul_6 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_6, primals_17)
        add_8 = torch.ops.aten.add.Tensor(mul_7, primals_18);  mul_7 = primals_18 = None
        view_13 = torch.ops.aten.view.default(add_8, [64, 128])
        permute_8 = torch.ops.aten.permute.default(primals_19, [1, 0])
        addmm_4 = torch.ops.aten.addmm.default(primals_20, view_13, permute_8);  primals_20 = permute_8 = None
        view_14 = torch.ops.aten.view.default(addmm_4, [2, 32, 512])
        mul_8 = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_9 = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_8, add_9);  mul_8 = add_9 = None
        view_15 = torch.ops.aten.view.default(mul_10, [64, 512]);  mul_10 = None
        permute_9 = torch.ops.aten.permute.default(primals_21, [1, 0])
        addmm_5 = torch.ops.aten.addmm.default(primals_22, view_15, permute_9);  primals_22 = permute_9 = None
        view_16 = torch.ops.aten.view.default(addmm_5, [2, 32, 128]);  addmm_5 = None
        inductor_lookup_seed_default_2 = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 2)
        inductor_random_default_2 = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_2, 'rand');  inductor_lookup_seed_default_2 = None
        gt_2 = torch.ops.aten.gt.Scalar(inductor_random_default_2, 0.1);  inductor_random_default_2 = None
        mul_11 = torch.ops.aten.mul.Tensor(gt_2, view_16);  view_16 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, 1.1111111111111112);  mul_11 = None
        add_10 = torch.ops.aten.add.Tensor(mul_12, add_8);  mul_12 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_2[0]
        getitem_9 = var_mean_2[1];  var_mean_2 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        mul_13 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_13, primals_23)
        add_12 = torch.ops.aten.add.Tensor(mul_14, primals_24);  mul_14 = primals_24 = None
        view_17 = torch.ops.aten.view.default(add_12, [64, 128])
        permute_10 = torch.ops.aten.permute.default(primals_25, [1, 0])
        addmm_6 = torch.ops.aten.addmm.default(primals_26, view_17, permute_10);  primals_26 = permute_10 = None
        view_18 = torch.ops.aten.view.default(addmm_6, [2, 32, 128]);  addmm_6 = None
        view_19 = torch.ops.aten.view.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        permute_12 = torch.ops.aten.permute.default(primals_27, [1, 0])
        addmm_7 = torch.ops.aten.addmm.default(primals_28, view_17, permute_12);  primals_28 = permute_12 = None
        view_21 = torch.ops.aten.view.default(addmm_7, [2, 32, 128]);  addmm_7 = None
        view_22 = torch.ops.aten.view.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        permute_14 = torch.ops.aten.permute.default(primals_29, [1, 0])
        addmm_8 = torch.ops.aten.addmm.default(primals_30, view_17, permute_14);  primals_30 = permute_14 = None
        view_24 = torch.ops.aten.view.default(addmm_8, [2, 32, 128]);  addmm_8 = None
        view_25 = torch.ops.aten.view.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, True, 0.1, scale = 0.125)
        getitem_10 = _scaled_dot_product_efficient_attention_1[0]
        getitem_11 = _scaled_dot_product_efficient_attention_1[1]
        getitem_12 = _scaled_dot_product_efficient_attention_1[2]
        getitem_13 = _scaled_dot_product_efficient_attention_1[3];  _scaled_dot_product_efficient_attention_1 = None
        permute_16 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3])
        view_27 = torch.ops.aten.view.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.view.default(view_27, [64, 128]);  view_27 = None
        permute_17 = torch.ops.aten.permute.default(primals_31, [1, 0])
        addmm_9 = torch.ops.aten.addmm.default(primals_32, view_28, permute_17);  primals_32 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.view.default(addmm_9, [2, 32, 128]);  addmm_9 = None
        inductor_lookup_seed_default_3 = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 3)
        inductor_random_default_1 = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_3, 'rand');  inductor_lookup_seed_default_3 = None
        gt_3 = torch.ops.aten.gt.Scalar(inductor_random_default_1, 0.1);  inductor_random_default_1 = None
        mul_15 = torch.ops.aten.mul.Tensor(gt_3, view_29);  view_29 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_15, 1.1111111111111112);  mul_15 = None
        add_13 = torch.ops.aten.add.Tensor(mul_16, add_12);  mul_16 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_3[0]
        getitem_15 = var_mean_3[1];  var_mean_3 = None
        add_14 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        mul_17 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_17, primals_33)
        add_15 = torch.ops.aten.add.Tensor(mul_18, primals_34);  mul_18 = primals_34 = None
        view_30 = torch.ops.aten.view.default(add_15, [64, 128])
        permute_18 = torch.ops.aten.permute.default(primals_35, [1, 0])
        addmm_10 = torch.ops.aten.addmm.default(primals_36, view_30, permute_18);  primals_36 = permute_18 = None
        view_31 = torch.ops.aten.view.default(addmm_10, [2, 32, 512])
        mul_19 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_20 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1 = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_19, add_16);  mul_19 = add_16 = None
        view_32 = torch.ops.aten.view.default(mul_21, [64, 512]);  mul_21 = None
        permute_19 = torch.ops.aten.permute.default(primals_37, [1, 0])
        addmm_11 = torch.ops.aten.addmm.default(primals_38, view_32, permute_19);  primals_38 = permute_19 = None
        view_33 = torch.ops.aten.view.default(addmm_11, [2, 32, 128]);  addmm_11 = None
        inductor_lookup_seed_default_4 = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 4);  inductor_seeds_default = None
        inductor_random_default = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_4, 'rand');  inductor_lookup_seed_default_4 = None
        gt_4 = torch.ops.aten.gt.Scalar(inductor_random_default, 0.1);  inductor_random_default = None
        mul_22 = torch.ops.aten.mul.Tensor(gt_4, view_33);  view_33 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, 1.1111111111111112);  mul_22 = None
        add_17 = torch.ops.aten.add.Tensor(mul_23, add_15);  mul_23 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_4[0]
        getitem_17 = var_mean_4[1];  var_mean_4 = None
        add_18 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_17, getitem_17)
        mul_24 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, primals_39);  mul_24 = None
        add_19 = torch.ops.aten.add.Tensor(mul_25, primals_40);  mul_25 = primals_40 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_4);  sub_5 = None
        div = torch.ops.aten.div.Tensor(rsqrt_4, 128);  rsqrt_4 = None
        permute_22 = torch.ops.aten.permute.default(view_32, [1, 0]);  view_32 = None
        permute_25 = torch.ops.aten.permute.default(view_30, [1, 0]);  view_30 = None
        div_1 = torch.ops.aten.div.Tensor(rsqrt_3, 128);  rsqrt_3 = None
        permute_33 = torch.ops.aten.permute.default(view_17, [1, 0]);  view_17 = None
        div_2 = torch.ops.aten.div.Tensor(rsqrt_2, 128);  rsqrt_2 = None
        permute_44 = torch.ops.aten.permute.default(view_15, [1, 0]);  view_15 = None
        permute_47 = torch.ops.aten.permute.default(view_13, [1, 0]);  view_13 = None
        div_3 = torch.ops.aten.div.Tensor(rsqrt_1, 128);  rsqrt_1 = None
        permute_55 = torch.ops.aten.permute.default(view, [1, 0]);  view = None
        div_4 = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        return (add_19, primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, expand_1, mul, gt, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, gt_1, mul_6, addmm_4, gt_2, mul_13, permute_11, permute_13, permute_15, getitem_10, getitem_11, getitem_12, getitem_13, gt_3, mul_17, addmm_10, gt_4, mul_26, div, permute_22, permute_25, div_1, permute_33, div_2, permute_44, permute_47, div_3, permute_55, div_4)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf1, (1, 512), dtype=torch.int64, is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf2, (1, 512), dtype=torch.int64, is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 15627264, device=device(type='cuda', index=0))
    reader.tensor(buf3, (30522, 128), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2, 128), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf5, (512, 128), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf6, (128,), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf7, (128,), is_leaf=True)  # primals_8
    buf8 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf8, (128, 128), (1, 128), is_leaf=True)  # primals_9
    buf9 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf9, (128,), is_leaf=True)  # primals_10
    buf10 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf10, (128, 128), (1, 128), is_leaf=True)  # primals_11
    buf11 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf11, (128,), is_leaf=True)  # primals_12
    buf12 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf12, (128, 128), (1, 128), is_leaf=True)  # primals_13
    buf13 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf13, (128,), is_leaf=True)  # primals_14
    buf14 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf14, (128, 128), (1, 128), is_leaf=True)  # primals_15
    buf15 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf15, (128,), is_leaf=True)  # primals_16
    buf16 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf16, (128,), is_leaf=True)  # primals_17
    buf17 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf17, (128,), is_leaf=True)  # primals_18
    buf18 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf18, (512, 128), (1, 512), is_leaf=True)  # primals_19
    buf19 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf19, (512,), is_leaf=True)  # primals_20
    buf20 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf20, (128, 512), (1, 128), is_leaf=True)  # primals_21
    buf21 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf21, (128,), is_leaf=True)  # primals_22
    buf22 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf22, (128,), is_leaf=True)  # primals_23
    buf23 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf23, (128,), is_leaf=True)  # primals_24
    buf24 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf24, (128, 128), (1, 128), is_leaf=True)  # primals_25
    buf25 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf25, (128,), is_leaf=True)  # primals_26
    buf26 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf26, (128, 128), (1, 128), is_leaf=True)  # primals_27
    buf27 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf27, (128,), is_leaf=True)  # primals_28
    buf28 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf28, (128, 128), (1, 128), is_leaf=True)  # primals_29
    buf29 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf29, (128,), is_leaf=True)  # primals_30
    buf30 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf30, (128, 128), (1, 128), is_leaf=True)  # primals_31
    buf31 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf31, (128,), is_leaf=True)  # primals_32
    buf32 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf32, (128,), is_leaf=True)  # primals_33
    buf33 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf33, (128,), is_leaf=True)  # primals_34
    buf34 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf34, (512, 128), (1, 512), is_leaf=True)  # primals_35
    buf35 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf35, (512,), is_leaf=True)  # primals_36
    buf36 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf36, (128, 512), (1, 128), is_leaf=True)  # primals_37
    buf37 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf37, (128,), is_leaf=True)  # primals_38
    buf38 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf38, (128,), is_leaf=True)  # primals_39
    buf39 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf39, (128,), is_leaf=True)  # primals_40
    buf40 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf40, (128, 128), (1, 128), is_leaf=True)  # primals_41
    buf41 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf41, (128,), is_leaf=True)  # primals_42
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)
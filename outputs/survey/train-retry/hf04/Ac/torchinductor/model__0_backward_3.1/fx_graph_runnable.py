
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

torch._inductor.config.fx_graph_cache = False
torch._inductor.config.fx_graph_remote_cache = False
torch._inductor.config.max_autotune = False
torch._inductor.config.freezing = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train-retry/hf04/Ac'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
torch._functorch.config.enable_remote_autograd_cache = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = False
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



    def forward(self, primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, expand_1, mul, gt, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, gt_1, mul_6, addmm_4, gt_2, mul_13, permute_11, permute_13, permute_15, getitem_10, getitem_11, getitem_12, getitem_13, gt_3, mul_17, addmm_10, gt_4, mul_26, div, permute_22, permute_25, div_1, permute_33, div_2, permute_44, permute_47, div_3, permute_55, div_4, tangents_1):
        mul_27 = torch.ops.aten.mul.Tensor(tangents_1, primals_39);  primals_39 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, 128)
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_27, [2], True)
        mul_29 = torch.ops.aten.mul.Tensor(mul_27, mul_26);  mul_27 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_29, [2], True);  mul_29 = None
        mul_30 = torch.ops.aten.mul.Tensor(mul_26, sum_2);  sum_2 = None
        sub_6 = torch.ops.aten.sub.Tensor(mul_28, sum_1);  mul_28 = sum_1 = None
        sub_7 = torch.ops.aten.sub.Tensor(sub_6, mul_30);  sub_6 = mul_30 = None
        mul_31 = torch.ops.aten.mul.Tensor(div, sub_7);  div = sub_7 = None
        mul_32 = torch.ops.aten.mul.Tensor(tangents_1, mul_26);  mul_26 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_32, [0, 1]);  mul_32 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(tangents_1, [0, 1]);  tangents_1 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(gt_4, torch.float32);  gt_4 = None
        mul_33 = torch.ops.aten.mul.Tensor(convert_element_type_1, 1.1111111111111112);  convert_element_type_1 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_31, mul_33);  mul_33 = None
        view_34 = torch.ops.aten.view.default(mul_34, [64, 128]);  mul_34 = None
        permute_19 = torch.ops.aten.permute.default(primals_37, [1, 0]);  primals_37 = None
        permute_21 = torch.ops.aten.permute.default(permute_19, [1, 0]);  permute_19 = None
        mm = torch.ops.aten.mm.default(view_34, permute_21);  permute_21 = None
        mm_1 = torch.ops.aten.mm.default(permute_22, view_34);  permute_22 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(view_34, [0], True);  view_34 = None
        view_35 = torch.ops.aten.view.default(sum_5, [128]);  sum_5 = None
        permute_23 = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        view_36 = torch.ops.aten.view.default(mm, [2, 32, 512]);  mm = None
        view_31 = torch.ops.aten.view.default(addmm_10, [2, 32, 512]);  addmm_10 = None
        mul_20 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476)
        erf_1 = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_36 = torch.ops.aten.mul.Tensor(add_16, 0.5);  add_16 = None
        mul_37 = torch.ops.aten.mul.Tensor(view_31, view_31)
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, -0.5);  mul_37 = None
        exp = torch.ops.aten.exp.default(mul_38);  mul_38 = None
        mul_39 = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_40 = torch.ops.aten.mul.Tensor(view_31, mul_39);  view_31 = mul_39 = None
        add_21 = torch.ops.aten.add.Tensor(mul_36, mul_40);  mul_36 = mul_40 = None
        mul_41 = torch.ops.aten.mul.Tensor(view_36, add_21);  view_36 = add_21 = None
        view_37 = torch.ops.aten.view.default(mul_41, [64, 512]);  mul_41 = None
        permute_18 = torch.ops.aten.permute.default(primals_35, [1, 0]);  primals_35 = None
        permute_24 = torch.ops.aten.permute.default(permute_18, [1, 0]);  permute_18 = None
        mm_2 = torch.ops.aten.mm.default(view_37, permute_24);  permute_24 = None
        mm_3 = torch.ops.aten.mm.default(permute_25, view_37);  permute_25 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(view_37, [0], True);  view_37 = None
        view_38 = torch.ops.aten.view.default(sum_6, [512]);  sum_6 = None
        permute_26 = torch.ops.aten.permute.default(mm_3, [1, 0]);  mm_3 = None
        view_39 = torch.ops.aten.view.default(mm_2, [2, 32, 128]);  mm_2 = None
        add_22 = torch.ops.aten.add.Tensor(mul_31, view_39);  mul_31 = view_39 = None
        mul_43 = torch.ops.aten.mul.Tensor(add_22, primals_33);  primals_33 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, 128)
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_43, [2], True)
        mul_45 = torch.ops.aten.mul.Tensor(mul_43, mul_17);  mul_43 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_45, [2], True);  mul_45 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_17, sum_8);  sum_8 = None
        sub_9 = torch.ops.aten.sub.Tensor(mul_44, sum_7);  mul_44 = sum_7 = None
        sub_10 = torch.ops.aten.sub.Tensor(sub_9, mul_46);  sub_9 = mul_46 = None
        mul_47 = torch.ops.aten.mul.Tensor(div_1, sub_10);  div_1 = sub_10 = None
        mul_48 = torch.ops.aten.mul.Tensor(add_22, mul_17);  mul_17 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_48, [0, 1]);  mul_48 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(add_22, [0, 1]);  add_22 = None
        convert_element_type_2 = torch.ops.prims.convert_element_type.default(gt_3, torch.float32);  gt_3 = None
        mul_49 = torch.ops.aten.mul.Tensor(convert_element_type_2, 1.1111111111111112);  convert_element_type_2 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_47, mul_49);  mul_49 = None
        view_40 = torch.ops.aten.view.default(mul_50, [64, 128]);  mul_50 = None
        permute_17 = torch.ops.aten.permute.default(primals_31, [1, 0]);  primals_31 = None
        permute_27 = torch.ops.aten.permute.default(permute_17, [1, 0]);  permute_17 = None
        mm_4 = torch.ops.aten.mm.default(view_40, permute_27);  permute_27 = None
        permute_16 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3])
        view_27 = torch.ops.aten.view.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.view.default(view_27, [64, 128]);  view_27 = None
        permute_28 = torch.ops.aten.permute.default(view_28, [1, 0]);  view_28 = None
        mm_5 = torch.ops.aten.mm.default(permute_28, view_40);  permute_28 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(view_40, [0], True);  view_40 = None
        view_41 = torch.ops.aten.view.default(sum_11, [128]);  sum_11 = None
        permute_29 = torch.ops.aten.permute.default(mm_5, [1, 0]);  mm_5 = None
        view_42 = torch.ops.aten.view.default(mm_4, [2, 32, 128]);  mm_4 = None
        view_43 = torch.ops.aten.view.default(view_42, [2, 32, 2, 64]);  view_42 = None
        permute_30 = torch.ops.aten.permute.default(view_43, [0, 2, 1, 3]);  view_43 = None
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_30, permute_11, permute_13, permute_15, expand_3, getitem_10, getitem_11, getitem_12, getitem_13, 0.1, [True, True, True, False], scale = 0.125);  permute_30 = permute_11 = permute_13 = permute_15 = getitem_10 = getitem_11 = getitem_12 = getitem_13 = None
        getitem_18 = _scaled_dot_product_efficient_attention_backward[0]
        getitem_19 = _scaled_dot_product_efficient_attention_backward[1]
        getitem_20 = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None
        permute_31 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_45 = torch.ops.aten.view.default(permute_31, [2, 32, 128]);  permute_31 = None
        view_46 = torch.ops.aten.view.default(view_45, [64, 128]);  view_45 = None
        permute_14 = torch.ops.aten.permute.default(primals_29, [1, 0]);  primals_29 = None
        permute_32 = torch.ops.aten.permute.default(permute_14, [1, 0]);  permute_14 = None
        mm_6 = torch.ops.aten.mm.default(view_46, permute_32);  permute_32 = None
        mm_7 = torch.ops.aten.mm.default(permute_33, view_46)
        sum_12 = torch.ops.aten.sum.dim_IntList(view_46, [0], True);  view_46 = None
        view_47 = torch.ops.aten.view.default(sum_12, [128]);  sum_12 = None
        permute_34 = torch.ops.aten.permute.default(mm_7, [1, 0]);  mm_7 = None
        view_48 = torch.ops.aten.view.default(mm_6, [2, 32, 128]);  mm_6 = None
        add_23 = torch.ops.aten.add.Tensor(mul_47, view_48);  mul_47 = view_48 = None
        permute_35 = torch.ops.aten.permute.default(getitem_19, [0, 2, 1, 3]);  getitem_19 = None
        view_49 = torch.ops.aten.view.default(permute_35, [2, 32, 128]);  permute_35 = None
        view_50 = torch.ops.aten.view.default(view_49, [64, 128]);  view_49 = None
        permute_12 = torch.ops.aten.permute.default(primals_27, [1, 0]);  primals_27 = None
        permute_36 = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        mm_8 = torch.ops.aten.mm.default(view_50, permute_36);  permute_36 = None
        mm_9 = torch.ops.aten.mm.default(permute_33, view_50)
        sum_13 = torch.ops.aten.sum.dim_IntList(view_50, [0], True);  view_50 = None
        view_51 = torch.ops.aten.view.default(sum_13, [128]);  sum_13 = None
        permute_38 = torch.ops.aten.permute.default(mm_9, [1, 0]);  mm_9 = None
        view_52 = torch.ops.aten.view.default(mm_8, [2, 32, 128]);  mm_8 = None
        add_24 = torch.ops.aten.add.Tensor(add_23, view_52);  add_23 = view_52 = None
        permute_39 = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_53 = torch.ops.aten.view.default(permute_39, [2, 32, 128]);  permute_39 = None
        view_54 = torch.ops.aten.view.default(view_53, [64, 128]);  view_53 = None
        permute_10 = torch.ops.aten.permute.default(primals_25, [1, 0]);  primals_25 = None
        permute_40 = torch.ops.aten.permute.default(permute_10, [1, 0]);  permute_10 = None
        mm_10 = torch.ops.aten.mm.default(view_54, permute_40);  permute_40 = None
        mm_11 = torch.ops.aten.mm.default(permute_33, view_54);  permute_33 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(view_54, [0], True);  view_54 = None
        view_55 = torch.ops.aten.view.default(sum_14, [128]);  sum_14 = None
        permute_42 = torch.ops.aten.permute.default(mm_11, [1, 0]);  mm_11 = None
        view_56 = torch.ops.aten.view.default(mm_10, [2, 32, 128]);  mm_10 = None
        add_25 = torch.ops.aten.add.Tensor(add_24, view_56);  add_24 = view_56 = None
        mul_52 = torch.ops.aten.mul.Tensor(add_25, primals_23);  primals_23 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_52, 128)
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_52, [2], True)
        mul_54 = torch.ops.aten.mul.Tensor(mul_52, mul_13);  mul_52 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_54, [2], True);  mul_54 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_13, sum_16);  sum_16 = None
        sub_12 = torch.ops.aten.sub.Tensor(mul_53, sum_15);  mul_53 = sum_15 = None
        sub_13 = torch.ops.aten.sub.Tensor(sub_12, mul_55);  sub_12 = mul_55 = None
        mul_56 = torch.ops.aten.mul.Tensor(div_2, sub_13);  div_2 = sub_13 = None
        mul_57 = torch.ops.aten.mul.Tensor(add_25, mul_13);  mul_13 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(mul_57, [0, 1]);  mul_57 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(add_25, [0, 1]);  add_25 = None
        convert_element_type_3 = torch.ops.prims.convert_element_type.default(gt_2, torch.float32);  gt_2 = None
        mul_58 = torch.ops.aten.mul.Tensor(convert_element_type_3, 1.1111111111111112);  convert_element_type_3 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_56, mul_58);  mul_58 = None
        view_57 = torch.ops.aten.view.default(mul_59, [64, 128]);  mul_59 = None
        permute_9 = torch.ops.aten.permute.default(primals_21, [1, 0]);  primals_21 = None
        permute_43 = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        mm_12 = torch.ops.aten.mm.default(view_57, permute_43);  permute_43 = None
        mm_13 = torch.ops.aten.mm.default(permute_44, view_57);  permute_44 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(view_57, [0], True);  view_57 = None
        view_58 = torch.ops.aten.view.default(sum_19, [128]);  sum_19 = None
        permute_45 = torch.ops.aten.permute.default(mm_13, [1, 0]);  mm_13 = None
        view_59 = torch.ops.aten.view.default(mm_12, [2, 32, 512]);  mm_12 = None
        view_14 = torch.ops.aten.view.default(addmm_4, [2, 32, 512]);  addmm_4 = None
        mul_9 = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476)
        erf = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_61 = torch.ops.aten.mul.Tensor(add_9, 0.5);  add_9 = None
        mul_62 = torch.ops.aten.mul.Tensor(view_14, view_14)
        mul_63 = torch.ops.aten.mul.Tensor(mul_62, -0.5);  mul_62 = None
        exp_1 = torch.ops.aten.exp.default(mul_63);  mul_63 = None
        mul_64 = torch.ops.aten.mul.Tensor(exp_1, 0.3989422804014327);  exp_1 = None
        mul_65 = torch.ops.aten.mul.Tensor(view_14, mul_64);  view_14 = mul_64 = None
        add_27 = torch.ops.aten.add.Tensor(mul_61, mul_65);  mul_61 = mul_65 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_59, add_27);  view_59 = add_27 = None
        view_60 = torch.ops.aten.view.default(mul_66, [64, 512]);  mul_66 = None
        permute_8 = torch.ops.aten.permute.default(primals_19, [1, 0]);  primals_19 = None
        permute_46 = torch.ops.aten.permute.default(permute_8, [1, 0]);  permute_8 = None
        mm_14 = torch.ops.aten.mm.default(view_60, permute_46);  permute_46 = None
        mm_15 = torch.ops.aten.mm.default(permute_47, view_60);  permute_47 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(view_60, [0], True);  view_60 = None
        view_61 = torch.ops.aten.view.default(sum_20, [512]);  sum_20 = None
        permute_48 = torch.ops.aten.permute.default(mm_15, [1, 0]);  mm_15 = None
        view_62 = torch.ops.aten.view.default(mm_14, [2, 32, 128]);  mm_14 = None
        add_28 = torch.ops.aten.add.Tensor(mul_56, view_62);  mul_56 = view_62 = None
        mul_68 = torch.ops.aten.mul.Tensor(add_28, primals_17);  primals_17 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, 128)
        sum_21 = torch.ops.aten.sum.dim_IntList(mul_68, [2], True)
        mul_70 = torch.ops.aten.mul.Tensor(mul_68, mul_6);  mul_68 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_70, [2], True);  mul_70 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_6, sum_22);  sum_22 = None
        sub_15 = torch.ops.aten.sub.Tensor(mul_69, sum_21);  mul_69 = sum_21 = None
        sub_16 = torch.ops.aten.sub.Tensor(sub_15, mul_71);  sub_15 = mul_71 = None
        mul_72 = torch.ops.aten.mul.Tensor(div_3, sub_16);  div_3 = sub_16 = None
        mul_73 = torch.ops.aten.mul.Tensor(add_28, mul_6);  mul_6 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(mul_73, [0, 1]);  mul_73 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(add_28, [0, 1]);  add_28 = None
        convert_element_type_4 = torch.ops.prims.convert_element_type.default(gt_1, torch.float32);  gt_1 = None
        mul_74 = torch.ops.aten.mul.Tensor(convert_element_type_4, 1.1111111111111112);  convert_element_type_4 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_72, mul_74);  mul_74 = None
        view_63 = torch.ops.aten.view.default(mul_75, [64, 128]);  mul_75 = None
        permute_7 = torch.ops.aten.permute.default(primals_15, [1, 0]);  primals_15 = None
        permute_49 = torch.ops.aten.permute.default(permute_7, [1, 0]);  permute_7 = None
        mm_16 = torch.ops.aten.mm.default(view_63, permute_49);  permute_49 = None
        permute_6 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3])
        view_10 = torch.ops.aten.view.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.view.default(view_10, [64, 128]);  view_10 = None
        permute_50 = torch.ops.aten.permute.default(view_11, [1, 0]);  view_11 = None
        mm_17 = torch.ops.aten.mm.default(permute_50, view_63);  permute_50 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(view_63, [0], True);  view_63 = None
        view_64 = torch.ops.aten.view.default(sum_25, [128]);  sum_25 = None
        permute_51 = torch.ops.aten.permute.default(mm_17, [1, 0]);  mm_17 = None
        view_65 = torch.ops.aten.view.default(mm_16, [2, 32, 128]);  mm_16 = None
        view_66 = torch.ops.aten.view.default(view_65, [2, 32, 2, 64]);  view_65 = None
        permute_52 = torch.ops.aten.permute.default(view_66, [0, 2, 1, 3]);  view_66 = None
        _scaled_dot_product_efficient_attention_backward_1 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_52, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, 0.1, [True, True, True, False], scale = 0.125);  permute_52 = permute_1 = permute_3 = permute_5 = expand_3 = getitem_2 = getitem_3 = getitem_4 = getitem_5 = None
        getitem_22 = _scaled_dot_product_efficient_attention_backward_1[0]
        getitem_23 = _scaled_dot_product_efficient_attention_backward_1[1]
        getitem_24 = _scaled_dot_product_efficient_attention_backward_1[2];  _scaled_dot_product_efficient_attention_backward_1 = None
        permute_53 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_68 = torch.ops.aten.view.default(permute_53, [2, 32, 128]);  permute_53 = None
        view_69 = torch.ops.aten.view.default(view_68, [64, 128]);  view_68 = None
        permute_4 = torch.ops.aten.permute.default(primals_13, [1, 0]);  primals_13 = None
        permute_54 = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_18 = torch.ops.aten.mm.default(view_69, permute_54);  permute_54 = None
        mm_19 = torch.ops.aten.mm.default(permute_55, view_69)
        sum_26 = torch.ops.aten.sum.dim_IntList(view_69, [0], True);  view_69 = None
        view_70 = torch.ops.aten.view.default(sum_26, [128]);  sum_26 = None
        permute_56 = torch.ops.aten.permute.default(mm_19, [1, 0]);  mm_19 = None
        view_71 = torch.ops.aten.view.default(mm_18, [2, 32, 128]);  mm_18 = None
        add_29 = torch.ops.aten.add.Tensor(mul_72, view_71);  mul_72 = view_71 = None
        permute_57 = torch.ops.aten.permute.default(getitem_23, [0, 2, 1, 3]);  getitem_23 = None
        view_72 = torch.ops.aten.view.default(permute_57, [2, 32, 128]);  permute_57 = None
        view_73 = torch.ops.aten.view.default(view_72, [64, 128]);  view_72 = None
        permute_2 = torch.ops.aten.permute.default(primals_11, [1, 0]);  primals_11 = None
        permute_58 = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        mm_20 = torch.ops.aten.mm.default(view_73, permute_58);  permute_58 = None
        mm_21 = torch.ops.aten.mm.default(permute_55, view_73)
        sum_27 = torch.ops.aten.sum.dim_IntList(view_73, [0], True);  view_73 = None
        view_74 = torch.ops.aten.view.default(sum_27, [128]);  sum_27 = None
        permute_60 = torch.ops.aten.permute.default(mm_21, [1, 0]);  mm_21 = None
        view_75 = torch.ops.aten.view.default(mm_20, [2, 32, 128]);  mm_20 = None
        add_30 = torch.ops.aten.add.Tensor(add_29, view_75);  add_29 = view_75 = None
        permute_61 = torch.ops.aten.permute.default(getitem_22, [0, 2, 1, 3]);  getitem_22 = None
        view_76 = torch.ops.aten.view.default(permute_61, [2, 32, 128]);  permute_61 = None
        view_77 = torch.ops.aten.view.default(view_76, [64, 128]);  view_76 = None
        permute = torch.ops.aten.permute.default(primals_9, [1, 0]);  primals_9 = None
        permute_62 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_22 = torch.ops.aten.mm.default(view_77, permute_62);  permute_62 = None
        mm_23 = torch.ops.aten.mm.default(permute_55, view_77);  permute_55 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(view_77, [0], True);  view_77 = None
        view_78 = torch.ops.aten.view.default(sum_28, [128]);  sum_28 = None
        permute_64 = torch.ops.aten.permute.default(mm_23, [1, 0]);  mm_23 = None
        view_79 = torch.ops.aten.view.default(mm_22, [2, 32, 128]);  mm_22 = None
        add_31 = torch.ops.aten.add.Tensor(add_30, view_79);  add_30 = view_79 = None
        convert_element_type_5 = torch.ops.prims.convert_element_type.default(gt, torch.float32);  gt = None
        mul_76 = torch.ops.aten.mul.Tensor(convert_element_type_5, 1.1111111111111112);  convert_element_type_5 = None
        mul_77 = torch.ops.aten.mul.Tensor(add_31, mul_76);  add_31 = mul_76 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_77, primals_7);  primals_7 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, 128)
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_79, [2], True)
        mul_81 = torch.ops.aten.mul.Tensor(mul_79, mul);  mul_79 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(mul_81, [2], True);  mul_81 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul, sum_30);  sum_30 = None
        sub_18 = torch.ops.aten.sub.Tensor(mul_80, sum_29);  mul_80 = sum_29 = None
        sub_19 = torch.ops.aten.sub.Tensor(sub_18, mul_82);  sub_18 = mul_82 = None
        mul_83 = torch.ops.aten.mul.Tensor(div_4, sub_19);  div_4 = sub_19 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_77, mul);  mul = None
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_84, [0, 1]);  mul_84 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_77, [0, 1]);  mul_77 = None
        sum_33 = torch.ops.aten.sum.dim_IntList(mul_83, [0], True)
        slice_1 = torch.ops.aten.slice.Tensor(primals_2, 1, 0, 32);  primals_2 = None
        ge_1 = torch.ops.aten.ge.Scalar(slice_1, 0)
        lt = torch.ops.aten.lt.Scalar(slice_1, 512)
        bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(ge_1, lt);  ge_1 = lt = None
        ne = torch.ops.aten.ne.Scalar(slice_1, -1)
        bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, ne);  bitwise_and_2 = ne = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(bitwise_and_3, -1);  bitwise_and_3 = None
        full_default_6 = torch.ops.aten.full.default([512, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_6, unsqueeze_9, [slice_1], sum_33);  full_default_6 = unsqueeze_9 = slice_1 = sum_33 = None
        ge_2 = torch.ops.aten.ge.Scalar(expand_1, 0)
        lt_1 = torch.ops.aten.lt.Scalar(expand_1, 2)
        bitwise_and_4 = torch.ops.aten.bitwise_and.Tensor(ge_2, lt_1);  ge_2 = lt_1 = None
        ne_1 = torch.ops.aten.ne.Scalar(expand_1, -1)
        bitwise_and_5 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_4, ne_1);  bitwise_and_4 = ne_1 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1);  bitwise_and_5 = None
        full_default_7 = torch.ops.aten.full.default([2, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate_1 = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_7, unsqueeze_10, [expand_1], mul_83);  full_default_7 = unsqueeze_10 = expand_1 = None
        ge_3 = torch.ops.aten.ge.Scalar(primals_1, 0)
        lt_2 = torch.ops.aten.lt.Scalar(primals_1, 30522)
        bitwise_and_6 = torch.ops.aten.bitwise_and.Tensor(ge_3, lt_2);  ge_3 = lt_2 = None
        ne_2 = torch.ops.aten.ne.Scalar(primals_1, 0)
        bitwise_and_7 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_6, ne_2);  bitwise_and_6 = ne_2 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(bitwise_and_7, -1);  bitwise_and_7 = None
        full_default_8 = torch.ops.aten.full.default([30522, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate_2 = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_8, unsqueeze_11, [primals_1], mul_83);  full_default_8 = unsqueeze_11 = primals_1 = mul_83 = None
        return (None, None, None, _unsafe_masked_index_put_accumulate_2, _unsafe_masked_index_put_accumulate_1, _unsafe_masked_index_put_accumulate, sum_31, sum_32, permute_64, view_78, permute_60, view_74, permute_56, view_70, permute_51, view_64, sum_23, sum_24, permute_48, view_61, permute_45, view_58, sum_17, sum_18, permute_42, view_55, permute_38, view_51, permute_34, view_47, permute_29, view_41, sum_9, sum_10, permute_26, view_38, permute_23, view_35, sum_3, sum_4, None, None)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf1, (1, 512), dtype=torch.int64, is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf2, (128,), is_leaf=True)  # primals_7
    buf3 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf3, (128, 128), (1, 128), is_leaf=True)  # primals_9
    buf4 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf4, (128, 128), (1, 128), is_leaf=True)  # primals_11
    buf5 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf5, (128, 128), (1, 128), is_leaf=True)  # primals_13
    buf6 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf6, (128, 128), (1, 128), is_leaf=True)  # primals_15
    buf7 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf7, (128,), is_leaf=True)  # primals_17
    buf8 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf8, (512, 128), (1, 512), is_leaf=True)  # primals_19
    buf9 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf9, (128, 512), (1, 128), is_leaf=True)  # primals_21
    buf10 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf10, (128,), is_leaf=True)  # primals_23
    buf11 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf11, (128, 128), (1, 128), is_leaf=True)  # primals_25
    buf12 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf12, (128, 128), (1, 128), is_leaf=True)  # primals_27
    buf13 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf13, (128, 128), (1, 128), is_leaf=True)  # primals_29
    buf14 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf14, (128, 128), (1, 128), is_leaf=True)  # primals_31
    buf15 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf15, (128,), is_leaf=True)  # primals_33
    buf16 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf16, (512, 128), (1, 512), is_leaf=True)  # primals_35
    buf17 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf17, (128, 512), (1, 128), is_leaf=True)  # primals_37
    buf18 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf18, (128,), is_leaf=True)  # primals_39
    buf19 = reader.storage(None, 256, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf19, (2, 32), (0, 1), dtype=torch.int64, is_leaf=True)  # expand_1
    buf20 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf20, (2, 32, 128), is_leaf=True)  # mul
    buf21 = reader.storage(None, 8192, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf21, (2, 32, 128), dtype=torch.bool, is_leaf=True)  # gt
    buf22 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf22, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_1
    buf23 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf23, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_3
    buf24 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf24, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_5
    buf25 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf25, (2, 2, 32, 32), (1024, 0, 32, 1), is_leaf=True)  # expand_3
    buf26 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf26, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # getitem_2
    buf27 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf27, (2, 2, 32), is_leaf=True)  # getitem_3
    buf28 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf28, (), dtype=torch.int64, is_leaf=True)  # getitem_4
    buf29 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf29, (), dtype=torch.int64, is_leaf=True)  # getitem_5
    buf30 = reader.storage(None, 8192, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf30, (2, 32, 128), dtype=torch.bool, is_leaf=True)  # gt_1
    buf31 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf31, (2, 32, 128), is_leaf=True)  # mul_6
    buf32 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf32, (64, 512), is_leaf=True)  # addmm_4
    buf33 = reader.storage(None, 8192, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf33, (2, 32, 128), dtype=torch.bool, is_leaf=True)  # gt_2
    buf34 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf34, (2, 32, 128), is_leaf=True)  # mul_13
    buf35 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf35, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_11
    buf36 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf36, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_13
    buf37 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf37, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # permute_15
    buf38 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf38, (2, 2, 32, 64), (4096, 64, 128, 1), is_leaf=True)  # getitem_10
    buf39 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf39, (2, 2, 32), is_leaf=True)  # getitem_11
    buf40 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf40, (), dtype=torch.int64, is_leaf=True)  # getitem_12
    buf41 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf41, (), dtype=torch.int64, is_leaf=True)  # getitem_13
    buf42 = reader.storage(None, 8192, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf42, (2, 32, 128), dtype=torch.bool, is_leaf=True)  # gt_3
    buf43 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf43, (2, 32, 128), is_leaf=True)  # mul_17
    buf44 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf44, (64, 512), is_leaf=True)  # addmm_10
    buf45 = reader.storage(None, 8192, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf45, (2, 32, 128), dtype=torch.bool, is_leaf=True)  # gt_4
    buf46 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf46, (2, 32, 128), is_leaf=True)  # mul_26
    buf47 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf47, (2, 32, 1), is_leaf=True)  # div
    buf48 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf48, (512, 64), (1, 512), is_leaf=True)  # permute_22
    buf49 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf49, (128, 64), (1, 128), is_leaf=True)  # permute_25
    buf50 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf50, (2, 32, 1), is_leaf=True)  # div_1
    buf51 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf51, (128, 64), (1, 128), is_leaf=True)  # permute_33
    buf52 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf52, (2, 32, 1), is_leaf=True)  # div_2
    buf53 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf53, (512, 64), (1, 512), is_leaf=True)  # permute_44
    buf54 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf54, (128, 64), (1, 128), is_leaf=True)  # permute_47
    buf55 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf55, (2, 32, 1), is_leaf=True)  # div_3
    buf56 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf56, (128, 64), (1, 128), is_leaf=True)  # permute_55
    buf57 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf57, (2, 32, 1), is_leaf=True)  # div_4
    buf58 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf58, (2, 32, 128), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)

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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train/hf11/Ac'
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



    def forward(self, primals_1, primals_3, primals_4, primals_6, primals_8, primals_10, primals_12, primals_14, primals_16, primals_18, primals_20, primals_22, primals_24, primals_26, primals_28, primals_30, primals_32, primals_34, primals_36, primals_38, primals_40, primals_42, primals_44, primals_46, primals_48, primals_50, primals_52, primals_54, primals_56, primals_58, primals_60, primals_62, primals_64, primals_66, primals_68, primals_70, primals_72, primals_74, primals_76, primals_78, embedding, getitem_1, rsqrt, view_1, getitem_4, cat_3, cat_4, where, getitem_5, getitem_6, getitem_7, getitem_8, view_8, addmm_2, view_10, mul_14, view_12, getitem_15, cat_7, cat_8, getitem_16, getitem_17, getitem_18, getitem_19, view_19, addmm_6, view_21, mul_25, view_23, getitem_26, cat_11, cat_12, getitem_27, getitem_28, getitem_29, getitem_30, view_30, addmm_10, view_32, mul_36, view_34, getitem_37, cat_15, cat_16, getitem_38, getitem_39, getitem_40, getitem_41, view_41, addmm_14, view_43, mul_47, view_45, getitem_48, cat_19, cat_20, getitem_49, getitem_50, getitem_51, getitem_52, view_52, addmm_18, view_54, mul_58, view_56, getitem_59, cat_23, cat_24, getitem_60, getitem_61, getitem_62, getitem_63, view_63, addmm_22, view_65, mul_69, view_67, div, div_1, div_3, div_5, div_7, div_9, tangents_1):
        view_69 = torch.ops.aten.view.default(tangents_1, [64, 50304]);  tangents_1 = None
        permute_37 = torch.ops.aten.permute.default(view_69, [1, 0])
        mm_1 = torch.ops.aten.mm.default(permute_37, view_67);  permute_37 = view_67 = None
        permute_36 = torch.ops.aten.permute.default(primals_78, [1, 0]);  primals_78 = None
        permute_39 = torch.ops.aten.permute.default(permute_36, [1, 0]);  permute_36 = None
        mm_2 = torch.ops.aten.mm.default(view_69, permute_39);  view_69 = permute_39 = None
        view_70 = torch.ops.aten.view.default(mm_2, [2, 32, 512]);  mm_2 = None
        mul_72 = torch.ops.aten.mul.Tensor(view_70, primals_76);  primals_76 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, 512)
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_72, [2], True)
        mul_74 = torch.ops.aten.mul.Tensor(mul_72, mul_69);  mul_72 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_74, [2], True);  mul_74 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_69, sum_2);  sum_2 = None
        sub_16 = torch.ops.aten.sub.Tensor(mul_73, sum_1);  mul_73 = sum_1 = None
        sub_17 = torch.ops.aten.sub.Tensor(sub_16, mul_75);  sub_16 = mul_75 = None
        mul_76 = torch.ops.aten.mul.Tensor(div, sub_17);  div = sub_17 = None
        mul_77 = torch.ops.aten.mul.Tensor(view_70, mul_69);  mul_69 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_77, [0, 1]);  mul_77 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(view_70, [0, 1]);  view_70 = None
        view_71 = torch.ops.aten.view.default(mul_76, [64, 512])
        permute_35 = torch.ops.aten.permute.default(primals_74, [1, 0]);  primals_74 = None
        permute_41 = torch.ops.aten.permute.default(permute_35, [1, 0]);  permute_35 = None
        mm_3 = torch.ops.aten.mm.default(view_71, permute_41);  permute_41 = None
        permute_42 = torch.ops.aten.permute.default(view_71, [1, 0])
        mm_4 = torch.ops.aten.mm.default(permute_42, view_65);  view_65 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(view_71, [0], True)
        view_72 = torch.ops.aten.view.default(sum_5, [512]);  sum_5 = None
        view_73 = torch.ops.aten.view.default(mm_3, [2, 32, 2048]);  mm_3 = None
        view_64 = torch.ops.aten.view.default(addmm_22, [2, 32, 2048]);  addmm_22 = None
        mul_67 = torch.ops.aten.mul.Tensor(view_64, 0.7071067811865476)
        erf_5 = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_54 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_79 = torch.ops.aten.mul.Tensor(add_54, 0.5);  add_54 = None
        mul_80 = torch.ops.aten.mul.Tensor(view_64, view_64)
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, -0.5);  mul_80 = None
        exp = torch.ops.aten.exp.default(mul_81);  mul_81 = None
        mul_82 = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_83 = torch.ops.aten.mul.Tensor(view_64, mul_82);  view_64 = mul_82 = None
        add_60 = torch.ops.aten.add.Tensor(mul_79, mul_83);  mul_79 = mul_83 = None
        mul_84 = torch.ops.aten.mul.Tensor(view_73, add_60);  view_73 = add_60 = None
        view_74 = torch.ops.aten.view.default(mul_84, [64, 2048]);  mul_84 = None
        permute_34 = torch.ops.aten.permute.default(primals_72, [1, 0]);  primals_72 = None
        permute_45 = torch.ops.aten.permute.default(permute_34, [1, 0]);  permute_34 = None
        mm_5 = torch.ops.aten.mm.default(view_74, permute_45);  permute_45 = None
        permute_46 = torch.ops.aten.permute.default(view_74, [1, 0])
        mm_6 = torch.ops.aten.mm.default(permute_46, view_63);  permute_46 = view_63 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(view_74, [0], True);  view_74 = None
        view_75 = torch.ops.aten.view.default(sum_6, [2048]);  sum_6 = None
        view_76 = torch.ops.aten.view.default(mm_5, [2, 32, 512]);  mm_5 = None
        mul_86 = torch.ops.aten.mul.Tensor(view_76, primals_70);  primals_70 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, 512)
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_86, [2], True)
        mul_88 = torch.ops.aten.mul.Tensor(mul_86, mul_58);  mul_86 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_88, [2], True);  mul_88 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_58, sum_8);  sum_8 = None
        sub_19 = torch.ops.aten.sub.Tensor(mul_87, sum_7);  mul_87 = sum_7 = None
        sub_20 = torch.ops.aten.sub.Tensor(sub_19, mul_89);  sub_19 = mul_89 = None
        mul_90 = torch.ops.aten.mul.Tensor(div_1, sub_20);  sub_20 = None
        mul_91 = torch.ops.aten.mul.Tensor(view_76, mul_58)
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_91, [0, 1]);  mul_91 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(view_76, [0, 1]);  view_76 = None
        add_61 = torch.ops.aten.add.Tensor(mul_76, mul_90);  mul_76 = mul_90 = None
        permute_33 = torch.ops.aten.permute.default(primals_68, [1, 0]);  primals_68 = None
        permute_49 = torch.ops.aten.permute.default(permute_33, [1, 0]);  permute_33 = None
        mm_7 = torch.ops.aten.mm.default(view_71, permute_49);  permute_49 = None
        permute_32 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3])
        view_60 = torch.ops.aten.view.default(permute_32, [2, 32, -1]);  permute_32 = None
        view_61 = torch.ops.aten.view.default(view_60, [64, 512]);  view_60 = None
        mm_8 = torch.ops.aten.mm.default(permute_42, view_61);  permute_42 = view_61 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(view_71, [0], True);  view_71 = None
        view_78 = torch.ops.aten.view.default(sum_11, [512]);  sum_11 = None
        view_79 = torch.ops.aten.view.default(mm_7, [2, 32, 512]);  mm_7 = None
        view_80 = torch.ops.aten.view.default(view_79, [2, 32, 8, 64]);  view_79 = None
        permute_53 = torch.ops.aten.permute.default(view_80, [0, 2, 1, 3]);  view_80 = None
        expand_4 = torch.ops.aten.expand.default(where, [2, 8, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_53, cat_23, cat_24, getitem_59, expand_4, getitem_60, getitem_61, getitem_62, getitem_63, 0.0, [True, True, True, False], scale = 0.125);  permute_53 = cat_23 = cat_24 = getitem_59 = getitem_60 = getitem_61 = getitem_62 = getitem_63 = None
        getitem_68 = _scaled_dot_product_efficient_attention_backward[0]
        getitem_69 = _scaled_dot_product_efficient_attention_backward[1]
        getitem_70 = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None
        slice_52 = torch.ops.aten.slice.Tensor(getitem_69, 3, 0, 16)
        slice_53 = torch.ops.aten.slice.Tensor(getitem_69, 3, 16, 64);  getitem_69 = None
        slice_54 = torch.ops.aten.slice.Tensor(getitem_68, 3, 0, 16)
        slice_55 = torch.ops.aten.slice.Tensor(getitem_68, 3, 16, 64);  getitem_68 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul = torch.ops.aten.mul.Tensor(convert_element_type, primals_3);  convert_element_type = primals_3 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_3 = torch.ops.aten.expand.default(unsqueeze_11, [1, 32, 2, 8]);  unsqueeze_11 = None
        clone = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view = torch.ops.aten.view.default(clone, [1, 32, 16]);  clone = None
        sin = torch.ops.aten.sin.default(view)
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None
        mul_92 = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_13)
        slice_56 = torch.ops.aten.slice.Tensor(mul_92, 3, 0, 8)
        slice_57 = torch.ops.aten.slice.Tensor(mul_92, 3, 8, 16);  mul_92 = None
        neg_12 = torch.ops.aten.neg.default(slice_56);  slice_56 = None
        full_default_13 = torch.ops.aten.full.default([2, 8, 32, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter = torch.ops.aten.slice_scatter.default(full_default_13, neg_12, 3, 8, 9223372036854775807);  neg_12 = None
        slice_scatter_1 = torch.ops.aten.slice_scatter.default(full_default_13, slice_57, 3, 0, 8);  slice_57 = None
        add_62 = torch.ops.aten.add.Tensor(slice_scatter, slice_scatter_1);  slice_scatter = slice_scatter_1 = None
        cos = torch.ops.aten.cos.default(view);  view = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None
        mul_93 = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_12);  slice_52 = None
        add_63 = torch.ops.aten.add.Tensor(add_62, mul_93);  add_62 = mul_93 = None
        mul_94 = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_13)
        slice_58 = torch.ops.aten.slice.Tensor(mul_94, 3, 0, 8)
        slice_59 = torch.ops.aten.slice.Tensor(mul_94, 3, 8, 16);  mul_94 = None
        neg_13 = torch.ops.aten.neg.default(slice_58);  slice_58 = None
        slice_scatter_2 = torch.ops.aten.slice_scatter.default(full_default_13, neg_13, 3, 8, 9223372036854775807);  neg_13 = None
        slice_scatter_3 = torch.ops.aten.slice_scatter.default(full_default_13, slice_59, 3, 0, 8);  slice_59 = None
        add_64 = torch.ops.aten.add.Tensor(slice_scatter_2, slice_scatter_3);  slice_scatter_2 = slice_scatter_3 = None
        mul_95 = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_12);  slice_54 = None
        add_65 = torch.ops.aten.add.Tensor(add_64, mul_95);  add_64 = mul_95 = None
        full_default_17 = torch.ops.aten.full.default([2, 8, 32, 64], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter_4 = torch.ops.aten.slice_scatter.default(full_default_17, slice_53, 3, 16, 9223372036854775807);  slice_53 = None
        slice_scatter_5 = torch.ops.aten.slice_scatter.default(full_default_17, add_63, 3, 0, 16);  add_63 = None
        add_66 = torch.ops.aten.add.Tensor(slice_scatter_4, slice_scatter_5);  slice_scatter_4 = slice_scatter_5 = None
        slice_scatter_6 = torch.ops.aten.slice_scatter.default(full_default_17, slice_55, 3, 16, 9223372036854775807);  slice_55 = None
        slice_scatter_7 = torch.ops.aten.slice_scatter.default(full_default_17, add_65, 3, 0, 16);  add_65 = None
        add_67 = torch.ops.aten.add.Tensor(slice_scatter_6, slice_scatter_7);  slice_scatter_6 = slice_scatter_7 = None
        cat_25 = torch.ops.aten.cat.default([add_67, add_66, getitem_70], 3);  add_67 = add_66 = getitem_70 = None
        permute_54 = torch.ops.aten.permute.default(cat_25, [0, 2, 1, 3]);  cat_25 = None
        clone_2 = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format);  permute_54 = None
        view_82 = torch.ops.aten.view.default(clone_2, [2, 32, 1536]);  clone_2 = None
        view_83 = torch.ops.aten.view.default(view_82, [64, 1536]);  view_82 = None
        permute_30 = torch.ops.aten.permute.default(primals_66, [1, 0]);  primals_66 = None
        permute_55 = torch.ops.aten.permute.default(permute_30, [1, 0]);  permute_30 = None
        mm_9 = torch.ops.aten.mm.default(view_83, permute_55);  permute_55 = None
        permute_56 = torch.ops.aten.permute.default(view_83, [1, 0])
        mm_10 = torch.ops.aten.mm.default(permute_56, view_56);  permute_56 = view_56 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(view_83, [0], True);  view_83 = None
        view_84 = torch.ops.aten.view.default(sum_12, [1536]);  sum_12 = None
        view_85 = torch.ops.aten.view.default(mm_9, [2, 32, 512]);  mm_9 = None
        mul_97 = torch.ops.aten.mul.Tensor(view_85, primals_64);  primals_64 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_97, 512)
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_97, [2], True)
        mul_99 = torch.ops.aten.mul.Tensor(mul_97, mul_58);  mul_97 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_99, [2], True);  mul_99 = None
        mul_100 = torch.ops.aten.mul.Tensor(mul_58, sum_14);  sum_14 = None
        sub_22 = torch.ops.aten.sub.Tensor(mul_98, sum_13);  mul_98 = sum_13 = None
        sub_23 = torch.ops.aten.sub.Tensor(sub_22, mul_100);  sub_22 = mul_100 = None
        mul_101 = torch.ops.aten.mul.Tensor(div_1, sub_23);  div_1 = sub_23 = None
        mul_102 = torch.ops.aten.mul.Tensor(view_85, mul_58);  mul_58 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_102, [0, 1]);  mul_102 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(view_85, [0, 1]);  view_85 = None
        add_68 = torch.ops.aten.add.Tensor(add_61, mul_101);  add_61 = mul_101 = None
        view_86 = torch.ops.aten.view.default(add_68, [64, 512])
        permute_29 = torch.ops.aten.permute.default(primals_62, [1, 0]);  primals_62 = None
        permute_59 = torch.ops.aten.permute.default(permute_29, [1, 0]);  permute_29 = None
        mm_11 = torch.ops.aten.mm.default(view_86, permute_59);  permute_59 = None
        permute_60 = torch.ops.aten.permute.default(view_86, [1, 0])
        mm_12 = torch.ops.aten.mm.default(permute_60, view_54);  view_54 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(view_86, [0], True)
        view_87 = torch.ops.aten.view.default(sum_17, [512]);  sum_17 = None
        view_88 = torch.ops.aten.view.default(mm_11, [2, 32, 2048]);  mm_11 = None
        view_53 = torch.ops.aten.view.default(addmm_18, [2, 32, 2048]);  addmm_18 = None
        mul_56 = torch.ops.aten.mul.Tensor(view_53, 0.7071067811865476)
        erf_4 = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_45 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_104 = torch.ops.aten.mul.Tensor(add_45, 0.5);  add_45 = None
        mul_105 = torch.ops.aten.mul.Tensor(view_53, view_53)
        mul_106 = torch.ops.aten.mul.Tensor(mul_105, -0.5);  mul_105 = None
        exp_1 = torch.ops.aten.exp.default(mul_106);  mul_106 = None
        mul_107 = torch.ops.aten.mul.Tensor(exp_1, 0.3989422804014327);  exp_1 = None
        mul_108 = torch.ops.aten.mul.Tensor(view_53, mul_107);  view_53 = mul_107 = None
        add_70 = torch.ops.aten.add.Tensor(mul_104, mul_108);  mul_104 = mul_108 = None
        mul_109 = torch.ops.aten.mul.Tensor(view_88, add_70);  view_88 = add_70 = None
        view_89 = torch.ops.aten.view.default(mul_109, [64, 2048]);  mul_109 = None
        permute_28 = torch.ops.aten.permute.default(primals_60, [1, 0]);  primals_60 = None
        permute_63 = torch.ops.aten.permute.default(permute_28, [1, 0]);  permute_28 = None
        mm_13 = torch.ops.aten.mm.default(view_89, permute_63);  permute_63 = None
        permute_64 = torch.ops.aten.permute.default(view_89, [1, 0])
        mm_14 = torch.ops.aten.mm.default(permute_64, view_52);  permute_64 = view_52 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(view_89, [0], True);  view_89 = None
        view_90 = torch.ops.aten.view.default(sum_18, [2048]);  sum_18 = None
        view_91 = torch.ops.aten.view.default(mm_13, [2, 32, 512]);  mm_13 = None
        mul_111 = torch.ops.aten.mul.Tensor(view_91, primals_58);  primals_58 = None
        mul_112 = torch.ops.aten.mul.Tensor(mul_111, 512)
        sum_19 = torch.ops.aten.sum.dim_IntList(mul_111, [2], True)
        mul_113 = torch.ops.aten.mul.Tensor(mul_111, mul_47);  mul_111 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_113, [2], True);  mul_113 = None
        mul_114 = torch.ops.aten.mul.Tensor(mul_47, sum_20);  sum_20 = None
        sub_25 = torch.ops.aten.sub.Tensor(mul_112, sum_19);  mul_112 = sum_19 = None
        sub_26 = torch.ops.aten.sub.Tensor(sub_25, mul_114);  sub_25 = mul_114 = None
        mul_115 = torch.ops.aten.mul.Tensor(div_3, sub_26);  sub_26 = None
        mul_116 = torch.ops.aten.mul.Tensor(view_91, mul_47)
        sum_21 = torch.ops.aten.sum.dim_IntList(mul_116, [0, 1]);  mul_116 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(view_91, [0, 1]);  view_91 = None
        add_71 = torch.ops.aten.add.Tensor(add_68, mul_115);  add_68 = mul_115 = None
        permute_27 = torch.ops.aten.permute.default(primals_56, [1, 0]);  primals_56 = None
        permute_67 = torch.ops.aten.permute.default(permute_27, [1, 0]);  permute_27 = None
        mm_15 = torch.ops.aten.mm.default(view_86, permute_67);  permute_67 = None
        permute_26 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3])
        view_49 = torch.ops.aten.view.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_50 = torch.ops.aten.view.default(view_49, [64, 512]);  view_49 = None
        mm_16 = torch.ops.aten.mm.default(permute_60, view_50);  permute_60 = view_50 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(view_86, [0], True);  view_86 = None
        view_93 = torch.ops.aten.view.default(sum_23, [512]);  sum_23 = None
        view_94 = torch.ops.aten.view.default(mm_15, [2, 32, 512]);  mm_15 = None
        view_95 = torch.ops.aten.view.default(view_94, [2, 32, 8, 64]);  view_94 = None
        permute_71 = torch.ops.aten.permute.default(view_95, [0, 2, 1, 3]);  view_95 = None
        _scaled_dot_product_efficient_attention_backward_1 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_71, cat_19, cat_20, getitem_48, expand_4, getitem_49, getitem_50, getitem_51, getitem_52, 0.0, [True, True, True, False], scale = 0.125);  permute_71 = cat_19 = cat_20 = getitem_48 = getitem_49 = getitem_50 = getitem_51 = getitem_52 = None
        getitem_72 = _scaled_dot_product_efficient_attention_backward_1[0]
        getitem_73 = _scaled_dot_product_efficient_attention_backward_1[1]
        getitem_74 = _scaled_dot_product_efficient_attention_backward_1[2];  _scaled_dot_product_efficient_attention_backward_1 = None
        slice_60 = torch.ops.aten.slice.Tensor(getitem_73, 3, 0, 16)
        slice_61 = torch.ops.aten.slice.Tensor(getitem_73, 3, 16, 64);  getitem_73 = None
        slice_62 = torch.ops.aten.slice.Tensor(getitem_72, 3, 0, 16)
        slice_63 = torch.ops.aten.slice.Tensor(getitem_72, 3, 16, 64);  getitem_72 = None
        mul_117 = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_13)
        slice_64 = torch.ops.aten.slice.Tensor(mul_117, 3, 0, 8)
        slice_65 = torch.ops.aten.slice.Tensor(mul_117, 3, 8, 16);  mul_117 = None
        neg_14 = torch.ops.aten.neg.default(slice_64);  slice_64 = None
        slice_scatter_8 = torch.ops.aten.slice_scatter.default(full_default_13, neg_14, 3, 8, 9223372036854775807);  neg_14 = None
        slice_scatter_9 = torch.ops.aten.slice_scatter.default(full_default_13, slice_65, 3, 0, 8);  slice_65 = None
        add_72 = torch.ops.aten.add.Tensor(slice_scatter_8, slice_scatter_9);  slice_scatter_8 = slice_scatter_9 = None
        mul_118 = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_12);  slice_60 = None
        add_73 = torch.ops.aten.add.Tensor(add_72, mul_118);  add_72 = mul_118 = None
        mul_119 = torch.ops.aten.mul.Tensor(slice_62, unsqueeze_13)
        slice_66 = torch.ops.aten.slice.Tensor(mul_119, 3, 0, 8)
        slice_67 = torch.ops.aten.slice.Tensor(mul_119, 3, 8, 16);  mul_119 = None
        neg_15 = torch.ops.aten.neg.default(slice_66);  slice_66 = None
        slice_scatter_10 = torch.ops.aten.slice_scatter.default(full_default_13, neg_15, 3, 8, 9223372036854775807);  neg_15 = None
        slice_scatter_11 = torch.ops.aten.slice_scatter.default(full_default_13, slice_67, 3, 0, 8);  slice_67 = None
        add_74 = torch.ops.aten.add.Tensor(slice_scatter_10, slice_scatter_11);  slice_scatter_10 = slice_scatter_11 = None
        mul_120 = torch.ops.aten.mul.Tensor(slice_62, unsqueeze_12);  slice_62 = None
        add_75 = torch.ops.aten.add.Tensor(add_74, mul_120);  add_74 = mul_120 = None
        slice_scatter_12 = torch.ops.aten.slice_scatter.default(full_default_17, slice_61, 3, 16, 9223372036854775807);  slice_61 = None
        slice_scatter_13 = torch.ops.aten.slice_scatter.default(full_default_17, add_73, 3, 0, 16);  add_73 = None
        add_76 = torch.ops.aten.add.Tensor(slice_scatter_12, slice_scatter_13);  slice_scatter_12 = slice_scatter_13 = None
        slice_scatter_14 = torch.ops.aten.slice_scatter.default(full_default_17, slice_63, 3, 16, 9223372036854775807);  slice_63 = None
        slice_scatter_15 = torch.ops.aten.slice_scatter.default(full_default_17, add_75, 3, 0, 16);  add_75 = None
        add_77 = torch.ops.aten.add.Tensor(slice_scatter_14, slice_scatter_15);  slice_scatter_14 = slice_scatter_15 = None
        cat_26 = torch.ops.aten.cat.default([add_77, add_76, getitem_74], 3);  add_77 = add_76 = getitem_74 = None
        permute_72 = torch.ops.aten.permute.default(cat_26, [0, 2, 1, 3]);  cat_26 = None
        clone_3 = torch.ops.aten.clone.default(permute_72, memory_format = torch.contiguous_format);  permute_72 = None
        view_97 = torch.ops.aten.view.default(clone_3, [2, 32, 1536]);  clone_3 = None
        view_98 = torch.ops.aten.view.default(view_97, [64, 1536]);  view_97 = None
        permute_24 = torch.ops.aten.permute.default(primals_54, [1, 0]);  primals_54 = None
        permute_73 = torch.ops.aten.permute.default(permute_24, [1, 0]);  permute_24 = None
        mm_17 = torch.ops.aten.mm.default(view_98, permute_73);  permute_73 = None
        permute_74 = torch.ops.aten.permute.default(view_98, [1, 0])
        mm_18 = torch.ops.aten.mm.default(permute_74, view_45);  permute_74 = view_45 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(view_98, [0], True);  view_98 = None
        view_99 = torch.ops.aten.view.default(sum_24, [1536]);  sum_24 = None
        view_100 = torch.ops.aten.view.default(mm_17, [2, 32, 512]);  mm_17 = None
        mul_122 = torch.ops.aten.mul.Tensor(view_100, primals_52);  primals_52 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, 512)
        sum_25 = torch.ops.aten.sum.dim_IntList(mul_122, [2], True)
        mul_124 = torch.ops.aten.mul.Tensor(mul_122, mul_47);  mul_122 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_124, [2], True);  mul_124 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_47, sum_26);  sum_26 = None
        sub_28 = torch.ops.aten.sub.Tensor(mul_123, sum_25);  mul_123 = sum_25 = None
        sub_29 = torch.ops.aten.sub.Tensor(sub_28, mul_125);  sub_28 = mul_125 = None
        mul_126 = torch.ops.aten.mul.Tensor(div_3, sub_29);  div_3 = sub_29 = None
        mul_127 = torch.ops.aten.mul.Tensor(view_100, mul_47);  mul_47 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(mul_127, [0, 1]);  mul_127 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(view_100, [0, 1]);  view_100 = None
        add_78 = torch.ops.aten.add.Tensor(add_71, mul_126);  add_71 = mul_126 = None
        view_101 = torch.ops.aten.view.default(add_78, [64, 512])
        permute_23 = torch.ops.aten.permute.default(primals_50, [1, 0]);  primals_50 = None
        permute_77 = torch.ops.aten.permute.default(permute_23, [1, 0]);  permute_23 = None
        mm_19 = torch.ops.aten.mm.default(view_101, permute_77);  permute_77 = None
        permute_78 = torch.ops.aten.permute.default(view_101, [1, 0])
        mm_20 = torch.ops.aten.mm.default(permute_78, view_43);  view_43 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(view_101, [0], True)
        view_102 = torch.ops.aten.view.default(sum_29, [512]);  sum_29 = None
        view_103 = torch.ops.aten.view.default(mm_19, [2, 32, 2048]);  mm_19 = None
        view_42 = torch.ops.aten.view.default(addmm_14, [2, 32, 2048]);  addmm_14 = None
        mul_45 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476)
        erf_3 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_36 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_129 = torch.ops.aten.mul.Tensor(add_36, 0.5);  add_36 = None
        mul_130 = torch.ops.aten.mul.Tensor(view_42, view_42)
        mul_131 = torch.ops.aten.mul.Tensor(mul_130, -0.5);  mul_130 = None
        exp_2 = torch.ops.aten.exp.default(mul_131);  mul_131 = None
        mul_132 = torch.ops.aten.mul.Tensor(exp_2, 0.3989422804014327);  exp_2 = None
        mul_133 = torch.ops.aten.mul.Tensor(view_42, mul_132);  view_42 = mul_132 = None
        add_80 = torch.ops.aten.add.Tensor(mul_129, mul_133);  mul_129 = mul_133 = None
        mul_134 = torch.ops.aten.mul.Tensor(view_103, add_80);  view_103 = add_80 = None
        view_104 = torch.ops.aten.view.default(mul_134, [64, 2048]);  mul_134 = None
        permute_22 = torch.ops.aten.permute.default(primals_48, [1, 0]);  primals_48 = None
        permute_81 = torch.ops.aten.permute.default(permute_22, [1, 0]);  permute_22 = None
        mm_21 = torch.ops.aten.mm.default(view_104, permute_81);  permute_81 = None
        permute_82 = torch.ops.aten.permute.default(view_104, [1, 0])
        mm_22 = torch.ops.aten.mm.default(permute_82, view_41);  permute_82 = view_41 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(view_104, [0], True);  view_104 = None
        view_105 = torch.ops.aten.view.default(sum_30, [2048]);  sum_30 = None
        view_106 = torch.ops.aten.view.default(mm_21, [2, 32, 512]);  mm_21 = None
        mul_136 = torch.ops.aten.mul.Tensor(view_106, primals_46);  primals_46 = None
        mul_137 = torch.ops.aten.mul.Tensor(mul_136, 512)
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_136, [2], True)
        mul_138 = torch.ops.aten.mul.Tensor(mul_136, mul_36);  mul_136 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_138, [2], True);  mul_138 = None
        mul_139 = torch.ops.aten.mul.Tensor(mul_36, sum_32);  sum_32 = None
        sub_31 = torch.ops.aten.sub.Tensor(mul_137, sum_31);  mul_137 = sum_31 = None
        sub_32 = torch.ops.aten.sub.Tensor(sub_31, mul_139);  sub_31 = mul_139 = None
        mul_140 = torch.ops.aten.mul.Tensor(div_5, sub_32);  sub_32 = None
        mul_141 = torch.ops.aten.mul.Tensor(view_106, mul_36)
        sum_33 = torch.ops.aten.sum.dim_IntList(mul_141, [0, 1]);  mul_141 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(view_106, [0, 1]);  view_106 = None
        add_81 = torch.ops.aten.add.Tensor(add_78, mul_140);  add_78 = mul_140 = None
        permute_21 = torch.ops.aten.permute.default(primals_44, [1, 0]);  primals_44 = None
        permute_85 = torch.ops.aten.permute.default(permute_21, [1, 0]);  permute_21 = None
        mm_23 = torch.ops.aten.mm.default(view_101, permute_85);  permute_85 = None
        permute_20 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3])
        view_38 = torch.ops.aten.view.default(permute_20, [2, 32, -1]);  permute_20 = None
        view_39 = torch.ops.aten.view.default(view_38, [64, 512]);  view_38 = None
        mm_24 = torch.ops.aten.mm.default(permute_78, view_39);  permute_78 = view_39 = None
        sum_35 = torch.ops.aten.sum.dim_IntList(view_101, [0], True);  view_101 = None
        view_108 = torch.ops.aten.view.default(sum_35, [512]);  sum_35 = None
        view_109 = torch.ops.aten.view.default(mm_23, [2, 32, 512]);  mm_23 = None
        view_110 = torch.ops.aten.view.default(view_109, [2, 32, 8, 64]);  view_109 = None
        permute_89 = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None
        _scaled_dot_product_efficient_attention_backward_2 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_89, cat_15, cat_16, getitem_37, expand_4, getitem_38, getitem_39, getitem_40, getitem_41, 0.0, [True, True, True, False], scale = 0.125);  permute_89 = cat_15 = cat_16 = getitem_37 = getitem_38 = getitem_39 = getitem_40 = getitem_41 = None
        getitem_76 = _scaled_dot_product_efficient_attention_backward_2[0]
        getitem_77 = _scaled_dot_product_efficient_attention_backward_2[1]
        getitem_78 = _scaled_dot_product_efficient_attention_backward_2[2];  _scaled_dot_product_efficient_attention_backward_2 = None
        slice_68 = torch.ops.aten.slice.Tensor(getitem_77, 3, 0, 16)
        slice_69 = torch.ops.aten.slice.Tensor(getitem_77, 3, 16, 64);  getitem_77 = None
        slice_70 = torch.ops.aten.slice.Tensor(getitem_76, 3, 0, 16)
        slice_71 = torch.ops.aten.slice.Tensor(getitem_76, 3, 16, 64);  getitem_76 = None
        mul_142 = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_13)
        slice_72 = torch.ops.aten.slice.Tensor(mul_142, 3, 0, 8)
        slice_73 = torch.ops.aten.slice.Tensor(mul_142, 3, 8, 16);  mul_142 = None
        neg_16 = torch.ops.aten.neg.default(slice_72);  slice_72 = None
        slice_scatter_16 = torch.ops.aten.slice_scatter.default(full_default_13, neg_16, 3, 8, 9223372036854775807);  neg_16 = None
        slice_scatter_17 = torch.ops.aten.slice_scatter.default(full_default_13, slice_73, 3, 0, 8);  slice_73 = None
        add_82 = torch.ops.aten.add.Tensor(slice_scatter_16, slice_scatter_17);  slice_scatter_16 = slice_scatter_17 = None
        mul_143 = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_12);  slice_68 = None
        add_83 = torch.ops.aten.add.Tensor(add_82, mul_143);  add_82 = mul_143 = None
        mul_144 = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_13)
        slice_74 = torch.ops.aten.slice.Tensor(mul_144, 3, 0, 8)
        slice_75 = torch.ops.aten.slice.Tensor(mul_144, 3, 8, 16);  mul_144 = None
        neg_17 = torch.ops.aten.neg.default(slice_74);  slice_74 = None
        slice_scatter_18 = torch.ops.aten.slice_scatter.default(full_default_13, neg_17, 3, 8, 9223372036854775807);  neg_17 = None
        slice_scatter_19 = torch.ops.aten.slice_scatter.default(full_default_13, slice_75, 3, 0, 8);  slice_75 = None
        add_84 = torch.ops.aten.add.Tensor(slice_scatter_18, slice_scatter_19);  slice_scatter_18 = slice_scatter_19 = None
        mul_145 = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_12);  slice_70 = None
        add_85 = torch.ops.aten.add.Tensor(add_84, mul_145);  add_84 = mul_145 = None
        slice_scatter_20 = torch.ops.aten.slice_scatter.default(full_default_17, slice_69, 3, 16, 9223372036854775807);  slice_69 = None
        slice_scatter_21 = torch.ops.aten.slice_scatter.default(full_default_17, add_83, 3, 0, 16);  add_83 = None
        add_86 = torch.ops.aten.add.Tensor(slice_scatter_20, slice_scatter_21);  slice_scatter_20 = slice_scatter_21 = None
        slice_scatter_22 = torch.ops.aten.slice_scatter.default(full_default_17, slice_71, 3, 16, 9223372036854775807);  slice_71 = None
        slice_scatter_23 = torch.ops.aten.slice_scatter.default(full_default_17, add_85, 3, 0, 16);  add_85 = None
        add_87 = torch.ops.aten.add.Tensor(slice_scatter_22, slice_scatter_23);  slice_scatter_22 = slice_scatter_23 = None
        cat_27 = torch.ops.aten.cat.default([add_87, add_86, getitem_78], 3);  add_87 = add_86 = getitem_78 = None
        permute_90 = torch.ops.aten.permute.default(cat_27, [0, 2, 1, 3]);  cat_27 = None
        clone_4 = torch.ops.aten.clone.default(permute_90, memory_format = torch.contiguous_format);  permute_90 = None
        view_112 = torch.ops.aten.view.default(clone_4, [2, 32, 1536]);  clone_4 = None
        view_113 = torch.ops.aten.view.default(view_112, [64, 1536]);  view_112 = None
        permute_18 = torch.ops.aten.permute.default(primals_42, [1, 0]);  primals_42 = None
        permute_91 = torch.ops.aten.permute.default(permute_18, [1, 0]);  permute_18 = None
        mm_25 = torch.ops.aten.mm.default(view_113, permute_91);  permute_91 = None
        permute_92 = torch.ops.aten.permute.default(view_113, [1, 0])
        mm_26 = torch.ops.aten.mm.default(permute_92, view_34);  permute_92 = view_34 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(view_113, [0], True);  view_113 = None
        view_114 = torch.ops.aten.view.default(sum_36, [1536]);  sum_36 = None
        view_115 = torch.ops.aten.view.default(mm_25, [2, 32, 512]);  mm_25 = None
        mul_147 = torch.ops.aten.mul.Tensor(view_115, primals_40);  primals_40 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_147, 512)
        sum_37 = torch.ops.aten.sum.dim_IntList(mul_147, [2], True)
        mul_149 = torch.ops.aten.mul.Tensor(mul_147, mul_36);  mul_147 = None
        sum_38 = torch.ops.aten.sum.dim_IntList(mul_149, [2], True);  mul_149 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_36, sum_38);  sum_38 = None
        sub_34 = torch.ops.aten.sub.Tensor(mul_148, sum_37);  mul_148 = sum_37 = None
        sub_35 = torch.ops.aten.sub.Tensor(sub_34, mul_150);  sub_34 = mul_150 = None
        mul_151 = torch.ops.aten.mul.Tensor(div_5, sub_35);  div_5 = sub_35 = None
        mul_152 = torch.ops.aten.mul.Tensor(view_115, mul_36);  mul_36 = None
        sum_39 = torch.ops.aten.sum.dim_IntList(mul_152, [0, 1]);  mul_152 = None
        sum_40 = torch.ops.aten.sum.dim_IntList(view_115, [0, 1]);  view_115 = None
        add_88 = torch.ops.aten.add.Tensor(add_81, mul_151);  add_81 = mul_151 = None
        view_116 = torch.ops.aten.view.default(add_88, [64, 512])
        permute_17 = torch.ops.aten.permute.default(primals_38, [1, 0]);  primals_38 = None
        permute_95 = torch.ops.aten.permute.default(permute_17, [1, 0]);  permute_17 = None
        mm_27 = torch.ops.aten.mm.default(view_116, permute_95);  permute_95 = None
        permute_96 = torch.ops.aten.permute.default(view_116, [1, 0])
        mm_28 = torch.ops.aten.mm.default(permute_96, view_32);  view_32 = None
        sum_41 = torch.ops.aten.sum.dim_IntList(view_116, [0], True)
        view_117 = torch.ops.aten.view.default(sum_41, [512]);  sum_41 = None
        view_118 = torch.ops.aten.view.default(mm_27, [2, 32, 2048]);  mm_27 = None
        view_31 = torch.ops.aten.view.default(addmm_10, [2, 32, 2048]);  addmm_10 = None
        mul_34 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476)
        erf_2 = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_27 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_154 = torch.ops.aten.mul.Tensor(add_27, 0.5);  add_27 = None
        mul_155 = torch.ops.aten.mul.Tensor(view_31, view_31)
        mul_156 = torch.ops.aten.mul.Tensor(mul_155, -0.5);  mul_155 = None
        exp_3 = torch.ops.aten.exp.default(mul_156);  mul_156 = None
        mul_157 = torch.ops.aten.mul.Tensor(exp_3, 0.3989422804014327);  exp_3 = None
        mul_158 = torch.ops.aten.mul.Tensor(view_31, mul_157);  view_31 = mul_157 = None
        add_90 = torch.ops.aten.add.Tensor(mul_154, mul_158);  mul_154 = mul_158 = None
        mul_159 = torch.ops.aten.mul.Tensor(view_118, add_90);  view_118 = add_90 = None
        view_119 = torch.ops.aten.view.default(mul_159, [64, 2048]);  mul_159 = None
        permute_16 = torch.ops.aten.permute.default(primals_36, [1, 0]);  primals_36 = None
        permute_99 = torch.ops.aten.permute.default(permute_16, [1, 0]);  permute_16 = None
        mm_29 = torch.ops.aten.mm.default(view_119, permute_99);  permute_99 = None
        permute_100 = torch.ops.aten.permute.default(view_119, [1, 0])
        mm_30 = torch.ops.aten.mm.default(permute_100, view_30);  permute_100 = view_30 = None
        sum_42 = torch.ops.aten.sum.dim_IntList(view_119, [0], True);  view_119 = None
        view_120 = torch.ops.aten.view.default(sum_42, [2048]);  sum_42 = None
        view_121 = torch.ops.aten.view.default(mm_29, [2, 32, 512]);  mm_29 = None
        mul_161 = torch.ops.aten.mul.Tensor(view_121, primals_34);  primals_34 = None
        mul_162 = torch.ops.aten.mul.Tensor(mul_161, 512)
        sum_43 = torch.ops.aten.sum.dim_IntList(mul_161, [2], True)
        mul_163 = torch.ops.aten.mul.Tensor(mul_161, mul_25);  mul_161 = None
        sum_44 = torch.ops.aten.sum.dim_IntList(mul_163, [2], True);  mul_163 = None
        mul_164 = torch.ops.aten.mul.Tensor(mul_25, sum_44);  sum_44 = None
        sub_37 = torch.ops.aten.sub.Tensor(mul_162, sum_43);  mul_162 = sum_43 = None
        sub_38 = torch.ops.aten.sub.Tensor(sub_37, mul_164);  sub_37 = mul_164 = None
        mul_165 = torch.ops.aten.mul.Tensor(div_7, sub_38);  sub_38 = None
        mul_166 = torch.ops.aten.mul.Tensor(view_121, mul_25)
        sum_45 = torch.ops.aten.sum.dim_IntList(mul_166, [0, 1]);  mul_166 = None
        sum_46 = torch.ops.aten.sum.dim_IntList(view_121, [0, 1]);  view_121 = None
        add_91 = torch.ops.aten.add.Tensor(add_88, mul_165);  add_88 = mul_165 = None
        permute_15 = torch.ops.aten.permute.default(primals_32, [1, 0]);  primals_32 = None
        permute_103 = torch.ops.aten.permute.default(permute_15, [1, 0]);  permute_15 = None
        mm_31 = torch.ops.aten.mm.default(view_116, permute_103);  permute_103 = None
        permute_14 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3])
        view_27 = torch.ops.aten.view.default(permute_14, [2, 32, -1]);  permute_14 = None
        view_28 = torch.ops.aten.view.default(view_27, [64, 512]);  view_27 = None
        mm_32 = torch.ops.aten.mm.default(permute_96, view_28);  permute_96 = view_28 = None
        sum_47 = torch.ops.aten.sum.dim_IntList(view_116, [0], True);  view_116 = None
        view_123 = torch.ops.aten.view.default(sum_47, [512]);  sum_47 = None
        view_124 = torch.ops.aten.view.default(mm_31, [2, 32, 512]);  mm_31 = None
        view_125 = torch.ops.aten.view.default(view_124, [2, 32, 8, 64]);  view_124 = None
        permute_107 = torch.ops.aten.permute.default(view_125, [0, 2, 1, 3]);  view_125 = None
        _scaled_dot_product_efficient_attention_backward_3 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_107, cat_11, cat_12, getitem_26, expand_4, getitem_27, getitem_28, getitem_29, getitem_30, 0.0, [True, True, True, False], scale = 0.125);  permute_107 = cat_11 = cat_12 = getitem_26 = getitem_27 = getitem_28 = getitem_29 = getitem_30 = None
        getitem_80 = _scaled_dot_product_efficient_attention_backward_3[0]
        getitem_81 = _scaled_dot_product_efficient_attention_backward_3[1]
        getitem_82 = _scaled_dot_product_efficient_attention_backward_3[2];  _scaled_dot_product_efficient_attention_backward_3 = None
        slice_76 = torch.ops.aten.slice.Tensor(getitem_81, 3, 0, 16)
        slice_77 = torch.ops.aten.slice.Tensor(getitem_81, 3, 16, 64);  getitem_81 = None
        slice_78 = torch.ops.aten.slice.Tensor(getitem_80, 3, 0, 16)
        slice_79 = torch.ops.aten.slice.Tensor(getitem_80, 3, 16, 64);  getitem_80 = None
        mul_167 = torch.ops.aten.mul.Tensor(slice_76, unsqueeze_13)
        slice_80 = torch.ops.aten.slice.Tensor(mul_167, 3, 0, 8)
        slice_81 = torch.ops.aten.slice.Tensor(mul_167, 3, 8, 16);  mul_167 = None
        neg_18 = torch.ops.aten.neg.default(slice_80);  slice_80 = None
        slice_scatter_24 = torch.ops.aten.slice_scatter.default(full_default_13, neg_18, 3, 8, 9223372036854775807);  neg_18 = None
        slice_scatter_25 = torch.ops.aten.slice_scatter.default(full_default_13, slice_81, 3, 0, 8);  slice_81 = None
        add_92 = torch.ops.aten.add.Tensor(slice_scatter_24, slice_scatter_25);  slice_scatter_24 = slice_scatter_25 = None
        mul_168 = torch.ops.aten.mul.Tensor(slice_76, unsqueeze_12);  slice_76 = None
        add_93 = torch.ops.aten.add.Tensor(add_92, mul_168);  add_92 = mul_168 = None
        mul_169 = torch.ops.aten.mul.Tensor(slice_78, unsqueeze_13)
        slice_82 = torch.ops.aten.slice.Tensor(mul_169, 3, 0, 8)
        slice_83 = torch.ops.aten.slice.Tensor(mul_169, 3, 8, 16);  mul_169 = None
        neg_19 = torch.ops.aten.neg.default(slice_82);  slice_82 = None
        slice_scatter_26 = torch.ops.aten.slice_scatter.default(full_default_13, neg_19, 3, 8, 9223372036854775807);  neg_19 = None
        slice_scatter_27 = torch.ops.aten.slice_scatter.default(full_default_13, slice_83, 3, 0, 8);  slice_83 = None
        add_94 = torch.ops.aten.add.Tensor(slice_scatter_26, slice_scatter_27);  slice_scatter_26 = slice_scatter_27 = None
        mul_170 = torch.ops.aten.mul.Tensor(slice_78, unsqueeze_12);  slice_78 = None
        add_95 = torch.ops.aten.add.Tensor(add_94, mul_170);  add_94 = mul_170 = None
        slice_scatter_28 = torch.ops.aten.slice_scatter.default(full_default_17, slice_77, 3, 16, 9223372036854775807);  slice_77 = None
        slice_scatter_29 = torch.ops.aten.slice_scatter.default(full_default_17, add_93, 3, 0, 16);  add_93 = None
        add_96 = torch.ops.aten.add.Tensor(slice_scatter_28, slice_scatter_29);  slice_scatter_28 = slice_scatter_29 = None
        slice_scatter_30 = torch.ops.aten.slice_scatter.default(full_default_17, slice_79, 3, 16, 9223372036854775807);  slice_79 = None
        slice_scatter_31 = torch.ops.aten.slice_scatter.default(full_default_17, add_95, 3, 0, 16);  add_95 = None
        add_97 = torch.ops.aten.add.Tensor(slice_scatter_30, slice_scatter_31);  slice_scatter_30 = slice_scatter_31 = None
        cat_28 = torch.ops.aten.cat.default([add_97, add_96, getitem_82], 3);  add_97 = add_96 = getitem_82 = None
        permute_108 = torch.ops.aten.permute.default(cat_28, [0, 2, 1, 3]);  cat_28 = None
        clone_5 = torch.ops.aten.clone.default(permute_108, memory_format = torch.contiguous_format);  permute_108 = None
        view_127 = torch.ops.aten.view.default(clone_5, [2, 32, 1536]);  clone_5 = None
        view_128 = torch.ops.aten.view.default(view_127, [64, 1536]);  view_127 = None
        permute_12 = torch.ops.aten.permute.default(primals_30, [1, 0]);  primals_30 = None
        permute_109 = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        mm_33 = torch.ops.aten.mm.default(view_128, permute_109);  permute_109 = None
        permute_110 = torch.ops.aten.permute.default(view_128, [1, 0])
        mm_34 = torch.ops.aten.mm.default(permute_110, view_23);  permute_110 = view_23 = None
        sum_48 = torch.ops.aten.sum.dim_IntList(view_128, [0], True);  view_128 = None
        view_129 = torch.ops.aten.view.default(sum_48, [1536]);  sum_48 = None
        view_130 = torch.ops.aten.view.default(mm_33, [2, 32, 512]);  mm_33 = None
        mul_172 = torch.ops.aten.mul.Tensor(view_130, primals_28);  primals_28 = None
        mul_173 = torch.ops.aten.mul.Tensor(mul_172, 512)
        sum_49 = torch.ops.aten.sum.dim_IntList(mul_172, [2], True)
        mul_174 = torch.ops.aten.mul.Tensor(mul_172, mul_25);  mul_172 = None
        sum_50 = torch.ops.aten.sum.dim_IntList(mul_174, [2], True);  mul_174 = None
        mul_175 = torch.ops.aten.mul.Tensor(mul_25, sum_50);  sum_50 = None
        sub_40 = torch.ops.aten.sub.Tensor(mul_173, sum_49);  mul_173 = sum_49 = None
        sub_41 = torch.ops.aten.sub.Tensor(sub_40, mul_175);  sub_40 = mul_175 = None
        mul_176 = torch.ops.aten.mul.Tensor(div_7, sub_41);  div_7 = sub_41 = None
        mul_177 = torch.ops.aten.mul.Tensor(view_130, mul_25);  mul_25 = None
        sum_51 = torch.ops.aten.sum.dim_IntList(mul_177, [0, 1]);  mul_177 = None
        sum_52 = torch.ops.aten.sum.dim_IntList(view_130, [0, 1]);  view_130 = None
        add_98 = torch.ops.aten.add.Tensor(add_91, mul_176);  add_91 = mul_176 = None
        view_131 = torch.ops.aten.view.default(add_98, [64, 512])
        permute_11 = torch.ops.aten.permute.default(primals_26, [1, 0]);  primals_26 = None
        permute_113 = torch.ops.aten.permute.default(permute_11, [1, 0]);  permute_11 = None
        mm_35 = torch.ops.aten.mm.default(view_131, permute_113);  permute_113 = None
        permute_114 = torch.ops.aten.permute.default(view_131, [1, 0])
        mm_36 = torch.ops.aten.mm.default(permute_114, view_21);  view_21 = None
        sum_53 = torch.ops.aten.sum.dim_IntList(view_131, [0], True)
        view_132 = torch.ops.aten.view.default(sum_53, [512]);  sum_53 = None
        view_133 = torch.ops.aten.view.default(mm_35, [2, 32, 2048]);  mm_35 = None
        view_20 = torch.ops.aten.view.default(addmm_6, [2, 32, 2048]);  addmm_6 = None
        mul_23 = torch.ops.aten.mul.Tensor(view_20, 0.7071067811865476)
        erf_1 = torch.ops.aten.erf.default(mul_23);  mul_23 = None
        add_18 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_179 = torch.ops.aten.mul.Tensor(add_18, 0.5);  add_18 = None
        mul_180 = torch.ops.aten.mul.Tensor(view_20, view_20)
        mul_181 = torch.ops.aten.mul.Tensor(mul_180, -0.5);  mul_180 = None
        exp_4 = torch.ops.aten.exp.default(mul_181);  mul_181 = None
        mul_182 = torch.ops.aten.mul.Tensor(exp_4, 0.3989422804014327);  exp_4 = None
        mul_183 = torch.ops.aten.mul.Tensor(view_20, mul_182);  view_20 = mul_182 = None
        add_100 = torch.ops.aten.add.Tensor(mul_179, mul_183);  mul_179 = mul_183 = None
        mul_184 = torch.ops.aten.mul.Tensor(view_133, add_100);  view_133 = add_100 = None
        view_134 = torch.ops.aten.view.default(mul_184, [64, 2048]);  mul_184 = None
        permute_10 = torch.ops.aten.permute.default(primals_24, [1, 0]);  primals_24 = None
        permute_117 = torch.ops.aten.permute.default(permute_10, [1, 0]);  permute_10 = None
        mm_37 = torch.ops.aten.mm.default(view_134, permute_117);  permute_117 = None
        permute_118 = torch.ops.aten.permute.default(view_134, [1, 0])
        mm_38 = torch.ops.aten.mm.default(permute_118, view_19);  permute_118 = view_19 = None
        sum_54 = torch.ops.aten.sum.dim_IntList(view_134, [0], True);  view_134 = None
        view_135 = torch.ops.aten.view.default(sum_54, [2048]);  sum_54 = None
        view_136 = torch.ops.aten.view.default(mm_37, [2, 32, 512]);  mm_37 = None
        mul_186 = torch.ops.aten.mul.Tensor(view_136, primals_22);  primals_22 = None
        mul_187 = torch.ops.aten.mul.Tensor(mul_186, 512)
        sum_55 = torch.ops.aten.sum.dim_IntList(mul_186, [2], True)
        mul_188 = torch.ops.aten.mul.Tensor(mul_186, mul_14);  mul_186 = None
        sum_56 = torch.ops.aten.sum.dim_IntList(mul_188, [2], True);  mul_188 = None
        mul_189 = torch.ops.aten.mul.Tensor(mul_14, sum_56);  sum_56 = None
        sub_43 = torch.ops.aten.sub.Tensor(mul_187, sum_55);  mul_187 = sum_55 = None
        sub_44 = torch.ops.aten.sub.Tensor(sub_43, mul_189);  sub_43 = mul_189 = None
        mul_190 = torch.ops.aten.mul.Tensor(div_9, sub_44);  sub_44 = None
        mul_191 = torch.ops.aten.mul.Tensor(view_136, mul_14)
        sum_57 = torch.ops.aten.sum.dim_IntList(mul_191, [0, 1]);  mul_191 = None
        sum_58 = torch.ops.aten.sum.dim_IntList(view_136, [0, 1]);  view_136 = None
        add_101 = torch.ops.aten.add.Tensor(add_98, mul_190);  add_98 = mul_190 = None
        permute_9 = torch.ops.aten.permute.default(primals_20, [1, 0]);  primals_20 = None
        permute_121 = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        mm_39 = torch.ops.aten.mm.default(view_131, permute_121);  permute_121 = None
        permute_8 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3])
        view_16 = torch.ops.aten.view.default(permute_8, [2, 32, -1]);  permute_8 = None
        view_17 = torch.ops.aten.view.default(view_16, [64, 512]);  view_16 = None
        mm_40 = torch.ops.aten.mm.default(permute_114, view_17);  permute_114 = view_17 = None
        sum_59 = torch.ops.aten.sum.dim_IntList(view_131, [0], True);  view_131 = None
        view_138 = torch.ops.aten.view.default(sum_59, [512]);  sum_59 = None
        view_139 = torch.ops.aten.view.default(mm_39, [2, 32, 512]);  mm_39 = None
        view_140 = torch.ops.aten.view.default(view_139, [2, 32, 8, 64]);  view_139 = None
        permute_125 = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None
        _scaled_dot_product_efficient_attention_backward_4 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_125, cat_7, cat_8, getitem_15, expand_4, getitem_16, getitem_17, getitem_18, getitem_19, 0.0, [True, True, True, False], scale = 0.125);  permute_125 = cat_7 = cat_8 = getitem_15 = getitem_16 = getitem_17 = getitem_18 = getitem_19 = None
        getitem_84 = _scaled_dot_product_efficient_attention_backward_4[0]
        getitem_85 = _scaled_dot_product_efficient_attention_backward_4[1]
        getitem_86 = _scaled_dot_product_efficient_attention_backward_4[2];  _scaled_dot_product_efficient_attention_backward_4 = None
        slice_84 = torch.ops.aten.slice.Tensor(getitem_85, 3, 0, 16)
        slice_85 = torch.ops.aten.slice.Tensor(getitem_85, 3, 16, 64);  getitem_85 = None
        slice_86 = torch.ops.aten.slice.Tensor(getitem_84, 3, 0, 16)
        slice_87 = torch.ops.aten.slice.Tensor(getitem_84, 3, 16, 64);  getitem_84 = None
        mul_192 = torch.ops.aten.mul.Tensor(slice_84, unsqueeze_13)
        slice_88 = torch.ops.aten.slice.Tensor(mul_192, 3, 0, 8)
        slice_89 = torch.ops.aten.slice.Tensor(mul_192, 3, 8, 16);  mul_192 = None
        neg_20 = torch.ops.aten.neg.default(slice_88);  slice_88 = None
        slice_scatter_32 = torch.ops.aten.slice_scatter.default(full_default_13, neg_20, 3, 8, 9223372036854775807);  neg_20 = None
        slice_scatter_33 = torch.ops.aten.slice_scatter.default(full_default_13, slice_89, 3, 0, 8);  slice_89 = None
        add_102 = torch.ops.aten.add.Tensor(slice_scatter_32, slice_scatter_33);  slice_scatter_32 = slice_scatter_33 = None
        mul_193 = torch.ops.aten.mul.Tensor(slice_84, unsqueeze_12);  slice_84 = None
        add_103 = torch.ops.aten.add.Tensor(add_102, mul_193);  add_102 = mul_193 = None
        mul_194 = torch.ops.aten.mul.Tensor(slice_86, unsqueeze_13)
        slice_90 = torch.ops.aten.slice.Tensor(mul_194, 3, 0, 8)
        slice_91 = torch.ops.aten.slice.Tensor(mul_194, 3, 8, 16);  mul_194 = None
        neg_21 = torch.ops.aten.neg.default(slice_90);  slice_90 = None
        slice_scatter_34 = torch.ops.aten.slice_scatter.default(full_default_13, neg_21, 3, 8, 9223372036854775807);  neg_21 = None
        slice_scatter_35 = torch.ops.aten.slice_scatter.default(full_default_13, slice_91, 3, 0, 8);  slice_91 = None
        add_104 = torch.ops.aten.add.Tensor(slice_scatter_34, slice_scatter_35);  slice_scatter_34 = slice_scatter_35 = None
        mul_195 = torch.ops.aten.mul.Tensor(slice_86, unsqueeze_12);  slice_86 = None
        add_105 = torch.ops.aten.add.Tensor(add_104, mul_195);  add_104 = mul_195 = None
        slice_scatter_36 = torch.ops.aten.slice_scatter.default(full_default_17, slice_85, 3, 16, 9223372036854775807);  slice_85 = None
        slice_scatter_37 = torch.ops.aten.slice_scatter.default(full_default_17, add_103, 3, 0, 16);  add_103 = None
        add_106 = torch.ops.aten.add.Tensor(slice_scatter_36, slice_scatter_37);  slice_scatter_36 = slice_scatter_37 = None
        slice_scatter_38 = torch.ops.aten.slice_scatter.default(full_default_17, slice_87, 3, 16, 9223372036854775807);  slice_87 = None
        slice_scatter_39 = torch.ops.aten.slice_scatter.default(full_default_17, add_105, 3, 0, 16);  add_105 = None
        add_107 = torch.ops.aten.add.Tensor(slice_scatter_38, slice_scatter_39);  slice_scatter_38 = slice_scatter_39 = None
        cat_29 = torch.ops.aten.cat.default([add_107, add_106, getitem_86], 3);  add_107 = add_106 = getitem_86 = None
        permute_126 = torch.ops.aten.permute.default(cat_29, [0, 2, 1, 3]);  cat_29 = None
        clone_6 = torch.ops.aten.clone.default(permute_126, memory_format = torch.contiguous_format);  permute_126 = None
        view_142 = torch.ops.aten.view.default(clone_6, [2, 32, 1536]);  clone_6 = None
        view_143 = torch.ops.aten.view.default(view_142, [64, 1536]);  view_142 = None
        permute_6 = torch.ops.aten.permute.default(primals_18, [1, 0]);  primals_18 = None
        permute_127 = torch.ops.aten.permute.default(permute_6, [1, 0]);  permute_6 = None
        mm_41 = torch.ops.aten.mm.default(view_143, permute_127);  permute_127 = None
        permute_128 = torch.ops.aten.permute.default(view_143, [1, 0])
        mm_42 = torch.ops.aten.mm.default(permute_128, view_12);  permute_128 = view_12 = None
        sum_60 = torch.ops.aten.sum.dim_IntList(view_143, [0], True);  view_143 = None
        view_144 = torch.ops.aten.view.default(sum_60, [1536]);  sum_60 = None
        view_145 = torch.ops.aten.view.default(mm_41, [2, 32, 512]);  mm_41 = None
        mul_197 = torch.ops.aten.mul.Tensor(view_145, primals_16);  primals_16 = None
        mul_198 = torch.ops.aten.mul.Tensor(mul_197, 512)
        sum_61 = torch.ops.aten.sum.dim_IntList(mul_197, [2], True)
        mul_199 = torch.ops.aten.mul.Tensor(mul_197, mul_14);  mul_197 = None
        sum_62 = torch.ops.aten.sum.dim_IntList(mul_199, [2], True);  mul_199 = None
        mul_200 = torch.ops.aten.mul.Tensor(mul_14, sum_62);  sum_62 = None
        sub_46 = torch.ops.aten.sub.Tensor(mul_198, sum_61);  mul_198 = sum_61 = None
        sub_47 = torch.ops.aten.sub.Tensor(sub_46, mul_200);  sub_46 = mul_200 = None
        mul_201 = torch.ops.aten.mul.Tensor(div_9, sub_47);  div_9 = sub_47 = None
        mul_202 = torch.ops.aten.mul.Tensor(view_145, mul_14);  mul_14 = None
        sum_63 = torch.ops.aten.sum.dim_IntList(mul_202, [0, 1]);  mul_202 = None
        sum_64 = torch.ops.aten.sum.dim_IntList(view_145, [0, 1]);  view_145 = None
        add_108 = torch.ops.aten.add.Tensor(add_101, mul_201);  add_101 = mul_201 = None
        view_146 = torch.ops.aten.view.default(add_108, [64, 512])
        permute_5 = torch.ops.aten.permute.default(primals_14, [1, 0]);  primals_14 = None
        permute_131 = torch.ops.aten.permute.default(permute_5, [1, 0]);  permute_5 = None
        mm_43 = torch.ops.aten.mm.default(view_146, permute_131);  permute_131 = None
        permute_132 = torch.ops.aten.permute.default(view_146, [1, 0])
        mm_44 = torch.ops.aten.mm.default(permute_132, view_10);  view_10 = None
        sum_65 = torch.ops.aten.sum.dim_IntList(view_146, [0], True)
        view_147 = torch.ops.aten.view.default(sum_65, [512]);  sum_65 = None
        view_148 = torch.ops.aten.view.default(mm_43, [2, 32, 2048]);  mm_43 = None
        view_9 = torch.ops.aten.view.default(addmm_2, [2, 32, 2048]);  addmm_2 = None
        mul_12 = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476)
        erf = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_204 = torch.ops.aten.mul.Tensor(add_9, 0.5);  add_9 = None
        mul_205 = torch.ops.aten.mul.Tensor(view_9, view_9)
        mul_206 = torch.ops.aten.mul.Tensor(mul_205, -0.5);  mul_205 = None
        exp_5 = torch.ops.aten.exp.default(mul_206);  mul_206 = None
        mul_207 = torch.ops.aten.mul.Tensor(exp_5, 0.3989422804014327);  exp_5 = None
        mul_208 = torch.ops.aten.mul.Tensor(view_9, mul_207);  view_9 = mul_207 = None
        add_110 = torch.ops.aten.add.Tensor(mul_204, mul_208);  mul_204 = mul_208 = None
        mul_209 = torch.ops.aten.mul.Tensor(view_148, add_110);  view_148 = add_110 = None
        view_149 = torch.ops.aten.view.default(mul_209, [64, 2048]);  mul_209 = None
        permute_4 = torch.ops.aten.permute.default(primals_12, [1, 0]);  primals_12 = None
        permute_135 = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_45 = torch.ops.aten.mm.default(view_149, permute_135);  permute_135 = None
        permute_136 = torch.ops.aten.permute.default(view_149, [1, 0])
        mm_46 = torch.ops.aten.mm.default(permute_136, view_8);  permute_136 = view_8 = None
        sum_66 = torch.ops.aten.sum.dim_IntList(view_149, [0], True);  view_149 = None
        view_150 = torch.ops.aten.view.default(sum_66, [2048]);  sum_66 = None
        view_151 = torch.ops.aten.view.default(mm_45, [2, 32, 512]);  mm_45 = None
        mul_211 = torch.ops.aten.mul.Tensor(view_151, primals_10);  primals_10 = None
        mul_212 = torch.ops.aten.mul.Tensor(mul_211, 512)
        sum_67 = torch.ops.aten.sum.dim_IntList(mul_211, [2], True)
        sub_2 = torch.ops.aten.sub.Tensor(embedding, getitem_1);  embedding = getitem_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = None
        mul_213 = torch.ops.aten.mul.Tensor(mul_211, mul_3);  mul_211 = None
        sum_68 = torch.ops.aten.sum.dim_IntList(mul_213, [2], True);  mul_213 = None
        mul_214 = torch.ops.aten.mul.Tensor(mul_3, sum_68);  sum_68 = None
        sub_49 = torch.ops.aten.sub.Tensor(mul_212, sum_67);  mul_212 = sum_67 = None
        sub_50 = torch.ops.aten.sub.Tensor(sub_49, mul_214);  sub_49 = mul_214 = None
        div_11 = torch.ops.aten.div.Tensor(rsqrt, 512);  rsqrt = None
        mul_215 = torch.ops.aten.mul.Tensor(div_11, sub_50);  sub_50 = None
        mul_216 = torch.ops.aten.mul.Tensor(view_151, mul_3)
        sum_69 = torch.ops.aten.sum.dim_IntList(mul_216, [0, 1]);  mul_216 = None
        sum_70 = torch.ops.aten.sum.dim_IntList(view_151, [0, 1]);  view_151 = None
        add_111 = torch.ops.aten.add.Tensor(add_108, mul_215);  add_108 = mul_215 = None
        permute_3 = torch.ops.aten.permute.default(primals_8, [1, 0]);  primals_8 = None
        permute_139 = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        mm_47 = torch.ops.aten.mm.default(view_146, permute_139);  permute_139 = None
        permute_2 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])
        view_5 = torch.ops.aten.view.default(permute_2, [2, 32, -1]);  permute_2 = None
        view_6 = torch.ops.aten.view.default(view_5, [64, 512]);  view_5 = None
        mm_48 = torch.ops.aten.mm.default(permute_132, view_6);  permute_132 = view_6 = None
        sum_71 = torch.ops.aten.sum.dim_IntList(view_146, [0], True);  view_146 = None
        view_153 = torch.ops.aten.view.default(sum_71, [512]);  sum_71 = None
        view_154 = torch.ops.aten.view.default(mm_47, [2, 32, 512]);  mm_47 = None
        view_155 = torch.ops.aten.view.default(view_154, [2, 32, 8, 64]);  view_154 = None
        permute_143 = torch.ops.aten.permute.default(view_155, [0, 2, 1, 3]);  view_155 = None
        _scaled_dot_product_efficient_attention_backward_5 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_143, cat_3, cat_4, getitem_4, expand_4, getitem_5, getitem_6, getitem_7, getitem_8, 0.0, [True, True, True, False], scale = 0.125);  permute_143 = cat_3 = cat_4 = getitem_4 = expand_4 = getitem_5 = getitem_6 = getitem_7 = getitem_8 = None
        getitem_88 = _scaled_dot_product_efficient_attention_backward_5[0]
        getitem_89 = _scaled_dot_product_efficient_attention_backward_5[1]
        getitem_90 = _scaled_dot_product_efficient_attention_backward_5[2];  _scaled_dot_product_efficient_attention_backward_5 = None
        slice_92 = torch.ops.aten.slice.Tensor(getitem_89, 3, 0, 16)
        slice_93 = torch.ops.aten.slice.Tensor(getitem_89, 3, 16, 64);  getitem_89 = None
        slice_94 = torch.ops.aten.slice.Tensor(getitem_88, 3, 0, 16)
        slice_95 = torch.ops.aten.slice.Tensor(getitem_88, 3, 16, 64);  getitem_88 = None
        mul_217 = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_13)
        slice_96 = torch.ops.aten.slice.Tensor(mul_217, 3, 0, 8)
        slice_97 = torch.ops.aten.slice.Tensor(mul_217, 3, 8, 16);  mul_217 = None
        neg_22 = torch.ops.aten.neg.default(slice_96);  slice_96 = None
        slice_scatter_40 = torch.ops.aten.slice_scatter.default(full_default_13, neg_22, 3, 8, 9223372036854775807);  neg_22 = None
        slice_scatter_41 = torch.ops.aten.slice_scatter.default(full_default_13, slice_97, 3, 0, 8);  slice_97 = None
        add_112 = torch.ops.aten.add.Tensor(slice_scatter_40, slice_scatter_41);  slice_scatter_40 = slice_scatter_41 = None
        mul_218 = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_12);  slice_92 = None
        add_113 = torch.ops.aten.add.Tensor(add_112, mul_218);  add_112 = mul_218 = None
        mul_219 = torch.ops.aten.mul.Tensor(slice_94, unsqueeze_13);  unsqueeze_13 = None
        slice_98 = torch.ops.aten.slice.Tensor(mul_219, 3, 0, 8)
        slice_99 = torch.ops.aten.slice.Tensor(mul_219, 3, 8, 16);  mul_219 = None
        neg_23 = torch.ops.aten.neg.default(slice_98);  slice_98 = None
        slice_scatter_42 = torch.ops.aten.slice_scatter.default(full_default_13, neg_23, 3, 8, 9223372036854775807);  neg_23 = None
        slice_scatter_43 = torch.ops.aten.slice_scatter.default(full_default_13, slice_99, 3, 0, 8);  full_default_13 = slice_99 = None
        add_114 = torch.ops.aten.add.Tensor(slice_scatter_42, slice_scatter_43);  slice_scatter_42 = slice_scatter_43 = None
        mul_220 = torch.ops.aten.mul.Tensor(slice_94, unsqueeze_12);  slice_94 = unsqueeze_12 = None
        add_115 = torch.ops.aten.add.Tensor(add_114, mul_220);  add_114 = mul_220 = None
        slice_scatter_44 = torch.ops.aten.slice_scatter.default(full_default_17, slice_93, 3, 16, 9223372036854775807);  slice_93 = None
        slice_scatter_45 = torch.ops.aten.slice_scatter.default(full_default_17, add_113, 3, 0, 16);  add_113 = None
        add_116 = torch.ops.aten.add.Tensor(slice_scatter_44, slice_scatter_45);  slice_scatter_44 = slice_scatter_45 = None
        slice_scatter_46 = torch.ops.aten.slice_scatter.default(full_default_17, slice_95, 3, 16, 9223372036854775807);  slice_95 = None
        slice_scatter_47 = torch.ops.aten.slice_scatter.default(full_default_17, add_115, 3, 0, 16);  full_default_17 = add_115 = None
        add_117 = torch.ops.aten.add.Tensor(slice_scatter_46, slice_scatter_47);  slice_scatter_46 = slice_scatter_47 = None
        cat_30 = torch.ops.aten.cat.default([add_117, add_116, getitem_90], 3);  add_117 = add_116 = getitem_90 = None
        permute_144 = torch.ops.aten.permute.default(cat_30, [0, 2, 1, 3]);  cat_30 = None
        clone_7 = torch.ops.aten.clone.default(permute_144, memory_format = torch.contiguous_format);  permute_144 = None
        view_157 = torch.ops.aten.view.default(clone_7, [2, 32, 1536]);  clone_7 = None
        view_158 = torch.ops.aten.view.default(view_157, [64, 1536]);  view_157 = None
        permute = torch.ops.aten.permute.default(primals_6, [1, 0]);  primals_6 = None
        permute_145 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_49 = torch.ops.aten.mm.default(view_158, permute_145);  permute_145 = None
        permute_146 = torch.ops.aten.permute.default(view_158, [1, 0])
        mm_50 = torch.ops.aten.mm.default(permute_146, view_1);  permute_146 = view_1 = None
        sum_72 = torch.ops.aten.sum.dim_IntList(view_158, [0], True);  view_158 = None
        view_159 = torch.ops.aten.view.default(sum_72, [1536]);  sum_72 = None
        view_160 = torch.ops.aten.view.default(mm_49, [2, 32, 512]);  mm_49 = None
        mul_222 = torch.ops.aten.mul.Tensor(view_160, primals_4);  primals_4 = None
        mul_223 = torch.ops.aten.mul.Tensor(mul_222, 512)
        sum_73 = torch.ops.aten.sum.dim_IntList(mul_222, [2], True)
        mul_224 = torch.ops.aten.mul.Tensor(mul_222, mul_3);  mul_222 = None
        sum_74 = torch.ops.aten.sum.dim_IntList(mul_224, [2], True);  mul_224 = None
        mul_225 = torch.ops.aten.mul.Tensor(mul_3, sum_74);  sum_74 = None
        sub_52 = torch.ops.aten.sub.Tensor(mul_223, sum_73);  mul_223 = sum_73 = None
        sub_53 = torch.ops.aten.sub.Tensor(sub_52, mul_225);  sub_52 = mul_225 = None
        mul_226 = torch.ops.aten.mul.Tensor(div_11, sub_53);  div_11 = sub_53 = None
        mul_227 = torch.ops.aten.mul.Tensor(view_160, mul_3);  mul_3 = None
        sum_75 = torch.ops.aten.sum.dim_IntList(mul_227, [0, 1]);  mul_227 = None
        sum_76 = torch.ops.aten.sum.dim_IntList(view_160, [0, 1]);  view_160 = None
        add_118 = torch.ops.aten.add.Tensor(add_111, mul_226);  add_111 = mul_226 = None
        ge = torch.ops.aten.ge.Scalar(primals_1, 0)
        lt = torch.ops.aten.lt.Scalar(primals_1, 50304)
        bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(ge, lt);  ge = lt = None
        ne_1 = torch.ops.aten.ne.Scalar(primals_1, -1)
        bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, ne_1);  bitwise_and_2 = ne_1 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(bitwise_and_3, -1);  bitwise_and_3 = None
        full_default_61 = torch.ops.aten.full.default([50304, 512], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_61, unsqueeze_24, [primals_1], add_118);  full_default_61 = unsqueeze_24 = primals_1 = add_118 = None
        return (None, _unsafe_masked_index_put_accumulate, None, sum_75, sum_76, mm_50, view_159, mm_48, view_153, sum_69, sum_70, mm_46, view_150, mm_44, view_147, sum_63, sum_64, mm_42, view_144, mm_40, view_138, sum_57, sum_58, mm_38, view_135, mm_36, view_132, sum_51, sum_52, mm_34, view_129, mm_32, view_123, sum_45, sum_46, mm_30, view_120, mm_28, view_117, sum_39, sum_40, mm_26, view_114, mm_24, view_108, sum_33, sum_34, mm_22, view_105, mm_20, view_102, sum_27, sum_28, mm_18, view_99, mm_16, view_93, sum_21, sum_22, mm_14, view_90, mm_12, view_87, sum_15, sum_16, mm_10, view_84, mm_8, view_78, sum_9, sum_10, mm_6, view_75, mm_4, view_72, sum_3, sum_4, mm_1)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf1, (8,), is_leaf=True)  # primals_3
    buf2 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf2, (512,), is_leaf=True)  # primals_4
    buf3 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf3, (1536, 512), is_leaf=True)  # primals_6
    buf4 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf4, (512, 512), is_leaf=True)  # primals_8
    buf5 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf5, (512,), is_leaf=True)  # primals_10
    buf6 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2048, 512), is_leaf=True)  # primals_12
    buf7 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf7, (512, 2048), is_leaf=True)  # primals_14
    buf8 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf8, (512,), is_leaf=True)  # primals_16
    buf9 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf9, (1536, 512), is_leaf=True)  # primals_18
    buf10 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf10, (512, 512), is_leaf=True)  # primals_20
    buf11 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf11, (512,), is_leaf=True)  # primals_22
    buf12 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf12, (2048, 512), is_leaf=True)  # primals_24
    buf13 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf13, (512, 2048), is_leaf=True)  # primals_26
    buf14 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf14, (512,), is_leaf=True)  # primals_28
    buf15 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf15, (1536, 512), is_leaf=True)  # primals_30
    buf16 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf16, (512, 512), is_leaf=True)  # primals_32
    buf17 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf17, (512,), is_leaf=True)  # primals_34
    buf18 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf18, (2048, 512), is_leaf=True)  # primals_36
    buf19 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf19, (512, 2048), is_leaf=True)  # primals_38
    buf20 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf20, (512,), is_leaf=True)  # primals_40
    buf21 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf21, (1536, 512), is_leaf=True)  # primals_42
    buf22 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf22, (512, 512), is_leaf=True)  # primals_44
    buf23 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf23, (512,), is_leaf=True)  # primals_46
    buf24 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf24, (2048, 512), is_leaf=True)  # primals_48
    buf25 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf25, (512, 2048), is_leaf=True)  # primals_50
    buf26 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf26, (512,), is_leaf=True)  # primals_52
    buf27 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf27, (1536, 512), is_leaf=True)  # primals_54
    buf28 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf28, (512, 512), is_leaf=True)  # primals_56
    buf29 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf29, (512,), is_leaf=True)  # primals_58
    buf30 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf30, (2048, 512), is_leaf=True)  # primals_60
    buf31 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf31, (512, 2048), is_leaf=True)  # primals_62
    buf32 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf32, (512,), is_leaf=True)  # primals_64
    buf33 = reader.storage(None, 3145728, device=device(type='cuda', index=0))
    reader.tensor(buf33, (1536, 512), is_leaf=True)  # primals_66
    buf34 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf34, (512, 512), is_leaf=True)  # primals_68
    buf35 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf35, (512,), is_leaf=True)  # primals_70
    buf36 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf36, (2048, 512), is_leaf=True)  # primals_72
    buf37 = reader.storage(None, 4194304, device=device(type='cuda', index=0))
    reader.tensor(buf37, (512, 2048), is_leaf=True)  # primals_74
    buf38 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf38, (512,), is_leaf=True)  # primals_76
    buf39 = reader.storage(None, 103022592, device=device(type='cuda', index=0))
    reader.tensor(buf39, (50304, 512), is_leaf=True)  # primals_78
    buf40 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf40, (2, 32, 512), is_leaf=True)  # embedding
    buf41 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf41, (2, 32, 1), is_leaf=True)  # getitem_1
    buf42 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf42, (2, 32, 1), is_leaf=True)  # rsqrt
    buf43 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf43, (64, 512), is_leaf=True)  # view_1
    buf44 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf44, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_4
    buf45 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf45, (2, 8, 32, 64), is_leaf=True)  # cat_3
    buf46 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf46, (2, 8, 32, 64), is_leaf=True)  # cat_4
    buf47 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf47, (2, 1, 32, 32), is_leaf=True)  # where
    buf48 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf48, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_5
    buf49 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf49, (2, 8, 32), is_leaf=True)  # getitem_6
    buf50 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf50, (), dtype=torch.int64, is_leaf=True)  # getitem_7
    buf51 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf51, (), dtype=torch.int64, is_leaf=True)  # getitem_8
    buf52 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf52, (64, 512), is_leaf=True)  # view_8
    buf53 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf53, (64, 2048), is_leaf=True)  # addmm_2
    buf54 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf54, (64, 2048), is_leaf=True)  # view_10
    buf55 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf55, (2, 32, 512), is_leaf=True)  # mul_14
    buf56 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf56, (64, 512), is_leaf=True)  # view_12
    buf57 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf57, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_15
    buf58 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf58, (2, 8, 32, 64), is_leaf=True)  # cat_7
    buf59 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf59, (2, 8, 32, 64), is_leaf=True)  # cat_8
    buf60 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf60, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_16
    buf61 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf61, (2, 8, 32), is_leaf=True)  # getitem_17
    buf62 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf62, (), dtype=torch.int64, is_leaf=True)  # getitem_18
    buf63 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf63, (), dtype=torch.int64, is_leaf=True)  # getitem_19
    buf64 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf64, (64, 512), is_leaf=True)  # view_19
    buf65 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf65, (64, 2048), is_leaf=True)  # addmm_6
    buf66 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf66, (64, 2048), is_leaf=True)  # view_21
    buf67 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf67, (2, 32, 512), is_leaf=True)  # mul_25
    buf68 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf68, (64, 512), is_leaf=True)  # view_23
    buf69 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf69, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_26
    buf70 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf70, (2, 8, 32, 64), is_leaf=True)  # cat_11
    buf71 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf71, (2, 8, 32, 64), is_leaf=True)  # cat_12
    buf72 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf72, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_27
    buf73 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf73, (2, 8, 32), is_leaf=True)  # getitem_28
    buf74 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf74, (), dtype=torch.int64, is_leaf=True)  # getitem_29
    buf75 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf75, (), dtype=torch.int64, is_leaf=True)  # getitem_30
    buf76 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf76, (64, 512), is_leaf=True)  # view_30
    buf77 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf77, (64, 2048), is_leaf=True)  # addmm_10
    buf78 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf78, (64, 2048), is_leaf=True)  # view_32
    buf79 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf79, (2, 32, 512), is_leaf=True)  # mul_36
    buf80 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf80, (64, 512), is_leaf=True)  # view_34
    buf81 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf81, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_37
    buf82 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf82, (2, 8, 32, 64), is_leaf=True)  # cat_15
    buf83 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf83, (2, 8, 32, 64), is_leaf=True)  # cat_16
    buf84 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf84, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_38
    buf85 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf85, (2, 8, 32), is_leaf=True)  # getitem_39
    buf86 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf86, (), dtype=torch.int64, is_leaf=True)  # getitem_40
    buf87 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf87, (), dtype=torch.int64, is_leaf=True)  # getitem_41
    buf88 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf88, (64, 512), is_leaf=True)  # view_41
    buf89 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf89, (64, 2048), is_leaf=True)  # addmm_14
    buf90 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf90, (64, 2048), is_leaf=True)  # view_43
    buf91 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf91, (2, 32, 512), is_leaf=True)  # mul_47
    buf92 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf92, (64, 512), is_leaf=True)  # view_45
    buf93 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf93, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_48
    buf94 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf94, (2, 8, 32, 64), is_leaf=True)  # cat_19
    buf95 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf95, (2, 8, 32, 64), is_leaf=True)  # cat_20
    buf96 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf96, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_49
    buf97 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf97, (2, 8, 32), is_leaf=True)  # getitem_50
    buf98 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf98, (), dtype=torch.int64, is_leaf=True)  # getitem_51
    buf99 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf99, (), dtype=torch.int64, is_leaf=True)  # getitem_52
    buf100 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf100, (64, 512), is_leaf=True)  # view_52
    buf101 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf101, (64, 2048), is_leaf=True)  # addmm_18
    buf102 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf102, (64, 2048), is_leaf=True)  # view_54
    buf103 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf103, (2, 32, 512), is_leaf=True)  # mul_58
    buf104 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf104, (64, 512), is_leaf=True)  # view_56
    buf105 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf105, (2, 8, 32, 64), (49152, 192, 1536, 1), storage_offset=128, is_leaf=True)  # getitem_59
    buf106 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf106, (2, 8, 32, 64), is_leaf=True)  # cat_23
    buf107 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf107, (2, 8, 32, 64), is_leaf=True)  # cat_24
    buf108 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf108, (2, 8, 32, 64), (16384, 64, 512, 1), is_leaf=True)  # getitem_60
    buf109 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf109, (2, 8, 32), is_leaf=True)  # getitem_61
    buf110 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf110, (), dtype=torch.int64, is_leaf=True)  # getitem_62
    buf111 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf111, (), dtype=torch.int64, is_leaf=True)  # getitem_63
    buf112 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf112, (64, 512), is_leaf=True)  # view_63
    buf113 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf113, (64, 2048), is_leaf=True)  # addmm_22
    buf114 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf114, (64, 2048), is_leaf=True)  # view_65
    buf115 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf115, (2, 32, 512), is_leaf=True)  # mul_69
    buf116 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf116, (64, 512), is_leaf=True)  # view_67
    buf117 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf117, (2, 32, 1), is_leaf=True)  # div
    buf118 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf118, (2, 32, 1), is_leaf=True)  # div_1
    buf119 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf119, (2, 32, 1), is_leaf=True)  # div_3
    buf120 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf120, (2, 32, 1), is_leaf=True)  # div_5
    buf121 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf121, (2, 32, 1), is_leaf=True)  # div_7
    buf122 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf122, (2, 32, 1), is_leaf=True)  # div_9
    buf123 = reader.storage(None, 12877824, device=device(type='cuda', index=0))
    reader.tensor(buf123, (2, 32, 50304), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)
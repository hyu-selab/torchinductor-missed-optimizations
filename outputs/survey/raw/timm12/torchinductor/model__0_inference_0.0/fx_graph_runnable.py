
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm12'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1):
        convolution = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None
        add = torch.ops.aten.add.Tensor(convolution, arg3_1);  convolution = arg3_1 = None
        expand = torch.ops.aten.expand.default(arg4_1, [1, -1, -1]);  arg4_1 = None
        view = torch.ops.aten.view.default(add, [1, 64, 729]);  add = None
        permute = torch.ops.aten.permute.default(view, [0, 2, 1]);  view = None
        cat = torch.ops.aten.cat.default([expand, permute], 1);  expand = permute = None
        var_mean = torch.ops.aten.var_mean.correction(cat, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_1 = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub = torch.ops.aten.sub.Tensor(cat, getitem_1);  getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg5_1);  mul = arg5_1 = None
        add_2 = torch.ops.aten.add.Tensor(mul_1, arg6_1);  mul_1 = arg6_1 = None
        view_1 = torch.ops.aten.view.default(add_2, [730, 64]);  add_2 = None
        permute_1 = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        addmm = torch.ops.aten.addmm.default(arg8_1, view_1, permute_1);  arg8_1 = view_1 = permute_1 = None
        view_2 = torch.ops.aten.view.default(addmm, [1, 730, 192]);  addmm = None
        view_3 = torch.ops.aten.view.default(view_2, [1, 730, 3, 2, 32]);  view_2 = None
        permute_2 = torch.ops.aten.permute.default(view_3, [2, 0, 3, 1, 4]);  view_3 = None
        unbind = torch.ops.aten.unbind.int(permute_2);  permute_2 = None
        getitem_2 = unbind[0]
        getitem_3 = unbind[1]
        getitem_4 = unbind[2];  unbind = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_2, getitem_3, getitem_4, None, False);  getitem_2 = getitem_3 = getitem_4 = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_3 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_4 = torch.ops.aten.view.default(permute_3, [1, 730, 64]);  permute_3 = None
        view_5 = torch.ops.aten.view.default(view_4, [730, 64]);  view_4 = None
        permute_4 = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg10_1, view_5, permute_4);  arg10_1 = view_5 = permute_4 = None
        view_6 = torch.ops.aten.view.default(addmm_1, [1, 730, 64]);  addmm_1 = None
        add_3 = torch.ops.aten.add.Tensor(cat, view_6);  cat = view_6 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_3, [2], correction = 0, keepdim = True)
        getitem_9 = var_mean_1[0]
        getitem_10 = var_mean_1[1];  var_mean_1 = None
        add_4 = torch.ops.aten.add.Tensor(getitem_9, 1e-06);  getitem_9 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_3, getitem_10);  getitem_10 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg11_1);  mul_2 = arg11_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_3, arg12_1);  mul_3 = arg12_1 = None
        view_7 = torch.ops.aten.view.default(add_5, [730, 64]);  add_5 = None
        permute_5 = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg14_1, view_7, permute_5);  arg14_1 = view_7 = permute_5 = None
        view_8 = torch.ops.aten.view.default(addmm_2, [1, 730, 256]);  addmm_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_8, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_8, 0.7071067811865476);  view_8 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_6 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_6);  mul_4 = add_6 = None
        view_9 = torch.ops.aten.view.default(mul_6, [730, 256]);  mul_6 = None
        permute_6 = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg16_1, view_9, permute_6);  arg16_1 = view_9 = permute_6 = None
        view_10 = torch.ops.aten.view.default(addmm_3, [1, 730, 64]);  addmm_3 = None
        add_7 = torch.ops.aten.add.Tensor(add_3, view_10);  add_3 = view_10 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_7, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_8 = torch.ops.aten.add.Tensor(getitem_11, 1e-06);  getitem_11 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_7, getitem_12);  getitem_12 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, arg17_1);  mul_7 = arg17_1 = None
        add_9 = torch.ops.aten.add.Tensor(mul_8, arg18_1);  mul_8 = arg18_1 = None
        view_11 = torch.ops.aten.view.default(add_9, [730, 64]);  add_9 = None
        permute_7 = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg20_1, view_11, permute_7);  arg20_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.view.default(addmm_4, [1, 730, 192]);  addmm_4 = None
        view_13 = torch.ops.aten.view.default(view_12, [1, 730, 3, 2, 32]);  view_12 = None
        permute_8 = torch.ops.aten.permute.default(view_13, [2, 0, 3, 1, 4]);  view_13 = None
        unbind_1 = torch.ops.aten.unbind.int(permute_8);  permute_8 = None
        getitem_13 = unbind_1[0]
        getitem_14 = unbind_1[1]
        getitem_15 = unbind_1[2];  unbind_1 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_13, getitem_14, getitem_15, None, False);  getitem_13 = getitem_14 = getitem_15 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_9 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_14 = torch.ops.aten.view.default(permute_9, [1, 730, 64]);  permute_9 = None
        view_15 = torch.ops.aten.view.default(view_14, [730, 64]);  view_14 = None
        permute_10 = torch.ops.aten.permute.default(arg21_1, [1, 0]);  arg21_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg22_1, view_15, permute_10);  arg22_1 = view_15 = permute_10 = None
        view_16 = torch.ops.aten.view.default(addmm_5, [1, 730, 64]);  addmm_5 = None
        add_10 = torch.ops.aten.add.Tensor(add_7, view_16);  add_7 = view_16 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_3[0]
        getitem_21 = var_mean_3[1];  var_mean_3 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_20, 1e-06);  getitem_20 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_10, getitem_21);  getitem_21 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg23_1);  mul_9 = arg23_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_10, arg24_1);  mul_10 = arg24_1 = None
        view_17 = torch.ops.aten.view.default(add_12, [730, 64]);  add_12 = None
        permute_11 = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg26_1, view_17, permute_11);  arg26_1 = view_17 = permute_11 = None
        view_18 = torch.ops.aten.view.default(addmm_6, [1, 730, 256]);  addmm_6 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_18, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_18, 0.7071067811865476);  view_18 = None
        erf_1 = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_13 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_13);  mul_11 = add_13 = None
        view_19 = torch.ops.aten.view.default(mul_13, [730, 256]);  mul_13 = None
        permute_12 = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg28_1, view_19, permute_12);  arg28_1 = view_19 = permute_12 = None
        view_20 = torch.ops.aten.view.default(addmm_7, [1, 730, 64]);  addmm_7 = None
        add_14 = torch.ops.aten.add.Tensor(add_10, view_20);  add_10 = view_20 = None
        slice_1 = torch.ops.aten.slice.Tensor(add_14, 1, 0, 1)
        slice_2 = torch.ops.aten.slice.Tensor(add_14, 1, 1, 9223372036854775807);  add_14 = None
        permute_13 = torch.ops.aten.permute.default(slice_2, [0, 2, 1]);  slice_2 = None
        view_21 = torch.ops.aten.view.default(permute_13, [1, 64, 27, 27]);  permute_13 = None
        convolution_1 = torch.ops.aten.convolution.default(view_21, arg29_1, arg30_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 64);  view_21 = arg29_1 = arg30_1 = None
        view_22 = torch.ops.aten.view.default(slice_1, [1, 64]);  slice_1 = None
        permute_14 = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg32_1, view_22, permute_14);  arg32_1 = view_22 = permute_14 = None
        view_23 = torch.ops.aten.view.default(addmm_8, [1, 1, 128]);  addmm_8 = None
        view_24 = torch.ops.aten.view.default(convolution_1, [1, 128, 196]);  convolution_1 = None
        permute_15 = torch.ops.aten.permute.default(view_24, [0, 2, 1]);  view_24 = None
        cat_1 = torch.ops.aten.cat.default([view_23, permute_15], 1);  view_23 = permute_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(cat_1, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_15 = torch.ops.aten.add.Tensor(getitem_22, 1e-06);  getitem_22 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        sub_4 = torch.ops.aten.sub.Tensor(cat_1, getitem_23);  getitem_23 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg33_1);  mul_14 = arg33_1 = None
        add_16 = torch.ops.aten.add.Tensor(mul_15, arg34_1);  mul_15 = arg34_1 = None
        view_25 = torch.ops.aten.view.default(add_16, [197, 128]);  add_16 = None
        permute_16 = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg36_1, view_25, permute_16);  arg36_1 = view_25 = permute_16 = None
        view_26 = torch.ops.aten.view.default(addmm_9, [1, 197, 384]);  addmm_9 = None
        view_27 = torch.ops.aten.view.default(view_26, [1, 197, 3, 4, 32]);  view_26 = None
        permute_17 = torch.ops.aten.permute.default(view_27, [2, 0, 3, 1, 4]);  view_27 = None
        unbind_2 = torch.ops.aten.unbind.int(permute_17);  permute_17 = None
        getitem_24 = unbind_2[0]
        getitem_25 = unbind_2[1]
        getitem_26 = unbind_2[2];  unbind_2 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_24, getitem_25, getitem_26, None, False);  getitem_24 = getitem_25 = getitem_26 = None
        getitem_27 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_18 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_28 = torch.ops.aten.view.default(permute_18, [1, 197, 128]);  permute_18 = None
        view_29 = torch.ops.aten.view.default(view_28, [197, 128]);  view_28 = None
        permute_19 = torch.ops.aten.permute.default(arg37_1, [1, 0]);  arg37_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg38_1, view_29, permute_19);  arg38_1 = view_29 = permute_19 = None
        view_30 = torch.ops.aten.view.default(addmm_10, [1, 197, 128]);  addmm_10 = None
        add_17 = torch.ops.aten.add.Tensor(cat_1, view_30);  cat_1 = view_30 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_31 = var_mean_5[0]
        getitem_32 = var_mean_5[1];  var_mean_5 = None
        add_18 = torch.ops.aten.add.Tensor(getitem_31, 1e-06);  getitem_31 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_17, getitem_32);  getitem_32 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg39_1);  mul_16 = arg39_1 = None
        add_19 = torch.ops.aten.add.Tensor(mul_17, arg40_1);  mul_17 = arg40_1 = None
        view_31 = torch.ops.aten.view.default(add_19, [197, 128]);  add_19 = None
        permute_20 = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg42_1, view_31, permute_20);  arg42_1 = view_31 = permute_20 = None
        view_32 = torch.ops.aten.view.default(addmm_11, [1, 197, 512]);  addmm_11 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_32, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(view_32, 0.7071067811865476);  view_32 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_20 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_20);  mul_18 = add_20 = None
        view_33 = torch.ops.aten.view.default(mul_20, [197, 512]);  mul_20 = None
        permute_21 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg44_1, view_33, permute_21);  arg44_1 = view_33 = permute_21 = None
        view_34 = torch.ops.aten.view.default(addmm_12, [1, 197, 128]);  addmm_12 = None
        add_21 = torch.ops.aten.add.Tensor(add_17, view_34);  add_17 = view_34 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_21, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_22 = torch.ops.aten.add.Tensor(getitem_33, 1e-06);  getitem_33 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_21, getitem_34);  getitem_34 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg45_1);  mul_21 = arg45_1 = None
        add_23 = torch.ops.aten.add.Tensor(mul_22, arg46_1);  mul_22 = arg46_1 = None
        view_35 = torch.ops.aten.view.default(add_23, [197, 128]);  add_23 = None
        permute_22 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg48_1, view_35, permute_22);  arg48_1 = view_35 = permute_22 = None
        view_36 = torch.ops.aten.view.default(addmm_13, [1, 197, 384]);  addmm_13 = None
        view_37 = torch.ops.aten.view.default(view_36, [1, 197, 3, 4, 32]);  view_36 = None
        permute_23 = torch.ops.aten.permute.default(view_37, [2, 0, 3, 1, 4]);  view_37 = None
        unbind_3 = torch.ops.aten.unbind.int(permute_23);  permute_23 = None
        getitem_35 = unbind_3[0]
        getitem_36 = unbind_3[1]
        getitem_37 = unbind_3[2];  unbind_3 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_35, getitem_36, getitem_37, None, False);  getitem_35 = getitem_36 = getitem_37 = None
        getitem_38 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_24 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_38 = torch.ops.aten.view.default(permute_24, [1, 197, 128]);  permute_24 = None
        view_39 = torch.ops.aten.view.default(view_38, [197, 128]);  view_38 = None
        permute_25 = torch.ops.aten.permute.default(arg49_1, [1, 0]);  arg49_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg50_1, view_39, permute_25);  arg50_1 = view_39 = permute_25 = None
        view_40 = torch.ops.aten.view.default(addmm_14, [1, 197, 128]);  addmm_14 = None
        add_24 = torch.ops.aten.add.Tensor(add_21, view_40);  add_21 = view_40 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_7[0]
        getitem_43 = var_mean_7[1];  var_mean_7 = None
        add_25 = torch.ops.aten.add.Tensor(getitem_42, 1e-06);  getitem_42 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_24, getitem_43);  getitem_43 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, arg51_1);  mul_23 = arg51_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_24, arg52_1);  mul_24 = arg52_1 = None
        view_41 = torch.ops.aten.view.default(add_26, [197, 128]);  add_26 = None
        permute_26 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg54_1, view_41, permute_26);  arg54_1 = view_41 = permute_26 = None
        view_42 = torch.ops.aten.view.default(addmm_15, [1, 197, 512]);  addmm_15 = None
        mul_25 = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_26 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_3 = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_27 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_25, add_27);  mul_25 = add_27 = None
        view_43 = torch.ops.aten.view.default(mul_27, [197, 512]);  mul_27 = None
        permute_27 = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg56_1, view_43, permute_27);  arg56_1 = view_43 = permute_27 = None
        view_44 = torch.ops.aten.view.default(addmm_16, [1, 197, 128]);  addmm_16 = None
        add_28 = torch.ops.aten.add.Tensor(add_24, view_44);  add_24 = view_44 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_28, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_29 = torch.ops.aten.add.Tensor(getitem_44, 1e-06);  getitem_44 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_28, getitem_45);  getitem_45 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg57_1);  mul_28 = arg57_1 = None
        add_30 = torch.ops.aten.add.Tensor(mul_29, arg58_1);  mul_29 = arg58_1 = None
        view_45 = torch.ops.aten.view.default(add_30, [197, 128]);  add_30 = None
        permute_28 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg60_1, view_45, permute_28);  arg60_1 = view_45 = permute_28 = None
        view_46 = torch.ops.aten.view.default(addmm_17, [1, 197, 384]);  addmm_17 = None
        view_47 = torch.ops.aten.view.default(view_46, [1, 197, 3, 4, 32]);  view_46 = None
        permute_29 = torch.ops.aten.permute.default(view_47, [2, 0, 3, 1, 4]);  view_47 = None
        unbind_4 = torch.ops.aten.unbind.int(permute_29);  permute_29 = None
        getitem_46 = unbind_4[0]
        getitem_47 = unbind_4[1]
        getitem_48 = unbind_4[2];  unbind_4 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_46, getitem_47, getitem_48, None, False);  getitem_46 = getitem_47 = getitem_48 = None
        getitem_49 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_30 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_48 = torch.ops.aten.view.default(permute_30, [1, 197, 128]);  permute_30 = None
        view_49 = torch.ops.aten.view.default(view_48, [197, 128]);  view_48 = None
        permute_31 = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg62_1, view_49, permute_31);  arg62_1 = view_49 = permute_31 = None
        view_50 = torch.ops.aten.view.default(addmm_18, [1, 197, 128]);  addmm_18 = None
        add_31 = torch.ops.aten.add.Tensor(add_28, view_50);  add_28 = view_50 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_53 = var_mean_9[0]
        getitem_54 = var_mean_9[1];  var_mean_9 = None
        add_32 = torch.ops.aten.add.Tensor(getitem_53, 1e-06);  getitem_53 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_31, getitem_54);  getitem_54 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg63_1);  mul_30 = arg63_1 = None
        add_33 = torch.ops.aten.add.Tensor(mul_31, arg64_1);  mul_31 = arg64_1 = None
        view_51 = torch.ops.aten.view.default(add_33, [197, 128]);  add_33 = None
        permute_32 = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg66_1, view_51, permute_32);  arg66_1 = view_51 = permute_32 = None
        view_52 = torch.ops.aten.view.default(addmm_19, [1, 197, 512]);  addmm_19 = None
        mul_32 = torch.ops.aten.mul.Tensor(view_52, 0.5)
        mul_33 = torch.ops.aten.mul.Tensor(view_52, 0.7071067811865476);  view_52 = None
        erf_4 = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_34 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_32, add_34);  mul_32 = add_34 = None
        view_53 = torch.ops.aten.view.default(mul_34, [197, 512]);  mul_34 = None
        permute_33 = torch.ops.aten.permute.default(arg67_1, [1, 0]);  arg67_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg68_1, view_53, permute_33);  arg68_1 = view_53 = permute_33 = None
        view_54 = torch.ops.aten.view.default(addmm_20, [1, 197, 128]);  addmm_20 = None
        add_35 = torch.ops.aten.add.Tensor(add_31, view_54);  add_31 = view_54 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_55, 1e-06);  getitem_55 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_35, getitem_56);  getitem_56 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg69_1);  mul_35 = arg69_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_36, arg70_1);  mul_36 = arg70_1 = None
        view_55 = torch.ops.aten.view.default(add_37, [197, 128]);  add_37 = None
        permute_34 = torch.ops.aten.permute.default(arg71_1, [1, 0]);  arg71_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg72_1, view_55, permute_34);  arg72_1 = view_55 = permute_34 = None
        view_56 = torch.ops.aten.view.default(addmm_21, [1, 197, 384]);  addmm_21 = None
        view_57 = torch.ops.aten.view.default(view_56, [1, 197, 3, 4, 32]);  view_56 = None
        permute_35 = torch.ops.aten.permute.default(view_57, [2, 0, 3, 1, 4]);  view_57 = None
        unbind_5 = torch.ops.aten.unbind.int(permute_35);  permute_35 = None
        getitem_57 = unbind_5[0]
        getitem_58 = unbind_5[1]
        getitem_59 = unbind_5[2];  unbind_5 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_57, getitem_58, getitem_59, None, False);  getitem_57 = getitem_58 = getitem_59 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_36 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_58 = torch.ops.aten.view.default(permute_36, [1, 197, 128]);  permute_36 = None
        view_59 = torch.ops.aten.view.default(view_58, [197, 128]);  view_58 = None
        permute_37 = torch.ops.aten.permute.default(arg73_1, [1, 0]);  arg73_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg74_1, view_59, permute_37);  arg74_1 = view_59 = permute_37 = None
        view_60 = torch.ops.aten.view.default(addmm_22, [1, 197, 128]);  addmm_22 = None
        add_38 = torch.ops.aten.add.Tensor(add_35, view_60);  add_35 = view_60 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_11[0]
        getitem_65 = var_mean_11[1];  var_mean_11 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_64, 1e-06);  getitem_64 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_38, getitem_65);  getitem_65 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, arg75_1);  mul_37 = arg75_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_38, arg76_1);  mul_38 = arg76_1 = None
        view_61 = torch.ops.aten.view.default(add_40, [197, 128]);  add_40 = None
        permute_38 = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg78_1, view_61, permute_38);  arg78_1 = view_61 = permute_38 = None
        view_62 = torch.ops.aten.view.default(addmm_23, [1, 197, 512]);  addmm_23 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_62, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(view_62, 0.7071067811865476);  view_62 = None
        erf_5 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_41 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_41);  mul_39 = add_41 = None
        view_63 = torch.ops.aten.view.default(mul_41, [197, 512]);  mul_41 = None
        permute_39 = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg80_1, view_63, permute_39);  arg80_1 = view_63 = permute_39 = None
        view_64 = torch.ops.aten.view.default(addmm_24, [1, 197, 128]);  addmm_24 = None
        add_42 = torch.ops.aten.add.Tensor(add_38, view_64);  add_38 = view_64 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_42, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_43 = torch.ops.aten.add.Tensor(getitem_66, 1e-06);  getitem_66 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_42, getitem_67);  getitem_67 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg81_1);  mul_42 = arg81_1 = None
        add_44 = torch.ops.aten.add.Tensor(mul_43, arg82_1);  mul_43 = arg82_1 = None
        view_65 = torch.ops.aten.view.default(add_44, [197, 128]);  add_44 = None
        permute_40 = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg84_1, view_65, permute_40);  arg84_1 = view_65 = permute_40 = None
        view_66 = torch.ops.aten.view.default(addmm_25, [1, 197, 384]);  addmm_25 = None
        view_67 = torch.ops.aten.view.default(view_66, [1, 197, 3, 4, 32]);  view_66 = None
        permute_41 = torch.ops.aten.permute.default(view_67, [2, 0, 3, 1, 4]);  view_67 = None
        unbind_6 = torch.ops.aten.unbind.int(permute_41);  permute_41 = None
        getitem_68 = unbind_6[0]
        getitem_69 = unbind_6[1]
        getitem_70 = unbind_6[2];  unbind_6 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_68, getitem_69, getitem_70, None, False);  getitem_68 = getitem_69 = getitem_70 = None
        getitem_71 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_42 = torch.ops.aten.permute.default(getitem_71, [0, 2, 1, 3]);  getitem_71 = None
        view_68 = torch.ops.aten.view.default(permute_42, [1, 197, 128]);  permute_42 = None
        view_69 = torch.ops.aten.view.default(view_68, [197, 128]);  view_68 = None
        permute_43 = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg86_1, view_69, permute_43);  arg86_1 = view_69 = permute_43 = None
        view_70 = torch.ops.aten.view.default(addmm_26, [1, 197, 128]);  addmm_26 = None
        add_45 = torch.ops.aten.add.Tensor(add_42, view_70);  add_42 = view_70 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_75 = var_mean_13[0]
        getitem_76 = var_mean_13[1];  var_mean_13 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_75, 1e-06);  getitem_75 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_45, getitem_76);  getitem_76 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg87_1);  mul_44 = arg87_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_45, arg88_1);  mul_45 = arg88_1 = None
        view_71 = torch.ops.aten.view.default(add_47, [197, 128]);  add_47 = None
        permute_44 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg90_1, view_71, permute_44);  arg90_1 = view_71 = permute_44 = None
        view_72 = torch.ops.aten.view.default(addmm_27, [1, 197, 512]);  addmm_27 = None
        mul_46 = torch.ops.aten.mul.Tensor(view_72, 0.5)
        mul_47 = torch.ops.aten.mul.Tensor(view_72, 0.7071067811865476);  view_72 = None
        erf_6 = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_48 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_46, add_48);  mul_46 = add_48 = None
        view_73 = torch.ops.aten.view.default(mul_48, [197, 512]);  mul_48 = None
        permute_45 = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg92_1, view_73, permute_45);  arg92_1 = view_73 = permute_45 = None
        view_74 = torch.ops.aten.view.default(addmm_28, [1, 197, 128]);  addmm_28 = None
        add_49 = torch.ops.aten.add.Tensor(add_45, view_74);  add_45 = view_74 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_49, [2], correction = 0, keepdim = True)
        getitem_77 = var_mean_14[0]
        getitem_78 = var_mean_14[1];  var_mean_14 = None
        add_50 = torch.ops.aten.add.Tensor(getitem_77, 1e-06);  getitem_77 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_49, getitem_78);  getitem_78 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg93_1);  mul_49 = arg93_1 = None
        add_51 = torch.ops.aten.add.Tensor(mul_50, arg94_1);  mul_50 = arg94_1 = None
        view_75 = torch.ops.aten.view.default(add_51, [197, 128]);  add_51 = None
        permute_46 = torch.ops.aten.permute.default(arg95_1, [1, 0]);  arg95_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg96_1, view_75, permute_46);  arg96_1 = view_75 = permute_46 = None
        view_76 = torch.ops.aten.view.default(addmm_29, [1, 197, 384]);  addmm_29 = None
        view_77 = torch.ops.aten.view.default(view_76, [1, 197, 3, 4, 32]);  view_76 = None
        permute_47 = torch.ops.aten.permute.default(view_77, [2, 0, 3, 1, 4]);  view_77 = None
        unbind_7 = torch.ops.aten.unbind.int(permute_47);  permute_47 = None
        getitem_79 = unbind_7[0]
        getitem_80 = unbind_7[1]
        getitem_81 = unbind_7[2];  unbind_7 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_79, getitem_80, getitem_81, None, False);  getitem_79 = getitem_80 = getitem_81 = None
        getitem_82 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_48 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_78 = torch.ops.aten.view.default(permute_48, [1, 197, 128]);  permute_48 = None
        view_79 = torch.ops.aten.view.default(view_78, [197, 128]);  view_78 = None
        permute_49 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg98_1, view_79, permute_49);  arg98_1 = view_79 = permute_49 = None
        view_80 = torch.ops.aten.view.default(addmm_30, [1, 197, 128]);  addmm_30 = None
        add_52 = torch.ops.aten.add.Tensor(add_49, view_80);  add_49 = view_80 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_15[0]
        getitem_87 = var_mean_15[1];  var_mean_15 = None
        add_53 = torch.ops.aten.add.Tensor(getitem_86, 1e-06);  getitem_86 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_52, getitem_87);  getitem_87 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg99_1);  mul_51 = arg99_1 = None
        add_54 = torch.ops.aten.add.Tensor(mul_52, arg100_1);  mul_52 = arg100_1 = None
        view_81 = torch.ops.aten.view.default(add_54, [197, 128]);  add_54 = None
        permute_50 = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg102_1, view_81, permute_50);  arg102_1 = view_81 = permute_50 = None
        view_82 = torch.ops.aten.view.default(addmm_31, [1, 197, 512]);  addmm_31 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_82, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_82, 0.7071067811865476);  view_82 = None
        erf_7 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_55 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_55);  mul_53 = add_55 = None
        view_83 = torch.ops.aten.view.default(mul_55, [197, 512]);  mul_55 = None
        permute_51 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg104_1, view_83, permute_51);  arg104_1 = view_83 = permute_51 = None
        view_84 = torch.ops.aten.view.default(addmm_32, [1, 197, 128]);  addmm_32 = None
        add_56 = torch.ops.aten.add.Tensor(add_52, view_84);  add_52 = view_84 = None
        slice_3 = torch.ops.aten.slice.Tensor(add_56, 1, 0, 1)
        slice_4 = torch.ops.aten.slice.Tensor(add_56, 1, 1, 9223372036854775807);  add_56 = None
        permute_52 = torch.ops.aten.permute.default(slice_4, [0, 2, 1]);  slice_4 = None
        view_85 = torch.ops.aten.view.default(permute_52, [1, 128, 14, 14]);  permute_52 = None
        convolution_2 = torch.ops.aten.convolution.default(view_85, arg105_1, arg106_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  view_85 = arg105_1 = arg106_1 = None
        view_86 = torch.ops.aten.view.default(slice_3, [1, 128]);  slice_3 = None
        permute_53 = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg108_1, view_86, permute_53);  arg108_1 = view_86 = permute_53 = None
        view_87 = torch.ops.aten.view.default(addmm_33, [1, 1, 256]);  addmm_33 = None
        view_88 = torch.ops.aten.view.default(convolution_2, [1, 256, 49]);  convolution_2 = None
        permute_54 = torch.ops.aten.permute.default(view_88, [0, 2, 1]);  view_88 = None
        cat_2 = torch.ops.aten.cat.default([view_87, permute_54], 1);  view_87 = permute_54 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(cat_2, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_16[0]
        getitem_89 = var_mean_16[1];  var_mean_16 = None
        add_57 = torch.ops.aten.add.Tensor(getitem_88, 1e-06);  getitem_88 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        sub_16 = torch.ops.aten.sub.Tensor(cat_2, getitem_89);  getitem_89 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg109_1);  mul_56 = arg109_1 = None
        add_58 = torch.ops.aten.add.Tensor(mul_57, arg110_1);  mul_57 = arg110_1 = None
        view_89 = torch.ops.aten.view.default(add_58, [50, 256]);  add_58 = None
        permute_55 = torch.ops.aten.permute.default(arg111_1, [1, 0]);  arg111_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg112_1, view_89, permute_55);  arg112_1 = view_89 = permute_55 = None
        view_90 = torch.ops.aten.view.default(addmm_34, [1, 50, 768]);  addmm_34 = None
        view_91 = torch.ops.aten.view.default(view_90, [1, 50, 3, 8, 32]);  view_90 = None
        permute_56 = torch.ops.aten.permute.default(view_91, [2, 0, 3, 1, 4]);  view_91 = None
        unbind_8 = torch.ops.aten.unbind.int(permute_56);  permute_56 = None
        getitem_90 = unbind_8[0]
        getitem_91 = unbind_8[1]
        getitem_92 = unbind_8[2];  unbind_8 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_90, getitem_91, getitem_92, None, False);  getitem_90 = getitem_91 = getitem_92 = None
        getitem_93 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_57 = torch.ops.aten.permute.default(getitem_93, [0, 2, 1, 3]);  getitem_93 = None
        view_92 = torch.ops.aten.view.default(permute_57, [1, 50, 256]);  permute_57 = None
        view_93 = torch.ops.aten.view.default(view_92, [50, 256]);  view_92 = None
        permute_58 = torch.ops.aten.permute.default(arg113_1, [1, 0]);  arg113_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg114_1, view_93, permute_58);  arg114_1 = view_93 = permute_58 = None
        view_94 = torch.ops.aten.view.default(addmm_35, [1, 50, 256]);  addmm_35 = None
        add_59 = torch.ops.aten.add.Tensor(cat_2, view_94);  cat_2 = view_94 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_97 = var_mean_17[0]
        getitem_98 = var_mean_17[1];  var_mean_17 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_97, 1e-06);  getitem_97 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_59, getitem_98);  getitem_98 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg115_1);  mul_58 = arg115_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_59, arg116_1);  mul_59 = arg116_1 = None
        view_95 = torch.ops.aten.view.default(add_61, [50, 256]);  add_61 = None
        permute_59 = torch.ops.aten.permute.default(arg117_1, [1, 0]);  arg117_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg118_1, view_95, permute_59);  arg118_1 = view_95 = permute_59 = None
        view_96 = torch.ops.aten.view.default(addmm_36, [1, 50, 1024]);  addmm_36 = None
        mul_60 = torch.ops.aten.mul.Tensor(view_96, 0.5)
        mul_61 = torch.ops.aten.mul.Tensor(view_96, 0.7071067811865476);  view_96 = None
        erf_8 = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_62 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_60, add_62);  mul_60 = add_62 = None
        view_97 = torch.ops.aten.view.default(mul_62, [50, 1024]);  mul_62 = None
        permute_60 = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg120_1, view_97, permute_60);  arg120_1 = view_97 = permute_60 = None
        view_98 = torch.ops.aten.view.default(addmm_37, [1, 50, 256]);  addmm_37 = None
        add_63 = torch.ops.aten.add.Tensor(add_59, view_98);  add_59 = view_98 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_99 = var_mean_18[0]
        getitem_100 = var_mean_18[1];  var_mean_18 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_99, 1e-06);  getitem_99 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_63, getitem_100);  getitem_100 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, arg121_1);  mul_63 = arg121_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_64, arg122_1);  mul_64 = arg122_1 = None
        view_99 = torch.ops.aten.view.default(add_65, [50, 256]);  add_65 = None
        permute_61 = torch.ops.aten.permute.default(arg123_1, [1, 0]);  arg123_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg124_1, view_99, permute_61);  arg124_1 = view_99 = permute_61 = None
        view_100 = torch.ops.aten.view.default(addmm_38, [1, 50, 768]);  addmm_38 = None
        view_101 = torch.ops.aten.view.default(view_100, [1, 50, 3, 8, 32]);  view_100 = None
        permute_62 = torch.ops.aten.permute.default(view_101, [2, 0, 3, 1, 4]);  view_101 = None
        unbind_9 = torch.ops.aten.unbind.int(permute_62);  permute_62 = None
        getitem_101 = unbind_9[0]
        getitem_102 = unbind_9[1]
        getitem_103 = unbind_9[2];  unbind_9 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_101, getitem_102, getitem_103, None, False);  getitem_101 = getitem_102 = getitem_103 = None
        getitem_104 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_63 = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_102 = torch.ops.aten.view.default(permute_63, [1, 50, 256]);  permute_63 = None
        view_103 = torch.ops.aten.view.default(view_102, [50, 256]);  view_102 = None
        permute_64 = torch.ops.aten.permute.default(arg125_1, [1, 0]);  arg125_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg126_1, view_103, permute_64);  arg126_1 = view_103 = permute_64 = None
        view_104 = torch.ops.aten.view.default(addmm_39, [1, 50, 256]);  addmm_39 = None
        add_66 = torch.ops.aten.add.Tensor(add_63, view_104);  add_63 = view_104 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_66, [2], correction = 0, keepdim = True)
        getitem_108 = var_mean_19[0]
        getitem_109 = var_mean_19[1];  var_mean_19 = None
        add_67 = torch.ops.aten.add.Tensor(getitem_108, 1e-06);  getitem_108 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_66, getitem_109);  getitem_109 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, arg127_1);  mul_65 = arg127_1 = None
        add_68 = torch.ops.aten.add.Tensor(mul_66, arg128_1);  mul_66 = arg128_1 = None
        view_105 = torch.ops.aten.view.default(add_68, [50, 256]);  add_68 = None
        permute_65 = torch.ops.aten.permute.default(arg129_1, [1, 0]);  arg129_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg130_1, view_105, permute_65);  arg130_1 = view_105 = permute_65 = None
        view_106 = torch.ops.aten.view.default(addmm_40, [1, 50, 1024]);  addmm_40 = None
        mul_67 = torch.ops.aten.mul.Tensor(view_106, 0.5)
        mul_68 = torch.ops.aten.mul.Tensor(view_106, 0.7071067811865476);  view_106 = None
        erf_9 = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_69 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_67, add_69);  mul_67 = add_69 = None
        view_107 = torch.ops.aten.view.default(mul_69, [50, 1024]);  mul_69 = None
        permute_66 = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        addmm_41 = torch.ops.aten.addmm.default(arg132_1, view_107, permute_66);  arg132_1 = view_107 = permute_66 = None
        view_108 = torch.ops.aten.view.default(addmm_41, [1, 50, 256]);  addmm_41 = None
        add_70 = torch.ops.aten.add.Tensor(add_66, view_108);  add_66 = view_108 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_110 = var_mean_20[0]
        getitem_111 = var_mean_20[1];  var_mean_20 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_110, 1e-06);  getitem_110 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_70, getitem_111);  getitem_111 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg133_1);  mul_70 = arg133_1 = None
        add_72 = torch.ops.aten.add.Tensor(mul_71, arg134_1);  mul_71 = arg134_1 = None
        view_109 = torch.ops.aten.view.default(add_72, [50, 256]);  add_72 = None
        permute_67 = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        addmm_42 = torch.ops.aten.addmm.default(arg136_1, view_109, permute_67);  arg136_1 = view_109 = permute_67 = None
        view_110 = torch.ops.aten.view.default(addmm_42, [1, 50, 768]);  addmm_42 = None
        view_111 = torch.ops.aten.view.default(view_110, [1, 50, 3, 8, 32]);  view_110 = None
        permute_68 = torch.ops.aten.permute.default(view_111, [2, 0, 3, 1, 4]);  view_111 = None
        unbind_10 = torch.ops.aten.unbind.int(permute_68);  permute_68 = None
        getitem_112 = unbind_10[0]
        getitem_113 = unbind_10[1]
        getitem_114 = unbind_10[2];  unbind_10 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_112, getitem_113, getitem_114, None, False);  getitem_112 = getitem_113 = getitem_114 = None
        getitem_115 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_69 = torch.ops.aten.permute.default(getitem_115, [0, 2, 1, 3]);  getitem_115 = None
        view_112 = torch.ops.aten.view.default(permute_69, [1, 50, 256]);  permute_69 = None
        view_113 = torch.ops.aten.view.default(view_112, [50, 256]);  view_112 = None
        permute_70 = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        addmm_43 = torch.ops.aten.addmm.default(arg138_1, view_113, permute_70);  arg138_1 = view_113 = permute_70 = None
        view_114 = torch.ops.aten.view.default(addmm_43, [1, 50, 256]);  addmm_43 = None
        add_73 = torch.ops.aten.add.Tensor(add_70, view_114);  add_70 = view_114 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_119 = var_mean_21[0]
        getitem_120 = var_mean_21[1];  var_mean_21 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_119, 1e-06);  getitem_119 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_73, getitem_120);  getitem_120 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg139_1);  mul_72 = arg139_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_73, arg140_1);  mul_73 = arg140_1 = None
        view_115 = torch.ops.aten.view.default(add_75, [50, 256]);  add_75 = None
        permute_71 = torch.ops.aten.permute.default(arg141_1, [1, 0]);  arg141_1 = None
        addmm_44 = torch.ops.aten.addmm.default(arg142_1, view_115, permute_71);  arg142_1 = view_115 = permute_71 = None
        view_116 = torch.ops.aten.view.default(addmm_44, [1, 50, 1024]);  addmm_44 = None
        mul_74 = torch.ops.aten.mul.Tensor(view_116, 0.5)
        mul_75 = torch.ops.aten.mul.Tensor(view_116, 0.7071067811865476);  view_116 = None
        erf_10 = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_76 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_74, add_76);  mul_74 = add_76 = None
        view_117 = torch.ops.aten.view.default(mul_76, [50, 1024]);  mul_76 = None
        permute_72 = torch.ops.aten.permute.default(arg143_1, [1, 0]);  arg143_1 = None
        addmm_45 = torch.ops.aten.addmm.default(arg144_1, view_117, permute_72);  arg144_1 = view_117 = permute_72 = None
        view_118 = torch.ops.aten.view.default(addmm_45, [1, 50, 256]);  addmm_45 = None
        add_77 = torch.ops.aten.add.Tensor(add_73, view_118);  add_73 = view_118 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_77, [2], correction = 0, keepdim = True)
        getitem_121 = var_mean_22[0]
        getitem_122 = var_mean_22[1];  var_mean_22 = None
        add_78 = torch.ops.aten.add.Tensor(getitem_121, 1e-06);  getitem_121 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_77, getitem_122);  getitem_122 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg145_1);  mul_77 = arg145_1 = None
        add_79 = torch.ops.aten.add.Tensor(mul_78, arg146_1);  mul_78 = arg146_1 = None
        view_119 = torch.ops.aten.view.default(add_79, [50, 256]);  add_79 = None
        permute_73 = torch.ops.aten.permute.default(arg147_1, [1, 0]);  arg147_1 = None
        addmm_46 = torch.ops.aten.addmm.default(arg148_1, view_119, permute_73);  arg148_1 = view_119 = permute_73 = None
        view_120 = torch.ops.aten.view.default(addmm_46, [1, 50, 768]);  addmm_46 = None
        view_121 = torch.ops.aten.view.default(view_120, [1, 50, 3, 8, 32]);  view_120 = None
        permute_74 = torch.ops.aten.permute.default(view_121, [2, 0, 3, 1, 4]);  view_121 = None
        unbind_11 = torch.ops.aten.unbind.int(permute_74);  permute_74 = None
        getitem_123 = unbind_11[0]
        getitem_124 = unbind_11[1]
        getitem_125 = unbind_11[2];  unbind_11 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_123, getitem_124, getitem_125, None, False);  getitem_123 = getitem_124 = getitem_125 = None
        getitem_126 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_75 = torch.ops.aten.permute.default(getitem_126, [0, 2, 1, 3]);  getitem_126 = None
        view_122 = torch.ops.aten.view.default(permute_75, [1, 50, 256]);  permute_75 = None
        view_123 = torch.ops.aten.view.default(view_122, [50, 256]);  view_122 = None
        permute_76 = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        addmm_47 = torch.ops.aten.addmm.default(arg150_1, view_123, permute_76);  arg150_1 = view_123 = permute_76 = None
        view_124 = torch.ops.aten.view.default(addmm_47, [1, 50, 256]);  addmm_47 = None
        add_80 = torch.ops.aten.add.Tensor(add_77, view_124);  add_77 = view_124 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_80, [2], correction = 0, keepdim = True)
        getitem_130 = var_mean_23[0]
        getitem_131 = var_mean_23[1];  var_mean_23 = None
        add_81 = torch.ops.aten.add.Tensor(getitem_130, 1e-06);  getitem_130 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_80, getitem_131);  getitem_131 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, arg151_1);  mul_79 = arg151_1 = None
        add_82 = torch.ops.aten.add.Tensor(mul_80, arg152_1);  mul_80 = arg152_1 = None
        view_125 = torch.ops.aten.view.default(add_82, [50, 256]);  add_82 = None
        permute_77 = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        addmm_48 = torch.ops.aten.addmm.default(arg154_1, view_125, permute_77);  arg154_1 = view_125 = permute_77 = None
        view_126 = torch.ops.aten.view.default(addmm_48, [1, 50, 1024]);  addmm_48 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_126, 0.5)
        mul_82 = torch.ops.aten.mul.Tensor(view_126, 0.7071067811865476);  view_126 = None
        erf_11 = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_83 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_81, add_83);  mul_81 = add_83 = None
        view_127 = torch.ops.aten.view.default(mul_83, [50, 1024]);  mul_83 = None
        permute_78 = torch.ops.aten.permute.default(arg155_1, [1, 0]);  arg155_1 = None
        addmm_49 = torch.ops.aten.addmm.default(arg156_1, view_127, permute_78);  arg156_1 = view_127 = permute_78 = None
        view_128 = torch.ops.aten.view.default(addmm_49, [1, 50, 256]);  addmm_49 = None
        add_84 = torch.ops.aten.add.Tensor(add_80, view_128);  add_80 = view_128 = None
        slice_5 = torch.ops.aten.slice.Tensor(add_84, 1, 0, 1);  add_84 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(slice_5, [2], correction = 0, keepdim = True)
        getitem_132 = var_mean_24[0]
        getitem_133 = var_mean_24[1];  var_mean_24 = None
        add_85 = torch.ops.aten.add.Tensor(getitem_132, 1e-06);  getitem_132 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        sub_24 = torch.ops.aten.sub.Tensor(slice_5, getitem_133);  slice_5 = getitem_133 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, arg157_1);  mul_84 = arg157_1 = None
        add_86 = torch.ops.aten.add.Tensor(mul_85, arg158_1);  mul_85 = arg158_1 = None
        select = torch.ops.aten.select.int(add_86, 1, 0);  add_86 = None
        permute_80 = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        addmm_50 = torch.ops.aten.addmm.default(arg160_1, select, permute_80);  arg160_1 = select = permute_80 = None
        return (addmm_50,)

def load_args(reader):
    buf0 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf0, (64, 3, 16, 16), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf1, (64,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf2, (1, 3, 224, 224), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 186624, device=device(type='cuda', index=0))
    reader.tensor(buf3, (1, 64, 27, 27), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf4, (1, 1, 64), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf5, (64,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf6, (64,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf7, (192, 64), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf8, (192,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf9, (64, 64), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf10, (64,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf11, (64,), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf12, (64,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf13, (256, 64), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf14, (256,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf15, (64, 256), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf16, (64,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf17, (64,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf18, (64,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf19, (192, 64), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf20, (192,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf21, (64, 64), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf22, (64,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf23, (64,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf24, (64,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf25, (256, 64), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf26, (256,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf27, (64, 256), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf28, (64,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf29, (128, 1, 3, 3), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf30, (128,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf31, (128, 64), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf32, (128,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf33, (128,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf34, (128,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf35, (384, 128), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf36, (384,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf37, (128, 128), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf38, (128,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf39, (128,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf40, (128,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf41, (512, 128), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf42, (512,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf43, (128, 512), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf44, (128,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf45, (128,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf46, (128,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf47, (384, 128), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf48, (384,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf49, (128, 128), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf50, (128,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf51, (128,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf52, (128,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf53, (512, 128), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf54, (512,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf55, (128, 512), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf56, (128,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf57, (128,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf58, (128,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf59, (384, 128), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf60, (384,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf61, (128, 128), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf62, (128,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf63, (128,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf64, (128,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf65, (512, 128), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf66, (512,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf67, (128, 512), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf68, (128,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf69, (128,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf70, (128,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf71, (384, 128), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf72, (384,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf73, (128, 128), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf74, (128,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf75, (128,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf76, (128,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf77, (512, 128), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf78, (512,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf79, (128, 512), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf80, (128,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf81, (128,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf82, (128,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf83, (384, 128), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf84, (384,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf85, (128, 128), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf86, (128,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf87, (128,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf88, (128,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf89, (512, 128), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf90, (512,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf91, (128, 512), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf92, (128,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf93, (128,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf94, (128,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf95, (384, 128), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf96, (384,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf97, (128, 128), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf98, (128,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf99, (128,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf100, (128,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf101, (512, 128), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf102, (512,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf103, (128, 512), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf104, (128,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf105, (256, 1, 3, 3), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf106, (256,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf107, (256, 128), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf108, (256,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf109, (256,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf110, (256,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf111, (768, 256), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf112, (768,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf113, (256, 256), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf114, (256,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf115, (256,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf116, (256,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf117, (1024, 256), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf118, (1024,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf119, (256, 1024), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf120, (256,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf121, (256,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf122, (256,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf123, (768, 256), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf124, (768,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf125, (256, 256), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf126, (256,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf127, (256,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf128, (256,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf129, (1024, 256), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf130, (1024,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf131, (256, 1024), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf132, (256,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf133, (256,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf134, (256,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf135, (768, 256), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf136, (768,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf137, (256, 256), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf138, (256,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf139, (256,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf140, (256,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf141, (1024, 256), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf142, (1024,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf143, (256, 1024), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf144, (256,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf145, (256,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf146, (256,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf147, (768, 256), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf148, (768,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf149, (256, 256), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf150, (256,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf151, (256,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf152, (256,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf153, (1024, 256), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf154, (1024,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf155, (256, 1024), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf156, (256,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf157, (256,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf158, (256,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 1024000, device=device(type='cuda', index=0))
    reader.tensor(buf159, (1000, 256), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf160, (1000,), is_leaf=True)  # arg160_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)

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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm13'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1):
        convolution = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None
        permute = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None
        clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None
        view = torch.ops.aten.view.default(add_1, [1, -1, 32]);  add_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(view, [2], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_2 = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub_1 = torch.ops.aten.sub.Tensor(view, getitem_3);  getitem_3 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg5_1);  mul_2 = arg5_1 = None
        add_3 = torch.ops.aten.add.Tensor(mul_3, arg6_1);  mul_3 = arg6_1 = None
        view_1 = torch.ops.aten.view.default(add_3, [3136, 32])
        permute_1 = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        addmm = torch.ops.aten.addmm.default(arg8_1, view_1, permute_1);  arg8_1 = view_1 = permute_1 = None
        view_2 = torch.ops.aten.view.default(addmm, [1, 3136, 32]);  addmm = None
        view_3 = torch.ops.aten.view.default(view_2, [1, 3136, 1, -1]);  view_2 = None
        permute_2 = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        permute_3 = torch.ops.aten.permute.default(add_3, [0, 2, 1]);  add_3 = None
        view_4 = torch.ops.aten.view.default(permute_3, [1, 32, 56, 56]);  permute_3 = None
        convolution_1 = torch.ops.aten.convolution.default(view_4, arg9_1, arg10_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1);  view_4 = arg9_1 = arg10_1 = None
        view_5 = torch.ops.aten.view.default(convolution_1, [1, 32, 49]);  convolution_1 = None
        permute_4 = torch.ops.aten.permute.default(view_5, [0, 2, 1]);  view_5 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_4, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_4 = torch.ops.aten.add.Tensor(getitem_4, 1e-05);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        sub_2 = torch.ops.aten.sub.Tensor(permute_4, getitem_5);  permute_4 = getitem_5 = None
        mul_4 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, arg11_1);  mul_4 = arg11_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_5, arg12_1);  mul_5 = arg12_1 = None
        view_6 = torch.ops.aten.view.default(add_5, [49, 32]);  add_5 = None
        permute_5 = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg14_1, view_6, permute_5);  arg14_1 = view_6 = permute_5 = None
        view_7 = torch.ops.aten.view.default(addmm_1, [1, 49, 64]);  addmm_1 = None
        view_8 = torch.ops.aten.view.default(view_7, [1, -1, 2, 1, 32]);  view_7 = None
        permute_6 = torch.ops.aten.permute.default(view_8, [2, 0, 3, 1, 4]);  view_8 = None
        unbind = torch.ops.aten.unbind.int(permute_6);  permute_6 = None
        getitem_6 = unbind[0]
        getitem_7 = unbind[1];  unbind = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, getitem_6, getitem_7, None, False);  permute_2 = getitem_6 = getitem_7 = None
        getitem_8 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_7 = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_9 = torch.ops.aten.view.default(permute_7, [1, 3136, 32]);  permute_7 = None
        view_10 = torch.ops.aten.view.default(view_9, [3136, 32]);  view_9 = None
        permute_8 = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg16_1, view_10, permute_8);  arg16_1 = view_10 = permute_8 = None
        view_11 = torch.ops.aten.view.default(addmm_2, [1, 3136, 32]);  addmm_2 = None
        add_6 = torch.ops.aten.add.Tensor(view, view_11);  view = view_11 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_3[0]
        getitem_13 = var_mean_3[1];  var_mean_3 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_6, getitem_13);  getitem_13 = None
        mul_6 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_6, arg17_1);  mul_6 = arg17_1 = None
        add_8 = torch.ops.aten.add.Tensor(mul_7, arg18_1);  mul_7 = arg18_1 = None
        view_12 = torch.ops.aten.view.default(add_8, [3136, 32]);  add_8 = None
        permute_9 = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg20_1, view_12, permute_9);  arg20_1 = view_12 = permute_9 = None
        view_13 = torch.ops.aten.view.default(addmm_3, [1, 3136, 256]);  addmm_3 = None
        permute_10 = torch.ops.aten.permute.default(view_13, [0, 2, 1]);  view_13 = None
        view_14 = torch.ops.aten.view.default(permute_10, [1, 256, 56, 56]);  permute_10 = None
        convolution_2 = torch.ops.aten.convolution.default(view_14, arg21_1, arg22_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  view_14 = arg21_1 = arg22_1 = None
        view_15 = torch.ops.aten.view.default(convolution_2, [1, 256, 3136]);  convolution_2 = None
        permute_11 = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None
        mul_8 = torch.ops.aten.mul.Tensor(permute_11, 0.5)
        mul_9 = torch.ops.aten.mul.Tensor(permute_11, 0.7071067811865476);  permute_11 = None
        erf = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_8, add_9);  mul_8 = add_9 = None
        view_16 = torch.ops.aten.view.default(mul_10, [3136, 256]);  mul_10 = None
        permute_12 = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg24_1, view_16, permute_12);  arg24_1 = view_16 = permute_12 = None
        view_17 = torch.ops.aten.view.default(addmm_4, [1, 3136, 32]);  addmm_4 = None
        add_10 = torch.ops.aten.add.Tensor(add_6, view_17);  add_6 = view_17 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_4[0]
        getitem_15 = var_mean_4[1];  var_mean_4 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_10, getitem_15);  getitem_15 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, arg25_1);  mul_11 = arg25_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_12, arg26_1);  mul_12 = arg26_1 = None
        view_18 = torch.ops.aten.view.default(add_12, [3136, 32])
        permute_13 = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg28_1, view_18, permute_13);  arg28_1 = view_18 = permute_13 = None
        view_19 = torch.ops.aten.view.default(addmm_5, [1, 3136, 32]);  addmm_5 = None
        view_20 = torch.ops.aten.view.default(view_19, [1, 3136, 1, -1]);  view_19 = None
        permute_14 = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3]);  view_20 = None
        permute_15 = torch.ops.aten.permute.default(add_12, [0, 2, 1]);  add_12 = None
        view_21 = torch.ops.aten.view.default(permute_15, [1, 32, 56, 56]);  permute_15 = None
        convolution_3 = torch.ops.aten.convolution.default(view_21, arg29_1, arg30_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1);  view_21 = arg29_1 = arg30_1 = None
        view_22 = torch.ops.aten.view.default(convolution_3, [1, 32, 49]);  convolution_3 = None
        permute_16 = torch.ops.aten.permute.default(view_22, [0, 2, 1]);  view_22 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(permute_16, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_5[0]
        getitem_17 = var_mean_5[1];  var_mean_5 = None
        add_13 = torch.ops.aten.add.Tensor(getitem_16, 1e-05);  getitem_16 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        sub_5 = torch.ops.aten.sub.Tensor(permute_16, getitem_17);  permute_16 = getitem_17 = None
        mul_13 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_13, arg31_1);  mul_13 = arg31_1 = None
        add_14 = torch.ops.aten.add.Tensor(mul_14, arg32_1);  mul_14 = arg32_1 = None
        view_23 = torch.ops.aten.view.default(add_14, [49, 32]);  add_14 = None
        permute_17 = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg34_1, view_23, permute_17);  arg34_1 = view_23 = permute_17 = None
        view_24 = torch.ops.aten.view.default(addmm_6, [1, 49, 64]);  addmm_6 = None
        view_25 = torch.ops.aten.view.default(view_24, [1, -1, 2, 1, 32]);  view_24 = None
        permute_18 = torch.ops.aten.permute.default(view_25, [2, 0, 3, 1, 4]);  view_25 = None
        unbind_1 = torch.ops.aten.unbind.int(permute_18);  permute_18 = None
        getitem_18 = unbind_1[0]
        getitem_19 = unbind_1[1];  unbind_1 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, getitem_18, getitem_19, None, False);  permute_14 = getitem_18 = getitem_19 = None
        getitem_20 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_19 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_26 = torch.ops.aten.view.default(permute_19, [1, 3136, 32]);  permute_19 = None
        view_27 = torch.ops.aten.view.default(view_26, [3136, 32]);  view_26 = None
        permute_20 = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg36_1, view_27, permute_20);  arg36_1 = view_27 = permute_20 = None
        view_28 = torch.ops.aten.view.default(addmm_7, [1, 3136, 32]);  addmm_7 = None
        add_15 = torch.ops.aten.add.Tensor(add_10, view_28);  add_10 = view_28 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_15, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_6[0]
        getitem_25 = var_mean_6[1];  var_mean_6 = None
        add_16 = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_15, getitem_25);  getitem_25 = None
        mul_15 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_15, arg37_1);  mul_15 = arg37_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_16, arg38_1);  mul_16 = arg38_1 = None
        view_29 = torch.ops.aten.view.default(add_17, [3136, 32]);  add_17 = None
        permute_21 = torch.ops.aten.permute.default(arg39_1, [1, 0]);  arg39_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg40_1, view_29, permute_21);  arg40_1 = view_29 = permute_21 = None
        view_30 = torch.ops.aten.view.default(addmm_8, [1, 3136, 256]);  addmm_8 = None
        permute_22 = torch.ops.aten.permute.default(view_30, [0, 2, 1]);  view_30 = None
        view_31 = torch.ops.aten.view.default(permute_22, [1, 256, 56, 56]);  permute_22 = None
        convolution_4 = torch.ops.aten.convolution.default(view_31, arg41_1, arg42_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  view_31 = arg41_1 = arg42_1 = None
        view_32 = torch.ops.aten.view.default(convolution_4, [1, 256, 3136]);  convolution_4 = None
        permute_23 = torch.ops.aten.permute.default(view_32, [0, 2, 1]);  view_32 = None
        mul_17 = torch.ops.aten.mul.Tensor(permute_23, 0.5)
        mul_18 = torch.ops.aten.mul.Tensor(permute_23, 0.7071067811865476);  permute_23 = None
        erf_1 = torch.ops.aten.erf.default(mul_18);  mul_18 = None
        add_18 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_17, add_18);  mul_17 = add_18 = None
        view_33 = torch.ops.aten.view.default(mul_19, [3136, 256]);  mul_19 = None
        permute_24 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg44_1, view_33, permute_24);  arg44_1 = view_33 = permute_24 = None
        view_34 = torch.ops.aten.view.default(addmm_9, [1, 3136, 32]);  addmm_9 = None
        add_19 = torch.ops.aten.add.Tensor(add_15, view_34);  add_15 = view_34 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_7[0]
        getitem_27 = var_mean_7[1];  var_mean_7 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_19, getitem_27);  add_19 = getitem_27 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, arg45_1);  mul_20 = arg45_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_21, arg46_1);  mul_21 = arg46_1 = None
        view_35 = torch.ops.aten.view.default(add_21, [1, 56, 56, -1]);  add_21 = None
        permute_25 = torch.ops.aten.permute.default(view_35, [0, 3, 1, 2]);  view_35 = None
        clone_1 = torch.ops.aten.clone.default(permute_25, memory_format = torch.contiguous_format);  permute_25 = None
        convolution_5 = torch.ops.aten.convolution.default(clone_1, arg47_1, arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_1 = arg47_1 = arg48_1 = None
        permute_26 = torch.ops.aten.permute.default(convolution_5, [0, 2, 3, 1]);  convolution_5 = None
        clone_2 = torch.ops.aten.clone.default(permute_26, memory_format = torch.contiguous_format);  permute_26 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_2, [3], correction = 0, keepdim = True)
        getitem_28 = var_mean_8[0]
        getitem_29 = var_mean_8[1];  var_mean_8 = None
        add_22 = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        sub_8 = torch.ops.aten.sub.Tensor(clone_2, getitem_29);  clone_2 = getitem_29 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, arg49_1);  mul_22 = arg49_1 = None
        add_23 = torch.ops.aten.add.Tensor(mul_23, arg50_1);  mul_23 = arg50_1 = None
        view_36 = torch.ops.aten.view.default(add_23, [1, -1, 64]);  add_23 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(view_36, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_9[0]
        getitem_31 = var_mean_9[1];  var_mean_9 = None
        add_24 = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        sub_9 = torch.ops.aten.sub.Tensor(view_36, getitem_31);  getitem_31 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg51_1);  mul_24 = arg51_1 = None
        add_25 = torch.ops.aten.add.Tensor(mul_25, arg52_1);  mul_25 = arg52_1 = None
        view_37 = torch.ops.aten.view.default(add_25, [784, 64])
        permute_27 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg54_1, view_37, permute_27);  arg54_1 = view_37 = permute_27 = None
        view_38 = torch.ops.aten.view.default(addmm_10, [1, 784, 64]);  addmm_10 = None
        view_39 = torch.ops.aten.view.default(view_38, [1, 784, 2, -1]);  view_38 = None
        permute_28 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        permute_29 = torch.ops.aten.permute.default(add_25, [0, 2, 1]);  add_25 = None
        view_40 = torch.ops.aten.view.default(permute_29, [1, 64, 28, 28]);  permute_29 = None
        convolution_6 = torch.ops.aten.convolution.default(view_40, arg55_1, arg56_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  view_40 = arg55_1 = arg56_1 = None
        view_41 = torch.ops.aten.view.default(convolution_6, [1, 64, 49]);  convolution_6 = None
        permute_30 = torch.ops.aten.permute.default(view_41, [0, 2, 1]);  view_41 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_30, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_10[0]
        getitem_33 = var_mean_10[1];  var_mean_10 = None
        add_26 = torch.ops.aten.add.Tensor(getitem_32, 1e-05);  getitem_32 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        sub_10 = torch.ops.aten.sub.Tensor(permute_30, getitem_33);  permute_30 = getitem_33 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg57_1);  mul_26 = arg57_1 = None
        add_27 = torch.ops.aten.add.Tensor(mul_27, arg58_1);  mul_27 = arg58_1 = None
        view_42 = torch.ops.aten.view.default(add_27, [49, 64]);  add_27 = None
        permute_31 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg60_1, view_42, permute_31);  arg60_1 = view_42 = permute_31 = None
        view_43 = torch.ops.aten.view.default(addmm_11, [1, 49, 128]);  addmm_11 = None
        view_44 = torch.ops.aten.view.default(view_43, [1, -1, 2, 2, 32]);  view_43 = None
        permute_32 = torch.ops.aten.permute.default(view_44, [2, 0, 3, 1, 4]);  view_44 = None
        unbind_2 = torch.ops.aten.unbind.int(permute_32);  permute_32 = None
        getitem_34 = unbind_2[0]
        getitem_35 = unbind_2[1];  unbind_2 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_28, getitem_34, getitem_35, None, False);  permute_28 = getitem_34 = getitem_35 = None
        getitem_36 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_33 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_45 = torch.ops.aten.view.default(permute_33, [1, 784, 64]);  permute_33 = None
        view_46 = torch.ops.aten.view.default(view_45, [784, 64]);  view_45 = None
        permute_34 = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg62_1, view_46, permute_34);  arg62_1 = view_46 = permute_34 = None
        view_47 = torch.ops.aten.view.default(addmm_12, [1, 784, 64]);  addmm_12 = None
        add_28 = torch.ops.aten.add.Tensor(view_36, view_47);  view_36 = view_47 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_28, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_11[0]
        getitem_41 = var_mean_11[1];  var_mean_11 = None
        add_29 = torch.ops.aten.add.Tensor(getitem_40, 1e-06);  getitem_40 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_28, getitem_41);  getitem_41 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg63_1);  mul_28 = arg63_1 = None
        add_30 = torch.ops.aten.add.Tensor(mul_29, arg64_1);  mul_29 = arg64_1 = None
        view_48 = torch.ops.aten.view.default(add_30, [784, 64]);  add_30 = None
        permute_35 = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg66_1, view_48, permute_35);  arg66_1 = view_48 = permute_35 = None
        view_49 = torch.ops.aten.view.default(addmm_13, [1, 784, 512]);  addmm_13 = None
        permute_36 = torch.ops.aten.permute.default(view_49, [0, 2, 1]);  view_49 = None
        view_50 = torch.ops.aten.view.default(permute_36, [1, 512, 28, 28]);  permute_36 = None
        convolution_7 = torch.ops.aten.convolution.default(view_50, arg67_1, arg68_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 512);  view_50 = arg67_1 = arg68_1 = None
        view_51 = torch.ops.aten.view.default(convolution_7, [1, 512, 784]);  convolution_7 = None
        permute_37 = torch.ops.aten.permute.default(view_51, [0, 2, 1]);  view_51 = None
        mul_30 = torch.ops.aten.mul.Tensor(permute_37, 0.5)
        mul_31 = torch.ops.aten.mul.Tensor(permute_37, 0.7071067811865476);  permute_37 = None
        erf_2 = torch.ops.aten.erf.default(mul_31);  mul_31 = None
        add_31 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_30, add_31);  mul_30 = add_31 = None
        view_52 = torch.ops.aten.view.default(mul_32, [784, 512]);  mul_32 = None
        permute_38 = torch.ops.aten.permute.default(arg69_1, [1, 0]);  arg69_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg70_1, view_52, permute_38);  arg70_1 = view_52 = permute_38 = None
        view_53 = torch.ops.aten.view.default(addmm_14, [1, 784, 64]);  addmm_14 = None
        add_32 = torch.ops.aten.add.Tensor(add_28, view_53);  add_28 = view_53 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_32, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_12[0]
        getitem_43 = var_mean_12[1];  var_mean_12 = None
        add_33 = torch.ops.aten.add.Tensor(getitem_42, 1e-06);  getitem_42 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_32, getitem_43);  getitem_43 = None
        mul_33 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_33, arg71_1);  mul_33 = arg71_1 = None
        add_34 = torch.ops.aten.add.Tensor(mul_34, arg72_1);  mul_34 = arg72_1 = None
        view_54 = torch.ops.aten.view.default(add_34, [784, 64])
        permute_39 = torch.ops.aten.permute.default(arg73_1, [1, 0]);  arg73_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg74_1, view_54, permute_39);  arg74_1 = view_54 = permute_39 = None
        view_55 = torch.ops.aten.view.default(addmm_15, [1, 784, 64]);  addmm_15 = None
        view_56 = torch.ops.aten.view.default(view_55, [1, 784, 2, -1]);  view_55 = None
        permute_40 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None
        permute_41 = torch.ops.aten.permute.default(add_34, [0, 2, 1]);  add_34 = None
        view_57 = torch.ops.aten.view.default(permute_41, [1, 64, 28, 28]);  permute_41 = None
        convolution_8 = torch.ops.aten.convolution.default(view_57, arg75_1, arg76_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  view_57 = arg75_1 = arg76_1 = None
        view_58 = torch.ops.aten.view.default(convolution_8, [1, 64, 49]);  convolution_8 = None
        permute_42 = torch.ops.aten.permute.default(view_58, [0, 2, 1]);  view_58 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_42, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_13[0]
        getitem_45 = var_mean_13[1];  var_mean_13 = None
        add_35 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        sub_13 = torch.ops.aten.sub.Tensor(permute_42, getitem_45);  permute_42 = getitem_45 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg77_1);  mul_35 = arg77_1 = None
        add_36 = torch.ops.aten.add.Tensor(mul_36, arg78_1);  mul_36 = arg78_1 = None
        view_59 = torch.ops.aten.view.default(add_36, [49, 64]);  add_36 = None
        permute_43 = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg80_1, view_59, permute_43);  arg80_1 = view_59 = permute_43 = None
        view_60 = torch.ops.aten.view.default(addmm_16, [1, 49, 128]);  addmm_16 = None
        view_61 = torch.ops.aten.view.default(view_60, [1, -1, 2, 2, 32]);  view_60 = None
        permute_44 = torch.ops.aten.permute.default(view_61, [2, 0, 3, 1, 4]);  view_61 = None
        unbind_3 = torch.ops.aten.unbind.int(permute_44);  permute_44 = None
        getitem_46 = unbind_3[0]
        getitem_47 = unbind_3[1];  unbind_3 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_40, getitem_46, getitem_47, None, False);  permute_40 = getitem_46 = getitem_47 = None
        getitem_48 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_45 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_62 = torch.ops.aten.view.default(permute_45, [1, 784, 64]);  permute_45 = None
        view_63 = torch.ops.aten.view.default(view_62, [784, 64]);  view_62 = None
        permute_46 = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg82_1, view_63, permute_46);  arg82_1 = view_63 = permute_46 = None
        view_64 = torch.ops.aten.view.default(addmm_17, [1, 784, 64]);  addmm_17 = None
        add_37 = torch.ops.aten.add.Tensor(add_32, view_64);  add_32 = view_64 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_37, [2], correction = 0, keepdim = True)
        getitem_52 = var_mean_14[0]
        getitem_53 = var_mean_14[1];  var_mean_14 = None
        add_38 = torch.ops.aten.add.Tensor(getitem_52, 1e-06);  getitem_52 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_37, getitem_53);  getitem_53 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, arg83_1);  mul_37 = arg83_1 = None
        add_39 = torch.ops.aten.add.Tensor(mul_38, arg84_1);  mul_38 = arg84_1 = None
        view_65 = torch.ops.aten.view.default(add_39, [784, 64]);  add_39 = None
        permute_47 = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg86_1, view_65, permute_47);  arg86_1 = view_65 = permute_47 = None
        view_66 = torch.ops.aten.view.default(addmm_18, [1, 784, 512]);  addmm_18 = None
        permute_48 = torch.ops.aten.permute.default(view_66, [0, 2, 1]);  view_66 = None
        view_67 = torch.ops.aten.view.default(permute_48, [1, 512, 28, 28]);  permute_48 = None
        convolution_9 = torch.ops.aten.convolution.default(view_67, arg87_1, arg88_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 512);  view_67 = arg87_1 = arg88_1 = None
        view_68 = torch.ops.aten.view.default(convolution_9, [1, 512, 784]);  convolution_9 = None
        permute_49 = torch.ops.aten.permute.default(view_68, [0, 2, 1]);  view_68 = None
        mul_39 = torch.ops.aten.mul.Tensor(permute_49, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(permute_49, 0.7071067811865476);  permute_49 = None
        erf_3 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_40 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_40);  mul_39 = add_40 = None
        view_69 = torch.ops.aten.view.default(mul_41, [784, 512]);  mul_41 = None
        permute_50 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg90_1, view_69, permute_50);  arg90_1 = view_69 = permute_50 = None
        view_70 = torch.ops.aten.view.default(addmm_19, [1, 784, 64]);  addmm_19 = None
        add_41 = torch.ops.aten.add.Tensor(add_37, view_70);  add_37 = view_70 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_54 = var_mean_15[0]
        getitem_55 = var_mean_15[1];  var_mean_15 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_41, getitem_55);  add_41 = getitem_55 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg91_1);  mul_42 = arg91_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_43, arg92_1);  mul_43 = arg92_1 = None
        view_71 = torch.ops.aten.view.default(add_43, [1, 28, 28, -1]);  add_43 = None
        permute_51 = torch.ops.aten.permute.default(view_71, [0, 3, 1, 2]);  view_71 = None
        clone_3 = torch.ops.aten.clone.default(permute_51, memory_format = torch.contiguous_format);  permute_51 = None
        convolution_10 = torch.ops.aten.convolution.default(clone_3, arg93_1, arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_3 = arg93_1 = arg94_1 = None
        permute_52 = torch.ops.aten.permute.default(convolution_10, [0, 2, 3, 1]);  convolution_10 = None
        clone_4 = torch.ops.aten.clone.default(permute_52, memory_format = torch.contiguous_format);  permute_52 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_4, [3], correction = 0, keepdim = True)
        getitem_56 = var_mean_16[0]
        getitem_57 = var_mean_16[1];  var_mean_16 = None
        add_44 = torch.ops.aten.add.Tensor(getitem_56, 1e-05);  getitem_56 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        sub_16 = torch.ops.aten.sub.Tensor(clone_4, getitem_57);  clone_4 = getitem_57 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg95_1);  mul_44 = arg95_1 = None
        add_45 = torch.ops.aten.add.Tensor(mul_45, arg96_1);  mul_45 = arg96_1 = None
        view_72 = torch.ops.aten.view.default(add_45, [1, -1, 160]);  add_45 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(view_72, [2], correction = 0, keepdim = True)
        getitem_58 = var_mean_17[0]
        getitem_59 = var_mean_17[1];  var_mean_17 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_58, 1e-06);  getitem_58 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_17 = torch.ops.aten.sub.Tensor(view_72, getitem_59);  getitem_59 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, arg97_1);  mul_46 = arg97_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_47, arg98_1);  mul_47 = arg98_1 = None
        view_73 = torch.ops.aten.view.default(add_47, [196, 160])
        permute_53 = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg100_1, view_73, permute_53);  arg100_1 = view_73 = permute_53 = None
        view_74 = torch.ops.aten.view.default(addmm_20, [1, 196, 160]);  addmm_20 = None
        view_75 = torch.ops.aten.view.default(view_74, [1, 196, 5, -1]);  view_74 = None
        permute_54 = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None
        permute_55 = torch.ops.aten.permute.default(add_47, [0, 2, 1]);  add_47 = None
        view_76 = torch.ops.aten.view.default(permute_55, [1, 160, 14, 14]);  permute_55 = None
        convolution_11 = torch.ops.aten.convolution.default(view_76, arg101_1, arg102_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  view_76 = arg101_1 = arg102_1 = None
        view_77 = torch.ops.aten.view.default(convolution_11, [1, 160, 49]);  convolution_11 = None
        permute_56 = torch.ops.aten.permute.default(view_77, [0, 2, 1]);  view_77 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(permute_56, [2], correction = 0, keepdim = True)
        getitem_60 = var_mean_18[0]
        getitem_61 = var_mean_18[1];  var_mean_18 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_60, 1e-05);  getitem_60 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_18 = torch.ops.aten.sub.Tensor(permute_56, getitem_61);  permute_56 = getitem_61 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg103_1);  mul_48 = arg103_1 = None
        add_49 = torch.ops.aten.add.Tensor(mul_49, arg104_1);  mul_49 = arg104_1 = None
        view_78 = torch.ops.aten.view.default(add_49, [49, 160]);  add_49 = None
        permute_57 = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg106_1, view_78, permute_57);  arg106_1 = view_78 = permute_57 = None
        view_79 = torch.ops.aten.view.default(addmm_21, [1, 49, 320]);  addmm_21 = None
        view_80 = torch.ops.aten.view.default(view_79, [1, -1, 2, 5, 32]);  view_79 = None
        permute_58 = torch.ops.aten.permute.default(view_80, [2, 0, 3, 1, 4]);  view_80 = None
        unbind_4 = torch.ops.aten.unbind.int(permute_58);  permute_58 = None
        getitem_62 = unbind_4[0]
        getitem_63 = unbind_4[1];  unbind_4 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_54, getitem_62, getitem_63, None, False);  permute_54 = getitem_62 = getitem_63 = None
        getitem_64 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_59 = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None
        view_81 = torch.ops.aten.view.default(permute_59, [1, 196, 160]);  permute_59 = None
        view_82 = torch.ops.aten.view.default(view_81, [196, 160]);  view_81 = None
        permute_60 = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg108_1, view_82, permute_60);  arg108_1 = view_82 = permute_60 = None
        view_83 = torch.ops.aten.view.default(addmm_22, [1, 196, 160]);  addmm_22 = None
        add_50 = torch.ops.aten.add.Tensor(view_72, view_83);  view_72 = view_83 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_50, [2], correction = 0, keepdim = True)
        getitem_68 = var_mean_19[0]
        getitem_69 = var_mean_19[1];  var_mean_19 = None
        add_51 = torch.ops.aten.add.Tensor(getitem_68, 1e-06);  getitem_68 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_50, getitem_69);  getitem_69 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, arg109_1);  mul_50 = arg109_1 = None
        add_52 = torch.ops.aten.add.Tensor(mul_51, arg110_1);  mul_51 = arg110_1 = None
        view_84 = torch.ops.aten.view.default(add_52, [196, 160]);  add_52 = None
        permute_61 = torch.ops.aten.permute.default(arg111_1, [1, 0]);  arg111_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg112_1, view_84, permute_61);  arg112_1 = view_84 = permute_61 = None
        view_85 = torch.ops.aten.view.default(addmm_23, [1, 196, 640]);  addmm_23 = None
        permute_62 = torch.ops.aten.permute.default(view_85, [0, 2, 1]);  view_85 = None
        view_86 = torch.ops.aten.view.default(permute_62, [1, 640, 14, 14]);  permute_62 = None
        convolution_12 = torch.ops.aten.convolution.default(view_86, arg113_1, arg114_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 640);  view_86 = arg113_1 = arg114_1 = None
        view_87 = torch.ops.aten.view.default(convolution_12, [1, 640, 196]);  convolution_12 = None
        permute_63 = torch.ops.aten.permute.default(view_87, [0, 2, 1]);  view_87 = None
        mul_52 = torch.ops.aten.mul.Tensor(permute_63, 0.5)
        mul_53 = torch.ops.aten.mul.Tensor(permute_63, 0.7071067811865476);  permute_63 = None
        erf_4 = torch.ops.aten.erf.default(mul_53);  mul_53 = None
        add_53 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_52, add_53);  mul_52 = add_53 = None
        view_88 = torch.ops.aten.view.default(mul_54, [196, 640]);  mul_54 = None
        permute_64 = torch.ops.aten.permute.default(arg115_1, [1, 0]);  arg115_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg116_1, view_88, permute_64);  arg116_1 = view_88 = permute_64 = None
        view_89 = torch.ops.aten.view.default(addmm_24, [1, 196, 160]);  addmm_24 = None
        add_54 = torch.ops.aten.add.Tensor(add_50, view_89);  add_50 = view_89 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_54, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_20[0]
        getitem_71 = var_mean_20[1];  var_mean_20 = None
        add_55 = torch.ops.aten.add.Tensor(getitem_70, 1e-06);  getitem_70 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_54, getitem_71);  getitem_71 = None
        mul_55 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_55, arg117_1);  mul_55 = arg117_1 = None
        add_56 = torch.ops.aten.add.Tensor(mul_56, arg118_1);  mul_56 = arg118_1 = None
        view_90 = torch.ops.aten.view.default(add_56, [196, 160])
        permute_65 = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg120_1, view_90, permute_65);  arg120_1 = view_90 = permute_65 = None
        view_91 = torch.ops.aten.view.default(addmm_25, [1, 196, 160]);  addmm_25 = None
        view_92 = torch.ops.aten.view.default(view_91, [1, 196, 5, -1]);  view_91 = None
        permute_66 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        permute_67 = torch.ops.aten.permute.default(add_56, [0, 2, 1]);  add_56 = None
        view_93 = torch.ops.aten.view.default(permute_67, [1, 160, 14, 14]);  permute_67 = None
        convolution_13 = torch.ops.aten.convolution.default(view_93, arg121_1, arg122_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  view_93 = arg121_1 = arg122_1 = None
        view_94 = torch.ops.aten.view.default(convolution_13, [1, 160, 49]);  convolution_13 = None
        permute_68 = torch.ops.aten.permute.default(view_94, [0, 2, 1]);  view_94 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(permute_68, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_21[0]
        getitem_73 = var_mean_21[1];  var_mean_21 = None
        add_57 = torch.ops.aten.add.Tensor(getitem_72, 1e-05);  getitem_72 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        sub_21 = torch.ops.aten.sub.Tensor(permute_68, getitem_73);  permute_68 = getitem_73 = None
        mul_57 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_57, arg123_1);  mul_57 = arg123_1 = None
        add_58 = torch.ops.aten.add.Tensor(mul_58, arg124_1);  mul_58 = arg124_1 = None
        view_95 = torch.ops.aten.view.default(add_58, [49, 160]);  add_58 = None
        permute_69 = torch.ops.aten.permute.default(arg125_1, [1, 0]);  arg125_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg126_1, view_95, permute_69);  arg126_1 = view_95 = permute_69 = None
        view_96 = torch.ops.aten.view.default(addmm_26, [1, 49, 320]);  addmm_26 = None
        view_97 = torch.ops.aten.view.default(view_96, [1, -1, 2, 5, 32]);  view_96 = None
        permute_70 = torch.ops.aten.permute.default(view_97, [2, 0, 3, 1, 4]);  view_97 = None
        unbind_5 = torch.ops.aten.unbind.int(permute_70);  permute_70 = None
        getitem_74 = unbind_5[0]
        getitem_75 = unbind_5[1];  unbind_5 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_66, getitem_74, getitem_75, None, False);  permute_66 = getitem_74 = getitem_75 = None
        getitem_76 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_71 = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None
        view_98 = torch.ops.aten.view.default(permute_71, [1, 196, 160]);  permute_71 = None
        view_99 = torch.ops.aten.view.default(view_98, [196, 160]);  view_98 = None
        permute_72 = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg128_1, view_99, permute_72);  arg128_1 = view_99 = permute_72 = None
        view_100 = torch.ops.aten.view.default(addmm_27, [1, 196, 160]);  addmm_27 = None
        add_59 = torch.ops.aten.add.Tensor(add_54, view_100);  add_54 = view_100 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_22[0]
        getitem_81 = var_mean_22[1];  var_mean_22 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_80, 1e-06);  getitem_80 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_59, getitem_81);  getitem_81 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, arg129_1);  mul_59 = arg129_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_60, arg130_1);  mul_60 = arg130_1 = None
        view_101 = torch.ops.aten.view.default(add_61, [196, 160]);  add_61 = None
        permute_73 = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg132_1, view_101, permute_73);  arg132_1 = view_101 = permute_73 = None
        view_102 = torch.ops.aten.view.default(addmm_28, [1, 196, 640]);  addmm_28 = None
        permute_74 = torch.ops.aten.permute.default(view_102, [0, 2, 1]);  view_102 = None
        view_103 = torch.ops.aten.view.default(permute_74, [1, 640, 14, 14]);  permute_74 = None
        convolution_14 = torch.ops.aten.convolution.default(view_103, arg133_1, arg134_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 640);  view_103 = arg133_1 = arg134_1 = None
        view_104 = torch.ops.aten.view.default(convolution_14, [1, 640, 196]);  convolution_14 = None
        permute_75 = torch.ops.aten.permute.default(view_104, [0, 2, 1]);  view_104 = None
        mul_61 = torch.ops.aten.mul.Tensor(permute_75, 0.5)
        mul_62 = torch.ops.aten.mul.Tensor(permute_75, 0.7071067811865476);  permute_75 = None
        erf_5 = torch.ops.aten.erf.default(mul_62);  mul_62 = None
        add_62 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_61, add_62);  mul_61 = add_62 = None
        view_105 = torch.ops.aten.view.default(mul_63, [196, 640]);  mul_63 = None
        permute_76 = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg136_1, view_105, permute_76);  arg136_1 = view_105 = permute_76 = None
        view_106 = torch.ops.aten.view.default(addmm_29, [1, 196, 160]);  addmm_29 = None
        add_63 = torch.ops.aten.add.Tensor(add_59, view_106);  add_59 = view_106 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_82 = var_mean_23[0]
        getitem_83 = var_mean_23[1];  var_mean_23 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_82, 1e-06);  getitem_82 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_63, getitem_83);  add_63 = getitem_83 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg137_1);  mul_64 = arg137_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_65, arg138_1);  mul_65 = arg138_1 = None
        view_107 = torch.ops.aten.view.default(add_65, [1, 14, 14, -1]);  add_65 = None
        permute_77 = torch.ops.aten.permute.default(view_107, [0, 3, 1, 2]);  view_107 = None
        clone_5 = torch.ops.aten.clone.default(permute_77, memory_format = torch.contiguous_format);  permute_77 = None
        convolution_15 = torch.ops.aten.convolution.default(clone_5, arg139_1, arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_5 = arg139_1 = arg140_1 = None
        permute_78 = torch.ops.aten.permute.default(convolution_15, [0, 2, 3, 1]);  convolution_15 = None
        clone_6 = torch.ops.aten.clone.default(permute_78, memory_format = torch.contiguous_format);  permute_78 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(clone_6, [3], correction = 0, keepdim = True)
        getitem_84 = var_mean_24[0]
        getitem_85 = var_mean_24[1];  var_mean_24 = None
        add_66 = torch.ops.aten.add.Tensor(getitem_84, 1e-05);  getitem_84 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        sub_24 = torch.ops.aten.sub.Tensor(clone_6, getitem_85);  clone_6 = getitem_85 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, arg141_1);  mul_66 = arg141_1 = None
        add_67 = torch.ops.aten.add.Tensor(mul_67, arg142_1);  mul_67 = arg142_1 = None
        view_108 = torch.ops.aten.view.default(add_67, [1, -1, 256]);  add_67 = None
        var_mean_25 = torch.ops.aten.var_mean.correction(view_108, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_25[0]
        getitem_87 = var_mean_25[1];  var_mean_25 = None
        add_68 = torch.ops.aten.add.Tensor(getitem_86, 1e-06);  getitem_86 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        sub_25 = torch.ops.aten.sub.Tensor(view_108, getitem_87);  getitem_87 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = rsqrt_25 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, arg143_1);  mul_68 = arg143_1 = None
        add_69 = torch.ops.aten.add.Tensor(mul_69, arg144_1);  mul_69 = arg144_1 = None
        view_109 = torch.ops.aten.view.default(add_69, [49, 256])
        permute_79 = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg146_1, view_109, permute_79);  arg146_1 = view_109 = permute_79 = None
        view_110 = torch.ops.aten.view.default(addmm_30, [1, 49, 256]);  addmm_30 = None
        view_111 = torch.ops.aten.view.default(view_110, [1, 49, 8, -1]);  view_110 = None
        permute_80 = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None
        view_112 = torch.ops.aten.view.default(add_69, [49, 256]);  add_69 = None
        permute_81 = torch.ops.aten.permute.default(arg147_1, [1, 0]);  arg147_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg148_1, view_112, permute_81);  arg148_1 = view_112 = permute_81 = None
        view_113 = torch.ops.aten.view.default(addmm_31, [1, 49, 512]);  addmm_31 = None
        view_114 = torch.ops.aten.view.default(view_113, [1, -1, 2, 8, 32]);  view_113 = None
        permute_82 = torch.ops.aten.permute.default(view_114, [2, 0, 3, 1, 4]);  view_114 = None
        unbind_6 = torch.ops.aten.unbind.int(permute_82);  permute_82 = None
        getitem_88 = unbind_6[0]
        getitem_89 = unbind_6[1];  unbind_6 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_80, getitem_88, getitem_89, None, False);  permute_80 = getitem_88 = getitem_89 = None
        getitem_90 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_83 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_115 = torch.ops.aten.view.default(permute_83, [1, 49, 256]);  permute_83 = None
        view_116 = torch.ops.aten.view.default(view_115, [49, 256]);  view_115 = None
        permute_84 = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg150_1, view_116, permute_84);  arg150_1 = view_116 = permute_84 = None
        view_117 = torch.ops.aten.view.default(addmm_32, [1, 49, 256]);  addmm_32 = None
        add_70 = torch.ops.aten.add.Tensor(view_108, view_117);  view_108 = view_117 = None
        var_mean_26 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_26[0]
        getitem_95 = var_mean_26[1];  var_mean_26 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_94, 1e-06);  getitem_94 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        sub_26 = torch.ops.aten.sub.Tensor(add_70, getitem_95);  getitem_95 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = rsqrt_26 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg151_1);  mul_70 = arg151_1 = None
        add_72 = torch.ops.aten.add.Tensor(mul_71, arg152_1);  mul_71 = arg152_1 = None
        view_118 = torch.ops.aten.view.default(add_72, [49, 256]);  add_72 = None
        permute_85 = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg154_1, view_118, permute_85);  arg154_1 = view_118 = permute_85 = None
        view_119 = torch.ops.aten.view.default(addmm_33, [1, 49, 1024]);  addmm_33 = None
        permute_86 = torch.ops.aten.permute.default(view_119, [0, 2, 1]);  view_119 = None
        view_120 = torch.ops.aten.view.default(permute_86, [1, 1024, 7, 7]);  permute_86 = None
        convolution_16 = torch.ops.aten.convolution.default(view_120, arg155_1, arg156_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  view_120 = arg155_1 = arg156_1 = None
        view_121 = torch.ops.aten.view.default(convolution_16, [1, 1024, 49]);  convolution_16 = None
        permute_87 = torch.ops.aten.permute.default(view_121, [0, 2, 1]);  view_121 = None
        mul_72 = torch.ops.aten.mul.Tensor(permute_87, 0.5)
        mul_73 = torch.ops.aten.mul.Tensor(permute_87, 0.7071067811865476);  permute_87 = None
        erf_6 = torch.ops.aten.erf.default(mul_73);  mul_73 = None
        add_73 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_74 = torch.ops.aten.mul.Tensor(mul_72, add_73);  mul_72 = add_73 = None
        view_122 = torch.ops.aten.view.default(mul_74, [49, 1024]);  mul_74 = None
        permute_88 = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg158_1, view_122, permute_88);  arg158_1 = view_122 = permute_88 = None
        view_123 = torch.ops.aten.view.default(addmm_34, [1, 49, 256]);  addmm_34 = None
        add_74 = torch.ops.aten.add.Tensor(add_70, view_123);  add_70 = view_123 = None
        var_mean_27 = torch.ops.aten.var_mean.correction(add_74, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean_27[0]
        getitem_97 = var_mean_27[1];  var_mean_27 = None
        add_75 = torch.ops.aten.add.Tensor(getitem_96, 1e-06);  getitem_96 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_74, getitem_97);  getitem_97 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = rsqrt_27 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, arg159_1);  mul_75 = arg159_1 = None
        add_76 = torch.ops.aten.add.Tensor(mul_76, arg160_1);  mul_76 = arg160_1 = None
        view_124 = torch.ops.aten.view.default(add_76, [49, 256])
        permute_89 = torch.ops.aten.permute.default(arg161_1, [1, 0]);  arg161_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg162_1, view_124, permute_89);  arg162_1 = view_124 = permute_89 = None
        view_125 = torch.ops.aten.view.default(addmm_35, [1, 49, 256]);  addmm_35 = None
        view_126 = torch.ops.aten.view.default(view_125, [1, 49, 8, -1]);  view_125 = None
        permute_90 = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None
        view_127 = torch.ops.aten.view.default(add_76, [49, 256]);  add_76 = None
        permute_91 = torch.ops.aten.permute.default(arg163_1, [1, 0]);  arg163_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg164_1, view_127, permute_91);  arg164_1 = view_127 = permute_91 = None
        view_128 = torch.ops.aten.view.default(addmm_36, [1, 49, 512]);  addmm_36 = None
        view_129 = torch.ops.aten.view.default(view_128, [1, -1, 2, 8, 32]);  view_128 = None
        permute_92 = torch.ops.aten.permute.default(view_129, [2, 0, 3, 1, 4]);  view_129 = None
        unbind_7 = torch.ops.aten.unbind.int(permute_92);  permute_92 = None
        getitem_98 = unbind_7[0]
        getitem_99 = unbind_7[1];  unbind_7 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_90, getitem_98, getitem_99, None, False);  permute_90 = getitem_98 = getitem_99 = None
        getitem_100 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_93 = torch.ops.aten.permute.default(getitem_100, [0, 2, 1, 3]);  getitem_100 = None
        view_130 = torch.ops.aten.view.default(permute_93, [1, 49, 256]);  permute_93 = None
        view_131 = torch.ops.aten.view.default(view_130, [49, 256]);  view_130 = None
        permute_94 = torch.ops.aten.permute.default(arg165_1, [1, 0]);  arg165_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg166_1, view_131, permute_94);  arg166_1 = view_131 = permute_94 = None
        view_132 = torch.ops.aten.view.default(addmm_37, [1, 49, 256]);  addmm_37 = None
        add_77 = torch.ops.aten.add.Tensor(add_74, view_132);  add_74 = view_132 = None
        var_mean_28 = torch.ops.aten.var_mean.correction(add_77, [2], correction = 0, keepdim = True)
        getitem_104 = var_mean_28[0]
        getitem_105 = var_mean_28[1];  var_mean_28 = None
        add_78 = torch.ops.aten.add.Tensor(getitem_104, 1e-06);  getitem_104 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_77, getitem_105);  getitem_105 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg167_1);  mul_77 = arg167_1 = None
        add_79 = torch.ops.aten.add.Tensor(mul_78, arg168_1);  mul_78 = arg168_1 = None
        view_133 = torch.ops.aten.view.default(add_79, [49, 256]);  add_79 = None
        permute_95 = torch.ops.aten.permute.default(arg169_1, [1, 0]);  arg169_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg170_1, view_133, permute_95);  arg170_1 = view_133 = permute_95 = None
        view_134 = torch.ops.aten.view.default(addmm_38, [1, 49, 1024]);  addmm_38 = None
        permute_96 = torch.ops.aten.permute.default(view_134, [0, 2, 1]);  view_134 = None
        view_135 = torch.ops.aten.view.default(permute_96, [1, 1024, 7, 7]);  permute_96 = None
        convolution_17 = torch.ops.aten.convolution.default(view_135, arg171_1, arg172_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  view_135 = arg171_1 = arg172_1 = None
        view_136 = torch.ops.aten.view.default(convolution_17, [1, 1024, 49]);  convolution_17 = None
        permute_97 = torch.ops.aten.permute.default(view_136, [0, 2, 1]);  view_136 = None
        mul_79 = torch.ops.aten.mul.Tensor(permute_97, 0.5)
        mul_80 = torch.ops.aten.mul.Tensor(permute_97, 0.7071067811865476);  permute_97 = None
        erf_7 = torch.ops.aten.erf.default(mul_80);  mul_80 = None
        add_80 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_79, add_80);  mul_79 = add_80 = None
        view_137 = torch.ops.aten.view.default(mul_81, [49, 1024]);  mul_81 = None
        permute_98 = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg174_1, view_137, permute_98);  arg174_1 = view_137 = permute_98 = None
        view_138 = torch.ops.aten.view.default(addmm_39, [1, 49, 256]);  addmm_39 = None
        add_81 = torch.ops.aten.add.Tensor(add_77, view_138);  add_77 = view_138 = None
        var_mean_29 = torch.ops.aten.var_mean.correction(add_81, [2], correction = 0, keepdim = True)
        getitem_106 = var_mean_29[0]
        getitem_107 = var_mean_29[1];  var_mean_29 = None
        add_82 = torch.ops.aten.add.Tensor(getitem_106, 1e-06);  getitem_106 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        sub_29 = torch.ops.aten.sub.Tensor(add_81, getitem_107);  add_81 = getitem_107 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, arg175_1);  mul_82 = arg175_1 = None
        add_83 = torch.ops.aten.add.Tensor(mul_83, arg176_1);  mul_83 = arg176_1 = None
        view_139 = torch.ops.aten.view.default(add_83, [1, 7, 7, -1]);  add_83 = None
        permute_99 = torch.ops.aten.permute.default(view_139, [0, 3, 1, 2]);  view_139 = None
        clone_7 = torch.ops.aten.clone.default(permute_99, memory_format = torch.contiguous_format);  permute_99 = None
        mean = torch.ops.aten.mean.dim(clone_7, [-1, -2]);  clone_7 = None
        permute_100 = torch.ops.aten.permute.default(arg177_1, [1, 0]);  arg177_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg178_1, mean, permute_100);  arg178_1 = mean = permute_100 = None
        return (addmm_40,)

def load_args(reader):
    buf0 = reader.storage(None, 18816, device=device(type='cuda', index=0))
    reader.tensor(buf0, (32, 3, 7, 7), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf1, (32,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf2, (1, 3, 224, 224), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf3, (32,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf4, (32,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf5, (32,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf6, (32,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf7, (32, 32), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf8, (32,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf9, (32, 32, 8, 8), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf10, (32,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf11, (32,), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf12, (32,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf13, (64, 32), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf14, (64,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf15, (32, 32), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf16, (32,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf17, (32,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf18, (32,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf19, (256, 32), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf20, (256,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf21, (256, 1, 3, 3), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf22, (256,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf23, (32, 256), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf24, (32,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf25, (32,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf26, (32,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf27, (32, 32), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf28, (32,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf29, (32, 32, 8, 8), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf30, (32,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf31, (32,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf32, (32,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf33, (64, 32), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf34, (64,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf35, (32, 32), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf36, (32,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf37, (32,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf38, (32,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf39, (256, 32), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf40, (256,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf41, (256, 1, 3, 3), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf42, (256,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf43, (32, 256), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf44, (32,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf45, (32,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf46, (32,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf47, (64, 32, 3, 3), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf48, (64,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf49, (64,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf50, (64,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf51, (64,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf52, (64,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf53, (64, 64), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf54, (64,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf55, (64, 64, 4, 4), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf56, (64,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf57, (64,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf58, (64,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf59, (128, 64), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf60, (128,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf61, (64, 64), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf62, (64,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf63, (64,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf64, (64,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf65, (512, 64), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf66, (512,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf67, (512, 1, 3, 3), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf68, (512,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf69, (64, 512), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf70, (64,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf71, (64,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf72, (64,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf73, (64, 64), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf74, (64,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf75, (64, 64, 4, 4), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf76, (64,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf77, (64,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf78, (64,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf79, (128, 64), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf80, (128,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf81, (64, 64), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf82, (64,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf83, (64,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf84, (64,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf85, (512, 64), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf86, (512,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf87, (512, 1, 3, 3), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf88, (512,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf89, (64, 512), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf90, (64,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf91, (64,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf92, (64,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 368640, device=device(type='cuda', index=0))
    reader.tensor(buf93, (160, 64, 3, 3), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf94, (160,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf95, (160,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf96, (160,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf97, (160,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf98, (160,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf99, (160, 160), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf100, (160,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf101, (160, 160, 2, 2), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf102, (160,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf103, (160,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf104, (160,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 204800, device=device(type='cuda', index=0))
    reader.tensor(buf105, (320, 160), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf106, (320,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf107, (160, 160), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf108, (160,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf109, (160,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf110, (160,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf111, (640, 160), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf112, (640,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 23040, device=device(type='cuda', index=0))
    reader.tensor(buf113, (640, 1, 3, 3), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf114, (640,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf115, (160, 640), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf116, (160,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf117, (160,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf118, (160,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf119, (160, 160), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf120, (160,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf121, (160, 160, 2, 2), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf122, (160,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf123, (160,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf124, (160,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 204800, device=device(type='cuda', index=0))
    reader.tensor(buf125, (320, 160), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf126, (320,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf127, (160, 160), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf128, (160,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf129, (160,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf130, (160,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf131, (640, 160), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf132, (640,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 23040, device=device(type='cuda', index=0))
    reader.tensor(buf133, (640, 1, 3, 3), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf134, (640,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf135, (160, 640), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf136, (160,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf137, (160,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf138, (160,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 1474560, device=device(type='cuda', index=0))
    reader.tensor(buf139, (256, 160, 3, 3), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf140, (256,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf141, (256,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf142, (256,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf143, (256,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf144, (256,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf145, (256, 256), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf146, (256,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf147, (512, 256), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf148, (512,), is_leaf=True)  # arg148_1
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
    buf155 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf155, (1024, 1, 3, 3), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf156, (1024,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf157, (256, 1024), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf158, (256,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf159, (256,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf160, (256,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf161, (256, 256), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf162, (256,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 524288, device=device(type='cuda', index=0))
    reader.tensor(buf163, (512, 256), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf164, (512,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf165, (256, 256), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf166, (256,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf167, (256,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf168, (256,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf169, (1024, 256), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf170, (1024,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf171, (1024, 1, 3, 3), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf172, (1024,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf173, (256, 1024), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf174, (256,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf175, (256,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf176, (256,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 1024000, device=device(type='cuda', index=0))
    reader.tensor(buf177, (1000, 256), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf178, (1000,), is_leaf=True)  # arg178_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
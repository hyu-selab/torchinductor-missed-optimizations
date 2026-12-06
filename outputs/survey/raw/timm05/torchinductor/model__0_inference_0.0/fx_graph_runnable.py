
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm05'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1):
        convolution = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None
        permute = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None
        clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None
        permute_1 = torch.ops.aten.permute.default(add_1, [0, 3, 1, 2]);  add_1 = None
        convolution_1 = torch.ops.aten.convolution.default(permute_1, arg5_1, arg6_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40);  arg5_1 = arg6_1 = None
        permute_2 = torch.ops.aten.permute.default(convolution_1, [0, 2, 3, 1]);  convolution_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(permute_2, [3], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_2 = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub_1 = torch.ops.aten.sub.Tensor(permute_2, getitem_3);  permute_2 = getitem_3 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg7_1);  mul_2 = arg7_1 = None
        add_3 = torch.ops.aten.add.Tensor(mul_3, arg8_1);  mul_3 = arg8_1 = None
        permute_3 = torch.ops.aten.permute.default(add_3, [0, 3, 1, 2]);  add_3 = None
        convolution_2 = torch.ops.aten.convolution.default(permute_3, arg9_1, arg10_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_3 = arg9_1 = arg10_1 = None
        mul_4 = torch.ops.aten.mul.Tensor(convolution_2, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(convolution_2, 0.7071067811865476);  convolution_2 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_4 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_4);  mul_4 = add_4 = None
        convolution_3 = torch.ops.aten.convolution.default(mul_6, arg11_1, arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_6 = arg11_1 = arg12_1 = None
        view = torch.ops.aten.view.default(arg13_1, [1, -1, 1, 1]);  arg13_1 = None
        mul_7 = torch.ops.aten.mul.Tensor(convolution_3, view);  convolution_3 = view = None
        add_5 = torch.ops.aten.add.Tensor(mul_7, permute_1);  mul_7 = permute_1 = None
        convolution_4 = torch.ops.aten.convolution.default(add_5, arg14_1, arg15_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40);  arg14_1 = arg15_1 = None
        permute_4 = torch.ops.aten.permute.default(convolution_4, [0, 2, 3, 1]);  convolution_4 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_4, [3], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_6 = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        sub_2 = torch.ops.aten.sub.Tensor(permute_4, getitem_5);  permute_4 = getitem_5 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg16_1);  mul_8 = arg16_1 = None
        add_7 = torch.ops.aten.add.Tensor(mul_9, arg17_1);  mul_9 = arg17_1 = None
        permute_5 = torch.ops.aten.permute.default(add_7, [0, 3, 1, 2]);  add_7 = None
        convolution_5 = torch.ops.aten.convolution.default(permute_5, arg18_1, arg19_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_5 = arg18_1 = arg19_1 = None
        mul_10 = torch.ops.aten.mul.Tensor(convolution_5, 0.5)
        mul_11 = torch.ops.aten.mul.Tensor(convolution_5, 0.7071067811865476);  convolution_5 = None
        erf_1 = torch.ops.aten.erf.default(mul_11);  mul_11 = None
        add_8 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_10, add_8);  mul_10 = add_8 = None
        convolution_6 = torch.ops.aten.convolution.default(mul_12, arg20_1, arg21_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_12 = arg20_1 = arg21_1 = None
        view_1 = torch.ops.aten.view.default(arg22_1, [1, -1, 1, 1]);  arg22_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(convolution_6, view_1);  convolution_6 = view_1 = None
        add_9 = torch.ops.aten.add.Tensor(mul_13, add_5);  mul_13 = add_5 = None
        permute_6 = torch.ops.aten.permute.default(add_9, [0, 2, 3, 1]);  add_9 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(permute_6, [3], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_10 = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        sub_3 = torch.ops.aten.sub.Tensor(permute_6, getitem_7);  permute_6 = getitem_7 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg23_1);  mul_14 = arg23_1 = None
        add_11 = torch.ops.aten.add.Tensor(mul_15, arg24_1);  mul_15 = arg24_1 = None
        permute_7 = torch.ops.aten.permute.default(add_11, [0, 3, 1, 2]);  add_11 = None
        convolution_7 = torch.ops.aten.convolution.default(permute_7, arg25_1, arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_7 = arg25_1 = arg26_1 = None
        convolution_8 = torch.ops.aten.convolution.default(convolution_7, arg27_1, arg28_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80);  arg27_1 = arg28_1 = None
        permute_8 = torch.ops.aten.permute.default(convolution_8, [0, 2, 3, 1]);  convolution_8 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(permute_8, [3], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_4 = torch.ops.aten.sub.Tensor(permute_8, getitem_9);  permute_8 = getitem_9 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg29_1);  mul_16 = arg29_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_17, arg30_1);  mul_17 = arg30_1 = None
        permute_9 = torch.ops.aten.permute.default(add_13, [0, 3, 1, 2]);  add_13 = None
        convolution_9 = torch.ops.aten.convolution.default(permute_9, arg31_1, arg32_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_9 = arg31_1 = arg32_1 = None
        mul_18 = torch.ops.aten.mul.Tensor(convolution_9, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(convolution_9, 0.7071067811865476);  convolution_9 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_14 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_14);  mul_18 = add_14 = None
        convolution_10 = torch.ops.aten.convolution.default(mul_20, arg33_1, arg34_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_20 = arg33_1 = arg34_1 = None
        view_2 = torch.ops.aten.view.default(arg35_1, [1, -1, 1, 1]);  arg35_1 = None
        mul_21 = torch.ops.aten.mul.Tensor(convolution_10, view_2);  convolution_10 = view_2 = None
        add_15 = torch.ops.aten.add.Tensor(mul_21, convolution_7);  mul_21 = convolution_7 = None
        convolution_11 = torch.ops.aten.convolution.default(add_15, arg36_1, arg37_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80);  arg36_1 = arg37_1 = None
        permute_10 = torch.ops.aten.permute.default(convolution_11, [0, 2, 3, 1]);  convolution_11 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(permute_10, [3], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_16 = torch.ops.aten.add.Tensor(getitem_10, 1e-06);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        sub_5 = torch.ops.aten.sub.Tensor(permute_10, getitem_11);  permute_10 = getitem_11 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, arg38_1);  mul_22 = arg38_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_23, arg39_1);  mul_23 = arg39_1 = None
        permute_11 = torch.ops.aten.permute.default(add_17, [0, 3, 1, 2]);  add_17 = None
        convolution_12 = torch.ops.aten.convolution.default(permute_11, arg40_1, arg41_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_11 = arg40_1 = arg41_1 = None
        mul_24 = torch.ops.aten.mul.Tensor(convolution_12, 0.5)
        mul_25 = torch.ops.aten.mul.Tensor(convolution_12, 0.7071067811865476);  convolution_12 = None
        erf_3 = torch.ops.aten.erf.default(mul_25);  mul_25 = None
        add_18 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_24, add_18);  mul_24 = add_18 = None
        convolution_13 = torch.ops.aten.convolution.default(mul_26, arg42_1, arg43_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_26 = arg42_1 = arg43_1 = None
        view_3 = torch.ops.aten.view.default(arg44_1, [1, -1, 1, 1]);  arg44_1 = None
        mul_27 = torch.ops.aten.mul.Tensor(convolution_13, view_3);  convolution_13 = view_3 = None
        add_19 = torch.ops.aten.add.Tensor(mul_27, add_15);  mul_27 = add_15 = None
        permute_12 = torch.ops.aten.permute.default(add_19, [0, 2, 3, 1]);  add_19 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(permute_12, [3], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_6 = torch.ops.aten.sub.Tensor(permute_12, getitem_13);  permute_12 = getitem_13 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg45_1);  mul_28 = arg45_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_29, arg46_1);  mul_29 = arg46_1 = None
        permute_13 = torch.ops.aten.permute.default(add_21, [0, 3, 1, 2]);  add_21 = None
        convolution_14 = torch.ops.aten.convolution.default(permute_13, arg47_1, arg48_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_13 = arg47_1 = arg48_1 = None
        convolution_15 = torch.ops.aten.convolution.default(convolution_14, arg49_1, arg50_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg49_1 = arg50_1 = None
        permute_14 = torch.ops.aten.permute.default(convolution_15, [0, 2, 3, 1]);  convolution_15 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(permute_14, [3], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_22 = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        sub_7 = torch.ops.aten.sub.Tensor(permute_14, getitem_15);  permute_14 = getitem_15 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg51_1);  mul_30 = arg51_1 = None
        add_23 = torch.ops.aten.add.Tensor(mul_31, arg52_1);  mul_31 = arg52_1 = None
        permute_15 = torch.ops.aten.permute.default(add_23, [0, 3, 1, 2]);  add_23 = None
        convolution_16 = torch.ops.aten.convolution.default(permute_15, arg53_1, arg54_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_15 = arg53_1 = arg54_1 = None
        mul_32 = torch.ops.aten.mul.Tensor(convolution_16, 0.5)
        mul_33 = torch.ops.aten.mul.Tensor(convolution_16, 0.7071067811865476);  convolution_16 = None
        erf_4 = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_24 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_32, add_24);  mul_32 = add_24 = None
        convolution_17 = torch.ops.aten.convolution.default(mul_34, arg55_1, arg56_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_34 = arg55_1 = arg56_1 = None
        view_4 = torch.ops.aten.view.default(arg57_1, [1, -1, 1, 1]);  arg57_1 = None
        mul_35 = torch.ops.aten.mul.Tensor(convolution_17, view_4);  convolution_17 = view_4 = None
        add_25 = torch.ops.aten.add.Tensor(mul_35, convolution_14);  mul_35 = convolution_14 = None
        convolution_18 = torch.ops.aten.convolution.default(add_25, arg58_1, arg59_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg58_1 = arg59_1 = None
        permute_16 = torch.ops.aten.permute.default(convolution_18, [0, 2, 3, 1]);  convolution_18 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(permute_16, [3], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_26 = torch.ops.aten.add.Tensor(getitem_16, 1e-06);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        sub_8 = torch.ops.aten.sub.Tensor(permute_16, getitem_17);  permute_16 = getitem_17 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg60_1);  mul_36 = arg60_1 = None
        add_27 = torch.ops.aten.add.Tensor(mul_37, arg61_1);  mul_37 = arg61_1 = None
        permute_17 = torch.ops.aten.permute.default(add_27, [0, 3, 1, 2]);  add_27 = None
        convolution_19 = torch.ops.aten.convolution.default(permute_17, arg62_1, arg63_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_17 = arg62_1 = arg63_1 = None
        mul_38 = torch.ops.aten.mul.Tensor(convolution_19, 0.5)
        mul_39 = torch.ops.aten.mul.Tensor(convolution_19, 0.7071067811865476);  convolution_19 = None
        erf_5 = torch.ops.aten.erf.default(mul_39);  mul_39 = None
        add_28 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_40 = torch.ops.aten.mul.Tensor(mul_38, add_28);  mul_38 = add_28 = None
        convolution_20 = torch.ops.aten.convolution.default(mul_40, arg64_1, arg65_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_40 = arg64_1 = arg65_1 = None
        view_5 = torch.ops.aten.view.default(arg66_1, [1, -1, 1, 1]);  arg66_1 = None
        mul_41 = torch.ops.aten.mul.Tensor(convolution_20, view_5);  convolution_20 = view_5 = None
        add_29 = torch.ops.aten.add.Tensor(mul_41, add_25);  mul_41 = add_25 = None
        convolution_21 = torch.ops.aten.convolution.default(add_29, arg67_1, arg68_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg67_1 = arg68_1 = None
        permute_18 = torch.ops.aten.permute.default(convolution_21, [0, 2, 3, 1]);  convolution_21 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(permute_18, [3], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_18, 1e-06);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_9 = torch.ops.aten.sub.Tensor(permute_18, getitem_19);  permute_18 = getitem_19 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg69_1);  mul_42 = arg69_1 = None
        add_31 = torch.ops.aten.add.Tensor(mul_43, arg70_1);  mul_43 = arg70_1 = None
        permute_19 = torch.ops.aten.permute.default(add_31, [0, 3, 1, 2]);  add_31 = None
        convolution_22 = torch.ops.aten.convolution.default(permute_19, arg71_1, arg72_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_19 = arg71_1 = arg72_1 = None
        mul_44 = torch.ops.aten.mul.Tensor(convolution_22, 0.5)
        mul_45 = torch.ops.aten.mul.Tensor(convolution_22, 0.7071067811865476);  convolution_22 = None
        erf_6 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_32 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_44, add_32);  mul_44 = add_32 = None
        convolution_23 = torch.ops.aten.convolution.default(mul_46, arg73_1, arg74_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_46 = arg73_1 = arg74_1 = None
        view_6 = torch.ops.aten.view.default(arg75_1, [1, -1, 1, 1]);  arg75_1 = None
        mul_47 = torch.ops.aten.mul.Tensor(convolution_23, view_6);  convolution_23 = view_6 = None
        add_33 = torch.ops.aten.add.Tensor(mul_47, add_29);  mul_47 = add_29 = None
        convolution_24 = torch.ops.aten.convolution.default(add_33, arg76_1, arg77_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg76_1 = arg77_1 = None
        permute_20 = torch.ops.aten.permute.default(convolution_24, [0, 2, 3, 1]);  convolution_24 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_20, [3], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_34 = torch.ops.aten.add.Tensor(getitem_20, 1e-06);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        sub_10 = torch.ops.aten.sub.Tensor(permute_20, getitem_21);  permute_20 = getitem_21 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg78_1);  mul_48 = arg78_1 = None
        add_35 = torch.ops.aten.add.Tensor(mul_49, arg79_1);  mul_49 = arg79_1 = None
        permute_21 = torch.ops.aten.permute.default(add_35, [0, 3, 1, 2]);  add_35 = None
        convolution_25 = torch.ops.aten.convolution.default(permute_21, arg80_1, arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_21 = arg80_1 = arg81_1 = None
        mul_50 = torch.ops.aten.mul.Tensor(convolution_25, 0.5)
        mul_51 = torch.ops.aten.mul.Tensor(convolution_25, 0.7071067811865476);  convolution_25 = None
        erf_7 = torch.ops.aten.erf.default(mul_51);  mul_51 = None
        add_36 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_50, add_36);  mul_50 = add_36 = None
        convolution_26 = torch.ops.aten.convolution.default(mul_52, arg82_1, arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_52 = arg82_1 = arg83_1 = None
        view_7 = torch.ops.aten.view.default(arg84_1, [1, -1, 1, 1]);  arg84_1 = None
        mul_53 = torch.ops.aten.mul.Tensor(convolution_26, view_7);  convolution_26 = view_7 = None
        add_37 = torch.ops.aten.add.Tensor(mul_53, add_33);  mul_53 = add_33 = None
        convolution_27 = torch.ops.aten.convolution.default(add_37, arg85_1, arg86_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg85_1 = arg86_1 = None
        permute_22 = torch.ops.aten.permute.default(convolution_27, [0, 2, 3, 1]);  convolution_27 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(permute_22, [3], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_38 = torch.ops.aten.add.Tensor(getitem_22, 1e-06);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        sub_11 = torch.ops.aten.sub.Tensor(permute_22, getitem_23);  permute_22 = getitem_23 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, arg87_1);  mul_54 = arg87_1 = None
        add_39 = torch.ops.aten.add.Tensor(mul_55, arg88_1);  mul_55 = arg88_1 = None
        permute_23 = torch.ops.aten.permute.default(add_39, [0, 3, 1, 2]);  add_39 = None
        convolution_28 = torch.ops.aten.convolution.default(permute_23, arg89_1, arg90_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_23 = arg89_1 = arg90_1 = None
        mul_56 = torch.ops.aten.mul.Tensor(convolution_28, 0.5)
        mul_57 = torch.ops.aten.mul.Tensor(convolution_28, 0.7071067811865476);  convolution_28 = None
        erf_8 = torch.ops.aten.erf.default(mul_57);  mul_57 = None
        add_40 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_56, add_40);  mul_56 = add_40 = None
        convolution_29 = torch.ops.aten.convolution.default(mul_58, arg91_1, arg92_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_58 = arg91_1 = arg92_1 = None
        view_8 = torch.ops.aten.view.default(arg93_1, [1, -1, 1, 1]);  arg93_1 = None
        mul_59 = torch.ops.aten.mul.Tensor(convolution_29, view_8);  convolution_29 = view_8 = None
        add_41 = torch.ops.aten.add.Tensor(mul_59, add_37);  mul_59 = add_37 = None
        convolution_30 = torch.ops.aten.convolution.default(add_41, arg94_1, arg95_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg94_1 = arg95_1 = None
        permute_24 = torch.ops.aten.permute.default(convolution_30, [0, 2, 3, 1]);  convolution_30 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(permute_24, [3], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_12 = torch.ops.aten.sub.Tensor(permute_24, getitem_25);  permute_24 = getitem_25 = None
        mul_60 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, arg96_1);  mul_60 = arg96_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_61, arg97_1);  mul_61 = arg97_1 = None
        permute_25 = torch.ops.aten.permute.default(add_43, [0, 3, 1, 2]);  add_43 = None
        convolution_31 = torch.ops.aten.convolution.default(permute_25, arg98_1, arg99_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_25 = arg98_1 = arg99_1 = None
        mul_62 = torch.ops.aten.mul.Tensor(convolution_31, 0.5)
        mul_63 = torch.ops.aten.mul.Tensor(convolution_31, 0.7071067811865476);  convolution_31 = None
        erf_9 = torch.ops.aten.erf.default(mul_63);  mul_63 = None
        add_44 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_62, add_44);  mul_62 = add_44 = None
        convolution_32 = torch.ops.aten.convolution.default(mul_64, arg100_1, arg101_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_64 = arg100_1 = arg101_1 = None
        view_9 = torch.ops.aten.view.default(arg102_1, [1, -1, 1, 1]);  arg102_1 = None
        mul_65 = torch.ops.aten.mul.Tensor(convolution_32, view_9);  convolution_32 = view_9 = None
        add_45 = torch.ops.aten.add.Tensor(mul_65, add_41);  mul_65 = add_41 = None
        permute_26 = torch.ops.aten.permute.default(add_45, [0, 2, 3, 1]);  add_45 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_26, [3], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_13 = torch.ops.aten.sub.Tensor(permute_26, getitem_27);  permute_26 = getitem_27 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, arg103_1);  mul_66 = arg103_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_67, arg104_1);  mul_67 = arg104_1 = None
        permute_27 = torch.ops.aten.permute.default(add_47, [0, 3, 1, 2]);  add_47 = None
        convolution_33 = torch.ops.aten.convolution.default(permute_27, arg105_1, arg106_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_27 = arg105_1 = arg106_1 = None
        convolution_34 = torch.ops.aten.convolution.default(convolution_33, arg107_1, arg108_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320);  arg107_1 = arg108_1 = None
        permute_28 = torch.ops.aten.permute.default(convolution_34, [0, 2, 3, 1]);  convolution_34 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(permute_28, [3], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_28, 1e-06);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_14 = torch.ops.aten.sub.Tensor(permute_28, getitem_29);  permute_28 = getitem_29 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, arg109_1);  mul_68 = arg109_1 = None
        add_49 = torch.ops.aten.add.Tensor(mul_69, arg110_1);  mul_69 = arg110_1 = None
        permute_29 = torch.ops.aten.permute.default(add_49, [0, 3, 1, 2]);  add_49 = None
        convolution_35 = torch.ops.aten.convolution.default(permute_29, arg111_1, arg112_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_29 = arg111_1 = arg112_1 = None
        mul_70 = torch.ops.aten.mul.Tensor(convolution_35, 0.5)
        mul_71 = torch.ops.aten.mul.Tensor(convolution_35, 0.7071067811865476);  convolution_35 = None
        erf_10 = torch.ops.aten.erf.default(mul_71);  mul_71 = None
        add_50 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_70, add_50);  mul_70 = add_50 = None
        convolution_36 = torch.ops.aten.convolution.default(mul_72, arg113_1, arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_72 = arg113_1 = arg114_1 = None
        view_10 = torch.ops.aten.view.default(arg115_1, [1, -1, 1, 1]);  arg115_1 = None
        mul_73 = torch.ops.aten.mul.Tensor(convolution_36, view_10);  convolution_36 = view_10 = None
        add_51 = torch.ops.aten.add.Tensor(mul_73, convolution_33);  mul_73 = convolution_33 = None
        convolution_37 = torch.ops.aten.convolution.default(add_51, arg116_1, arg117_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320);  arg116_1 = arg117_1 = None
        permute_30 = torch.ops.aten.permute.default(convolution_37, [0, 2, 3, 1]);  convolution_37 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(permute_30, [3], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_15 = torch.ops.aten.sub.Tensor(permute_30, getitem_31);  permute_30 = getitem_31 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, arg118_1);  mul_74 = arg118_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_75, arg119_1);  mul_75 = arg119_1 = None
        permute_31 = torch.ops.aten.permute.default(add_53, [0, 3, 1, 2]);  add_53 = None
        convolution_38 = torch.ops.aten.convolution.default(permute_31, arg120_1, arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_31 = arg120_1 = arg121_1 = None
        mul_76 = torch.ops.aten.mul.Tensor(convolution_38, 0.5)
        mul_77 = torch.ops.aten.mul.Tensor(convolution_38, 0.7071067811865476);  convolution_38 = None
        erf_11 = torch.ops.aten.erf.default(mul_77);  mul_77 = None
        add_54 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_76, add_54);  mul_76 = add_54 = None
        convolution_39 = torch.ops.aten.convolution.default(mul_78, arg122_1, arg123_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_78 = arg122_1 = arg123_1 = None
        view_11 = torch.ops.aten.view.default(arg124_1, [1, -1, 1, 1]);  arg124_1 = None
        mul_79 = torch.ops.aten.mul.Tensor(convolution_39, view_11);  convolution_39 = view_11 = None
        add_55 = torch.ops.aten.add.Tensor(mul_79, add_51);  mul_79 = add_51 = None
        mean = torch.ops.aten.mean.dim(add_55, [-1, -2], True);  add_55 = None
        as_strided = torch.ops.aten.as_strided.default(mean, [1, 320, 1, 1], [320, 1, 320, 320]);  mean = None
        permute_32 = torch.ops.aten.permute.default(as_strided, [0, 2, 3, 1]);  as_strided = None
        var_mean_16 = torch.ops.aten.var_mean.correction(permute_32, [3], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_56 = torch.ops.aten.add.Tensor(getitem_32, 1e-06);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        sub_16 = torch.ops.aten.sub.Tensor(permute_32, getitem_33);  permute_32 = getitem_33 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, arg125_1);  mul_80 = arg125_1 = None
        add_57 = torch.ops.aten.add.Tensor(mul_81, arg126_1);  mul_81 = arg126_1 = None
        permute_33 = torch.ops.aten.permute.default(add_57, [0, 3, 1, 2]);  add_57 = None
        view_12 = torch.ops.aten.view.default(permute_33, [1, 320]);  permute_33 = None
        permute_34 = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        addmm = torch.ops.aten.addmm.default(arg128_1, view_12, permute_34);  arg128_1 = view_12 = permute_34 = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf0, (40, 3, 4, 4), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf1, (40,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf2, (1, 3, 224, 224), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf3, (40,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf4, (40,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 7840, device=device(type='cuda', index=0))
    reader.tensor(buf5, (40, 1, 7, 7), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf6, (40,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf7, (40,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf8, (40,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf9, (160, 40, 1, 1), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf10, (160,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf11, (40, 160, 1, 1), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf12, (40,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf13, (40,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 7840, device=device(type='cuda', index=0))
    reader.tensor(buf14, (40, 1, 7, 7), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf15, (40,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf16, (40,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf17, (40,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf18, (160, 40, 1, 1), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf19, (160,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf20, (40, 160, 1, 1), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf21, (40,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf22, (40,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf23, (40,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf24, (40,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf25, (80, 40, 2, 2), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf26, (80,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 15680, device=device(type='cuda', index=0))
    reader.tensor(buf27, (80, 1, 7, 7), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf28, (80,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf29, (80,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf30, (80,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf31, (320, 80, 1, 1), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf32, (320,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf33, (80, 320, 1, 1), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf34, (80,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf35, (80,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 15680, device=device(type='cuda', index=0))
    reader.tensor(buf36, (80, 1, 7, 7), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf37, (80,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf38, (80,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf39, (80,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf40, (320, 80, 1, 1), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf41, (320,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf42, (80, 320, 1, 1), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf43, (80,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf44, (80,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf45, (80,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf46, (80,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 204800, device=device(type='cuda', index=0))
    reader.tensor(buf47, (160, 80, 2, 2), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf48, (160,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf49, (160, 1, 7, 7), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf50, (160,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf51, (160,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf52, (160,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf53, (640, 160, 1, 1), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf54, (640,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf55, (160, 640, 1, 1), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf56, (160,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf57, (160,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf58, (160, 1, 7, 7), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf59, (160,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf60, (160,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf61, (160,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf62, (640, 160, 1, 1), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf63, (640,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf64, (160, 640, 1, 1), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf65, (160,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf66, (160,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf67, (160, 1, 7, 7), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf68, (160,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf69, (160,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf70, (160,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf71, (640, 160, 1, 1), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf72, (640,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf73, (160, 640, 1, 1), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf74, (160,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf75, (160,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf76, (160, 1, 7, 7), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf77, (160,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf78, (160,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf79, (160,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf80, (640, 160, 1, 1), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf81, (640,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf82, (160, 640, 1, 1), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf83, (160,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf84, (160,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf85, (160, 1, 7, 7), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf86, (160,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf87, (160,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf88, (160,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf89, (640, 160, 1, 1), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf90, (640,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf91, (160, 640, 1, 1), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf92, (160,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf93, (160,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 31360, device=device(type='cuda', index=0))
    reader.tensor(buf94, (160, 1, 7, 7), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf95, (160,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf96, (160,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf97, (160,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf98, (640, 160, 1, 1), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf99, (640,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf100, (160, 640, 1, 1), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf101, (160,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf102, (160,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf103, (160,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf104, (160,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 819200, device=device(type='cuda', index=0))
    reader.tensor(buf105, (320, 160, 2, 2), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf106, (320,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf107, (320, 1, 7, 7), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf108, (320,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf109, (320,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf110, (320,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf111, (1280, 320, 1, 1), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf112, (1280,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf113, (320, 1280, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf114, (320,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf115, (320,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf116, (320, 1, 7, 7), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf117, (320,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf118, (320,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf119, (320,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf120, (1280, 320, 1, 1), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf121, (1280,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf122, (320, 1280, 1, 1), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf123, (320,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf124, (320,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf125, (320,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf126, (320,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 1280000, device=device(type='cuda', index=0))
    reader.tensor(buf127, (1000, 320), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf128, (1000,), is_leaf=True)  # arg128_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
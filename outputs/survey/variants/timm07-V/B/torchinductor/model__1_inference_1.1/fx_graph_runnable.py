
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/variants/timm07-V/B'
torch._inductor.config.deterministic = False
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
        convolution_1 = torch.ops.aten.convolution.default(permute_1, arg5_1, arg6_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  arg5_1 = arg6_1 = None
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
        view = torch.ops.aten.view.default(add_3, [4096, 24]);  add_3 = None
        permute_3 = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        addmm = torch.ops.aten.addmm.default(arg10_1, view, permute_3);  arg10_1 = view = permute_3 = None
        view_1 = torch.ops.aten.view.default(addmm, [1, 64, 64, 96]);  addmm = None
        mul_4 = torch.ops.aten.mul.Tensor(view_1, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_1, 0.7071067811865476);  view_1 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_4 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_4);  mul_4 = add_4 = None
        view_2 = torch.ops.aten.view.default(mul_6, [4096, 96]);  mul_6 = None
        permute_4 = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg12_1, view_2, permute_4);  arg12_1 = view_2 = permute_4 = None
        view_3 = torch.ops.aten.view.default(addmm_1, [1, 64, 64, 24]);  addmm_1 = None
        mul_7 = torch.ops.aten.mul.Tensor(arg13_1, view_3);  arg13_1 = view_3 = None
        permute_5 = torch.ops.aten.permute.default(mul_7, [0, 3, 1, 2]);  mul_7 = None
        add_5 = torch.ops.aten.add.Tensor(permute_1, permute_5);  permute_1 = permute_5 = None
        convolution_2 = torch.ops.aten.convolution.default(add_5, arg14_1, arg15_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  arg14_1 = arg15_1 = None
        permute_6 = torch.ops.aten.permute.default(convolution_2, [0, 2, 3, 1]);  convolution_2 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_6, [3], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_6 = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        sub_2 = torch.ops.aten.sub.Tensor(permute_6, getitem_5);  permute_6 = getitem_5 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg16_1);  mul_8 = arg16_1 = None
        add_7 = torch.ops.aten.add.Tensor(mul_9, arg17_1);  mul_9 = arg17_1 = None
        view_4 = torch.ops.aten.view.default(add_7, [4096, 24]);  add_7 = None
        permute_7 = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg19_1, view_4, permute_7);  arg19_1 = view_4 = permute_7 = None
        view_5 = torch.ops.aten.view.default(addmm_2, [1, 64, 64, 96]);  addmm_2 = None
        mul_10 = torch.ops.aten.mul.Tensor(view_5, 0.5)
        mul_11 = torch.ops.aten.mul.Tensor(view_5, 0.7071067811865476);  view_5 = None
        erf_1 = torch.ops.aten.erf.default(mul_11);  mul_11 = None
        add_8 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_10, add_8);  mul_10 = add_8 = None
        view_6 = torch.ops.aten.view.default(mul_12, [4096, 96]);  mul_12 = None
        permute_8 = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg21_1, view_6, permute_8);  arg21_1 = view_6 = permute_8 = None
        view_7 = torch.ops.aten.view.default(addmm_3, [1, 64, 64, 24]);  addmm_3 = None
        mul_13 = torch.ops.aten.mul.Tensor(arg22_1, view_7);  arg22_1 = view_7 = None
        permute_9 = torch.ops.aten.permute.default(mul_13, [0, 3, 1, 2]);  mul_13 = None
        add_9 = torch.ops.aten.add.Tensor(add_5, permute_9);  add_5 = permute_9 = None
        permute_10 = torch.ops.aten.permute.default(add_9, [0, 2, 3, 1]);  add_9 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(permute_10, [3], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_10 = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        sub_3 = torch.ops.aten.sub.Tensor(permute_10, getitem_7);  permute_10 = getitem_7 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg23_1);  mul_14 = arg23_1 = None
        add_11 = torch.ops.aten.add.Tensor(mul_15, arg24_1);  mul_15 = arg24_1 = None
        permute_11 = torch.ops.aten.permute.default(add_11, [0, 3, 1, 2]);  add_11 = None
        convolution_3 = torch.ops.aten.convolution.default(permute_11, arg25_1, arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_11 = arg25_1 = arg26_1 = None
        convolution_4 = torch.ops.aten.convolution.default(convolution_3, arg27_1, arg28_1, [1, 1], [2, 2], [1, 1], False, [0, 0], 48);  arg27_1 = arg28_1 = None
        permute_12 = torch.ops.aten.permute.default(convolution_4, [0, 2, 3, 1]);  convolution_4 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(permute_12, [3], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_4 = torch.ops.aten.sub.Tensor(permute_12, getitem_9);  permute_12 = getitem_9 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg29_1);  mul_16 = arg29_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_17, arg30_1);  mul_17 = arg30_1 = None
        view_8 = torch.ops.aten.view.default(add_13, [1024, 48]);  add_13 = None
        permute_13 = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg32_1, view_8, permute_13);  arg32_1 = view_8 = permute_13 = None
        view_9 = torch.ops.aten.view.default(addmm_4, [1, 32, 32, 192]);  addmm_4 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_9, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476);  view_9 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_14 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_14);  mul_18 = add_14 = None
        view_10 = torch.ops.aten.view.default(mul_20, [1024, 192]);  mul_20 = None
        permute_14 = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg34_1, view_10, permute_14);  arg34_1 = view_10 = permute_14 = None
        view_11 = torch.ops.aten.view.default(addmm_5, [1, 32, 32, 48]);  addmm_5 = None
        mul_21 = torch.ops.aten.mul.Tensor(arg35_1, view_11);  arg35_1 = view_11 = None
        permute_15 = torch.ops.aten.permute.default(mul_21, [0, 3, 1, 2]);  mul_21 = None
        add_15 = torch.ops.aten.add.Tensor(convolution_3, permute_15);  convolution_3 = permute_15 = None
        split = torch.ops.aten.split.Tensor(add_15, 24, 1)
        getitem_10 = split[0]
        getitem_11 = split[1];  split = None
        convolution_5 = torch.ops.aten.convolution.default(getitem_10, arg36_1, arg37_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  getitem_10 = arg36_1 = arg37_1 = None
        cat = torch.ops.aten.cat.default([convolution_5, getitem_11], 1);  convolution_5 = getitem_11 = None
        view_12 = torch.ops.aten.view.default(cat, [1, 48, 1024]);  cat = None
        permute_16 = torch.ops.aten.permute.default(view_12, [0, 2, 1]);  view_12 = None
        full = torch.ops.aten.full.default([1, 32, 32], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        device_put = torch.ops.prims.device_put.default(full, device(type='cuda', index=0));  full = None
        convert_element_type = torch.ops.prims.convert_element_type.default(device_put, torch.bool);  device_put = convert_element_type = None
        full_default = torch.ops.aten.full.default([1, 32, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        cumsum = torch.ops.aten.cumsum.default(full_default, 1, dtype = torch.float32)
        cumsum_1 = torch.ops.aten.cumsum.default(full_default, 2, dtype = torch.float32);  full_default = None
        slice_1 = torch.ops.aten.slice.Tensor(cumsum, 1, -1, 9223372036854775807)
        add_16 = torch.ops.aten.add.Tensor(slice_1, 1e-06);  slice_1 = None
        div = torch.ops.aten.div.Tensor(cumsum, add_16);  cumsum = add_16 = None
        mul_22 = torch.ops.aten.mul.Tensor(div, 6.283185307179586);  div = None
        slice_2 = torch.ops.aten.slice.Tensor(cumsum_1, 2, -1, 9223372036854775807)
        add_17 = torch.ops.aten.add.Tensor(slice_2, 1e-06);  slice_2 = None
        div_1 = torch.ops.aten.div.Tensor(cumsum_1, add_17);  cumsum_1 = add_17 = None
        mul_23 = torch.ops.aten.mul.Tensor(div_1, 6.283185307179586);  div_1 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(iota, torch.float32);  iota = None
        div_2 = torch.ops.aten.div.Tensor_mode(convert_element_type_1, 2, rounding_mode = 'floor');  convert_element_type_1 = None
        mul_24 = torch.ops.aten.mul.Tensor(div_2, 2);  div_2 = None
        div_3 = torch.ops.aten.div.Tensor(mul_24, 32);  mul_24 = None
        pow_1 = torch.ops.aten.pow.Scalar(10000.0, div_3);  div_3 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(mul_23, 3);  mul_23 = None
        div_4 = torch.ops.aten.div.Tensor(unsqueeze, pow_1);  unsqueeze = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_22, 3);  mul_22 = None
        div_5 = torch.ops.aten.div.Tensor(unsqueeze_1, pow_1);  unsqueeze_1 = pow_1 = None
        slice_3 = torch.ops.aten.slice.Tensor(div_4, 3, 0, 9223372036854775807, 2)
        sin = torch.ops.aten.sin.default(slice_3);  slice_3 = None
        slice_4 = torch.ops.aten.slice.Tensor(div_4, 3, 1, 9223372036854775807, 2);  div_4 = None
        cos = torch.ops.aten.cos.default(slice_4);  slice_4 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(sin, 4);  sin = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(cos, 4);  cos = None
        cat_1 = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], 4);  unsqueeze_2 = unsqueeze_3 = None
        view_13 = torch.ops.aten.view.default(cat_1, [1, 32, 32, 32]);  cat_1 = None
        slice_5 = torch.ops.aten.slice.Tensor(div_5, 3, 0, 9223372036854775807, 2)
        sin_1 = torch.ops.aten.sin.default(slice_5);  slice_5 = None
        slice_6 = torch.ops.aten.slice.Tensor(div_5, 3, 1, 9223372036854775807, 2);  div_5 = None
        cos_1 = torch.ops.aten.cos.default(slice_6);  slice_6 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(sin_1, 4);  sin_1 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(cos_1, 4);  cos_1 = None
        cat_2 = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5], 4);  unsqueeze_4 = unsqueeze_5 = None
        view_14 = torch.ops.aten.view.default(cat_2, [1, 32, 32, 32]);  cat_2 = None
        cat_3 = torch.ops.aten.cat.default([view_14, view_13], 3);  view_14 = view_13 = None
        permute_17 = torch.ops.aten.permute.default(cat_3, [0, 3, 1, 2]);  cat_3 = None
        convolution_6 = torch.ops.aten.convolution.default(permute_17, arg38_1, arg39_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_17 = arg38_1 = arg39_1 = None
        view_15 = torch.ops.aten.view.default(convolution_6, [1, 48, 1024]);  convolution_6 = None
        permute_18 = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None
        add_18 = torch.ops.aten.add.Tensor(permute_16, permute_18);  permute_16 = permute_18 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_18, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_5[0]
        getitem_13 = var_mean_5[1];  var_mean_5 = None
        add_19 = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_18, getitem_13);  getitem_13 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, arg41_1);  mul_25 = arg41_1 = None
        add_20 = torch.ops.aten.add.Tensor(mul_26, arg42_1);  mul_26 = arg42_1 = None
        view_16 = torch.ops.aten.view.default(add_20, [1024, 48]);  add_20 = None
        permute_19 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg44_1, view_16, permute_19);  arg44_1 = view_16 = permute_19 = None
        view_17 = torch.ops.aten.view.default(addmm_6, [1, 1024, 144]);  addmm_6 = None
        view_18 = torch.ops.aten.view.default(view_17, [1, 1024, 3, 4, -1]);  view_17 = None
        permute_20 = torch.ops.aten.permute.default(view_18, [2, 0, 3, 4, 1]);  view_18 = None
        unbind = torch.ops.aten.unbind.int(permute_20);  permute_20 = None
        getitem_14 = unbind[0]
        getitem_15 = unbind[1]
        getitem_16 = unbind[2];  unbind = None
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(getitem_14, 2.0)
        sum_1 = torch.ops.aten.sum.dim_IntList(pow_2, [3], True);  pow_2 = None
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(sum_1, 0.5);  sum_1 = None
        clamp_min = torch.ops.aten.clamp_min.default(pow_3, 1e-12);  pow_3 = None
        expand = torch.ops.aten.expand.default(clamp_min, [1, 4, 12, 1024]);  clamp_min = None
        div_6 = torch.ops.aten.div.Tensor(getitem_14, expand);  getitem_14 = expand = None
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(getitem_15, 2.0)
        sum_2 = torch.ops.aten.sum.dim_IntList(pow_4, [3], True);  pow_4 = None
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(sum_2, 0.5);  sum_2 = None
        clamp_min_1 = torch.ops.aten.clamp_min.default(pow_5, 1e-12);  pow_5 = None
        expand_1 = torch.ops.aten.expand.default(clamp_min_1, [1, 4, 12, 1024]);  clamp_min_1 = None
        div_7 = torch.ops.aten.div.Tensor(getitem_15, expand_1);  getitem_15 = expand_1 = None
        permute_21 = torch.ops.aten.permute.default(div_7, [0, 1, 3, 2]);  div_7 = None
        expand_2 = torch.ops.aten.expand.default(div_6, [1, 4, 12, 1024]);  div_6 = None
        view_19 = torch.ops.aten.view.default(expand_2, [4, 12, 1024]);  expand_2 = None
        expand_3 = torch.ops.aten.expand.default(permute_21, [1, 4, 1024, 12]);  permute_21 = None
        view_20 = torch.ops.aten.view.default(expand_3, [4, 1024, 12]);  expand_3 = None
        bmm = torch.ops.aten.bmm.default(view_19, view_20);  view_19 = view_20 = None
        view_21 = torch.ops.aten.view.default(bmm, [1, 4, 12, 12]);  bmm = None
        mul_tensor_10 = torch.ops.aten.mul.Tensor(view_21, arg45_1)
        scalar_tensor_default_2 = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        ge_scalar_2 = torch.ops.aten.ge.Scalar(arg45_1, 0)
        neg_default_2 = torch.ops.aten.neg.default(scalar_tensor_default_2)
        where_self_4 = torch.ops.aten.where.self(ge_scalar_2, scalar_tensor_default_2, neg_default_2);  ge_scalar_2 = scalar_tensor_default_2 = neg_default_2 = None
        mul_tensor_11 = torch.ops.aten.mul.Tensor(view_21, where_self_4);  view_21 = None
        amax_default_4 = torch.ops.aten.amax.default(mul_tensor_11, [-1], True)
        sub_tensor_4 = torch.ops.aten.sub.Tensor(mul_tensor_11, amax_default_4);  mul_tensor_11 = amax_default_4 = None
        mul_tensor_12 = torch.ops.aten.mul.Tensor(where_self_4, arg45_1);  where_self_4 = arg45_1 = None
        mul_tensor_13 = torch.ops.aten.mul.Tensor(sub_tensor_4, mul_tensor_12);  sub_tensor_4 = mul_tensor_12 = None
        amax_default_5 = torch.ops.aten.amax.default(mul_tensor_10, [-1], True)
        sub_tensor_5 = torch.ops.aten.sub.Tensor(mul_tensor_10, amax_default_5);  amax_default_5 = None
        abs_default_2 = torch.ops.aten.abs.default(mul_tensor_10)
        ne_scalar_2 = torch.ops.aten.ne.Scalar(abs_default_2, inf);  abs_default_2 = None
        eq_tensor_2 = torch.ops.aten.eq.Tensor(mul_tensor_10, mul_tensor_10);  mul_tensor_10 = None
        mul_tensor_14 = torch.ops.aten.mul.Tensor(eq_tensor_2, ne_scalar_2);  eq_tensor_2 = ne_scalar_2 = None
        logical_not_default_4 = torch.ops.aten.logical_not.default(mul_tensor_14);  mul_tensor_14 = None
        any_dims_2 = torch.ops.aten.any.dims(logical_not_default_4, [-1], True);  logical_not_default_4 = None
        logical_not_default_5 = torch.ops.aten.logical_not.default(any_dims_2);  any_dims_2 = None
        where_self_5 = torch.ops.aten.where.self(logical_not_default_5, mul_tensor_13, sub_tensor_5);  logical_not_default_5 = mul_tensor_13 = sub_tensor_5 = None
        exp = torch.ops.aten.exp.default(where_self_5);  where_self_5 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div_8 = torch.ops.aten.div.Tensor(exp, sum_3);  exp = sum_3 = None
        expand_4 = torch.ops.aten.expand.default(div_8, [1, 4, 12, 12]);  div_8 = None
        view_22 = torch.ops.aten.view.default(expand_4, [4, 12, 12]);  expand_4 = None
        expand_5 = torch.ops.aten.expand.default(getitem_16, [1, 4, 12, 1024]);  getitem_16 = None
        view_23 = torch.ops.aten.view.default(expand_5, [4, 12, 1024]);  expand_5 = None
        bmm_1 = torch.ops.aten.bmm.default(view_22, view_23);  view_22 = view_23 = None
        view_24 = torch.ops.aten.view.default(bmm_1, [1, 4, 12, 1024]);  bmm_1 = None
        permute_22 = torch.ops.aten.permute.default(view_24, [0, 3, 1, 2]);  view_24 = None
        view_25 = torch.ops.aten.view.default(permute_22, [1, 1024, 48]);  permute_22 = None
        view_26 = torch.ops.aten.view.default(view_25, [1024, 48]);  view_25 = None
        permute_23 = torch.ops.aten.permute.default(arg46_1, [1, 0]);  arg46_1 = None
        mm = torch.ops.aten.mm.default(view_26, permute_23);  view_26 = permute_23 = None
        add_21 = torch.ops.aten.add.Tensor(mm, arg47_1);  mm = arg47_1 = None
        view_27 = torch.ops.aten.view.default(add_21, [1, 1024, 48]);  add_21 = None
        mul_28 = torch.ops.aten.mul.Tensor(arg40_1, view_27);  arg40_1 = view_27 = None
        add_22 = torch.ops.aten.add.Tensor(add_18, mul_28);  add_18 = mul_28 = None
        view_28 = torch.ops.aten.view.default(add_22, [1, 32, 32, 48]);  add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(view_28, [3], correction = 0, keepdim = True)
        getitem_17 = var_mean_6[0]
        getitem_18 = var_mean_6[1];  var_mean_6 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_17, 1e-06);  getitem_17 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_7 = torch.ops.aten.sub.Tensor(view_28, getitem_18);  view_28 = getitem_18 = None
        mul_29 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_6);  sub_7 = rsqrt_6 = None
        mul_30 = torch.ops.aten.mul.Tensor(mul_29, arg48_1);  mul_29 = arg48_1 = None
        add_24 = torch.ops.aten.add.Tensor(mul_30, arg49_1);  mul_30 = arg49_1 = None
        view_29 = torch.ops.aten.view.default(add_24, [1024, 48]);  add_24 = None
        permute_24 = torch.ops.aten.permute.default(arg50_1, [1, 0]);  arg50_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg51_1, view_29, permute_24);  arg51_1 = view_29 = permute_24 = None
        view_30 = torch.ops.aten.view.default(addmm_7, [1, 32, 32, 192]);  addmm_7 = None
        mul_31 = torch.ops.aten.mul.Tensor(view_30, 0.5)
        mul_32 = torch.ops.aten.mul.Tensor(view_30, 0.7071067811865476);  view_30 = None
        erf_3 = torch.ops.aten.erf.default(mul_32);  mul_32 = None
        add_25 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_31, add_25);  mul_31 = add_25 = None
        view_31 = torch.ops.aten.view.default(mul_33, [1024, 192]);  mul_33 = None
        permute_25 = torch.ops.aten.permute.default(arg52_1, [1, 0]);  arg52_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg53_1, view_31, permute_25);  arg53_1 = view_31 = permute_25 = None
        view_32 = torch.ops.aten.view.default(addmm_8, [1, 32, 32, 48]);  addmm_8 = None
        mul_34 = torch.ops.aten.mul.Tensor(arg54_1, view_32);  arg54_1 = view_32 = None
        permute_26 = torch.ops.aten.permute.default(mul_34, [0, 3, 1, 2]);  mul_34 = None
        add_26 = torch.ops.aten.add.Tensor(add_15, permute_26);  add_15 = permute_26 = None
        permute_27 = torch.ops.aten.permute.default(add_26, [0, 2, 3, 1]);  add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(permute_27, [3], correction = 0, keepdim = True)
        getitem_19 = var_mean_7[0]
        getitem_20 = var_mean_7[1];  var_mean_7 = None
        add_27 = torch.ops.aten.add.Tensor(getitem_19, 1e-06);  getitem_19 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        sub_8 = torch.ops.aten.sub.Tensor(permute_27, getitem_20);  permute_27 = getitem_20 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_7);  sub_8 = rsqrt_7 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg55_1);  mul_35 = arg55_1 = None
        add_28 = torch.ops.aten.add.Tensor(mul_36, arg56_1);  mul_36 = arg56_1 = None
        permute_28 = torch.ops.aten.permute.default(add_28, [0, 3, 1, 2]);  add_28 = None
        convolution_7 = torch.ops.aten.convolution.default(permute_28, arg57_1, arg58_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_28 = arg57_1 = arg58_1 = None
        convolution_8 = torch.ops.aten.convolution.default(convolution_7, arg59_1, arg60_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg59_1 = arg60_1 = None
        permute_29 = torch.ops.aten.permute.default(convolution_8, [0, 2, 3, 1]);  convolution_8 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(permute_29, [3], correction = 0, keepdim = True)
        getitem_21 = var_mean_8[0]
        getitem_22 = var_mean_8[1];  var_mean_8 = None
        add_29 = torch.ops.aten.add.Tensor(getitem_21, 1e-06);  getitem_21 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        sub_9 = torch.ops.aten.sub.Tensor(permute_29, getitem_22);  permute_29 = getitem_22 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_8);  sub_9 = rsqrt_8 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, arg61_1);  mul_37 = arg61_1 = None
        add_30 = torch.ops.aten.add.Tensor(mul_38, arg62_1);  mul_38 = arg62_1 = None
        view_33 = torch.ops.aten.view.default(add_30, [256, 88]);  add_30 = None
        permute_30 = torch.ops.aten.permute.default(arg63_1, [1, 0]);  arg63_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg64_1, view_33, permute_30);  arg64_1 = view_33 = permute_30 = None
        view_34 = torch.ops.aten.view.default(addmm_9, [1, 16, 16, 352]);  addmm_9 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_34, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(view_34, 0.7071067811865476);  view_34 = None
        erf_4 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_31 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_31);  mul_39 = add_31 = None
        view_35 = torch.ops.aten.view.default(mul_41, [256, 352]);  mul_41 = None
        permute_31 = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg66_1, view_35, permute_31);  arg66_1 = view_35 = permute_31 = None
        view_36 = torch.ops.aten.view.default(addmm_10, [1, 16, 16, 88]);  addmm_10 = None
        mul_42 = torch.ops.aten.mul.Tensor(arg67_1, view_36);  arg67_1 = view_36 = None
        permute_32 = torch.ops.aten.permute.default(mul_42, [0, 3, 1, 2]);  mul_42 = None
        add_32 = torch.ops.aten.add.Tensor(convolution_7, permute_32);  convolution_7 = permute_32 = None
        convolution_9 = torch.ops.aten.convolution.default(add_32, arg68_1, arg69_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg68_1 = arg69_1 = None
        permute_33 = torch.ops.aten.permute.default(convolution_9, [0, 2, 3, 1]);  convolution_9 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(permute_33, [3], correction = 0, keepdim = True)
        getitem_23 = var_mean_9[0]
        getitem_24 = var_mean_9[1];  var_mean_9 = None
        add_33 = torch.ops.aten.add.Tensor(getitem_23, 1e-06);  getitem_23 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        sub_10 = torch.ops.aten.sub.Tensor(permute_33, getitem_24);  permute_33 = getitem_24 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_9);  sub_10 = rsqrt_9 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, arg70_1);  mul_43 = arg70_1 = None
        add_34 = torch.ops.aten.add.Tensor(mul_44, arg71_1);  mul_44 = arg71_1 = None
        view_37 = torch.ops.aten.view.default(add_34, [256, 88]);  add_34 = None
        permute_34 = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg73_1, view_37, permute_34);  arg73_1 = view_37 = permute_34 = None
        view_38 = torch.ops.aten.view.default(addmm_11, [1, 16, 16, 352]);  addmm_11 = None
        mul_45 = torch.ops.aten.mul.Tensor(view_38, 0.5)
        mul_46 = torch.ops.aten.mul.Tensor(view_38, 0.7071067811865476);  view_38 = None
        erf_5 = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_35 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_45, add_35);  mul_45 = add_35 = None
        view_39 = torch.ops.aten.view.default(mul_47, [256, 352]);  mul_47 = None
        permute_35 = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg75_1, view_39, permute_35);  arg75_1 = view_39 = permute_35 = None
        view_40 = torch.ops.aten.view.default(addmm_12, [1, 16, 16, 88]);  addmm_12 = None
        mul_48 = torch.ops.aten.mul.Tensor(arg76_1, view_40);  arg76_1 = view_40 = None
        permute_36 = torch.ops.aten.permute.default(mul_48, [0, 3, 1, 2]);  mul_48 = None
        add_36 = torch.ops.aten.add.Tensor(add_32, permute_36);  add_32 = permute_36 = None
        convolution_10 = torch.ops.aten.convolution.default(add_36, arg77_1, arg78_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg77_1 = arg78_1 = None
        permute_37 = torch.ops.aten.permute.default(convolution_10, [0, 2, 3, 1]);  convolution_10 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_37, [3], correction = 0, keepdim = True)
        getitem_25 = var_mean_10[0]
        getitem_26 = var_mean_10[1];  var_mean_10 = None
        add_37 = torch.ops.aten.add.Tensor(getitem_25, 1e-06);  getitem_25 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        sub_11 = torch.ops.aten.sub.Tensor(permute_37, getitem_26);  permute_37 = getitem_26 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_10);  sub_11 = rsqrt_10 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg79_1);  mul_49 = arg79_1 = None
        add_38 = torch.ops.aten.add.Tensor(mul_50, arg80_1);  mul_50 = arg80_1 = None
        view_41 = torch.ops.aten.view.default(add_38, [256, 88]);  add_38 = None
        permute_38 = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg82_1, view_41, permute_38);  arg82_1 = view_41 = permute_38 = None
        view_42 = torch.ops.aten.view.default(addmm_13, [1, 16, 16, 352]);  addmm_13 = None
        mul_51 = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_52 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_6 = torch.ops.aten.erf.default(mul_52);  mul_52 = None
        add_39 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_51, add_39);  mul_51 = add_39 = None
        view_43 = torch.ops.aten.view.default(mul_53, [256, 352]);  mul_53 = None
        permute_39 = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg84_1, view_43, permute_39);  arg84_1 = view_43 = permute_39 = None
        view_44 = torch.ops.aten.view.default(addmm_14, [1, 16, 16, 88]);  addmm_14 = None
        mul_54 = torch.ops.aten.mul.Tensor(arg85_1, view_44);  arg85_1 = view_44 = None
        permute_40 = torch.ops.aten.permute.default(mul_54, [0, 3, 1, 2]);  mul_54 = None
        add_40 = torch.ops.aten.add.Tensor(add_36, permute_40);  add_36 = permute_40 = None
        convolution_11 = torch.ops.aten.convolution.default(add_40, arg86_1, arg87_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg86_1 = arg87_1 = None
        permute_41 = torch.ops.aten.permute.default(convolution_11, [0, 2, 3, 1]);  convolution_11 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(permute_41, [3], correction = 0, keepdim = True)
        getitem_27 = var_mean_11[0]
        getitem_28 = var_mean_11[1];  var_mean_11 = None
        add_41 = torch.ops.aten.add.Tensor(getitem_27, 1e-06);  getitem_27 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        sub_12 = torch.ops.aten.sub.Tensor(permute_41, getitem_28);  permute_41 = getitem_28 = None
        mul_55 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_11);  sub_12 = rsqrt_11 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_55, arg88_1);  mul_55 = arg88_1 = None
        add_42 = torch.ops.aten.add.Tensor(mul_56, arg89_1);  mul_56 = arg89_1 = None
        view_45 = torch.ops.aten.view.default(add_42, [256, 88]);  add_42 = None
        permute_42 = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg91_1, view_45, permute_42);  arg91_1 = view_45 = permute_42 = None
        view_46 = torch.ops.aten.view.default(addmm_15, [1, 16, 16, 352]);  addmm_15 = None
        mul_57 = torch.ops.aten.mul.Tensor(view_46, 0.5)
        mul_58 = torch.ops.aten.mul.Tensor(view_46, 0.7071067811865476);  view_46 = None
        erf_7 = torch.ops.aten.erf.default(mul_58);  mul_58 = None
        add_43 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_57, add_43);  mul_57 = add_43 = None
        view_47 = torch.ops.aten.view.default(mul_59, [256, 352]);  mul_59 = None
        permute_43 = torch.ops.aten.permute.default(arg92_1, [1, 0]);  arg92_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg93_1, view_47, permute_43);  arg93_1 = view_47 = permute_43 = None
        view_48 = torch.ops.aten.view.default(addmm_16, [1, 16, 16, 88]);  addmm_16 = None
        mul_60 = torch.ops.aten.mul.Tensor(arg94_1, view_48);  arg94_1 = view_48 = None
        permute_44 = torch.ops.aten.permute.default(mul_60, [0, 3, 1, 2]);  mul_60 = None
        add_44 = torch.ops.aten.add.Tensor(add_40, permute_44);  add_40 = permute_44 = None
        convolution_12 = torch.ops.aten.convolution.default(add_44, arg95_1, arg96_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg95_1 = arg96_1 = None
        permute_45 = torch.ops.aten.permute.default(convolution_12, [0, 2, 3, 1]);  convolution_12 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(permute_45, [3], correction = 0, keepdim = True)
        getitem_29 = var_mean_12[0]
        getitem_30 = var_mean_12[1];  var_mean_12 = None
        add_45 = torch.ops.aten.add.Tensor(getitem_29, 1e-06);  getitem_29 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        sub_13 = torch.ops.aten.sub.Tensor(permute_45, getitem_30);  permute_45 = getitem_30 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_12);  sub_13 = rsqrt_12 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, arg97_1);  mul_61 = arg97_1 = None
        add_46 = torch.ops.aten.add.Tensor(mul_62, arg98_1);  mul_62 = arg98_1 = None
        view_49 = torch.ops.aten.view.default(add_46, [256, 88]);  add_46 = None
        permute_46 = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg100_1, view_49, permute_46);  arg100_1 = view_49 = permute_46 = None
        view_50 = torch.ops.aten.view.default(addmm_17, [1, 16, 16, 352]);  addmm_17 = None
        mul_63 = torch.ops.aten.mul.Tensor(view_50, 0.5)
        mul_64 = torch.ops.aten.mul.Tensor(view_50, 0.7071067811865476);  view_50 = None
        erf_8 = torch.ops.aten.erf.default(mul_64);  mul_64 = None
        add_47 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_63, add_47);  mul_63 = add_47 = None
        view_51 = torch.ops.aten.view.default(mul_65, [256, 352]);  mul_65 = None
        permute_47 = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg102_1, view_51, permute_47);  arg102_1 = view_51 = permute_47 = None
        view_52 = torch.ops.aten.view.default(addmm_18, [1, 16, 16, 88]);  addmm_18 = None
        mul_66 = torch.ops.aten.mul.Tensor(arg103_1, view_52);  arg103_1 = view_52 = None
        permute_48 = torch.ops.aten.permute.default(mul_66, [0, 3, 1, 2]);  mul_66 = None
        add_48 = torch.ops.aten.add.Tensor(add_44, permute_48);  add_44 = permute_48 = None
        split_1 = torch.ops.aten.split.Tensor(add_48, 30, 1)
        getitem_31 = split_1[0]
        getitem_32 = split_1[1]
        getitem_33 = split_1[2];  split_1 = None
        convolution_13 = torch.ops.aten.convolution.default(getitem_31, arg104_1, arg105_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30);  getitem_31 = arg104_1 = arg105_1 = None
        add_49 = torch.ops.aten.add.Tensor(convolution_13, getitem_32);  getitem_32 = None
        convolution_14 = torch.ops.aten.convolution.default(add_49, arg106_1, arg107_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30);  add_49 = arg106_1 = arg107_1 = None
        cat_4 = torch.ops.aten.cat.default([convolution_13, convolution_14, getitem_33], 1);  convolution_13 = convolution_14 = getitem_33 = None
        view_53 = torch.ops.aten.view.default(cat_4, [1, 88, 256]);  cat_4 = None
        permute_49 = torch.ops.aten.permute.default(view_53, [0, 2, 1]);  view_53 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_49, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_13[0]
        getitem_35 = var_mean_13[1];  var_mean_13 = None
        add_50 = torch.ops.aten.add.Tensor(getitem_34, 1e-06);  getitem_34 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        sub_14 = torch.ops.aten.sub.Tensor(permute_49, getitem_35);  getitem_35 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_13);  sub_14 = rsqrt_13 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, arg109_1);  mul_67 = arg109_1 = None
        add_51 = torch.ops.aten.add.Tensor(mul_68, arg110_1);  mul_68 = arg110_1 = None
        view_54 = torch.ops.aten.view.default(add_51, [256, 88]);  add_51 = None
        permute_50 = torch.ops.aten.permute.default(arg111_1, [1, 0]);  arg111_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg112_1, view_54, permute_50);  arg112_1 = view_54 = permute_50 = None
        view_55 = torch.ops.aten.view.default(addmm_19, [1, 256, 264]);  addmm_19 = None
        view_56 = torch.ops.aten.view.default(view_55, [1, 256, 3, 4, -1]);  view_55 = None
        permute_51 = torch.ops.aten.permute.default(view_56, [2, 0, 3, 4, 1]);  view_56 = None
        unbind_1 = torch.ops.aten.unbind.int(permute_51);  permute_51 = None
        getitem_36 = unbind_1[0]
        getitem_37 = unbind_1[1]
        getitem_38 = unbind_1[2];  unbind_1 = None
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(getitem_36, 2.0)
        sum_4 = torch.ops.aten.sum.dim_IntList(pow_6, [3], True);  pow_6 = None
        pow_7 = torch.ops.aten.pow.Tensor_Scalar(sum_4, 0.5);  sum_4 = None
        clamp_min_2 = torch.ops.aten.clamp_min.default(pow_7, 1e-12);  pow_7 = None
        expand_6 = torch.ops.aten.expand.default(clamp_min_2, [1, 4, 22, 256]);  clamp_min_2 = None
        div_9 = torch.ops.aten.div.Tensor(getitem_36, expand_6);  getitem_36 = expand_6 = None
        pow_8 = torch.ops.aten.pow.Tensor_Scalar(getitem_37, 2.0)
        sum_5 = torch.ops.aten.sum.dim_IntList(pow_8, [3], True);  pow_8 = None
        pow_9 = torch.ops.aten.pow.Tensor_Scalar(sum_5, 0.5);  sum_5 = None
        clamp_min_3 = torch.ops.aten.clamp_min.default(pow_9, 1e-12);  pow_9 = None
        expand_7 = torch.ops.aten.expand.default(clamp_min_3, [1, 4, 22, 256]);  clamp_min_3 = None
        div_10 = torch.ops.aten.div.Tensor(getitem_37, expand_7);  getitem_37 = expand_7 = None
        permute_52 = torch.ops.aten.permute.default(div_10, [0, 1, 3, 2]);  div_10 = None
        expand_8 = torch.ops.aten.expand.default(div_9, [1, 4, 22, 256]);  div_9 = None
        view_57 = torch.ops.aten.view.default(expand_8, [4, 22, 256]);  expand_8 = None
        expand_9 = torch.ops.aten.expand.default(permute_52, [1, 4, 256, 22]);  permute_52 = None
        view_58 = torch.ops.aten.view.default(expand_9, [4, 256, 22]);  expand_9 = None
        bmm_2 = torch.ops.aten.bmm.default(view_57, view_58);  view_57 = view_58 = None
        view_59 = torch.ops.aten.view.default(bmm_2, [1, 4, 22, 22]);  bmm_2 = None
        mul_tensor_5 = torch.ops.aten.mul.Tensor(view_59, arg113_1)
        scalar_tensor_default_1 = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        ge_scalar_1 = torch.ops.aten.ge.Scalar(arg113_1, 0)
        neg_default_1 = torch.ops.aten.neg.default(scalar_tensor_default_1)
        where_self_2 = torch.ops.aten.where.self(ge_scalar_1, scalar_tensor_default_1, neg_default_1);  ge_scalar_1 = scalar_tensor_default_1 = neg_default_1 = None
        mul_tensor_6 = torch.ops.aten.mul.Tensor(view_59, where_self_2);  view_59 = None
        amax_default_2 = torch.ops.aten.amax.default(mul_tensor_6, [-1], True)
        sub_tensor_2 = torch.ops.aten.sub.Tensor(mul_tensor_6, amax_default_2);  mul_tensor_6 = amax_default_2 = None
        mul_tensor_7 = torch.ops.aten.mul.Tensor(where_self_2, arg113_1);  where_self_2 = arg113_1 = None
        mul_tensor_8 = torch.ops.aten.mul.Tensor(sub_tensor_2, mul_tensor_7);  sub_tensor_2 = mul_tensor_7 = None
        amax_default_3 = torch.ops.aten.amax.default(mul_tensor_5, [-1], True)
        sub_tensor_3 = torch.ops.aten.sub.Tensor(mul_tensor_5, amax_default_3);  amax_default_3 = None
        abs_default_1 = torch.ops.aten.abs.default(mul_tensor_5)
        ne_scalar_1 = torch.ops.aten.ne.Scalar(abs_default_1, inf);  abs_default_1 = None
        eq_tensor_1 = torch.ops.aten.eq.Tensor(mul_tensor_5, mul_tensor_5);  mul_tensor_5 = None
        mul_tensor_9 = torch.ops.aten.mul.Tensor(eq_tensor_1, ne_scalar_1);  eq_tensor_1 = ne_scalar_1 = None
        logical_not_default_2 = torch.ops.aten.logical_not.default(mul_tensor_9);  mul_tensor_9 = None
        any_dims_1 = torch.ops.aten.any.dims(logical_not_default_2, [-1], True);  logical_not_default_2 = None
        logical_not_default_3 = torch.ops.aten.logical_not.default(any_dims_1);  any_dims_1 = None
        where_self_3 = torch.ops.aten.where.self(logical_not_default_3, mul_tensor_8, sub_tensor_3);  logical_not_default_3 = mul_tensor_8 = sub_tensor_3 = None
        exp_1 = torch.ops.aten.exp.default(where_self_3);  where_self_3 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_11 = torch.ops.aten.div.Tensor(exp_1, sum_6);  exp_1 = sum_6 = None
        expand_10 = torch.ops.aten.expand.default(div_11, [1, 4, 22, 22]);  div_11 = None
        view_60 = torch.ops.aten.view.default(expand_10, [4, 22, 22]);  expand_10 = None
        expand_11 = torch.ops.aten.expand.default(getitem_38, [1, 4, 22, 256]);  getitem_38 = None
        view_61 = torch.ops.aten.view.default(expand_11, [4, 22, 256]);  expand_11 = None
        bmm_3 = torch.ops.aten.bmm.default(view_60, view_61);  view_60 = view_61 = None
        view_62 = torch.ops.aten.view.default(bmm_3, [1, 4, 22, 256]);  bmm_3 = None
        permute_53 = torch.ops.aten.permute.default(view_62, [0, 3, 1, 2]);  view_62 = None
        view_63 = torch.ops.aten.view.default(permute_53, [1, 256, 88]);  permute_53 = None
        view_64 = torch.ops.aten.view.default(view_63, [256, 88]);  view_63 = None
        permute_54 = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        mm_1 = torch.ops.aten.mm.default(view_64, permute_54);  view_64 = permute_54 = None
        add_52 = torch.ops.aten.add.Tensor(mm_1, arg115_1);  mm_1 = arg115_1 = None
        view_65 = torch.ops.aten.view.default(add_52, [1, 256, 88]);  add_52 = None
        mul_70 = torch.ops.aten.mul.Tensor(arg108_1, view_65);  arg108_1 = view_65 = None
        add_53 = torch.ops.aten.add.Tensor(permute_49, mul_70);  permute_49 = mul_70 = None
        view_66 = torch.ops.aten.view.default(add_53, [1, 16, 16, 88]);  add_53 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(view_66, [3], correction = 0, keepdim = True)
        getitem_39 = var_mean_14[0]
        getitem_40 = var_mean_14[1];  var_mean_14 = None
        add_54 = torch.ops.aten.add.Tensor(getitem_39, 1e-06);  getitem_39 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        sub_16 = torch.ops.aten.sub.Tensor(view_66, getitem_40);  view_66 = getitem_40 = None
        mul_71 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_14);  sub_16 = rsqrt_14 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, arg116_1);  mul_71 = arg116_1 = None
        add_55 = torch.ops.aten.add.Tensor(mul_72, arg117_1);  mul_72 = arg117_1 = None
        view_67 = torch.ops.aten.view.default(add_55, [256, 88]);  add_55 = None
        permute_55 = torch.ops.aten.permute.default(arg118_1, [1, 0]);  arg118_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg119_1, view_67, permute_55);  arg119_1 = view_67 = permute_55 = None
        view_68 = torch.ops.aten.view.default(addmm_20, [1, 16, 16, 352]);  addmm_20 = None
        mul_73 = torch.ops.aten.mul.Tensor(view_68, 0.5)
        mul_74 = torch.ops.aten.mul.Tensor(view_68, 0.7071067811865476);  view_68 = None
        erf_9 = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_56 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_73, add_56);  mul_73 = add_56 = None
        view_69 = torch.ops.aten.view.default(mul_75, [256, 352]);  mul_75 = None
        permute_56 = torch.ops.aten.permute.default(arg120_1, [1, 0]);  arg120_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg121_1, view_69, permute_56);  arg121_1 = view_69 = permute_56 = None
        view_70 = torch.ops.aten.view.default(addmm_21, [1, 16, 16, 88]);  addmm_21 = None
        mul_76 = torch.ops.aten.mul.Tensor(arg122_1, view_70);  arg122_1 = view_70 = None
        permute_57 = torch.ops.aten.permute.default(mul_76, [0, 3, 1, 2]);  mul_76 = None
        add_57 = torch.ops.aten.add.Tensor(add_48, permute_57);  add_48 = permute_57 = None
        permute_58 = torch.ops.aten.permute.default(add_57, [0, 2, 3, 1]);  add_57 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(permute_58, [3], correction = 0, keepdim = True)
        getitem_41 = var_mean_15[0]
        getitem_42 = var_mean_15[1];  var_mean_15 = None
        add_58 = torch.ops.aten.add.Tensor(getitem_41, 1e-06);  getitem_41 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        sub_17 = torch.ops.aten.sub.Tensor(permute_58, getitem_42);  permute_58 = getitem_42 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_15);  sub_17 = rsqrt_15 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg123_1);  mul_77 = arg123_1 = None
        add_59 = torch.ops.aten.add.Tensor(mul_78, arg124_1);  mul_78 = arg124_1 = None
        permute_59 = torch.ops.aten.permute.default(add_59, [0, 3, 1, 2]);  add_59 = None
        convolution_15 = torch.ops.aten.convolution.default(permute_59, arg125_1, arg126_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_59 = arg125_1 = arg126_1 = None
        convolution_16 = torch.ops.aten.convolution.default(convolution_15, arg127_1, arg128_1, [1, 1], [4, 4], [1, 1], False, [0, 0], 168);  arg127_1 = arg128_1 = None
        permute_60 = torch.ops.aten.permute.default(convolution_16, [0, 2, 3, 1]);  convolution_16 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(permute_60, [3], correction = 0, keepdim = True)
        getitem_43 = var_mean_16[0]
        getitem_44 = var_mean_16[1];  var_mean_16 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_43, 1e-06);  getitem_43 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_18 = torch.ops.aten.sub.Tensor(permute_60, getitem_44);  permute_60 = getitem_44 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_16);  sub_18 = rsqrt_16 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, arg129_1);  mul_79 = arg129_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_80, arg130_1);  mul_80 = arg130_1 = None
        view_71 = torch.ops.aten.view.default(add_61, [64, 168]);  add_61 = None
        permute_61 = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg132_1, view_71, permute_61);  arg132_1 = view_71 = permute_61 = None
        view_72 = torch.ops.aten.view.default(addmm_22, [1, 8, 8, 672]);  addmm_22 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_72, 0.5)
        mul_82 = torch.ops.aten.mul.Tensor(view_72, 0.7071067811865476);  view_72 = None
        erf_10 = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_62 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_81, add_62);  mul_81 = add_62 = None
        view_73 = torch.ops.aten.view.default(mul_83, [64, 672]);  mul_83 = None
        permute_62 = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg134_1, view_73, permute_62);  arg134_1 = view_73 = permute_62 = None
        view_74 = torch.ops.aten.view.default(addmm_23, [1, 8, 8, 168]);  addmm_23 = None
        mul_84 = torch.ops.aten.mul.Tensor(arg135_1, view_74);  arg135_1 = view_74 = None
        permute_63 = torch.ops.aten.permute.default(mul_84, [0, 3, 1, 2]);  mul_84 = None
        add_63 = torch.ops.aten.add.Tensor(convolution_15, permute_63);  convolution_15 = permute_63 = None
        split_2 = torch.ops.aten.split.Tensor(add_63, 42, 1)
        getitem_45 = split_2[0]
        getitem_46 = split_2[1]
        getitem_47 = split_2[2]
        getitem_48 = split_2[3];  split_2 = None
        convolution_17 = torch.ops.aten.convolution.default(getitem_45, arg136_1, arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  getitem_45 = arg136_1 = arg137_1 = None
        add_64 = torch.ops.aten.add.Tensor(convolution_17, getitem_46);  getitem_46 = None
        convolution_18 = torch.ops.aten.convolution.default(add_64, arg138_1, arg139_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  add_64 = arg138_1 = arg139_1 = None
        add_65 = torch.ops.aten.add.Tensor(convolution_18, getitem_47);  getitem_47 = None
        convolution_19 = torch.ops.aten.convolution.default(add_65, arg140_1, arg141_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  add_65 = arg140_1 = arg141_1 = None
        cat_5 = torch.ops.aten.cat.default([convolution_17, convolution_18, convolution_19, getitem_48], 1);  convolution_17 = convolution_18 = convolution_19 = getitem_48 = None
        view_75 = torch.ops.aten.view.default(cat_5, [1, 168, 64]);  cat_5 = None
        permute_64 = torch.ops.aten.permute.default(view_75, [0, 2, 1]);  view_75 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(permute_64, [2], correction = 0, keepdim = True)
        getitem_49 = var_mean_17[0]
        getitem_50 = var_mean_17[1];  var_mean_17 = None
        add_66 = torch.ops.aten.add.Tensor(getitem_49, 1e-06);  getitem_49 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        sub_19 = torch.ops.aten.sub.Tensor(permute_64, getitem_50);  getitem_50 = None
        mul_85 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_17);  sub_19 = rsqrt_17 = None
        mul_86 = torch.ops.aten.mul.Tensor(mul_85, arg143_1);  mul_85 = arg143_1 = None
        add_67 = torch.ops.aten.add.Tensor(mul_86, arg144_1);  mul_86 = arg144_1 = None
        view_76 = torch.ops.aten.view.default(add_67, [64, 168]);  add_67 = None
        permute_65 = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg146_1, view_76, permute_65);  arg146_1 = view_76 = permute_65 = None
        view_77 = torch.ops.aten.view.default(addmm_24, [1, 64, 504]);  addmm_24 = None
        view_78 = torch.ops.aten.view.default(view_77, [1, 64, 3, 4, -1]);  view_77 = None
        permute_66 = torch.ops.aten.permute.default(view_78, [2, 0, 3, 4, 1]);  view_78 = None
        unbind_2 = torch.ops.aten.unbind.int(permute_66);  permute_66 = None
        getitem_51 = unbind_2[0]
        getitem_52 = unbind_2[1]
        getitem_53 = unbind_2[2];  unbind_2 = None
        pow_10 = torch.ops.aten.pow.Tensor_Scalar(getitem_51, 2.0)
        sum_7 = torch.ops.aten.sum.dim_IntList(pow_10, [3], True);  pow_10 = None
        pow_11 = torch.ops.aten.pow.Tensor_Scalar(sum_7, 0.5);  sum_7 = None
        clamp_min_4 = torch.ops.aten.clamp_min.default(pow_11, 1e-12);  pow_11 = None
        expand_12 = torch.ops.aten.expand.default(clamp_min_4, [1, 4, 42, 64]);  clamp_min_4 = None
        div_12 = torch.ops.aten.div.Tensor(getitem_51, expand_12);  getitem_51 = expand_12 = None
        pow_12 = torch.ops.aten.pow.Tensor_Scalar(getitem_52, 2.0)
        sum_8 = torch.ops.aten.sum.dim_IntList(pow_12, [3], True);  pow_12 = None
        pow_13 = torch.ops.aten.pow.Tensor_Scalar(sum_8, 0.5);  sum_8 = None
        clamp_min_5 = torch.ops.aten.clamp_min.default(pow_13, 1e-12);  pow_13 = None
        expand_13 = torch.ops.aten.expand.default(clamp_min_5, [1, 4, 42, 64]);  clamp_min_5 = None
        div_13 = torch.ops.aten.div.Tensor(getitem_52, expand_13);  getitem_52 = expand_13 = None
        permute_67 = torch.ops.aten.permute.default(div_13, [0, 1, 3, 2]);  div_13 = None
        expand_14 = torch.ops.aten.expand.default(div_12, [1, 4, 42, 64]);  div_12 = None
        view_79 = torch.ops.aten.view.default(expand_14, [4, 42, 64]);  expand_14 = None
        expand_15 = torch.ops.aten.expand.default(permute_67, [1, 4, 64, 42]);  permute_67 = None
        view_80 = torch.ops.aten.view.default(expand_15, [4, 64, 42]);  expand_15 = None
        bmm_4 = torch.ops.aten.bmm.default(view_79, view_80);  view_79 = view_80 = None
        view_81 = torch.ops.aten.view.default(bmm_4, [1, 4, 42, 42]);  bmm_4 = None
        mul_tensor = torch.ops.aten.mul.Tensor(view_81, arg147_1)
        scalar_tensor_default = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        ge_scalar = torch.ops.aten.ge.Scalar(arg147_1, 0)
        neg_default = torch.ops.aten.neg.default(scalar_tensor_default)
        where_self = torch.ops.aten.where.self(ge_scalar, scalar_tensor_default, neg_default);  ge_scalar = scalar_tensor_default = neg_default = None
        mul_tensor_1 = torch.ops.aten.mul.Tensor(view_81, where_self);  view_81 = None
        amax_default = torch.ops.aten.amax.default(mul_tensor_1, [-1], True)
        sub_tensor = torch.ops.aten.sub.Tensor(mul_tensor_1, amax_default);  mul_tensor_1 = amax_default = None
        mul_tensor_2 = torch.ops.aten.mul.Tensor(where_self, arg147_1);  where_self = arg147_1 = None
        mul_tensor_3 = torch.ops.aten.mul.Tensor(sub_tensor, mul_tensor_2);  sub_tensor = mul_tensor_2 = None
        amax_default_1 = torch.ops.aten.amax.default(mul_tensor, [-1], True)
        sub_tensor_1 = torch.ops.aten.sub.Tensor(mul_tensor, amax_default_1);  amax_default_1 = None
        abs_default = torch.ops.aten.abs.default(mul_tensor)
        ne_scalar = torch.ops.aten.ne.Scalar(abs_default, inf);  abs_default = None
        eq_tensor = torch.ops.aten.eq.Tensor(mul_tensor, mul_tensor);  mul_tensor = None
        mul_tensor_4 = torch.ops.aten.mul.Tensor(eq_tensor, ne_scalar);  eq_tensor = ne_scalar = None
        logical_not_default = torch.ops.aten.logical_not.default(mul_tensor_4);  mul_tensor_4 = None
        any_dims = torch.ops.aten.any.dims(logical_not_default, [-1], True);  logical_not_default = None
        logical_not_default_1 = torch.ops.aten.logical_not.default(any_dims);  any_dims = None
        where_self_1 = torch.ops.aten.where.self(logical_not_default_1, mul_tensor_3, sub_tensor_1);  logical_not_default_1 = mul_tensor_3 = sub_tensor_1 = None
        exp_2 = torch.ops.aten.exp.default(where_self_1);  where_self_1 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_2, [-1], True)
        div_14 = torch.ops.aten.div.Tensor(exp_2, sum_9);  exp_2 = sum_9 = None
        expand_16 = torch.ops.aten.expand.default(div_14, [1, 4, 42, 42]);  div_14 = None
        view_82 = torch.ops.aten.view.default(expand_16, [4, 42, 42]);  expand_16 = None
        expand_17 = torch.ops.aten.expand.default(getitem_53, [1, 4, 42, 64]);  getitem_53 = None
        view_83 = torch.ops.aten.view.default(expand_17, [4, 42, 64]);  expand_17 = None
        bmm_5 = torch.ops.aten.bmm.default(view_82, view_83);  view_82 = view_83 = None
        view_84 = torch.ops.aten.view.default(bmm_5, [1, 4, 42, 64]);  bmm_5 = None
        permute_68 = torch.ops.aten.permute.default(view_84, [0, 3, 1, 2]);  view_84 = None
        view_85 = torch.ops.aten.view.default(permute_68, [1, 64, 168]);  permute_68 = None
        view_86 = torch.ops.aten.view.default(view_85, [64, 168]);  view_85 = None
        permute_69 = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        mm_2 = torch.ops.aten.mm.default(view_86, permute_69);  view_86 = permute_69 = None
        add_68 = torch.ops.aten.add.Tensor(mm_2, arg149_1);  mm_2 = arg149_1 = None
        view_87 = torch.ops.aten.view.default(add_68, [1, 64, 168]);  add_68 = None
        mul_88 = torch.ops.aten.mul.Tensor(arg142_1, view_87);  arg142_1 = view_87 = None
        add_69 = torch.ops.aten.add.Tensor(permute_64, mul_88);  permute_64 = mul_88 = None
        view_88 = torch.ops.aten.view.default(add_69, [1, 8, 8, 168]);  add_69 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(view_88, [3], correction = 0, keepdim = True)
        getitem_54 = var_mean_18[0]
        getitem_55 = var_mean_18[1];  var_mean_18 = None
        add_70 = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        sub_21 = torch.ops.aten.sub.Tensor(view_88, getitem_55);  view_88 = getitem_55 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_18);  sub_21 = rsqrt_18 = None
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, arg150_1);  mul_89 = arg150_1 = None
        add_71 = torch.ops.aten.add.Tensor(mul_90, arg151_1);  mul_90 = arg151_1 = None
        view_89 = torch.ops.aten.view.default(add_71, [64, 168]);  add_71 = None
        permute_70 = torch.ops.aten.permute.default(arg152_1, [1, 0]);  arg152_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg153_1, view_89, permute_70);  arg153_1 = view_89 = permute_70 = None
        view_90 = torch.ops.aten.view.default(addmm_25, [1, 8, 8, 672]);  addmm_25 = None
        mul_91 = torch.ops.aten.mul.Tensor(view_90, 0.5)
        mul_92 = torch.ops.aten.mul.Tensor(view_90, 0.7071067811865476);  view_90 = None
        erf_11 = torch.ops.aten.erf.default(mul_92);  mul_92 = None
        add_72 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_91, add_72);  mul_91 = add_72 = None
        view_91 = torch.ops.aten.view.default(mul_93, [64, 672]);  mul_93 = None
        permute_71 = torch.ops.aten.permute.default(arg154_1, [1, 0]);  arg154_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg155_1, view_91, permute_71);  arg155_1 = view_91 = permute_71 = None
        view_92 = torch.ops.aten.view.default(addmm_26, [1, 8, 8, 168]);  addmm_26 = None
        mul_94 = torch.ops.aten.mul.Tensor(arg156_1, view_92);  arg156_1 = view_92 = None
        permute_72 = torch.ops.aten.permute.default(mul_94, [0, 3, 1, 2]);  mul_94 = None
        add_73 = torch.ops.aten.add.Tensor(add_63, permute_72);  add_63 = permute_72 = None
        mean = torch.ops.aten.mean.dim(add_73, [-1, -2], True);  add_73 = None
        as_strided = torch.ops.aten.as_strided.default(mean, [1, 168, 1, 1], [168, 1, 168, 168]);  mean = None
        permute_73 = torch.ops.aten.permute.default(as_strided, [0, 2, 3, 1]);  as_strided = None
        var_mean_19 = torch.ops.aten.var_mean.correction(permute_73, [3], correction = 0, keepdim = True)
        getitem_56 = var_mean_19[0]
        getitem_57 = var_mean_19[1];  var_mean_19 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_56, 1e-06);  getitem_56 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_22 = torch.ops.aten.sub.Tensor(permute_73, getitem_57);  permute_73 = getitem_57 = None
        mul_95 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_19);  sub_22 = rsqrt_19 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_95, arg157_1);  mul_95 = arg157_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_96, arg158_1);  mul_96 = arg158_1 = None
        permute_74 = torch.ops.aten.permute.default(add_75, [0, 3, 1, 2]);  add_75 = None
        view_93 = torch.ops.aten.view.default(permute_74, [1, 168]);  permute_74 = None
        permute_75 = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg160_1, view_93, permute_75);  arg160_1 = view_93 = permute_75 = None
        return (addmm_27,)

def load_args(reader):
    buf0 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf0, (24, 3, 4, 4), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf1, (24,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf2, (1, 3, 256, 256), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf3, (24,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf4, (24,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 864, device=device(type='cuda', index=0))
    reader.tensor(buf5, (24, 1, 3, 3), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf6, (24,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf7, (24,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf8, (24,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf9, (96, 24), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf10, (96,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf11, (24, 96), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf12, (24,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf13, (24,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 864, device=device(type='cuda', index=0))
    reader.tensor(buf14, (24, 1, 3, 3), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf15, (24,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf16, (24,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf17, (24,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf18, (96, 24), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf19, (96,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf20, (24, 96), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf21, (24,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf22, (24,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf23, (24,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf24, (24,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf25, (48, 24, 2, 2), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf26, (48,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 4800, device=device(type='cuda', index=0))
    reader.tensor(buf27, (48, 1, 5, 5), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf28, (48,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf29, (48,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf30, (48,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf31, (192, 48), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf32, (192,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf33, (48, 192), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf34, (48,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf35, (48,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 864, device=device(type='cuda', index=0))
    reader.tensor(buf36, (24, 1, 3, 3), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf37, (24,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf38, (48, 64, 1, 1), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf39, (48,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf40, (48,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf41, (48,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf42, (48,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 27648, device=device(type='cuda', index=0))
    reader.tensor(buf43, (144, 48), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf44, (144,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf45, (4, 1, 1), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf46, (48, 48), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf47, (48,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf48, (48,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf49, (48,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf50, (192, 48), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf51, (192,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf52, (48, 192), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf53, (48,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf54, (48,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf55, (48,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf56, (48,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 67584, device=device(type='cuda', index=0))
    reader.tensor(buf57, (88, 48, 2, 2), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf58, (88,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 17248, device=device(type='cuda', index=0))
    reader.tensor(buf59, (88, 1, 7, 7), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf60, (88,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf61, (88,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf62, (88,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf63, (352, 88), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf64, (352,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf65, (88, 352), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf66, (88,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf67, (88,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 17248, device=device(type='cuda', index=0))
    reader.tensor(buf68, (88, 1, 7, 7), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf69, (88,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf70, (88,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf71, (88,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf72, (352, 88), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf73, (352,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf74, (88, 352), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf75, (88,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf76, (88,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 17248, device=device(type='cuda', index=0))
    reader.tensor(buf77, (88, 1, 7, 7), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf78, (88,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf79, (88,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf80, (88,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf81, (352, 88), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf82, (352,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf83, (88, 352), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf84, (88,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf85, (88,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 17248, device=device(type='cuda', index=0))
    reader.tensor(buf86, (88, 1, 7, 7), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf87, (88,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf88, (88,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf89, (88,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf90, (352, 88), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf91, (352,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf92, (88, 352), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf93, (88,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf94, (88,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 17248, device=device(type='cuda', index=0))
    reader.tensor(buf95, (88, 1, 7, 7), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf96, (88,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf97, (88,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf98, (88,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf99, (352, 88), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf100, (352,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf101, (88, 352), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf102, (88,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf103, (88,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 1080, device=device(type='cuda', index=0))
    reader.tensor(buf104, (30, 1, 3, 3), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 120, device=device(type='cuda', index=0))
    reader.tensor(buf105, (30,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1080, device=device(type='cuda', index=0))
    reader.tensor(buf106, (30, 1, 3, 3), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 120, device=device(type='cuda', index=0))
    reader.tensor(buf107, (30,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf108, (88,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf109, (88,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf110, (88,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 92928, device=device(type='cuda', index=0))
    reader.tensor(buf111, (264, 88), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 1056, device=device(type='cuda', index=0))
    reader.tensor(buf112, (264,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf113, (4, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 30976, device=device(type='cuda', index=0))
    reader.tensor(buf114, (88, 88), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf115, (88,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf116, (88,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf117, (88,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf118, (352, 88), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1408, device=device(type='cuda', index=0))
    reader.tensor(buf119, (352,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 123904, device=device(type='cuda', index=0))
    reader.tensor(buf120, (88, 352), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf121, (88,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf122, (88,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf123, (88,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf124, (88,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 236544, device=device(type='cuda', index=0))
    reader.tensor(buf125, (168, 88, 2, 2), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf126, (168,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 54432, device=device(type='cuda', index=0))
    reader.tensor(buf127, (168, 1, 9, 9), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf128, (168,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf129, (168,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf130, (168,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf131, (672, 168), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf132, (672,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf133, (168, 672), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf134, (168,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf135, (168,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 1512, device=device(type='cuda', index=0))
    reader.tensor(buf136, (42, 1, 3, 3), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 168, device=device(type='cuda', index=0))
    reader.tensor(buf137, (42,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 1512, device=device(type='cuda', index=0))
    reader.tensor(buf138, (42, 1, 3, 3), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 168, device=device(type='cuda', index=0))
    reader.tensor(buf139, (42,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1512, device=device(type='cuda', index=0))
    reader.tensor(buf140, (42, 1, 3, 3), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 168, device=device(type='cuda', index=0))
    reader.tensor(buf141, (42,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf142, (168,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf143, (168,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf144, (168,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 338688, device=device(type='cuda', index=0))
    reader.tensor(buf145, (504, 168), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 2016, device=device(type='cuda', index=0))
    reader.tensor(buf146, (504,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf147, (4, 1, 1), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 112896, device=device(type='cuda', index=0))
    reader.tensor(buf148, (168, 168), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf149, (168,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf150, (168,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf151, (168,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf152, (672, 168), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf153, (672,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf154, (168, 672), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf155, (168,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf156, (168,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf157, (168,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf158, (168,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 672000, device=device(type='cuda', index=0))
    reader.tensor(buf159, (1000, 168), is_leaf=True)  # arg159_1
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
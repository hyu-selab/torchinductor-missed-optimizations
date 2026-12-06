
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/tv15'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1):
        select = torch.ops.aten.select.int(arg0_1, 1, 0)
        unsqueeze = torch.ops.aten.unsqueeze.default(select, 1);  select = None
        mul = torch.ops.aten.mul.Tensor(unsqueeze, 0.458);  unsqueeze = None
        add = torch.ops.aten.add.Tensor(mul, -0.030000000000000027);  mul = None
        select_1 = torch.ops.aten.select.int(arg0_1, 1, 1)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(select_1, 1);  select_1 = None
        mul_1 = torch.ops.aten.mul.Tensor(unsqueeze_1, 0.448);  unsqueeze_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, -0.08799999999999997);  mul_1 = None
        select_2 = torch.ops.aten.select.int(arg0_1, 1, 2);  arg0_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(select_2, 1);  select_2 = None
        mul_2 = torch.ops.aten.mul.Tensor(unsqueeze_2, 0.45);  unsqueeze_2 = None
        add_2 = torch.ops.aten.add.Tensor(mul_2, -0.18799999999999994);  mul_2 = None
        cat = torch.ops.aten.cat.default([add, add_1, add_2], 1);  add = add_1 = add_2 = None
        convolution = torch.ops.aten.convolution.default(cat, arg1_1, None, [2, 2], [3, 3], [1, 1], False, [0, 0], 1);  cat = arg1_1 = None
        add_3 = torch.ops.aten.add.Tensor(arg3_1, 0.001);  arg3_1 = None
        rsqrt = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, -1);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(unsqueeze_5, -1);  unsqueeze_5 = None
        sub = torch.ops.aten.sub.Tensor(convolution, unsqueeze_4);  convolution = unsqueeze_4 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub, unsqueeze_6);  sub = unsqueeze_6 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_7, -1);  unsqueeze_7 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_8);  mul_3 = unsqueeze_8 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze_9, -1);  unsqueeze_9 = None
        add_4 = torch.ops.aten.add.Tensor(mul_4, unsqueeze_10);  mul_4 = unsqueeze_10 = None
        relu = torch.ops.aten.relu.default(add_4);  add_4 = None
        _low_memory_max_pool_with_offsets = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu = None
        getitem = _low_memory_max_pool_with_offsets[0];  _low_memory_max_pool_with_offsets = None
        convolution_1 = torch.ops.aten.convolution.default(getitem, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem = arg6_1 = None
        add_5 = torch.ops.aten.add.Tensor(arg8_1, 0.001);  arg8_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(unsqueeze_11, -1);  unsqueeze_11 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(unsqueeze_13, -1);  unsqueeze_13 = None
        sub_1 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_12);  convolution_1 = unsqueeze_12 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_14);  sub_1 = unsqueeze_14 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(unsqueeze_15, -1);  unsqueeze_15 = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_16);  mul_5 = unsqueeze_16 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(unsqueeze_17, -1);  unsqueeze_17 = None
        add_6 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_18);  mul_6 = unsqueeze_18 = None
        relu_1 = torch.ops.aten.relu.default(add_6);  add_6 = None
        convolution_2 = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_1 = arg11_1 = None
        add_7 = torch.ops.aten.add.Tensor(arg13_1, 0.001);  arg13_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(unsqueeze_19, -1);  unsqueeze_19 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(unsqueeze_21, -1);  unsqueeze_21 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_20);  convolution_2 = unsqueeze_20 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_22);  sub_2 = unsqueeze_22 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(unsqueeze_23, -1);  unsqueeze_23 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_24);  mul_7 = unsqueeze_24 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(unsqueeze_25, -1);  unsqueeze_25 = None
        add_8 = torch.ops.aten.add.Tensor(mul_8, unsqueeze_26);  mul_8 = unsqueeze_26 = None
        relu_2 = torch.ops.aten.relu.default(add_8);  add_8 = None
        _low_memory_max_pool_with_offsets_1 = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu_2, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu_2 = None
        getitem_2 = _low_memory_max_pool_with_offsets_1[0];  _low_memory_max_pool_with_offsets_1 = None
        convolution_3 = torch.ops.aten.convolution.default(getitem_2, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg16_1 = None
        add_9 = torch.ops.aten.add.Tensor(arg18_1, 0.001);  arg18_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(unsqueeze_27, -1);  unsqueeze_27 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(unsqueeze_29, -1);  unsqueeze_29 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_28);  convolution_3 = unsqueeze_28 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_30);  sub_3 = unsqueeze_30 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(unsqueeze_31, -1);  unsqueeze_31 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_32);  mul_9 = unsqueeze_32 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(unsqueeze_33, -1);  unsqueeze_33 = None
        add_10 = torch.ops.aten.add.Tensor(mul_10, unsqueeze_34);  mul_10 = unsqueeze_34 = None
        relu_3 = torch.ops.aten.relu.default(add_10);  add_10 = None
        convolution_4 = torch.ops.aten.convolution.default(getitem_2, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg21_1 = None
        add_11 = torch.ops.aten.add.Tensor(arg23_1, 0.001);  arg23_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(unsqueeze_35, -1);  unsqueeze_35 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(unsqueeze_37, -1);  unsqueeze_37 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_36);  convolution_4 = unsqueeze_36 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_38);  sub_4 = unsqueeze_38 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(unsqueeze_39, -1);  unsqueeze_39 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_40);  mul_11 = unsqueeze_40 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(unsqueeze_41, -1);  unsqueeze_41 = None
        add_12 = torch.ops.aten.add.Tensor(mul_12, unsqueeze_42);  mul_12 = unsqueeze_42 = None
        relu_4 = torch.ops.aten.relu.default(add_12);  add_12 = None
        convolution_5 = torch.ops.aten.convolution.default(relu_4, arg26_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_4 = arg26_1 = None
        add_13 = torch.ops.aten.add.Tensor(arg28_1, 0.001);  arg28_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(unsqueeze_43, -1);  unsqueeze_43 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(unsqueeze_45, -1);  unsqueeze_45 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_44);  convolution_5 = unsqueeze_44 = None
        mul_13 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_46);  sub_5 = unsqueeze_46 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(unsqueeze_47, -1);  unsqueeze_47 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_13, unsqueeze_48);  mul_13 = unsqueeze_48 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(unsqueeze_49, -1);  unsqueeze_49 = None
        add_14 = torch.ops.aten.add.Tensor(mul_14, unsqueeze_50);  mul_14 = unsqueeze_50 = None
        relu_5 = torch.ops.aten.relu.default(add_14);  add_14 = None
        convolution_6 = torch.ops.aten.convolution.default(getitem_2, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg31_1 = None
        add_15 = torch.ops.aten.add.Tensor(arg33_1, 0.001);  arg33_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(unsqueeze_51, -1);  unsqueeze_51 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(unsqueeze_53, -1);  unsqueeze_53 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_52);  convolution_6 = unsqueeze_52 = None
        mul_15 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_54);  sub_6 = unsqueeze_54 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(unsqueeze_55, -1);  unsqueeze_55 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_56);  mul_15 = unsqueeze_56 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(unsqueeze_57, -1);  unsqueeze_57 = None
        add_16 = torch.ops.aten.add.Tensor(mul_16, unsqueeze_58);  mul_16 = unsqueeze_58 = None
        relu_6 = torch.ops.aten.relu.default(add_16);  add_16 = None
        convolution_7 = torch.ops.aten.convolution.default(relu_6, arg36_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_6 = arg36_1 = None
        add_17 = torch.ops.aten.add.Tensor(arg38_1, 0.001);  arg38_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(unsqueeze_59, -1);  unsqueeze_59 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(unsqueeze_61, -1);  unsqueeze_61 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_60);  convolution_7 = unsqueeze_60 = None
        mul_17 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_62);  sub_7 = unsqueeze_62 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(unsqueeze_63, -1);  unsqueeze_63 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_64);  mul_17 = unsqueeze_64 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(unsqueeze_65, -1);  unsqueeze_65 = None
        add_18 = torch.ops.aten.add.Tensor(mul_18, unsqueeze_66);  mul_18 = unsqueeze_66 = None
        relu_7 = torch.ops.aten.relu.default(add_18);  add_18 = None
        _low_memory_max_pool_with_offsets_2 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_2, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_2 = None
        getitem_4 = _low_memory_max_pool_with_offsets_2[0];  _low_memory_max_pool_with_offsets_2 = None
        convolution_8 = torch.ops.aten.convolution.default(getitem_4, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_4 = arg41_1 = None
        add_19 = torch.ops.aten.add.Tensor(arg43_1, 0.001);  arg43_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(unsqueeze_67, -1);  unsqueeze_67 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(unsqueeze_69, -1);  unsqueeze_69 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_68);  convolution_8 = unsqueeze_68 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_70);  sub_8 = unsqueeze_70 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(unsqueeze_71, -1);  unsqueeze_71 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, unsqueeze_72);  mul_19 = unsqueeze_72 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(unsqueeze_73, -1);  unsqueeze_73 = None
        add_20 = torch.ops.aten.add.Tensor(mul_20, unsqueeze_74);  mul_20 = unsqueeze_74 = None
        relu_8 = torch.ops.aten.relu.default(add_20);  add_20 = None
        cat_1 = torch.ops.aten.cat.default([relu_3, relu_5, relu_7, relu_8], 1);  relu_3 = relu_5 = relu_7 = relu_8 = None
        convolution_9 = torch.ops.aten.convolution.default(cat_1, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg46_1 = None
        add_21 = torch.ops.aten.add.Tensor(arg48_1, 0.001);  arg48_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(unsqueeze_75, -1);  unsqueeze_75 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(unsqueeze_77, -1);  unsqueeze_77 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_76);  convolution_9 = unsqueeze_76 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_78);  sub_9 = unsqueeze_78 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(unsqueeze_79, -1);  unsqueeze_79 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, unsqueeze_80);  mul_21 = unsqueeze_80 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(unsqueeze_81, -1);  unsqueeze_81 = None
        add_22 = torch.ops.aten.add.Tensor(mul_22, unsqueeze_82);  mul_22 = unsqueeze_82 = None
        relu_9 = torch.ops.aten.relu.default(add_22);  add_22 = None
        convolution_10 = torch.ops.aten.convolution.default(cat_1, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg51_1 = None
        add_23 = torch.ops.aten.add.Tensor(arg53_1, 0.001);  arg53_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(unsqueeze_83, -1);  unsqueeze_83 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(unsqueeze_85, -1);  unsqueeze_85 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_84);  convolution_10 = unsqueeze_84 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_86);  sub_10 = unsqueeze_86 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(unsqueeze_87, -1);  unsqueeze_87 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, unsqueeze_88);  mul_23 = unsqueeze_88 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(unsqueeze_89, -1);  unsqueeze_89 = None
        add_24 = torch.ops.aten.add.Tensor(mul_24, unsqueeze_90);  mul_24 = unsqueeze_90 = None
        relu_10 = torch.ops.aten.relu.default(add_24);  add_24 = None
        convolution_11 = torch.ops.aten.convolution.default(relu_10, arg56_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_10 = arg56_1 = None
        add_25 = torch.ops.aten.add.Tensor(arg58_1, 0.001);  arg58_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(unsqueeze_91, -1);  unsqueeze_91 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(unsqueeze_93, -1);  unsqueeze_93 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_92);  convolution_11 = unsqueeze_92 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_94);  sub_11 = unsqueeze_94 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(unsqueeze_95, -1);  unsqueeze_95 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_96);  mul_25 = unsqueeze_96 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(unsqueeze_97, -1);  unsqueeze_97 = None
        add_26 = torch.ops.aten.add.Tensor(mul_26, unsqueeze_98);  mul_26 = unsqueeze_98 = None
        relu_11 = torch.ops.aten.relu.default(add_26);  add_26 = None
        convolution_12 = torch.ops.aten.convolution.default(cat_1, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg61_1 = None
        add_27 = torch.ops.aten.add.Tensor(arg63_1, 0.001);  arg63_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(unsqueeze_99, -1);  unsqueeze_99 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(unsqueeze_101, -1);  unsqueeze_101 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_100);  convolution_12 = unsqueeze_100 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_102);  sub_12 = unsqueeze_102 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(unsqueeze_103, -1);  unsqueeze_103 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_104);  mul_27 = unsqueeze_104 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(unsqueeze_105, -1);  unsqueeze_105 = None
        add_28 = torch.ops.aten.add.Tensor(mul_28, unsqueeze_106);  mul_28 = unsqueeze_106 = None
        relu_12 = torch.ops.aten.relu.default(add_28);  add_28 = None
        convolution_13 = torch.ops.aten.convolution.default(relu_12, arg66_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_12 = arg66_1 = None
        add_29 = torch.ops.aten.add.Tensor(arg68_1, 0.001);  arg68_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(unsqueeze_107, -1);  unsqueeze_107 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(unsqueeze_109, -1);  unsqueeze_109 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_108);  convolution_13 = unsqueeze_108 = None
        mul_29 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_110);  sub_13 = unsqueeze_110 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(unsqueeze_111, -1);  unsqueeze_111 = None
        mul_30 = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_112);  mul_29 = unsqueeze_112 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(unsqueeze_113, -1);  unsqueeze_113 = None
        add_30 = torch.ops.aten.add.Tensor(mul_30, unsqueeze_114);  mul_30 = unsqueeze_114 = None
        relu_13 = torch.ops.aten.relu.default(add_30);  add_30 = None
        _low_memory_max_pool_with_offsets_3 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_1, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_1 = None
        getitem_6 = _low_memory_max_pool_with_offsets_3[0];  _low_memory_max_pool_with_offsets_3 = None
        convolution_14 = torch.ops.aten.convolution.default(getitem_6, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_6 = arg71_1 = None
        add_31 = torch.ops.aten.add.Tensor(arg73_1, 0.001);  arg73_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(unsqueeze_115, -1);  unsqueeze_115 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(unsqueeze_117, -1);  unsqueeze_117 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_116);  convolution_14 = unsqueeze_116 = None
        mul_31 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_118);  sub_14 = unsqueeze_118 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(unsqueeze_119, -1);  unsqueeze_119 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_120);  mul_31 = unsqueeze_120 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(unsqueeze_121, -1);  unsqueeze_121 = None
        add_32 = torch.ops.aten.add.Tensor(mul_32, unsqueeze_122);  mul_32 = unsqueeze_122 = None
        relu_14 = torch.ops.aten.relu.default(add_32);  add_32 = None
        cat_2 = torch.ops.aten.cat.default([relu_9, relu_11, relu_13, relu_14], 1);  relu_9 = relu_11 = relu_13 = relu_14 = None
        _low_memory_max_pool_with_offsets_4 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_2, [3, 3], [2, 2], [0, 0], [1, 1], True);  cat_2 = None
        getitem_8 = _low_memory_max_pool_with_offsets_4[0];  _low_memory_max_pool_with_offsets_4 = None
        convolution_15 = torch.ops.aten.convolution.default(getitem_8, arg76_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg76_1 = None
        add_33 = torch.ops.aten.add.Tensor(arg78_1, 0.001);  arg78_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(unsqueeze_123, -1);  unsqueeze_123 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(unsqueeze_125, -1);  unsqueeze_125 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_124);  convolution_15 = unsqueeze_124 = None
        mul_33 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_126);  sub_15 = unsqueeze_126 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(unsqueeze_127, -1);  unsqueeze_127 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_128);  mul_33 = unsqueeze_128 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(unsqueeze_129, -1);  unsqueeze_129 = None
        add_34 = torch.ops.aten.add.Tensor(mul_34, unsqueeze_130);  mul_34 = unsqueeze_130 = None
        relu_15 = torch.ops.aten.relu.default(add_34);  add_34 = None
        convolution_16 = torch.ops.aten.convolution.default(getitem_8, arg81_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg81_1 = None
        add_35 = torch.ops.aten.add.Tensor(arg83_1, 0.001);  arg83_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(unsqueeze_131, -1);  unsqueeze_131 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(unsqueeze_133, -1);  unsqueeze_133 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_132);  convolution_16 = unsqueeze_132 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_134);  sub_16 = unsqueeze_134 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(unsqueeze_135, -1);  unsqueeze_135 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, unsqueeze_136);  mul_35 = unsqueeze_136 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(unsqueeze_137, -1);  unsqueeze_137 = None
        add_36 = torch.ops.aten.add.Tensor(mul_36, unsqueeze_138);  mul_36 = unsqueeze_138 = None
        relu_16 = torch.ops.aten.relu.default(add_36);  add_36 = None
        convolution_17 = torch.ops.aten.convolution.default(relu_16, arg86_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_16 = arg86_1 = None
        add_37 = torch.ops.aten.add.Tensor(arg88_1, 0.001);  arg88_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(unsqueeze_139, -1);  unsqueeze_139 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(unsqueeze_141, -1);  unsqueeze_141 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_140);  convolution_17 = unsqueeze_140 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_142);  sub_17 = unsqueeze_142 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(unsqueeze_143, -1);  unsqueeze_143 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_144);  mul_37 = unsqueeze_144 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(unsqueeze_145, -1);  unsqueeze_145 = None
        add_38 = torch.ops.aten.add.Tensor(mul_38, unsqueeze_146);  mul_38 = unsqueeze_146 = None
        relu_17 = torch.ops.aten.relu.default(add_38);  add_38 = None
        convolution_18 = torch.ops.aten.convolution.default(getitem_8, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg91_1 = None
        add_39 = torch.ops.aten.add.Tensor(arg93_1, 0.001);  arg93_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(unsqueeze_147, -1);  unsqueeze_147 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(unsqueeze_149, -1);  unsqueeze_149 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_148);  convolution_18 = unsqueeze_148 = None
        mul_39 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_150);  sub_18 = unsqueeze_150 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(unsqueeze_151, -1);  unsqueeze_151 = None
        mul_40 = torch.ops.aten.mul.Tensor(mul_39, unsqueeze_152);  mul_39 = unsqueeze_152 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(unsqueeze_153, -1);  unsqueeze_153 = None
        add_40 = torch.ops.aten.add.Tensor(mul_40, unsqueeze_154);  mul_40 = unsqueeze_154 = None
        relu_18 = torch.ops.aten.relu.default(add_40);  add_40 = None
        convolution_19 = torch.ops.aten.convolution.default(relu_18, arg96_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_18 = arg96_1 = None
        add_41 = torch.ops.aten.add.Tensor(arg98_1, 0.001);  arg98_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(unsqueeze_155, -1);  unsqueeze_155 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(unsqueeze_157, -1);  unsqueeze_157 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_156);  convolution_19 = unsqueeze_156 = None
        mul_41 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_158);  sub_19 = unsqueeze_158 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(unsqueeze_159, -1);  unsqueeze_159 = None
        mul_42 = torch.ops.aten.mul.Tensor(mul_41, unsqueeze_160);  mul_41 = unsqueeze_160 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(unsqueeze_161, -1);  unsqueeze_161 = None
        add_42 = torch.ops.aten.add.Tensor(mul_42, unsqueeze_162);  mul_42 = unsqueeze_162 = None
        relu_19 = torch.ops.aten.relu.default(add_42);  add_42 = None
        _low_memory_max_pool_with_offsets_5 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_8, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_8 = None
        getitem_10 = _low_memory_max_pool_with_offsets_5[0];  _low_memory_max_pool_with_offsets_5 = None
        convolution_20 = torch.ops.aten.convolution.default(getitem_10, arg101_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_10 = arg101_1 = None
        add_43 = torch.ops.aten.add.Tensor(arg103_1, 0.001);  arg103_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(unsqueeze_163, -1);  unsqueeze_163 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(unsqueeze_165, -1);  unsqueeze_165 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_164);  convolution_20 = unsqueeze_164 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_166);  sub_20 = unsqueeze_166 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(unsqueeze_167, -1);  unsqueeze_167 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_168);  mul_43 = unsqueeze_168 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(unsqueeze_169, -1);  unsqueeze_169 = None
        add_44 = torch.ops.aten.add.Tensor(mul_44, unsqueeze_170);  mul_44 = unsqueeze_170 = None
        relu_20 = torch.ops.aten.relu.default(add_44);  add_44 = None
        cat_3 = torch.ops.aten.cat.default([relu_15, relu_17, relu_19, relu_20], 1);  relu_15 = relu_17 = relu_19 = relu_20 = None
        convolution_21 = torch.ops.aten.convolution.default(cat_3, arg106_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg106_1 = None
        add_45 = torch.ops.aten.add.Tensor(arg108_1, 0.001);  arg108_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(unsqueeze_171, -1);  unsqueeze_171 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(unsqueeze_173, -1);  unsqueeze_173 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_172);  convolution_21 = unsqueeze_172 = None
        mul_45 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_174);  sub_21 = unsqueeze_174 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(unsqueeze_175, -1);  unsqueeze_175 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_176);  mul_45 = unsqueeze_176 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(arg110_1, -1);  arg110_1 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(unsqueeze_177, -1);  unsqueeze_177 = None
        add_46 = torch.ops.aten.add.Tensor(mul_46, unsqueeze_178);  mul_46 = unsqueeze_178 = None
        relu_21 = torch.ops.aten.relu.default(add_46);  add_46 = None
        convolution_22 = torch.ops.aten.convolution.default(cat_3, arg111_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg111_1 = None
        add_47 = torch.ops.aten.add.Tensor(arg113_1, 0.001);  arg113_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(unsqueeze_179, -1);  unsqueeze_179 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(unsqueeze_181, -1);  unsqueeze_181 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_180);  convolution_22 = unsqueeze_180 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_182);  sub_22 = unsqueeze_182 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(unsqueeze_183, -1);  unsqueeze_183 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_184);  mul_47 = unsqueeze_184 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(unsqueeze_185, -1);  unsqueeze_185 = None
        add_48 = torch.ops.aten.add.Tensor(mul_48, unsqueeze_186);  mul_48 = unsqueeze_186 = None
        relu_22 = torch.ops.aten.relu.default(add_48);  add_48 = None
        convolution_23 = torch.ops.aten.convolution.default(relu_22, arg116_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_22 = arg116_1 = None
        add_49 = torch.ops.aten.add.Tensor(arg118_1, 0.001);  arg118_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(unsqueeze_187, -1);  unsqueeze_187 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(unsqueeze_189, -1);  unsqueeze_189 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_188);  convolution_23 = unsqueeze_188 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_190);  sub_23 = unsqueeze_190 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(unsqueeze_191, -1);  unsqueeze_191 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_192);  mul_49 = unsqueeze_192 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(unsqueeze_193, -1);  unsqueeze_193 = None
        add_50 = torch.ops.aten.add.Tensor(mul_50, unsqueeze_194);  mul_50 = unsqueeze_194 = None
        relu_23 = torch.ops.aten.relu.default(add_50);  add_50 = None
        convolution_24 = torch.ops.aten.convolution.default(cat_3, arg121_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg121_1 = None
        add_51 = torch.ops.aten.add.Tensor(arg123_1, 0.001);  arg123_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(unsqueeze_195, -1);  unsqueeze_195 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(unsqueeze_197, -1);  unsqueeze_197 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_196);  convolution_24 = unsqueeze_196 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_198);  sub_24 = unsqueeze_198 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(unsqueeze_199, -1);  unsqueeze_199 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_200);  mul_51 = unsqueeze_200 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(unsqueeze_201, -1);  unsqueeze_201 = None
        add_52 = torch.ops.aten.add.Tensor(mul_52, unsqueeze_202);  mul_52 = unsqueeze_202 = None
        relu_24 = torch.ops.aten.relu.default(add_52);  add_52 = None
        convolution_25 = torch.ops.aten.convolution.default(relu_24, arg126_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_24 = arg126_1 = None
        add_53 = torch.ops.aten.add.Tensor(arg128_1, 0.001);  arg128_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(unsqueeze_203, -1);  unsqueeze_203 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(unsqueeze_205, -1);  unsqueeze_205 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_204);  convolution_25 = unsqueeze_204 = None
        mul_53 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_206);  sub_25 = unsqueeze_206 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(unsqueeze_207, -1);  unsqueeze_207 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_208);  mul_53 = unsqueeze_208 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(unsqueeze_209, -1);  unsqueeze_209 = None
        add_54 = torch.ops.aten.add.Tensor(mul_54, unsqueeze_210);  mul_54 = unsqueeze_210 = None
        relu_25 = torch.ops.aten.relu.default(add_54);  add_54 = None
        _low_memory_max_pool_with_offsets_6 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_3, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_3 = None
        getitem_12 = _low_memory_max_pool_with_offsets_6[0];  _low_memory_max_pool_with_offsets_6 = None
        convolution_26 = torch.ops.aten.convolution.default(getitem_12, arg131_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_12 = arg131_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg133_1, 0.001);  arg133_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(unsqueeze_211, -1);  unsqueeze_211 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(unsqueeze_213, -1);  unsqueeze_213 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_212);  convolution_26 = unsqueeze_212 = None
        mul_55 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_214);  sub_26 = unsqueeze_214 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(unsqueeze_215, -1);  unsqueeze_215 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_216);  mul_55 = unsqueeze_216 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(unsqueeze_217, -1);  unsqueeze_217 = None
        add_56 = torch.ops.aten.add.Tensor(mul_56, unsqueeze_218);  mul_56 = unsqueeze_218 = None
        relu_26 = torch.ops.aten.relu.default(add_56);  add_56 = None
        cat_4 = torch.ops.aten.cat.default([relu_21, relu_23, relu_25, relu_26], 1);  relu_21 = relu_23 = relu_25 = relu_26 = None
        convolution_27 = torch.ops.aten.convolution.default(cat_4, arg136_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg136_1 = None
        add_57 = torch.ops.aten.add.Tensor(arg138_1, 0.001);  arg138_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(unsqueeze_219, -1);  unsqueeze_219 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(unsqueeze_221, -1);  unsqueeze_221 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_220);  convolution_27 = unsqueeze_220 = None
        mul_57 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_222);  sub_27 = unsqueeze_222 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(unsqueeze_223, -1);  unsqueeze_223 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_224);  mul_57 = unsqueeze_224 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(unsqueeze_225, -1);  unsqueeze_225 = None
        add_58 = torch.ops.aten.add.Tensor(mul_58, unsqueeze_226);  mul_58 = unsqueeze_226 = None
        relu_27 = torch.ops.aten.relu.default(add_58);  add_58 = None
        convolution_28 = torch.ops.aten.convolution.default(cat_4, arg141_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg141_1 = None
        add_59 = torch.ops.aten.add.Tensor(arg143_1, 0.001);  arg143_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(unsqueeze_227, -1);  unsqueeze_227 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(unsqueeze_229, -1);  unsqueeze_229 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_228);  convolution_28 = unsqueeze_228 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_230);  sub_28 = unsqueeze_230 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(unsqueeze_231, -1);  unsqueeze_231 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_232);  mul_59 = unsqueeze_232 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(arg145_1, -1);  arg145_1 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(unsqueeze_233, -1);  unsqueeze_233 = None
        add_60 = torch.ops.aten.add.Tensor(mul_60, unsqueeze_234);  mul_60 = unsqueeze_234 = None
        relu_28 = torch.ops.aten.relu.default(add_60);  add_60 = None
        convolution_29 = torch.ops.aten.convolution.default(relu_28, arg146_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_28 = arg146_1 = None
        add_61 = torch.ops.aten.add.Tensor(arg148_1, 0.001);  arg148_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(unsqueeze_235, -1);  unsqueeze_235 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(unsqueeze_237, -1);  unsqueeze_237 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_236);  convolution_29 = unsqueeze_236 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_238);  sub_29 = unsqueeze_238 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(unsqueeze_239, -1);  unsqueeze_239 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_240);  mul_61 = unsqueeze_240 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(unsqueeze_241, -1);  unsqueeze_241 = None
        add_62 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_242);  mul_62 = unsqueeze_242 = None
        relu_29 = torch.ops.aten.relu.default(add_62);  add_62 = None
        convolution_30 = torch.ops.aten.convolution.default(cat_4, arg151_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg151_1 = None
        add_63 = torch.ops.aten.add.Tensor(arg153_1, 0.001);  arg153_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(unsqueeze_243, -1);  unsqueeze_243 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(unsqueeze_245, -1);  unsqueeze_245 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_244);  convolution_30 = unsqueeze_244 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_246);  sub_30 = unsqueeze_246 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(unsqueeze_247, -1);  unsqueeze_247 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_248);  mul_63 = unsqueeze_248 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(unsqueeze_249, -1);  unsqueeze_249 = None
        add_64 = torch.ops.aten.add.Tensor(mul_64, unsqueeze_250);  mul_64 = unsqueeze_250 = None
        relu_30 = torch.ops.aten.relu.default(add_64);  add_64 = None
        convolution_31 = torch.ops.aten.convolution.default(relu_30, arg156_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_30 = arg156_1 = None
        add_65 = torch.ops.aten.add.Tensor(arg158_1, 0.001);  arg158_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(unsqueeze_251, -1);  unsqueeze_251 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(unsqueeze_253, -1);  unsqueeze_253 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_252);  convolution_31 = unsqueeze_252 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_254);  sub_31 = unsqueeze_254 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(unsqueeze_255, -1);  unsqueeze_255 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_256);  mul_65 = unsqueeze_256 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(unsqueeze_257, -1);  unsqueeze_257 = None
        add_66 = torch.ops.aten.add.Tensor(mul_66, unsqueeze_258);  mul_66 = unsqueeze_258 = None
        relu_31 = torch.ops.aten.relu.default(add_66);  add_66 = None
        _low_memory_max_pool_with_offsets_7 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_4, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_4 = None
        getitem_14 = _low_memory_max_pool_with_offsets_7[0];  _low_memory_max_pool_with_offsets_7 = None
        convolution_32 = torch.ops.aten.convolution.default(getitem_14, arg161_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_14 = arg161_1 = None
        add_67 = torch.ops.aten.add.Tensor(arg163_1, 0.001);  arg163_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(unsqueeze_259, -1);  unsqueeze_259 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(unsqueeze_261, -1);  unsqueeze_261 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_260);  convolution_32 = unsqueeze_260 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_262);  sub_32 = unsqueeze_262 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(unsqueeze_263, -1);  unsqueeze_263 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_264);  mul_67 = unsqueeze_264 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(unsqueeze_265, -1);  unsqueeze_265 = None
        add_68 = torch.ops.aten.add.Tensor(mul_68, unsqueeze_266);  mul_68 = unsqueeze_266 = None
        relu_32 = torch.ops.aten.relu.default(add_68);  add_68 = None
        cat_5 = torch.ops.aten.cat.default([relu_27, relu_29, relu_31, relu_32], 1);  relu_27 = relu_29 = relu_31 = relu_32 = None
        convolution_33 = torch.ops.aten.convolution.default(cat_5, arg166_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg166_1 = None
        add_69 = torch.ops.aten.add.Tensor(arg168_1, 0.001);  arg168_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(unsqueeze_267, -1);  unsqueeze_267 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(unsqueeze_269, -1);  unsqueeze_269 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_268);  convolution_33 = unsqueeze_268 = None
        mul_69 = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_270);  sub_33 = unsqueeze_270 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(unsqueeze_271, -1);  unsqueeze_271 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_272);  mul_69 = unsqueeze_272 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(unsqueeze_273, -1);  unsqueeze_273 = None
        add_70 = torch.ops.aten.add.Tensor(mul_70, unsqueeze_274);  mul_70 = unsqueeze_274 = None
        relu_33 = torch.ops.aten.relu.default(add_70);  add_70 = None
        convolution_34 = torch.ops.aten.convolution.default(cat_5, arg171_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg171_1 = None
        add_71 = torch.ops.aten.add.Tensor(arg173_1, 0.001);  arg173_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(unsqueeze_275, -1);  unsqueeze_275 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(unsqueeze_277, -1);  unsqueeze_277 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_276);  convolution_34 = unsqueeze_276 = None
        mul_71 = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_278);  sub_34 = unsqueeze_278 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(unsqueeze_279, -1);  unsqueeze_279 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_280);  mul_71 = unsqueeze_280 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(unsqueeze_281, -1);  unsqueeze_281 = None
        add_72 = torch.ops.aten.add.Tensor(mul_72, unsqueeze_282);  mul_72 = unsqueeze_282 = None
        relu_34 = torch.ops.aten.relu.default(add_72);  add_72 = None
        convolution_35 = torch.ops.aten.convolution.default(relu_34, arg176_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_34 = arg176_1 = None
        add_73 = torch.ops.aten.add.Tensor(arg178_1, 0.001);  arg178_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, -1);  unsqueeze_283 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(unsqueeze_285, -1);  unsqueeze_285 = None
        sub_35 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_284);  convolution_35 = unsqueeze_284 = None
        mul_73 = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_286);  sub_35 = unsqueeze_286 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(unsqueeze_287, -1);  unsqueeze_287 = None
        mul_74 = torch.ops.aten.mul.Tensor(mul_73, unsqueeze_288);  mul_73 = unsqueeze_288 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(unsqueeze_289, -1);  unsqueeze_289 = None
        add_74 = torch.ops.aten.add.Tensor(mul_74, unsqueeze_290);  mul_74 = unsqueeze_290 = None
        relu_35 = torch.ops.aten.relu.default(add_74);  add_74 = None
        convolution_36 = torch.ops.aten.convolution.default(cat_5, arg181_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg181_1 = None
        add_75 = torch.ops.aten.add.Tensor(arg183_1, 0.001);  arg183_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(unsqueeze_291, -1);  unsqueeze_291 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(unsqueeze_293, -1);  unsqueeze_293 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_292);  convolution_36 = unsqueeze_292 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_294);  sub_36 = unsqueeze_294 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(arg184_1, -1);  arg184_1 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(unsqueeze_295, -1);  unsqueeze_295 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, unsqueeze_296);  mul_75 = unsqueeze_296 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(unsqueeze_297, -1);  unsqueeze_297 = None
        add_76 = torch.ops.aten.add.Tensor(mul_76, unsqueeze_298);  mul_76 = unsqueeze_298 = None
        relu_36 = torch.ops.aten.relu.default(add_76);  add_76 = None
        convolution_37 = torch.ops.aten.convolution.default(relu_36, arg186_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_36 = arg186_1 = None
        add_77 = torch.ops.aten.add.Tensor(arg188_1, 0.001);  arg188_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(unsqueeze_299, -1);  unsqueeze_299 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(unsqueeze_301, -1);  unsqueeze_301 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_300);  convolution_37 = unsqueeze_300 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_302);  sub_37 = unsqueeze_302 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(unsqueeze_303, -1);  unsqueeze_303 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_304);  mul_77 = unsqueeze_304 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(unsqueeze_305, -1);  unsqueeze_305 = None
        add_78 = torch.ops.aten.add.Tensor(mul_78, unsqueeze_306);  mul_78 = unsqueeze_306 = None
        relu_37 = torch.ops.aten.relu.default(add_78);  add_78 = None
        _low_memory_max_pool_with_offsets_8 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_5, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_5 = None
        getitem_16 = _low_memory_max_pool_with_offsets_8[0];  _low_memory_max_pool_with_offsets_8 = None
        convolution_38 = torch.ops.aten.convolution.default(getitem_16, arg191_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_16 = arg191_1 = None
        add_79 = torch.ops.aten.add.Tensor(arg193_1, 0.001);  arg193_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(unsqueeze_307, -1);  unsqueeze_307 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(unsqueeze_309, -1);  unsqueeze_309 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_308);  convolution_38 = unsqueeze_308 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_310);  sub_38 = unsqueeze_310 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(unsqueeze_311, -1);  unsqueeze_311 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_312);  mul_79 = unsqueeze_312 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(unsqueeze_313, -1);  unsqueeze_313 = None
        add_80 = torch.ops.aten.add.Tensor(mul_80, unsqueeze_314);  mul_80 = unsqueeze_314 = None
        relu_38 = torch.ops.aten.relu.default(add_80);  add_80 = None
        cat_6 = torch.ops.aten.cat.default([relu_33, relu_35, relu_37, relu_38], 1);  relu_33 = relu_35 = relu_37 = relu_38 = None
        convolution_39 = torch.ops.aten.convolution.default(cat_6, arg196_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg196_1 = None
        add_81 = torch.ops.aten.add.Tensor(arg198_1, 0.001);  arg198_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(unsqueeze_315, -1);  unsqueeze_315 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(unsqueeze_317, -1);  unsqueeze_317 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_316);  convolution_39 = unsqueeze_316 = None
        mul_81 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_318);  sub_39 = unsqueeze_318 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(unsqueeze_319, -1);  unsqueeze_319 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_320);  mul_81 = unsqueeze_320 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(unsqueeze_321, -1);  unsqueeze_321 = None
        add_82 = torch.ops.aten.add.Tensor(mul_82, unsqueeze_322);  mul_82 = unsqueeze_322 = None
        relu_39 = torch.ops.aten.relu.default(add_82);  add_82 = None
        convolution_40 = torch.ops.aten.convolution.default(cat_6, arg201_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg201_1 = None
        add_83 = torch.ops.aten.add.Tensor(arg203_1, 0.001);  arg203_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(unsqueeze_323, -1);  unsqueeze_323 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(unsqueeze_325, -1);  unsqueeze_325 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_324);  convolution_40 = unsqueeze_324 = None
        mul_83 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_326);  sub_40 = unsqueeze_326 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(unsqueeze_327, -1);  unsqueeze_327 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_83, unsqueeze_328);  mul_83 = unsqueeze_328 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(unsqueeze_329, -1);  unsqueeze_329 = None
        add_84 = torch.ops.aten.add.Tensor(mul_84, unsqueeze_330);  mul_84 = unsqueeze_330 = None
        relu_40 = torch.ops.aten.relu.default(add_84);  add_84 = None
        convolution_41 = torch.ops.aten.convolution.default(relu_40, arg206_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_40 = arg206_1 = None
        add_85 = torch.ops.aten.add.Tensor(arg208_1, 0.001);  arg208_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(unsqueeze_331, -1);  unsqueeze_331 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(unsqueeze_333, -1);  unsqueeze_333 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_332);  convolution_41 = unsqueeze_332 = None
        mul_85 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_334);  sub_41 = unsqueeze_334 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(unsqueeze_335, -1);  unsqueeze_335 = None
        mul_86 = torch.ops.aten.mul.Tensor(mul_85, unsqueeze_336);  mul_85 = unsqueeze_336 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(unsqueeze_337, -1);  unsqueeze_337 = None
        add_86 = torch.ops.aten.add.Tensor(mul_86, unsqueeze_338);  mul_86 = unsqueeze_338 = None
        relu_41 = torch.ops.aten.relu.default(add_86);  add_86 = None
        convolution_42 = torch.ops.aten.convolution.default(cat_6, arg211_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg211_1 = None
        add_87 = torch.ops.aten.add.Tensor(arg213_1, 0.001);  arg213_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_340 = torch.ops.aten.unsqueeze.default(unsqueeze_339, -1);  unsqueeze_339 = None
        unsqueeze_341 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_342 = torch.ops.aten.unsqueeze.default(unsqueeze_341, -1);  unsqueeze_341 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_340);  convolution_42 = unsqueeze_340 = None
        mul_87 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_342);  sub_42 = unsqueeze_342 = None
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(unsqueeze_343, -1);  unsqueeze_343 = None
        mul_88 = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_344);  mul_87 = unsqueeze_344 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(unsqueeze_345, -1);  unsqueeze_345 = None
        add_88 = torch.ops.aten.add.Tensor(mul_88, unsqueeze_346);  mul_88 = unsqueeze_346 = None
        relu_42 = torch.ops.aten.relu.default(add_88);  add_88 = None
        convolution_43 = torch.ops.aten.convolution.default(relu_42, arg216_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_42 = arg216_1 = None
        add_89 = torch.ops.aten.add.Tensor(arg218_1, 0.001);  arg218_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(unsqueeze_347, -1);  unsqueeze_347 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(unsqueeze_349, -1);  unsqueeze_349 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_348);  convolution_43 = unsqueeze_348 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_350);  sub_43 = unsqueeze_350 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(unsqueeze_351, -1);  unsqueeze_351 = None
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_352);  mul_89 = unsqueeze_352 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(unsqueeze_353, -1);  unsqueeze_353 = None
        add_90 = torch.ops.aten.add.Tensor(mul_90, unsqueeze_354);  mul_90 = unsqueeze_354 = None
        relu_43 = torch.ops.aten.relu.default(add_90);  add_90 = None
        _low_memory_max_pool_with_offsets_9 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_6, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_6 = None
        getitem_18 = _low_memory_max_pool_with_offsets_9[0];  _low_memory_max_pool_with_offsets_9 = None
        convolution_44 = torch.ops.aten.convolution.default(getitem_18, arg221_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_18 = arg221_1 = None
        add_91 = torch.ops.aten.add.Tensor(arg223_1, 0.001);  arg223_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(unsqueeze_355, -1);  unsqueeze_355 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(unsqueeze_357, -1);  unsqueeze_357 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_356);  convolution_44 = unsqueeze_356 = None
        mul_91 = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_358);  sub_44 = unsqueeze_358 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(unsqueeze_359, -1);  unsqueeze_359 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, unsqueeze_360);  mul_91 = unsqueeze_360 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(unsqueeze_361, -1);  unsqueeze_361 = None
        add_92 = torch.ops.aten.add.Tensor(mul_92, unsqueeze_362);  mul_92 = unsqueeze_362 = None
        relu_44 = torch.ops.aten.relu.default(add_92);  add_92 = None
        cat_7 = torch.ops.aten.cat.default([relu_39, relu_41, relu_43, relu_44], 1);  relu_39 = relu_41 = relu_43 = relu_44 = None
        _low_memory_max_pool_with_offsets_10 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_7, [2, 2], [2, 2], [0, 0], [1, 1], True);  cat_7 = None
        getitem_20 = _low_memory_max_pool_with_offsets_10[0];  _low_memory_max_pool_with_offsets_10 = None
        convolution_45 = torch.ops.aten.convolution.default(getitem_20, arg226_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg226_1 = None
        add_93 = torch.ops.aten.add.Tensor(arg228_1, 0.001);  arg228_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(unsqueeze_363, -1);  unsqueeze_363 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(unsqueeze_365, -1);  unsqueeze_365 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_364);  convolution_45 = unsqueeze_364 = None
        mul_93 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_366);  sub_45 = unsqueeze_366 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(unsqueeze_367, -1);  unsqueeze_367 = None
        mul_94 = torch.ops.aten.mul.Tensor(mul_93, unsqueeze_368);  mul_93 = unsqueeze_368 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(unsqueeze_369, -1);  unsqueeze_369 = None
        add_94 = torch.ops.aten.add.Tensor(mul_94, unsqueeze_370);  mul_94 = unsqueeze_370 = None
        relu_45 = torch.ops.aten.relu.default(add_94);  add_94 = None
        convolution_46 = torch.ops.aten.convolution.default(getitem_20, arg231_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg231_1 = None
        add_95 = torch.ops.aten.add.Tensor(arg233_1, 0.001);  arg233_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(unsqueeze_371, -1);  unsqueeze_371 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(unsqueeze_373, -1);  unsqueeze_373 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_372);  convolution_46 = unsqueeze_372 = None
        mul_95 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_374);  sub_46 = unsqueeze_374 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(arg234_1, -1);  arg234_1 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(unsqueeze_375, -1);  unsqueeze_375 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_376);  mul_95 = unsqueeze_376 = None
        unsqueeze_377 = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_378 = torch.ops.aten.unsqueeze.default(unsqueeze_377, -1);  unsqueeze_377 = None
        add_96 = torch.ops.aten.add.Tensor(mul_96, unsqueeze_378);  mul_96 = unsqueeze_378 = None
        relu_46 = torch.ops.aten.relu.default(add_96);  add_96 = None
        convolution_47 = torch.ops.aten.convolution.default(relu_46, arg236_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_46 = arg236_1 = None
        add_97 = torch.ops.aten.add.Tensor(arg238_1, 0.001);  arg238_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_97);  add_97 = None
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(unsqueeze_379, -1);  unsqueeze_379 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(unsqueeze_381, -1);  unsqueeze_381 = None
        sub_47 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_380);  convolution_47 = unsqueeze_380 = None
        mul_97 = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_382);  sub_47 = unsqueeze_382 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(unsqueeze_383, -1);  unsqueeze_383 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_384);  mul_97 = unsqueeze_384 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(unsqueeze_385, -1);  unsqueeze_385 = None
        add_98 = torch.ops.aten.add.Tensor(mul_98, unsqueeze_386);  mul_98 = unsqueeze_386 = None
        relu_47 = torch.ops.aten.relu.default(add_98);  add_98 = None
        convolution_48 = torch.ops.aten.convolution.default(getitem_20, arg241_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg241_1 = None
        add_99 = torch.ops.aten.add.Tensor(arg243_1, 0.001);  arg243_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(unsqueeze_387, -1);  unsqueeze_387 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(unsqueeze_389, -1);  unsqueeze_389 = None
        sub_48 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_388);  convolution_48 = unsqueeze_388 = None
        mul_99 = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_390);  sub_48 = unsqueeze_390 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(unsqueeze_391, -1);  unsqueeze_391 = None
        mul_100 = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_392);  mul_99 = unsqueeze_392 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(unsqueeze_393, -1);  unsqueeze_393 = None
        add_100 = torch.ops.aten.add.Tensor(mul_100, unsqueeze_394);  mul_100 = unsqueeze_394 = None
        relu_48 = torch.ops.aten.relu.default(add_100);  add_100 = None
        convolution_49 = torch.ops.aten.convolution.default(relu_48, arg246_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_48 = arg246_1 = None
        add_101 = torch.ops.aten.add.Tensor(arg248_1, 0.001);  arg248_1 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(unsqueeze_395, -1);  unsqueeze_395 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(unsqueeze_397, -1);  unsqueeze_397 = None
        sub_49 = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_396);  convolution_49 = unsqueeze_396 = None
        mul_101 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_398);  sub_49 = unsqueeze_398 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(unsqueeze_399, -1);  unsqueeze_399 = None
        mul_102 = torch.ops.aten.mul.Tensor(mul_101, unsqueeze_400);  mul_101 = unsqueeze_400 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(arg250_1, -1);  arg250_1 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(unsqueeze_401, -1);  unsqueeze_401 = None
        add_102 = torch.ops.aten.add.Tensor(mul_102, unsqueeze_402);  mul_102 = unsqueeze_402 = None
        relu_49 = torch.ops.aten.relu.default(add_102);  add_102 = None
        _low_memory_max_pool_with_offsets_11 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_20, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_20 = None
        getitem_22 = _low_memory_max_pool_with_offsets_11[0];  _low_memory_max_pool_with_offsets_11 = None
        convolution_50 = torch.ops.aten.convolution.default(getitem_22, arg251_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_22 = arg251_1 = None
        add_103 = torch.ops.aten.add.Tensor(arg253_1, 0.001);  arg253_1 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(unsqueeze_403, -1);  unsqueeze_403 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(unsqueeze_405, -1);  unsqueeze_405 = None
        sub_50 = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_404);  convolution_50 = unsqueeze_404 = None
        mul_103 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_406);  sub_50 = unsqueeze_406 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(unsqueeze_407, -1);  unsqueeze_407 = None
        mul_104 = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_408);  mul_103 = unsqueeze_408 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(arg255_1, -1);  arg255_1 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(unsqueeze_409, -1);  unsqueeze_409 = None
        add_104 = torch.ops.aten.add.Tensor(mul_104, unsqueeze_410);  mul_104 = unsqueeze_410 = None
        relu_50 = torch.ops.aten.relu.default(add_104);  add_104 = None
        cat_8 = torch.ops.aten.cat.default([relu_45, relu_47, relu_49, relu_50], 1);  relu_45 = relu_47 = relu_49 = relu_50 = None
        convolution_51 = torch.ops.aten.convolution.default(cat_8, arg256_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg256_1 = None
        add_105 = torch.ops.aten.add.Tensor(arg258_1, 0.001);  arg258_1 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(unsqueeze_411, -1);  unsqueeze_411 = None
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(unsqueeze_413, -1);  unsqueeze_413 = None
        sub_51 = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_412);  convolution_51 = unsqueeze_412 = None
        mul_105 = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_414);  sub_51 = unsqueeze_414 = None
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(unsqueeze_415, -1);  unsqueeze_415 = None
        mul_106 = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_416);  mul_105 = unsqueeze_416 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(unsqueeze_417, -1);  unsqueeze_417 = None
        add_106 = torch.ops.aten.add.Tensor(mul_106, unsqueeze_418);  mul_106 = unsqueeze_418 = None
        relu_51 = torch.ops.aten.relu.default(add_106);  add_106 = None
        convolution_52 = torch.ops.aten.convolution.default(cat_8, arg261_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg261_1 = None
        add_107 = torch.ops.aten.add.Tensor(arg263_1, 0.001);  arg263_1 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(unsqueeze_419, -1);  unsqueeze_419 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(unsqueeze_421, -1);  unsqueeze_421 = None
        sub_52 = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_420);  convolution_52 = unsqueeze_420 = None
        mul_107 = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_422);  sub_52 = unsqueeze_422 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(unsqueeze_423, -1);  unsqueeze_423 = None
        mul_108 = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_424);  mul_107 = unsqueeze_424 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(unsqueeze_425, -1);  unsqueeze_425 = None
        add_108 = torch.ops.aten.add.Tensor(mul_108, unsqueeze_426);  mul_108 = unsqueeze_426 = None
        relu_52 = torch.ops.aten.relu.default(add_108);  add_108 = None
        convolution_53 = torch.ops.aten.convolution.default(relu_52, arg266_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_52 = arg266_1 = None
        add_109 = torch.ops.aten.add.Tensor(arg268_1, 0.001);  arg268_1 = None
        rsqrt_53 = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(unsqueeze_427, -1);  unsqueeze_427 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(unsqueeze_429, -1);  unsqueeze_429 = None
        sub_53 = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_428);  convolution_53 = unsqueeze_428 = None
        mul_109 = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_430);  sub_53 = unsqueeze_430 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(unsqueeze_431, -1);  unsqueeze_431 = None
        mul_110 = torch.ops.aten.mul.Tensor(mul_109, unsqueeze_432);  mul_109 = unsqueeze_432 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(unsqueeze_433, -1);  unsqueeze_433 = None
        add_110 = torch.ops.aten.add.Tensor(mul_110, unsqueeze_434);  mul_110 = unsqueeze_434 = None
        relu_53 = torch.ops.aten.relu.default(add_110);  add_110 = None
        convolution_54 = torch.ops.aten.convolution.default(cat_8, arg271_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg271_1 = None
        add_111 = torch.ops.aten.add.Tensor(arg273_1, 0.001);  arg273_1 = None
        rsqrt_54 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(unsqueeze_435, -1);  unsqueeze_435 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(unsqueeze_437, -1);  unsqueeze_437 = None
        sub_54 = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_436);  convolution_54 = unsqueeze_436 = None
        mul_111 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_438);  sub_54 = unsqueeze_438 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(unsqueeze_439, -1);  unsqueeze_439 = None
        mul_112 = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_440);  mul_111 = unsqueeze_440 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(unsqueeze_441, -1);  unsqueeze_441 = None
        add_112 = torch.ops.aten.add.Tensor(mul_112, unsqueeze_442);  mul_112 = unsqueeze_442 = None
        relu_54 = torch.ops.aten.relu.default(add_112);  add_112 = None
        convolution_55 = torch.ops.aten.convolution.default(relu_54, arg276_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_54 = arg276_1 = None
        add_113 = torch.ops.aten.add.Tensor(arg278_1, 0.001);  arg278_1 = None
        rsqrt_55 = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(unsqueeze_443, -1);  unsqueeze_443 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(unsqueeze_445, -1);  unsqueeze_445 = None
        sub_55 = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_444);  convolution_55 = unsqueeze_444 = None
        mul_113 = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_446);  sub_55 = unsqueeze_446 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(unsqueeze_447, -1);  unsqueeze_447 = None
        mul_114 = torch.ops.aten.mul.Tensor(mul_113, unsqueeze_448);  mul_113 = unsqueeze_448 = None
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(arg280_1, -1);  arg280_1 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(unsqueeze_449, -1);  unsqueeze_449 = None
        add_114 = torch.ops.aten.add.Tensor(mul_114, unsqueeze_450);  mul_114 = unsqueeze_450 = None
        relu_55 = torch.ops.aten.relu.default(add_114);  add_114 = None
        _low_memory_max_pool_with_offsets_12 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_8, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_8 = None
        getitem_24 = _low_memory_max_pool_with_offsets_12[0];  _low_memory_max_pool_with_offsets_12 = None
        convolution_56 = torch.ops.aten.convolution.default(getitem_24, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_24 = arg281_1 = None
        add_115 = torch.ops.aten.add.Tensor(arg283_1, 0.001);  arg283_1 = None
        rsqrt_56 = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(unsqueeze_451, -1);  unsqueeze_451 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(unsqueeze_453, -1);  unsqueeze_453 = None
        sub_56 = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_452);  convolution_56 = unsqueeze_452 = None
        mul_115 = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_454);  sub_56 = unsqueeze_454 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(unsqueeze_455, -1);  unsqueeze_455 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_456);  mul_115 = unsqueeze_456 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(unsqueeze_457, -1);  unsqueeze_457 = None
        add_116 = torch.ops.aten.add.Tensor(mul_116, unsqueeze_458);  mul_116 = unsqueeze_458 = None
        relu_56 = torch.ops.aten.relu.default(add_116);  add_116 = None
        cat_9 = torch.ops.aten.cat.default([relu_51, relu_53, relu_55, relu_56], 1);  relu_51 = relu_53 = relu_55 = relu_56 = None
        mean = torch.ops.aten.mean.dim(cat_9, [-1, -2], True);  cat_9 = None
        view = torch.ops.aten.view.default(mean, [1, 1024]);  mean = None
        permute = torch.ops.aten.permute.default(arg286_1, [1, 0]);  arg286_1 = None
        addmm = torch.ops.aten.addmm.default(arg287_1, view, permute);  arg287_1 = view = permute = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf0, (1, 3, 224, 224), (3, 1, 672, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 37632, device=device(type='cuda', index=0))
    reader.tensor(buf1, (64, 3, 7, 7), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf2, (64,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf3, (64,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf4, (64,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf5, (64,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf6, (64, 64, 1, 1), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf7, (64,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf8, (64,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf9, (64,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf10, (64,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf11, (192, 64, 3, 3), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf12, (192,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf13, (192,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf14, (192,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf15, (192,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf16, (64, 192, 1, 1), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf17, (64,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf18, (64,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf19, (64,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf20, (64,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf21, (96, 192, 1, 1), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf22, (96,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf23, (96,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf24, (96,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf25, (96,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf26, (128, 96, 3, 3), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf27, (128,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf28, (128,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf29, (128,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf30, (128,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf31, (16, 192, 1, 1), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf32, (16,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf33, (16,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf34, (16,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf35, (16,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf36, (32, 16, 3, 3), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf37, (32,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf38, (32,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf39, (32,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf40, (32,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf41, (32, 192, 1, 1), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf42, (32,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf43, (32,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf44, (32,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf45, (32,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf46, (128, 256, 1, 1), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf47, (128,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf48, (128,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf49, (128,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf50, (128,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf51, (128, 256, 1, 1), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf52, (128,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf53, (128,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf54, (128,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf55, (128,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf56, (192, 128, 3, 3), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf57, (192,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf58, (192,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf59, (192,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf60, (192,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf61, (32, 256, 1, 1), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf62, (32,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf63, (32,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf64, (32,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf65, (32,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf66, (96, 32, 3, 3), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf67, (96,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf68, (96,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf69, (96,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf70, (96,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf71, (64, 256, 1, 1), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf72, (64,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf73, (64,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf74, (64,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf75, (64,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 368640, device=device(type='cuda', index=0))
    reader.tensor(buf76, (192, 480, 1, 1), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf77, (192,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf78, (192,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf79, (192,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf80, (192,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 184320, device=device(type='cuda', index=0))
    reader.tensor(buf81, (96, 480, 1, 1), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf82, (96,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf83, (96,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf84, (96,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf85, (96,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 718848, device=device(type='cuda', index=0))
    reader.tensor(buf86, (208, 96, 3, 3), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 832, device=device(type='cuda', index=0))
    reader.tensor(buf87, (208,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 832, device=device(type='cuda', index=0))
    reader.tensor(buf88, (208,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 832, device=device(type='cuda', index=0))
    reader.tensor(buf89, (208,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 832, device=device(type='cuda', index=0))
    reader.tensor(buf90, (208,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 30720, device=device(type='cuda', index=0))
    reader.tensor(buf91, (16, 480, 1, 1), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf92, (16,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf93, (16,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf94, (16,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf95, (16,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 27648, device=device(type='cuda', index=0))
    reader.tensor(buf96, (48, 16, 3, 3), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf97, (48,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf98, (48,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf99, (48,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf100, (48,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 122880, device=device(type='cuda', index=0))
    reader.tensor(buf101, (64, 480, 1, 1), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf102, (64,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf103, (64,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf104, (64,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf105, (64,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 327680, device=device(type='cuda', index=0))
    reader.tensor(buf106, (160, 512, 1, 1), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf107, (160,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf108, (160,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf109, (160,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf110, (160,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 229376, device=device(type='cuda', index=0))
    reader.tensor(buf111, (112, 512, 1, 1), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf112, (112,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf113, (112,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf114, (112,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf115, (112,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 903168, device=device(type='cuda', index=0))
    reader.tensor(buf116, (224, 112, 3, 3), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 896, device=device(type='cuda', index=0))
    reader.tensor(buf117, (224,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 896, device=device(type='cuda', index=0))
    reader.tensor(buf118, (224,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 896, device=device(type='cuda', index=0))
    reader.tensor(buf119, (224,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 896, device=device(type='cuda', index=0))
    reader.tensor(buf120, (224,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf121, (24, 512, 1, 1), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf122, (24,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf123, (24,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf124, (24,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf125, (24,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 55296, device=device(type='cuda', index=0))
    reader.tensor(buf126, (64, 24, 3, 3), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf127, (64,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf128, (64,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf129, (64,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf130, (64,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf131, (64, 512, 1, 1), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf132, (64,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf133, (64,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf134, (64,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf135, (64,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf136, (128, 512, 1, 1), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf137, (128,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf138, (128,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf139, (128,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf140, (128,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf141, (128, 512, 1, 1), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf142, (128,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf143, (128,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf144, (128,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf145, (128,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 1179648, device=device(type='cuda', index=0))
    reader.tensor(buf146, (256, 128, 3, 3), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf147, (256,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf148, (256,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf149, (256,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf150, (256,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf151, (24, 512, 1, 1), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf152, (24,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf153, (24,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf154, (24,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf155, (24,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 55296, device=device(type='cuda', index=0))
    reader.tensor(buf156, (64, 24, 3, 3), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf157, (64,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf158, (64,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf159, (64,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf160, (64,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf161, (64, 512, 1, 1), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf162, (64,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf163, (64,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf164, (64,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf165, (64,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 229376, device=device(type='cuda', index=0))
    reader.tensor(buf166, (112, 512, 1, 1), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf167, (112,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf168, (112,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf169, (112,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf170, (112,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 294912, device=device(type='cuda', index=0))
    reader.tensor(buf171, (144, 512, 1, 1), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf172, (144,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf173, (144,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf174, (144,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf175, (144,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 1492992, device=device(type='cuda', index=0))
    reader.tensor(buf176, (288, 144, 3, 3), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf177, (288,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf178, (288,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf179, (288,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf180, (288,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf181, (32, 512, 1, 1), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf182, (32,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf183, (32,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf184, (32,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf185, (32,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf186, (64, 32, 3, 3), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf187, (64,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf188, (64,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf189, (64,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf190, (64,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf191, (64, 512, 1, 1), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf192, (64,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf193, (64,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf194, (64,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf195, (64,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 540672, device=device(type='cuda', index=0))
    reader.tensor(buf196, (256, 528, 1, 1), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf197, (256,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf198, (256,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf199, (256,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf200, (256,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 337920, device=device(type='cuda', index=0))
    reader.tensor(buf201, (160, 528, 1, 1), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf202, (160,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf203, (160,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf204, (160,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf205, (160,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 1843200, device=device(type='cuda', index=0))
    reader.tensor(buf206, (320, 160, 3, 3), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf207, (320,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf208, (320,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf209, (320,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf210, (320,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 67584, device=device(type='cuda', index=0))
    reader.tensor(buf211, (32, 528, 1, 1), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf212, (32,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf213, (32,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf214, (32,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf215, (32,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf216, (128, 32, 3, 3), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf217, (128,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf218, (128,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf219, (128,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf220, (128,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 270336, device=device(type='cuda', index=0))
    reader.tensor(buf221, (128, 528, 1, 1), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf222, (128,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf223, (128,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf224, (128,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf225, (128,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 851968, device=device(type='cuda', index=0))
    reader.tensor(buf226, (256, 832, 1, 1), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf227, (256,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf228, (256,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf229, (256,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf230, (256,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 532480, device=device(type='cuda', index=0))
    reader.tensor(buf231, (160, 832, 1, 1), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf232, (160,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf233, (160,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf234, (160,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf235, (160,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 1843200, device=device(type='cuda', index=0))
    reader.tensor(buf236, (320, 160, 3, 3), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf237, (320,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf238, (320,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf239, (320,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf240, (320,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 106496, device=device(type='cuda', index=0))
    reader.tensor(buf241, (32, 832, 1, 1), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf242, (32,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf243, (32,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf244, (32,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf245, (32,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf246, (128, 32, 3, 3), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf247, (128,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf248, (128,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf249, (128,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf250, (128,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 425984, device=device(type='cuda', index=0))
    reader.tensor(buf251, (128, 832, 1, 1), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf252, (128,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf253, (128,), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf254, (128,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf255, (128,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 1277952, device=device(type='cuda', index=0))
    reader.tensor(buf256, (384, 832, 1, 1), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf257, (384,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf258, (384,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf259, (384,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf260, (384,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 638976, device=device(type='cuda', index=0))
    reader.tensor(buf261, (192, 832, 1, 1), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf262, (192,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf263, (192,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf264, (192,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf265, (192,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 2654208, device=device(type='cuda', index=0))
    reader.tensor(buf266, (384, 192, 3, 3), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf267, (384,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf268, (384,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf269, (384,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf270, (384,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 159744, device=device(type='cuda', index=0))
    reader.tensor(buf271, (48, 832, 1, 1), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf272, (48,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf273, (48,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf274, (48,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf275, (48,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf276, (128, 48, 3, 3), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf277, (128,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf278, (128,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf279, (128,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf280, (128,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 425984, device=device(type='cuda', index=0))
    reader.tensor(buf281, (128, 832, 1, 1), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf282, (128,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf283, (128,), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf284, (128,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf285, (128,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 4096000, device=device(type='cuda', index=0))
    reader.tensor(buf286, (1000, 1024), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf287, (1000,), is_leaf=True)  # arg287_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
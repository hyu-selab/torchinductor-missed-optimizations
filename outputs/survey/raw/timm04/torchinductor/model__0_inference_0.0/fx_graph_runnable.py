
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm04'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1):
        convolution = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None
        add = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        mul_2 = torch.ops.aten.mul.Tensor(add_1, 0.5)
        mul_3 = torch.ops.aten.mul.Tensor(add_1, 0.7071067811865476);  add_1 = None
        erf = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None
        convolution_1 = torch.ops.aten.convolution.default(mul_4, arg6_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  mul_4 = arg6_1 = None
        add_3 = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_13);  mul_5 = unsqueeze_13 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_15);  mul_6 = unsqueeze_15 = None
        convolution_2 = torch.ops.aten.convolution.default(add_4, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg11_1 = None
        add_5 = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_21);  mul_7 = unsqueeze_21 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_6 = torch.ops.aten.add.Tensor(mul_8, unsqueeze_23);  mul_8 = unsqueeze_23 = None
        mul_9 = torch.ops.aten.mul.Tensor(add_6, 0.5)
        mul_10 = torch.ops.aten.mul.Tensor(add_6, 0.7071067811865476);  add_6 = None
        erf_1 = torch.ops.aten.erf.default(mul_10);  mul_10 = None
        add_7 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_9, add_7);  mul_9 = add_7 = None
        convolution_3 = torch.ops.aten.convolution.default(mul_11, arg16_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  mul_11 = arg16_1 = None
        add_8 = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        mul_12 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_29);  mul_12 = unsqueeze_29 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_9 = torch.ops.aten.add.Tensor(mul_13, unsqueeze_31);  mul_13 = unsqueeze_31 = None
        mul_14 = torch.ops.aten.mul.Tensor(add_9, 0.5)
        mul_15 = torch.ops.aten.mul.Tensor(add_9, 0.7071067811865476);  add_9 = None
        erf_2 = torch.ops.aten.erf.default(mul_15);  mul_15 = None
        add_10 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_14, add_10);  mul_14 = add_10 = None
        convolution_4 = torch.ops.aten.convolution.default(mul_16, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_16 = arg21_1 = None
        add_11 = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        mul_17 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_37);  mul_17 = unsqueeze_37 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_12 = torch.ops.aten.add.Tensor(mul_18, unsqueeze_39);  mul_18 = unsqueeze_39 = None
        add_13 = torch.ops.aten.add.Tensor(add_12, add_4);  add_12 = add_4 = None
        mul_19 = torch.ops.aten.mul.Tensor(add_13, 0.5)
        mul_20 = torch.ops.aten.mul.Tensor(add_13, 0.7071067811865476);  add_13 = None
        erf_3 = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_14 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_19, add_14);  mul_19 = add_14 = None
        convolution_5 = torch.ops.aten.convolution.default(mul_21, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg26_1 = None
        add_15 = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_45);  mul_22 = unsqueeze_45 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16 = torch.ops.aten.add.Tensor(mul_23, unsqueeze_47);  mul_23 = unsqueeze_47 = None
        mul_24 = torch.ops.aten.mul.Tensor(add_16, 0.5)
        mul_25 = torch.ops.aten.mul.Tensor(add_16, 0.7071067811865476);  add_16 = None
        erf_4 = torch.ops.aten.erf.default(mul_25);  mul_25 = None
        add_17 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_24, add_17);  mul_24 = add_17 = None
        convolution_6 = torch.ops.aten.convolution.default(mul_26, arg31_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  mul_26 = arg31_1 = None
        add_18 = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_53);  mul_27 = unsqueeze_53 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19 = torch.ops.aten.add.Tensor(mul_28, unsqueeze_55);  mul_28 = unsqueeze_55 = None
        mul_29 = torch.ops.aten.mul.Tensor(add_19, 0.5)
        mul_30 = torch.ops.aten.mul.Tensor(add_19, 0.7071067811865476);  add_19 = None
        erf_5 = torch.ops.aten.erf.default(mul_30);  mul_30 = None
        add_20 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_29, add_20);  mul_29 = add_20 = None
        convolution_7 = torch.ops.aten.convolution.default(mul_31, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_31 = arg36_1 = None
        add_21 = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_61);  mul_32 = unsqueeze_61 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_22 = torch.ops.aten.add.Tensor(mul_33, unsqueeze_63);  mul_33 = unsqueeze_63 = None
        add_23 = torch.ops.aten.add.Tensor(add_22, mul_21);  add_22 = mul_21 = None
        mul_34 = torch.ops.aten.mul.Tensor(add_23, 0.5)
        mul_35 = torch.ops.aten.mul.Tensor(add_23, 0.7071067811865476);  add_23 = None
        erf_6 = torch.ops.aten.erf.default(mul_35);  mul_35 = None
        add_24 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_34, add_24);  mul_34 = add_24 = None
        convolution_8 = torch.ops.aten.convolution.default(mul_36, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_36 = arg41_1 = None
        add_25 = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_69);  mul_37 = unsqueeze_69 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_26 = torch.ops.aten.add.Tensor(mul_38, unsqueeze_71);  mul_38 = unsqueeze_71 = None
        mul_39 = torch.ops.aten.mul.Tensor(add_26, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(add_26, 0.7071067811865476);  add_26 = None
        erf_7 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_27 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_27);  mul_39 = add_27 = None
        convolution_9 = torch.ops.aten.convolution.default(mul_41, arg46_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  mul_41 = arg46_1 = None
        add_28 = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_77);  mul_42 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_29 = torch.ops.aten.add.Tensor(mul_43, unsqueeze_79);  mul_43 = unsqueeze_79 = None
        mul_44 = torch.ops.aten.mul.Tensor(add_29, 0.5)
        mul_45 = torch.ops.aten.mul.Tensor(add_29, 0.7071067811865476);  add_29 = None
        erf_8 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_30 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_44, add_30);  mul_44 = add_30 = None
        convolution_10 = torch.ops.aten.convolution.default(mul_46, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_46 = arg51_1 = None
        add_31 = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_85);  mul_47 = unsqueeze_85 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_32 = torch.ops.aten.add.Tensor(mul_48, unsqueeze_87);  mul_48 = unsqueeze_87 = None
        permute = torch.ops.aten.permute.default(add_32, [0, 2, 3, 1]);  add_32 = None
        view = torch.ops.aten.view.default(permute, [1, 4, 7, 4, 7, 128])
        permute_1 = torch.ops.aten.permute.default(view, [0, 1, 3, 2, 4, 5]);  view = None
        clone = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_1 = torch.ops.aten.view.default(clone, [16, 49, 128]);  clone = None
        var_mean = torch.ops.aten.var_mean.correction(view_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_33 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        sub_11 = torch.ops.aten.sub.Tensor(view_1, getitem_1);  view_1 = getitem_1 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg57_1);  mul_49 = arg57_1 = None
        add_34 = torch.ops.aten.add.Tensor(mul_50, arg58_1);  mul_50 = arg58_1 = None
        view_2 = torch.ops.aten.view.default(add_34, [784, 128]);  add_34 = None
        permute_2 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm = torch.ops.aten.addmm.default(arg60_1, view_2, permute_2);  arg60_1 = view_2 = permute_2 = None
        view_3 = torch.ops.aten.view.default(addmm, [16, 49, 384]);  addmm = None
        view_4 = torch.ops.aten.view.default(view_3, [16, 49, 4, -1]);  view_3 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view_4, [32, 32, 32], 3);  view_4 = None
        getitem_2 = split_with_sizes[0]
        getitem_3 = split_with_sizes[1]
        getitem_4 = split_with_sizes[2];  split_with_sizes = None
        permute_3 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        permute_4 = torch.ops.aten.permute.default(getitem_3, [0, 2, 1, 3]);  getitem_3 = None
        permute_5 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(arg56_1, [0, 7], 0.0);  arg56_1 = None
        slice_1 = torch.ops.aten.slice.Tensor(constant_pad_nd, -1, 0, 49);  constant_pad_nd = None
        expand = torch.ops.aten.expand.default(slice_1, [16, 4, 49, 49]);  slice_1 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_3, permute_4, permute_5, expand, False);  permute_3 = permute_4 = permute_5 = expand = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_5 = torch.ops.aten.view.default(permute_6, [16, 49, 128]);  permute_6 = None
        view_6 = torch.ops.aten.view.default(view_5, [784, 128]);  view_5 = None
        permute_7 = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg62_1, view_6, permute_7);  arg62_1 = view_6 = permute_7 = None
        view_7 = torch.ops.aten.view.default(addmm_1, [16, 49, 128]);  addmm_1 = None
        view_8 = torch.ops.aten.view.default(view_7, [1, 4, 4, 7, 7, 128]);  view_7 = None
        permute_8 = torch.ops.aten.permute.default(view_8, [0, 1, 3, 2, 4, 5]);  view_8 = None
        clone_1 = torch.ops.aten.clone.default(permute_8, memory_format = torch.contiguous_format);  permute_8 = None
        view_9 = torch.ops.aten.view.default(clone_1, [1, 28, 28, 128]);  clone_1 = None
        add_35 = torch.ops.aten.add.Tensor(permute, view_9);  permute = view_9 = None
        permute_9 = torch.ops.aten.permute.default(add_35, [0, 3, 1, 2]);  add_35 = None
        convolution_11 = torch.ops.aten.convolution.default(permute_9, arg63_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  permute_9 = arg63_1 = None
        add_36 = torch.ops.aten.add.Tensor(arg65_1, 1e-05);  arg65_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_91);  sub_12 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_93);  mul_51 = unsqueeze_93 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_37 = torch.ops.aten.add.Tensor(mul_52, unsqueeze_95);  mul_52 = unsqueeze_95 = None
        view_10 = torch.ops.aten.view.default(add_37, [1, 128, 784]);  add_37 = None
        permute_10 = torch.ops.aten.permute.default(view_10, [0, 2, 1]);  view_10 = None
        clone_2 = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_2, [2], correction = 0, keepdim = True)
        getitem_9 = var_mean_1[0]
        getitem_10 = var_mean_1[1];  var_mean_1 = None
        add_38 = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        sub_13 = torch.ops.aten.sub.Tensor(clone_2, getitem_10);  clone_2 = getitem_10 = None
        mul_53 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_53, arg68_1);  mul_53 = arg68_1 = None
        add_39 = torch.ops.aten.add.Tensor(mul_54, arg69_1);  mul_54 = arg69_1 = None
        view_11 = torch.ops.aten.view.default(add_39, [784, 128]);  add_39 = None
        permute_11 = torch.ops.aten.permute.default(arg70_1, [1, 0]);  arg70_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg71_1, view_11, permute_11);  arg71_1 = view_11 = permute_11 = None
        view_12 = torch.ops.aten.view.default(addmm_2, [1, 784, 512]);  addmm_2 = None
        mul_55 = torch.ops.aten.mul.Tensor(view_12, 0.5)
        mul_56 = torch.ops.aten.mul.Tensor(view_12, 0.7071067811865476);  view_12 = None
        erf_9 = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_40 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_55, add_40);  mul_55 = add_40 = None
        view_13 = torch.ops.aten.view.default(mul_57, [784, 512]);  mul_57 = None
        permute_12 = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg73_1, view_13, permute_12);  arg73_1 = view_13 = permute_12 = None
        view_14 = torch.ops.aten.view.default(addmm_3, [1, 784, 128]);  addmm_3 = None
        add_41 = torch.ops.aten.add.Tensor(permute_10, view_14);  permute_10 = view_14 = None
        view_15 = torch.ops.aten.view.default(add_41, [1, 28, 28, 128]);  add_41 = None
        view_16 = torch.ops.aten.view.default(view_15, [1, 4, 7, 4, 7, 128])
        permute_13 = torch.ops.aten.permute.default(view_16, [0, 1, 3, 2, 4, 5]);  view_16 = None
        clone_3 = torch.ops.aten.clone.default(permute_13, memory_format = torch.contiguous_format);  permute_13 = None
        view_17 = torch.ops.aten.view.default(clone_3, [16, 49, 128]);  clone_3 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(view_17, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_14 = torch.ops.aten.sub.Tensor(view_17, getitem_12);  view_17 = getitem_12 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg75_1);  mul_58 = arg75_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_59, arg76_1);  mul_59 = arg76_1 = None
        view_18 = torch.ops.aten.view.default(add_43, [784, 128]);  add_43 = None
        permute_14 = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg78_1, view_18, permute_14);  arg78_1 = view_18 = permute_14 = None
        view_19 = torch.ops.aten.view.default(addmm_4, [16, 49, 384]);  addmm_4 = None
        view_20 = torch.ops.aten.view.default(view_19, [16, 49, 4, -1]);  view_19 = None
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(view_20, [32, 32, 32], 3);  view_20 = None
        getitem_13 = split_with_sizes_1[0]
        getitem_14 = split_with_sizes_1[1]
        getitem_15 = split_with_sizes_1[2];  split_with_sizes_1 = None
        permute_15 = torch.ops.aten.permute.default(getitem_13, [0, 2, 1, 3]);  getitem_13 = None
        permute_16 = torch.ops.aten.permute.default(getitem_14, [0, 2, 1, 3]);  getitem_14 = None
        permute_17 = torch.ops.aten.permute.default(getitem_15, [0, 2, 1, 3]);  getitem_15 = None
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(arg74_1, [0, 7], 0.0);  arg74_1 = None
        slice_2 = torch.ops.aten.slice.Tensor(constant_pad_nd_1, -1, 0, 49);  constant_pad_nd_1 = None
        expand_1 = torch.ops.aten.expand.default(slice_2, [16, 4, 49, 49]);  slice_2 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_15, permute_16, permute_17, expand_1, False);  permute_15 = permute_16 = permute_17 = expand_1 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_18 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_21 = torch.ops.aten.view.default(permute_18, [16, 49, 128]);  permute_18 = None
        view_22 = torch.ops.aten.view.default(view_21, [784, 128]);  view_21 = None
        permute_19 = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg80_1, view_22, permute_19);  arg80_1 = view_22 = permute_19 = None
        view_23 = torch.ops.aten.view.default(addmm_5, [16, 49, 128]);  addmm_5 = None
        view_24 = torch.ops.aten.view.default(view_23, [1, 4, 4, 7, 7, 128]);  view_23 = None
        permute_20 = torch.ops.aten.permute.default(view_24, [0, 1, 3, 2, 4, 5]);  view_24 = None
        clone_4 = torch.ops.aten.clone.default(permute_20, memory_format = torch.contiguous_format);  permute_20 = None
        view_25 = torch.ops.aten.view.default(clone_4, [1, 28, 28, 128]);  clone_4 = None
        add_44 = torch.ops.aten.add.Tensor(view_15, view_25);  view_15 = view_25 = None
        permute_21 = torch.ops.aten.permute.default(add_44, [0, 3, 1, 2]);  add_44 = None
        convolution_12 = torch.ops.aten.convolution.default(permute_21, arg81_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  permute_21 = arg81_1 = None
        add_45 = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        mul_60 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_99);  sub_15 = unsqueeze_99 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_101);  mul_60 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_46 = torch.ops.aten.add.Tensor(mul_61, unsqueeze_103);  mul_61 = unsqueeze_103 = None
        view_26 = torch.ops.aten.view.default(add_46, [1, 128, 784]);  add_46 = None
        permute_22 = torch.ops.aten.permute.default(view_26, [0, 2, 1]);  view_26 = None
        clone_5 = torch.ops.aten.clone.default(permute_22, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_5, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_3[0]
        getitem_21 = var_mean_3[1];  var_mean_3 = None
        add_47 = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        sub_16 = torch.ops.aten.sub.Tensor(clone_5, getitem_21);  clone_5 = getitem_21 = None
        mul_62 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_62, arg86_1);  mul_62 = arg86_1 = None
        add_48 = torch.ops.aten.add.Tensor(mul_63, arg87_1);  mul_63 = arg87_1 = None
        view_27 = torch.ops.aten.view.default(add_48, [784, 128]);  add_48 = None
        permute_23 = torch.ops.aten.permute.default(arg88_1, [1, 0]);  arg88_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg89_1, view_27, permute_23);  arg89_1 = view_27 = permute_23 = None
        view_28 = torch.ops.aten.view.default(addmm_6, [1, 784, 512]);  addmm_6 = None
        mul_64 = torch.ops.aten.mul.Tensor(view_28, 0.5)
        mul_65 = torch.ops.aten.mul.Tensor(view_28, 0.7071067811865476);  view_28 = None
        erf_10 = torch.ops.aten.erf.default(mul_65);  mul_65 = None
        add_49 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_64, add_49);  mul_64 = add_49 = None
        view_29 = torch.ops.aten.view.default(mul_66, [784, 512]);  mul_66 = None
        permute_24 = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg91_1, view_29, permute_24);  arg91_1 = view_29 = permute_24 = None
        view_30 = torch.ops.aten.view.default(addmm_7, [1, 784, 128]);  addmm_7 = None
        add_50 = torch.ops.aten.add.Tensor(permute_22, view_30);  permute_22 = view_30 = None
        view_31 = torch.ops.aten.view.default(add_50, [1, 28, 28, 128]);  add_50 = None
        permute_25 = torch.ops.aten.permute.default(view_31, [0, 3, 1, 2]);  view_31 = None
        convolution_13 = torch.ops.aten.convolution.default(permute_25, arg92_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_25 = arg92_1 = None
        add_51 = torch.ops.aten.add.Tensor(arg94_1, 1e-05);  arg94_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_107);  sub_17 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_109);  mul_67 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg96_1, -1);  arg96_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_52 = torch.ops.aten.add.Tensor(mul_68, unsqueeze_111);  mul_68 = unsqueeze_111 = None
        mul_69 = torch.ops.aten.mul.Tensor(add_52, 0.5)
        mul_70 = torch.ops.aten.mul.Tensor(add_52, 0.7071067811865476);  add_52 = None
        erf_11 = torch.ops.aten.erf.default(mul_70);  mul_70 = None
        add_53 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_69, add_53);  mul_69 = add_53 = None
        convolution_14 = torch.ops.aten.convolution.default(mul_71, arg97_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 160);  mul_71 = arg97_1 = None
        add_54 = torch.ops.aten.add.Tensor(arg99_1, 1e-05);  arg99_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg98_1, -1);  arg98_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_115);  sub_18 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_117);  mul_72 = unsqueeze_117 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_55 = torch.ops.aten.add.Tensor(mul_73, unsqueeze_119);  mul_73 = unsqueeze_119 = None
        mul_74 = torch.ops.aten.mul.Tensor(add_55, 0.5)
        mul_75 = torch.ops.aten.mul.Tensor(add_55, 0.7071067811865476);  add_55 = None
        erf_12 = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_56 = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_74, add_56);  mul_74 = add_56 = None
        convolution_15 = torch.ops.aten.convolution.default(mul_76, arg102_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_76 = arg102_1 = None
        add_57 = torch.ops.aten.add.Tensor(arg104_1, 1e-05);  arg104_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_123);  sub_19 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_125);  mul_77 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_58 = torch.ops.aten.add.Tensor(mul_78, unsqueeze_127);  mul_78 = unsqueeze_127 = None
        permute_26 = torch.ops.aten.permute.default(add_58, [0, 2, 3, 1]);  add_58 = None
        view_32 = torch.ops.aten.view.default(permute_26, [1, 196, 160])
        clone_6 = torch.ops.aten.clone.default(view_32, memory_format = torch.contiguous_format);  view_32 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_6, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_59 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        sub_20 = torch.ops.aten.sub.Tensor(clone_6, getitem_23);  clone_6 = getitem_23 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, arg108_1);  mul_79 = arg108_1 = None
        add_60 = torch.ops.aten.add.Tensor(mul_80, arg109_1);  mul_80 = arg109_1 = None
        view_33 = torch.ops.aten.view.default(add_60, [196, 160]);  add_60 = None
        permute_27 = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg111_1, view_33, permute_27);  arg111_1 = view_33 = permute_27 = None
        view_34 = torch.ops.aten.view.default(addmm_8, [1, 196, 480]);  addmm_8 = None
        view_35 = torch.ops.aten.view.default(view_34, [1, 196, 5, -1]);  view_34 = None
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(view_35, [32, 32, 32], 3);  view_35 = None
        getitem_24 = split_with_sizes_2[0]
        getitem_25 = split_with_sizes_2[1]
        getitem_26 = split_with_sizes_2[2];  split_with_sizes_2 = None
        permute_28 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        permute_29 = torch.ops.aten.permute.default(getitem_25, [0, 2, 1, 3]);  getitem_25 = None
        permute_30 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(arg107_1, [0, 4], 0.0);  arg107_1 = None
        slice_3 = torch.ops.aten.slice.Tensor(constant_pad_nd_2, -1, 0, 196);  constant_pad_nd_2 = None
        expand_2 = torch.ops.aten.expand.default(slice_3, [1, 5, 196, 196]);  slice_3 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_28, permute_29, permute_30, expand_2, False);  permute_28 = permute_29 = permute_30 = expand_2 = None
        getitem_27 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_31 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_36 = torch.ops.aten.view.default(permute_31, [1, 196, 160]);  permute_31 = None
        view_37 = torch.ops.aten.view.default(view_36, [196, 160]);  view_36 = None
        permute_32 = torch.ops.aten.permute.default(arg112_1, [1, 0]);  arg112_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg113_1, view_37, permute_32);  arg113_1 = view_37 = permute_32 = None
        view_38 = torch.ops.aten.view.default(addmm_9, [1, 196, 160]);  addmm_9 = None
        view_39 = torch.ops.aten.view.default(view_38, [1, 14, 14, 160]);  view_38 = None
        add_61 = torch.ops.aten.add.Tensor(permute_26, view_39);  permute_26 = view_39 = None
        permute_33 = torch.ops.aten.permute.default(add_61, [0, 3, 1, 2]);  add_61 = None
        convolution_16 = torch.ops.aten.convolution.default(permute_33, arg114_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_33 = arg114_1 = None
        add_62 = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        mul_81 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_131);  sub_21 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_133);  mul_81 = unsqueeze_133 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_63 = torch.ops.aten.add.Tensor(mul_82, unsqueeze_135);  mul_82 = unsqueeze_135 = None
        view_40 = torch.ops.aten.view.default(add_63, [1, 160, 196]);  add_63 = None
        permute_34 = torch.ops.aten.permute.default(view_40, [0, 2, 1]);  view_40 = None
        clone_7 = torch.ops.aten.clone.default(permute_34, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_7, [2], correction = 0, keepdim = True)
        getitem_31 = var_mean_5[0]
        getitem_32 = var_mean_5[1];  var_mean_5 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_31, 1e-05);  getitem_31 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_22 = torch.ops.aten.sub.Tensor(clone_7, getitem_32);  clone_7 = getitem_32 = None
        mul_83 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_83, arg119_1);  mul_83 = arg119_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_84, arg120_1);  mul_84 = arg120_1 = None
        view_41 = torch.ops.aten.view.default(add_65, [196, 160]);  add_65 = None
        permute_35 = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg122_1, view_41, permute_35);  arg122_1 = view_41 = permute_35 = None
        view_42 = torch.ops.aten.view.default(addmm_10, [1, 196, 640]);  addmm_10 = None
        mul_85 = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_86 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_13 = torch.ops.aten.erf.default(mul_86);  mul_86 = None
        add_66 = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_85, add_66);  mul_85 = add_66 = None
        view_43 = torch.ops.aten.view.default(mul_87, [196, 640]);  mul_87 = None
        permute_36 = torch.ops.aten.permute.default(arg123_1, [1, 0]);  arg123_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg124_1, view_43, permute_36);  arg124_1 = view_43 = permute_36 = None
        view_44 = torch.ops.aten.view.default(addmm_11, [1, 196, 160]);  addmm_11 = None
        add_67 = torch.ops.aten.add.Tensor(permute_34, view_44);  permute_34 = view_44 = None
        view_45 = torch.ops.aten.view.default(add_67, [1, 14, 14, 160]);  add_67 = None
        view_46 = torch.ops.aten.view.default(view_45, [1, 196, 160])
        clone_8 = torch.ops.aten.clone.default(view_46, memory_format = torch.contiguous_format);  view_46 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_8, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_68 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        sub_23 = torch.ops.aten.sub.Tensor(clone_8, getitem_34);  clone_8 = getitem_34 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, arg126_1);  mul_88 = arg126_1 = None
        add_69 = torch.ops.aten.add.Tensor(mul_89, arg127_1);  mul_89 = arg127_1 = None
        view_47 = torch.ops.aten.view.default(add_69, [196, 160]);  add_69 = None
        permute_37 = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg129_1, view_47, permute_37);  arg129_1 = view_47 = permute_37 = None
        view_48 = torch.ops.aten.view.default(addmm_12, [1, 196, 480]);  addmm_12 = None
        view_49 = torch.ops.aten.view.default(view_48, [1, 196, 5, -1]);  view_48 = None
        split_with_sizes_3 = torch.ops.aten.split_with_sizes.default(view_49, [32, 32, 32], 3);  view_49 = None
        getitem_35 = split_with_sizes_3[0]
        getitem_36 = split_with_sizes_3[1]
        getitem_37 = split_with_sizes_3[2];  split_with_sizes_3 = None
        permute_38 = torch.ops.aten.permute.default(getitem_35, [0, 2, 1, 3]);  getitem_35 = None
        permute_39 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        permute_40 = torch.ops.aten.permute.default(getitem_37, [0, 2, 1, 3]);  getitem_37 = None
        constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(arg125_1, [0, 4], 0.0);  arg125_1 = None
        slice_4 = torch.ops.aten.slice.Tensor(constant_pad_nd_3, -1, 0, 196);  constant_pad_nd_3 = None
        expand_3 = torch.ops.aten.expand.default(slice_4, [1, 5, 196, 196]);  slice_4 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_38, permute_39, permute_40, expand_3, False);  permute_38 = permute_39 = permute_40 = expand_3 = None
        getitem_38 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_41 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_50 = torch.ops.aten.view.default(permute_41, [1, 196, 160]);  permute_41 = None
        view_51 = torch.ops.aten.view.default(view_50, [196, 160]);  view_50 = None
        permute_42 = torch.ops.aten.permute.default(arg130_1, [1, 0]);  arg130_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg131_1, view_51, permute_42);  arg131_1 = view_51 = permute_42 = None
        view_52 = torch.ops.aten.view.default(addmm_13, [1, 196, 160]);  addmm_13 = None
        view_53 = torch.ops.aten.view.default(view_52, [1, 14, 14, 160]);  view_52 = None
        add_70 = torch.ops.aten.add.Tensor(view_45, view_53);  view_45 = view_53 = None
        permute_43 = torch.ops.aten.permute.default(add_70, [0, 3, 1, 2]);  add_70 = None
        convolution_17 = torch.ops.aten.convolution.default(permute_43, arg132_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_43 = arg132_1 = None
        add_71 = torch.ops.aten.add.Tensor(arg134_1, 1e-05);  arg134_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_139);  sub_24 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_141);  mul_90 = unsqueeze_141 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_72 = torch.ops.aten.add.Tensor(mul_91, unsqueeze_143);  mul_91 = unsqueeze_143 = None
        view_54 = torch.ops.aten.view.default(add_72, [1, 160, 196]);  add_72 = None
        permute_44 = torch.ops.aten.permute.default(view_54, [0, 2, 1]);  view_54 = None
        clone_9 = torch.ops.aten.clone.default(permute_44, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_9, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_7[0]
        getitem_43 = var_mean_7[1];  var_mean_7 = None
        add_73 = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        sub_25 = torch.ops.aten.sub.Tensor(clone_9, getitem_43);  clone_9 = getitem_43 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = rsqrt_25 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_92, arg137_1);  mul_92 = arg137_1 = None
        add_74 = torch.ops.aten.add.Tensor(mul_93, arg138_1);  mul_93 = arg138_1 = None
        view_55 = torch.ops.aten.view.default(add_74, [196, 160]);  add_74 = None
        permute_45 = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg140_1, view_55, permute_45);  arg140_1 = view_55 = permute_45 = None
        view_56 = torch.ops.aten.view.default(addmm_14, [1, 196, 640]);  addmm_14 = None
        mul_94 = torch.ops.aten.mul.Tensor(view_56, 0.5)
        mul_95 = torch.ops.aten.mul.Tensor(view_56, 0.7071067811865476);  view_56 = None
        erf_14 = torch.ops.aten.erf.default(mul_95);  mul_95 = None
        add_75 = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_94, add_75);  mul_94 = add_75 = None
        view_57 = torch.ops.aten.view.default(mul_96, [196, 640]);  mul_96 = None
        permute_46 = torch.ops.aten.permute.default(arg141_1, [1, 0]);  arg141_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg142_1, view_57, permute_46);  arg142_1 = view_57 = permute_46 = None
        view_58 = torch.ops.aten.view.default(addmm_15, [1, 196, 160]);  addmm_15 = None
        add_76 = torch.ops.aten.add.Tensor(permute_44, view_58);  permute_44 = view_58 = None
        view_59 = torch.ops.aten.view.default(add_76, [1, 14, 14, 160]);  add_76 = None
        view_60 = torch.ops.aten.view.default(view_59, [1, 196, 160])
        clone_10 = torch.ops.aten.clone.default(view_60, memory_format = torch.contiguous_format);  view_60 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_10, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_77 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        sub_26 = torch.ops.aten.sub.Tensor(clone_10, getitem_45);  clone_10 = getitem_45 = None
        mul_97 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = rsqrt_26 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_97, arg144_1);  mul_97 = arg144_1 = None
        add_78 = torch.ops.aten.add.Tensor(mul_98, arg145_1);  mul_98 = arg145_1 = None
        view_61 = torch.ops.aten.view.default(add_78, [196, 160]);  add_78 = None
        permute_47 = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg147_1, view_61, permute_47);  arg147_1 = view_61 = permute_47 = None
        view_62 = torch.ops.aten.view.default(addmm_16, [1, 196, 480]);  addmm_16 = None
        view_63 = torch.ops.aten.view.default(view_62, [1, 196, 5, -1]);  view_62 = None
        split_with_sizes_4 = torch.ops.aten.split_with_sizes.default(view_63, [32, 32, 32], 3);  view_63 = None
        getitem_46 = split_with_sizes_4[0]
        getitem_47 = split_with_sizes_4[1]
        getitem_48 = split_with_sizes_4[2];  split_with_sizes_4 = None
        permute_48 = torch.ops.aten.permute.default(getitem_46, [0, 2, 1, 3]);  getitem_46 = None
        permute_49 = torch.ops.aten.permute.default(getitem_47, [0, 2, 1, 3]);  getitem_47 = None
        permute_50 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        constant_pad_nd_4 = torch.ops.aten.constant_pad_nd.default(arg143_1, [0, 4], 0.0);  arg143_1 = None
        slice_5 = torch.ops.aten.slice.Tensor(constant_pad_nd_4, -1, 0, 196);  constant_pad_nd_4 = None
        expand_4 = torch.ops.aten.expand.default(slice_5, [1, 5, 196, 196]);  slice_5 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_48, permute_49, permute_50, expand_4, False);  permute_48 = permute_49 = permute_50 = expand_4 = None
        getitem_49 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_51 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_64 = torch.ops.aten.view.default(permute_51, [1, 196, 160]);  permute_51 = None
        view_65 = torch.ops.aten.view.default(view_64, [196, 160]);  view_64 = None
        permute_52 = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg149_1, view_65, permute_52);  arg149_1 = view_65 = permute_52 = None
        view_66 = torch.ops.aten.view.default(addmm_17, [1, 196, 160]);  addmm_17 = None
        view_67 = torch.ops.aten.view.default(view_66, [1, 14, 14, 160]);  view_66 = None
        add_79 = torch.ops.aten.add.Tensor(view_59, view_67);  view_59 = view_67 = None
        permute_53 = torch.ops.aten.permute.default(add_79, [0, 3, 1, 2]);  add_79 = None
        convolution_18 = torch.ops.aten.convolution.default(permute_53, arg150_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_53 = arg150_1 = None
        add_80 = torch.ops.aten.add.Tensor(arg152_1, 1e-05);  arg152_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        mul_99 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_147);  sub_27 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_100 = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_149);  mul_99 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_81 = torch.ops.aten.add.Tensor(mul_100, unsqueeze_151);  mul_100 = unsqueeze_151 = None
        view_68 = torch.ops.aten.view.default(add_81, [1, 160, 196]);  add_81 = None
        permute_54 = torch.ops.aten.permute.default(view_68, [0, 2, 1]);  view_68 = None
        clone_11 = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_53 = var_mean_9[0]
        getitem_54 = var_mean_9[1];  var_mean_9 = None
        add_82 = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        sub_28 = torch.ops.aten.sub.Tensor(clone_11, getitem_54);  clone_11 = getitem_54 = None
        mul_101 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_102 = torch.ops.aten.mul.Tensor(mul_101, arg155_1);  mul_101 = arg155_1 = None
        add_83 = torch.ops.aten.add.Tensor(mul_102, arg156_1);  mul_102 = arg156_1 = None
        view_69 = torch.ops.aten.view.default(add_83, [196, 160]);  add_83 = None
        permute_55 = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg158_1, view_69, permute_55);  arg158_1 = view_69 = permute_55 = None
        view_70 = torch.ops.aten.view.default(addmm_18, [1, 196, 640]);  addmm_18 = None
        mul_103 = torch.ops.aten.mul.Tensor(view_70, 0.5)
        mul_104 = torch.ops.aten.mul.Tensor(view_70, 0.7071067811865476);  view_70 = None
        erf_15 = torch.ops.aten.erf.default(mul_104);  mul_104 = None
        add_84 = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_103, add_84);  mul_103 = add_84 = None
        view_71 = torch.ops.aten.view.default(mul_105, [196, 640]);  mul_105 = None
        permute_56 = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg160_1, view_71, permute_56);  arg160_1 = view_71 = permute_56 = None
        view_72 = torch.ops.aten.view.default(addmm_19, [1, 196, 160]);  addmm_19 = None
        add_85 = torch.ops.aten.add.Tensor(permute_54, view_72);  permute_54 = view_72 = None
        view_73 = torch.ops.aten.view.default(add_85, [1, 14, 14, 160]);  add_85 = None
        view_74 = torch.ops.aten.view.default(view_73, [1, 196, 160])
        clone_12 = torch.ops.aten.clone.default(view_74, memory_format = torch.contiguous_format);  view_74 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_86 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        sub_29 = torch.ops.aten.sub.Tensor(clone_12, getitem_56);  clone_12 = getitem_56 = None
        mul_106 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_107 = torch.ops.aten.mul.Tensor(mul_106, arg162_1);  mul_106 = arg162_1 = None
        add_87 = torch.ops.aten.add.Tensor(mul_107, arg163_1);  mul_107 = arg163_1 = None
        view_75 = torch.ops.aten.view.default(add_87, [196, 160]);  add_87 = None
        permute_57 = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg165_1, view_75, permute_57);  arg165_1 = view_75 = permute_57 = None
        view_76 = torch.ops.aten.view.default(addmm_20, [1, 196, 480]);  addmm_20 = None
        view_77 = torch.ops.aten.view.default(view_76, [1, 196, 5, -1]);  view_76 = None
        split_with_sizes_5 = torch.ops.aten.split_with_sizes.default(view_77, [32, 32, 32], 3);  view_77 = None
        getitem_57 = split_with_sizes_5[0]
        getitem_58 = split_with_sizes_5[1]
        getitem_59 = split_with_sizes_5[2];  split_with_sizes_5 = None
        permute_58 = torch.ops.aten.permute.default(getitem_57, [0, 2, 1, 3]);  getitem_57 = None
        permute_59 = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None
        permute_60 = torch.ops.aten.permute.default(getitem_59, [0, 2, 1, 3]);  getitem_59 = None
        constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(arg161_1, [0, 4], 0.0);  arg161_1 = None
        slice_6 = torch.ops.aten.slice.Tensor(constant_pad_nd_5, -1, 0, 196);  constant_pad_nd_5 = None
        expand_5 = torch.ops.aten.expand.default(slice_6, [1, 5, 196, 196]);  slice_6 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_58, permute_59, permute_60, expand_5, False);  permute_58 = permute_59 = permute_60 = expand_5 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_61 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_78 = torch.ops.aten.view.default(permute_61, [1, 196, 160]);  permute_61 = None
        view_79 = torch.ops.aten.view.default(view_78, [196, 160]);  view_78 = None
        permute_62 = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg167_1, view_79, permute_62);  arg167_1 = view_79 = permute_62 = None
        view_80 = torch.ops.aten.view.default(addmm_21, [1, 196, 160]);  addmm_21 = None
        view_81 = torch.ops.aten.view.default(view_80, [1, 14, 14, 160]);  view_80 = None
        add_88 = torch.ops.aten.add.Tensor(view_73, view_81);  view_73 = view_81 = None
        permute_63 = torch.ops.aten.permute.default(add_88, [0, 3, 1, 2]);  add_88 = None
        convolution_19 = torch.ops.aten.convolution.default(permute_63, arg168_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_63 = arg168_1 = None
        add_89 = torch.ops.aten.add.Tensor(arg170_1, 1e-05);  arg170_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_153);  convolution_19 = unsqueeze_153 = None
        mul_108 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_155);  sub_30 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_157);  mul_108 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_90 = torch.ops.aten.add.Tensor(mul_109, unsqueeze_159);  mul_109 = unsqueeze_159 = None
        view_82 = torch.ops.aten.view.default(add_90, [1, 160, 196]);  add_90 = None
        permute_64 = torch.ops.aten.permute.default(view_82, [0, 2, 1]);  view_82 = None
        clone_13 = torch.ops.aten.clone.default(permute_64, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_13, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_11[0]
        getitem_65 = var_mean_11[1];  var_mean_11 = None
        add_91 = torch.ops.aten.add.Tensor(getitem_64, 1e-05);  getitem_64 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        sub_31 = torch.ops.aten.sub.Tensor(clone_13, getitem_65);  clone_13 = getitem_65 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = rsqrt_31 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, arg173_1);  mul_110 = arg173_1 = None
        add_92 = torch.ops.aten.add.Tensor(mul_111, arg174_1);  mul_111 = arg174_1 = None
        view_83 = torch.ops.aten.view.default(add_92, [196, 160]);  add_92 = None
        permute_65 = torch.ops.aten.permute.default(arg175_1, [1, 0]);  arg175_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg176_1, view_83, permute_65);  arg176_1 = view_83 = permute_65 = None
        view_84 = torch.ops.aten.view.default(addmm_22, [1, 196, 640]);  addmm_22 = None
        mul_112 = torch.ops.aten.mul.Tensor(view_84, 0.5)
        mul_113 = torch.ops.aten.mul.Tensor(view_84, 0.7071067811865476);  view_84 = None
        erf_16 = torch.ops.aten.erf.default(mul_113);  mul_113 = None
        add_93 = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_114 = torch.ops.aten.mul.Tensor(mul_112, add_93);  mul_112 = add_93 = None
        view_85 = torch.ops.aten.view.default(mul_114, [196, 640]);  mul_114 = None
        permute_66 = torch.ops.aten.permute.default(arg177_1, [1, 0]);  arg177_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg178_1, view_85, permute_66);  arg178_1 = view_85 = permute_66 = None
        view_86 = torch.ops.aten.view.default(addmm_23, [1, 196, 160]);  addmm_23 = None
        add_94 = torch.ops.aten.add.Tensor(permute_64, view_86);  permute_64 = view_86 = None
        view_87 = torch.ops.aten.view.default(add_94, [1, 14, 14, 160]);  add_94 = None
        view_88 = torch.ops.aten.view.default(view_87, [1, 196, 160])
        clone_14 = torch.ops.aten.clone.default(view_88, memory_format = torch.contiguous_format);  view_88 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_14, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_95 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        sub_32 = torch.ops.aten.sub.Tensor(clone_14, getitem_67);  clone_14 = getitem_67 = None
        mul_115 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_32);  sub_32 = rsqrt_32 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_115, arg180_1);  mul_115 = arg180_1 = None
        add_96 = torch.ops.aten.add.Tensor(mul_116, arg181_1);  mul_116 = arg181_1 = None
        view_89 = torch.ops.aten.view.default(add_96, [196, 160]);  add_96 = None
        permute_67 = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg183_1, view_89, permute_67);  arg183_1 = view_89 = permute_67 = None
        view_90 = torch.ops.aten.view.default(addmm_24, [1, 196, 480]);  addmm_24 = None
        view_91 = torch.ops.aten.view.default(view_90, [1, 196, 5, -1]);  view_90 = None
        split_with_sizes_6 = torch.ops.aten.split_with_sizes.default(view_91, [32, 32, 32], 3);  view_91 = None
        getitem_68 = split_with_sizes_6[0]
        getitem_69 = split_with_sizes_6[1]
        getitem_70 = split_with_sizes_6[2];  split_with_sizes_6 = None
        permute_68 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        permute_69 = torch.ops.aten.permute.default(getitem_69, [0, 2, 1, 3]);  getitem_69 = None
        permute_70 = torch.ops.aten.permute.default(getitem_70, [0, 2, 1, 3]);  getitem_70 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(arg179_1, [0, 4], 0.0);  arg179_1 = None
        slice_7 = torch.ops.aten.slice.Tensor(constant_pad_nd_6, -1, 0, 196);  constant_pad_nd_6 = None
        expand_6 = torch.ops.aten.expand.default(slice_7, [1, 5, 196, 196]);  slice_7 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_68, permute_69, permute_70, expand_6, False);  permute_68 = permute_69 = permute_70 = expand_6 = None
        getitem_71 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_71 = torch.ops.aten.permute.default(getitem_71, [0, 2, 1, 3]);  getitem_71 = None
        view_92 = torch.ops.aten.view.default(permute_71, [1, 196, 160]);  permute_71 = None
        view_93 = torch.ops.aten.view.default(view_92, [196, 160]);  view_92 = None
        permute_72 = torch.ops.aten.permute.default(arg184_1, [1, 0]);  arg184_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg185_1, view_93, permute_72);  arg185_1 = view_93 = permute_72 = None
        view_94 = torch.ops.aten.view.default(addmm_25, [1, 196, 160]);  addmm_25 = None
        view_95 = torch.ops.aten.view.default(view_94, [1, 14, 14, 160]);  view_94 = None
        add_97 = torch.ops.aten.add.Tensor(view_87, view_95);  view_87 = view_95 = None
        permute_73 = torch.ops.aten.permute.default(add_97, [0, 3, 1, 2]);  add_97 = None
        convolution_20 = torch.ops.aten.convolution.default(permute_73, arg186_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_73 = arg186_1 = None
        add_98 = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_161);  convolution_20 = unsqueeze_161 = None
        mul_117 = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_163);  sub_33 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_118 = torch.ops.aten.mul.Tensor(mul_117, unsqueeze_165);  mul_117 = unsqueeze_165 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_99 = torch.ops.aten.add.Tensor(mul_118, unsqueeze_167);  mul_118 = unsqueeze_167 = None
        view_96 = torch.ops.aten.view.default(add_99, [1, 160, 196]);  add_99 = None
        permute_74 = torch.ops.aten.permute.default(view_96, [0, 2, 1]);  view_96 = None
        clone_15 = torch.ops.aten.clone.default(permute_74, memory_format = torch.contiguous_format)
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_75 = var_mean_13[0]
        getitem_76 = var_mean_13[1];  var_mean_13 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_75, 1e-05);  getitem_75 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_34 = torch.ops.aten.sub.Tensor(clone_15, getitem_76);  clone_15 = getitem_76 = None
        mul_119 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = rsqrt_34 = None
        mul_120 = torch.ops.aten.mul.Tensor(mul_119, arg191_1);  mul_119 = arg191_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_120, arg192_1);  mul_120 = arg192_1 = None
        view_97 = torch.ops.aten.view.default(add_101, [196, 160]);  add_101 = None
        permute_75 = torch.ops.aten.permute.default(arg193_1, [1, 0]);  arg193_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg194_1, view_97, permute_75);  arg194_1 = view_97 = permute_75 = None
        view_98 = torch.ops.aten.view.default(addmm_26, [1, 196, 640]);  addmm_26 = None
        mul_121 = torch.ops.aten.mul.Tensor(view_98, 0.5)
        mul_122 = torch.ops.aten.mul.Tensor(view_98, 0.7071067811865476);  view_98 = None
        erf_17 = torch.ops.aten.erf.default(mul_122);  mul_122 = None
        add_102 = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_121, add_102);  mul_121 = add_102 = None
        view_99 = torch.ops.aten.view.default(mul_123, [196, 640]);  mul_123 = None
        permute_76 = torch.ops.aten.permute.default(arg195_1, [1, 0]);  arg195_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg196_1, view_99, permute_76);  arg196_1 = view_99 = permute_76 = None
        view_100 = torch.ops.aten.view.default(addmm_27, [1, 196, 160]);  addmm_27 = None
        add_103 = torch.ops.aten.add.Tensor(permute_74, view_100);  permute_74 = view_100 = None
        view_101 = torch.ops.aten.view.default(add_103, [1, 14, 14, 160]);  add_103 = None
        view_102 = torch.ops.aten.view.default(view_101, [1, 196, 160])
        clone_16 = torch.ops.aten.clone.default(view_102, memory_format = torch.contiguous_format);  view_102 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_77 = var_mean_14[0]
        getitem_78 = var_mean_14[1];  var_mean_14 = None
        add_104 = torch.ops.aten.add.Tensor(getitem_77, 1e-05);  getitem_77 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        sub_35 = torch.ops.aten.sub.Tensor(clone_16, getitem_78);  clone_16 = getitem_78 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_35);  sub_35 = rsqrt_35 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, arg198_1);  mul_124 = arg198_1 = None
        add_105 = torch.ops.aten.add.Tensor(mul_125, arg199_1);  mul_125 = arg199_1 = None
        view_103 = torch.ops.aten.view.default(add_105, [196, 160]);  add_105 = None
        permute_77 = torch.ops.aten.permute.default(arg200_1, [1, 0]);  arg200_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg201_1, view_103, permute_77);  arg201_1 = view_103 = permute_77 = None
        view_104 = torch.ops.aten.view.default(addmm_28, [1, 196, 480]);  addmm_28 = None
        view_105 = torch.ops.aten.view.default(view_104, [1, 196, 5, -1]);  view_104 = None
        split_with_sizes_7 = torch.ops.aten.split_with_sizes.default(view_105, [32, 32, 32], 3);  view_105 = None
        getitem_79 = split_with_sizes_7[0]
        getitem_80 = split_with_sizes_7[1]
        getitem_81 = split_with_sizes_7[2];  split_with_sizes_7 = None
        permute_78 = torch.ops.aten.permute.default(getitem_79, [0, 2, 1, 3]);  getitem_79 = None
        permute_79 = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None
        permute_80 = torch.ops.aten.permute.default(getitem_81, [0, 2, 1, 3]);  getitem_81 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(arg197_1, [0, 4], 0.0);  arg197_1 = None
        slice_8 = torch.ops.aten.slice.Tensor(constant_pad_nd_7, -1, 0, 196);  constant_pad_nd_7 = None
        expand_7 = torch.ops.aten.expand.default(slice_8, [1, 5, 196, 196]);  slice_8 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_78, permute_79, permute_80, expand_7, False);  permute_78 = permute_79 = permute_80 = expand_7 = None
        getitem_82 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_81 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_106 = torch.ops.aten.view.default(permute_81, [1, 196, 160]);  permute_81 = None
        view_107 = torch.ops.aten.view.default(view_106, [196, 160]);  view_106 = None
        permute_82 = torch.ops.aten.permute.default(arg202_1, [1, 0]);  arg202_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg203_1, view_107, permute_82);  arg203_1 = view_107 = permute_82 = None
        view_108 = torch.ops.aten.view.default(addmm_29, [1, 196, 160]);  addmm_29 = None
        view_109 = torch.ops.aten.view.default(view_108, [1, 14, 14, 160]);  view_108 = None
        add_106 = torch.ops.aten.add.Tensor(view_101, view_109);  view_101 = view_109 = None
        permute_83 = torch.ops.aten.permute.default(add_106, [0, 3, 1, 2]);  add_106 = None
        convolution_21 = torch.ops.aten.convolution.default(permute_83, arg204_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_83 = arg204_1 = None
        add_107 = torch.ops.aten.add.Tensor(arg206_1, 1e-05);  arg206_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_169);  convolution_21 = unsqueeze_169 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_171);  sub_36 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_173);  mul_126 = unsqueeze_173 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_108 = torch.ops.aten.add.Tensor(mul_127, unsqueeze_175);  mul_127 = unsqueeze_175 = None
        view_110 = torch.ops.aten.view.default(add_108, [1, 160, 196]);  add_108 = None
        permute_84 = torch.ops.aten.permute.default(view_110, [0, 2, 1]);  view_110 = None
        clone_17 = torch.ops.aten.clone.default(permute_84, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_17, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_15[0]
        getitem_87 = var_mean_15[1];  var_mean_15 = None
        add_109 = torch.ops.aten.add.Tensor(getitem_86, 1e-05);  getitem_86 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        sub_37 = torch.ops.aten.sub.Tensor(clone_17, getitem_87);  clone_17 = getitem_87 = None
        mul_128 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = rsqrt_37 = None
        mul_129 = torch.ops.aten.mul.Tensor(mul_128, arg209_1);  mul_128 = arg209_1 = None
        add_110 = torch.ops.aten.add.Tensor(mul_129, arg210_1);  mul_129 = arg210_1 = None
        view_111 = torch.ops.aten.view.default(add_110, [196, 160]);  add_110 = None
        permute_85 = torch.ops.aten.permute.default(arg211_1, [1, 0]);  arg211_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg212_1, view_111, permute_85);  arg212_1 = view_111 = permute_85 = None
        view_112 = torch.ops.aten.view.default(addmm_30, [1, 196, 640]);  addmm_30 = None
        mul_130 = torch.ops.aten.mul.Tensor(view_112, 0.5)
        mul_131 = torch.ops.aten.mul.Tensor(view_112, 0.7071067811865476);  view_112 = None
        erf_18 = torch.ops.aten.erf.default(mul_131);  mul_131 = None
        add_111 = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_132 = torch.ops.aten.mul.Tensor(mul_130, add_111);  mul_130 = add_111 = None
        view_113 = torch.ops.aten.view.default(mul_132, [196, 640]);  mul_132 = None
        permute_86 = torch.ops.aten.permute.default(arg213_1, [1, 0]);  arg213_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg214_1, view_113, permute_86);  arg214_1 = view_113 = permute_86 = None
        view_114 = torch.ops.aten.view.default(addmm_31, [1, 196, 160]);  addmm_31 = None
        add_112 = torch.ops.aten.add.Tensor(permute_84, view_114);  permute_84 = view_114 = None
        view_115 = torch.ops.aten.view.default(add_112, [1, 14, 14, 160]);  add_112 = None
        permute_87 = torch.ops.aten.permute.default(view_115, [0, 3, 1, 2]);  view_115 = None
        convolution_22 = torch.ops.aten.convolution.default(permute_87, arg215_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_87 = arg215_1 = None
        add_113 = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_177);  convolution_22 = unsqueeze_177 = None
        mul_133 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_179);  sub_38 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_134 = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_181);  mul_133 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_114 = torch.ops.aten.add.Tensor(mul_134, unsqueeze_183);  mul_134 = unsqueeze_183 = None
        mul_135 = torch.ops.aten.mul.Tensor(add_114, 0.5)
        mul_136 = torch.ops.aten.mul.Tensor(add_114, 0.7071067811865476);  add_114 = None
        erf_19 = torch.ops.aten.erf.default(mul_136);  mul_136 = None
        add_115 = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_137 = torch.ops.aten.mul.Tensor(mul_135, add_115);  mul_135 = add_115 = None
        convolution_23 = torch.ops.aten.convolution.default(mul_137, arg220_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 320);  mul_137 = arg220_1 = None
        add_116 = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_185);  convolution_23 = unsqueeze_185 = None
        mul_138 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_187);  sub_39 = unsqueeze_187 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_139 = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_189);  mul_138 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_117 = torch.ops.aten.add.Tensor(mul_139, unsqueeze_191);  mul_139 = unsqueeze_191 = None
        mul_140 = torch.ops.aten.mul.Tensor(add_117, 0.5)
        mul_141 = torch.ops.aten.mul.Tensor(add_117, 0.7071067811865476);  add_117 = None
        erf_20 = torch.ops.aten.erf.default(mul_141);  mul_141 = None
        add_118 = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_142 = torch.ops.aten.mul.Tensor(mul_140, add_118);  mul_140 = add_118 = None
        convolution_24 = torch.ops.aten.convolution.default(mul_142, arg225_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_142 = arg225_1 = None
        add_119 = torch.ops.aten.add.Tensor(arg227_1, 1e-05);  arg227_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_193);  convolution_24 = unsqueeze_193 = None
        mul_143 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_195);  sub_40 = unsqueeze_195 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_144 = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_197);  mul_143 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_120 = torch.ops.aten.add.Tensor(mul_144, unsqueeze_199);  mul_144 = unsqueeze_199 = None
        permute_88 = torch.ops.aten.permute.default(add_120, [0, 2, 3, 1]);  add_120 = None
        view_116 = torch.ops.aten.view.default(permute_88, [1, 49, 320])
        clone_18 = torch.ops.aten.clone.default(view_116, memory_format = torch.contiguous_format);  view_116 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_18, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_16[0]
        getitem_89 = var_mean_16[1];  var_mean_16 = None
        add_121 = torch.ops.aten.add.Tensor(getitem_88, 1e-05);  getitem_88 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        sub_41 = torch.ops.aten.sub.Tensor(clone_18, getitem_89);  clone_18 = getitem_89 = None
        mul_145 = torch.ops.aten.mul.Tensor(sub_41, rsqrt_41);  sub_41 = rsqrt_41 = None
        mul_146 = torch.ops.aten.mul.Tensor(mul_145, arg231_1);  mul_145 = arg231_1 = None
        add_122 = torch.ops.aten.add.Tensor(mul_146, arg232_1);  mul_146 = arg232_1 = None
        view_117 = torch.ops.aten.view.default(add_122, [49, 320]);  add_122 = None
        permute_89 = torch.ops.aten.permute.default(arg233_1, [1, 0]);  arg233_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg234_1, view_117, permute_89);  arg234_1 = view_117 = permute_89 = None
        view_118 = torch.ops.aten.view.default(addmm_32, [1, 49, 960]);  addmm_32 = None
        view_119 = torch.ops.aten.view.default(view_118, [1, 49, 10, -1]);  view_118 = None
        split_with_sizes_8 = torch.ops.aten.split_with_sizes.default(view_119, [32, 32, 32], 3);  view_119 = None
        getitem_90 = split_with_sizes_8[0]
        getitem_91 = split_with_sizes_8[1]
        getitem_92 = split_with_sizes_8[2];  split_with_sizes_8 = None
        permute_90 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        permute_91 = torch.ops.aten.permute.default(getitem_91, [0, 2, 1, 3]);  getitem_91 = None
        permute_92 = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None
        constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(arg230_1, [0, 7], 0.0);  arg230_1 = None
        slice_9 = torch.ops.aten.slice.Tensor(constant_pad_nd_8, -1, 0, 49);  constant_pad_nd_8 = None
        expand_8 = torch.ops.aten.expand.default(slice_9, [1, 10, 49, 49]);  slice_9 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_90, permute_91, permute_92, expand_8, False);  permute_90 = permute_91 = permute_92 = expand_8 = None
        getitem_93 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_93 = torch.ops.aten.permute.default(getitem_93, [0, 2, 1, 3]);  getitem_93 = None
        view_120 = torch.ops.aten.view.default(permute_93, [1, 49, 320]);  permute_93 = None
        view_121 = torch.ops.aten.view.default(view_120, [49, 320]);  view_120 = None
        permute_94 = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg236_1, view_121, permute_94);  arg236_1 = view_121 = permute_94 = None
        view_122 = torch.ops.aten.view.default(addmm_33, [1, 49, 320]);  addmm_33 = None
        view_123 = torch.ops.aten.view.default(view_122, [1, 7, 7, 320]);  view_122 = None
        add_123 = torch.ops.aten.add.Tensor(permute_88, view_123);  permute_88 = view_123 = None
        permute_95 = torch.ops.aten.permute.default(add_123, [0, 3, 1, 2]);  add_123 = None
        convolution_25 = torch.ops.aten.convolution.default(permute_95, arg237_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 320);  permute_95 = arg237_1 = None
        add_124 = torch.ops.aten.add.Tensor(arg239_1, 1e-05);  arg239_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_201);  convolution_25 = unsqueeze_201 = None
        mul_147 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_203);  sub_42 = unsqueeze_203 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_205);  mul_147 = unsqueeze_205 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_125 = torch.ops.aten.add.Tensor(mul_148, unsqueeze_207);  mul_148 = unsqueeze_207 = None
        view_124 = torch.ops.aten.view.default(add_125, [1, 320, 49]);  add_125 = None
        permute_96 = torch.ops.aten.permute.default(view_124, [0, 2, 1]);  view_124 = None
        clone_19 = torch.ops.aten.clone.default(permute_96, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_19, [2], correction = 0, keepdim = True)
        getitem_97 = var_mean_17[0]
        getitem_98 = var_mean_17[1];  var_mean_17 = None
        add_126 = torch.ops.aten.add.Tensor(getitem_97, 1e-05);  getitem_97 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        sub_43 = torch.ops.aten.sub.Tensor(clone_19, getitem_98);  clone_19 = getitem_98 = None
        mul_149 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = rsqrt_43 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_149, arg242_1);  mul_149 = arg242_1 = None
        add_127 = torch.ops.aten.add.Tensor(mul_150, arg243_1);  mul_150 = arg243_1 = None
        view_125 = torch.ops.aten.view.default(add_127, [49, 320]);  add_127 = None
        permute_97 = torch.ops.aten.permute.default(arg244_1, [1, 0]);  arg244_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg245_1, view_125, permute_97);  arg245_1 = view_125 = permute_97 = None
        view_126 = torch.ops.aten.view.default(addmm_34, [1, 49, 1280]);  addmm_34 = None
        mul_151 = torch.ops.aten.mul.Tensor(view_126, 0.5)
        mul_152 = torch.ops.aten.mul.Tensor(view_126, 0.7071067811865476);  view_126 = None
        erf_21 = torch.ops.aten.erf.default(mul_152);  mul_152 = None
        add_128 = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_153 = torch.ops.aten.mul.Tensor(mul_151, add_128);  mul_151 = add_128 = None
        view_127 = torch.ops.aten.view.default(mul_153, [49, 1280]);  mul_153 = None
        permute_98 = torch.ops.aten.permute.default(arg246_1, [1, 0]);  arg246_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg247_1, view_127, permute_98);  arg247_1 = view_127 = permute_98 = None
        view_128 = torch.ops.aten.view.default(addmm_35, [1, 49, 320]);  addmm_35 = None
        add_129 = torch.ops.aten.add.Tensor(permute_96, view_128);  permute_96 = view_128 = None
        view_129 = torch.ops.aten.view.default(add_129, [1, 7, 7, 320]);  add_129 = None
        view_130 = torch.ops.aten.view.default(view_129, [1, 49, 320])
        clone_20 = torch.ops.aten.clone.default(view_130, memory_format = torch.contiguous_format);  view_130 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_20, [2], correction = 0, keepdim = True)
        getitem_99 = var_mean_18[0]
        getitem_100 = var_mean_18[1];  var_mean_18 = None
        add_130 = torch.ops.aten.add.Tensor(getitem_99, 1e-05);  getitem_99 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_130);  add_130 = None
        sub_44 = torch.ops.aten.sub.Tensor(clone_20, getitem_100);  clone_20 = getitem_100 = None
        mul_154 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_44);  sub_44 = rsqrt_44 = None
        mul_155 = torch.ops.aten.mul.Tensor(mul_154, arg249_1);  mul_154 = arg249_1 = None
        add_131 = torch.ops.aten.add.Tensor(mul_155, arg250_1);  mul_155 = arg250_1 = None
        view_131 = torch.ops.aten.view.default(add_131, [49, 320]);  add_131 = None
        permute_99 = torch.ops.aten.permute.default(arg251_1, [1, 0]);  arg251_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg252_1, view_131, permute_99);  arg252_1 = view_131 = permute_99 = None
        view_132 = torch.ops.aten.view.default(addmm_36, [1, 49, 960]);  addmm_36 = None
        view_133 = torch.ops.aten.view.default(view_132, [1, 49, 10, -1]);  view_132 = None
        split_with_sizes_9 = torch.ops.aten.split_with_sizes.default(view_133, [32, 32, 32], 3);  view_133 = None
        getitem_101 = split_with_sizes_9[0]
        getitem_102 = split_with_sizes_9[1]
        getitem_103 = split_with_sizes_9[2];  split_with_sizes_9 = None
        permute_100 = torch.ops.aten.permute.default(getitem_101, [0, 2, 1, 3]);  getitem_101 = None
        permute_101 = torch.ops.aten.permute.default(getitem_102, [0, 2, 1, 3]);  getitem_102 = None
        permute_102 = torch.ops.aten.permute.default(getitem_103, [0, 2, 1, 3]);  getitem_103 = None
        constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(arg248_1, [0, 7], 0.0);  arg248_1 = None
        slice_10 = torch.ops.aten.slice.Tensor(constant_pad_nd_9, -1, 0, 49);  constant_pad_nd_9 = None
        expand_9 = torch.ops.aten.expand.default(slice_10, [1, 10, 49, 49]);  slice_10 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_100, permute_101, permute_102, expand_9, False);  permute_100 = permute_101 = permute_102 = expand_9 = None
        getitem_104 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_103 = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_134 = torch.ops.aten.view.default(permute_103, [1, 49, 320]);  permute_103 = None
        view_135 = torch.ops.aten.view.default(view_134, [49, 320]);  view_134 = None
        permute_104 = torch.ops.aten.permute.default(arg253_1, [1, 0]);  arg253_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg254_1, view_135, permute_104);  arg254_1 = view_135 = permute_104 = None
        view_136 = torch.ops.aten.view.default(addmm_37, [1, 49, 320]);  addmm_37 = None
        view_137 = torch.ops.aten.view.default(view_136, [1, 7, 7, 320]);  view_136 = None
        add_132 = torch.ops.aten.add.Tensor(view_129, view_137);  view_129 = view_137 = None
        permute_105 = torch.ops.aten.permute.default(add_132, [0, 3, 1, 2]);  add_132 = None
        convolution_26 = torch.ops.aten.convolution.default(permute_105, arg255_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 320);  permute_105 = arg255_1 = None
        add_133 = torch.ops.aten.add.Tensor(arg257_1, 1e-05);  arg257_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_209);  convolution_26 = unsqueeze_209 = None
        mul_156 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_211);  sub_45 = unsqueeze_211 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_157 = torch.ops.aten.mul.Tensor(mul_156, unsqueeze_213);  mul_156 = unsqueeze_213 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_134 = torch.ops.aten.add.Tensor(mul_157, unsqueeze_215);  mul_157 = unsqueeze_215 = None
        view_138 = torch.ops.aten.view.default(add_134, [1, 320, 49]);  add_134 = None
        permute_106 = torch.ops.aten.permute.default(view_138, [0, 2, 1]);  view_138 = None
        clone_21 = torch.ops.aten.clone.default(permute_106, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_21, [2], correction = 0, keepdim = True)
        getitem_108 = var_mean_19[0]
        getitem_109 = var_mean_19[1];  var_mean_19 = None
        add_135 = torch.ops.aten.add.Tensor(getitem_108, 1e-05);  getitem_108 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        sub_46 = torch.ops.aten.sub.Tensor(clone_21, getitem_109);  clone_21 = getitem_109 = None
        mul_158 = torch.ops.aten.mul.Tensor(sub_46, rsqrt_46);  sub_46 = rsqrt_46 = None
        mul_159 = torch.ops.aten.mul.Tensor(mul_158, arg260_1);  mul_158 = arg260_1 = None
        add_136 = torch.ops.aten.add.Tensor(mul_159, arg261_1);  mul_159 = arg261_1 = None
        view_139 = torch.ops.aten.view.default(add_136, [49, 320]);  add_136 = None
        permute_107 = torch.ops.aten.permute.default(arg262_1, [1, 0]);  arg262_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg263_1, view_139, permute_107);  arg263_1 = view_139 = permute_107 = None
        view_140 = torch.ops.aten.view.default(addmm_38, [1, 49, 1280]);  addmm_38 = None
        mul_160 = torch.ops.aten.mul.Tensor(view_140, 0.5)
        mul_161 = torch.ops.aten.mul.Tensor(view_140, 0.7071067811865476);  view_140 = None
        erf_22 = torch.ops.aten.erf.default(mul_161);  mul_161 = None
        add_137 = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_162 = torch.ops.aten.mul.Tensor(mul_160, add_137);  mul_160 = add_137 = None
        view_141 = torch.ops.aten.view.default(mul_162, [49, 1280]);  mul_162 = None
        permute_108 = torch.ops.aten.permute.default(arg264_1, [1, 0]);  arg264_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg265_1, view_141, permute_108);  arg265_1 = view_141 = permute_108 = None
        view_142 = torch.ops.aten.view.default(addmm_39, [1, 49, 320]);  addmm_39 = None
        add_138 = torch.ops.aten.add.Tensor(permute_106, view_142);  permute_106 = view_142 = None
        view_143 = torch.ops.aten.view.default(add_138, [1, 7, 7, 320]);  add_138 = None
        permute_109 = torch.ops.aten.permute.default(view_143, [0, 3, 1, 2]);  view_143 = None
        mean = torch.ops.aten.mean.dim(permute_109, [-1, -2], True);  permute_109 = None
        permute_110 = torch.ops.aten.permute.default(mean, [0, 2, 3, 1]);  mean = None
        var_mean_20 = torch.ops.aten.var_mean.correction(permute_110, [3], correction = 0, keepdim = True)
        getitem_110 = var_mean_20[0]
        getitem_111 = var_mean_20[1];  var_mean_20 = None
        add_139 = torch.ops.aten.add.Tensor(getitem_110, 1e-05);  getitem_110 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        sub_47 = torch.ops.aten.sub.Tensor(permute_110, getitem_111);  permute_110 = getitem_111 = None
        mul_163 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_47);  sub_47 = rsqrt_47 = None
        mul_164 = torch.ops.aten.mul.Tensor(mul_163, arg266_1);  mul_163 = arg266_1 = None
        add_140 = torch.ops.aten.add.Tensor(mul_164, arg267_1);  mul_164 = arg267_1 = None
        permute_111 = torch.ops.aten.permute.default(add_140, [0, 3, 1, 2]);  add_140 = None
        view_144 = torch.ops.aten.view.default(permute_111, [1, 320]);  permute_111 = None
        permute_112 = torch.ops.aten.permute.default(arg268_1, [1, 0]);  arg268_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg269_1, view_144, permute_112);  arg269_1 = view_144 = permute_112 = None
        return (addmm_40,)

def load_args(reader):
    buf0 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf0, (32, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 224, 224), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf2, (32,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf3, (32,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf4, (32,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf5, (32,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf6, (64, 32, 3, 3), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf7, (64,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf8, (64,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf9, (64,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf10, (64,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf11, (256, 64, 1, 1), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf12, (256,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf13, (256,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf14, (256,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf15, (256,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf16, (256, 1, 3, 3), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf17, (256,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf18, (256,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf19, (256,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf20, (256,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf21, (64, 256, 1, 1), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf22, (64,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf23, (64,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf24, (64,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf25, (64,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf26, (256, 64, 1, 1), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf27, (256,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf28, (256,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf29, (256,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf30, (256,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf31, (256, 1, 3, 3), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf32, (256,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf33, (256,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf34, (256,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf35, (256,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf36, (64, 256, 1, 1), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf37, (64,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf38, (64,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf39, (64,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf40, (64,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf41, (128, 64, 1, 1), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf42, (128,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf43, (128,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf44, (128,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf45, (128,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf46, (128, 1, 3, 3), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf47, (128,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf48, (128,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf49, (128,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf50, (128,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf51, (128, 128, 1, 1), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf52, (128,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf53, (128,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf54, (128,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf55, (128,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 38416, device=device(type='cuda', index=0))
    reader.tensor(buf56, (4, 49, 49), is_leaf=True)  # arg56_1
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
    buf63 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf63, (128, 1, 3, 3), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf64, (128,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf65, (128,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf66, (128,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf67, (128,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf68, (128,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf69, (128,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf70, (512, 128), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf71, (512,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf72, (128, 512), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf73, (128,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 38416, device=device(type='cuda', index=0))
    reader.tensor(buf74, (4, 49, 49), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf75, (128,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf76, (128,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf77, (384, 128), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf78, (384,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf79, (128, 128), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf80, (128,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf81, (128, 1, 3, 3), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf82, (128,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf83, (128,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf84, (128,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf85, (128,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf86, (128,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf87, (128,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf88, (512, 128), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf89, (512,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf90, (128, 512), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf91, (128,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 81920, device=device(type='cuda', index=0))
    reader.tensor(buf92, (160, 128, 1, 1), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf93, (160,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf94, (160,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf95, (160,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf96, (160,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf97, (160, 1, 3, 3), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf98, (160,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf99, (160,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf100, (160,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf101, (160,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf102, (160, 160, 1, 1), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf103, (160,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf104, (160,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf105, (160,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf106, (160,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf107, (5, 196, 196), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf108, (160,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf109, (160,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf110, (480, 160), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf111, (480,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf112, (160, 160), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf113, (160,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf114, (160, 1, 3, 3), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf115, (160,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf116, (160,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf117, (160,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf118, (160,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf119, (160,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf120, (160,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf121, (640, 160), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf122, (640,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf123, (160, 640), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf124, (160,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf125, (5, 196, 196), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf126, (160,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf127, (160,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf128, (480, 160), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf129, (480,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf130, (160, 160), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf131, (160,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf132, (160, 1, 3, 3), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf133, (160,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf134, (160,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf135, (160,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf136, (160,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf137, (160,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf138, (160,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf139, (640, 160), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf140, (640,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf141, (160, 640), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf142, (160,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf143, (5, 196, 196), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf144, (160,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf145, (160,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf146, (480, 160), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf147, (480,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf148, (160, 160), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf149, (160,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf150, (160, 1, 3, 3), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf151, (160,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf152, (160,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf153, (160,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf154, (160,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf155, (160,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf156, (160,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf157, (640, 160), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf158, (640,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf159, (160, 640), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf160, (160,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf161, (5, 196, 196), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf162, (160,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf163, (160,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf164, (480, 160), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf165, (480,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf166, (160, 160), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf167, (160,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf168, (160, 1, 3, 3), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf169, (160,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf170, (160,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf171, (160,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf172, (160,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf173, (160,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf174, (160,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf175, (640, 160), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf176, (640,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf177, (160, 640), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf178, (160,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf179, (5, 196, 196), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf180, (160,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf181, (160,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf182, (480, 160), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf183, (480,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf184, (160, 160), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf185, (160,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf186, (160, 1, 3, 3), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf187, (160,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf188, (160,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf189, (160,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf190, (160,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf191, (160,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf192, (160,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf193, (640, 160), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf194, (640,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf195, (160, 640), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf196, (160,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 768320, device=device(type='cuda', index=0))
    reader.tensor(buf197, (5, 196, 196), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf198, (160,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf199, (160,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 307200, device=device(type='cuda', index=0))
    reader.tensor(buf200, (480, 160), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf201, (480,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf202, (160, 160), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf203, (160,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 5760, device=device(type='cuda', index=0))
    reader.tensor(buf204, (160, 1, 3, 3), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf205, (160,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf206, (160,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf207, (160,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf208, (160,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf209, (160,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf210, (160,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf211, (640, 160), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf212, (640,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf213, (160, 640), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf214, (160,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 204800, device=device(type='cuda', index=0))
    reader.tensor(buf215, (320, 160, 1, 1), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf216, (320,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf217, (320,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf218, (320,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf219, (320,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 11520, device=device(type='cuda', index=0))
    reader.tensor(buf220, (320, 1, 3, 3), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf221, (320,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf222, (320,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf223, (320,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf224, (320,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf225, (320, 320, 1, 1), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf226, (320,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf227, (320,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf228, (320,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf229, (320,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 96040, device=device(type='cuda', index=0))
    reader.tensor(buf230, (10, 49, 49), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf231, (320,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf232, (320,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 1228800, device=device(type='cuda', index=0))
    reader.tensor(buf233, (960, 320), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf234, (960,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf235, (320, 320), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf236, (320,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 11520, device=device(type='cuda', index=0))
    reader.tensor(buf237, (320, 1, 3, 3), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf238, (320,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf239, (320,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf240, (320,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf241, (320,), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf242, (320,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf243, (320,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf244, (1280, 320), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf245, (1280,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf246, (320, 1280), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf247, (320,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 96040, device=device(type='cuda', index=0))
    reader.tensor(buf248, (10, 49, 49), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf249, (320,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf250, (320,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 1228800, device=device(type='cuda', index=0))
    reader.tensor(buf251, (960, 320), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf252, (960,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 409600, device=device(type='cuda', index=0))
    reader.tensor(buf253, (320, 320), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf254, (320,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 11520, device=device(type='cuda', index=0))
    reader.tensor(buf255, (320, 1, 3, 3), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf256, (320,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf257, (320,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf258, (320,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf259, (320,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf260, (320,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf261, (320,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf262, (1280, 320), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf263, (1280,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf264, (320, 1280), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf265, (320,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf266, (320,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf267, (320,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 1280000, device=device(type='cuda', index=0))
    reader.tensor(buf268, (1000, 320), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf269, (1000,), is_leaf=True)  # arg269_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)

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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm14'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1):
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
        neg = torch.ops.aten.neg.default(add_1)
        exp = torch.ops.aten.exp.default(neg);  neg = None
        add_2 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = add_2 = None
        convolution_1 = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div = arg6_1 = None
        add_3 = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4 = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        neg_1 = torch.ops.aten.neg.default(add_4)
        exp_1 = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_5 = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1 = torch.ops.aten.div.Tensor(add_4, add_5);  add_4 = add_5 = None
        convolution_2 = torch.ops.aten.convolution.default(div_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div_1 = arg11_1 = None
        add_6 = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_4 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_7 = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None
        neg_2 = torch.ops.aten.neg.default(add_7)
        exp_2 = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_8 = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2 = torch.ops.aten.div.Tensor(add_7, add_8);  add_7 = add_8 = None
        convolution_3 = torch.ops.aten.convolution.default(div_2, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_2 = arg16_1 = None
        add_9 = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        mul_6 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10 = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None
        convolution_4 = torch.ops.aten.convolution.default(add_10, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_10 = arg21_1 = None
        add_11 = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_12 = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None
        neg_3 = torch.ops.aten.neg.default(add_12)
        exp_3 = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_13 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(add_12, add_13);  add_12 = add_13 = None
        convolution_5 = torch.ops.aten.convolution.default(div_3, arg26_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 64);  div_3 = arg26_1 = None
        add_14 = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_15 = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None
        neg_4 = torch.ops.aten.neg.default(add_15)
        exp_4 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_16 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(add_15, add_16);  add_15 = add_16 = None
        convolution_6 = torch.ops.aten.convolution.default(div_4, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg31_1 = None
        add_17 = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        mul_12 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_18 = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        convolution_7 = torch.ops.aten.convolution.default(add_18, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg36_1 = None
        add_19 = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_20 = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None
        neg_5 = torch.ops.aten.neg.default(add_20)
        exp_5 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_21 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(add_20, add_21);  add_20 = add_21 = None
        convolution_8 = torch.ops.aten.convolution.default(div_5, arg41_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  div_5 = arg41_1 = None
        add_22 = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_23 = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None
        neg_6 = torch.ops.aten.neg.default(add_23)
        exp_6 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_24 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(add_23, add_24);  add_23 = add_24 = None
        convolution_9 = torch.ops.aten.convolution.default(div_6, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_6 = arg46_1 = None
        add_25 = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_26 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None
        add_27 = torch.ops.aten.add.Tensor(add_26, add_18);  add_26 = add_18 = None
        convolution_10 = torch.ops.aten.convolution.default(add_27, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_27 = arg51_1 = None
        add_28 = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_29 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None
        neg_7 = torch.ops.aten.neg.default(add_29)
        exp_7 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_30 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(add_29, add_30);  add_29 = add_30 = None
        convolution_11 = torch.ops.aten.convolution.default(div_7, arg56_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  div_7 = arg56_1 = None
        add_31 = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_32 = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None
        neg_8 = torch.ops.aten.neg.default(add_32)
        exp_8 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_33 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(add_32, add_33);  add_32 = add_33 = None
        convolution_12 = torch.ops.aten.convolution.default(div_8, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_8 = arg61_1 = None
        add_34 = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_35 = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None
        convolution_13 = torch.ops.aten.convolution.default(add_35, arg66_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  add_35 = arg66_1 = None
        add_36 = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_37 = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None
        neg_9 = torch.ops.aten.neg.default(add_37)
        exp_9 = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_38 = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9 = torch.ops.aten.div.Tensor(add_37, add_38);  add_37 = add_38 = None
        convolution_14 = torch.ops.aten.convolution.default(div_9, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_9 = arg71_1 = None
        view = torch.ops.aten.view.default(convolution_14, [1, 64, 16, 2, 16, 2]);  convolution_14 = None
        permute = torch.ops.aten.permute.default(view, [0, 1, 3, 5, 2, 4]);  view = None
        clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        view_1 = torch.ops.aten.view.default(clone, [1, 64, 4, 256]);  clone = None
        view_2 = torch.ops.aten.view.default(view_1, [1, 1, 64, 1024])
        var_mean = torch.ops.aten.var_mean.correction(view_2, [2, 3], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_39 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_14 = torch.ops.aten.sub.Tensor(view_2, getitem_1);  view_2 = getitem_1 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        view_3 = torch.ops.aten.view.default(mul_28, [1, 64, 4, 256]);  mul_28 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg72_1, 0);  arg72_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, 2);  unsqueeze_112 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(unsqueeze_113, 3);  unsqueeze_113 = None
        mul_29 = torch.ops.aten.mul.Tensor(view_3, unsqueeze_114);  view_3 = unsqueeze_114 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(arg73_1, 0);  arg73_1 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(unsqueeze_115, 2);  unsqueeze_115 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, 3);  unsqueeze_116 = None
        add_40 = torch.ops.aten.add.Tensor(mul_29, unsqueeze_117);  mul_29 = unsqueeze_117 = None
        convolution_15 = torch.ops.aten.convolution.default(add_40, arg74_1, arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_40 = arg74_1 = arg75_1 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(convolution_15, [1, 64, 64], 1);  convolution_15 = None
        getitem_2 = split_with_sizes[0]
        getitem_3 = split_with_sizes[1]
        getitem_4 = split_with_sizes[2];  split_with_sizes = None
        amax = torch.ops.aten.amax.default(getitem_2, [-1], True)
        sub_15 = torch.ops.aten.sub.Tensor(getitem_2, amax);  getitem_2 = amax = None
        exp_10 = torch.ops.aten.exp.default(sub_15);  sub_15 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp_10, [-1], True)
        div_10 = torch.ops.aten.div.Tensor(exp_10, sum_1);  exp_10 = sum_1 = None
        mul_30 = torch.ops.aten.mul.Tensor(getitem_3, div_10);  getitem_3 = div_10 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_30, [-1], True);  mul_30 = None
        relu = torch.ops.aten.relu.default(getitem_4);  getitem_4 = None
        expand = torch.ops.aten.expand.default(sum_2, [1, 64, 4, 256]);  sum_2 = None
        mul_31 = torch.ops.aten.mul.Tensor(relu, expand);  relu = expand = None
        convolution_16 = torch.ops.aten.convolution.default(mul_31, arg76_1, arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_31 = arg76_1 = arg77_1 = None
        add_41 = torch.ops.aten.add.Tensor(view_1, convolution_16);  view_1 = convolution_16 = None
        view_4 = torch.ops.aten.view.default(add_41, [1, 1, 64, 1024])
        var_mean_1 = torch.ops.aten.var_mean.correction(view_4, [2, 3], correction = 0, keepdim = True)
        getitem_5 = var_mean_1[0]
        getitem_6 = var_mean_1[1];  var_mean_1 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_5, 1e-05);  getitem_5 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_16 = torch.ops.aten.sub.Tensor(view_4, getitem_6);  view_4 = getitem_6 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_15);  sub_16 = rsqrt_15 = None
        view_5 = torch.ops.aten.view.default(mul_32, [1, 64, 4, 256]);  mul_32 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg78_1, 0);  arg78_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, 2);  unsqueeze_118 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(unsqueeze_119, 3);  unsqueeze_119 = None
        mul_33 = torch.ops.aten.mul.Tensor(view_5, unsqueeze_120);  view_5 = unsqueeze_120 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(arg79_1, 0);  arg79_1 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(unsqueeze_121, 2);  unsqueeze_121 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, 3);  unsqueeze_122 = None
        add_43 = torch.ops.aten.add.Tensor(mul_33, unsqueeze_123);  mul_33 = unsqueeze_123 = None
        convolution_17 = torch.ops.aten.convolution.default(add_43, arg80_1, arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_43 = arg80_1 = arg81_1 = None
        neg_10 = torch.ops.aten.neg.default(convolution_17)
        exp_11 = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_44 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(convolution_17, add_44);  convolution_17 = add_44 = None
        convolution_18 = torch.ops.aten.convolution.default(div_11, arg82_1, arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg82_1 = arg83_1 = None
        add_45 = torch.ops.aten.add.Tensor(add_41, convolution_18);  add_41 = convolution_18 = None
        view_6 = torch.ops.aten.view.default(add_45, [1, 1, 64, 1024])
        var_mean_2 = torch.ops.aten.var_mean.correction(view_6, [2, 3], correction = 0, keepdim = True)
        getitem_7 = var_mean_2[0]
        getitem_8 = var_mean_2[1];  var_mean_2 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_7, 1e-05);  getitem_7 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_17 = torch.ops.aten.sub.Tensor(view_6, getitem_8);  view_6 = getitem_8 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_16);  sub_17 = rsqrt_16 = None
        view_7 = torch.ops.aten.view.default(mul_34, [1, 64, 4, 256]);  mul_34 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg84_1, 0);  arg84_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, 2);  unsqueeze_124 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(unsqueeze_125, 3);  unsqueeze_125 = None
        mul_35 = torch.ops.aten.mul.Tensor(view_7, unsqueeze_126);  view_7 = unsqueeze_126 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(arg85_1, 0);  arg85_1 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(unsqueeze_127, 2);  unsqueeze_127 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, 3);  unsqueeze_128 = None
        add_47 = torch.ops.aten.add.Tensor(mul_35, unsqueeze_129);  mul_35 = unsqueeze_129 = None
        convolution_19 = torch.ops.aten.convolution.default(add_47, arg86_1, arg87_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_47 = arg86_1 = arg87_1 = None
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(convolution_19, [1, 64, 64], 1);  convolution_19 = None
        getitem_9 = split_with_sizes_1[0]
        getitem_10 = split_with_sizes_1[1]
        getitem_11 = split_with_sizes_1[2];  split_with_sizes_1 = None
        amax_1 = torch.ops.aten.amax.default(getitem_9, [-1], True)
        sub_18 = torch.ops.aten.sub.Tensor(getitem_9, amax_1);  getitem_9 = amax_1 = None
        exp_12 = torch.ops.aten.exp.default(sub_18);  sub_18 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_12, [-1], True)
        div_12 = torch.ops.aten.div.Tensor(exp_12, sum_3);  exp_12 = sum_3 = None
        mul_36 = torch.ops.aten.mul.Tensor(getitem_10, div_12);  getitem_10 = div_12 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_36, [-1], True);  mul_36 = None
        relu_1 = torch.ops.aten.relu.default(getitem_11);  getitem_11 = None
        expand_1 = torch.ops.aten.expand.default(sum_4, [1, 64, 4, 256]);  sum_4 = None
        mul_37 = torch.ops.aten.mul.Tensor(relu_1, expand_1);  relu_1 = expand_1 = None
        convolution_20 = torch.ops.aten.convolution.default(mul_37, arg88_1, arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_37 = arg88_1 = arg89_1 = None
        add_48 = torch.ops.aten.add.Tensor(add_45, convolution_20);  add_45 = convolution_20 = None
        view_8 = torch.ops.aten.view.default(add_48, [1, 1, 64, 1024])
        var_mean_3 = torch.ops.aten.var_mean.correction(view_8, [2, 3], correction = 0, keepdim = True)
        getitem_12 = var_mean_3[0]
        getitem_13 = var_mean_3[1];  var_mean_3 = None
        add_49 = torch.ops.aten.add.Tensor(getitem_12, 1e-05);  getitem_12 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        sub_19 = torch.ops.aten.sub.Tensor(view_8, getitem_13);  view_8 = getitem_13 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_17);  sub_19 = rsqrt_17 = None
        view_9 = torch.ops.aten.view.default(mul_38, [1, 64, 4, 256]);  mul_38 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(arg90_1, 0);  arg90_1 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, 2);  unsqueeze_130 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_9, unsqueeze_132);  view_9 = unsqueeze_132 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(arg91_1, 0);  arg91_1 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(unsqueeze_133, 2);  unsqueeze_133 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, 3);  unsqueeze_134 = None
        add_50 = torch.ops.aten.add.Tensor(mul_39, unsqueeze_135);  mul_39 = unsqueeze_135 = None
        convolution_21 = torch.ops.aten.convolution.default(add_50, arg92_1, arg93_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_50 = arg92_1 = arg93_1 = None
        neg_11 = torch.ops.aten.neg.default(convolution_21)
        exp_13 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_51 = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13 = torch.ops.aten.div.Tensor(convolution_21, add_51);  convolution_21 = add_51 = None
        convolution_22 = torch.ops.aten.convolution.default(div_13, arg94_1, arg95_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_13 = arg94_1 = arg95_1 = None
        add_52 = torch.ops.aten.add.Tensor(add_48, convolution_22);  add_48 = convolution_22 = None
        view_10 = torch.ops.aten.view.default(add_52, [1, 1, 64, 1024]);  add_52 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(view_10, [2, 3], correction = 0, keepdim = True)
        getitem_14 = var_mean_4[0]
        getitem_15 = var_mean_4[1];  var_mean_4 = None
        add_53 = torch.ops.aten.add.Tensor(getitem_14, 1e-05);  getitem_14 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        sub_20 = torch.ops.aten.sub.Tensor(view_10, getitem_15);  view_10 = getitem_15 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_18);  sub_20 = rsqrt_18 = None
        view_11 = torch.ops.aten.view.default(mul_40, [1, 64, 4, 256]);  mul_40 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg96_1, 0);  arg96_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, 2);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(unsqueeze_137, 3);  unsqueeze_137 = None
        mul_41 = torch.ops.aten.mul.Tensor(view_11, unsqueeze_138);  view_11 = unsqueeze_138 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(arg97_1, 0);  arg97_1 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(unsqueeze_139, 2);  unsqueeze_139 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, 3);  unsqueeze_140 = None
        add_54 = torch.ops.aten.add.Tensor(mul_41, unsqueeze_141);  mul_41 = unsqueeze_141 = None
        view_12 = torch.ops.aten.view.default(add_54, [1, 64, 2, 2, 16, 16]);  add_54 = None
        permute_1 = torch.ops.aten.permute.default(view_12, [0, 1, 4, 2, 5, 3]);  view_12 = None
        clone_1 = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_13 = torch.ops.aten.view.default(clone_1, [1, 64, 32, 32]);  clone_1 = None
        convolution_23 = torch.ops.aten.convolution.default(view_13, arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_13 = arg98_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg100_1, 1e-05);  arg100_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_143);  convolution_23 = unsqueeze_143 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_145);  sub_21 = unsqueeze_145 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_147);  mul_42 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        add_56 = torch.ops.aten.add.Tensor(mul_43, unsqueeze_149);  mul_43 = unsqueeze_149 = None
        convolution_24 = torch.ops.aten.convolution.default(add_56, arg103_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_56 = arg103_1 = None
        add_57 = torch.ops.aten.add.Tensor(arg105_1, 1e-05);  arg105_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_151);  convolution_24 = unsqueeze_151 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_153);  sub_22 = unsqueeze_153 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_155);  mul_44 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        add_58 = torch.ops.aten.add.Tensor(mul_45, unsqueeze_157);  mul_45 = unsqueeze_157 = None
        neg_12 = torch.ops.aten.neg.default(add_58)
        exp_14 = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_59 = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14 = torch.ops.aten.div.Tensor(add_58, add_59);  add_58 = add_59 = None
        convolution_25 = torch.ops.aten.convolution.default(div_14, arg108_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 256);  div_14 = arg108_1 = None
        add_60 = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_159);  convolution_25 = unsqueeze_159 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_161);  sub_23 = unsqueeze_161 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_163);  mul_46 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        add_61 = torch.ops.aten.add.Tensor(mul_47, unsqueeze_165);  mul_47 = unsqueeze_165 = None
        neg_13 = torch.ops.aten.neg.default(add_61)
        exp_15 = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_62 = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15 = torch.ops.aten.div.Tensor(add_61, add_62);  add_61 = add_62 = None
        convolution_26 = torch.ops.aten.convolution.default(div_15, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_15 = arg113_1 = None
        add_63 = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_167);  convolution_26 = unsqueeze_167 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_169);  sub_24 = unsqueeze_169 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_171);  mul_48 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        add_64 = torch.ops.aten.add.Tensor(mul_49, unsqueeze_173);  mul_49 = unsqueeze_173 = None
        convolution_27 = torch.ops.aten.convolution.default(add_64, arg118_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  add_64 = arg118_1 = None
        add_65 = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_175);  convolution_27 = unsqueeze_175 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_177);  sub_25 = unsqueeze_177 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_179);  mul_50 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_66 = torch.ops.aten.add.Tensor(mul_51, unsqueeze_181);  mul_51 = unsqueeze_181 = None
        neg_14 = torch.ops.aten.neg.default(add_66)
        exp_16 = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_67 = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16 = torch.ops.aten.div.Tensor(add_66, add_67);  add_66 = add_67 = None
        convolution_28 = torch.ops.aten.convolution.default(div_16, arg123_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_16 = arg123_1 = None
        view_14 = torch.ops.aten.view.default(convolution_28, [1, 96, 8, 2, 8, 2]);  convolution_28 = None
        permute_2 = torch.ops.aten.permute.default(view_14, [0, 1, 3, 5, 2, 4]);  view_14 = None
        clone_2 = torch.ops.aten.clone.default(permute_2, memory_format = torch.contiguous_format);  permute_2 = None
        view_15 = torch.ops.aten.view.default(clone_2, [1, 96, 4, 64]);  clone_2 = None
        view_16 = torch.ops.aten.view.default(view_15, [1, 1, 96, 256])
        var_mean_5 = torch.ops.aten.var_mean.correction(view_16, [2, 3], correction = 0, keepdim = True)
        getitem_16 = var_mean_5[0]
        getitem_17 = var_mean_5[1];  var_mean_5 = None
        add_68 = torch.ops.aten.add.Tensor(getitem_16, 1e-05);  getitem_16 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        sub_26 = torch.ops.aten.sub.Tensor(view_16, getitem_17);  view_16 = getitem_17 = None
        mul_52 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_24);  sub_26 = rsqrt_24 = None
        view_17 = torch.ops.aten.view.default(mul_52, [1, 96, 4, 64]);  mul_52 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg124_1, 0);  arg124_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, 2);  unsqueeze_182 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(unsqueeze_183, 3);  unsqueeze_183 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_17, unsqueeze_184);  view_17 = unsqueeze_184 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(arg125_1, 0);  arg125_1 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(unsqueeze_185, 2);  unsqueeze_185 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, 3);  unsqueeze_186 = None
        add_69 = torch.ops.aten.add.Tensor(mul_53, unsqueeze_187);  mul_53 = unsqueeze_187 = None
        convolution_29 = torch.ops.aten.convolution.default(add_69, arg126_1, arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_69 = arg126_1 = arg127_1 = None
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(convolution_29, [1, 96, 96], 1);  convolution_29 = None
        getitem_18 = split_with_sizes_2[0]
        getitem_19 = split_with_sizes_2[1]
        getitem_20 = split_with_sizes_2[2];  split_with_sizes_2 = None
        amax_2 = torch.ops.aten.amax.default(getitem_18, [-1], True)
        sub_27 = torch.ops.aten.sub.Tensor(getitem_18, amax_2);  getitem_18 = amax_2 = None
        exp_17 = torch.ops.aten.exp.default(sub_27);  sub_27 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_17, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_17, sum_5);  exp_17 = sum_5 = None
        mul_54 = torch.ops.aten.mul.Tensor(getitem_19, div_17);  getitem_19 = div_17 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_54, [-1], True);  mul_54 = None
        relu_2 = torch.ops.aten.relu.default(getitem_20);  getitem_20 = None
        expand_2 = torch.ops.aten.expand.default(sum_6, [1, 96, 4, 64]);  sum_6 = None
        mul_55 = torch.ops.aten.mul.Tensor(relu_2, expand_2);  relu_2 = expand_2 = None
        convolution_30 = torch.ops.aten.convolution.default(mul_55, arg128_1, arg129_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_55 = arg128_1 = arg129_1 = None
        add_70 = torch.ops.aten.add.Tensor(view_15, convolution_30);  view_15 = convolution_30 = None
        view_18 = torch.ops.aten.view.default(add_70, [1, 1, 96, 256])
        var_mean_6 = torch.ops.aten.var_mean.correction(view_18, [2, 3], correction = 0, keepdim = True)
        getitem_21 = var_mean_6[0]
        getitem_22 = var_mean_6[1];  var_mean_6 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_21, 1e-05);  getitem_21 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        sub_28 = torch.ops.aten.sub.Tensor(view_18, getitem_22);  view_18 = getitem_22 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_25);  sub_28 = rsqrt_25 = None
        view_19 = torch.ops.aten.view.default(mul_56, [1, 96, 4, 64]);  mul_56 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg130_1, 0);  arg130_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, 2);  unsqueeze_188 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(unsqueeze_189, 3);  unsqueeze_189 = None
        mul_57 = torch.ops.aten.mul.Tensor(view_19, unsqueeze_190);  view_19 = unsqueeze_190 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(arg131_1, 0);  arg131_1 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(unsqueeze_191, 2);  unsqueeze_191 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, 3);  unsqueeze_192 = None
        add_72 = torch.ops.aten.add.Tensor(mul_57, unsqueeze_193);  mul_57 = unsqueeze_193 = None
        convolution_31 = torch.ops.aten.convolution.default(add_72, arg132_1, arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_72 = arg132_1 = arg133_1 = None
        neg_15 = torch.ops.aten.neg.default(convolution_31)
        exp_18 = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_73 = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18 = torch.ops.aten.div.Tensor(convolution_31, add_73);  convolution_31 = add_73 = None
        convolution_32 = torch.ops.aten.convolution.default(div_18, arg134_1, arg135_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_18 = arg134_1 = arg135_1 = None
        add_74 = torch.ops.aten.add.Tensor(add_70, convolution_32);  add_70 = convolution_32 = None
        view_20 = torch.ops.aten.view.default(add_74, [1, 1, 96, 256])
        var_mean_7 = torch.ops.aten.var_mean.correction(view_20, [2, 3], correction = 0, keepdim = True)
        getitem_23 = var_mean_7[0]
        getitem_24 = var_mean_7[1];  var_mean_7 = None
        add_75 = torch.ops.aten.add.Tensor(getitem_23, 1e-05);  getitem_23 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        sub_29 = torch.ops.aten.sub.Tensor(view_20, getitem_24);  view_20 = getitem_24 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_26);  sub_29 = rsqrt_26 = None
        view_21 = torch.ops.aten.view.default(mul_58, [1, 96, 4, 64]);  mul_58 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(arg136_1, 0);  arg136_1 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, 2);  unsqueeze_194 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(unsqueeze_195, 3);  unsqueeze_195 = None
        mul_59 = torch.ops.aten.mul.Tensor(view_21, unsqueeze_196);  view_21 = unsqueeze_196 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(arg137_1, 0);  arg137_1 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(unsqueeze_197, 2);  unsqueeze_197 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, 3);  unsqueeze_198 = None
        add_76 = torch.ops.aten.add.Tensor(mul_59, unsqueeze_199);  mul_59 = unsqueeze_199 = None
        convolution_33 = torch.ops.aten.convolution.default(add_76, arg138_1, arg139_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_76 = arg138_1 = arg139_1 = None
        split_with_sizes_3 = torch.ops.aten.split_with_sizes.default(convolution_33, [1, 96, 96], 1);  convolution_33 = None
        getitem_25 = split_with_sizes_3[0]
        getitem_26 = split_with_sizes_3[1]
        getitem_27 = split_with_sizes_3[2];  split_with_sizes_3 = None
        amax_3 = torch.ops.aten.amax.default(getitem_25, [-1], True)
        sub_30 = torch.ops.aten.sub.Tensor(getitem_25, amax_3);  getitem_25 = amax_3 = None
        exp_19 = torch.ops.aten.exp.default(sub_30);  sub_30 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_19, [-1], True)
        div_19 = torch.ops.aten.div.Tensor(exp_19, sum_7);  exp_19 = sum_7 = None
        mul_60 = torch.ops.aten.mul.Tensor(getitem_26, div_19);  getitem_26 = div_19 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_60, [-1], True);  mul_60 = None
        relu_3 = torch.ops.aten.relu.default(getitem_27);  getitem_27 = None
        expand_3 = torch.ops.aten.expand.default(sum_8, [1, 96, 4, 64]);  sum_8 = None
        mul_61 = torch.ops.aten.mul.Tensor(relu_3, expand_3);  relu_3 = expand_3 = None
        convolution_34 = torch.ops.aten.convolution.default(mul_61, arg140_1, arg141_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_61 = arg140_1 = arg141_1 = None
        add_77 = torch.ops.aten.add.Tensor(add_74, convolution_34);  add_74 = convolution_34 = None
        view_22 = torch.ops.aten.view.default(add_77, [1, 1, 96, 256])
        var_mean_8 = torch.ops.aten.var_mean.correction(view_22, [2, 3], correction = 0, keepdim = True)
        getitem_28 = var_mean_8[0]
        getitem_29 = var_mean_8[1];  var_mean_8 = None
        add_78 = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        sub_31 = torch.ops.aten.sub.Tensor(view_22, getitem_29);  view_22 = getitem_29 = None
        mul_62 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_27);  sub_31 = rsqrt_27 = None
        view_23 = torch.ops.aten.view.default(mul_62, [1, 96, 4, 64]);  mul_62 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg142_1, 0);  arg142_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, 2);  unsqueeze_200 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(unsqueeze_201, 3);  unsqueeze_201 = None
        mul_63 = torch.ops.aten.mul.Tensor(view_23, unsqueeze_202);  view_23 = unsqueeze_202 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(arg143_1, 0);  arg143_1 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(unsqueeze_203, 2);  unsqueeze_203 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, 3);  unsqueeze_204 = None
        add_79 = torch.ops.aten.add.Tensor(mul_63, unsqueeze_205);  mul_63 = unsqueeze_205 = None
        convolution_35 = torch.ops.aten.convolution.default(add_79, arg144_1, arg145_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_79 = arg144_1 = arg145_1 = None
        neg_16 = torch.ops.aten.neg.default(convolution_35)
        exp_20 = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_80 = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20 = torch.ops.aten.div.Tensor(convolution_35, add_80);  convolution_35 = add_80 = None
        convolution_36 = torch.ops.aten.convolution.default(div_20, arg146_1, arg147_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_20 = arg146_1 = arg147_1 = None
        add_81 = torch.ops.aten.add.Tensor(add_77, convolution_36);  add_77 = convolution_36 = None
        view_24 = torch.ops.aten.view.default(add_81, [1, 1, 96, 256])
        var_mean_9 = torch.ops.aten.var_mean.correction(view_24, [2, 3], correction = 0, keepdim = True)
        getitem_30 = var_mean_9[0]
        getitem_31 = var_mean_9[1];  var_mean_9 = None
        add_82 = torch.ops.aten.add.Tensor(getitem_30, 1e-05);  getitem_30 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        sub_32 = torch.ops.aten.sub.Tensor(view_24, getitem_31);  view_24 = getitem_31 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_28);  sub_32 = rsqrt_28 = None
        view_25 = torch.ops.aten.view.default(mul_64, [1, 96, 4, 64]);  mul_64 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg148_1, 0);  arg148_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, 2);  unsqueeze_206 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(unsqueeze_207, 3);  unsqueeze_207 = None
        mul_65 = torch.ops.aten.mul.Tensor(view_25, unsqueeze_208);  view_25 = unsqueeze_208 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(arg149_1, 0);  arg149_1 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(unsqueeze_209, 2);  unsqueeze_209 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, 3);  unsqueeze_210 = None
        add_83 = torch.ops.aten.add.Tensor(mul_65, unsqueeze_211);  mul_65 = unsqueeze_211 = None
        convolution_37 = torch.ops.aten.convolution.default(add_83, arg150_1, arg151_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_83 = arg150_1 = arg151_1 = None
        split_with_sizes_4 = torch.ops.aten.split_with_sizes.default(convolution_37, [1, 96, 96], 1);  convolution_37 = None
        getitem_32 = split_with_sizes_4[0]
        getitem_33 = split_with_sizes_4[1]
        getitem_34 = split_with_sizes_4[2];  split_with_sizes_4 = None
        amax_4 = torch.ops.aten.amax.default(getitem_32, [-1], True)
        sub_33 = torch.ops.aten.sub.Tensor(getitem_32, amax_4);  getitem_32 = amax_4 = None
        exp_21 = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_21, [-1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_21, sum_9);  exp_21 = sum_9 = None
        mul_66 = torch.ops.aten.mul.Tensor(getitem_33, div_21);  getitem_33 = div_21 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_66, [-1], True);  mul_66 = None
        relu_4 = torch.ops.aten.relu.default(getitem_34);  getitem_34 = None
        expand_4 = torch.ops.aten.expand.default(sum_10, [1, 96, 4, 64]);  sum_10 = None
        mul_67 = torch.ops.aten.mul.Tensor(relu_4, expand_4);  relu_4 = expand_4 = None
        convolution_38 = torch.ops.aten.convolution.default(mul_67, arg152_1, arg153_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_67 = arg152_1 = arg153_1 = None
        add_84 = torch.ops.aten.add.Tensor(add_81, convolution_38);  add_81 = convolution_38 = None
        view_26 = torch.ops.aten.view.default(add_84, [1, 1, 96, 256])
        var_mean_10 = torch.ops.aten.var_mean.correction(view_26, [2, 3], correction = 0, keepdim = True)
        getitem_35 = var_mean_10[0]
        getitem_36 = var_mean_10[1];  var_mean_10 = None
        add_85 = torch.ops.aten.add.Tensor(getitem_35, 1e-05);  getitem_35 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        sub_34 = torch.ops.aten.sub.Tensor(view_26, getitem_36);  view_26 = getitem_36 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_29);  sub_34 = rsqrt_29 = None
        view_27 = torch.ops.aten.view.default(mul_68, [1, 96, 4, 64]);  mul_68 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(arg154_1, 0);  arg154_1 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, 2);  unsqueeze_212 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(unsqueeze_213, 3);  unsqueeze_213 = None
        mul_69 = torch.ops.aten.mul.Tensor(view_27, unsqueeze_214);  view_27 = unsqueeze_214 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(arg155_1, 0);  arg155_1 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(unsqueeze_215, 2);  unsqueeze_215 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, 3);  unsqueeze_216 = None
        add_86 = torch.ops.aten.add.Tensor(mul_69, unsqueeze_217);  mul_69 = unsqueeze_217 = None
        convolution_39 = torch.ops.aten.convolution.default(add_86, arg156_1, arg157_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_86 = arg156_1 = arg157_1 = None
        neg_17 = torch.ops.aten.neg.default(convolution_39)
        exp_22 = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_87 = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22 = torch.ops.aten.div.Tensor(convolution_39, add_87);  convolution_39 = add_87 = None
        convolution_40 = torch.ops.aten.convolution.default(div_22, arg158_1, arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_22 = arg158_1 = arg159_1 = None
        add_88 = torch.ops.aten.add.Tensor(add_84, convolution_40);  add_84 = convolution_40 = None
        view_28 = torch.ops.aten.view.default(add_88, [1, 1, 96, 256])
        var_mean_11 = torch.ops.aten.var_mean.correction(view_28, [2, 3], correction = 0, keepdim = True)
        getitem_37 = var_mean_11[0]
        getitem_38 = var_mean_11[1];  var_mean_11 = None
        add_89 = torch.ops.aten.add.Tensor(getitem_37, 1e-05);  getitem_37 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        sub_35 = torch.ops.aten.sub.Tensor(view_28, getitem_38);  view_28 = getitem_38 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_30);  sub_35 = rsqrt_30 = None
        view_29 = torch.ops.aten.view.default(mul_70, [1, 96, 4, 64]);  mul_70 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(arg160_1, 0);  arg160_1 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, 2);  unsqueeze_218 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(unsqueeze_219, 3);  unsqueeze_219 = None
        mul_71 = torch.ops.aten.mul.Tensor(view_29, unsqueeze_220);  view_29 = unsqueeze_220 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(arg161_1, 0);  arg161_1 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(unsqueeze_221, 2);  unsqueeze_221 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, 3);  unsqueeze_222 = None
        add_90 = torch.ops.aten.add.Tensor(mul_71, unsqueeze_223);  mul_71 = unsqueeze_223 = None
        convolution_41 = torch.ops.aten.convolution.default(add_90, arg162_1, arg163_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_90 = arg162_1 = arg163_1 = None
        split_with_sizes_5 = torch.ops.aten.split_with_sizes.default(convolution_41, [1, 96, 96], 1);  convolution_41 = None
        getitem_39 = split_with_sizes_5[0]
        getitem_40 = split_with_sizes_5[1]
        getitem_41 = split_with_sizes_5[2];  split_with_sizes_5 = None
        amax_5 = torch.ops.aten.amax.default(getitem_39, [-1], True)
        sub_36 = torch.ops.aten.sub.Tensor(getitem_39, amax_5);  getitem_39 = amax_5 = None
        exp_23 = torch.ops.aten.exp.default(sub_36);  sub_36 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(exp_23, [-1], True)
        div_23 = torch.ops.aten.div.Tensor(exp_23, sum_11);  exp_23 = sum_11 = None
        mul_72 = torch.ops.aten.mul.Tensor(getitem_40, div_23);  getitem_40 = div_23 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_72, [-1], True);  mul_72 = None
        relu_5 = torch.ops.aten.relu.default(getitem_41);  getitem_41 = None
        expand_5 = torch.ops.aten.expand.default(sum_12, [1, 96, 4, 64]);  sum_12 = None
        mul_73 = torch.ops.aten.mul.Tensor(relu_5, expand_5);  relu_5 = expand_5 = None
        convolution_42 = torch.ops.aten.convolution.default(mul_73, arg164_1, arg165_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_73 = arg164_1 = arg165_1 = None
        add_91 = torch.ops.aten.add.Tensor(add_88, convolution_42);  add_88 = convolution_42 = None
        view_30 = torch.ops.aten.view.default(add_91, [1, 1, 96, 256])
        var_mean_12 = torch.ops.aten.var_mean.correction(view_30, [2, 3], correction = 0, keepdim = True)
        getitem_42 = var_mean_12[0]
        getitem_43 = var_mean_12[1];  var_mean_12 = None
        add_92 = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        sub_37 = torch.ops.aten.sub.Tensor(view_30, getitem_43);  view_30 = getitem_43 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_31);  sub_37 = rsqrt_31 = None
        view_31 = torch.ops.aten.view.default(mul_74, [1, 96, 4, 64]);  mul_74 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(arg166_1, 0);  arg166_1 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, 2);  unsqueeze_224 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(unsqueeze_225, 3);  unsqueeze_225 = None
        mul_75 = torch.ops.aten.mul.Tensor(view_31, unsqueeze_226);  view_31 = unsqueeze_226 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(arg167_1, 0);  arg167_1 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(unsqueeze_227, 2);  unsqueeze_227 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, 3);  unsqueeze_228 = None
        add_93 = torch.ops.aten.add.Tensor(mul_75, unsqueeze_229);  mul_75 = unsqueeze_229 = None
        convolution_43 = torch.ops.aten.convolution.default(add_93, arg168_1, arg169_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_93 = arg168_1 = arg169_1 = None
        neg_18 = torch.ops.aten.neg.default(convolution_43)
        exp_24 = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_94 = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24 = torch.ops.aten.div.Tensor(convolution_43, add_94);  convolution_43 = add_94 = None
        convolution_44 = torch.ops.aten.convolution.default(div_24, arg170_1, arg171_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_24 = arg170_1 = arg171_1 = None
        add_95 = torch.ops.aten.add.Tensor(add_91, convolution_44);  add_91 = convolution_44 = None
        view_32 = torch.ops.aten.view.default(add_95, [1, 1, 96, 256]);  add_95 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(view_32, [2, 3], correction = 0, keepdim = True)
        getitem_44 = var_mean_13[0]
        getitem_45 = var_mean_13[1];  var_mean_13 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_38 = torch.ops.aten.sub.Tensor(view_32, getitem_45);  view_32 = getitem_45 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_38, rsqrt_32);  sub_38 = rsqrt_32 = None
        view_33 = torch.ops.aten.view.default(mul_76, [1, 96, 4, 64]);  mul_76 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(arg172_1, 0);  arg172_1 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, 2);  unsqueeze_230 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(unsqueeze_231, 3);  unsqueeze_231 = None
        mul_77 = torch.ops.aten.mul.Tensor(view_33, unsqueeze_232);  view_33 = unsqueeze_232 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(arg173_1, 0);  arg173_1 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(unsqueeze_233, 2);  unsqueeze_233 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, 3);  unsqueeze_234 = None
        add_97 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_235);  mul_77 = unsqueeze_235 = None
        view_34 = torch.ops.aten.view.default(add_97, [1, 96, 2, 2, 8, 8]);  add_97 = None
        permute_3 = torch.ops.aten.permute.default(view_34, [0, 1, 4, 2, 5, 3]);  view_34 = None
        clone_3 = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_35 = torch.ops.aten.view.default(clone_3, [1, 96, 16, 16]);  clone_3 = None
        convolution_45 = torch.ops.aten.convolution.default(view_35, arg174_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_35 = arg174_1 = None
        add_98 = torch.ops.aten.add.Tensor(arg176_1, 1e-05);  arg176_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_237);  convolution_45 = unsqueeze_237 = None
        mul_78 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_239);  sub_39 = unsqueeze_239 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_241);  mul_78 = unsqueeze_241 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_99 = torch.ops.aten.add.Tensor(mul_79, unsqueeze_243);  mul_79 = unsqueeze_243 = None
        convolution_46 = torch.ops.aten.convolution.default(add_99, arg179_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_99 = arg179_1 = None
        add_100 = torch.ops.aten.add.Tensor(arg181_1, 1e-05);  arg181_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_245);  convolution_46 = unsqueeze_245 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_247);  sub_40 = unsqueeze_247 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_249);  mul_80 = unsqueeze_249 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        add_101 = torch.ops.aten.add.Tensor(mul_81, unsqueeze_251);  mul_81 = unsqueeze_251 = None
        neg_19 = torch.ops.aten.neg.default(add_101)
        exp_25 = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_102 = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25 = torch.ops.aten.div.Tensor(add_101, add_102);  add_101 = add_102 = None
        convolution_47 = torch.ops.aten.convolution.default(div_25, arg184_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 384);  div_25 = arg184_1 = None
        add_103 = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_253);  convolution_47 = unsqueeze_253 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_255);  sub_41 = unsqueeze_255 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_257);  mul_82 = unsqueeze_257 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        add_104 = torch.ops.aten.add.Tensor(mul_83, unsqueeze_259);  mul_83 = unsqueeze_259 = None
        neg_20 = torch.ops.aten.neg.default(add_104)
        exp_26 = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_105 = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26 = torch.ops.aten.div.Tensor(add_104, add_105);  add_104 = add_105 = None
        convolution_48 = torch.ops.aten.convolution.default(div_26, arg189_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_26 = arg189_1 = None
        add_106 = torch.ops.aten.add.Tensor(arg191_1, 1e-05);  arg191_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_261);  convolution_48 = unsqueeze_261 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_263);  sub_42 = unsqueeze_263 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_265);  mul_84 = unsqueeze_265 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        add_107 = torch.ops.aten.add.Tensor(mul_85, unsqueeze_267);  mul_85 = unsqueeze_267 = None
        convolution_49 = torch.ops.aten.convolution.default(add_107, arg194_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  add_107 = arg194_1 = None
        add_108 = torch.ops.aten.add.Tensor(arg196_1, 1e-05);  arg196_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_269);  convolution_49 = unsqueeze_269 = None
        mul_86 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_271);  sub_43 = unsqueeze_271 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_273);  mul_86 = unsqueeze_273 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        add_109 = torch.ops.aten.add.Tensor(mul_87, unsqueeze_275);  mul_87 = unsqueeze_275 = None
        neg_21 = torch.ops.aten.neg.default(add_109)
        exp_27 = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_110 = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27 = torch.ops.aten.div.Tensor(add_109, add_110);  add_109 = add_110 = None
        convolution_50 = torch.ops.aten.convolution.default(div_27, arg199_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_27 = arg199_1 = None
        view_36 = torch.ops.aten.view.default(convolution_50, [1, 128, 4, 2, 4, 2]);  convolution_50 = None
        permute_4 = torch.ops.aten.permute.default(view_36, [0, 1, 3, 5, 2, 4]);  view_36 = None
        clone_4 = torch.ops.aten.clone.default(permute_4, memory_format = torch.contiguous_format);  permute_4 = None
        view_37 = torch.ops.aten.view.default(clone_4, [1, 128, 4, 16]);  clone_4 = None
        view_38 = torch.ops.aten.view.default(view_37, [1, 1, 128, 64])
        var_mean_14 = torch.ops.aten.var_mean.correction(view_38, [2, 3], correction = 0, keepdim = True)
        getitem_46 = var_mean_14[0]
        getitem_47 = var_mean_14[1];  var_mean_14 = None
        add_111 = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        sub_44 = torch.ops.aten.sub.Tensor(view_38, getitem_47);  view_38 = getitem_47 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_38);  sub_44 = rsqrt_38 = None
        view_39 = torch.ops.aten.view.default(mul_88, [1, 128, 4, 16]);  mul_88 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(arg200_1, 0);  arg200_1 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        mul_89 = torch.ops.aten.mul.Tensor(view_39, unsqueeze_278);  view_39 = unsqueeze_278 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(arg201_1, 0);  arg201_1 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(unsqueeze_279, 2);  unsqueeze_279 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, 3);  unsqueeze_280 = None
        add_112 = torch.ops.aten.add.Tensor(mul_89, unsqueeze_281);  mul_89 = unsqueeze_281 = None
        convolution_51 = torch.ops.aten.convolution.default(add_112, arg202_1, arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_112 = arg202_1 = arg203_1 = None
        split_with_sizes_6 = torch.ops.aten.split_with_sizes.default(convolution_51, [1, 128, 128], 1);  convolution_51 = None
        getitem_48 = split_with_sizes_6[0]
        getitem_49 = split_with_sizes_6[1]
        getitem_50 = split_with_sizes_6[2];  split_with_sizes_6 = None
        amax_6 = torch.ops.aten.amax.default(getitem_48, [-1], True)
        sub_45 = torch.ops.aten.sub.Tensor(getitem_48, amax_6);  getitem_48 = amax_6 = None
        exp_28 = torch.ops.aten.exp.default(sub_45);  sub_45 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(exp_28, [-1], True)
        div_28 = torch.ops.aten.div.Tensor(exp_28, sum_13);  exp_28 = sum_13 = None
        mul_90 = torch.ops.aten.mul.Tensor(getitem_49, div_28);  getitem_49 = div_28 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_90, [-1], True);  mul_90 = None
        relu_6 = torch.ops.aten.relu.default(getitem_50);  getitem_50 = None
        expand_6 = torch.ops.aten.expand.default(sum_14, [1, 128, 4, 16]);  sum_14 = None
        mul_91 = torch.ops.aten.mul.Tensor(relu_6, expand_6);  relu_6 = expand_6 = None
        convolution_52 = torch.ops.aten.convolution.default(mul_91, arg204_1, arg205_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_91 = arg204_1 = arg205_1 = None
        add_113 = torch.ops.aten.add.Tensor(view_37, convolution_52);  view_37 = convolution_52 = None
        view_40 = torch.ops.aten.view.default(add_113, [1, 1, 128, 64])
        var_mean_15 = torch.ops.aten.var_mean.correction(view_40, [2, 3], correction = 0, keepdim = True)
        getitem_51 = var_mean_15[0]
        getitem_52 = var_mean_15[1];  var_mean_15 = None
        add_114 = torch.ops.aten.add.Tensor(getitem_51, 1e-05);  getitem_51 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        sub_46 = torch.ops.aten.sub.Tensor(view_40, getitem_52);  view_40 = getitem_52 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_46, rsqrt_39);  sub_46 = rsqrt_39 = None
        view_41 = torch.ops.aten.view.default(mul_92, [1, 128, 4, 16]);  mul_92 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(arg206_1, 0);  arg206_1 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(unsqueeze_282, 2);  unsqueeze_282 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_41, unsqueeze_284);  view_41 = unsqueeze_284 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(arg207_1, 0);  arg207_1 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        add_115 = torch.ops.aten.add.Tensor(mul_93, unsqueeze_287);  mul_93 = unsqueeze_287 = None
        convolution_53 = torch.ops.aten.convolution.default(add_115, arg208_1, arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_115 = arg208_1 = arg209_1 = None
        neg_22 = torch.ops.aten.neg.default(convolution_53)
        exp_29 = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_116 = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29 = torch.ops.aten.div.Tensor(convolution_53, add_116);  convolution_53 = add_116 = None
        convolution_54 = torch.ops.aten.convolution.default(div_29, arg210_1, arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_29 = arg210_1 = arg211_1 = None
        add_117 = torch.ops.aten.add.Tensor(add_113, convolution_54);  add_113 = convolution_54 = None
        view_42 = torch.ops.aten.view.default(add_117, [1, 1, 128, 64])
        var_mean_16 = torch.ops.aten.var_mean.correction(view_42, [2, 3], correction = 0, keepdim = True)
        getitem_53 = var_mean_16[0]
        getitem_54 = var_mean_16[1];  var_mean_16 = None
        add_118 = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        sub_47 = torch.ops.aten.sub.Tensor(view_42, getitem_54);  view_42 = getitem_54 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_40);  sub_47 = rsqrt_40 = None
        view_43 = torch.ops.aten.view.default(mul_94, [1, 128, 4, 16]);  mul_94 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(arg212_1, 0);  arg212_1 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        mul_95 = torch.ops.aten.mul.Tensor(view_43, unsqueeze_290);  view_43 = unsqueeze_290 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(arg213_1, 0);  arg213_1 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(unsqueeze_291, 2);  unsqueeze_291 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, 3);  unsqueeze_292 = None
        add_119 = torch.ops.aten.add.Tensor(mul_95, unsqueeze_293);  mul_95 = unsqueeze_293 = None
        convolution_55 = torch.ops.aten.convolution.default(add_119, arg214_1, arg215_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_119 = arg214_1 = arg215_1 = None
        split_with_sizes_7 = torch.ops.aten.split_with_sizes.default(convolution_55, [1, 128, 128], 1);  convolution_55 = None
        getitem_55 = split_with_sizes_7[0]
        getitem_56 = split_with_sizes_7[1]
        getitem_57 = split_with_sizes_7[2];  split_with_sizes_7 = None
        amax_7 = torch.ops.aten.amax.default(getitem_55, [-1], True)
        sub_48 = torch.ops.aten.sub.Tensor(getitem_55, amax_7);  getitem_55 = amax_7 = None
        exp_30 = torch.ops.aten.exp.default(sub_48);  sub_48 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(exp_30, [-1], True)
        div_30 = torch.ops.aten.div.Tensor(exp_30, sum_15);  exp_30 = sum_15 = None
        mul_96 = torch.ops.aten.mul.Tensor(getitem_56, div_30);  getitem_56 = div_30 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_96, [-1], True);  mul_96 = None
        relu_7 = torch.ops.aten.relu.default(getitem_57);  getitem_57 = None
        expand_7 = torch.ops.aten.expand.default(sum_16, [1, 128, 4, 16]);  sum_16 = None
        mul_97 = torch.ops.aten.mul.Tensor(relu_7, expand_7);  relu_7 = expand_7 = None
        convolution_56 = torch.ops.aten.convolution.default(mul_97, arg216_1, arg217_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_97 = arg216_1 = arg217_1 = None
        add_120 = torch.ops.aten.add.Tensor(add_117, convolution_56);  add_117 = convolution_56 = None
        view_44 = torch.ops.aten.view.default(add_120, [1, 1, 128, 64])
        var_mean_17 = torch.ops.aten.var_mean.correction(view_44, [2, 3], correction = 0, keepdim = True)
        getitem_58 = var_mean_17[0]
        getitem_59 = var_mean_17[1];  var_mean_17 = None
        add_121 = torch.ops.aten.add.Tensor(getitem_58, 1e-05);  getitem_58 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        sub_49 = torch.ops.aten.sub.Tensor(view_44, getitem_59);  view_44 = getitem_59 = None
        mul_98 = torch.ops.aten.mul.Tensor(sub_49, rsqrt_41);  sub_49 = rsqrt_41 = None
        view_45 = torch.ops.aten.view.default(mul_98, [1, 128, 4, 16]);  mul_98 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(arg218_1, 0);  arg218_1 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(unsqueeze_294, 2);  unsqueeze_294 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(unsqueeze_295, 3);  unsqueeze_295 = None
        mul_99 = torch.ops.aten.mul.Tensor(view_45, unsqueeze_296);  view_45 = unsqueeze_296 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(arg219_1, 0);  arg219_1 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(unsqueeze_297, 2);  unsqueeze_297 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, 3);  unsqueeze_298 = None
        add_122 = torch.ops.aten.add.Tensor(mul_99, unsqueeze_299);  mul_99 = unsqueeze_299 = None
        convolution_57 = torch.ops.aten.convolution.default(add_122, arg220_1, arg221_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_122 = arg220_1 = arg221_1 = None
        neg_23 = torch.ops.aten.neg.default(convolution_57)
        exp_31 = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_123 = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31 = torch.ops.aten.div.Tensor(convolution_57, add_123);  convolution_57 = add_123 = None
        convolution_58 = torch.ops.aten.convolution.default(div_31, arg222_1, arg223_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_31 = arg222_1 = arg223_1 = None
        add_124 = torch.ops.aten.add.Tensor(add_120, convolution_58);  add_120 = convolution_58 = None
        view_46 = torch.ops.aten.view.default(add_124, [1, 1, 128, 64])
        var_mean_18 = torch.ops.aten.var_mean.correction(view_46, [2, 3], correction = 0, keepdim = True)
        getitem_60 = var_mean_18[0]
        getitem_61 = var_mean_18[1];  var_mean_18 = None
        add_125 = torch.ops.aten.add.Tensor(getitem_60, 1e-05);  getitem_60 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        sub_50 = torch.ops.aten.sub.Tensor(view_46, getitem_61);  view_46 = getitem_61 = None
        mul_100 = torch.ops.aten.mul.Tensor(sub_50, rsqrt_42);  sub_50 = rsqrt_42 = None
        view_47 = torch.ops.aten.view.default(mul_100, [1, 128, 4, 16]);  mul_100 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(arg224_1, 0);  arg224_1 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, 2);  unsqueeze_300 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(unsqueeze_301, 3);  unsqueeze_301 = None
        mul_101 = torch.ops.aten.mul.Tensor(view_47, unsqueeze_302);  view_47 = unsqueeze_302 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(arg225_1, 0);  arg225_1 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(unsqueeze_303, 2);  unsqueeze_303 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(unsqueeze_304, 3);  unsqueeze_304 = None
        add_126 = torch.ops.aten.add.Tensor(mul_101, unsqueeze_305);  mul_101 = unsqueeze_305 = None
        convolution_59 = torch.ops.aten.convolution.default(add_126, arg226_1, arg227_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_126 = arg226_1 = arg227_1 = None
        split_with_sizes_8 = torch.ops.aten.split_with_sizes.default(convolution_59, [1, 128, 128], 1);  convolution_59 = None
        getitem_62 = split_with_sizes_8[0]
        getitem_63 = split_with_sizes_8[1]
        getitem_64 = split_with_sizes_8[2];  split_with_sizes_8 = None
        amax_8 = torch.ops.aten.amax.default(getitem_62, [-1], True)
        sub_51 = torch.ops.aten.sub.Tensor(getitem_62, amax_8);  getitem_62 = amax_8 = None
        exp_32 = torch.ops.aten.exp.default(sub_51);  sub_51 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(exp_32, [-1], True)
        div_32 = torch.ops.aten.div.Tensor(exp_32, sum_17);  exp_32 = sum_17 = None
        mul_102 = torch.ops.aten.mul.Tensor(getitem_63, div_32);  getitem_63 = div_32 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(mul_102, [-1], True);  mul_102 = None
        relu_8 = torch.ops.aten.relu.default(getitem_64);  getitem_64 = None
        expand_8 = torch.ops.aten.expand.default(sum_18, [1, 128, 4, 16]);  sum_18 = None
        mul_103 = torch.ops.aten.mul.Tensor(relu_8, expand_8);  relu_8 = expand_8 = None
        convolution_60 = torch.ops.aten.convolution.default(mul_103, arg228_1, arg229_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_103 = arg228_1 = arg229_1 = None
        add_127 = torch.ops.aten.add.Tensor(add_124, convolution_60);  add_124 = convolution_60 = None
        view_48 = torch.ops.aten.view.default(add_127, [1, 1, 128, 64])
        var_mean_19 = torch.ops.aten.var_mean.correction(view_48, [2, 3], correction = 0, keepdim = True)
        getitem_65 = var_mean_19[0]
        getitem_66 = var_mean_19[1];  var_mean_19 = None
        add_128 = torch.ops.aten.add.Tensor(getitem_65, 1e-05);  getitem_65 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_128);  add_128 = None
        sub_52 = torch.ops.aten.sub.Tensor(view_48, getitem_66);  view_48 = getitem_66 = None
        mul_104 = torch.ops.aten.mul.Tensor(sub_52, rsqrt_43);  sub_52 = rsqrt_43 = None
        view_49 = torch.ops.aten.view.default(mul_104, [1, 128, 4, 16]);  mul_104 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(arg230_1, 0);  arg230_1 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(unsqueeze_306, 2);  unsqueeze_306 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(unsqueeze_307, 3);  unsqueeze_307 = None
        mul_105 = torch.ops.aten.mul.Tensor(view_49, unsqueeze_308);  view_49 = unsqueeze_308 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(arg231_1, 0);  arg231_1 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(unsqueeze_309, 2);  unsqueeze_309 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None
        add_129 = torch.ops.aten.add.Tensor(mul_105, unsqueeze_311);  mul_105 = unsqueeze_311 = None
        convolution_61 = torch.ops.aten.convolution.default(add_129, arg232_1, arg233_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_129 = arg232_1 = arg233_1 = None
        neg_24 = torch.ops.aten.neg.default(convolution_61)
        exp_33 = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_130 = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33 = torch.ops.aten.div.Tensor(convolution_61, add_130);  convolution_61 = add_130 = None
        convolution_62 = torch.ops.aten.convolution.default(div_33, arg234_1, arg235_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_33 = arg234_1 = arg235_1 = None
        add_131 = torch.ops.aten.add.Tensor(add_127, convolution_62);  add_127 = convolution_62 = None
        view_50 = torch.ops.aten.view.default(add_131, [1, 1, 128, 64]);  add_131 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(view_50, [2, 3], correction = 0, keepdim = True)
        getitem_67 = var_mean_20[0]
        getitem_68 = var_mean_20[1];  var_mean_20 = None
        add_132 = torch.ops.aten.add.Tensor(getitem_67, 1e-05);  getitem_67 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        sub_53 = torch.ops.aten.sub.Tensor(view_50, getitem_68);  view_50 = getitem_68 = None
        mul_106 = torch.ops.aten.mul.Tensor(sub_53, rsqrt_44);  sub_53 = rsqrt_44 = None
        view_51 = torch.ops.aten.view.default(mul_106, [1, 128, 4, 16]);  mul_106 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(arg236_1, 0);  arg236_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, 2);  unsqueeze_312 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(unsqueeze_313, 3);  unsqueeze_313 = None
        mul_107 = torch.ops.aten.mul.Tensor(view_51, unsqueeze_314);  view_51 = unsqueeze_314 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(arg237_1, 0);  arg237_1 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(unsqueeze_315, 2);  unsqueeze_315 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, 3);  unsqueeze_316 = None
        add_133 = torch.ops.aten.add.Tensor(mul_107, unsqueeze_317);  mul_107 = unsqueeze_317 = None
        view_52 = torch.ops.aten.view.default(add_133, [1, 128, 2, 2, 4, 4]);  add_133 = None
        permute_5 = torch.ops.aten.permute.default(view_52, [0, 1, 4, 2, 5, 3]);  view_52 = None
        clone_5 = torch.ops.aten.clone.default(permute_5, memory_format = torch.contiguous_format);  permute_5 = None
        view_53 = torch.ops.aten.view.default(clone_5, [1, 128, 8, 8]);  clone_5 = None
        convolution_63 = torch.ops.aten.convolution.default(view_53, arg238_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_53 = arg238_1 = None
        add_134 = torch.ops.aten.add.Tensor(arg240_1, 1e-05);  arg240_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        sub_54 = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_319);  convolution_63 = unsqueeze_319 = None
        mul_108 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_321);  sub_54 = unsqueeze_321 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_323);  mul_108 = unsqueeze_323 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        add_135 = torch.ops.aten.add.Tensor(mul_109, unsqueeze_325);  mul_109 = unsqueeze_325 = None
        mean = torch.ops.aten.mean.dim(add_135, [-1, -2], True);  add_135 = None
        view_54 = torch.ops.aten.view.default(mean, [1, 256]);  mean = None
        permute_6 = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        addmm = torch.ops.aten.addmm.default(arg244_1, view_54, permute_6);  arg244_1 = view_54 = permute_6 = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf0, (16, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 786432, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 256, 256), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf2, (16,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf5, (16,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf6, (32, 16, 1, 1), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf7, (32,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf8, (32,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf9, (32,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf10, (32,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf11, (32, 1, 3, 3), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf12, (32,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf13, (32,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf14, (32,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf15, (32,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf16, (32, 32, 1, 1), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf17, (32,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf18, (32,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf19, (32,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf20, (32,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf21, (64, 32, 1, 1), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf22, (64,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf23, (64,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf24, (64,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf25, (64,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf26, (64, 1, 3, 3), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf27, (64,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf28, (64,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf29, (64,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf30, (64,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf31, (64, 64, 1, 1), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf32, (64,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf33, (64,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf34, (64,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf35, (64,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf36, (128, 64, 1, 1), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf37, (128,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf38, (128,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf39, (128,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf40, (128,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf41, (128, 1, 3, 3), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf42, (128,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf43, (128,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf44, (128,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf45, (128,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf46, (64, 128, 1, 1), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf47, (64,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf48, (64,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf49, (64,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf50, (64,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf51, (128, 64, 1, 1), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf52, (128,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf53, (128,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf54, (128,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf55, (128,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf56, (128, 1, 3, 3), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf57, (128,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf58, (128,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf59, (128,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf60, (128,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf61, (128, 128, 1, 1), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf62, (128,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf63, (128,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf64, (128,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf65, (128,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf66, (128, 1, 3, 3), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf67, (128,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf68, (128,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf69, (128,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf70, (128,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf71, (64, 128, 1, 1), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf72, (64,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf73, (64,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 33024, device=device(type='cuda', index=0))
    reader.tensor(buf74, (129, 64, 1, 1), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 516, device=device(type='cuda', index=0))
    reader.tensor(buf75, (129,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf76, (64, 64, 1, 1), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf77, (64,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf78, (64,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf79, (64,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf80, (128, 64, 1, 1), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf81, (128,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf82, (64, 128, 1, 1), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf83, (64,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf84, (64,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf85, (64,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 33024, device=device(type='cuda', index=0))
    reader.tensor(buf86, (129, 64, 1, 1), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 516, device=device(type='cuda', index=0))
    reader.tensor(buf87, (129,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf88, (64, 64, 1, 1), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf89, (64,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf90, (64,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf91, (64,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf92, (128, 64, 1, 1), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf93, (128,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf94, (64, 128, 1, 1), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf95, (64,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf96, (64,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf97, (64,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf98, (128, 64, 1, 1), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf99, (128,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf100, (128,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf101, (128,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf102, (128,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf103, (256, 128, 1, 1), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf104, (256,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf105, (256,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf106, (256,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf107, (256,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf108, (256, 1, 3, 3), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf109, (256,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf110, (256,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf111, (256,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf112, (256,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf113, (192, 256, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf114, (192,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf115, (192,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf116, (192,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf117, (192,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf118, (192, 1, 3, 3), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf119, (192,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf120, (192,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf121, (192,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf122, (192,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf123, (96, 192, 1, 1), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf124, (96,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf125, (96,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 74112, device=device(type='cuda', index=0))
    reader.tensor(buf126, (193, 96, 1, 1), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 772, device=device(type='cuda', index=0))
    reader.tensor(buf127, (193,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf128, (96, 96, 1, 1), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf129, (96,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf130, (96,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf131, (96,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf132, (192, 96, 1, 1), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf133, (192,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf134, (96, 192, 1, 1), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf135, (96,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf136, (96,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf137, (96,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 74112, device=device(type='cuda', index=0))
    reader.tensor(buf138, (193, 96, 1, 1), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 772, device=device(type='cuda', index=0))
    reader.tensor(buf139, (193,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf140, (96, 96, 1, 1), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf141, (96,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf142, (96,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf143, (96,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf144, (192, 96, 1, 1), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf145, (192,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf146, (96, 192, 1, 1), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf147, (96,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf148, (96,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf149, (96,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 74112, device=device(type='cuda', index=0))
    reader.tensor(buf150, (193, 96, 1, 1), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 772, device=device(type='cuda', index=0))
    reader.tensor(buf151, (193,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf152, (96, 96, 1, 1), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf153, (96,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf154, (96,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf155, (96,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf156, (192, 96, 1, 1), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf157, (192,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf158, (96, 192, 1, 1), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf159, (96,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf160, (96,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf161, (96,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 74112, device=device(type='cuda', index=0))
    reader.tensor(buf162, (193, 96, 1, 1), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 772, device=device(type='cuda', index=0))
    reader.tensor(buf163, (193,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf164, (96, 96, 1, 1), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf165, (96,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf166, (96,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf167, (96,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf168, (192, 96, 1, 1), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf169, (192,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf170, (96, 192, 1, 1), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf171, (96,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf172, (96,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf173, (96,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf174, (192, 96, 1, 1), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf175, (192,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf176, (192,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf177, (192,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf178, (192,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 294912, device=device(type='cuda', index=0))
    reader.tensor(buf179, (384, 192, 1, 1), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf180, (384,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf181, (384,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf182, (384,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf183, (384,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf184, (384, 1, 3, 3), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf185, (384,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf186, (384,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf187, (384,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf188, (384,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf189, (256, 384, 1, 1), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf190, (256,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf191, (256,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf192, (256,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf193, (256,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf194, (256, 1, 3, 3), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf195, (256,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf196, (256,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf197, (256,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf198, (256,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf199, (128, 256, 1, 1), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf200, (128,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf201, (128,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 131584, device=device(type='cuda', index=0))
    reader.tensor(buf202, (257, 128, 1, 1), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 1028, device=device(type='cuda', index=0))
    reader.tensor(buf203, (257,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf204, (128, 128, 1, 1), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf205, (128,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf206, (128,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf207, (128,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf208, (256, 128, 1, 1), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf209, (256,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf210, (128, 256, 1, 1), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf211, (128,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf212, (128,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf213, (128,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 131584, device=device(type='cuda', index=0))
    reader.tensor(buf214, (257, 128, 1, 1), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 1028, device=device(type='cuda', index=0))
    reader.tensor(buf215, (257,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf216, (128, 128, 1, 1), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf217, (128,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf218, (128,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf219, (128,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf220, (256, 128, 1, 1), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf221, (256,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf222, (128, 256, 1, 1), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf223, (128,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf224, (128,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf225, (128,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 131584, device=device(type='cuda', index=0))
    reader.tensor(buf226, (257, 128, 1, 1), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 1028, device=device(type='cuda', index=0))
    reader.tensor(buf227, (257,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 65536, device=device(type='cuda', index=0))
    reader.tensor(buf228, (128, 128, 1, 1), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf229, (128,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf230, (128,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf231, (128,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf232, (256, 128, 1, 1), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf233, (256,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf234, (128, 256, 1, 1), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf235, (128,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf236, (128,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf237, (128,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf238, (256, 128, 1, 1), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf239, (256,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf240, (256,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf241, (256,), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf242, (256,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 1024000, device=device(type='cuda', index=0))
    reader.tensor(buf243, (1000, 256), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf244, (1000,), is_leaf=True)  # arg244_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
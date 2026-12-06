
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/variants/timm10-P/B'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1):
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
        relu = torch.ops.aten.relu.default(add_1);  add_1 = None
        convolution_1 = torch.ops.aten.convolution.default(relu, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  relu = arg6_1 = None
        add_2 = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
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
        add_3 = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        relu_1 = torch.ops.aten.relu.default(add_3);  add_3 = None
        convolution_2 = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_1 = arg11_1 = None
        add_4 = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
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
        add_5 = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None
        convolution_3 = torch.ops.aten.convolution.default(add_5, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_5 = arg16_1 = None
        add_6 = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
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
        add_7 = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None
        relu_2 = torch.ops.aten.relu.default(add_7);  add_7 = None
        convolution_4 = torch.ops.aten.convolution.default(relu_2, arg21_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  relu_2 = arg21_1 = None
        add_8 = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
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
        add_9 = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None
        relu_3 = torch.ops.aten.relu.default(add_9);  add_9 = None
        convolution_5 = torch.ops.aten.convolution.default(relu_3, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_3 = arg26_1 = None
        add_10 = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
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
        add_11 = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None
        convolution_6 = torch.ops.aten.convolution.default(add_11, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg31_1 = None
        add_12 = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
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
        add_13 = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        relu_4 = torch.ops.aten.relu.default(add_13);  add_13 = None
        convolution_7 = torch.ops.aten.convolution.default(relu_4, arg36_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  relu_4 = arg36_1 = None
        add_14 = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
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
        add_15 = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None
        relu_5 = torch.ops.aten.relu.default(add_15);  add_15 = None
        convolution_8 = torch.ops.aten.convolution.default(relu_5, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_5 = arg41_1 = None
        add_16 = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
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
        add_17 = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None
        add_18 = torch.ops.aten.add.Tensor(add_17, add_11);  add_17 = add_11 = None
        convolution_9 = torch.ops.aten.convolution.default(add_18, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_18 = arg46_1 = None
        add_19 = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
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
        add_20 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None
        relu_6 = torch.ops.aten.relu.default(add_20);  add_20 = None
        convolution_10 = torch.ops.aten.convolution.default(relu_6, arg51_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 72);  relu_6 = arg51_1 = None
        add_21 = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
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
        add_22 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None
        relu_7 = torch.ops.aten.relu.default(add_22);  add_22 = None
        mean = torch.ops.aten.mean.dim(relu_7, [2, 3], True)
        view = torch.ops.aten.view.default(mean, [1, 72]);  mean = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1 = torch.ops.aten.view.default(arg56_1, [6, 72]);  arg56_1 = None
        mul_22 = torch.ops.aten.mul.Tensor(unsqueeze_88, view_1);  unsqueeze_88 = view_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_22, [-1]);  mul_22 = None
        add_23 = torch.ops.aten.add.Tensor(sum_1, arg57_1);  sum_1 = arg57_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(add_23, 2);  add_23 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(unsqueeze_89, 3);  unsqueeze_89 = None
        relu_8 = torch.ops.aten.relu.default(unsqueeze_90);  unsqueeze_90 = None
        squeeze = torch.ops.aten.squeeze.dim(relu_8, 3);  relu_8 = None
        squeeze_1 = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None
        view_4 = torch.ops.aten.view.default(arg58_1, [72, 6]);  arg58_1 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(unsqueeze_97, 3);  unsqueeze_97 = None
        view_5 = torch.ops.aten.view.default(unsqueeze_98, [1, 6]);  unsqueeze_98 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        mul_23 = torch.ops.aten.mul.Tensor(unsqueeze_99, view_4);  unsqueeze_99 = view_4 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_23, [-1]);  mul_23 = None
        add_24 = torch.ops.aten.add.Tensor(sum_2, arg59_1);  sum_2 = arg59_1 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(add_24, 2);  add_24 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, 3);  unsqueeze_100 = None
        sigmoid = torch.ops.aten.sigmoid.default(unsqueeze_101);  unsqueeze_101 = None
        mul_24 = torch.ops.aten.mul.Tensor(relu_7, sigmoid);  relu_7 = sigmoid = None
        convolution_11 = torch.ops.aten.convolution.default(mul_24, arg60_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_24 = arg60_1 = None
        add_25 = torch.ops.aten.add.Tensor(arg62_1, 1e-05);  arg62_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_103);  convolution_11 = unsqueeze_103 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_105);  sub_11 = unsqueeze_105 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_107);  mul_25 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_26 = torch.ops.aten.add.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        convolution_12 = torch.ops.aten.convolution.default(add_26, arg65_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg65_1 = None
        add_27 = torch.ops.aten.add.Tensor(arg67_1, 1e-05);  arg67_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_111);  convolution_12 = unsqueeze_111 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_113);  sub_12 = unsqueeze_113 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_115);  mul_27 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_28 = torch.ops.aten.add.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        relu_9 = torch.ops.aten.relu.default(add_28);  add_28 = None
        convolution_13 = torch.ops.aten.convolution.default(relu_9, arg70_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 96);  relu_9 = arg70_1 = None
        add_29 = torch.ops.aten.add.Tensor(arg72_1, 1e-05);  arg72_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_119);  convolution_13 = unsqueeze_119 = None
        mul_29 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_121);  sub_13 = unsqueeze_121 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_30 = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_123);  mul_29 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        add_30 = torch.ops.aten.add.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        relu_10 = torch.ops.aten.relu.default(add_30);  add_30 = None
        mean_1 = torch.ops.aten.mean.dim(relu_10, [2, 3], True)
        view_6 = torch.ops.aten.view.default(mean_1, [1, 96]);  mean_1 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7 = torch.ops.aten.view.default(arg75_1, [8, 96]);  arg75_1 = None
        mul_31 = torch.ops.aten.mul.Tensor(unsqueeze_126, view_7);  unsqueeze_126 = view_7 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_31, [-1]);  mul_31 = None
        add_31 = torch.ops.aten.add.Tensor(sum_3, arg76_1);  sum_3 = arg76_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(add_31, 2);  add_31 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(unsqueeze_127, 3);  unsqueeze_127 = None
        relu_11 = torch.ops.aten.relu.default(unsqueeze_128);  unsqueeze_128 = None
        squeeze_2 = torch.ops.aten.squeeze.dim(relu_11, 3);  relu_11 = None
        squeeze_3 = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None
        view_10 = torch.ops.aten.view.default(arg77_1, [96, 8]);  arg77_1 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(unsqueeze_135, 3);  unsqueeze_135 = None
        view_11 = torch.ops.aten.view.default(unsqueeze_136, [1, 8]);  unsqueeze_136 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_32 = torch.ops.aten.mul.Tensor(unsqueeze_137, view_10);  unsqueeze_137 = view_10 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_32, [-1]);  mul_32 = None
        add_32 = torch.ops.aten.add.Tensor(sum_4, arg78_1);  sum_4 = arg78_1 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(add_32, 2);  add_32 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, 3);  unsqueeze_138 = None
        sigmoid_1 = torch.ops.aten.sigmoid.default(unsqueeze_139);  unsqueeze_139 = None
        mul_33 = torch.ops.aten.mul.Tensor(relu_10, sigmoid_1);  relu_10 = sigmoid_1 = None
        convolution_14 = torch.ops.aten.convolution.default(mul_33, arg79_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_33 = arg79_1 = None
        add_33 = torch.ops.aten.add.Tensor(arg81_1, 1e-05);  arg81_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_141);  convolution_14 = unsqueeze_141 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_143);  sub_14 = unsqueeze_143 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_145);  mul_34 = unsqueeze_145 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        add_34 = torch.ops.aten.add.Tensor(mul_35, unsqueeze_147);  mul_35 = unsqueeze_147 = None
        add_35 = torch.ops.aten.add.Tensor(add_34, add_26);  add_34 = add_26 = None
        convolution_15 = torch.ops.aten.convolution.default(add_35, arg84_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg84_1 = None
        add_36 = torch.ops.aten.add.Tensor(arg86_1, 1e-05);  arg86_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_149);  convolution_15 = unsqueeze_149 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_151);  sub_15 = unsqueeze_151 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_153);  mul_36 = unsqueeze_153 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(arg88_1, -1);  arg88_1 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        add_37 = torch.ops.aten.add.Tensor(mul_37, unsqueeze_155);  mul_37 = unsqueeze_155 = None
        relu_12 = torch.ops.aten.relu.default(add_37);  add_37 = None
        convolution_16 = torch.ops.aten.convolution.default(relu_12, arg89_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 96);  relu_12 = arg89_1 = None
        add_38 = torch.ops.aten.add.Tensor(arg91_1, 1e-05);  arg91_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_157);  convolution_16 = unsqueeze_157 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_159);  sub_16 = unsqueeze_159 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_161);  mul_38 = unsqueeze_161 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_39 = torch.ops.aten.add.Tensor(mul_39, unsqueeze_163);  mul_39 = unsqueeze_163 = None
        relu_13 = torch.ops.aten.relu.default(add_39);  add_39 = None
        mean_2 = torch.ops.aten.mean.dim(relu_13, [2, 3], True)
        view_12 = torch.ops.aten.view.default(mean_2, [1, 96]);  mean_2 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13 = torch.ops.aten.view.default(arg94_1, [8, 96]);  arg94_1 = None
        mul_40 = torch.ops.aten.mul.Tensor(unsqueeze_164, view_13);  unsqueeze_164 = view_13 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_40, [-1]);  mul_40 = None
        add_40 = torch.ops.aten.add.Tensor(sum_5, arg95_1);  sum_5 = arg95_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(unsqueeze_165, 3);  unsqueeze_165 = None
        relu_14 = torch.ops.aten.relu.default(unsqueeze_166);  unsqueeze_166 = None
        squeeze_4 = torch.ops.aten.squeeze.dim(relu_14, 3);  relu_14 = None
        squeeze_5 = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None
        view_16 = torch.ops.aten.view.default(arg96_1, [96, 8]);  arg96_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(unsqueeze_173, 3);  unsqueeze_173 = None
        view_17 = torch.ops.aten.view.default(unsqueeze_174, [1, 8]);  unsqueeze_174 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        mul_41 = torch.ops.aten.mul.Tensor(unsqueeze_175, view_16);  unsqueeze_175 = view_16 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_41, [-1]);  mul_41 = None
        add_41 = torch.ops.aten.add.Tensor(sum_6, arg97_1);  sum_6 = arg97_1 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(add_41, 2);  add_41 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, 3);  unsqueeze_176 = None
        sigmoid_2 = torch.ops.aten.sigmoid.default(unsqueeze_177);  unsqueeze_177 = None
        mul_42 = torch.ops.aten.mul.Tensor(relu_13, sigmoid_2);  relu_13 = sigmoid_2 = None
        convolution_17 = torch.ops.aten.convolution.default(mul_42, arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_42 = arg98_1 = None
        add_42 = torch.ops.aten.add.Tensor(arg100_1, 1e-05);  arg100_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_179);  convolution_17 = unsqueeze_179 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_181);  sub_17 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_183);  mul_43 = unsqueeze_183 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        add_43 = torch.ops.aten.add.Tensor(mul_44, unsqueeze_185);  mul_44 = unsqueeze_185 = None
        add_44 = torch.ops.aten.add.Tensor(add_43, add_35);  add_43 = add_35 = None
        convolution_18 = torch.ops.aten.convolution.default(add_44, arg103_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_44 = arg103_1 = None
        add_45 = torch.ops.aten.add.Tensor(arg105_1, 1e-05);  arg105_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_187);  convolution_18 = unsqueeze_187 = None
        mul_45 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_189);  sub_18 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_191);  mul_45 = unsqueeze_191 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        add_46 = torch.ops.aten.add.Tensor(mul_46, unsqueeze_193);  mul_46 = unsqueeze_193 = None
        relu_15 = torch.ops.aten.relu.default(add_46);  add_46 = None
        convolution_19 = torch.ops.aten.convolution.default(relu_15, arg108_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 192);  relu_15 = arg108_1 = None
        add_47 = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_195);  convolution_19 = unsqueeze_195 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_197);  sub_19 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_199);  mul_47 = unsqueeze_199 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        add_48 = torch.ops.aten.add.Tensor(mul_48, unsqueeze_201);  mul_48 = unsqueeze_201 = None
        relu_16 = torch.ops.aten.relu.default(add_48);  add_48 = None
        convolution_20 = torch.ops.aten.convolution.default(relu_16, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg113_1 = None
        add_49 = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_203);  convolution_20 = unsqueeze_203 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_205);  sub_20 = unsqueeze_205 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_207);  mul_49 = unsqueeze_207 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        add_50 = torch.ops.aten.add.Tensor(mul_50, unsqueeze_209);  mul_50 = unsqueeze_209 = None
        convolution_21 = torch.ops.aten.convolution.default(add_50, arg118_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg118_1 = None
        add_51 = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_211);  convolution_21 = unsqueeze_211 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_213);  sub_21 = unsqueeze_213 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_215);  mul_51 = unsqueeze_215 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_52 = torch.ops.aten.add.Tensor(mul_52, unsqueeze_217);  mul_52 = unsqueeze_217 = None
        relu_17 = torch.ops.aten.relu.default(add_52);  add_52 = None
        convolution_22 = torch.ops.aten.convolution.default(relu_17, arg123_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_17 = arg123_1 = None
        add_53 = torch.ops.aten.add.Tensor(arg125_1, 1e-05);  arg125_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_219);  convolution_22 = unsqueeze_219 = None
        mul_53 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_221);  sub_22 = unsqueeze_221 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_223);  mul_53 = unsqueeze_223 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        add_54 = torch.ops.aten.add.Tensor(mul_54, unsqueeze_225);  mul_54 = unsqueeze_225 = None
        relu_18 = torch.ops.aten.relu.default(add_54);  add_54 = None
        convolution_23 = torch.ops.aten.convolution.default(relu_18, arg128_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_18 = arg128_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_227);  convolution_23 = unsqueeze_227 = None
        mul_55 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_229);  sub_23 = unsqueeze_229 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_231);  mul_55 = unsqueeze_231 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        add_56 = torch.ops.aten.add.Tensor(mul_56, unsqueeze_233);  mul_56 = unsqueeze_233 = None
        add_57 = torch.ops.aten.add.Tensor(add_56, add_50);  add_56 = add_50 = None
        convolution_24 = torch.ops.aten.convolution.default(add_57, arg133_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg133_1 = None
        add_58 = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_235);  convolution_24 = unsqueeze_235 = None
        mul_57 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_237);  sub_24 = unsqueeze_237 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_239);  mul_57 = unsqueeze_239 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        add_59 = torch.ops.aten.add.Tensor(mul_58, unsqueeze_241);  mul_58 = unsqueeze_241 = None
        relu_19 = torch.ops.aten.relu.default(add_59);  add_59 = None
        convolution_25 = torch.ops.aten.convolution.default(relu_19, arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_19 = arg138_1 = None
        add_60 = torch.ops.aten.add.Tensor(arg140_1, 1e-05);  arg140_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_243);  convolution_25 = unsqueeze_243 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_245);  sub_25 = unsqueeze_245 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_247);  mul_59 = unsqueeze_247 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        add_61 = torch.ops.aten.add.Tensor(mul_60, unsqueeze_249);  mul_60 = unsqueeze_249 = None
        relu_20 = torch.ops.aten.relu.default(add_61);  add_61 = None
        convolution_26 = torch.ops.aten.convolution.default(relu_20, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_20 = arg143_1 = None
        add_62 = torch.ops.aten.add.Tensor(arg145_1, 1e-05);  arg145_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_251);  convolution_26 = unsqueeze_251 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_253);  sub_26 = unsqueeze_253 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_255);  mul_61 = unsqueeze_255 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        add_63 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_257);  mul_62 = unsqueeze_257 = None
        add_64 = torch.ops.aten.add.Tensor(add_63, add_57);  add_63 = add_57 = None
        convolution_27 = torch.ops.aten.convolution.default(add_64, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg148_1 = None
        add_65 = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_259);  convolution_27 = unsqueeze_259 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_261);  sub_27 = unsqueeze_261 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_263);  mul_63 = unsqueeze_263 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        add_66 = torch.ops.aten.add.Tensor(mul_64, unsqueeze_265);  mul_64 = unsqueeze_265 = None
        relu_21 = torch.ops.aten.relu.default(add_66);  add_66 = None
        convolution_28 = torch.ops.aten.convolution.default(relu_21, arg153_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_21 = arg153_1 = None
        add_67 = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_267);  convolution_28 = unsqueeze_267 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_269);  sub_28 = unsqueeze_269 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_271);  mul_65 = unsqueeze_271 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        add_68 = torch.ops.aten.add.Tensor(mul_66, unsqueeze_273);  mul_66 = unsqueeze_273 = None
        relu_22 = torch.ops.aten.relu.default(add_68);  add_68 = None
        convolution_29 = torch.ops.aten.convolution.default(relu_22, arg158_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_22 = arg158_1 = None
        add_69 = torch.ops.aten.add.Tensor(arg160_1, 1e-05);  arg160_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_275);  convolution_29 = unsqueeze_275 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_277);  sub_29 = unsqueeze_277 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_279);  mul_67 = unsqueeze_279 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        add_70 = torch.ops.aten.add.Tensor(mul_68, unsqueeze_281);  mul_68 = unsqueeze_281 = None
        add_71 = torch.ops.aten.add.Tensor(add_70, add_64);  add_70 = add_64 = None
        convolution_30 = torch.ops.aten.convolution.default(add_71, arg163_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_71 = arg163_1 = None
        add_72 = torch.ops.aten.add.Tensor(arg165_1, 1e-05);  arg165_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_283);  convolution_30 = unsqueeze_283 = None
        mul_69 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_285);  sub_30 = unsqueeze_285 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_287);  mul_69 = unsqueeze_287 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        add_73 = torch.ops.aten.add.Tensor(mul_70, unsqueeze_289);  mul_70 = unsqueeze_289 = None
        relu_23 = torch.ops.aten.relu.default(add_73);  add_73 = None
        convolution_31 = torch.ops.aten.convolution.default(relu_23, arg168_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_23 = arg168_1 = None
        add_74 = torch.ops.aten.add.Tensor(arg170_1, 1e-05);  arg170_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_291);  convolution_31 = unsqueeze_291 = None
        mul_71 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_293);  sub_31 = unsqueeze_293 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_295);  mul_71 = unsqueeze_295 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        add_75 = torch.ops.aten.add.Tensor(mul_72, unsqueeze_297);  mul_72 = unsqueeze_297 = None
        relu_24 = torch.ops.aten.relu.default(add_75);  add_75 = None
        mean_3 = torch.ops.aten.mean.dim(relu_24, [2, 3], True)
        view_18 = torch.ops.aten.view.default(mean_3, [1, 384]);  mean_3 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19 = torch.ops.aten.view.default(arg173_1, [16, 384]);  arg173_1 = None
        mul_73 = torch.ops.aten.mul.Tensor(unsqueeze_298, view_19);  unsqueeze_298 = view_19 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_73, [-1]);  mul_73 = None
        add_76 = torch.ops.aten.add.Tensor(sum_7, arg174_1);  sum_7 = arg174_1 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(unsqueeze_299, 3);  unsqueeze_299 = None
        relu_25 = torch.ops.aten.relu.default(unsqueeze_300);  unsqueeze_300 = None
        squeeze_6 = torch.ops.aten.squeeze.dim(relu_25, 3);  relu_25 = None
        squeeze_7 = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None
        view_22 = torch.ops.aten.view.default(arg175_1, [384, 16]);  arg175_1 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(unsqueeze_307, 3);  unsqueeze_307 = None
        view_23 = torch.ops.aten.view.default(unsqueeze_308, [1, 16]);  unsqueeze_308 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        mul_74 = torch.ops.aten.mul.Tensor(unsqueeze_309, view_22);  unsqueeze_309 = view_22 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_74, [-1]);  mul_74 = None
        add_77 = torch.ops.aten.add.Tensor(sum_8, arg176_1);  sum_8 = arg176_1 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(add_77, 2);  add_77 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None
        sigmoid_3 = torch.ops.aten.sigmoid.default(unsqueeze_311);  unsqueeze_311 = None
        mul_75 = torch.ops.aten.mul.Tensor(relu_24, sigmoid_3);  relu_24 = sigmoid_3 = None
        convolution_32 = torch.ops.aten.convolution.default(mul_75, arg177_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_75 = arg177_1 = None
        add_78 = torch.ops.aten.add.Tensor(arg179_1, 1e-05);  arg179_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_313);  convolution_32 = unsqueeze_313 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_315);  sub_32 = unsqueeze_315 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_317);  mul_76 = unsqueeze_317 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_79 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_319);  mul_77 = unsqueeze_319 = None
        convolution_33 = torch.ops.aten.convolution.default(add_79, arg182_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg182_1 = None
        add_80 = torch.ops.aten.add.Tensor(arg184_1, 1e-05);  arg184_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_321);  convolution_33 = unsqueeze_321 = None
        mul_78 = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_323);  sub_33 = unsqueeze_323 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_325);  mul_78 = unsqueeze_325 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(arg186_1, -1);  arg186_1 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_81 = torch.ops.aten.add.Tensor(mul_79, unsqueeze_327);  mul_79 = unsqueeze_327 = None
        relu_26 = torch.ops.aten.relu.default(add_81);  add_81 = None
        convolution_34 = torch.ops.aten.convolution.default(relu_26, arg187_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  relu_26 = arg187_1 = None
        add_82 = torch.ops.aten.add.Tensor(arg189_1, 1e-05);  arg189_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_329);  convolution_34 = unsqueeze_329 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_331);  sub_34 = unsqueeze_331 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_333);  mul_80 = unsqueeze_333 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_83 = torch.ops.aten.add.Tensor(mul_81, unsqueeze_335);  mul_81 = unsqueeze_335 = None
        relu_27 = torch.ops.aten.relu.default(add_83);  add_83 = None
        mean_4 = torch.ops.aten.mean.dim(relu_27, [2, 3], True)
        view_24 = torch.ops.aten.view.default(mean_4, [1, 528]);  mean_4 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25 = torch.ops.aten.view.default(arg192_1, [22, 528]);  arg192_1 = None
        mul_82 = torch.ops.aten.mul.Tensor(unsqueeze_336, view_25);  unsqueeze_336 = view_25 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_82, [-1]);  mul_82 = None
        add_84 = torch.ops.aten.add.Tensor(sum_9, arg193_1);  sum_9 = arg193_1 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(add_84, 2);  add_84 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(unsqueeze_337, 3);  unsqueeze_337 = None
        relu_28 = torch.ops.aten.relu.default(unsqueeze_338);  unsqueeze_338 = None
        squeeze_8 = torch.ops.aten.squeeze.dim(relu_28, 3);  relu_28 = None
        squeeze_9 = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None
        view_28 = torch.ops.aten.view.default(arg194_1, [528, 22]);  arg194_1 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(unsqueeze_345, 3);  unsqueeze_345 = None
        view_29 = torch.ops.aten.view.default(unsqueeze_346, [1, 22]);  unsqueeze_346 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        mul_83 = torch.ops.aten.mul.Tensor(unsqueeze_347, view_28);  unsqueeze_347 = view_28 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_83, [-1]);  mul_83 = None
        add_85 = torch.ops.aten.add.Tensor(sum_10, arg195_1);  sum_10 = arg195_1 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(add_85, 2);  add_85 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(unsqueeze_348, 3);  unsqueeze_348 = None
        sigmoid_4 = torch.ops.aten.sigmoid.default(unsqueeze_349);  unsqueeze_349 = None
        mul_84 = torch.ops.aten.mul.Tensor(relu_27, sigmoid_4);  relu_27 = sigmoid_4 = None
        convolution_35 = torch.ops.aten.convolution.default(mul_84, arg196_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_84 = arg196_1 = None
        add_86 = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        sub_35 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_351);  convolution_35 = unsqueeze_351 = None
        mul_85 = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_353);  sub_35 = unsqueeze_353 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_86 = torch.ops.aten.mul.Tensor(mul_85, unsqueeze_355);  mul_85 = unsqueeze_355 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        add_87 = torch.ops.aten.add.Tensor(mul_86, unsqueeze_357);  mul_86 = unsqueeze_357 = None
        add_88 = torch.ops.aten.add.Tensor(add_87, add_79);  add_87 = add_79 = None
        convolution_36 = torch.ops.aten.convolution.default(add_88, arg201_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_88 = arg201_1 = None
        add_89 = torch.ops.aten.add.Tensor(arg203_1, 1e-05);  arg203_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_359);  convolution_36 = unsqueeze_359 = None
        mul_87 = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_361);  sub_36 = unsqueeze_361 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        mul_88 = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_363);  mul_87 = unsqueeze_363 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        add_90 = torch.ops.aten.add.Tensor(mul_88, unsqueeze_365);  mul_88 = unsqueeze_365 = None
        relu_29 = torch.ops.aten.relu.default(add_90);  add_90 = None
        convolution_37 = torch.ops.aten.convolution.default(relu_29, arg206_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 528);  relu_29 = arg206_1 = None
        add_91 = torch.ops.aten.add.Tensor(arg208_1, 1e-05);  arg208_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_367);  convolution_37 = unsqueeze_367 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_369);  sub_37 = unsqueeze_369 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_371);  mul_89 = unsqueeze_371 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        add_92 = torch.ops.aten.add.Tensor(mul_90, unsqueeze_373);  mul_90 = unsqueeze_373 = None
        relu_30 = torch.ops.aten.relu.default(add_92);  add_92 = None
        mean_5 = torch.ops.aten.mean.dim(relu_30, [2, 3], True)
        view_30 = torch.ops.aten.view.default(mean_5, [1, 528]);  mean_5 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31 = torch.ops.aten.view.default(arg211_1, [22, 528]);  arg211_1 = None
        mul_91 = torch.ops.aten.mul.Tensor(unsqueeze_374, view_31);  unsqueeze_374 = view_31 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_91, [-1]);  mul_91 = None
        add_93 = torch.ops.aten.add.Tensor(sum_11, arg212_1);  sum_11 = arg212_1 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(add_93, 2);  add_93 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(unsqueeze_375, 3);  unsqueeze_375 = None
        relu_31 = torch.ops.aten.relu.default(unsqueeze_376);  unsqueeze_376 = None
        squeeze_10 = torch.ops.aten.squeeze.dim(relu_31, 3);  relu_31 = None
        squeeze_11 = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None
        view_34 = torch.ops.aten.view.default(arg213_1, [528, 22]);  arg213_1 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(unsqueeze_383, 3);  unsqueeze_383 = None
        view_35 = torch.ops.aten.view.default(unsqueeze_384, [1, 22]);  unsqueeze_384 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        mul_92 = torch.ops.aten.mul.Tensor(unsqueeze_385, view_34);  unsqueeze_385 = view_34 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_92, [-1]);  mul_92 = None
        add_94 = torch.ops.aten.add.Tensor(sum_12, arg214_1);  sum_12 = arg214_1 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(add_94, 2);  add_94 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(unsqueeze_386, 3);  unsqueeze_386 = None
        sigmoid_5 = torch.ops.aten.sigmoid.default(unsqueeze_387);  unsqueeze_387 = None
        mul_93 = torch.ops.aten.mul.Tensor(relu_30, sigmoid_5);  relu_30 = sigmoid_5 = None
        convolution_38 = torch.ops.aten.convolution.default(mul_93, arg215_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_93 = arg215_1 = None
        add_95 = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_389);  convolution_38 = unsqueeze_389 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_391);  sub_38 = unsqueeze_391 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_393);  mul_94 = unsqueeze_393 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_96 = torch.ops.aten.add.Tensor(mul_95, unsqueeze_395);  mul_95 = unsqueeze_395 = None
        convolution_39 = torch.ops.aten.convolution.default(add_96, arg220_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg220_1 = None
        add_97 = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_97);  add_97 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_397);  convolution_39 = unsqueeze_397 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_399);  sub_39 = unsqueeze_399 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_401);  mul_96 = unsqueeze_401 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        add_98 = torch.ops.aten.add.Tensor(mul_97, unsqueeze_403);  mul_97 = unsqueeze_403 = None
        relu_32 = torch.ops.aten.relu.default(add_98);  add_98 = None
        convolution_40 = torch.ops.aten.convolution.default(relu_32, arg225_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 720);  relu_32 = arg225_1 = None
        add_99 = torch.ops.aten.add.Tensor(arg227_1, 1e-05);  arg227_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_405);  convolution_40 = unsqueeze_405 = None
        mul_98 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_407);  sub_40 = unsqueeze_407 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_409);  mul_98 = unsqueeze_409 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        add_100 = torch.ops.aten.add.Tensor(mul_99, unsqueeze_411);  mul_99 = unsqueeze_411 = None
        relu_33 = torch.ops.aten.relu.default(add_100);  add_100 = None
        mean_6 = torch.ops.aten.mean.dim(relu_33, [2, 3], True)
        view_36 = torch.ops.aten.view.default(mean_6, [1, 720]);  mean_6 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37 = torch.ops.aten.view.default(arg230_1, [30, 720]);  arg230_1 = None
        mul_100 = torch.ops.aten.mul.Tensor(unsqueeze_412, view_37);  unsqueeze_412 = view_37 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_100, [-1]);  mul_100 = None
        add_101 = torch.ops.aten.add.Tensor(sum_13, arg231_1);  sum_13 = arg231_1 = None
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(add_101, 2);  add_101 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(unsqueeze_413, 3);  unsqueeze_413 = None
        relu_34 = torch.ops.aten.relu.default(unsqueeze_414);  unsqueeze_414 = None
        squeeze_12 = torch.ops.aten.squeeze.dim(relu_34, 3);  relu_34 = None
        squeeze_13 = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None
        view_40 = torch.ops.aten.view.default(arg232_1, [720, 30]);  arg232_1 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(unsqueeze_421, 3);  unsqueeze_421 = None
        view_41 = torch.ops.aten.view.default(unsqueeze_422, [1, 30]);  unsqueeze_422 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        mul_101 = torch.ops.aten.mul.Tensor(unsqueeze_423, view_40);  unsqueeze_423 = view_40 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_101, [-1]);  mul_101 = None
        add_102 = torch.ops.aten.add.Tensor(sum_14, arg233_1);  sum_14 = arg233_1 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(add_102, 2);  add_102 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(unsqueeze_424, 3);  unsqueeze_424 = None
        sigmoid_6 = torch.ops.aten.sigmoid.default(unsqueeze_425);  unsqueeze_425 = None
        mul_102 = torch.ops.aten.mul.Tensor(relu_33, sigmoid_6);  relu_33 = sigmoid_6 = None
        convolution_41 = torch.ops.aten.convolution.default(mul_102, arg234_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_102 = arg234_1 = None
        add_103 = torch.ops.aten.add.Tensor(arg236_1, 1e-05);  arg236_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_427);  convolution_41 = unsqueeze_427 = None
        mul_103 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_429);  sub_41 = unsqueeze_429 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        mul_104 = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_431);  mul_103 = unsqueeze_431 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        add_104 = torch.ops.aten.add.Tensor(mul_104, unsqueeze_433);  mul_104 = unsqueeze_433 = None
        add_105 = torch.ops.aten.add.Tensor(add_104, add_96);  add_104 = add_96 = None
        convolution_42 = torch.ops.aten.convolution.default(add_105, arg239_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg239_1 = None
        add_106 = torch.ops.aten.add.Tensor(arg241_1, 1e-05);  arg241_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_435);  convolution_42 = unsqueeze_435 = None
        mul_105 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_437);  sub_42 = unsqueeze_437 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        mul_106 = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_439);  mul_105 = unsqueeze_439 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        add_107 = torch.ops.aten.add.Tensor(mul_106, unsqueeze_441);  mul_106 = unsqueeze_441 = None
        relu_35 = torch.ops.aten.relu.default(add_107);  add_107 = None
        convolution_43 = torch.ops.aten.convolution.default(relu_35, arg244_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 720);  relu_35 = arg244_1 = None
        add_108 = torch.ops.aten.add.Tensor(arg246_1, 1e-05);  arg246_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_443);  convolution_43 = unsqueeze_443 = None
        mul_107 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_445);  sub_43 = unsqueeze_445 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        mul_108 = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_447);  mul_107 = unsqueeze_447 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        add_109 = torch.ops.aten.add.Tensor(mul_108, unsqueeze_449);  mul_108 = unsqueeze_449 = None
        relu_36 = torch.ops.aten.relu.default(add_109);  add_109 = None
        mean_7 = torch.ops.aten.mean.dim(relu_36, [2, 3], True)
        view_42 = torch.ops.aten.view.default(mean_7, [1, 720]);  mean_7 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43 = torch.ops.aten.view.default(arg249_1, [30, 720]);  arg249_1 = None
        mul_109 = torch.ops.aten.mul.Tensor(unsqueeze_450, view_43);  unsqueeze_450 = view_43 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_109, [-1]);  mul_109 = None
        add_110 = torch.ops.aten.add.Tensor(sum_15, arg250_1);  sum_15 = arg250_1 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(add_110, 2);  add_110 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(unsqueeze_451, 3);  unsqueeze_451 = None
        relu_37 = torch.ops.aten.relu.default(unsqueeze_452);  unsqueeze_452 = None
        squeeze_14 = torch.ops.aten.squeeze.dim(relu_37, 3);  relu_37 = None
        squeeze_15 = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None
        view_46 = torch.ops.aten.view.default(arg251_1, [720, 30]);  arg251_1 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(unsqueeze_459, 3);  unsqueeze_459 = None
        view_47 = torch.ops.aten.view.default(unsqueeze_460, [1, 30]);  unsqueeze_460 = None
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(view_47, 1);  view_47 = None
        mul_110 = torch.ops.aten.mul.Tensor(unsqueeze_461, view_46);  unsqueeze_461 = view_46 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_110, [-1]);  mul_110 = None
        add_111 = torch.ops.aten.add.Tensor(sum_16, arg252_1);  sum_16 = arg252_1 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(add_111, 2);  add_111 = None
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(unsqueeze_462, 3);  unsqueeze_462 = None
        sigmoid_7 = torch.ops.aten.sigmoid.default(unsqueeze_463);  unsqueeze_463 = None
        mul_111 = torch.ops.aten.mul.Tensor(relu_36, sigmoid_7);  relu_36 = sigmoid_7 = None
        convolution_44 = torch.ops.aten.convolution.default(mul_111, arg253_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_111 = arg253_1 = None
        add_112 = torch.ops.aten.add.Tensor(arg255_1, 1e-05);  arg255_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_465);  convolution_44 = unsqueeze_465 = None
        mul_112 = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_467);  sub_44 = unsqueeze_467 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_113 = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_469);  mul_112 = unsqueeze_469 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_113 = torch.ops.aten.add.Tensor(mul_113, unsqueeze_471);  mul_113 = unsqueeze_471 = None
        add_114 = torch.ops.aten.add.Tensor(add_113, add_105);  add_113 = add_105 = None
        convolution_45 = torch.ops.aten.convolution.default(add_114, arg258_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_114 = arg258_1 = None
        add_115 = torch.ops.aten.add.Tensor(arg260_1, 1e-05);  arg260_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_473);  convolution_45 = unsqueeze_473 = None
        mul_114 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_475);  sub_45 = unsqueeze_475 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_115 = torch.ops.aten.mul.Tensor(mul_114, unsqueeze_477);  mul_114 = unsqueeze_477 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_116 = torch.ops.aten.add.Tensor(mul_115, unsqueeze_479);  mul_115 = unsqueeze_479 = None
        relu_38 = torch.ops.aten.relu.default(add_116);  add_116 = None
        convolution_46 = torch.ops.aten.convolution.default(relu_38, arg263_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 720);  relu_38 = arg263_1 = None
        add_117 = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_117);  add_117 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_481);  convolution_46 = unsqueeze_481 = None
        mul_116 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_483);  sub_46 = unsqueeze_483 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_117 = torch.ops.aten.mul.Tensor(mul_116, unsqueeze_485);  mul_116 = unsqueeze_485 = None
        unsqueeze_486 = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_118 = torch.ops.aten.add.Tensor(mul_117, unsqueeze_487);  mul_117 = unsqueeze_487 = None
        relu_39 = torch.ops.aten.relu.default(add_118);  add_118 = None
        convolution_47 = torch.ops.aten.convolution.default(relu_39, arg268_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_39 = arg268_1 = None
        add_119 = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        sub_47 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_489);  convolution_47 = unsqueeze_489 = None
        mul_118 = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_491);  sub_47 = unsqueeze_491 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_119 = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_493);  mul_118 = unsqueeze_493 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_120 = torch.ops.aten.add.Tensor(mul_119, unsqueeze_495);  mul_119 = unsqueeze_495 = None
        convolution_48 = torch.ops.aten.convolution.default(add_120, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_120 = arg273_1 = None
        add_121 = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        sub_48 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_497);  convolution_48 = unsqueeze_497 = None
        mul_120 = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_499);  sub_48 = unsqueeze_499 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_121 = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_501);  mul_120 = unsqueeze_501 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_122 = torch.ops.aten.add.Tensor(mul_121, unsqueeze_503);  mul_121 = unsqueeze_503 = None
        relu_40 = torch.ops.aten.relu.default(add_122);  add_122 = None
        mean_8 = torch.ops.aten.mean.dim(relu_40, [-1, -2], True);  relu_40 = None
        view_48 = torch.ops.aten.view.default(mean_8, [1, 1280]);  mean_8 = None
        permute = torch.ops.aten.permute.default(arg278_1, [1, 0]);  arg278_1 = None
        addmm = torch.ops.aten.addmm.default(arg279_1, view_48, permute);  arg279_1 = view_48 = permute = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 2592, device=device(type='cuda', index=0))
    reader.tensor(buf0, (24, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 224, 224), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf2, (24,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf3, (24,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf4, (24,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf5, (24,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 864, device=device(type='cuda', index=0))
    reader.tensor(buf6, (24, 1, 3, 3), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf7, (24,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf8, (24,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf9, (24,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf10, (24,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf11, (16, 24, 1, 1), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf12, (16,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf13, (16,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf14, (16,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf15, (16,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf16, (96, 16, 1, 1), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf17, (96,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf18, (96,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf19, (96,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf20, (96,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf21, (96, 1, 3, 3), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf22, (96,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf23, (96,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf24, (96,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf25, (96,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf26, (24, 96, 1, 1), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf27, (24,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf28, (24,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf29, (24,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf30, (24,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf31, (144, 24, 1, 1), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf32, (144,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf33, (144,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf34, (144,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf35, (144,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 5184, device=device(type='cuda', index=0))
    reader.tensor(buf36, (144, 1, 3, 3), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf37, (144,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf38, (144,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf39, (144,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf40, (144,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf41, (24, 144, 1, 1), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf42, (24,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf43, (24,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf44, (24,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf45, (24,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf46, (72, 24, 1, 1), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf47, (72,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf48, (72,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf49, (72,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf50, (72,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 7200, device=device(type='cuda', index=0))
    reader.tensor(buf51, (72, 1, 5, 5), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf52, (72,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf53, (72,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf54, (72,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf55, (72,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf56, (6, 72, 1, 1), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf57, (6,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf58, (72, 6, 1, 1), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf59, (72,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf60, (32, 72, 1, 1), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf61, (32,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf62, (32,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf63, (32,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf64, (32,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf65, (96, 32, 1, 1), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf66, (96,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf67, (96,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf68, (96,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf69, (96,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf70, (96, 1, 5, 5), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf71, (96,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf72, (96,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf73, (96,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf74, (96,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf75, (8, 96, 1, 1), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf76, (8,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf77, (96, 8, 1, 1), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf78, (96,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf79, (32, 96, 1, 1), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf80, (32,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf81, (32,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf82, (32,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf83, (32,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf84, (96, 32, 1, 1), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf85, (96,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf86, (96,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf87, (96,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf88, (96,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf89, (96, 1, 5, 5), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf90, (96,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf91, (96,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf92, (96,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf93, (96,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf94, (8, 96, 1, 1), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf95, (8,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf96, (96, 8, 1, 1), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf97, (96,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf98, (32, 96, 1, 1), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf99, (32,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf100, (32,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf101, (32,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf102, (32,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf103, (192, 32, 1, 1), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf104, (192,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf105, (192,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf106, (192,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf107, (192,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf108, (192, 1, 3, 3), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf109, (192,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf110, (192,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf111, (192,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf112, (192,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf113, (64, 192, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf114, (64,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf115, (64,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf116, (64,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf117, (64,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf118, (384, 64, 1, 1), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf119, (384,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf120, (384,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf121, (384,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf122, (384,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf123, (384, 1, 3, 3), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf124, (384,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf125, (384,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf126, (384,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf127, (384,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf128, (64, 384, 1, 1), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf129, (64,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf130, (64,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf131, (64,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf132, (64,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf133, (384, 64, 1, 1), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf134, (384,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf135, (384,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf136, (384,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf137, (384,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf138, (384, 1, 3, 3), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf139, (384,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf140, (384,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf141, (384,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf142, (384,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf143, (64, 384, 1, 1), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf144, (64,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf145, (64,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf146, (64,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf147, (64,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf148, (384, 64, 1, 1), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf149, (384,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf150, (384,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf151, (384,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf152, (384,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf153, (384, 1, 3, 3), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf154, (384,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf155, (384,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf156, (384,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf157, (384,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf158, (64, 384, 1, 1), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf159, (64,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf160, (64,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf161, (64,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf162, (64,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf163, (384, 64, 1, 1), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf164, (384,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf165, (384,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf166, (384,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf167, (384,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf168, (384, 1, 3, 3), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf169, (384,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf170, (384,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf171, (384,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf172, (384,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf173, (16, 384, 1, 1), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf174, (16,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf175, (384, 16, 1, 1), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf176, (384,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 135168, device=device(type='cuda', index=0))
    reader.tensor(buf177, (88, 384, 1, 1), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf178, (88,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf179, (88,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf180, (88,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf181, (88,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 185856, device=device(type='cuda', index=0))
    reader.tensor(buf182, (528, 88, 1, 1), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf183, (528,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf184, (528,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf185, (528,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf186, (528,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 19008, device=device(type='cuda', index=0))
    reader.tensor(buf187, (528, 1, 3, 3), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf188, (528,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf189, (528,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf190, (528,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf191, (528,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 46464, device=device(type='cuda', index=0))
    reader.tensor(buf192, (22, 528, 1, 1), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 88, device=device(type='cuda', index=0))
    reader.tensor(buf193, (22,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 46464, device=device(type='cuda', index=0))
    reader.tensor(buf194, (528, 22, 1, 1), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf195, (528,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 185856, device=device(type='cuda', index=0))
    reader.tensor(buf196, (88, 528, 1, 1), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf197, (88,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf198, (88,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf199, (88,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 352, device=device(type='cuda', index=0))
    reader.tensor(buf200, (88,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 185856, device=device(type='cuda', index=0))
    reader.tensor(buf201, (528, 88, 1, 1), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf202, (528,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf203, (528,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf204, (528,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf205, (528,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 52800, device=device(type='cuda', index=0))
    reader.tensor(buf206, (528, 1, 5, 5), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf207, (528,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf208, (528,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf209, (528,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf210, (528,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 46464, device=device(type='cuda', index=0))
    reader.tensor(buf211, (22, 528, 1, 1), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 88, device=device(type='cuda', index=0))
    reader.tensor(buf212, (22,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 46464, device=device(type='cuda', index=0))
    reader.tensor(buf213, (528, 22, 1, 1), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf214, (528,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 253440, device=device(type='cuda', index=0))
    reader.tensor(buf215, (120, 528, 1, 1), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf216, (120,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf217, (120,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf218, (120,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf219, (120,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 345600, device=device(type='cuda', index=0))
    reader.tensor(buf220, (720, 120, 1, 1), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf221, (720,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf222, (720,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf223, (720,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf224, (720,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 72000, device=device(type='cuda', index=0))
    reader.tensor(buf225, (720, 1, 5, 5), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf226, (720,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf227, (720,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf228, (720,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf229, (720,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 86400, device=device(type='cuda', index=0))
    reader.tensor(buf230, (30, 720, 1, 1), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 120, device=device(type='cuda', index=0))
    reader.tensor(buf231, (30,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 86400, device=device(type='cuda', index=0))
    reader.tensor(buf232, (720, 30, 1, 1), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf233, (720,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 345600, device=device(type='cuda', index=0))
    reader.tensor(buf234, (120, 720, 1, 1), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf235, (120,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf236, (120,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf237, (120,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf238, (120,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 345600, device=device(type='cuda', index=0))
    reader.tensor(buf239, (720, 120, 1, 1), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf240, (720,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf241, (720,), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf242, (720,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf243, (720,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 72000, device=device(type='cuda', index=0))
    reader.tensor(buf244, (720, 1, 5, 5), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf245, (720,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf246, (720,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf247, (720,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf248, (720,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 86400, device=device(type='cuda', index=0))
    reader.tensor(buf249, (30, 720, 1, 1), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 120, device=device(type='cuda', index=0))
    reader.tensor(buf250, (30,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 86400, device=device(type='cuda', index=0))
    reader.tensor(buf251, (720, 30, 1, 1), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf252, (720,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 345600, device=device(type='cuda', index=0))
    reader.tensor(buf253, (120, 720, 1, 1), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf254, (120,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf255, (120,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf256, (120,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf257, (120,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 345600, device=device(type='cuda', index=0))
    reader.tensor(buf258, (720, 120, 1, 1), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf259, (720,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf260, (720,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf261, (720,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf262, (720,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 25920, device=device(type='cuda', index=0))
    reader.tensor(buf263, (720, 1, 3, 3), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf264, (720,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf265, (720,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf266, (720,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf267, (720,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 691200, device=device(type='cuda', index=0))
    reader.tensor(buf268, (240, 720, 1, 1), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf269, (240,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf270, (240,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf271, (240,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf272, (240,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 1228800, device=device(type='cuda', index=0))
    reader.tensor(buf273, (1280, 240, 1, 1), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf274, (1280,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf275, (1280,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf276, (1280,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf277, (1280,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf278, (1000, 1280), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf279, (1000,), is_leaf=True)  # arg279_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
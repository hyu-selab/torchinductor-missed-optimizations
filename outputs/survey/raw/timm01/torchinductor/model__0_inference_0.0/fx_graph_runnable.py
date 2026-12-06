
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm01'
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
        neg = torch.ops.aten.neg.default(add_1)
        exp = torch.ops.aten.exp.default(neg);  neg = None
        add_2 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = add_2 = None
        convolution_1 = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None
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
        add_11 = torch.ops.aten.add.Tensor(add_10, div);  add_10 = div = None
        convolution_4 = torch.ops.aten.convolution.default(add_11, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_11 = arg21_1 = None
        add_12 = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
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
        add_13 = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None
        neg_3 = torch.ops.aten.neg.default(add_13)
        exp_3 = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_14 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(add_13, add_14);  add_13 = add_14 = None
        convolution_5 = torch.ops.aten.convolution.default(div_3, arg26_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 32);  div_3 = arg26_1 = None
        add_15 = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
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
        add_16 = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None
        neg_4 = torch.ops.aten.neg.default(add_16)
        exp_4 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_17 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(add_16, add_17);  add_16 = add_17 = None
        convolution_6 = torch.ops.aten.convolution.default(div_4, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg31_1 = None
        add_18 = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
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
        add_19 = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        convolution_7 = torch.ops.aten.convolution.default(add_19, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg36_1 = None
        add_20 = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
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
        add_21 = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None
        neg_5 = torch.ops.aten.neg.default(add_21)
        exp_5 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_22 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(add_21, add_22);  add_21 = add_22 = None
        convolution_8 = torch.ops.aten.convolution.default(div_5, arg41_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 48);  div_5 = arg41_1 = None
        add_23 = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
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
        add_24 = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None
        neg_6 = torch.ops.aten.neg.default(add_24)
        exp_6 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_25 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(add_24, add_25);  add_24 = add_25 = None
        convolution_9 = torch.ops.aten.convolution.default(div_6, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_6 = arg46_1 = None
        add_26 = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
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
        add_27 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None
        add_28 = torch.ops.aten.add.Tensor(add_27, add_19);  add_27 = add_19 = None
        convolution_10 = torch.ops.aten.convolution.default(add_28, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg51_1 = None
        add_29 = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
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
        add_30 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None
        neg_7 = torch.ops.aten.neg.default(add_30)
        exp_7 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_31 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(add_30, add_31);  add_30 = add_31 = None
        convolution_11 = torch.ops.aten.convolution.default(div_7, arg56_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 48);  div_7 = arg56_1 = None
        add_32 = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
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
        add_33 = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None
        neg_8 = torch.ops.aten.neg.default(add_33)
        exp_8 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_34 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(add_33, add_34);  add_33 = add_34 = None
        convolution_12 = torch.ops.aten.convolution.default(div_8, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_8 = arg61_1 = None
        add_35 = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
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
        add_36 = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None
        add_37 = torch.ops.aten.add.Tensor(add_36, add_28);  add_36 = add_28 = None
        convolution_13 = torch.ops.aten.convolution.default(add_37, arg66_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_37 = arg66_1 = None
        add_38 = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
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
        add_39 = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None
        neg_9 = torch.ops.aten.neg.default(add_39)
        exp_9 = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_40 = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9 = torch.ops.aten.div.Tensor(add_39, add_40);  add_39 = add_40 = None
        convolution_14 = torch.ops.aten.convolution.default(div_9, arg71_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 48);  div_9 = arg71_1 = None
        add_41 = torch.ops.aten.add.Tensor(arg73_1, 1e-05);  arg73_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_42 = torch.ops.aten.add.Tensor(mul_29, unsqueeze_119);  mul_29 = unsqueeze_119 = None
        neg_10 = torch.ops.aten.neg.default(add_42)
        exp_10 = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_43 = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10 = torch.ops.aten.div.Tensor(add_42, add_43);  add_42 = add_43 = None
        convolution_15 = torch.ops.aten.convolution.default(div_10, arg76_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_10 = arg76_1 = None
        add_44 = torch.ops.aten.add.Tensor(arg78_1, 1e-05);  arg78_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_45 = torch.ops.aten.add.Tensor(mul_31, unsqueeze_127);  mul_31 = unsqueeze_127 = None
        convolution_16 = torch.ops.aten.convolution.default(add_45, arg81_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg81_1 = None
        add_46 = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_133);  mul_32 = unsqueeze_133 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_47 = torch.ops.aten.add.Tensor(mul_33, unsqueeze_135);  mul_33 = unsqueeze_135 = None
        neg_11 = torch.ops.aten.neg.default(add_47)
        exp_11 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_48 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(add_47, add_48);  add_47 = add_48 = None
        convolution_17 = torch.ops.aten.convolution.default(div_11, arg86_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg86_1 = None
        view = torch.ops.aten.view.default(convolution_17, [1024, 2, 16, 2]);  convolution_17 = None
        permute = torch.ops.aten.permute.default(view, [0, 2, 1, 3]);  view = None
        clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        view_1 = torch.ops.aten.view.default(clone, [1, 64, 256, 4]);  clone = None
        permute_1 = torch.ops.aten.permute.default(view_1, [0, 3, 2, 1]);  view_1 = None
        view_2 = torch.ops.aten.view.default(permute_1, [4, 256, 64]);  permute_1 = None
        clone_1 = torch.ops.aten.clone.default(view_2, memory_format = torch.contiguous_format)
        var_mean = torch.ops.aten.var_mean.correction(clone_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_49 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        sub_17 = torch.ops.aten.sub.Tensor(clone_1, getitem_1);  clone_1 = getitem_1 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, arg87_1);  mul_34 = arg87_1 = None
        add_50 = torch.ops.aten.add.Tensor(mul_35, arg88_1);  mul_35 = arg88_1 = None
        view_3 = torch.ops.aten.view.default(add_50, [1024, 64]);  add_50 = None
        permute_2 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        addmm = torch.ops.aten.addmm.default(arg90_1, view_3, permute_2);  arg90_1 = view_3 = permute_2 = None
        view_4 = torch.ops.aten.view.default(addmm, [4, 256, 192]);  addmm = None
        view_5 = torch.ops.aten.view.default(view_4, [4, 256, 3, 4, 16]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [2, 0, 3, 1, 4]);  view_5 = None
        unbind = torch.ops.aten.unbind.int(permute_3);  permute_3 = None
        getitem_2 = unbind[0]
        getitem_3 = unbind[1]
        getitem_4 = unbind[2];  unbind = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_2, getitem_3, getitem_4, None, False);  getitem_2 = getitem_3 = getitem_4 = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_4 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_6 = torch.ops.aten.view.default(permute_4, [4, 256, 64]);  permute_4 = None
        view_7 = torch.ops.aten.view.default(view_6, [1024, 64]);  view_6 = None
        permute_5 = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg92_1, view_7, permute_5);  arg92_1 = view_7 = permute_5 = None
        view_8 = torch.ops.aten.view.default(addmm_1, [4, 256, 64]);  addmm_1 = None
        add_51 = torch.ops.aten.add.Tensor(view_2, view_8);  view_2 = view_8 = None
        clone_2 = torch.ops.aten.clone.default(add_51, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_2, [2], correction = 0, keepdim = True)
        getitem_9 = var_mean_1[0]
        getitem_10 = var_mean_1[1];  var_mean_1 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_18 = torch.ops.aten.sub.Tensor(clone_2, getitem_10);  clone_2 = getitem_10 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg93_1);  mul_36 = arg93_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_37, arg94_1);  mul_37 = arg94_1 = None
        view_9 = torch.ops.aten.view.default(add_53, [1024, 64]);  add_53 = None
        permute_6 = torch.ops.aten.permute.default(arg95_1, [1, 0]);  arg95_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg96_1, view_9, permute_6);  arg96_1 = view_9 = permute_6 = None
        view_10 = torch.ops.aten.view.default(addmm_2, [4, 256, 128]);  addmm_2 = None
        neg_12 = torch.ops.aten.neg.default(view_10)
        exp_12 = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_54 = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12 = torch.ops.aten.div.Tensor(view_10, add_54);  view_10 = add_54 = None
        view_11 = torch.ops.aten.view.default(div_12, [1024, 128]);  div_12 = None
        permute_7 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg98_1, view_11, permute_7);  arg98_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.view.default(addmm_3, [4, 256, 64]);  addmm_3 = None
        add_55 = torch.ops.aten.add.Tensor(add_51, view_12);  add_51 = view_12 = None
        clone_3 = torch.ops.aten.clone.default(add_55, memory_format = torch.contiguous_format)
        var_mean_2 = torch.ops.aten.var_mean.correction(clone_3, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_56 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        sub_19 = torch.ops.aten.sub.Tensor(clone_3, getitem_12);  clone_3 = getitem_12 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, arg99_1);  mul_38 = arg99_1 = None
        add_57 = torch.ops.aten.add.Tensor(mul_39, arg100_1);  mul_39 = arg100_1 = None
        view_13 = torch.ops.aten.view.default(add_57, [1024, 64]);  add_57 = None
        permute_8 = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg102_1, view_13, permute_8);  arg102_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.view.default(addmm_4, [4, 256, 192]);  addmm_4 = None
        view_15 = torch.ops.aten.view.default(view_14, [4, 256, 3, 4, 16]);  view_14 = None
        permute_9 = torch.ops.aten.permute.default(view_15, [2, 0, 3, 1, 4]);  view_15 = None
        unbind_1 = torch.ops.aten.unbind.int(permute_9);  permute_9 = None
        getitem_13 = unbind_1[0]
        getitem_14 = unbind_1[1]
        getitem_15 = unbind_1[2];  unbind_1 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_13, getitem_14, getitem_15, None, False);  getitem_13 = getitem_14 = getitem_15 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_10 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_16 = torch.ops.aten.view.default(permute_10, [4, 256, 64]);  permute_10 = None
        view_17 = torch.ops.aten.view.default(view_16, [1024, 64]);  view_16 = None
        permute_11 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg104_1, view_17, permute_11);  arg104_1 = view_17 = permute_11 = None
        view_18 = torch.ops.aten.view.default(addmm_5, [4, 256, 64]);  addmm_5 = None
        add_58 = torch.ops.aten.add.Tensor(add_55, view_18);  add_55 = view_18 = None
        clone_4 = torch.ops.aten.clone.default(add_58, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_4, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_3[0]
        getitem_21 = var_mean_3[1];  var_mean_3 = None
        add_59 = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        sub_20 = torch.ops.aten.sub.Tensor(clone_4, getitem_21);  clone_4 = getitem_21 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg105_1);  mul_40 = arg105_1 = None
        add_60 = torch.ops.aten.add.Tensor(mul_41, arg106_1);  mul_41 = arg106_1 = None
        view_19 = torch.ops.aten.view.default(add_60, [1024, 64]);  add_60 = None
        permute_12 = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg108_1, view_19, permute_12);  arg108_1 = view_19 = permute_12 = None
        view_20 = torch.ops.aten.view.default(addmm_6, [4, 256, 128]);  addmm_6 = None
        neg_13 = torch.ops.aten.neg.default(view_20)
        exp_13 = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_61 = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13 = torch.ops.aten.div.Tensor(view_20, add_61);  view_20 = add_61 = None
        view_21 = torch.ops.aten.view.default(div_13, [1024, 128]);  div_13 = None
        permute_13 = torch.ops.aten.permute.default(arg109_1, [1, 0]);  arg109_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg110_1, view_21, permute_13);  arg110_1 = view_21 = permute_13 = None
        view_22 = torch.ops.aten.view.default(addmm_7, [4, 256, 64]);  addmm_7 = None
        add_62 = torch.ops.aten.add.Tensor(add_58, view_22);  add_58 = view_22 = None
        clone_5 = torch.ops.aten.clone.default(add_62, memory_format = torch.contiguous_format);  add_62 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_5, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_21 = torch.ops.aten.sub.Tensor(clone_5, getitem_23);  clone_5 = getitem_23 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg111_1);  mul_42 = arg111_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_43, arg112_1);  mul_43 = arg112_1 = None
        view_23 = torch.ops.aten.view.default(add_64, [1, 4, 256, -1]);  add_64 = None
        permute_14 = torch.ops.aten.permute.default(view_23, [0, 3, 2, 1]);  view_23 = None
        clone_6 = torch.ops.aten.clone.default(permute_14, memory_format = torch.contiguous_format);  permute_14 = None
        view_24 = torch.ops.aten.view.default(clone_6, [1024, 16, 2, 2]);  clone_6 = None
        permute_15 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        clone_7 = torch.ops.aten.clone.default(permute_15, memory_format = torch.contiguous_format);  permute_15 = None
        view_25 = torch.ops.aten.view.default(clone_7, [1, 64, 32, 32]);  clone_7 = None
        convolution_18 = torch.ops.aten.convolution.default(view_25, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_25 = arg113_1 = None
        add_65 = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_137);  convolution_18 = unsqueeze_137 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_139);  sub_22 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_141);  mul_44 = unsqueeze_141 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_66 = torch.ops.aten.add.Tensor(mul_45, unsqueeze_143);  mul_45 = unsqueeze_143 = None
        neg_14 = torch.ops.aten.neg.default(add_66)
        exp_14 = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_67 = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14 = torch.ops.aten.div.Tensor(add_66, add_67);  add_66 = add_67 = None
        cat = torch.ops.aten.cat.default([add_45, div_14], 1);  add_45 = div_14 = None
        convolution_19 = torch.ops.aten.convolution.default(cat, arg118_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat = arg118_1 = None
        add_68 = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_145);  convolution_19 = unsqueeze_145 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_147);  sub_23 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_149);  mul_46 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_69 = torch.ops.aten.add.Tensor(mul_47, unsqueeze_151);  mul_47 = unsqueeze_151 = None
        neg_15 = torch.ops.aten.neg.default(add_69)
        exp_15 = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_70 = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15 = torch.ops.aten.div.Tensor(add_69, add_70);  add_69 = add_70 = None
        convolution_20 = torch.ops.aten.convolution.default(div_15, arg123_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_15 = arg123_1 = None
        add_71 = torch.ops.aten.add.Tensor(arg125_1, 1e-05);  arg125_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_153);  convolution_20 = unsqueeze_153 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_155);  sub_24 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_157);  mul_48 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_72 = torch.ops.aten.add.Tensor(mul_49, unsqueeze_159);  mul_49 = unsqueeze_159 = None
        neg_16 = torch.ops.aten.neg.default(add_72)
        exp_16 = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_73 = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16 = torch.ops.aten.div.Tensor(add_72, add_73);  add_72 = add_73 = None
        convolution_21 = torch.ops.aten.convolution.default(div_16, arg128_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_16 = arg128_1 = None
        add_74 = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_161);  convolution_21 = unsqueeze_161 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_163);  sub_25 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_165);  mul_50 = unsqueeze_165 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_75 = torch.ops.aten.add.Tensor(mul_51, unsqueeze_167);  mul_51 = unsqueeze_167 = None
        neg_17 = torch.ops.aten.neg.default(add_75)
        exp_17 = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_76 = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17 = torch.ops.aten.div.Tensor(add_75, add_76);  add_75 = add_76 = None
        convolution_22 = torch.ops.aten.convolution.default(div_17, arg133_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_17 = arg133_1 = None
        add_77 = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_169);  convolution_22 = unsqueeze_169 = None
        mul_52 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_171);  sub_26 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_173);  mul_52 = unsqueeze_173 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_78 = torch.ops.aten.add.Tensor(mul_53, unsqueeze_175);  mul_53 = unsqueeze_175 = None
        convolution_23 = torch.ops.aten.convolution.default(add_78, arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg138_1 = None
        add_79 = torch.ops.aten.add.Tensor(arg140_1, 1e-05);  arg140_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_177);  convolution_23 = unsqueeze_177 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_179);  sub_27 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_181);  mul_54 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_80 = torch.ops.aten.add.Tensor(mul_55, unsqueeze_183);  mul_55 = unsqueeze_183 = None
        neg_18 = torch.ops.aten.neg.default(add_80)
        exp_18 = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_81 = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18 = torch.ops.aten.div.Tensor(add_80, add_81);  add_80 = add_81 = None
        convolution_24 = torch.ops.aten.convolution.default(div_18, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_18 = arg143_1 = None
        view_26 = torch.ops.aten.view.default(convolution_24, [640, 2, 8, 2]);  convolution_24 = None
        permute_16 = torch.ops.aten.permute.default(view_26, [0, 2, 1, 3]);  view_26 = None
        clone_8 = torch.ops.aten.clone.default(permute_16, memory_format = torch.contiguous_format);  permute_16 = None
        view_27 = torch.ops.aten.view.default(clone_8, [1, 80, 64, 4]);  clone_8 = None
        permute_17 = torch.ops.aten.permute.default(view_27, [0, 3, 2, 1]);  view_27 = None
        view_28 = torch.ops.aten.view.default(permute_17, [4, 64, 80]);  permute_17 = None
        clone_9 = torch.ops.aten.clone.default(view_28, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_9, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_5[0]
        getitem_25 = var_mean_5[1];  var_mean_5 = None
        add_82 = torch.ops.aten.add.Tensor(getitem_24, 1e-05);  getitem_24 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        sub_28 = torch.ops.aten.sub.Tensor(clone_9, getitem_25);  clone_9 = getitem_25 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg144_1);  mul_56 = arg144_1 = None
        add_83 = torch.ops.aten.add.Tensor(mul_57, arg145_1);  mul_57 = arg145_1 = None
        view_29 = torch.ops.aten.view.default(add_83, [256, 80]);  add_83 = None
        permute_18 = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg147_1, view_29, permute_18);  arg147_1 = view_29 = permute_18 = None
        view_30 = torch.ops.aten.view.default(addmm_8, [4, 64, 240]);  addmm_8 = None
        view_31 = torch.ops.aten.view.default(view_30, [4, 64, 3, 4, 20]);  view_30 = None
        permute_19 = torch.ops.aten.permute.default(view_31, [2, 0, 3, 1, 4]);  view_31 = None
        unbind_2 = torch.ops.aten.unbind.int(permute_19);  permute_19 = None
        getitem_26 = unbind_2[0]
        getitem_27 = unbind_2[1]
        getitem_28 = unbind_2[2];  unbind_2 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_26, getitem_27, getitem_28, None, False);  getitem_26 = getitem_27 = getitem_28 = None
        getitem_29 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_20 = torch.ops.aten.permute.default(getitem_29, [0, 2, 1, 3]);  getitem_29 = None
        view_32 = torch.ops.aten.view.default(permute_20, [4, 64, 80]);  permute_20 = None
        view_33 = torch.ops.aten.view.default(view_32, [256, 80]);  view_32 = None
        permute_21 = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg149_1, view_33, permute_21);  arg149_1 = view_33 = permute_21 = None
        view_34 = torch.ops.aten.view.default(addmm_9, [4, 64, 80]);  addmm_9 = None
        add_84 = torch.ops.aten.add.Tensor(view_28, view_34);  view_28 = view_34 = None
        clone_10 = torch.ops.aten.clone.default(add_84, memory_format = torch.contiguous_format)
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_10, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_85 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        sub_29 = torch.ops.aten.sub.Tensor(clone_10, getitem_34);  clone_10 = getitem_34 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg150_1);  mul_58 = arg150_1 = None
        add_86 = torch.ops.aten.add.Tensor(mul_59, arg151_1);  mul_59 = arg151_1 = None
        view_35 = torch.ops.aten.view.default(add_86, [256, 80]);  add_86 = None
        permute_22 = torch.ops.aten.permute.default(arg152_1, [1, 0]);  arg152_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg153_1, view_35, permute_22);  arg153_1 = view_35 = permute_22 = None
        view_36 = torch.ops.aten.view.default(addmm_10, [4, 64, 160]);  addmm_10 = None
        neg_19 = torch.ops.aten.neg.default(view_36)
        exp_19 = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_87 = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19 = torch.ops.aten.div.Tensor(view_36, add_87);  view_36 = add_87 = None
        view_37 = torch.ops.aten.view.default(div_19, [256, 160]);  div_19 = None
        permute_23 = torch.ops.aten.permute.default(arg154_1, [1, 0]);  arg154_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg155_1, view_37, permute_23);  arg155_1 = view_37 = permute_23 = None
        view_38 = torch.ops.aten.view.default(addmm_11, [4, 64, 80]);  addmm_11 = None
        add_88 = torch.ops.aten.add.Tensor(add_84, view_38);  add_84 = view_38 = None
        clone_11 = torch.ops.aten.clone.default(add_88, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_35 = var_mean_7[0]
        getitem_36 = var_mean_7[1];  var_mean_7 = None
        add_89 = torch.ops.aten.add.Tensor(getitem_35, 1e-05);  getitem_35 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        sub_30 = torch.ops.aten.sub.Tensor(clone_11, getitem_36);  clone_11 = getitem_36 = None
        mul_60 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = rsqrt_30 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, arg156_1);  mul_60 = arg156_1 = None
        add_90 = torch.ops.aten.add.Tensor(mul_61, arg157_1);  mul_61 = arg157_1 = None
        view_39 = torch.ops.aten.view.default(add_90, [256, 80]);  add_90 = None
        permute_24 = torch.ops.aten.permute.default(arg158_1, [1, 0]);  arg158_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg159_1, view_39, permute_24);  arg159_1 = view_39 = permute_24 = None
        view_40 = torch.ops.aten.view.default(addmm_12, [4, 64, 240]);  addmm_12 = None
        view_41 = torch.ops.aten.view.default(view_40, [4, 64, 3, 4, 20]);  view_40 = None
        permute_25 = torch.ops.aten.permute.default(view_41, [2, 0, 3, 1, 4]);  view_41 = None
        unbind_3 = torch.ops.aten.unbind.int(permute_25);  permute_25 = None
        getitem_37 = unbind_3[0]
        getitem_38 = unbind_3[1]
        getitem_39 = unbind_3[2];  unbind_3 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_37, getitem_38, getitem_39, None, False);  getitem_37 = getitem_38 = getitem_39 = None
        getitem_40 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_26 = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_42 = torch.ops.aten.view.default(permute_26, [4, 64, 80]);  permute_26 = None
        view_43 = torch.ops.aten.view.default(view_42, [256, 80]);  view_42 = None
        permute_27 = torch.ops.aten.permute.default(arg160_1, [1, 0]);  arg160_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg161_1, view_43, permute_27);  arg161_1 = view_43 = permute_27 = None
        view_44 = torch.ops.aten.view.default(addmm_13, [4, 64, 80]);  addmm_13 = None
        add_91 = torch.ops.aten.add.Tensor(add_88, view_44);  add_88 = view_44 = None
        clone_12 = torch.ops.aten.clone.default(add_91, memory_format = torch.contiguous_format)
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_92 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        sub_31 = torch.ops.aten.sub.Tensor(clone_12, getitem_45);  clone_12 = getitem_45 = None
        mul_62 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = rsqrt_31 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_62, arg162_1);  mul_62 = arg162_1 = None
        add_93 = torch.ops.aten.add.Tensor(mul_63, arg163_1);  mul_63 = arg163_1 = None
        view_45 = torch.ops.aten.view.default(add_93, [256, 80]);  add_93 = None
        permute_28 = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg165_1, view_45, permute_28);  arg165_1 = view_45 = permute_28 = None
        view_46 = torch.ops.aten.view.default(addmm_14, [4, 64, 160]);  addmm_14 = None
        neg_20 = torch.ops.aten.neg.default(view_46)
        exp_20 = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_94 = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20 = torch.ops.aten.div.Tensor(view_46, add_94);  view_46 = add_94 = None
        view_47 = torch.ops.aten.view.default(div_20, [256, 160]);  div_20 = None
        permute_29 = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg167_1, view_47, permute_29);  arg167_1 = view_47 = permute_29 = None
        view_48 = torch.ops.aten.view.default(addmm_15, [4, 64, 80]);  addmm_15 = None
        add_95 = torch.ops.aten.add.Tensor(add_91, view_48);  add_91 = view_48 = None
        clone_13 = torch.ops.aten.clone.default(add_95, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_13, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_9[0]
        getitem_47 = var_mean_9[1];  var_mean_9 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_32 = torch.ops.aten.sub.Tensor(clone_13, getitem_47);  clone_13 = getitem_47 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_32);  sub_32 = rsqrt_32 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg168_1);  mul_64 = arg168_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_65, arg169_1);  mul_65 = arg169_1 = None
        view_49 = torch.ops.aten.view.default(add_97, [256, 80]);  add_97 = None
        permute_30 = torch.ops.aten.permute.default(arg170_1, [1, 0]);  arg170_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg171_1, view_49, permute_30);  arg171_1 = view_49 = permute_30 = None
        view_50 = torch.ops.aten.view.default(addmm_16, [4, 64, 240]);  addmm_16 = None
        view_51 = torch.ops.aten.view.default(view_50, [4, 64, 3, 4, 20]);  view_50 = None
        permute_31 = torch.ops.aten.permute.default(view_51, [2, 0, 3, 1, 4]);  view_51 = None
        unbind_4 = torch.ops.aten.unbind.int(permute_31);  permute_31 = None
        getitem_48 = unbind_4[0]
        getitem_49 = unbind_4[1]
        getitem_50 = unbind_4[2];  unbind_4 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_48, getitem_49, getitem_50, None, False);  getitem_48 = getitem_49 = getitem_50 = None
        getitem_51 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_32 = torch.ops.aten.permute.default(getitem_51, [0, 2, 1, 3]);  getitem_51 = None
        view_52 = torch.ops.aten.view.default(permute_32, [4, 64, 80]);  permute_32 = None
        view_53 = torch.ops.aten.view.default(view_52, [256, 80]);  view_52 = None
        permute_33 = torch.ops.aten.permute.default(arg172_1, [1, 0]);  arg172_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg173_1, view_53, permute_33);  arg173_1 = view_53 = permute_33 = None
        view_54 = torch.ops.aten.view.default(addmm_17, [4, 64, 80]);  addmm_17 = None
        add_98 = torch.ops.aten.add.Tensor(add_95, view_54);  add_95 = view_54 = None
        clone_14 = torch.ops.aten.clone.default(add_98, memory_format = torch.contiguous_format)
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_14, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_99 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        sub_33 = torch.ops.aten.sub.Tensor(clone_14, getitem_56);  clone_14 = getitem_56 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = rsqrt_33 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, arg174_1);  mul_66 = arg174_1 = None
        add_100 = torch.ops.aten.add.Tensor(mul_67, arg175_1);  mul_67 = arg175_1 = None
        view_55 = torch.ops.aten.view.default(add_100, [256, 80]);  add_100 = None
        permute_34 = torch.ops.aten.permute.default(arg176_1, [1, 0]);  arg176_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg177_1, view_55, permute_34);  arg177_1 = view_55 = permute_34 = None
        view_56 = torch.ops.aten.view.default(addmm_18, [4, 64, 160]);  addmm_18 = None
        neg_21 = torch.ops.aten.neg.default(view_56)
        exp_21 = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_101 = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21 = torch.ops.aten.div.Tensor(view_56, add_101);  view_56 = add_101 = None
        view_57 = torch.ops.aten.view.default(div_21, [256, 160]);  div_21 = None
        permute_35 = torch.ops.aten.permute.default(arg178_1, [1, 0]);  arg178_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg179_1, view_57, permute_35);  arg179_1 = view_57 = permute_35 = None
        view_58 = torch.ops.aten.view.default(addmm_19, [4, 64, 80]);  addmm_19 = None
        add_102 = torch.ops.aten.add.Tensor(add_98, view_58);  add_98 = view_58 = None
        clone_15 = torch.ops.aten.clone.default(add_102, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_57 = var_mean_11[0]
        getitem_58 = var_mean_11[1];  var_mean_11 = None
        add_103 = torch.ops.aten.add.Tensor(getitem_57, 1e-05);  getitem_57 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        sub_34 = torch.ops.aten.sub.Tensor(clone_15, getitem_58);  clone_15 = getitem_58 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = rsqrt_34 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, arg180_1);  mul_68 = arg180_1 = None
        add_104 = torch.ops.aten.add.Tensor(mul_69, arg181_1);  mul_69 = arg181_1 = None
        view_59 = torch.ops.aten.view.default(add_104, [256, 80]);  add_104 = None
        permute_36 = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg183_1, view_59, permute_36);  arg183_1 = view_59 = permute_36 = None
        view_60 = torch.ops.aten.view.default(addmm_20, [4, 64, 240]);  addmm_20 = None
        view_61 = torch.ops.aten.view.default(view_60, [4, 64, 3, 4, 20]);  view_60 = None
        permute_37 = torch.ops.aten.permute.default(view_61, [2, 0, 3, 1, 4]);  view_61 = None
        unbind_5 = torch.ops.aten.unbind.int(permute_37);  permute_37 = None
        getitem_59 = unbind_5[0]
        getitem_60 = unbind_5[1]
        getitem_61 = unbind_5[2];  unbind_5 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_59, getitem_60, getitem_61, None, False);  getitem_59 = getitem_60 = getitem_61 = None
        getitem_62 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_38 = torch.ops.aten.permute.default(getitem_62, [0, 2, 1, 3]);  getitem_62 = None
        view_62 = torch.ops.aten.view.default(permute_38, [4, 64, 80]);  permute_38 = None
        view_63 = torch.ops.aten.view.default(view_62, [256, 80]);  view_62 = None
        permute_39 = torch.ops.aten.permute.default(arg184_1, [1, 0]);  arg184_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg185_1, view_63, permute_39);  arg185_1 = view_63 = permute_39 = None
        view_64 = torch.ops.aten.view.default(addmm_21, [4, 64, 80]);  addmm_21 = None
        add_105 = torch.ops.aten.add.Tensor(add_102, view_64);  add_102 = view_64 = None
        clone_16 = torch.ops.aten.clone.default(add_105, memory_format = torch.contiguous_format)
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_106 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        sub_35 = torch.ops.aten.sub.Tensor(clone_16, getitem_67);  clone_16 = getitem_67 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_35);  sub_35 = rsqrt_35 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg186_1);  mul_70 = arg186_1 = None
        add_107 = torch.ops.aten.add.Tensor(mul_71, arg187_1);  mul_71 = arg187_1 = None
        view_65 = torch.ops.aten.view.default(add_107, [256, 80]);  add_107 = None
        permute_40 = torch.ops.aten.permute.default(arg188_1, [1, 0]);  arg188_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg189_1, view_65, permute_40);  arg189_1 = view_65 = permute_40 = None
        view_66 = torch.ops.aten.view.default(addmm_22, [4, 64, 160]);  addmm_22 = None
        neg_22 = torch.ops.aten.neg.default(view_66)
        exp_22 = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_108 = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22 = torch.ops.aten.div.Tensor(view_66, add_108);  view_66 = add_108 = None
        view_67 = torch.ops.aten.view.default(div_22, [256, 160]);  div_22 = None
        permute_41 = torch.ops.aten.permute.default(arg190_1, [1, 0]);  arg190_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg191_1, view_67, permute_41);  arg191_1 = view_67 = permute_41 = None
        view_68 = torch.ops.aten.view.default(addmm_23, [4, 64, 80]);  addmm_23 = None
        add_109 = torch.ops.aten.add.Tensor(add_105, view_68);  add_105 = view_68 = None
        clone_17 = torch.ops.aten.clone.default(add_109, memory_format = torch.contiguous_format);  add_109 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_17, [2], correction = 0, keepdim = True)
        getitem_68 = var_mean_13[0]
        getitem_69 = var_mean_13[1];  var_mean_13 = None
        add_110 = torch.ops.aten.add.Tensor(getitem_68, 1e-05);  getitem_68 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_110);  add_110 = None
        sub_36 = torch.ops.aten.sub.Tensor(clone_17, getitem_69);  clone_17 = getitem_69 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = rsqrt_36 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg192_1);  mul_72 = arg192_1 = None
        add_111 = torch.ops.aten.add.Tensor(mul_73, arg193_1);  mul_73 = arg193_1 = None
        view_69 = torch.ops.aten.view.default(add_111, [1, 4, 64, -1]);  add_111 = None
        permute_42 = torch.ops.aten.permute.default(view_69, [0, 3, 2, 1]);  view_69 = None
        clone_18 = torch.ops.aten.clone.default(permute_42, memory_format = torch.contiguous_format);  permute_42 = None
        view_70 = torch.ops.aten.view.default(clone_18, [640, 8, 2, 2]);  clone_18 = None
        permute_43 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        clone_19 = torch.ops.aten.clone.default(permute_43, memory_format = torch.contiguous_format);  permute_43 = None
        view_71 = torch.ops.aten.view.default(clone_19, [1, 80, 16, 16]);  clone_19 = None
        convolution_25 = torch.ops.aten.convolution.default(view_71, arg194_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_71 = arg194_1 = None
        add_112 = torch.ops.aten.add.Tensor(arg196_1, 1e-05);  arg196_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_185);  convolution_25 = unsqueeze_185 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_187);  sub_37 = unsqueeze_187 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_189);  mul_74 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_113 = torch.ops.aten.add.Tensor(mul_75, unsqueeze_191);  mul_75 = unsqueeze_191 = None
        neg_23 = torch.ops.aten.neg.default(add_113)
        exp_23 = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_114 = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23 = torch.ops.aten.div.Tensor(add_113, add_114);  add_113 = add_114 = None
        cat_1 = torch.ops.aten.cat.default([add_78, div_23], 1);  add_78 = div_23 = None
        convolution_26 = torch.ops.aten.convolution.default(cat_1, arg199_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat_1 = arg199_1 = None
        add_115 = torch.ops.aten.add.Tensor(arg201_1, 1e-05);  arg201_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_193);  convolution_26 = unsqueeze_193 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_195);  sub_38 = unsqueeze_195 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_197);  mul_76 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_116 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_199);  mul_77 = unsqueeze_199 = None
        neg_24 = torch.ops.aten.neg.default(add_116)
        exp_24 = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_117 = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24 = torch.ops.aten.div.Tensor(add_116, add_117);  add_116 = add_117 = None
        convolution_27 = torch.ops.aten.convolution.default(div_24, arg204_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_24 = arg204_1 = None
        add_118 = torch.ops.aten.add.Tensor(arg206_1, 1e-05);  arg206_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_201);  convolution_27 = unsqueeze_201 = None
        mul_78 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_203);  sub_39 = unsqueeze_203 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_205);  mul_78 = unsqueeze_205 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_119 = torch.ops.aten.add.Tensor(mul_79, unsqueeze_207);  mul_79 = unsqueeze_207 = None
        neg_25 = torch.ops.aten.neg.default(add_119)
        exp_25 = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_120 = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25 = torch.ops.aten.div.Tensor(add_119, add_120);  add_119 = add_120 = None
        convolution_28 = torch.ops.aten.convolution.default(div_25, arg209_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  div_25 = arg209_1 = None
        add_121 = torch.ops.aten.add.Tensor(arg211_1, 1e-05);  arg211_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_209);  convolution_28 = unsqueeze_209 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_211);  sub_40 = unsqueeze_211 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_213);  mul_80 = unsqueeze_213 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_122 = torch.ops.aten.add.Tensor(mul_81, unsqueeze_215);  mul_81 = unsqueeze_215 = None
        neg_26 = torch.ops.aten.neg.default(add_122)
        exp_26 = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_123 = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26 = torch.ops.aten.div.Tensor(add_122, add_123);  add_122 = add_123 = None
        convolution_29 = torch.ops.aten.convolution.default(div_26, arg214_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_26 = arg214_1 = None
        add_124 = torch.ops.aten.add.Tensor(arg216_1, 1e-05);  arg216_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_217);  convolution_29 = unsqueeze_217 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_219);  sub_41 = unsqueeze_219 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_221);  mul_82 = unsqueeze_221 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_125 = torch.ops.aten.add.Tensor(mul_83, unsqueeze_223);  mul_83 = unsqueeze_223 = None
        convolution_30 = torch.ops.aten.convolution.default(add_125, arg219_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg219_1 = None
        add_126 = torch.ops.aten.add.Tensor(arg221_1, 1e-05);  arg221_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_225);  convolution_30 = unsqueeze_225 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_227);  sub_42 = unsqueeze_227 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_229);  mul_84 = unsqueeze_229 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_127 = torch.ops.aten.add.Tensor(mul_85, unsqueeze_231);  mul_85 = unsqueeze_231 = None
        neg_27 = torch.ops.aten.neg.default(add_127)
        exp_27 = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_128 = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27 = torch.ops.aten.div.Tensor(add_127, add_128);  add_127 = add_128 = None
        convolution_31 = torch.ops.aten.convolution.default(div_27, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_27 = arg224_1 = None
        view_72 = torch.ops.aten.view.default(convolution_31, [384, 2, 4, 2]);  convolution_31 = None
        permute_44 = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None
        clone_20 = torch.ops.aten.clone.default(permute_44, memory_format = torch.contiguous_format);  permute_44 = None
        view_73 = torch.ops.aten.view.default(clone_20, [1, 96, 16, 4]);  clone_20 = None
        permute_45 = torch.ops.aten.permute.default(view_73, [0, 3, 2, 1]);  view_73 = None
        view_74 = torch.ops.aten.view.default(permute_45, [4, 16, 96]);  permute_45 = None
        clone_21 = torch.ops.aten.clone.default(view_74, memory_format = torch.contiguous_format)
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_21, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_14[0]
        getitem_71 = var_mean_14[1];  var_mean_14 = None
        add_129 = torch.ops.aten.add.Tensor(getitem_70, 1e-05);  getitem_70 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        sub_43 = torch.ops.aten.sub.Tensor(clone_21, getitem_71);  clone_21 = getitem_71 = None
        mul_86 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = rsqrt_43 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, arg225_1);  mul_86 = arg225_1 = None
        add_130 = torch.ops.aten.add.Tensor(mul_87, arg226_1);  mul_87 = arg226_1 = None
        view_75 = torch.ops.aten.view.default(add_130, [64, 96]);  add_130 = None
        permute_46 = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg228_1, view_75, permute_46);  arg228_1 = view_75 = permute_46 = None
        view_76 = torch.ops.aten.view.default(addmm_24, [4, 16, 288]);  addmm_24 = None
        view_77 = torch.ops.aten.view.default(view_76, [4, 16, 3, 4, 24]);  view_76 = None
        permute_47 = torch.ops.aten.permute.default(view_77, [2, 0, 3, 1, 4]);  view_77 = None
        unbind_6 = torch.ops.aten.unbind.int(permute_47);  permute_47 = None
        getitem_72 = unbind_6[0]
        getitem_73 = unbind_6[1]
        getitem_74 = unbind_6[2];  unbind_6 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_72, getitem_73, getitem_74, None, False);  getitem_72 = getitem_73 = getitem_74 = None
        getitem_75 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_48 = torch.ops.aten.permute.default(getitem_75, [0, 2, 1, 3]);  getitem_75 = None
        view_78 = torch.ops.aten.view.default(permute_48, [4, 16, 96]);  permute_48 = None
        view_79 = torch.ops.aten.view.default(view_78, [64, 96]);  view_78 = None
        permute_49 = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg230_1, view_79, permute_49);  arg230_1 = view_79 = permute_49 = None
        view_80 = torch.ops.aten.view.default(addmm_25, [4, 16, 96]);  addmm_25 = None
        add_131 = torch.ops.aten.add.Tensor(view_74, view_80);  view_74 = view_80 = None
        clone_22 = torch.ops.aten.clone.default(add_131, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_22, [2], correction = 0, keepdim = True)
        getitem_79 = var_mean_15[0]
        getitem_80 = var_mean_15[1];  var_mean_15 = None
        add_132 = torch.ops.aten.add.Tensor(getitem_79, 1e-05);  getitem_79 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        sub_44 = torch.ops.aten.sub.Tensor(clone_22, getitem_80);  clone_22 = getitem_80 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_44);  sub_44 = rsqrt_44 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, arg231_1);  mul_88 = arg231_1 = None
        add_133 = torch.ops.aten.add.Tensor(mul_89, arg232_1);  mul_89 = arg232_1 = None
        view_81 = torch.ops.aten.view.default(add_133, [64, 96]);  add_133 = None
        permute_50 = torch.ops.aten.permute.default(arg233_1, [1, 0]);  arg233_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg234_1, view_81, permute_50);  arg234_1 = view_81 = permute_50 = None
        view_82 = torch.ops.aten.view.default(addmm_26, [4, 16, 192]);  addmm_26 = None
        neg_28 = torch.ops.aten.neg.default(view_82)
        exp_28 = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_134 = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28 = torch.ops.aten.div.Tensor(view_82, add_134);  view_82 = add_134 = None
        view_83 = torch.ops.aten.view.default(div_28, [64, 192]);  div_28 = None
        permute_51 = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg236_1, view_83, permute_51);  arg236_1 = view_83 = permute_51 = None
        view_84 = torch.ops.aten.view.default(addmm_27, [4, 16, 96]);  addmm_27 = None
        add_135 = torch.ops.aten.add.Tensor(add_131, view_84);  add_131 = view_84 = None
        clone_23 = torch.ops.aten.clone.default(add_135, memory_format = torch.contiguous_format)
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_23, [2], correction = 0, keepdim = True)
        getitem_81 = var_mean_16[0]
        getitem_82 = var_mean_16[1];  var_mean_16 = None
        add_136 = torch.ops.aten.add.Tensor(getitem_81, 1e-05);  getitem_81 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        sub_45 = torch.ops.aten.sub.Tensor(clone_23, getitem_82);  clone_23 = getitem_82 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = rsqrt_45 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, arg237_1);  mul_90 = arg237_1 = None
        add_137 = torch.ops.aten.add.Tensor(mul_91, arg238_1);  mul_91 = arg238_1 = None
        view_85 = torch.ops.aten.view.default(add_137, [64, 96]);  add_137 = None
        permute_52 = torch.ops.aten.permute.default(arg239_1, [1, 0]);  arg239_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg240_1, view_85, permute_52);  arg240_1 = view_85 = permute_52 = None
        view_86 = torch.ops.aten.view.default(addmm_28, [4, 16, 288]);  addmm_28 = None
        view_87 = torch.ops.aten.view.default(view_86, [4, 16, 3, 4, 24]);  view_86 = None
        permute_53 = torch.ops.aten.permute.default(view_87, [2, 0, 3, 1, 4]);  view_87 = None
        unbind_7 = torch.ops.aten.unbind.int(permute_53);  permute_53 = None
        getitem_83 = unbind_7[0]
        getitem_84 = unbind_7[1]
        getitem_85 = unbind_7[2];  unbind_7 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_83, getitem_84, getitem_85, None, False);  getitem_83 = getitem_84 = getitem_85 = None
        getitem_86 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_54 = torch.ops.aten.permute.default(getitem_86, [0, 2, 1, 3]);  getitem_86 = None
        view_88 = torch.ops.aten.view.default(permute_54, [4, 16, 96]);  permute_54 = None
        view_89 = torch.ops.aten.view.default(view_88, [64, 96]);  view_88 = None
        permute_55 = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg242_1, view_89, permute_55);  arg242_1 = view_89 = permute_55 = None
        view_90 = torch.ops.aten.view.default(addmm_29, [4, 16, 96]);  addmm_29 = None
        add_138 = torch.ops.aten.add.Tensor(add_135, view_90);  add_135 = view_90 = None
        clone_24 = torch.ops.aten.clone.default(add_138, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_24, [2], correction = 0, keepdim = True)
        getitem_90 = var_mean_17[0]
        getitem_91 = var_mean_17[1];  var_mean_17 = None
        add_139 = torch.ops.aten.add.Tensor(getitem_90, 1e-05);  getitem_90 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        sub_46 = torch.ops.aten.sub.Tensor(clone_24, getitem_91);  clone_24 = getitem_91 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_46, rsqrt_46);  sub_46 = rsqrt_46 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_92, arg243_1);  mul_92 = arg243_1 = None
        add_140 = torch.ops.aten.add.Tensor(mul_93, arg244_1);  mul_93 = arg244_1 = None
        view_91 = torch.ops.aten.view.default(add_140, [64, 96]);  add_140 = None
        permute_56 = torch.ops.aten.permute.default(arg245_1, [1, 0]);  arg245_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg246_1, view_91, permute_56);  arg246_1 = view_91 = permute_56 = None
        view_92 = torch.ops.aten.view.default(addmm_30, [4, 16, 192]);  addmm_30 = None
        neg_29 = torch.ops.aten.neg.default(view_92)
        exp_29 = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_141 = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29 = torch.ops.aten.div.Tensor(view_92, add_141);  view_92 = add_141 = None
        view_93 = torch.ops.aten.view.default(div_29, [64, 192]);  div_29 = None
        permute_57 = torch.ops.aten.permute.default(arg247_1, [1, 0]);  arg247_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg248_1, view_93, permute_57);  arg248_1 = view_93 = permute_57 = None
        view_94 = torch.ops.aten.view.default(addmm_31, [4, 16, 96]);  addmm_31 = None
        add_142 = torch.ops.aten.add.Tensor(add_138, view_94);  add_138 = view_94 = None
        clone_25 = torch.ops.aten.clone.default(add_142, memory_format = torch.contiguous_format)
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_25, [2], correction = 0, keepdim = True)
        getitem_92 = var_mean_18[0]
        getitem_93 = var_mean_18[1];  var_mean_18 = None
        add_143 = torch.ops.aten.add.Tensor(getitem_92, 1e-05);  getitem_92 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        sub_47 = torch.ops.aten.sub.Tensor(clone_25, getitem_93);  clone_25 = getitem_93 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_47);  sub_47 = rsqrt_47 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, arg249_1);  mul_94 = arg249_1 = None
        add_144 = torch.ops.aten.add.Tensor(mul_95, arg250_1);  mul_95 = arg250_1 = None
        view_95 = torch.ops.aten.view.default(add_144, [64, 96]);  add_144 = None
        permute_58 = torch.ops.aten.permute.default(arg251_1, [1, 0]);  arg251_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg252_1, view_95, permute_58);  arg252_1 = view_95 = permute_58 = None
        view_96 = torch.ops.aten.view.default(addmm_32, [4, 16, 288]);  addmm_32 = None
        view_97 = torch.ops.aten.view.default(view_96, [4, 16, 3, 4, 24]);  view_96 = None
        permute_59 = torch.ops.aten.permute.default(view_97, [2, 0, 3, 1, 4]);  view_97 = None
        unbind_8 = torch.ops.aten.unbind.int(permute_59);  permute_59 = None
        getitem_94 = unbind_8[0]
        getitem_95 = unbind_8[1]
        getitem_96 = unbind_8[2];  unbind_8 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_94, getitem_95, getitem_96, None, False);  getitem_94 = getitem_95 = getitem_96 = None
        getitem_97 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_60 = torch.ops.aten.permute.default(getitem_97, [0, 2, 1, 3]);  getitem_97 = None
        view_98 = torch.ops.aten.view.default(permute_60, [4, 16, 96]);  permute_60 = None
        view_99 = torch.ops.aten.view.default(view_98, [64, 96]);  view_98 = None
        permute_61 = torch.ops.aten.permute.default(arg253_1, [1, 0]);  arg253_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg254_1, view_99, permute_61);  arg254_1 = view_99 = permute_61 = None
        view_100 = torch.ops.aten.view.default(addmm_33, [4, 16, 96]);  addmm_33 = None
        add_145 = torch.ops.aten.add.Tensor(add_142, view_100);  add_142 = view_100 = None
        clone_26 = torch.ops.aten.clone.default(add_145, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_26, [2], correction = 0, keepdim = True)
        getitem_101 = var_mean_19[0]
        getitem_102 = var_mean_19[1];  var_mean_19 = None
        add_146 = torch.ops.aten.add.Tensor(getitem_101, 1e-05);  getitem_101 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        sub_48 = torch.ops.aten.sub.Tensor(clone_26, getitem_102);  clone_26 = getitem_102 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_48);  sub_48 = rsqrt_48 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg255_1);  mul_96 = arg255_1 = None
        add_147 = torch.ops.aten.add.Tensor(mul_97, arg256_1);  mul_97 = arg256_1 = None
        view_101 = torch.ops.aten.view.default(add_147, [64, 96]);  add_147 = None
        permute_62 = torch.ops.aten.permute.default(arg257_1, [1, 0]);  arg257_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg258_1, view_101, permute_62);  arg258_1 = view_101 = permute_62 = None
        view_102 = torch.ops.aten.view.default(addmm_34, [4, 16, 192]);  addmm_34 = None
        neg_30 = torch.ops.aten.neg.default(view_102)
        exp_30 = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_148 = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30 = torch.ops.aten.div.Tensor(view_102, add_148);  view_102 = add_148 = None
        view_103 = torch.ops.aten.view.default(div_30, [64, 192]);  div_30 = None
        permute_63 = torch.ops.aten.permute.default(arg259_1, [1, 0]);  arg259_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg260_1, view_103, permute_63);  arg260_1 = view_103 = permute_63 = None
        view_104 = torch.ops.aten.view.default(addmm_35, [4, 16, 96]);  addmm_35 = None
        add_149 = torch.ops.aten.add.Tensor(add_145, view_104);  add_145 = view_104 = None
        clone_27 = torch.ops.aten.clone.default(add_149, memory_format = torch.contiguous_format);  add_149 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(clone_27, [2], correction = 0, keepdim = True)
        getitem_103 = var_mean_20[0]
        getitem_104 = var_mean_20[1];  var_mean_20 = None
        add_150 = torch.ops.aten.add.Tensor(getitem_103, 1e-05);  getitem_103 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        sub_49 = torch.ops.aten.sub.Tensor(clone_27, getitem_104);  clone_27 = getitem_104 = None
        mul_98 = torch.ops.aten.mul.Tensor(sub_49, rsqrt_49);  sub_49 = rsqrt_49 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_98, arg261_1);  mul_98 = arg261_1 = None
        add_151 = torch.ops.aten.add.Tensor(mul_99, arg262_1);  mul_99 = arg262_1 = None
        view_105 = torch.ops.aten.view.default(add_151, [1, 4, 16, -1]);  add_151 = None
        permute_64 = torch.ops.aten.permute.default(view_105, [0, 3, 2, 1]);  view_105 = None
        clone_28 = torch.ops.aten.clone.default(permute_64, memory_format = torch.contiguous_format);  permute_64 = None
        view_106 = torch.ops.aten.view.default(clone_28, [384, 4, 2, 2]);  clone_28 = None
        permute_65 = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None
        clone_29 = torch.ops.aten.clone.default(permute_65, memory_format = torch.contiguous_format);  permute_65 = None
        view_107 = torch.ops.aten.view.default(clone_29, [1, 96, 8, 8]);  clone_29 = None
        convolution_32 = torch.ops.aten.convolution.default(view_107, arg263_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_107 = arg263_1 = None
        add_152 = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_152);  add_152 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_50 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_233);  convolution_32 = unsqueeze_233 = None
        mul_100 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_235);  sub_50 = unsqueeze_235 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_237);  mul_100 = unsqueeze_237 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_153 = torch.ops.aten.add.Tensor(mul_101, unsqueeze_239);  mul_101 = unsqueeze_239 = None
        neg_31 = torch.ops.aten.neg.default(add_153)
        exp_31 = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_154 = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31 = torch.ops.aten.div.Tensor(add_153, add_154);  add_153 = add_154 = None
        cat_2 = torch.ops.aten.cat.default([add_125, div_31], 1);  add_125 = div_31 = None
        convolution_33 = torch.ops.aten.convolution.default(cat_2, arg268_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat_2 = arg268_1 = None
        add_155 = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_51 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_241);  convolution_33 = unsqueeze_241 = None
        mul_102 = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_243);  sub_51 = unsqueeze_243 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_103 = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_245);  mul_102 = unsqueeze_245 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_156 = torch.ops.aten.add.Tensor(mul_103, unsqueeze_247);  mul_103 = unsqueeze_247 = None
        neg_32 = torch.ops.aten.neg.default(add_156)
        exp_32 = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_157 = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32 = torch.ops.aten.div.Tensor(add_156, add_157);  add_156 = add_157 = None
        convolution_34 = torch.ops.aten.convolution.default(div_32, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_32 = arg273_1 = None
        add_158 = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_158);  add_158 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_52 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_249);  convolution_34 = unsqueeze_249 = None
        mul_104 = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_251);  sub_52 = unsqueeze_251 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_104, unsqueeze_253);  mul_104 = unsqueeze_253 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_159 = torch.ops.aten.add.Tensor(mul_105, unsqueeze_255);  mul_105 = unsqueeze_255 = None
        neg_33 = torch.ops.aten.neg.default(add_159)
        exp_33 = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_160 = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33 = torch.ops.aten.div.Tensor(add_159, add_160);  add_159 = add_160 = None
        mean = torch.ops.aten.mean.dim(div_33, [-1, -2], True);  div_33 = None
        view_108 = torch.ops.aten.view.default(mean, [1, 320]);  mean = None
        permute_66 = torch.ops.aten.permute.default(arg278_1, [1, 0]);  arg278_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg279_1, view_108, permute_66);  arg279_1 = view_108 = permute_66 = None
        return (addmm_36,)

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
    buf16 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf16, (16, 32, 1, 1), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf17, (16,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf18, (16,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf19, (16,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf20, (16,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf21, (32, 16, 1, 1), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf22, (32,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf23, (32,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf24, (32,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf25, (32,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf26, (32, 1, 3, 3), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf27, (32,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf28, (32,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf29, (32,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf30, (32,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf31, (24, 32, 1, 1), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf32, (24,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf33, (24,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf34, (24,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf35, (24,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf36, (48, 24, 1, 1), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf37, (48,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf38, (48,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf39, (48,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf40, (48,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf41, (48, 1, 3, 3), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf42, (48,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf43, (48,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf44, (48,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf45, (48,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf46, (24, 48, 1, 1), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf47, (24,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf48, (24,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf49, (24,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf50, (24,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf51, (48, 24, 1, 1), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf52, (48,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf53, (48,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf54, (48,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf55, (48,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf56, (48, 1, 3, 3), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf57, (48,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf58, (48,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf59, (48,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf60, (48,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf61, (24, 48, 1, 1), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf62, (24,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf63, (24,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf64, (24,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf65, (24,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf66, (48, 24, 1, 1), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf67, (48,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf68, (48,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf69, (48,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf70, (48,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf71, (48, 1, 3, 3), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf72, (48,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf73, (48,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf74, (48,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf75, (48,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf76, (48, 48, 1, 1), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf77, (48,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf78, (48,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf79, (48,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf80, (48,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 82944, device=device(type='cuda', index=0))
    reader.tensor(buf81, (48, 48, 3, 3), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf82, (48,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf83, (48,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf84, (48,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf85, (48,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf86, (64, 48, 1, 1), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf87, (64,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf88, (64,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf89, (192, 64), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf90, (192,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf91, (64, 64), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf92, (64,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf93, (64,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf94, (64,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf95, (128, 64), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf96, (128,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf97, (64, 128), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf98, (64,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf99, (64,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf100, (64,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf101, (192, 64), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf102, (192,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf103, (64, 64), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf104, (64,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf105, (64,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf106, (64,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf107, (128, 64), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf108, (128,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf109, (64, 128), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf110, (64,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf111, (64,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf112, (64,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 12288, device=device(type='cuda', index=0))
    reader.tensor(buf113, (48, 64, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf114, (48,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf115, (48,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf116, (48,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf117, (48,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 165888, device=device(type='cuda', index=0))
    reader.tensor(buf118, (48, 96, 3, 3), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf119, (48,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf120, (48,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf121, (48,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf122, (48,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf123, (96, 48, 1, 1), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf124, (96,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf125, (96,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf126, (96,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf127, (96,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf128, (96, 1, 3, 3), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf129, (96,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf130, (96,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf131, (96,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf132, (96,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf133, (64, 96, 1, 1), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf134, (64,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf135, (64,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf136, (64,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf137, (64,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf138, (64, 64, 3, 3), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf139, (64,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf140, (64,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf141, (64,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf142, (64,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 20480, device=device(type='cuda', index=0))
    reader.tensor(buf143, (80, 64, 1, 1), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf144, (80,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf145, (80,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf146, (240, 80), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf147, (240,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf148, (80, 80), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf149, (80,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf150, (80,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf151, (80,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf152, (160, 80), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf153, (160,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf154, (80, 160), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf155, (80,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf156, (80,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf157, (80,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf158, (240, 80), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf159, (240,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf160, (80, 80), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf161, (80,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf162, (80,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf163, (80,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf164, (160, 80), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf165, (160,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf166, (80, 160), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf167, (80,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf168, (80,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf169, (80,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf170, (240, 80), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf171, (240,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf172, (80, 80), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf173, (80,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf174, (80,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf175, (80,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf176, (160, 80), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf177, (160,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf178, (80, 160), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf179, (80,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf180, (80,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf181, (80,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf182, (240, 80), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf183, (240,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 25600, device=device(type='cuda', index=0))
    reader.tensor(buf184, (80, 80), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf185, (80,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf186, (80,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf187, (80,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf188, (160, 80), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf189, (160,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 51200, device=device(type='cuda', index=0))
    reader.tensor(buf190, (80, 160), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf191, (80,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf192, (80,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf193, (80,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 20480, device=device(type='cuda', index=0))
    reader.tensor(buf194, (64, 80, 1, 1), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf195, (64,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf196, (64,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf197, (64,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf198, (64,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 294912, device=device(type='cuda', index=0))
    reader.tensor(buf199, (64, 128, 3, 3), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf200, (64,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf201, (64,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf202, (64,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf203, (64,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf204, (128, 64, 1, 1), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf205, (128,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf206, (128,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf207, (128,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf208, (128,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf209, (128, 1, 3, 3), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf210, (128,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf211, (128,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf212, (128,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf213, (128,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 40960, device=device(type='cuda', index=0))
    reader.tensor(buf214, (80, 128, 1, 1), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf215, (80,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf216, (80,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf217, (80,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf218, (80,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 230400, device=device(type='cuda', index=0))
    reader.tensor(buf219, (80, 80, 3, 3), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf220, (80,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf221, (80,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf222, (80,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf223, (80,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 30720, device=device(type='cuda', index=0))
    reader.tensor(buf224, (96, 80, 1, 1), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf225, (96,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf226, (96,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf227, (288, 96), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf228, (288,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf229, (96, 96), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf230, (96,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf231, (96,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf232, (96,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf233, (192, 96), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf234, (192,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf235, (96, 192), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf236, (96,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf237, (96,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf238, (96,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf239, (288, 96), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf240, (288,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf241, (96, 96), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf242, (96,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf243, (96,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf244, (96,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf245, (192, 96), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf246, (192,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf247, (96, 192), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf248, (96,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf249, (96,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf250, (96,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf251, (288, 96), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf252, (288,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf253, (96, 96), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf254, (96,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf255, (96,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf256, (96,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf257, (192, 96), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf258, (192,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 73728, device=device(type='cuda', index=0))
    reader.tensor(buf259, (96, 192), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf260, (96,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf261, (96,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf262, (96,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 30720, device=device(type='cuda', index=0))
    reader.tensor(buf263, (80, 96, 1, 1), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf264, (80,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf265, (80,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf266, (80,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf267, (80,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 460800, device=device(type='cuda', index=0))
    reader.tensor(buf268, (80, 160, 3, 3), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf269, (80,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf270, (80,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf271, (80,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf272, (80,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 102400, device=device(type='cuda', index=0))
    reader.tensor(buf273, (320, 80, 1, 1), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf274, (320,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf275, (320,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf276, (320,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf277, (320,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 1280000, device=device(type='cuda', index=0))
    reader.tensor(buf278, (1000, 320), is_leaf=True)  # arg278_1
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
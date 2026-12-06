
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/extra/off-tv03-P/Boff'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1):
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
        convolution_1 = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div = arg6_1 = None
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
        mean = torch.ops.aten.mean.dim(div_1, [-1, -2], True)
        view = torch.ops.aten.view.default(mean, [1, 32]);  mean = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1 = torch.ops.aten.view.default(arg11_1, [8, 32]);  arg11_1 = None
        mul_4 = torch.ops.aten.mul.Tensor(unsqueeze_16, view_1);  unsqueeze_16 = view_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_4, [-1]);  mul_4 = None
        add_6 = torch.ops.aten.add.Tensor(sum_1, arg12_1);  sum_1 = arg12_1 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(add_6, 2);  add_6 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(unsqueeze_17, 3);  unsqueeze_17 = None
        neg_2 = torch.ops.aten.neg.default(unsqueeze_18)
        exp_2 = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_7 = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2 = torch.ops.aten.div.Tensor(unsqueeze_18, add_7);  unsqueeze_18 = add_7 = None
        squeeze = torch.ops.aten.squeeze.dim(div_2, 3);  div_2 = None
        squeeze_1 = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None
        view_4 = torch.ops.aten.view.default(arg13_1, [32, 8]);  arg13_1 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(unsqueeze_25, 3);  unsqueeze_25 = None
        view_5 = torch.ops.aten.view.default(unsqueeze_26, [1, 8]);  unsqueeze_26 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        mul_5 = torch.ops.aten.mul.Tensor(unsqueeze_27, view_4);  unsqueeze_27 = view_4 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_5, [-1]);  mul_5 = None
        add_8 = torch.ops.aten.add.Tensor(sum_2, arg14_1);  sum_2 = arg14_1 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(add_8, 2);  add_8 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, 3);  unsqueeze_28 = None
        sigmoid = torch.ops.aten.sigmoid.default(unsqueeze_29);  unsqueeze_29 = None
        mul_6 = torch.ops.aten.mul.Tensor(sigmoid, div_1);  sigmoid = div_1 = None
        convolution_2 = torch.ops.aten.convolution.default(mul_6, arg15_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_6 = arg15_1 = None
        add_9 = torch.ops.aten.add.Tensor(arg17_1, 1e-05);  arg17_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_31);  convolution_2 = unsqueeze_31 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_33);  sub_2 = unsqueeze_33 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_35);  mul_7 = unsqueeze_35 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        add_10 = torch.ops.aten.add.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        convolution_3 = torch.ops.aten.convolution.default(add_10, arg20_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_10 = arg20_1 = None
        add_11 = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_39);  convolution_3 = unsqueeze_39 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_41);  sub_3 = unsqueeze_41 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_43);  mul_9 = unsqueeze_43 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        add_12 = torch.ops.aten.add.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        neg_3 = torch.ops.aten.neg.default(add_12)
        exp_3 = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_13 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(add_12, add_13);  add_12 = add_13 = None
        convolution_4 = torch.ops.aten.convolution.default(div_3, arg25_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_3 = arg25_1 = None
        add_14 = torch.ops.aten.add.Tensor(arg27_1, 1e-05);  arg27_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_47);  convolution_4 = unsqueeze_47 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_49);  sub_4 = unsqueeze_49 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_51);  mul_11 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        add_15 = torch.ops.aten.add.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        neg_4 = torch.ops.aten.neg.default(add_15)
        exp_4 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_16 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(add_15, add_16);  add_15 = add_16 = None
        mean_1 = torch.ops.aten.mean.dim(div_4, [-1, -2], True)
        view_6 = torch.ops.aten.view.default(mean_1, [1, 96]);  mean_1 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7 = torch.ops.aten.view.default(arg30_1, [4, 96]);  arg30_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(unsqueeze_54, view_7);  unsqueeze_54 = view_7 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_13, [-1]);  mul_13 = None
        add_17 = torch.ops.aten.add.Tensor(sum_3, arg31_1);  sum_3 = arg31_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(add_17, 2);  add_17 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(unsqueeze_55, 3);  unsqueeze_55 = None
        neg_5 = torch.ops.aten.neg.default(unsqueeze_56)
        exp_5 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_18 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(unsqueeze_56, add_18);  unsqueeze_56 = add_18 = None
        squeeze_2 = torch.ops.aten.squeeze.dim(div_5, 3);  div_5 = None
        squeeze_3 = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None
        view_10 = torch.ops.aten.view.default(arg32_1, [96, 4]);  arg32_1 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(unsqueeze_63, 3);  unsqueeze_63 = None
        view_11 = torch.ops.aten.view.default(unsqueeze_64, [1, 4]);  unsqueeze_64 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_14 = torch.ops.aten.mul.Tensor(unsqueeze_65, view_10);  unsqueeze_65 = view_10 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_14, [-1]);  mul_14 = None
        add_19 = torch.ops.aten.add.Tensor(sum_4, arg33_1);  sum_4 = arg33_1 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(add_19, 2);  add_19 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, 3);  unsqueeze_66 = None
        sigmoid_1 = torch.ops.aten.sigmoid.default(unsqueeze_67);  unsqueeze_67 = None
        mul_15 = torch.ops.aten.mul.Tensor(sigmoid_1, div_4);  sigmoid_1 = div_4 = None
        convolution_5 = torch.ops.aten.convolution.default(mul_15, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_15 = arg34_1 = None
        add_20 = torch.ops.aten.add.Tensor(arg36_1, 1e-05);  arg36_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_69);  convolution_5 = unsqueeze_69 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_71);  sub_5 = unsqueeze_71 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_73);  mul_16 = unsqueeze_73 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        add_21 = torch.ops.aten.add.Tensor(mul_17, unsqueeze_75);  mul_17 = unsqueeze_75 = None
        convolution_6 = torch.ops.aten.convolution.default(add_21, arg39_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg39_1 = None
        add_22 = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_77);  convolution_6 = unsqueeze_77 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_79);  sub_6 = unsqueeze_79 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_81);  mul_18 = unsqueeze_81 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        add_23 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_83);  mul_19 = unsqueeze_83 = None
        neg_6 = torch.ops.aten.neg.default(add_23)
        exp_6 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_24 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(add_23, add_24);  add_23 = add_24 = None
        convolution_7 = torch.ops.aten.convolution.default(div_6, arg44_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_6 = arg44_1 = None
        add_25 = torch.ops.aten.add.Tensor(arg46_1, 1e-05);  arg46_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_85);  convolution_7 = unsqueeze_85 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_87);  sub_7 = unsqueeze_87 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_89);  mul_20 = unsqueeze_89 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(arg48_1, -1);  arg48_1 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        add_26 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_91);  mul_21 = unsqueeze_91 = None
        neg_7 = torch.ops.aten.neg.default(add_26)
        exp_7 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_27 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(add_26, add_27);  add_26 = add_27 = None
        mean_2 = torch.ops.aten.mean.dim(div_7, [-1, -2], True)
        view_12 = torch.ops.aten.view.default(mean_2, [1, 144]);  mean_2 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13 = torch.ops.aten.view.default(arg49_1, [6, 144]);  arg49_1 = None
        mul_22 = torch.ops.aten.mul.Tensor(unsqueeze_92, view_13);  unsqueeze_92 = view_13 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_22, [-1]);  mul_22 = None
        add_28 = torch.ops.aten.add.Tensor(sum_5, arg50_1);  sum_5 = arg50_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(add_28, 2);  add_28 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(unsqueeze_93, 3);  unsqueeze_93 = None
        neg_8 = torch.ops.aten.neg.default(unsqueeze_94)
        exp_8 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_29 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(unsqueeze_94, add_29);  unsqueeze_94 = add_29 = None
        squeeze_4 = torch.ops.aten.squeeze.dim(div_8, 3);  div_8 = None
        squeeze_5 = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None
        view_16 = torch.ops.aten.view.default(arg51_1, [144, 6]);  arg51_1 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(unsqueeze_101, 3);  unsqueeze_101 = None
        view_17 = torch.ops.aten.view.default(unsqueeze_102, [1, 6]);  unsqueeze_102 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        mul_23 = torch.ops.aten.mul.Tensor(unsqueeze_103, view_16);  unsqueeze_103 = view_16 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_23, [-1]);  mul_23 = None
        add_30 = torch.ops.aten.add.Tensor(sum_6, arg52_1);  sum_6 = arg52_1 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(add_30, 2);  add_30 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, 3);  unsqueeze_104 = None
        sigmoid_2 = torch.ops.aten.sigmoid.default(unsqueeze_105);  unsqueeze_105 = None
        mul_24 = torch.ops.aten.mul.Tensor(sigmoid_2, div_7);  sigmoid_2 = div_7 = None
        convolution_8 = torch.ops.aten.convolution.default(mul_24, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_24 = arg53_1 = None
        add_31 = torch.ops.aten.add.Tensor(arg55_1, 1e-05);  arg55_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_107);  convolution_8 = unsqueeze_107 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_109);  sub_8 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_111);  mul_25 = unsqueeze_111 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        add_32 = torch.ops.aten.add.Tensor(mul_26, unsqueeze_113);  mul_26 = unsqueeze_113 = None
        add_33 = torch.ops.aten.add.Tensor(add_32, add_21);  add_32 = add_21 = None
        convolution_9 = torch.ops.aten.convolution.default(add_33, arg58_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_33 = arg58_1 = None
        add_34 = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_115);  convolution_9 = unsqueeze_115 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_117);  sub_9 = unsqueeze_117 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_119);  mul_27 = unsqueeze_119 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_35 = torch.ops.aten.add.Tensor(mul_28, unsqueeze_121);  mul_28 = unsqueeze_121 = None
        neg_9 = torch.ops.aten.neg.default(add_35)
        exp_9 = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_36 = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9 = torch.ops.aten.div.Tensor(add_35, add_36);  add_35 = add_36 = None
        convolution_10 = torch.ops.aten.convolution.default(div_9, arg63_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 144);  div_9 = arg63_1 = None
        add_37 = torch.ops.aten.add.Tensor(arg65_1, 1e-05);  arg65_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_123);  convolution_10 = unsqueeze_123 = None
        mul_29 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_125);  sub_10 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_30 = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_127);  mul_29 = unsqueeze_127 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_38 = torch.ops.aten.add.Tensor(mul_30, unsqueeze_129);  mul_30 = unsqueeze_129 = None
        neg_10 = torch.ops.aten.neg.default(add_38)
        exp_10 = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_39 = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10 = torch.ops.aten.div.Tensor(add_38, add_39);  add_38 = add_39 = None
        mean_3 = torch.ops.aten.mean.dim(div_10, [-1, -2], True)
        view_18 = torch.ops.aten.view.default(mean_3, [1, 144]);  mean_3 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19 = torch.ops.aten.view.default(arg68_1, [6, 144]);  arg68_1 = None
        mul_31 = torch.ops.aten.mul.Tensor(unsqueeze_130, view_19);  unsqueeze_130 = view_19 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_31, [-1]);  mul_31 = None
        add_40 = torch.ops.aten.add.Tensor(sum_7, arg69_1);  sum_7 = arg69_1 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None
        neg_11 = torch.ops.aten.neg.default(unsqueeze_132)
        exp_11 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_41 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(unsqueeze_132, add_41);  unsqueeze_132 = add_41 = None
        squeeze_6 = torch.ops.aten.squeeze.dim(div_11, 3);  div_11 = None
        squeeze_7 = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None
        view_22 = torch.ops.aten.view.default(arg70_1, [144, 6]);  arg70_1 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(unsqueeze_139, 3);  unsqueeze_139 = None
        view_23 = torch.ops.aten.view.default(unsqueeze_140, [1, 6]);  unsqueeze_140 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        mul_32 = torch.ops.aten.mul.Tensor(unsqueeze_141, view_22);  unsqueeze_141 = view_22 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_32, [-1]);  mul_32 = None
        add_42 = torch.ops.aten.add.Tensor(sum_8, arg71_1);  sum_8 = arg71_1 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(add_42, 2);  add_42 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, 3);  unsqueeze_142 = None
        sigmoid_3 = torch.ops.aten.sigmoid.default(unsqueeze_143);  unsqueeze_143 = None
        mul_33 = torch.ops.aten.mul.Tensor(sigmoid_3, div_10);  sigmoid_3 = div_10 = None
        convolution_11 = torch.ops.aten.convolution.default(mul_33, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_33 = arg72_1 = None
        add_43 = torch.ops.aten.add.Tensor(arg74_1, 1e-05);  arg74_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_145);  convolution_11 = unsqueeze_145 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_147);  sub_11 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_149);  mul_34 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_44 = torch.ops.aten.add.Tensor(mul_35, unsqueeze_151);  mul_35 = unsqueeze_151 = None
        convolution_12 = torch.ops.aten.convolution.default(add_44, arg77_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg77_1 = None
        add_45 = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_153);  convolution_12 = unsqueeze_153 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_155);  sub_12 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_157);  mul_36 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_46 = torch.ops.aten.add.Tensor(mul_37, unsqueeze_159);  mul_37 = unsqueeze_159 = None
        neg_12 = torch.ops.aten.neg.default(add_46)
        exp_12 = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_47 = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12 = torch.ops.aten.div.Tensor(add_46, add_47);  add_46 = add_47 = None
        convolution_13 = torch.ops.aten.convolution.default(div_12, arg82_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_12 = arg82_1 = None
        add_48 = torch.ops.aten.add.Tensor(arg84_1, 1e-05);  arg84_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_161);  convolution_13 = unsqueeze_161 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_163);  sub_13 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_165);  mul_38 = unsqueeze_165 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_49 = torch.ops.aten.add.Tensor(mul_39, unsqueeze_167);  mul_39 = unsqueeze_167 = None
        neg_13 = torch.ops.aten.neg.default(add_49)
        exp_13 = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_50 = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13 = torch.ops.aten.div.Tensor(add_49, add_50);  add_49 = add_50 = None
        mean_4 = torch.ops.aten.mean.dim(div_13, [-1, -2], True)
        view_24 = torch.ops.aten.view.default(mean_4, [1, 240]);  mean_4 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25 = torch.ops.aten.view.default(arg87_1, [10, 240]);  arg87_1 = None
        mul_40 = torch.ops.aten.mul.Tensor(unsqueeze_168, view_25);  unsqueeze_168 = view_25 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_40, [-1]);  mul_40 = None
        add_51 = torch.ops.aten.add.Tensor(sum_9, arg88_1);  sum_9 = arg88_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(add_51, 2);  add_51 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None
        neg_14 = torch.ops.aten.neg.default(unsqueeze_170)
        exp_14 = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_52 = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14 = torch.ops.aten.div.Tensor(unsqueeze_170, add_52);  unsqueeze_170 = add_52 = None
        squeeze_8 = torch.ops.aten.squeeze.dim(div_14, 3);  div_14 = None
        squeeze_9 = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None
        view_28 = torch.ops.aten.view.default(arg89_1, [240, 10]);  arg89_1 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(unsqueeze_177, 3);  unsqueeze_177 = None
        view_29 = torch.ops.aten.view.default(unsqueeze_178, [1, 10]);  unsqueeze_178 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        mul_41 = torch.ops.aten.mul.Tensor(unsqueeze_179, view_28);  unsqueeze_179 = view_28 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_41, [-1]);  mul_41 = None
        add_53 = torch.ops.aten.add.Tensor(sum_10, arg90_1);  sum_10 = arg90_1 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(add_53, 2);  add_53 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, 3);  unsqueeze_180 = None
        sigmoid_4 = torch.ops.aten.sigmoid.default(unsqueeze_181);  unsqueeze_181 = None
        mul_42 = torch.ops.aten.mul.Tensor(sigmoid_4, div_13);  sigmoid_4 = div_13 = None
        convolution_14 = torch.ops.aten.convolution.default(mul_42, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_42 = arg91_1 = None
        add_54 = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_183);  convolution_14 = unsqueeze_183 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_185);  sub_14 = unsqueeze_185 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_187);  mul_43 = unsqueeze_187 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        add_55 = torch.ops.aten.add.Tensor(mul_44, unsqueeze_189);  mul_44 = unsqueeze_189 = None
        add_56 = torch.ops.aten.add.Tensor(add_55, add_44);  add_55 = add_44 = None
        convolution_15 = torch.ops.aten.convolution.default(add_56, arg96_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_56 = arg96_1 = None
        add_57 = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_191);  convolution_15 = unsqueeze_191 = None
        mul_45 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_193);  sub_15 = unsqueeze_193 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_195);  mul_45 = unsqueeze_195 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        add_58 = torch.ops.aten.add.Tensor(mul_46, unsqueeze_197);  mul_46 = unsqueeze_197 = None
        neg_15 = torch.ops.aten.neg.default(add_58)
        exp_15 = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_59 = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15 = torch.ops.aten.div.Tensor(add_58, add_59);  add_58 = add_59 = None
        convolution_16 = torch.ops.aten.convolution.default(div_15, arg101_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  div_15 = arg101_1 = None
        add_60 = torch.ops.aten.add.Tensor(arg103_1, 1e-05);  arg103_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_199);  convolution_16 = unsqueeze_199 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_201);  sub_16 = unsqueeze_201 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_203);  mul_47 = unsqueeze_203 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        add_61 = torch.ops.aten.add.Tensor(mul_48, unsqueeze_205);  mul_48 = unsqueeze_205 = None
        neg_16 = torch.ops.aten.neg.default(add_61)
        exp_16 = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_62 = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16 = torch.ops.aten.div.Tensor(add_61, add_62);  add_61 = add_62 = None
        mean_5 = torch.ops.aten.mean.dim(div_16, [-1, -2], True)
        view_30 = torch.ops.aten.view.default(mean_5, [1, 240]);  mean_5 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31 = torch.ops.aten.view.default(arg106_1, [10, 240]);  arg106_1 = None
        mul_49 = torch.ops.aten.mul.Tensor(unsqueeze_206, view_31);  unsqueeze_206 = view_31 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_49, [-1]);  mul_49 = None
        add_63 = torch.ops.aten.add.Tensor(sum_11, arg107_1);  sum_11 = arg107_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(add_63, 2);  add_63 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(unsqueeze_207, 3);  unsqueeze_207 = None
        neg_17 = torch.ops.aten.neg.default(unsqueeze_208)
        exp_17 = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_64 = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17 = torch.ops.aten.div.Tensor(unsqueeze_208, add_64);  unsqueeze_208 = add_64 = None
        squeeze_10 = torch.ops.aten.squeeze.dim(div_17, 3);  div_17 = None
        squeeze_11 = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None
        view_34 = torch.ops.aten.view.default(arg108_1, [240, 10]);  arg108_1 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(unsqueeze_215, 3);  unsqueeze_215 = None
        view_35 = torch.ops.aten.view.default(unsqueeze_216, [1, 10]);  unsqueeze_216 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        mul_50 = torch.ops.aten.mul.Tensor(unsqueeze_217, view_34);  unsqueeze_217 = view_34 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_50, [-1]);  mul_50 = None
        add_65 = torch.ops.aten.add.Tensor(sum_12, arg109_1);  sum_12 = arg109_1 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(add_65, 2);  add_65 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, 3);  unsqueeze_218 = None
        sigmoid_5 = torch.ops.aten.sigmoid.default(unsqueeze_219);  unsqueeze_219 = None
        mul_51 = torch.ops.aten.mul.Tensor(sigmoid_5, div_16);  sigmoid_5 = div_16 = None
        convolution_17 = torch.ops.aten.convolution.default(mul_51, arg110_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_51 = arg110_1 = None
        add_66 = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_221);  convolution_17 = unsqueeze_221 = None
        mul_52 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_223);  sub_17 = unsqueeze_223 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_225);  mul_52 = unsqueeze_225 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        add_67 = torch.ops.aten.add.Tensor(mul_53, unsqueeze_227);  mul_53 = unsqueeze_227 = None
        convolution_18 = torch.ops.aten.convolution.default(add_67, arg115_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg115_1 = None
        add_68 = torch.ops.aten.add.Tensor(arg117_1, 1e-05);  arg117_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_229);  convolution_18 = unsqueeze_229 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_231);  sub_18 = unsqueeze_231 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_233);  mul_54 = unsqueeze_233 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        add_69 = torch.ops.aten.add.Tensor(mul_55, unsqueeze_235);  mul_55 = unsqueeze_235 = None
        neg_18 = torch.ops.aten.neg.default(add_69)
        exp_18 = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_70 = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18 = torch.ops.aten.div.Tensor(add_69, add_70);  add_69 = add_70 = None
        convolution_19 = torch.ops.aten.convolution.default(div_18, arg120_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_18 = arg120_1 = None
        add_71 = torch.ops.aten.add.Tensor(arg122_1, 1e-05);  arg122_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_237);  convolution_19 = unsqueeze_237 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_239);  sub_19 = unsqueeze_239 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(arg123_1, -1);  arg123_1 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_241);  mul_56 = unsqueeze_241 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_72 = torch.ops.aten.add.Tensor(mul_57, unsqueeze_243);  mul_57 = unsqueeze_243 = None
        neg_19 = torch.ops.aten.neg.default(add_72)
        exp_19 = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_73 = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19 = torch.ops.aten.div.Tensor(add_72, add_73);  add_72 = add_73 = None
        mean_6 = torch.ops.aten.mean.dim(div_19, [-1, -2], True)
        view_36 = torch.ops.aten.view.default(mean_6, [1, 480]);  mean_6 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37 = torch.ops.aten.view.default(arg125_1, [20, 480]);  arg125_1 = None
        mul_58 = torch.ops.aten.mul.Tensor(unsqueeze_244, view_37);  unsqueeze_244 = view_37 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_58, [-1]);  mul_58 = None
        add_74 = torch.ops.aten.add.Tensor(sum_13, arg126_1);  sum_13 = arg126_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(add_74, 2);  add_74 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None
        neg_20 = torch.ops.aten.neg.default(unsqueeze_246)
        exp_20 = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_75 = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20 = torch.ops.aten.div.Tensor(unsqueeze_246, add_75);  unsqueeze_246 = add_75 = None
        squeeze_12 = torch.ops.aten.squeeze.dim(div_20, 3);  div_20 = None
        squeeze_13 = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None
        view_40 = torch.ops.aten.view.default(arg127_1, [480, 20]);  arg127_1 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(unsqueeze_253, 3);  unsqueeze_253 = None
        view_41 = torch.ops.aten.view.default(unsqueeze_254, [1, 20]);  unsqueeze_254 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        mul_59 = torch.ops.aten.mul.Tensor(unsqueeze_255, view_40);  unsqueeze_255 = view_40 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_59, [-1]);  mul_59 = None
        add_76 = torch.ops.aten.add.Tensor(sum_14, arg128_1);  sum_14 = arg128_1 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, 3);  unsqueeze_256 = None
        sigmoid_6 = torch.ops.aten.sigmoid.default(unsqueeze_257);  unsqueeze_257 = None
        mul_60 = torch.ops.aten.mul.Tensor(sigmoid_6, div_19);  sigmoid_6 = div_19 = None
        convolution_20 = torch.ops.aten.convolution.default(mul_60, arg129_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_60 = arg129_1 = None
        add_77 = torch.ops.aten.add.Tensor(arg131_1, 1e-05);  arg131_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_259);  convolution_20 = unsqueeze_259 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_261);  sub_20 = unsqueeze_261 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_263);  mul_61 = unsqueeze_263 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        add_78 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_265);  mul_62 = unsqueeze_265 = None
        add_79 = torch.ops.aten.add.Tensor(add_78, add_67);  add_78 = add_67 = None
        convolution_21 = torch.ops.aten.convolution.default(add_79, arg134_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg134_1 = None
        add_80 = torch.ops.aten.add.Tensor(arg136_1, 1e-05);  arg136_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_267);  convolution_21 = unsqueeze_267 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_269);  sub_21 = unsqueeze_269 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_271);  mul_63 = unsqueeze_271 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        add_81 = torch.ops.aten.add.Tensor(mul_64, unsqueeze_273);  mul_64 = unsqueeze_273 = None
        neg_21 = torch.ops.aten.neg.default(add_81)
        exp_21 = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_82 = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21 = torch.ops.aten.div.Tensor(add_81, add_82);  add_81 = add_82 = None
        convolution_22 = torch.ops.aten.convolution.default(div_21, arg139_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_21 = arg139_1 = None
        add_83 = torch.ops.aten.add.Tensor(arg141_1, 1e-05);  arg141_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_275);  convolution_22 = unsqueeze_275 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_277);  sub_22 = unsqueeze_277 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_279);  mul_65 = unsqueeze_279 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        add_84 = torch.ops.aten.add.Tensor(mul_66, unsqueeze_281);  mul_66 = unsqueeze_281 = None
        neg_22 = torch.ops.aten.neg.default(add_84)
        exp_22 = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_85 = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22 = torch.ops.aten.div.Tensor(add_84, add_85);  add_84 = add_85 = None
        mean_7 = torch.ops.aten.mean.dim(div_22, [-1, -2], True)
        view_42 = torch.ops.aten.view.default(mean_7, [1, 480]);  mean_7 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43 = torch.ops.aten.view.default(arg144_1, [20, 480]);  arg144_1 = None
        mul_67 = torch.ops.aten.mul.Tensor(unsqueeze_282, view_43);  unsqueeze_282 = view_43 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_67, [-1]);  mul_67 = None
        add_86 = torch.ops.aten.add.Tensor(sum_15, arg145_1);  sum_15 = arg145_1 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(add_86, 2);  add_86 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None
        neg_23 = torch.ops.aten.neg.default(unsqueeze_284)
        exp_23 = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_87 = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23 = torch.ops.aten.div.Tensor(unsqueeze_284, add_87);  unsqueeze_284 = add_87 = None
        squeeze_14 = torch.ops.aten.squeeze.dim(div_23, 3);  div_23 = None
        squeeze_15 = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None
        view_46 = torch.ops.aten.view.default(arg146_1, [480, 20]);  arg146_1 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(unsqueeze_291, 3);  unsqueeze_291 = None
        view_47 = torch.ops.aten.view.default(unsqueeze_292, [1, 20]);  unsqueeze_292 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(view_47, 1);  view_47 = None
        mul_68 = torch.ops.aten.mul.Tensor(unsqueeze_293, view_46);  unsqueeze_293 = view_46 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_68, [-1]);  mul_68 = None
        add_88 = torch.ops.aten.add.Tensor(sum_16, arg147_1);  sum_16 = arg147_1 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(add_88, 2);  add_88 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(unsqueeze_294, 3);  unsqueeze_294 = None
        sigmoid_7 = torch.ops.aten.sigmoid.default(unsqueeze_295);  unsqueeze_295 = None
        mul_69 = torch.ops.aten.mul.Tensor(sigmoid_7, div_22);  sigmoid_7 = div_22 = None
        convolution_23 = torch.ops.aten.convolution.default(mul_69, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_69 = arg148_1 = None
        add_89 = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_297);  convolution_23 = unsqueeze_297 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_299);  sub_23 = unsqueeze_299 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_301);  mul_70 = unsqueeze_301 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_90 = torch.ops.aten.add.Tensor(mul_71, unsqueeze_303);  mul_71 = unsqueeze_303 = None
        add_91 = torch.ops.aten.add.Tensor(add_90, add_79);  add_90 = add_79 = None
        convolution_24 = torch.ops.aten.convolution.default(add_91, arg153_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_91 = arg153_1 = None
        add_92 = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_305);  convolution_24 = unsqueeze_305 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_307);  sub_24 = unsqueeze_307 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_309);  mul_72 = unsqueeze_309 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_93 = torch.ops.aten.add.Tensor(mul_73, unsqueeze_311);  mul_73 = unsqueeze_311 = None
        neg_24 = torch.ops.aten.neg.default(add_93)
        exp_24 = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_94 = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24 = torch.ops.aten.div.Tensor(add_93, add_94);  add_93 = add_94 = None
        convolution_25 = torch.ops.aten.convolution.default(div_24, arg158_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 480);  div_24 = arg158_1 = None
        add_95 = torch.ops.aten.add.Tensor(arg160_1, 1e-05);  arg160_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_313);  convolution_25 = unsqueeze_313 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_315);  sub_25 = unsqueeze_315 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_317);  mul_74 = unsqueeze_317 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_96 = torch.ops.aten.add.Tensor(mul_75, unsqueeze_319);  mul_75 = unsqueeze_319 = None
        neg_25 = torch.ops.aten.neg.default(add_96)
        exp_25 = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_97 = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25 = torch.ops.aten.div.Tensor(add_96, add_97);  add_96 = add_97 = None
        mean_8 = torch.ops.aten.mean.dim(div_25, [-1, -2], True)
        view_48 = torch.ops.aten.view.default(mean_8, [1, 480]);  mean_8 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(view_48, 1);  view_48 = None
        view_49 = torch.ops.aten.view.default(arg163_1, [20, 480]);  arg163_1 = None
        mul_76 = torch.ops.aten.mul.Tensor(unsqueeze_320, view_49);  unsqueeze_320 = view_49 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(mul_76, [-1]);  mul_76 = None
        add_98 = torch.ops.aten.add.Tensor(sum_17, arg164_1);  sum_17 = arg164_1 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(add_98, 2);  add_98 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(unsqueeze_321, 3);  unsqueeze_321 = None
        neg_26 = torch.ops.aten.neg.default(unsqueeze_322)
        exp_26 = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_99 = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26 = torch.ops.aten.div.Tensor(unsqueeze_322, add_99);  unsqueeze_322 = add_99 = None
        squeeze_16 = torch.ops.aten.squeeze.dim(div_26, 3);  div_26 = None
        squeeze_17 = torch.ops.aten.squeeze.dim(squeeze_16, 2);  squeeze_16 = None
        view_52 = torch.ops.aten.view.default(arg165_1, [480, 20]);  arg165_1 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(squeeze_17, 2);  squeeze_17 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(unsqueeze_329, 3);  unsqueeze_329 = None
        view_53 = torch.ops.aten.view.default(unsqueeze_330, [1, 20]);  unsqueeze_330 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(view_53, 1);  view_53 = None
        mul_77 = torch.ops.aten.mul.Tensor(unsqueeze_331, view_52);  unsqueeze_331 = view_52 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(mul_77, [-1]);  mul_77 = None
        add_100 = torch.ops.aten.add.Tensor(sum_18, arg166_1);  sum_18 = arg166_1 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(add_100, 2);  add_100 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, 3);  unsqueeze_332 = None
        sigmoid_8 = torch.ops.aten.sigmoid.default(unsqueeze_333);  unsqueeze_333 = None
        mul_78 = torch.ops.aten.mul.Tensor(sigmoid_8, div_25);  sigmoid_8 = div_25 = None
        convolution_26 = torch.ops.aten.convolution.default(mul_78, arg167_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_78 = arg167_1 = None
        add_101 = torch.ops.aten.add.Tensor(arg169_1, 1e-05);  arg169_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_335);  convolution_26 = unsqueeze_335 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_337);  sub_26 = unsqueeze_337 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_339);  mul_79 = unsqueeze_339 = None
        unsqueeze_340 = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_341 = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        add_102 = torch.ops.aten.add.Tensor(mul_80, unsqueeze_341);  mul_80 = unsqueeze_341 = None
        convolution_27 = torch.ops.aten.convolution.default(add_102, arg172_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg172_1 = None
        add_103 = torch.ops.aten.add.Tensor(arg174_1, 1e-05);  arg174_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_342 = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_343);  convolution_27 = unsqueeze_343 = None
        mul_81 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_345);  sub_27 = unsqueeze_345 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_347);  mul_81 = unsqueeze_347 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        add_104 = torch.ops.aten.add.Tensor(mul_82, unsqueeze_349);  mul_82 = unsqueeze_349 = None
        neg_27 = torch.ops.aten.neg.default(add_104)
        exp_27 = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_105 = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27 = torch.ops.aten.div.Tensor(add_104, add_105);  add_104 = add_105 = None
        convolution_28 = torch.ops.aten.convolution.default(div_27, arg177_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_27 = arg177_1 = None
        add_106 = torch.ops.aten.add.Tensor(arg179_1, 1e-05);  arg179_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_351);  convolution_28 = unsqueeze_351 = None
        mul_83 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_353);  sub_28 = unsqueeze_353 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_83, unsqueeze_355);  mul_83 = unsqueeze_355 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        add_107 = torch.ops.aten.add.Tensor(mul_84, unsqueeze_357);  mul_84 = unsqueeze_357 = None
        neg_28 = torch.ops.aten.neg.default(add_107)
        exp_28 = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_108 = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28 = torch.ops.aten.div.Tensor(add_107, add_108);  add_107 = add_108 = None
        mean_9 = torch.ops.aten.mean.dim(div_28, [-1, -2], True)
        view_54 = torch.ops.aten.view.default(mean_9, [1, 672]);  mean_9 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(view_54, 1);  view_54 = None
        view_55 = torch.ops.aten.view.default(arg182_1, [28, 672]);  arg182_1 = None
        mul_85 = torch.ops.aten.mul.Tensor(unsqueeze_358, view_55);  unsqueeze_358 = view_55 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(mul_85, [-1]);  mul_85 = None
        add_109 = torch.ops.aten.add.Tensor(sum_19, arg183_1);  sum_19 = arg183_1 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(add_109, 2);  add_109 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(unsqueeze_359, 3);  unsqueeze_359 = None
        neg_29 = torch.ops.aten.neg.default(unsqueeze_360)
        exp_29 = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_110 = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29 = torch.ops.aten.div.Tensor(unsqueeze_360, add_110);  unsqueeze_360 = add_110 = None
        squeeze_18 = torch.ops.aten.squeeze.dim(div_29, 3);  div_29 = None
        squeeze_19 = torch.ops.aten.squeeze.dim(squeeze_18, 2);  squeeze_18 = None
        view_58 = torch.ops.aten.view.default(arg184_1, [672, 28]);  arg184_1 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(squeeze_19, 2);  squeeze_19 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(unsqueeze_367, 3);  unsqueeze_367 = None
        view_59 = torch.ops.aten.view.default(unsqueeze_368, [1, 28]);  unsqueeze_368 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(view_59, 1);  view_59 = None
        mul_86 = torch.ops.aten.mul.Tensor(unsqueeze_369, view_58);  unsqueeze_369 = view_58 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_86, [-1]);  mul_86 = None
        add_111 = torch.ops.aten.add.Tensor(sum_20, arg185_1);  sum_20 = arg185_1 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(add_111, 2);  add_111 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, 3);  unsqueeze_370 = None
        sigmoid_9 = torch.ops.aten.sigmoid.default(unsqueeze_371);  unsqueeze_371 = None
        mul_87 = torch.ops.aten.mul.Tensor(sigmoid_9, div_28);  sigmoid_9 = div_28 = None
        convolution_29 = torch.ops.aten.convolution.default(mul_87, arg186_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_87 = arg186_1 = None
        add_112 = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_373);  convolution_29 = unsqueeze_373 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_375);  sub_29 = unsqueeze_375 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_377 = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_377);  mul_88 = unsqueeze_377 = None
        unsqueeze_378 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        add_113 = torch.ops.aten.add.Tensor(mul_89, unsqueeze_379);  mul_89 = unsqueeze_379 = None
        add_114 = torch.ops.aten.add.Tensor(add_113, add_102);  add_113 = add_102 = None
        convolution_30 = torch.ops.aten.convolution.default(add_114, arg191_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg191_1 = None
        add_115 = torch.ops.aten.add.Tensor(arg193_1, 1e-05);  arg193_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_381);  convolution_30 = unsqueeze_381 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_383);  sub_30 = unsqueeze_383 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_385);  mul_90 = unsqueeze_385 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        add_116 = torch.ops.aten.add.Tensor(mul_91, unsqueeze_387);  mul_91 = unsqueeze_387 = None
        neg_30 = torch.ops.aten.neg.default(add_116)
        exp_30 = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_117 = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30 = torch.ops.aten.div.Tensor(add_116, add_117);  add_116 = add_117 = None
        convolution_31 = torch.ops.aten.convolution.default(div_30, arg196_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_30 = arg196_1 = None
        add_118 = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_389);  convolution_31 = unsqueeze_389 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_391);  sub_31 = unsqueeze_391 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_393);  mul_92 = unsqueeze_393 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_119 = torch.ops.aten.add.Tensor(mul_93, unsqueeze_395);  mul_93 = unsqueeze_395 = None
        neg_31 = torch.ops.aten.neg.default(add_119)
        exp_31 = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_120 = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31 = torch.ops.aten.div.Tensor(add_119, add_120);  add_119 = add_120 = None
        mean_10 = torch.ops.aten.mean.dim(div_31, [-1, -2], True)
        view_60 = torch.ops.aten.view.default(mean_10, [1, 672]);  mean_10 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(view_60, 1);  view_60 = None
        view_61 = torch.ops.aten.view.default(arg201_1, [28, 672]);  arg201_1 = None
        mul_94 = torch.ops.aten.mul.Tensor(unsqueeze_396, view_61);  unsqueeze_396 = view_61 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(mul_94, [-1]);  mul_94 = None
        add_121 = torch.ops.aten.add.Tensor(sum_21, arg202_1);  sum_21 = arg202_1 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(add_121, 2);  add_121 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(unsqueeze_397, 3);  unsqueeze_397 = None
        neg_32 = torch.ops.aten.neg.default(unsqueeze_398)
        exp_32 = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_122 = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32 = torch.ops.aten.div.Tensor(unsqueeze_398, add_122);  unsqueeze_398 = add_122 = None
        squeeze_20 = torch.ops.aten.squeeze.dim(div_32, 3);  div_32 = None
        squeeze_21 = torch.ops.aten.squeeze.dim(squeeze_20, 2);  squeeze_20 = None
        view_64 = torch.ops.aten.view.default(arg203_1, [672, 28]);  arg203_1 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(squeeze_21, 2);  squeeze_21 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(unsqueeze_405, 3);  unsqueeze_405 = None
        view_65 = torch.ops.aten.view.default(unsqueeze_406, [1, 28]);  unsqueeze_406 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(view_65, 1);  view_65 = None
        mul_95 = torch.ops.aten.mul.Tensor(unsqueeze_407, view_64);  unsqueeze_407 = view_64 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_95, [-1]);  mul_95 = None
        add_123 = torch.ops.aten.add.Tensor(sum_22, arg204_1);  sum_22 = arg204_1 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(add_123, 2);  add_123 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(unsqueeze_408, 3);  unsqueeze_408 = None
        sigmoid_10 = torch.ops.aten.sigmoid.default(unsqueeze_409);  unsqueeze_409 = None
        mul_96 = torch.ops.aten.mul.Tensor(sigmoid_10, div_31);  sigmoid_10 = div_31 = None
        convolution_32 = torch.ops.aten.convolution.default(mul_96, arg205_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_96 = arg205_1 = None
        add_124 = torch.ops.aten.add.Tensor(arg207_1, 1e-05);  arg207_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_411);  convolution_32 = unsqueeze_411 = None
        mul_97 = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_413);  sub_32 = unsqueeze_413 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_415);  mul_97 = unsqueeze_415 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        add_125 = torch.ops.aten.add.Tensor(mul_98, unsqueeze_417);  mul_98 = unsqueeze_417 = None
        add_126 = torch.ops.aten.add.Tensor(add_125, add_114);  add_125 = add_114 = None
        convolution_33 = torch.ops.aten.convolution.default(add_126, arg210_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_126 = arg210_1 = None
        add_127 = torch.ops.aten.add.Tensor(arg212_1, 1e-05);  arg212_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(arg211_1, -1);  arg211_1 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_419);  convolution_33 = unsqueeze_419 = None
        mul_99 = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_421);  sub_33 = unsqueeze_421 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        mul_100 = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_423);  mul_99 = unsqueeze_423 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        add_128 = torch.ops.aten.add.Tensor(mul_100, unsqueeze_425);  mul_100 = unsqueeze_425 = None
        neg_33 = torch.ops.aten.neg.default(add_128)
        exp_33 = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_129 = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33 = torch.ops.aten.div.Tensor(add_128, add_129);  add_128 = add_129 = None
        convolution_34 = torch.ops.aten.convolution.default(div_33, arg215_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  div_33 = arg215_1 = None
        add_130 = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_130);  add_130 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_427);  convolution_34 = unsqueeze_427 = None
        mul_101 = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_429);  sub_34 = unsqueeze_429 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        mul_102 = torch.ops.aten.mul.Tensor(mul_101, unsqueeze_431);  mul_101 = unsqueeze_431 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        add_131 = torch.ops.aten.add.Tensor(mul_102, unsqueeze_433);  mul_102 = unsqueeze_433 = None
        neg_34 = torch.ops.aten.neg.default(add_131)
        exp_34 = torch.ops.aten.exp.default(neg_34);  neg_34 = None
        add_132 = torch.ops.aten.add.Tensor(exp_34, 1);  exp_34 = None
        div_34 = torch.ops.aten.div.Tensor(add_131, add_132);  add_131 = add_132 = None
        mean_11 = torch.ops.aten.mean.dim(div_34, [-1, -2], True)
        view_66 = torch.ops.aten.view.default(mean_11, [1, 672]);  mean_11 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(view_66, 1);  view_66 = None
        view_67 = torch.ops.aten.view.default(arg220_1, [28, 672]);  arg220_1 = None
        mul_103 = torch.ops.aten.mul.Tensor(unsqueeze_434, view_67);  unsqueeze_434 = view_67 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(mul_103, [-1]);  mul_103 = None
        add_133 = torch.ops.aten.add.Tensor(sum_23, arg221_1);  sum_23 = arg221_1 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(add_133, 2);  add_133 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(unsqueeze_435, 3);  unsqueeze_435 = None
        neg_35 = torch.ops.aten.neg.default(unsqueeze_436)
        exp_35 = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_134 = torch.ops.aten.add.Tensor(exp_35, 1);  exp_35 = None
        div_35 = torch.ops.aten.div.Tensor(unsqueeze_436, add_134);  unsqueeze_436 = add_134 = None
        squeeze_22 = torch.ops.aten.squeeze.dim(div_35, 3);  div_35 = None
        squeeze_23 = torch.ops.aten.squeeze.dim(squeeze_22, 2);  squeeze_22 = None
        view_70 = torch.ops.aten.view.default(arg222_1, [672, 28]);  arg222_1 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(squeeze_23, 2);  squeeze_23 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(unsqueeze_443, 3);  unsqueeze_443 = None
        view_71 = torch.ops.aten.view.default(unsqueeze_444, [1, 28]);  unsqueeze_444 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(view_71, 1);  view_71 = None
        mul_104 = torch.ops.aten.mul.Tensor(unsqueeze_445, view_70);  unsqueeze_445 = view_70 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(mul_104, [-1]);  mul_104 = None
        add_135 = torch.ops.aten.add.Tensor(sum_24, arg223_1);  sum_24 = arg223_1 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(add_135, 2);  add_135 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, 3);  unsqueeze_446 = None
        sigmoid_11 = torch.ops.aten.sigmoid.default(unsqueeze_447);  unsqueeze_447 = None
        mul_105 = torch.ops.aten.mul.Tensor(sigmoid_11, div_34);  sigmoid_11 = div_34 = None
        convolution_35 = torch.ops.aten.convolution.default(mul_105, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_105 = arg224_1 = None
        add_136 = torch.ops.aten.add.Tensor(arg226_1, 1e-05);  arg226_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        sub_35 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_449);  convolution_35 = unsqueeze_449 = None
        mul_106 = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_451);  sub_35 = unsqueeze_451 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_107 = torch.ops.aten.mul.Tensor(mul_106, unsqueeze_453);  mul_106 = unsqueeze_453 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_137 = torch.ops.aten.add.Tensor(mul_107, unsqueeze_455);  mul_107 = unsqueeze_455 = None
        convolution_36 = torch.ops.aten.convolution.default(add_137, arg229_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg229_1 = None
        add_138 = torch.ops.aten.add.Tensor(arg231_1, 1e-05);  arg231_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_138);  add_138 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_457);  convolution_36 = unsqueeze_457 = None
        mul_108 = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_459);  sub_36 = unsqueeze_459 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_461);  mul_108 = unsqueeze_461 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_139 = torch.ops.aten.add.Tensor(mul_109, unsqueeze_463);  mul_109 = unsqueeze_463 = None
        neg_36 = torch.ops.aten.neg.default(add_139)
        exp_36 = torch.ops.aten.exp.default(neg_36);  neg_36 = None
        add_140 = torch.ops.aten.add.Tensor(exp_36, 1);  exp_36 = None
        div_36 = torch.ops.aten.div.Tensor(add_139, add_140);  add_139 = add_140 = None
        convolution_37 = torch.ops.aten.convolution.default(div_36, arg234_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_36 = arg234_1 = None
        add_141 = torch.ops.aten.add.Tensor(arg236_1, 1e-05);  arg236_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_141);  add_141 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_465);  convolution_37 = unsqueeze_465 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_467);  sub_37 = unsqueeze_467 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_469);  mul_110 = unsqueeze_469 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_142 = torch.ops.aten.add.Tensor(mul_111, unsqueeze_471);  mul_111 = unsqueeze_471 = None
        neg_37 = torch.ops.aten.neg.default(add_142)
        exp_37 = torch.ops.aten.exp.default(neg_37);  neg_37 = None
        add_143 = torch.ops.aten.add.Tensor(exp_37, 1);  exp_37 = None
        div_37 = torch.ops.aten.div.Tensor(add_142, add_143);  add_142 = add_143 = None
        mean_12 = torch.ops.aten.mean.dim(div_37, [-1, -2], True)
        view_72 = torch.ops.aten.view.default(mean_12, [1, 1152]);  mean_12 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(view_72, 1);  view_72 = None
        view_73 = torch.ops.aten.view.default(arg239_1, [48, 1152]);  arg239_1 = None
        mul_112 = torch.ops.aten.mul.Tensor(unsqueeze_472, view_73);  unsqueeze_472 = view_73 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(mul_112, [-1]);  mul_112 = None
        add_144 = torch.ops.aten.add.Tensor(sum_25, arg240_1);  sum_25 = arg240_1 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(add_144, 2);  add_144 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(unsqueeze_473, 3);  unsqueeze_473 = None
        neg_38 = torch.ops.aten.neg.default(unsqueeze_474)
        exp_38 = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_145 = torch.ops.aten.add.Tensor(exp_38, 1);  exp_38 = None
        div_38 = torch.ops.aten.div.Tensor(unsqueeze_474, add_145);  unsqueeze_474 = add_145 = None
        squeeze_24 = torch.ops.aten.squeeze.dim(div_38, 3);  div_38 = None
        squeeze_25 = torch.ops.aten.squeeze.dim(squeeze_24, 2);  squeeze_24 = None
        view_76 = torch.ops.aten.view.default(arg241_1, [1152, 48]);  arg241_1 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(squeeze_25, 2);  squeeze_25 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(unsqueeze_481, 3);  unsqueeze_481 = None
        view_77 = torch.ops.aten.view.default(unsqueeze_482, [1, 48]);  unsqueeze_482 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(view_77, 1);  view_77 = None
        mul_113 = torch.ops.aten.mul.Tensor(unsqueeze_483, view_76);  unsqueeze_483 = view_76 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_113, [-1]);  mul_113 = None
        add_146 = torch.ops.aten.add.Tensor(sum_26, arg242_1);  sum_26 = arg242_1 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(add_146, 2);  add_146 = None
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(unsqueeze_484, 3);  unsqueeze_484 = None
        sigmoid_12 = torch.ops.aten.sigmoid.default(unsqueeze_485);  unsqueeze_485 = None
        mul_114 = torch.ops.aten.mul.Tensor(sigmoid_12, div_37);  sigmoid_12 = div_37 = None
        convolution_38 = torch.ops.aten.convolution.default(mul_114, arg243_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_114 = arg243_1 = None
        add_147 = torch.ops.aten.add.Tensor(arg245_1, 1e-05);  arg245_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        unsqueeze_486 = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_487);  convolution_38 = unsqueeze_487 = None
        mul_115 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_489);  sub_38 = unsqueeze_489 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(arg246_1, -1);  arg246_1 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_491);  mul_115 = unsqueeze_491 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        add_148 = torch.ops.aten.add.Tensor(mul_116, unsqueeze_493);  mul_116 = unsqueeze_493 = None
        add_149 = torch.ops.aten.add.Tensor(add_148, add_137);  add_148 = add_137 = None
        convolution_39 = torch.ops.aten.convolution.default(add_149, arg248_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg248_1 = None
        add_150 = torch.ops.aten.add.Tensor(arg250_1, 1e-05);  arg250_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_495);  convolution_39 = unsqueeze_495 = None
        mul_117 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_497);  sub_39 = unsqueeze_497 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(arg251_1, -1);  arg251_1 = None
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        mul_118 = torch.ops.aten.mul.Tensor(mul_117, unsqueeze_499);  mul_117 = unsqueeze_499 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        add_151 = torch.ops.aten.add.Tensor(mul_118, unsqueeze_501);  mul_118 = unsqueeze_501 = None
        neg_39 = torch.ops.aten.neg.default(add_151)
        exp_39 = torch.ops.aten.exp.default(neg_39);  neg_39 = None
        add_152 = torch.ops.aten.add.Tensor(exp_39, 1);  exp_39 = None
        div_39 = torch.ops.aten.div.Tensor(add_151, add_152);  add_151 = add_152 = None
        convolution_40 = torch.ops.aten.convolution.default(div_39, arg253_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_39 = arg253_1 = None
        add_153 = torch.ops.aten.add.Tensor(arg255_1, 1e-05);  arg255_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_505 = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_503);  convolution_40 = unsqueeze_503 = None
        mul_119 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_505);  sub_40 = unsqueeze_505 = None
        unsqueeze_506 = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_507 = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        mul_120 = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_507);  mul_119 = unsqueeze_507 = None
        unsqueeze_508 = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_509 = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        add_154 = torch.ops.aten.add.Tensor(mul_120, unsqueeze_509);  mul_120 = unsqueeze_509 = None
        neg_40 = torch.ops.aten.neg.default(add_154)
        exp_40 = torch.ops.aten.exp.default(neg_40);  neg_40 = None
        add_155 = torch.ops.aten.add.Tensor(exp_40, 1);  exp_40 = None
        div_40 = torch.ops.aten.div.Tensor(add_154, add_155);  add_154 = add_155 = None
        mean_13 = torch.ops.aten.mean.dim(div_40, [-1, -2], True)
        view_78 = torch.ops.aten.view.default(mean_13, [1, 1152]);  mean_13 = None
        unsqueeze_510 = torch.ops.aten.unsqueeze.default(view_78, 1);  view_78 = None
        view_79 = torch.ops.aten.view.default(arg258_1, [48, 1152]);  arg258_1 = None
        mul_121 = torch.ops.aten.mul.Tensor(unsqueeze_510, view_79);  unsqueeze_510 = view_79 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(mul_121, [-1]);  mul_121 = None
        add_156 = torch.ops.aten.add.Tensor(sum_27, arg259_1);  sum_27 = arg259_1 = None
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(add_156, 2);  add_156 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(unsqueeze_511, 3);  unsqueeze_511 = None
        neg_41 = torch.ops.aten.neg.default(unsqueeze_512)
        exp_41 = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_157 = torch.ops.aten.add.Tensor(exp_41, 1);  exp_41 = None
        div_41 = torch.ops.aten.div.Tensor(unsqueeze_512, add_157);  unsqueeze_512 = add_157 = None
        squeeze_26 = torch.ops.aten.squeeze.dim(div_41, 3);  div_41 = None
        squeeze_27 = torch.ops.aten.squeeze.dim(squeeze_26, 2);  squeeze_26 = None
        view_82 = torch.ops.aten.view.default(arg260_1, [1152, 48]);  arg260_1 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(squeeze_27, 2);  squeeze_27 = None
        unsqueeze_520 = torch.ops.aten.unsqueeze.default(unsqueeze_519, 3);  unsqueeze_519 = None
        view_83 = torch.ops.aten.view.default(unsqueeze_520, [1, 48]);  unsqueeze_520 = None
        unsqueeze_521 = torch.ops.aten.unsqueeze.default(view_83, 1);  view_83 = None
        mul_122 = torch.ops.aten.mul.Tensor(unsqueeze_521, view_82);  unsqueeze_521 = view_82 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(mul_122, [-1]);  mul_122 = None
        add_158 = torch.ops.aten.add.Tensor(sum_28, arg261_1);  sum_28 = arg261_1 = None
        unsqueeze_522 = torch.ops.aten.unsqueeze.default(add_158, 2);  add_158 = None
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(unsqueeze_522, 3);  unsqueeze_522 = None
        sigmoid_13 = torch.ops.aten.sigmoid.default(unsqueeze_523);  unsqueeze_523 = None
        mul_123 = torch.ops.aten.mul.Tensor(sigmoid_13, div_40);  sigmoid_13 = div_40 = None
        convolution_41 = torch.ops.aten.convolution.default(mul_123, arg262_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_123 = arg262_1 = None
        add_159 = torch.ops.aten.add.Tensor(arg264_1, 1e-05);  arg264_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        unsqueeze_524 = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_525 = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        unsqueeze_526 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_527 = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_525);  convolution_41 = unsqueeze_525 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_527);  sub_41 = unsqueeze_527 = None
        unsqueeze_528 = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_529 = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_529);  mul_124 = unsqueeze_529 = None
        unsqueeze_530 = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_531 = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        add_160 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_531);  mul_125 = unsqueeze_531 = None
        add_161 = torch.ops.aten.add.Tensor(add_160, add_149);  add_160 = add_149 = None
        convolution_42 = torch.ops.aten.convolution.default(add_161, arg267_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg267_1 = None
        add_162 = torch.ops.aten.add.Tensor(arg269_1, 1e-05);  arg269_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_162);  add_162 = None
        unsqueeze_532 = torch.ops.aten.unsqueeze.default(arg268_1, -1);  arg268_1 = None
        unsqueeze_533 = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        unsqueeze_534 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_535 = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_533);  convolution_42 = unsqueeze_533 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_535);  sub_42 = unsqueeze_535 = None
        unsqueeze_536 = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_537 = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_537);  mul_126 = unsqueeze_537 = None
        unsqueeze_538 = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_539 = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        add_163 = torch.ops.aten.add.Tensor(mul_127, unsqueeze_539);  mul_127 = unsqueeze_539 = None
        neg_42 = torch.ops.aten.neg.default(add_163)
        exp_42 = torch.ops.aten.exp.default(neg_42);  neg_42 = None
        add_164 = torch.ops.aten.add.Tensor(exp_42, 1);  exp_42 = None
        div_42 = torch.ops.aten.div.Tensor(add_163, add_164);  add_163 = add_164 = None
        convolution_43 = torch.ops.aten.convolution.default(div_42, arg272_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_42 = arg272_1 = None
        add_165 = torch.ops.aten.add.Tensor(arg274_1, 1e-05);  arg274_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_165);  add_165 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(arg273_1, -1);  arg273_1 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_543 = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_541);  convolution_43 = unsqueeze_541 = None
        mul_128 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_543);  sub_43 = unsqueeze_543 = None
        unsqueeze_544 = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_545 = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        mul_129 = torch.ops.aten.mul.Tensor(mul_128, unsqueeze_545);  mul_128 = unsqueeze_545 = None
        unsqueeze_546 = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_547 = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        add_166 = torch.ops.aten.add.Tensor(mul_129, unsqueeze_547);  mul_129 = unsqueeze_547 = None
        neg_43 = torch.ops.aten.neg.default(add_166)
        exp_43 = torch.ops.aten.exp.default(neg_43);  neg_43 = None
        add_167 = torch.ops.aten.add.Tensor(exp_43, 1);  exp_43 = None
        div_43 = torch.ops.aten.div.Tensor(add_166, add_167);  add_166 = add_167 = None
        mean_14 = torch.ops.aten.mean.dim(div_43, [-1, -2], True)
        view_84 = torch.ops.aten.view.default(mean_14, [1, 1152]);  mean_14 = None
        unsqueeze_548 = torch.ops.aten.unsqueeze.default(view_84, 1);  view_84 = None
        view_85 = torch.ops.aten.view.default(arg277_1, [48, 1152]);  arg277_1 = None
        mul_130 = torch.ops.aten.mul.Tensor(unsqueeze_548, view_85);  unsqueeze_548 = view_85 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_130, [-1]);  mul_130 = None
        add_168 = torch.ops.aten.add.Tensor(sum_29, arg278_1);  sum_29 = arg278_1 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(add_168, 2);  add_168 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(unsqueeze_549, 3);  unsqueeze_549 = None
        neg_44 = torch.ops.aten.neg.default(unsqueeze_550)
        exp_44 = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_169 = torch.ops.aten.add.Tensor(exp_44, 1);  exp_44 = None
        div_44 = torch.ops.aten.div.Tensor(unsqueeze_550, add_169);  unsqueeze_550 = add_169 = None
        squeeze_28 = torch.ops.aten.squeeze.dim(div_44, 3);  div_44 = None
        squeeze_29 = torch.ops.aten.squeeze.dim(squeeze_28, 2);  squeeze_28 = None
        view_88 = torch.ops.aten.view.default(arg279_1, [1152, 48]);  arg279_1 = None
        unsqueeze_557 = torch.ops.aten.unsqueeze.default(squeeze_29, 2);  squeeze_29 = None
        unsqueeze_558 = torch.ops.aten.unsqueeze.default(unsqueeze_557, 3);  unsqueeze_557 = None
        view_89 = torch.ops.aten.view.default(unsqueeze_558, [1, 48]);  unsqueeze_558 = None
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(view_89, 1);  view_89 = None
        mul_131 = torch.ops.aten.mul.Tensor(unsqueeze_559, view_88);  unsqueeze_559 = view_88 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(mul_131, [-1]);  mul_131 = None
        add_170 = torch.ops.aten.add.Tensor(sum_30, arg280_1);  sum_30 = arg280_1 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(add_170, 2);  add_170 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, 3);  unsqueeze_560 = None
        sigmoid_14 = torch.ops.aten.sigmoid.default(unsqueeze_561);  unsqueeze_561 = None
        mul_132 = torch.ops.aten.mul.Tensor(sigmoid_14, div_43);  sigmoid_14 = div_43 = None
        convolution_44 = torch.ops.aten.convolution.default(mul_132, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_132 = arg281_1 = None
        add_171 = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        unsqueeze_562 = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_563 = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        unsqueeze_564 = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_565 = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_563);  convolution_44 = unsqueeze_563 = None
        mul_133 = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_565);  sub_44 = unsqueeze_565 = None
        unsqueeze_566 = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_567 = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        mul_134 = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_567);  mul_133 = unsqueeze_567 = None
        unsqueeze_568 = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_569 = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        add_172 = torch.ops.aten.add.Tensor(mul_134, unsqueeze_569);  mul_134 = unsqueeze_569 = None
        add_173 = torch.ops.aten.add.Tensor(add_172, add_161);  add_172 = add_161 = None
        convolution_45 = torch.ops.aten.convolution.default(add_173, arg286_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_173 = arg286_1 = None
        add_174 = torch.ops.aten.add.Tensor(arg288_1, 1e-05);  arg288_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_174);  add_174 = None
        unsqueeze_570 = torch.ops.aten.unsqueeze.default(arg287_1, -1);  arg287_1 = None
        unsqueeze_571 = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        unsqueeze_572 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_573 = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_571);  convolution_45 = unsqueeze_571 = None
        mul_135 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_573);  sub_45 = unsqueeze_573 = None
        unsqueeze_574 = torch.ops.aten.unsqueeze.default(arg289_1, -1);  arg289_1 = None
        unsqueeze_575 = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        mul_136 = torch.ops.aten.mul.Tensor(mul_135, unsqueeze_575);  mul_135 = unsqueeze_575 = None
        unsqueeze_576 = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_577 = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        add_175 = torch.ops.aten.add.Tensor(mul_136, unsqueeze_577);  mul_136 = unsqueeze_577 = None
        neg_45 = torch.ops.aten.neg.default(add_175)
        exp_45 = torch.ops.aten.exp.default(neg_45);  neg_45 = None
        add_176 = torch.ops.aten.add.Tensor(exp_45, 1);  exp_45 = None
        div_45 = torch.ops.aten.div.Tensor(add_175, add_176);  add_175 = add_176 = None
        convolution_46 = torch.ops.aten.convolution.default(div_45, arg291_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1152);  div_45 = arg291_1 = None
        add_177 = torch.ops.aten.add.Tensor(arg293_1, 1e-05);  arg293_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_177);  add_177 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(arg292_1, -1);  arg292_1 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        unsqueeze_580 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_581 = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_579);  convolution_46 = unsqueeze_579 = None
        mul_137 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_581);  sub_46 = unsqueeze_581 = None
        unsqueeze_582 = torch.ops.aten.unsqueeze.default(arg294_1, -1);  arg294_1 = None
        unsqueeze_583 = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        mul_138 = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_583);  mul_137 = unsqueeze_583 = None
        unsqueeze_584 = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_585 = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        add_178 = torch.ops.aten.add.Tensor(mul_138, unsqueeze_585);  mul_138 = unsqueeze_585 = None
        neg_46 = torch.ops.aten.neg.default(add_178)
        exp_46 = torch.ops.aten.exp.default(neg_46);  neg_46 = None
        add_179 = torch.ops.aten.add.Tensor(exp_46, 1);  exp_46 = None
        div_46 = torch.ops.aten.div.Tensor(add_178, add_179);  add_178 = add_179 = None
        mean_15 = torch.ops.aten.mean.dim(div_46, [-1, -2], True)
        view_90 = torch.ops.aten.view.default(mean_15, [1, 1152]);  mean_15 = None
        unsqueeze_586 = torch.ops.aten.unsqueeze.default(view_90, 1);  view_90 = None
        view_91 = torch.ops.aten.view.default(arg296_1, [48, 1152]);  arg296_1 = None
        mul_139 = torch.ops.aten.mul.Tensor(unsqueeze_586, view_91);  unsqueeze_586 = view_91 = None
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_139, [-1]);  mul_139 = None
        add_180 = torch.ops.aten.add.Tensor(sum_31, arg297_1);  sum_31 = arg297_1 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(add_180, 2);  add_180 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(unsqueeze_587, 3);  unsqueeze_587 = None
        neg_47 = torch.ops.aten.neg.default(unsqueeze_588)
        exp_47 = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_181 = torch.ops.aten.add.Tensor(exp_47, 1);  exp_47 = None
        div_47 = torch.ops.aten.div.Tensor(unsqueeze_588, add_181);  unsqueeze_588 = add_181 = None
        squeeze_30 = torch.ops.aten.squeeze.dim(div_47, 3);  div_47 = None
        squeeze_31 = torch.ops.aten.squeeze.dim(squeeze_30, 2);  squeeze_30 = None
        view_94 = torch.ops.aten.view.default(arg298_1, [1152, 48]);  arg298_1 = None
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(squeeze_31, 2);  squeeze_31 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(unsqueeze_595, 3);  unsqueeze_595 = None
        view_95 = torch.ops.aten.view.default(unsqueeze_596, [1, 48]);  unsqueeze_596 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(view_95, 1);  view_95 = None
        mul_140 = torch.ops.aten.mul.Tensor(unsqueeze_597, view_94);  unsqueeze_597 = view_94 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_140, [-1]);  mul_140 = None
        add_182 = torch.ops.aten.add.Tensor(sum_32, arg299_1);  sum_32 = arg299_1 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(add_182, 2);  add_182 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, 3);  unsqueeze_598 = None
        sigmoid_15 = torch.ops.aten.sigmoid.default(unsqueeze_599);  unsqueeze_599 = None
        mul_141 = torch.ops.aten.mul.Tensor(sigmoid_15, div_46);  sigmoid_15 = div_46 = None
        convolution_47 = torch.ops.aten.convolution.default(mul_141, arg300_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_141 = arg300_1 = None
        add_183 = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_600 = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_601 = torch.ops.aten.unsqueeze.default(unsqueeze_600, -1);  unsqueeze_600 = None
        unsqueeze_602 = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_603 = torch.ops.aten.unsqueeze.default(unsqueeze_602, -1);  unsqueeze_602 = None
        sub_47 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_601);  convolution_47 = unsqueeze_601 = None
        mul_142 = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_603);  sub_47 = unsqueeze_603 = None
        unsqueeze_604 = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_605 = torch.ops.aten.unsqueeze.default(unsqueeze_604, -1);  unsqueeze_604 = None
        mul_143 = torch.ops.aten.mul.Tensor(mul_142, unsqueeze_605);  mul_142 = unsqueeze_605 = None
        unsqueeze_606 = torch.ops.aten.unsqueeze.default(arg304_1, -1);  arg304_1 = None
        unsqueeze_607 = torch.ops.aten.unsqueeze.default(unsqueeze_606, -1);  unsqueeze_606 = None
        add_184 = torch.ops.aten.add.Tensor(mul_143, unsqueeze_607);  mul_143 = unsqueeze_607 = None
        convolution_48 = torch.ops.aten.convolution.default(add_184, arg305_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_184 = arg305_1 = None
        add_185 = torch.ops.aten.add.Tensor(arg307_1, 1e-05);  arg307_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_608 = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_609 = torch.ops.aten.unsqueeze.default(unsqueeze_608, -1);  unsqueeze_608 = None
        unsqueeze_610 = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_611 = torch.ops.aten.unsqueeze.default(unsqueeze_610, -1);  unsqueeze_610 = None
        sub_48 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_609);  convolution_48 = unsqueeze_609 = None
        mul_144 = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_611);  sub_48 = unsqueeze_611 = None
        unsqueeze_612 = torch.ops.aten.unsqueeze.default(arg308_1, -1);  arg308_1 = None
        unsqueeze_613 = torch.ops.aten.unsqueeze.default(unsqueeze_612, -1);  unsqueeze_612 = None
        mul_145 = torch.ops.aten.mul.Tensor(mul_144, unsqueeze_613);  mul_144 = unsqueeze_613 = None
        unsqueeze_614 = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_615 = torch.ops.aten.unsqueeze.default(unsqueeze_614, -1);  unsqueeze_614 = None
        add_186 = torch.ops.aten.add.Tensor(mul_145, unsqueeze_615);  mul_145 = unsqueeze_615 = None
        neg_48 = torch.ops.aten.neg.default(add_186)
        exp_48 = torch.ops.aten.exp.default(neg_48);  neg_48 = None
        add_187 = torch.ops.aten.add.Tensor(exp_48, 1);  exp_48 = None
        div_48 = torch.ops.aten.div.Tensor(add_186, add_187);  add_186 = add_187 = None
        mean_16 = torch.ops.aten.mean.dim(div_48, [-1, -2], True);  div_48 = None
        view_96 = torch.ops.aten.view.default(mean_16, [1, 1280]);  mean_16 = None
        permute = torch.ops.aten.permute.default(arg310_1, [1, 0]);  arg310_1 = None
        addmm = torch.ops.aten.addmm.default(arg311_1, view_96, permute);  arg311_1 = view_96 = permute = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf0, (32, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 224, 224), (3, 1, 672, 3), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf2, (32,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf3, (32,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf4, (32,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf5, (32,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf6, (32, 1, 3, 3), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf7, (32,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf8, (32,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf9, (32,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf10, (32,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf11, (8, 32, 1, 1), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf12, (8,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf13, (32, 8, 1, 1), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf14, (32,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf15, (16, 32, 1, 1), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf16, (16,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf17, (16,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf18, (16,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf19, (16,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf20, (96, 16, 1, 1), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf21, (96,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf22, (96,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf23, (96,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf24, (96,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf25, (96, 1, 3, 3), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf26, (96,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf27, (96,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf28, (96,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf29, (96,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf30, (4, 96, 1, 1), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf31, (4,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf32, (96, 4, 1, 1), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf33, (96,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf34, (24, 96, 1, 1), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf35, (24,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf36, (24,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf37, (24,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf38, (24,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf39, (144, 24, 1, 1), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf40, (144,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf41, (144,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf42, (144,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf43, (144,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 5184, device=device(type='cuda', index=0))
    reader.tensor(buf44, (144, 1, 3, 3), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf45, (144,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf46, (144,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf47, (144,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf48, (144,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf49, (6, 144, 1, 1), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf50, (6,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf51, (144, 6, 1, 1), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf52, (144,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf53, (24, 144, 1, 1), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf54, (24,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf55, (24,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf56, (24,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf57, (24,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf58, (144, 24, 1, 1), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf59, (144,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf60, (144,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf61, (144,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf62, (144,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 14400, device=device(type='cuda', index=0))
    reader.tensor(buf63, (144, 1, 5, 5), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf64, (144,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf65, (144,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf66, (144,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf67, (144,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf68, (6, 144, 1, 1), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf69, (6,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf70, (144, 6, 1, 1), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf71, (144,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 23040, device=device(type='cuda', index=0))
    reader.tensor(buf72, (40, 144, 1, 1), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf73, (40,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf74, (40,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf75, (40,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf76, (40,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf77, (240, 40, 1, 1), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf78, (240,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf79, (240,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf80, (240,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf81, (240,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 24000, device=device(type='cuda', index=0))
    reader.tensor(buf82, (240, 1, 5, 5), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf83, (240,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf84, (240,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf85, (240,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf86, (240,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf87, (10, 240, 1, 1), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 40, device=device(type='cuda', index=0))
    reader.tensor(buf88, (10,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf89, (240, 10, 1, 1), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf90, (240,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf91, (40, 240, 1, 1), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf92, (40,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf93, (40,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf94, (40,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf95, (40,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf96, (240, 40, 1, 1), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf97, (240,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf98, (240,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf99, (240,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf100, (240,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf101, (240, 1, 3, 3), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf102, (240,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf103, (240,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf104, (240,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf105, (240,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf106, (10, 240, 1, 1), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 40, device=device(type='cuda', index=0))
    reader.tensor(buf107, (10,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf108, (240, 10, 1, 1), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf109, (240,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf110, (80, 240, 1, 1), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf111, (80,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf112, (80,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf113, (80,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf114, (80,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf115, (480, 80, 1, 1), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf116, (480,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf117, (480,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf118, (480,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf119, (480,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf120, (480, 1, 3, 3), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf121, (480,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf122, (480,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf123, (480,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf124, (480,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf125, (20, 480, 1, 1), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf126, (20,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf127, (480, 20, 1, 1), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf128, (480,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf129, (80, 480, 1, 1), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf130, (80,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf131, (80,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf132, (80,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf133, (80,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf134, (480, 80, 1, 1), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf135, (480,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf136, (480,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf137, (480,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf138, (480,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf139, (480, 1, 3, 3), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf140, (480,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf141, (480,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf142, (480,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf143, (480,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf144, (20, 480, 1, 1), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf145, (20,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf146, (480, 20, 1, 1), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf147, (480,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf148, (80, 480, 1, 1), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf149, (80,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf150, (80,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf151, (80,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf152, (80,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf153, (480, 80, 1, 1), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf154, (480,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf155, (480,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf156, (480,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf157, (480,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 48000, device=device(type='cuda', index=0))
    reader.tensor(buf158, (480, 1, 5, 5), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf159, (480,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf160, (480,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf161, (480,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf162, (480,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf163, (20, 480, 1, 1), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf164, (20,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf165, (480, 20, 1, 1), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf166, (480,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 215040, device=device(type='cuda', index=0))
    reader.tensor(buf167, (112, 480, 1, 1), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf168, (112,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf169, (112,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf170, (112,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf171, (112,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf172, (672, 112, 1, 1), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf173, (672,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf174, (672,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf175, (672,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf176, (672,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf177, (672, 1, 5, 5), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf178, (672,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf179, (672,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf180, (672,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf181, (672,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf182, (28, 672, 1, 1), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf183, (28,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf184, (672, 28, 1, 1), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf185, (672,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf186, (112, 672, 1, 1), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf187, (112,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf188, (112,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf189, (112,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf190, (112,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf191, (672, 112, 1, 1), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf192, (672,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf193, (672,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf194, (672,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf195, (672,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf196, (672, 1, 5, 5), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf197, (672,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf198, (672,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf199, (672,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf200, (672,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf201, (28, 672, 1, 1), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf202, (28,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf203, (672, 28, 1, 1), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf204, (672,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf205, (112, 672, 1, 1), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf206, (112,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf207, (112,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf208, (112,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf209, (112,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf210, (672, 112, 1, 1), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf211, (672,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf212, (672,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf213, (672,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf214, (672,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf215, (672, 1, 5, 5), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf216, (672,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf217, (672,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf218, (672,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf219, (672,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf220, (28, 672, 1, 1), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf221, (28,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf222, (672, 28, 1, 1), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf223, (672,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 516096, device=device(type='cuda', index=0))
    reader.tensor(buf224, (192, 672, 1, 1), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf225, (192,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf226, (192,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf227, (192,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf228, (192,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf229, (1152, 192, 1, 1), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf230, (1152,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf231, (1152,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf232, (1152,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf233, (1152,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf234, (1152, 1, 5, 5), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf235, (1152,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf236, (1152,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf237, (1152,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf238, (1152,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf239, (48, 1152, 1, 1), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf240, (48,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf241, (1152, 48, 1, 1), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf242, (1152,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf243, (192, 1152, 1, 1), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf244, (192,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf245, (192,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf246, (192,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf247, (192,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf248, (1152, 192, 1, 1), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf249, (1152,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf250, (1152,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf251, (1152,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf252, (1152,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf253, (1152, 1, 5, 5), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf254, (1152,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf255, (1152,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf256, (1152,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf257, (1152,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf258, (48, 1152, 1, 1), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf259, (48,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf260, (1152, 48, 1, 1), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf261, (1152,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf262, (192, 1152, 1, 1), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf263, (192,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf264, (192,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf265, (192,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf266, (192,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf267, (1152, 192, 1, 1), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf268, (1152,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf269, (1152,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf270, (1152,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf271, (1152,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf272, (1152, 1, 5, 5), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf273, (1152,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf274, (1152,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf275, (1152,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf276, (1152,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf277, (48, 1152, 1, 1), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf278, (48,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf279, (1152, 48, 1, 1), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf280, (1152,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf281, (192, 1152, 1, 1), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf282, (192,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf283, (192,), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf284, (192,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf285, (192,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf286, (1152, 192, 1, 1), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf287, (1152,), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf288, (1152,), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf289, (1152,), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf290, (1152,), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 41472, device=device(type='cuda', index=0))
    reader.tensor(buf291, (1152, 1, 3, 3), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf292, (1152,), is_leaf=True)  # arg292_1
    buf293 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf293, (1152,), is_leaf=True)  # arg293_1
    buf294 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf294, (1152,), is_leaf=True)  # arg294_1
    buf295 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf295, (1152,), is_leaf=True)  # arg295_1
    buf296 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf296, (48, 1152, 1, 1), is_leaf=True)  # arg296_1
    buf297 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf297, (48,), is_leaf=True)  # arg297_1
    buf298 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf298, (1152, 48, 1, 1), is_leaf=True)  # arg298_1
    buf299 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf299, (1152,), is_leaf=True)  # arg299_1
    buf300 = reader.storage(None, 1474560, device=device(type='cuda', index=0))
    reader.tensor(buf300, (320, 1152, 1, 1), is_leaf=True)  # arg300_1
    buf301 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf301, (320,), is_leaf=True)  # arg301_1
    buf302 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf302, (320,), is_leaf=True)  # arg302_1
    buf303 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf303, (320,), is_leaf=True)  # arg303_1
    buf304 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf304, (320,), is_leaf=True)  # arg304_1
    buf305 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf305, (1280, 320, 1, 1), is_leaf=True)  # arg305_1
    buf306 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf306, (1280,), is_leaf=True)  # arg306_1
    buf307 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf307, (1280,), is_leaf=True)  # arg307_1
    buf308 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf308, (1280,), is_leaf=True)  # arg308_1
    buf309 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf309, (1280,), is_leaf=True)  # arg309_1
    buf310 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf310, (1000, 1280), is_leaf=True)  # arg310_1
    buf311 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf311, (1000,), is_leaf=True)  # arg311_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
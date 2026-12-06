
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/extra/off-tv12-P/Boff'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1):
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
        convolution_3 = torch.ops.aten.convolution.default(add_10, arg20_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 16);  arg20_1 = None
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
        mean_1 = torch.ops.aten.mean.dim(div_3, [-1, -2], True)
        view_6 = torch.ops.aten.view.default(mean_1, [1, 16]);  mean_1 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7 = torch.ops.aten.view.default(arg25_1, [4, 16]);  arg25_1 = None
        mul_11 = torch.ops.aten.mul.Tensor(unsqueeze_46, view_7);  unsqueeze_46 = view_7 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_11, [-1]);  mul_11 = None
        add_14 = torch.ops.aten.add.Tensor(sum_3, arg26_1);  sum_3 = arg26_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(add_14, 2);  add_14 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(unsqueeze_47, 3);  unsqueeze_47 = None
        neg_4 = torch.ops.aten.neg.default(unsqueeze_48)
        exp_4 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_15 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(unsqueeze_48, add_15);  unsqueeze_48 = add_15 = None
        squeeze_2 = torch.ops.aten.squeeze.dim(div_4, 3);  div_4 = None
        squeeze_3 = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None
        view_10 = torch.ops.aten.view.default(arg27_1, [16, 4]);  arg27_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(unsqueeze_55, 3);  unsqueeze_55 = None
        view_11 = torch.ops.aten.view.default(unsqueeze_56, [1, 4]);  unsqueeze_56 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_12 = torch.ops.aten.mul.Tensor(unsqueeze_57, view_10);  unsqueeze_57 = view_10 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_12, [-1]);  mul_12 = None
        add_16 = torch.ops.aten.add.Tensor(sum_4, arg28_1);  sum_4 = arg28_1 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(add_16, 2);  add_16 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, 3);  unsqueeze_58 = None
        sigmoid_1 = torch.ops.aten.sigmoid.default(unsqueeze_59);  unsqueeze_59 = None
        mul_13 = torch.ops.aten.mul.Tensor(sigmoid_1, div_3);  sigmoid_1 = div_3 = None
        convolution_4 = torch.ops.aten.convolution.default(mul_13, arg29_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_13 = arg29_1 = None
        add_17 = torch.ops.aten.add.Tensor(arg31_1, 1e-05);  arg31_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_61);  convolution_4 = unsqueeze_61 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_63);  sub_4 = unsqueeze_63 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_65);  mul_14 = unsqueeze_65 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        add_18 = torch.ops.aten.add.Tensor(mul_15, unsqueeze_67);  mul_15 = unsqueeze_67 = None
        add_19 = torch.ops.aten.add.Tensor(add_18, add_10);  add_18 = add_10 = None
        convolution_5 = torch.ops.aten.convolution.default(add_19, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_19 = arg34_1 = None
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
        neg_5 = torch.ops.aten.neg.default(add_21)
        exp_5 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_22 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(add_21, add_22);  add_21 = add_22 = None
        convolution_6 = torch.ops.aten.convolution.default(div_5, arg39_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_5 = arg39_1 = None
        add_23 = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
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
        add_24 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_83);  mul_19 = unsqueeze_83 = None
        neg_6 = torch.ops.aten.neg.default(add_24)
        exp_6 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_25 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(add_24, add_25);  add_24 = add_25 = None
        mean_2 = torch.ops.aten.mean.dim(div_6, [-1, -2], True)
        view_12 = torch.ops.aten.view.default(mean_2, [1, 96]);  mean_2 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13 = torch.ops.aten.view.default(arg44_1, [4, 96]);  arg44_1 = None
        mul_20 = torch.ops.aten.mul.Tensor(unsqueeze_84, view_13);  unsqueeze_84 = view_13 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_20, [-1]);  mul_20 = None
        add_26 = torch.ops.aten.add.Tensor(sum_5, arg45_1);  sum_5 = arg45_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(add_26, 2);  add_26 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(unsqueeze_85, 3);  unsqueeze_85 = None
        neg_7 = torch.ops.aten.neg.default(unsqueeze_86)
        exp_7 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_27 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(unsqueeze_86, add_27);  unsqueeze_86 = add_27 = None
        squeeze_4 = torch.ops.aten.squeeze.dim(div_7, 3);  div_7 = None
        squeeze_5 = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None
        view_16 = torch.ops.aten.view.default(arg46_1, [96, 4]);  arg46_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(unsqueeze_93, 3);  unsqueeze_93 = None
        view_17 = torch.ops.aten.view.default(unsqueeze_94, [1, 4]);  unsqueeze_94 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        mul_21 = torch.ops.aten.mul.Tensor(unsqueeze_95, view_16);  unsqueeze_95 = view_16 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_21, [-1]);  mul_21 = None
        add_28 = torch.ops.aten.add.Tensor(sum_6, arg47_1);  sum_6 = arg47_1 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(add_28, 2);  add_28 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, 3);  unsqueeze_96 = None
        sigmoid_2 = torch.ops.aten.sigmoid.default(unsqueeze_97);  unsqueeze_97 = None
        mul_22 = torch.ops.aten.mul.Tensor(sigmoid_2, div_6);  sigmoid_2 = div_6 = None
        convolution_7 = torch.ops.aten.convolution.default(mul_22, arg48_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_22 = arg48_1 = None
        add_29 = torch.ops.aten.add.Tensor(arg50_1, 1e-05);  arg50_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_99);  convolution_7 = unsqueeze_99 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_101);  sub_7 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg51_1, -1);  arg51_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, unsqueeze_103);  mul_23 = unsqueeze_103 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        add_30 = torch.ops.aten.add.Tensor(mul_24, unsqueeze_105);  mul_24 = unsqueeze_105 = None
        convolution_8 = torch.ops.aten.convolution.default(add_30, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg53_1 = None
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
        neg_8 = torch.ops.aten.neg.default(add_32)
        exp_8 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_33 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(add_32, add_33);  add_32 = add_33 = None
        convolution_9 = torch.ops.aten.convolution.default(div_8, arg58_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_8 = arg58_1 = None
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
        mean_3 = torch.ops.aten.mean.dim(div_9, [-1, -2], True)
        view_18 = torch.ops.aten.view.default(mean_3, [1, 144]);  mean_3 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19 = torch.ops.aten.view.default(arg63_1, [6, 144]);  arg63_1 = None
        mul_29 = torch.ops.aten.mul.Tensor(unsqueeze_122, view_19);  unsqueeze_122 = view_19 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_29, [-1]);  mul_29 = None
        add_37 = torch.ops.aten.add.Tensor(sum_7, arg64_1);  sum_7 = arg64_1 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(add_37, 2);  add_37 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(unsqueeze_123, 3);  unsqueeze_123 = None
        neg_10 = torch.ops.aten.neg.default(unsqueeze_124)
        exp_10 = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_38 = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10 = torch.ops.aten.div.Tensor(unsqueeze_124, add_38);  unsqueeze_124 = add_38 = None
        squeeze_6 = torch.ops.aten.squeeze.dim(div_10, 3);  div_10 = None
        squeeze_7 = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None
        view_22 = torch.ops.aten.view.default(arg65_1, [144, 6]);  arg65_1 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None
        view_23 = torch.ops.aten.view.default(unsqueeze_132, [1, 6]);  unsqueeze_132 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        mul_30 = torch.ops.aten.mul.Tensor(unsqueeze_133, view_22);  unsqueeze_133 = view_22 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_30, [-1]);  mul_30 = None
        add_39 = torch.ops.aten.add.Tensor(sum_8, arg66_1);  sum_8 = arg66_1 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(add_39, 2);  add_39 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, 3);  unsqueeze_134 = None
        sigmoid_3 = torch.ops.aten.sigmoid.default(unsqueeze_135);  unsqueeze_135 = None
        mul_31 = torch.ops.aten.mul.Tensor(sigmoid_3, div_9);  sigmoid_3 = div_9 = None
        convolution_10 = torch.ops.aten.convolution.default(mul_31, arg67_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_31 = arg67_1 = None
        add_40 = torch.ops.aten.add.Tensor(arg69_1, 1e-05);  arg69_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_137);  convolution_10 = unsqueeze_137 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_139);  sub_10 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_141);  mul_32 = unsqueeze_141 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_41 = torch.ops.aten.add.Tensor(mul_33, unsqueeze_143);  mul_33 = unsqueeze_143 = None
        add_42 = torch.ops.aten.add.Tensor(add_41, add_30);  add_41 = add_30 = None
        convolution_11 = torch.ops.aten.convolution.default(add_42, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg72_1 = None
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
        neg_11 = torch.ops.aten.neg.default(add_44)
        exp_11 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_45 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(add_44, add_45);  add_44 = add_45 = None
        convolution_12 = torch.ops.aten.convolution.default(div_11, arg77_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_11 = arg77_1 = None
        add_46 = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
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
        add_47 = torch.ops.aten.add.Tensor(mul_37, unsqueeze_159);  mul_37 = unsqueeze_159 = None
        neg_12 = torch.ops.aten.neg.default(add_47)
        exp_12 = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_48 = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12 = torch.ops.aten.div.Tensor(add_47, add_48);  add_47 = add_48 = None
        mean_4 = torch.ops.aten.mean.dim(div_12, [-1, -2], True)
        view_24 = torch.ops.aten.view.default(mean_4, [1, 144]);  mean_4 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25 = torch.ops.aten.view.default(arg82_1, [6, 144]);  arg82_1 = None
        mul_38 = torch.ops.aten.mul.Tensor(unsqueeze_160, view_25);  unsqueeze_160 = view_25 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_38, [-1]);  mul_38 = None
        add_49 = torch.ops.aten.add.Tensor(sum_9, arg83_1);  sum_9 = arg83_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(add_49, 2);  add_49 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(unsqueeze_161, 3);  unsqueeze_161 = None
        neg_13 = torch.ops.aten.neg.default(unsqueeze_162)
        exp_13 = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_50 = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13 = torch.ops.aten.div.Tensor(unsqueeze_162, add_50);  unsqueeze_162 = add_50 = None
        squeeze_8 = torch.ops.aten.squeeze.dim(div_13, 3);  div_13 = None
        squeeze_9 = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None
        view_28 = torch.ops.aten.view.default(arg84_1, [144, 6]);  arg84_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None
        view_29 = torch.ops.aten.view.default(unsqueeze_170, [1, 6]);  unsqueeze_170 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        mul_39 = torch.ops.aten.mul.Tensor(unsqueeze_171, view_28);  unsqueeze_171 = view_28 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_39, [-1]);  mul_39 = None
        add_51 = torch.ops.aten.add.Tensor(sum_10, arg85_1);  sum_10 = arg85_1 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(add_51, 2);  add_51 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, 3);  unsqueeze_172 = None
        sigmoid_4 = torch.ops.aten.sigmoid.default(unsqueeze_173);  unsqueeze_173 = None
        mul_40 = torch.ops.aten.mul.Tensor(sigmoid_4, div_12);  sigmoid_4 = div_12 = None
        convolution_13 = torch.ops.aten.convolution.default(mul_40, arg86_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_40 = arg86_1 = None
        add_52 = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_175);  convolution_13 = unsqueeze_175 = None
        mul_41 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_177);  sub_13 = unsqueeze_177 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_42 = torch.ops.aten.mul.Tensor(mul_41, unsqueeze_179);  mul_41 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_53 = torch.ops.aten.add.Tensor(mul_42, unsqueeze_181);  mul_42 = unsqueeze_181 = None
        add_54 = torch.ops.aten.add.Tensor(add_53, add_42);  add_53 = add_42 = None
        convolution_14 = torch.ops.aten.convolution.default(add_54, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_54 = arg91_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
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
        add_56 = torch.ops.aten.add.Tensor(mul_44, unsqueeze_189);  mul_44 = unsqueeze_189 = None
        neg_14 = torch.ops.aten.neg.default(add_56)
        exp_14 = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_57 = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14 = torch.ops.aten.div.Tensor(add_56, add_57);  add_56 = add_57 = None
        convolution_15 = torch.ops.aten.convolution.default(div_14, arg96_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 144);  div_14 = arg96_1 = None
        add_58 = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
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
        add_59 = torch.ops.aten.add.Tensor(mul_46, unsqueeze_197);  mul_46 = unsqueeze_197 = None
        neg_15 = torch.ops.aten.neg.default(add_59)
        exp_15 = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_60 = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15 = torch.ops.aten.div.Tensor(add_59, add_60);  add_59 = add_60 = None
        mean_5 = torch.ops.aten.mean.dim(div_15, [-1, -2], True)
        view_30 = torch.ops.aten.view.default(mean_5, [1, 144]);  mean_5 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31 = torch.ops.aten.view.default(arg101_1, [6, 144]);  arg101_1 = None
        mul_47 = torch.ops.aten.mul.Tensor(unsqueeze_198, view_31);  unsqueeze_198 = view_31 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_47, [-1]);  mul_47 = None
        add_61 = torch.ops.aten.add.Tensor(sum_11, arg102_1);  sum_11 = arg102_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(add_61, 2);  add_61 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(unsqueeze_199, 3);  unsqueeze_199 = None
        neg_16 = torch.ops.aten.neg.default(unsqueeze_200)
        exp_16 = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_62 = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16 = torch.ops.aten.div.Tensor(unsqueeze_200, add_62);  unsqueeze_200 = add_62 = None
        squeeze_10 = torch.ops.aten.squeeze.dim(div_16, 3);  div_16 = None
        squeeze_11 = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None
        view_34 = torch.ops.aten.view.default(arg103_1, [144, 6]);  arg103_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(unsqueeze_207, 3);  unsqueeze_207 = None
        view_35 = torch.ops.aten.view.default(unsqueeze_208, [1, 6]);  unsqueeze_208 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        mul_48 = torch.ops.aten.mul.Tensor(unsqueeze_209, view_34);  unsqueeze_209 = view_34 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_48, [-1]);  mul_48 = None
        add_63 = torch.ops.aten.add.Tensor(sum_12, arg104_1);  sum_12 = arg104_1 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(add_63, 2);  add_63 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, 3);  unsqueeze_210 = None
        sigmoid_5 = torch.ops.aten.sigmoid.default(unsqueeze_211);  unsqueeze_211 = None
        mul_49 = torch.ops.aten.mul.Tensor(sigmoid_5, div_15);  sigmoid_5 = div_15 = None
        convolution_16 = torch.ops.aten.convolution.default(mul_49, arg105_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_49 = arg105_1 = None
        add_64 = torch.ops.aten.add.Tensor(arg107_1, 1e-05);  arg107_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_213);  convolution_16 = unsqueeze_213 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_215);  sub_16 = unsqueeze_215 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_217);  mul_50 = unsqueeze_217 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        add_65 = torch.ops.aten.add.Tensor(mul_51, unsqueeze_219);  mul_51 = unsqueeze_219 = None
        convolution_17 = torch.ops.aten.convolution.default(add_65, arg110_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg110_1 = None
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
        neg_17 = torch.ops.aten.neg.default(add_67)
        exp_17 = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_68 = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17 = torch.ops.aten.div.Tensor(add_67, add_68);  add_67 = add_68 = None
        convolution_18 = torch.ops.aten.convolution.default(div_17, arg115_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_17 = arg115_1 = None
        add_69 = torch.ops.aten.add.Tensor(arg117_1, 1e-05);  arg117_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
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
        add_70 = torch.ops.aten.add.Tensor(mul_55, unsqueeze_235);  mul_55 = unsqueeze_235 = None
        neg_18 = torch.ops.aten.neg.default(add_70)
        exp_18 = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_71 = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18 = torch.ops.aten.div.Tensor(add_70, add_71);  add_70 = add_71 = None
        mean_6 = torch.ops.aten.mean.dim(div_18, [-1, -2], True)
        view_36 = torch.ops.aten.view.default(mean_6, [1, 240]);  mean_6 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37 = torch.ops.aten.view.default(arg120_1, [10, 240]);  arg120_1 = None
        mul_56 = torch.ops.aten.mul.Tensor(unsqueeze_236, view_37);  unsqueeze_236 = view_37 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_56, [-1]);  mul_56 = None
        add_72 = torch.ops.aten.add.Tensor(sum_13, arg121_1);  sum_13 = arg121_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(add_72, 2);  add_72 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(unsqueeze_237, 3);  unsqueeze_237 = None
        neg_19 = torch.ops.aten.neg.default(unsqueeze_238)
        exp_19 = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_73 = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19 = torch.ops.aten.div.Tensor(unsqueeze_238, add_73);  unsqueeze_238 = add_73 = None
        squeeze_12 = torch.ops.aten.squeeze.dim(div_19, 3);  div_19 = None
        squeeze_13 = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None
        view_40 = torch.ops.aten.view.default(arg122_1, [240, 10]);  arg122_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None
        view_41 = torch.ops.aten.view.default(unsqueeze_246, [1, 10]);  unsqueeze_246 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        mul_57 = torch.ops.aten.mul.Tensor(unsqueeze_247, view_40);  unsqueeze_247 = view_40 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_57, [-1]);  mul_57 = None
        add_74 = torch.ops.aten.add.Tensor(sum_14, arg123_1);  sum_14 = arg123_1 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(add_74, 2);  add_74 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, 3);  unsqueeze_248 = None
        sigmoid_6 = torch.ops.aten.sigmoid.default(unsqueeze_249);  unsqueeze_249 = None
        mul_58 = torch.ops.aten.mul.Tensor(sigmoid_6, div_18);  sigmoid_6 = div_18 = None
        convolution_19 = torch.ops.aten.convolution.default(mul_58, arg124_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_58 = arg124_1 = None
        add_75 = torch.ops.aten.add.Tensor(arg126_1, 1e-05);  arg126_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_251);  convolution_19 = unsqueeze_251 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_253);  sub_19 = unsqueeze_253 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_255);  mul_59 = unsqueeze_255 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        add_76 = torch.ops.aten.add.Tensor(mul_60, unsqueeze_257);  mul_60 = unsqueeze_257 = None
        add_77 = torch.ops.aten.add.Tensor(add_76, add_65);  add_76 = add_65 = None
        convolution_20 = torch.ops.aten.convolution.default(add_77, arg129_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg129_1 = None
        add_78 = torch.ops.aten.add.Tensor(arg131_1, 1e-05);  arg131_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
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
        add_79 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_265);  mul_62 = unsqueeze_265 = None
        neg_20 = torch.ops.aten.neg.default(add_79)
        exp_20 = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_80 = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20 = torch.ops.aten.div.Tensor(add_79, add_80);  add_79 = add_80 = None
        convolution_21 = torch.ops.aten.convolution.default(div_20, arg134_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_20 = arg134_1 = None
        add_81 = torch.ops.aten.add.Tensor(arg136_1, 1e-05);  arg136_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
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
        add_82 = torch.ops.aten.add.Tensor(mul_64, unsqueeze_273);  mul_64 = unsqueeze_273 = None
        neg_21 = torch.ops.aten.neg.default(add_82)
        exp_21 = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_83 = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21 = torch.ops.aten.div.Tensor(add_82, add_83);  add_82 = add_83 = None
        mean_7 = torch.ops.aten.mean.dim(div_21, [-1, -2], True)
        view_42 = torch.ops.aten.view.default(mean_7, [1, 240]);  mean_7 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43 = torch.ops.aten.view.default(arg139_1, [10, 240]);  arg139_1 = None
        mul_65 = torch.ops.aten.mul.Tensor(unsqueeze_274, view_43);  unsqueeze_274 = view_43 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_65, [-1]);  mul_65 = None
        add_84 = torch.ops.aten.add.Tensor(sum_15, arg140_1);  sum_15 = arg140_1 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(add_84, 2);  add_84 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(unsqueeze_275, 3);  unsqueeze_275 = None
        neg_22 = torch.ops.aten.neg.default(unsqueeze_276)
        exp_22 = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_85 = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22 = torch.ops.aten.div.Tensor(unsqueeze_276, add_85);  unsqueeze_276 = add_85 = None
        squeeze_14 = torch.ops.aten.squeeze.dim(div_22, 3);  div_22 = None
        squeeze_15 = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None
        view_46 = torch.ops.aten.view.default(arg141_1, [240, 10]);  arg141_1 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None
        view_47 = torch.ops.aten.view.default(unsqueeze_284, [1, 10]);  unsqueeze_284 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(view_47, 1);  view_47 = None
        mul_66 = torch.ops.aten.mul.Tensor(unsqueeze_285, view_46);  unsqueeze_285 = view_46 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_66, [-1]);  mul_66 = None
        add_86 = torch.ops.aten.add.Tensor(sum_16, arg142_1);  sum_16 = arg142_1 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(add_86, 2);  add_86 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        sigmoid_7 = torch.ops.aten.sigmoid.default(unsqueeze_287);  unsqueeze_287 = None
        mul_67 = torch.ops.aten.mul.Tensor(sigmoid_7, div_21);  sigmoid_7 = div_21 = None
        convolution_22 = torch.ops.aten.convolution.default(mul_67, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_67 = arg143_1 = None
        add_87 = torch.ops.aten.add.Tensor(arg145_1, 1e-05);  arg145_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_289);  convolution_22 = unsqueeze_289 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_291);  sub_22 = unsqueeze_291 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, unsqueeze_293);  mul_68 = unsqueeze_293 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_88 = torch.ops.aten.add.Tensor(mul_69, unsqueeze_295);  mul_69 = unsqueeze_295 = None
        add_89 = torch.ops.aten.add.Tensor(add_88, add_77);  add_88 = add_77 = None
        convolution_23 = torch.ops.aten.convolution.default(add_89, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_89 = arg148_1 = None
        add_90 = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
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
        add_91 = torch.ops.aten.add.Tensor(mul_71, unsqueeze_303);  mul_71 = unsqueeze_303 = None
        neg_23 = torch.ops.aten.neg.default(add_91)
        exp_23 = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_92 = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23 = torch.ops.aten.div.Tensor(add_91, add_92);  add_91 = add_92 = None
        convolution_24 = torch.ops.aten.convolution.default(div_23, arg153_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  div_23 = arg153_1 = None
        add_93 = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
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
        add_94 = torch.ops.aten.add.Tensor(mul_73, unsqueeze_311);  mul_73 = unsqueeze_311 = None
        neg_24 = torch.ops.aten.neg.default(add_94)
        exp_24 = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_95 = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24 = torch.ops.aten.div.Tensor(add_94, add_95);  add_94 = add_95 = None
        mean_8 = torch.ops.aten.mean.dim(div_24, [-1, -2], True)
        view_48 = torch.ops.aten.view.default(mean_8, [1, 240]);  mean_8 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(view_48, 1);  view_48 = None
        view_49 = torch.ops.aten.view.default(arg158_1, [10, 240]);  arg158_1 = None
        mul_74 = torch.ops.aten.mul.Tensor(unsqueeze_312, view_49);  unsqueeze_312 = view_49 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(mul_74, [-1]);  mul_74 = None
        add_96 = torch.ops.aten.add.Tensor(sum_17, arg159_1);  sum_17 = arg159_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(add_96, 2);  add_96 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(unsqueeze_313, 3);  unsqueeze_313 = None
        neg_25 = torch.ops.aten.neg.default(unsqueeze_314)
        exp_25 = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_97 = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25 = torch.ops.aten.div.Tensor(unsqueeze_314, add_97);  unsqueeze_314 = add_97 = None
        squeeze_16 = torch.ops.aten.squeeze.dim(div_25, 3);  div_25 = None
        squeeze_17 = torch.ops.aten.squeeze.dim(squeeze_16, 2);  squeeze_16 = None
        view_52 = torch.ops.aten.view.default(arg160_1, [240, 10]);  arg160_1 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(squeeze_17, 2);  squeeze_17 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(unsqueeze_321, 3);  unsqueeze_321 = None
        view_53 = torch.ops.aten.view.default(unsqueeze_322, [1, 10]);  unsqueeze_322 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(view_53, 1);  view_53 = None
        mul_75 = torch.ops.aten.mul.Tensor(unsqueeze_323, view_52);  unsqueeze_323 = view_52 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(mul_75, [-1]);  mul_75 = None
        add_98 = torch.ops.aten.add.Tensor(sum_18, arg161_1);  sum_18 = arg161_1 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(add_98, 2);  add_98 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, 3);  unsqueeze_324 = None
        sigmoid_8 = torch.ops.aten.sigmoid.default(unsqueeze_325);  unsqueeze_325 = None
        mul_76 = torch.ops.aten.mul.Tensor(sigmoid_8, div_24);  sigmoid_8 = div_24 = None
        convolution_25 = torch.ops.aten.convolution.default(mul_76, arg162_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_76 = arg162_1 = None
        add_99 = torch.ops.aten.add.Tensor(arg164_1, 1e-05);  arg164_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_327);  convolution_25 = unsqueeze_327 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_329);  sub_25 = unsqueeze_329 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_331);  mul_77 = unsqueeze_331 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        add_100 = torch.ops.aten.add.Tensor(mul_78, unsqueeze_333);  mul_78 = unsqueeze_333 = None
        convolution_26 = torch.ops.aten.convolution.default(add_100, arg167_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg167_1 = None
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
        neg_26 = torch.ops.aten.neg.default(add_102)
        exp_26 = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_103 = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26 = torch.ops.aten.div.Tensor(add_102, add_103);  add_102 = add_103 = None
        convolution_27 = torch.ops.aten.convolution.default(div_26, arg172_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_26 = arg172_1 = None
        add_104 = torch.ops.aten.add.Tensor(arg174_1, 1e-05);  arg174_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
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
        add_105 = torch.ops.aten.add.Tensor(mul_82, unsqueeze_349);  mul_82 = unsqueeze_349 = None
        neg_27 = torch.ops.aten.neg.default(add_105)
        exp_27 = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_106 = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27 = torch.ops.aten.div.Tensor(add_105, add_106);  add_105 = add_106 = None
        mean_9 = torch.ops.aten.mean.dim(div_27, [-1, -2], True)
        view_54 = torch.ops.aten.view.default(mean_9, [1, 480]);  mean_9 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(view_54, 1);  view_54 = None
        view_55 = torch.ops.aten.view.default(arg177_1, [20, 480]);  arg177_1 = None
        mul_83 = torch.ops.aten.mul.Tensor(unsqueeze_350, view_55);  unsqueeze_350 = view_55 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(mul_83, [-1]);  mul_83 = None
        add_107 = torch.ops.aten.add.Tensor(sum_19, arg178_1);  sum_19 = arg178_1 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(add_107, 2);  add_107 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(unsqueeze_351, 3);  unsqueeze_351 = None
        neg_28 = torch.ops.aten.neg.default(unsqueeze_352)
        exp_28 = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_108 = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28 = torch.ops.aten.div.Tensor(unsqueeze_352, add_108);  unsqueeze_352 = add_108 = None
        squeeze_18 = torch.ops.aten.squeeze.dim(div_28, 3);  div_28 = None
        squeeze_19 = torch.ops.aten.squeeze.dim(squeeze_18, 2);  squeeze_18 = None
        view_58 = torch.ops.aten.view.default(arg179_1, [480, 20]);  arg179_1 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(squeeze_19, 2);  squeeze_19 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(unsqueeze_359, 3);  unsqueeze_359 = None
        view_59 = torch.ops.aten.view.default(unsqueeze_360, [1, 20]);  unsqueeze_360 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(view_59, 1);  view_59 = None
        mul_84 = torch.ops.aten.mul.Tensor(unsqueeze_361, view_58);  unsqueeze_361 = view_58 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_84, [-1]);  mul_84 = None
        add_109 = torch.ops.aten.add.Tensor(sum_20, arg180_1);  sum_20 = arg180_1 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(add_109, 2);  add_109 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, 3);  unsqueeze_362 = None
        sigmoid_9 = torch.ops.aten.sigmoid.default(unsqueeze_363);  unsqueeze_363 = None
        mul_85 = torch.ops.aten.mul.Tensor(sigmoid_9, div_27);  sigmoid_9 = div_27 = None
        convolution_28 = torch.ops.aten.convolution.default(mul_85, arg181_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_85 = arg181_1 = None
        add_110 = torch.ops.aten.add.Tensor(arg183_1, 1e-05);  arg183_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_110);  add_110 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_365);  convolution_28 = unsqueeze_365 = None
        mul_86 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_367);  sub_28 = unsqueeze_367 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(arg184_1, -1);  arg184_1 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_369);  mul_86 = unsqueeze_369 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        add_111 = torch.ops.aten.add.Tensor(mul_87, unsqueeze_371);  mul_87 = unsqueeze_371 = None
        add_112 = torch.ops.aten.add.Tensor(add_111, add_100);  add_111 = add_100 = None
        convolution_29 = torch.ops.aten.convolution.default(add_112, arg186_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg186_1 = None
        add_113 = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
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
        add_114 = torch.ops.aten.add.Tensor(mul_89, unsqueeze_379);  mul_89 = unsqueeze_379 = None
        neg_29 = torch.ops.aten.neg.default(add_114)
        exp_29 = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_115 = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29 = torch.ops.aten.div.Tensor(add_114, add_115);  add_114 = add_115 = None
        convolution_30 = torch.ops.aten.convolution.default(div_29, arg191_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_29 = arg191_1 = None
        add_116 = torch.ops.aten.add.Tensor(arg193_1, 1e-05);  arg193_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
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
        add_117 = torch.ops.aten.add.Tensor(mul_91, unsqueeze_387);  mul_91 = unsqueeze_387 = None
        neg_30 = torch.ops.aten.neg.default(add_117)
        exp_30 = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_118 = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30 = torch.ops.aten.div.Tensor(add_117, add_118);  add_117 = add_118 = None
        mean_10 = torch.ops.aten.mean.dim(div_30, [-1, -2], True)
        view_60 = torch.ops.aten.view.default(mean_10, [1, 480]);  mean_10 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(view_60, 1);  view_60 = None
        view_61 = torch.ops.aten.view.default(arg196_1, [20, 480]);  arg196_1 = None
        mul_92 = torch.ops.aten.mul.Tensor(unsqueeze_388, view_61);  unsqueeze_388 = view_61 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(mul_92, [-1]);  mul_92 = None
        add_119 = torch.ops.aten.add.Tensor(sum_21, arg197_1);  sum_21 = arg197_1 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(add_119, 2);  add_119 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(unsqueeze_389, 3);  unsqueeze_389 = None
        neg_31 = torch.ops.aten.neg.default(unsqueeze_390)
        exp_31 = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_120 = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31 = torch.ops.aten.div.Tensor(unsqueeze_390, add_120);  unsqueeze_390 = add_120 = None
        squeeze_20 = torch.ops.aten.squeeze.dim(div_31, 3);  div_31 = None
        squeeze_21 = torch.ops.aten.squeeze.dim(squeeze_20, 2);  squeeze_20 = None
        view_64 = torch.ops.aten.view.default(arg198_1, [480, 20]);  arg198_1 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(squeeze_21, 2);  squeeze_21 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(unsqueeze_397, 3);  unsqueeze_397 = None
        view_65 = torch.ops.aten.view.default(unsqueeze_398, [1, 20]);  unsqueeze_398 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(view_65, 1);  view_65 = None
        mul_93 = torch.ops.aten.mul.Tensor(unsqueeze_399, view_64);  unsqueeze_399 = view_64 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_93, [-1]);  mul_93 = None
        add_121 = torch.ops.aten.add.Tensor(sum_22, arg199_1);  sum_22 = arg199_1 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(add_121, 2);  add_121 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, 3);  unsqueeze_400 = None
        sigmoid_10 = torch.ops.aten.sigmoid.default(unsqueeze_401);  unsqueeze_401 = None
        mul_94 = torch.ops.aten.mul.Tensor(sigmoid_10, div_30);  sigmoid_10 = div_30 = None
        convolution_31 = torch.ops.aten.convolution.default(mul_94, arg200_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_94 = arg200_1 = None
        add_122 = torch.ops.aten.add.Tensor(arg202_1, 1e-05);  arg202_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_403);  convolution_31 = unsqueeze_403 = None
        mul_95 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_405);  sub_31 = unsqueeze_405 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_407);  mul_95 = unsqueeze_407 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        add_123 = torch.ops.aten.add.Tensor(mul_96, unsqueeze_409);  mul_96 = unsqueeze_409 = None
        add_124 = torch.ops.aten.add.Tensor(add_123, add_112);  add_123 = add_112 = None
        convolution_32 = torch.ops.aten.convolution.default(add_124, arg205_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg205_1 = None
        add_125 = torch.ops.aten.add.Tensor(arg207_1, 1e-05);  arg207_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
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
        add_126 = torch.ops.aten.add.Tensor(mul_98, unsqueeze_417);  mul_98 = unsqueeze_417 = None
        neg_32 = torch.ops.aten.neg.default(add_126)
        exp_32 = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_127 = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32 = torch.ops.aten.div.Tensor(add_126, add_127);  add_126 = add_127 = None
        convolution_33 = torch.ops.aten.convolution.default(div_32, arg210_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_32 = arg210_1 = None
        add_128 = torch.ops.aten.add.Tensor(arg212_1, 1e-05);  arg212_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_128);  add_128 = None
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
        add_129 = torch.ops.aten.add.Tensor(mul_100, unsqueeze_425);  mul_100 = unsqueeze_425 = None
        neg_33 = torch.ops.aten.neg.default(add_129)
        exp_33 = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_130 = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33 = torch.ops.aten.div.Tensor(add_129, add_130);  add_129 = add_130 = None
        mean_11 = torch.ops.aten.mean.dim(div_33, [-1, -2], True)
        view_66 = torch.ops.aten.view.default(mean_11, [1, 480]);  mean_11 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(view_66, 1);  view_66 = None
        view_67 = torch.ops.aten.view.default(arg215_1, [20, 480]);  arg215_1 = None
        mul_101 = torch.ops.aten.mul.Tensor(unsqueeze_426, view_67);  unsqueeze_426 = view_67 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(mul_101, [-1]);  mul_101 = None
        add_131 = torch.ops.aten.add.Tensor(sum_23, arg216_1);  sum_23 = arg216_1 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(add_131, 2);  add_131 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(unsqueeze_427, 3);  unsqueeze_427 = None
        neg_34 = torch.ops.aten.neg.default(unsqueeze_428)
        exp_34 = torch.ops.aten.exp.default(neg_34);  neg_34 = None
        add_132 = torch.ops.aten.add.Tensor(exp_34, 1);  exp_34 = None
        div_34 = torch.ops.aten.div.Tensor(unsqueeze_428, add_132);  unsqueeze_428 = add_132 = None
        squeeze_22 = torch.ops.aten.squeeze.dim(div_34, 3);  div_34 = None
        squeeze_23 = torch.ops.aten.squeeze.dim(squeeze_22, 2);  squeeze_22 = None
        view_70 = torch.ops.aten.view.default(arg217_1, [480, 20]);  arg217_1 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(squeeze_23, 2);  squeeze_23 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(unsqueeze_435, 3);  unsqueeze_435 = None
        view_71 = torch.ops.aten.view.default(unsqueeze_436, [1, 20]);  unsqueeze_436 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(view_71, 1);  view_71 = None
        mul_102 = torch.ops.aten.mul.Tensor(unsqueeze_437, view_70);  unsqueeze_437 = view_70 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(mul_102, [-1]);  mul_102 = None
        add_133 = torch.ops.aten.add.Tensor(sum_24, arg218_1);  sum_24 = arg218_1 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(add_133, 2);  add_133 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(unsqueeze_438, 3);  unsqueeze_438 = None
        sigmoid_11 = torch.ops.aten.sigmoid.default(unsqueeze_439);  unsqueeze_439 = None
        mul_103 = torch.ops.aten.mul.Tensor(sigmoid_11, div_33);  sigmoid_11 = div_33 = None
        convolution_34 = torch.ops.aten.convolution.default(mul_103, arg219_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_103 = arg219_1 = None
        add_134 = torch.ops.aten.add.Tensor(arg221_1, 1e-05);  arg221_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_441);  convolution_34 = unsqueeze_441 = None
        mul_104 = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_443);  sub_34 = unsqueeze_443 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_104, unsqueeze_445);  mul_104 = unsqueeze_445 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        add_135 = torch.ops.aten.add.Tensor(mul_105, unsqueeze_447);  mul_105 = unsqueeze_447 = None
        add_136 = torch.ops.aten.add.Tensor(add_135, add_124);  add_135 = add_124 = None
        convolution_35 = torch.ops.aten.convolution.default(add_136, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_136 = arg224_1 = None
        add_137 = torch.ops.aten.add.Tensor(arg226_1, 1e-05);  arg226_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_137);  add_137 = None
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
        add_138 = torch.ops.aten.add.Tensor(mul_107, unsqueeze_455);  mul_107 = unsqueeze_455 = None
        neg_35 = torch.ops.aten.neg.default(add_138)
        exp_35 = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_139 = torch.ops.aten.add.Tensor(exp_35, 1);  exp_35 = None
        div_35 = torch.ops.aten.div.Tensor(add_138, add_139);  add_138 = add_139 = None
        convolution_36 = torch.ops.aten.convolution.default(div_35, arg229_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 480);  div_35 = arg229_1 = None
        add_140 = torch.ops.aten.add.Tensor(arg231_1, 1e-05);  arg231_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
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
        add_141 = torch.ops.aten.add.Tensor(mul_109, unsqueeze_463);  mul_109 = unsqueeze_463 = None
        neg_36 = torch.ops.aten.neg.default(add_141)
        exp_36 = torch.ops.aten.exp.default(neg_36);  neg_36 = None
        add_142 = torch.ops.aten.add.Tensor(exp_36, 1);  exp_36 = None
        div_36 = torch.ops.aten.div.Tensor(add_141, add_142);  add_141 = add_142 = None
        mean_12 = torch.ops.aten.mean.dim(div_36, [-1, -2], True)
        view_72 = torch.ops.aten.view.default(mean_12, [1, 480]);  mean_12 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(view_72, 1);  view_72 = None
        view_73 = torch.ops.aten.view.default(arg234_1, [20, 480]);  arg234_1 = None
        mul_110 = torch.ops.aten.mul.Tensor(unsqueeze_464, view_73);  unsqueeze_464 = view_73 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(mul_110, [-1]);  mul_110 = None
        add_143 = torch.ops.aten.add.Tensor(sum_25, arg235_1);  sum_25 = arg235_1 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(add_143, 2);  add_143 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(unsqueeze_465, 3);  unsqueeze_465 = None
        neg_37 = torch.ops.aten.neg.default(unsqueeze_466)
        exp_37 = torch.ops.aten.exp.default(neg_37);  neg_37 = None
        add_144 = torch.ops.aten.add.Tensor(exp_37, 1);  exp_37 = None
        div_37 = torch.ops.aten.div.Tensor(unsqueeze_466, add_144);  unsqueeze_466 = add_144 = None
        squeeze_24 = torch.ops.aten.squeeze.dim(div_37, 3);  div_37 = None
        squeeze_25 = torch.ops.aten.squeeze.dim(squeeze_24, 2);  squeeze_24 = None
        view_76 = torch.ops.aten.view.default(arg236_1, [480, 20]);  arg236_1 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(squeeze_25, 2);  squeeze_25 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(unsqueeze_473, 3);  unsqueeze_473 = None
        view_77 = torch.ops.aten.view.default(unsqueeze_474, [1, 20]);  unsqueeze_474 = None
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(view_77, 1);  view_77 = None
        mul_111 = torch.ops.aten.mul.Tensor(unsqueeze_475, view_76);  unsqueeze_475 = view_76 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_111, [-1]);  mul_111 = None
        add_145 = torch.ops.aten.add.Tensor(sum_26, arg237_1);  sum_26 = arg237_1 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(add_145, 2);  add_145 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, 3);  unsqueeze_476 = None
        sigmoid_12 = torch.ops.aten.sigmoid.default(unsqueeze_477);  unsqueeze_477 = None
        mul_112 = torch.ops.aten.mul.Tensor(sigmoid_12, div_36);  sigmoid_12 = div_36 = None
        convolution_37 = torch.ops.aten.convolution.default(mul_112, arg238_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_112 = arg238_1 = None
        add_146 = torch.ops.aten.add.Tensor(arg240_1, 1e-05);  arg240_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_479);  convolution_37 = unsqueeze_479 = None
        mul_113 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_481);  sub_37 = unsqueeze_481 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        mul_114 = torch.ops.aten.mul.Tensor(mul_113, unsqueeze_483);  mul_113 = unsqueeze_483 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        add_147 = torch.ops.aten.add.Tensor(mul_114, unsqueeze_485);  mul_114 = unsqueeze_485 = None
        convolution_38 = torch.ops.aten.convolution.default(add_147, arg243_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg243_1 = None
        add_148 = torch.ops.aten.add.Tensor(arg245_1, 1e-05);  arg245_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_148);  add_148 = None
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
        add_149 = torch.ops.aten.add.Tensor(mul_116, unsqueeze_493);  mul_116 = unsqueeze_493 = None
        neg_38 = torch.ops.aten.neg.default(add_149)
        exp_38 = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_150 = torch.ops.aten.add.Tensor(exp_38, 1);  exp_38 = None
        div_38 = torch.ops.aten.div.Tensor(add_149, add_150);  add_149 = add_150 = None
        convolution_39 = torch.ops.aten.convolution.default(div_38, arg248_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_38 = arg248_1 = None
        add_151 = torch.ops.aten.add.Tensor(arg250_1, 1e-05);  arg250_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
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
        add_152 = torch.ops.aten.add.Tensor(mul_118, unsqueeze_501);  mul_118 = unsqueeze_501 = None
        neg_39 = torch.ops.aten.neg.default(add_152)
        exp_39 = torch.ops.aten.exp.default(neg_39);  neg_39 = None
        add_153 = torch.ops.aten.add.Tensor(exp_39, 1);  exp_39 = None
        div_39 = torch.ops.aten.div.Tensor(add_152, add_153);  add_152 = add_153 = None
        mean_13 = torch.ops.aten.mean.dim(div_39, [-1, -2], True)
        view_78 = torch.ops.aten.view.default(mean_13, [1, 672]);  mean_13 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(view_78, 1);  view_78 = None
        view_79 = torch.ops.aten.view.default(arg253_1, [28, 672]);  arg253_1 = None
        mul_119 = torch.ops.aten.mul.Tensor(unsqueeze_502, view_79);  unsqueeze_502 = view_79 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(mul_119, [-1]);  mul_119 = None
        add_154 = torch.ops.aten.add.Tensor(sum_27, arg254_1);  sum_27 = arg254_1 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(add_154, 2);  add_154 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(unsqueeze_503, 3);  unsqueeze_503 = None
        neg_40 = torch.ops.aten.neg.default(unsqueeze_504)
        exp_40 = torch.ops.aten.exp.default(neg_40);  neg_40 = None
        add_155 = torch.ops.aten.add.Tensor(exp_40, 1);  exp_40 = None
        div_40 = torch.ops.aten.div.Tensor(unsqueeze_504, add_155);  unsqueeze_504 = add_155 = None
        squeeze_26 = torch.ops.aten.squeeze.dim(div_40, 3);  div_40 = None
        squeeze_27 = torch.ops.aten.squeeze.dim(squeeze_26, 2);  squeeze_26 = None
        view_82 = torch.ops.aten.view.default(arg255_1, [672, 28]);  arg255_1 = None
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(squeeze_27, 2);  squeeze_27 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(unsqueeze_511, 3);  unsqueeze_511 = None
        view_83 = torch.ops.aten.view.default(unsqueeze_512, [1, 28]);  unsqueeze_512 = None
        unsqueeze_513 = torch.ops.aten.unsqueeze.default(view_83, 1);  view_83 = None
        mul_120 = torch.ops.aten.mul.Tensor(unsqueeze_513, view_82);  unsqueeze_513 = view_82 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(mul_120, [-1]);  mul_120 = None
        add_156 = torch.ops.aten.add.Tensor(sum_28, arg256_1);  sum_28 = arg256_1 = None
        unsqueeze_514 = torch.ops.aten.unsqueeze.default(add_156, 2);  add_156 = None
        unsqueeze_515 = torch.ops.aten.unsqueeze.default(unsqueeze_514, 3);  unsqueeze_514 = None
        sigmoid_13 = torch.ops.aten.sigmoid.default(unsqueeze_515);  unsqueeze_515 = None
        mul_121 = torch.ops.aten.mul.Tensor(sigmoid_13, div_39);  sigmoid_13 = div_39 = None
        convolution_40 = torch.ops.aten.convolution.default(mul_121, arg257_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_121 = arg257_1 = None
        add_157 = torch.ops.aten.add.Tensor(arg259_1, 1e-05);  arg259_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        unsqueeze_516 = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_517 = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        unsqueeze_518 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_517);  convolution_40 = unsqueeze_517 = None
        mul_122 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_519);  sub_40 = unsqueeze_519 = None
        unsqueeze_520 = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_521 = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_521);  mul_122 = unsqueeze_521 = None
        unsqueeze_522 = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        add_158 = torch.ops.aten.add.Tensor(mul_123, unsqueeze_523);  mul_123 = unsqueeze_523 = None
        add_159 = torch.ops.aten.add.Tensor(add_158, add_147);  add_158 = add_147 = None
        convolution_41 = torch.ops.aten.convolution.default(add_159, arg262_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg262_1 = None
        add_160 = torch.ops.aten.add.Tensor(arg264_1, 1e-05);  arg264_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_160);  add_160 = None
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
        add_161 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_531);  mul_125 = unsqueeze_531 = None
        neg_41 = torch.ops.aten.neg.default(add_161)
        exp_41 = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_162 = torch.ops.aten.add.Tensor(exp_41, 1);  exp_41 = None
        div_41 = torch.ops.aten.div.Tensor(add_161, add_162);  add_161 = add_162 = None
        convolution_42 = torch.ops.aten.convolution.default(div_41, arg267_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_41 = arg267_1 = None
        add_163 = torch.ops.aten.add.Tensor(arg269_1, 1e-05);  arg269_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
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
        add_164 = torch.ops.aten.add.Tensor(mul_127, unsqueeze_539);  mul_127 = unsqueeze_539 = None
        neg_42 = torch.ops.aten.neg.default(add_164)
        exp_42 = torch.ops.aten.exp.default(neg_42);  neg_42 = None
        add_165 = torch.ops.aten.add.Tensor(exp_42, 1);  exp_42 = None
        div_42 = torch.ops.aten.div.Tensor(add_164, add_165);  add_164 = add_165 = None
        mean_14 = torch.ops.aten.mean.dim(div_42, [-1, -2], True)
        view_84 = torch.ops.aten.view.default(mean_14, [1, 672]);  mean_14 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(view_84, 1);  view_84 = None
        view_85 = torch.ops.aten.view.default(arg272_1, [28, 672]);  arg272_1 = None
        mul_128 = torch.ops.aten.mul.Tensor(unsqueeze_540, view_85);  unsqueeze_540 = view_85 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_128, [-1]);  mul_128 = None
        add_166 = torch.ops.aten.add.Tensor(sum_29, arg273_1);  sum_29 = arg273_1 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(add_166, 2);  add_166 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(unsqueeze_541, 3);  unsqueeze_541 = None
        neg_43 = torch.ops.aten.neg.default(unsqueeze_542)
        exp_43 = torch.ops.aten.exp.default(neg_43);  neg_43 = None
        add_167 = torch.ops.aten.add.Tensor(exp_43, 1);  exp_43 = None
        div_43 = torch.ops.aten.div.Tensor(unsqueeze_542, add_167);  unsqueeze_542 = add_167 = None
        squeeze_28 = torch.ops.aten.squeeze.dim(div_43, 3);  div_43 = None
        squeeze_29 = torch.ops.aten.squeeze.dim(squeeze_28, 2);  squeeze_28 = None
        view_88 = torch.ops.aten.view.default(arg274_1, [672, 28]);  arg274_1 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(squeeze_29, 2);  squeeze_29 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(unsqueeze_549, 3);  unsqueeze_549 = None
        view_89 = torch.ops.aten.view.default(unsqueeze_550, [1, 28]);  unsqueeze_550 = None
        unsqueeze_551 = torch.ops.aten.unsqueeze.default(view_89, 1);  view_89 = None
        mul_129 = torch.ops.aten.mul.Tensor(unsqueeze_551, view_88);  unsqueeze_551 = view_88 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(mul_129, [-1]);  mul_129 = None
        add_168 = torch.ops.aten.add.Tensor(sum_30, arg275_1);  sum_30 = arg275_1 = None
        unsqueeze_552 = torch.ops.aten.unsqueeze.default(add_168, 2);  add_168 = None
        unsqueeze_553 = torch.ops.aten.unsqueeze.default(unsqueeze_552, 3);  unsqueeze_552 = None
        sigmoid_14 = torch.ops.aten.sigmoid.default(unsqueeze_553);  unsqueeze_553 = None
        mul_130 = torch.ops.aten.mul.Tensor(sigmoid_14, div_42);  sigmoid_14 = div_42 = None
        convolution_43 = torch.ops.aten.convolution.default(mul_130, arg276_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_130 = arg276_1 = None
        add_169 = torch.ops.aten.add.Tensor(arg278_1, 1e-05);  arg278_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_169);  add_169 = None
        unsqueeze_554 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_555 = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        unsqueeze_556 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_557 = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_555);  convolution_43 = unsqueeze_555 = None
        mul_131 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_557);  sub_43 = unsqueeze_557 = None
        unsqueeze_558 = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        mul_132 = torch.ops.aten.mul.Tensor(mul_131, unsqueeze_559);  mul_131 = unsqueeze_559 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(arg280_1, -1);  arg280_1 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        add_170 = torch.ops.aten.add.Tensor(mul_132, unsqueeze_561);  mul_132 = unsqueeze_561 = None
        add_171 = torch.ops.aten.add.Tensor(add_170, add_159);  add_170 = add_159 = None
        convolution_44 = torch.ops.aten.convolution.default(add_171, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg281_1 = None
        add_172 = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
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
        add_173 = torch.ops.aten.add.Tensor(mul_134, unsqueeze_569);  mul_134 = unsqueeze_569 = None
        neg_44 = torch.ops.aten.neg.default(add_173)
        exp_44 = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_174 = torch.ops.aten.add.Tensor(exp_44, 1);  exp_44 = None
        div_44 = torch.ops.aten.div.Tensor(add_173, add_174);  add_173 = add_174 = None
        convolution_45 = torch.ops.aten.convolution.default(div_44, arg286_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_44 = arg286_1 = None
        add_175 = torch.ops.aten.add.Tensor(arg288_1, 1e-05);  arg288_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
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
        add_176 = torch.ops.aten.add.Tensor(mul_136, unsqueeze_577);  mul_136 = unsqueeze_577 = None
        neg_45 = torch.ops.aten.neg.default(add_176)
        exp_45 = torch.ops.aten.exp.default(neg_45);  neg_45 = None
        add_177 = torch.ops.aten.add.Tensor(exp_45, 1);  exp_45 = None
        div_45 = torch.ops.aten.div.Tensor(add_176, add_177);  add_176 = add_177 = None
        mean_15 = torch.ops.aten.mean.dim(div_45, [-1, -2], True)
        view_90 = torch.ops.aten.view.default(mean_15, [1, 672]);  mean_15 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(view_90, 1);  view_90 = None
        view_91 = torch.ops.aten.view.default(arg291_1, [28, 672]);  arg291_1 = None
        mul_137 = torch.ops.aten.mul.Tensor(unsqueeze_578, view_91);  unsqueeze_578 = view_91 = None
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_137, [-1]);  mul_137 = None
        add_178 = torch.ops.aten.add.Tensor(sum_31, arg292_1);  sum_31 = arg292_1 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(add_178, 2);  add_178 = None
        unsqueeze_580 = torch.ops.aten.unsqueeze.default(unsqueeze_579, 3);  unsqueeze_579 = None
        neg_46 = torch.ops.aten.neg.default(unsqueeze_580)
        exp_46 = torch.ops.aten.exp.default(neg_46);  neg_46 = None
        add_179 = torch.ops.aten.add.Tensor(exp_46, 1);  exp_46 = None
        div_46 = torch.ops.aten.div.Tensor(unsqueeze_580, add_179);  unsqueeze_580 = add_179 = None
        squeeze_30 = torch.ops.aten.squeeze.dim(div_46, 3);  div_46 = None
        squeeze_31 = torch.ops.aten.squeeze.dim(squeeze_30, 2);  squeeze_30 = None
        view_94 = torch.ops.aten.view.default(arg293_1, [672, 28]);  arg293_1 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(squeeze_31, 2);  squeeze_31 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(unsqueeze_587, 3);  unsqueeze_587 = None
        view_95 = torch.ops.aten.view.default(unsqueeze_588, [1, 28]);  unsqueeze_588 = None
        unsqueeze_589 = torch.ops.aten.unsqueeze.default(view_95, 1);  view_95 = None
        mul_138 = torch.ops.aten.mul.Tensor(unsqueeze_589, view_94);  unsqueeze_589 = view_94 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_138, [-1]);  mul_138 = None
        add_180 = torch.ops.aten.add.Tensor(sum_32, arg294_1);  sum_32 = arg294_1 = None
        unsqueeze_590 = torch.ops.aten.unsqueeze.default(add_180, 2);  add_180 = None
        unsqueeze_591 = torch.ops.aten.unsqueeze.default(unsqueeze_590, 3);  unsqueeze_590 = None
        sigmoid_15 = torch.ops.aten.sigmoid.default(unsqueeze_591);  unsqueeze_591 = None
        mul_139 = torch.ops.aten.mul.Tensor(sigmoid_15, div_45);  sigmoid_15 = div_45 = None
        convolution_46 = torch.ops.aten.convolution.default(mul_139, arg295_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_139 = arg295_1 = None
        add_181 = torch.ops.aten.add.Tensor(arg297_1, 1e-05);  arg297_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        unsqueeze_592 = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_593 = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        unsqueeze_594 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_593);  convolution_46 = unsqueeze_593 = None
        mul_140 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_595);  sub_46 = unsqueeze_595 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        mul_141 = torch.ops.aten.mul.Tensor(mul_140, unsqueeze_597);  mul_140 = unsqueeze_597 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(arg299_1, -1);  arg299_1 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        add_182 = torch.ops.aten.add.Tensor(mul_141, unsqueeze_599);  mul_141 = unsqueeze_599 = None
        add_183 = torch.ops.aten.add.Tensor(add_182, add_171);  add_182 = add_171 = None
        convolution_47 = torch.ops.aten.convolution.default(add_183, arg300_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_183 = arg300_1 = None
        add_184 = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_184);  add_184 = None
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
        add_185 = torch.ops.aten.add.Tensor(mul_143, unsqueeze_607);  mul_143 = unsqueeze_607 = None
        neg_47 = torch.ops.aten.neg.default(add_185)
        exp_47 = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_186 = torch.ops.aten.add.Tensor(exp_47, 1);  exp_47 = None
        div_47 = torch.ops.aten.div.Tensor(add_185, add_186);  add_185 = add_186 = None
        convolution_48 = torch.ops.aten.convolution.default(div_47, arg305_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  div_47 = arg305_1 = None
        add_187 = torch.ops.aten.add.Tensor(arg307_1, 1e-05);  arg307_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_187);  add_187 = None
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
        add_188 = torch.ops.aten.add.Tensor(mul_145, unsqueeze_615);  mul_145 = unsqueeze_615 = None
        neg_48 = torch.ops.aten.neg.default(add_188)
        exp_48 = torch.ops.aten.exp.default(neg_48);  neg_48 = None
        add_189 = torch.ops.aten.add.Tensor(exp_48, 1);  exp_48 = None
        div_48 = torch.ops.aten.div.Tensor(add_188, add_189);  add_188 = add_189 = None
        mean_16 = torch.ops.aten.mean.dim(div_48, [-1, -2], True)
        view_96 = torch.ops.aten.view.default(mean_16, [1, 672]);  mean_16 = None
        unsqueeze_616 = torch.ops.aten.unsqueeze.default(view_96, 1);  view_96 = None
        view_97 = torch.ops.aten.view.default(arg310_1, [28, 672]);  arg310_1 = None
        mul_146 = torch.ops.aten.mul.Tensor(unsqueeze_616, view_97);  unsqueeze_616 = view_97 = None
        sum_33 = torch.ops.aten.sum.dim_IntList(mul_146, [-1]);  mul_146 = None
        add_190 = torch.ops.aten.add.Tensor(sum_33, arg311_1);  sum_33 = arg311_1 = None
        unsqueeze_617 = torch.ops.aten.unsqueeze.default(add_190, 2);  add_190 = None
        unsqueeze_618 = torch.ops.aten.unsqueeze.default(unsqueeze_617, 3);  unsqueeze_617 = None
        neg_49 = torch.ops.aten.neg.default(unsqueeze_618)
        exp_49 = torch.ops.aten.exp.default(neg_49);  neg_49 = None
        add_191 = torch.ops.aten.add.Tensor(exp_49, 1);  exp_49 = None
        div_49 = torch.ops.aten.div.Tensor(unsqueeze_618, add_191);  unsqueeze_618 = add_191 = None
        squeeze_32 = torch.ops.aten.squeeze.dim(div_49, 3);  div_49 = None
        squeeze_33 = torch.ops.aten.squeeze.dim(squeeze_32, 2);  squeeze_32 = None
        view_100 = torch.ops.aten.view.default(arg312_1, [672, 28]);  arg312_1 = None
        unsqueeze_625 = torch.ops.aten.unsqueeze.default(squeeze_33, 2);  squeeze_33 = None
        unsqueeze_626 = torch.ops.aten.unsqueeze.default(unsqueeze_625, 3);  unsqueeze_625 = None
        view_101 = torch.ops.aten.view.default(unsqueeze_626, [1, 28]);  unsqueeze_626 = None
        unsqueeze_627 = torch.ops.aten.unsqueeze.default(view_101, 1);  view_101 = None
        mul_147 = torch.ops.aten.mul.Tensor(unsqueeze_627, view_100);  unsqueeze_627 = view_100 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(mul_147, [-1]);  mul_147 = None
        add_192 = torch.ops.aten.add.Tensor(sum_34, arg313_1);  sum_34 = arg313_1 = None
        unsqueeze_628 = torch.ops.aten.unsqueeze.default(add_192, 2);  add_192 = None
        unsqueeze_629 = torch.ops.aten.unsqueeze.default(unsqueeze_628, 3);  unsqueeze_628 = None
        sigmoid_16 = torch.ops.aten.sigmoid.default(unsqueeze_629);  unsqueeze_629 = None
        mul_148 = torch.ops.aten.mul.Tensor(sigmoid_16, div_48);  sigmoid_16 = div_48 = None
        convolution_49 = torch.ops.aten.convolution.default(mul_148, arg314_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_148 = arg314_1 = None
        add_193 = torch.ops.aten.add.Tensor(arg316_1, 1e-05);  arg316_1 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_193);  add_193 = None
        unsqueeze_630 = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_631 = torch.ops.aten.unsqueeze.default(unsqueeze_630, -1);  unsqueeze_630 = None
        unsqueeze_632 = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_633 = torch.ops.aten.unsqueeze.default(unsqueeze_632, -1);  unsqueeze_632 = None
        sub_49 = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_631);  convolution_49 = unsqueeze_631 = None
        mul_149 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_633);  sub_49 = unsqueeze_633 = None
        unsqueeze_634 = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_635 = torch.ops.aten.unsqueeze.default(unsqueeze_634, -1);  unsqueeze_634 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_149, unsqueeze_635);  mul_149 = unsqueeze_635 = None
        unsqueeze_636 = torch.ops.aten.unsqueeze.default(arg318_1, -1);  arg318_1 = None
        unsqueeze_637 = torch.ops.aten.unsqueeze.default(unsqueeze_636, -1);  unsqueeze_636 = None
        add_194 = torch.ops.aten.add.Tensor(mul_150, unsqueeze_637);  mul_150 = unsqueeze_637 = None
        convolution_50 = torch.ops.aten.convolution.default(add_194, arg319_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg319_1 = None
        add_195 = torch.ops.aten.add.Tensor(arg321_1, 1e-05);  arg321_1 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_638 = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_639 = torch.ops.aten.unsqueeze.default(unsqueeze_638, -1);  unsqueeze_638 = None
        unsqueeze_640 = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_641 = torch.ops.aten.unsqueeze.default(unsqueeze_640, -1);  unsqueeze_640 = None
        sub_50 = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_639);  convolution_50 = unsqueeze_639 = None
        mul_151 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_641);  sub_50 = unsqueeze_641 = None
        unsqueeze_642 = torch.ops.aten.unsqueeze.default(arg322_1, -1);  arg322_1 = None
        unsqueeze_643 = torch.ops.aten.unsqueeze.default(unsqueeze_642, -1);  unsqueeze_642 = None
        mul_152 = torch.ops.aten.mul.Tensor(mul_151, unsqueeze_643);  mul_151 = unsqueeze_643 = None
        unsqueeze_644 = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_645 = torch.ops.aten.unsqueeze.default(unsqueeze_644, -1);  unsqueeze_644 = None
        add_196 = torch.ops.aten.add.Tensor(mul_152, unsqueeze_645);  mul_152 = unsqueeze_645 = None
        neg_50 = torch.ops.aten.neg.default(add_196)
        exp_50 = torch.ops.aten.exp.default(neg_50);  neg_50 = None
        add_197 = torch.ops.aten.add.Tensor(exp_50, 1);  exp_50 = None
        div_50 = torch.ops.aten.div.Tensor(add_196, add_197);  add_196 = add_197 = None
        convolution_51 = torch.ops.aten.convolution.default(div_50, arg324_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_50 = arg324_1 = None
        add_198 = torch.ops.aten.add.Tensor(arg326_1, 1e-05);  arg326_1 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_198);  add_198 = None
        unsqueeze_646 = torch.ops.aten.unsqueeze.default(arg325_1, -1);  arg325_1 = None
        unsqueeze_647 = torch.ops.aten.unsqueeze.default(unsqueeze_646, -1);  unsqueeze_646 = None
        unsqueeze_648 = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_649 = torch.ops.aten.unsqueeze.default(unsqueeze_648, -1);  unsqueeze_648 = None
        sub_51 = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_647);  convolution_51 = unsqueeze_647 = None
        mul_153 = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_649);  sub_51 = unsqueeze_649 = None
        unsqueeze_650 = torch.ops.aten.unsqueeze.default(arg327_1, -1);  arg327_1 = None
        unsqueeze_651 = torch.ops.aten.unsqueeze.default(unsqueeze_650, -1);  unsqueeze_650 = None
        mul_154 = torch.ops.aten.mul.Tensor(mul_153, unsqueeze_651);  mul_153 = unsqueeze_651 = None
        unsqueeze_652 = torch.ops.aten.unsqueeze.default(arg328_1, -1);  arg328_1 = None
        unsqueeze_653 = torch.ops.aten.unsqueeze.default(unsqueeze_652, -1);  unsqueeze_652 = None
        add_199 = torch.ops.aten.add.Tensor(mul_154, unsqueeze_653);  mul_154 = unsqueeze_653 = None
        neg_51 = torch.ops.aten.neg.default(add_199)
        exp_51 = torch.ops.aten.exp.default(neg_51);  neg_51 = None
        add_200 = torch.ops.aten.add.Tensor(exp_51, 1);  exp_51 = None
        div_51 = torch.ops.aten.div.Tensor(add_199, add_200);  add_199 = add_200 = None
        mean_17 = torch.ops.aten.mean.dim(div_51, [-1, -2], True)
        view_102 = torch.ops.aten.view.default(mean_17, [1, 1152]);  mean_17 = None
        unsqueeze_654 = torch.ops.aten.unsqueeze.default(view_102, 1);  view_102 = None
        view_103 = torch.ops.aten.view.default(arg329_1, [48, 1152]);  arg329_1 = None
        mul_155 = torch.ops.aten.mul.Tensor(unsqueeze_654, view_103);  unsqueeze_654 = view_103 = None
        sum_35 = torch.ops.aten.sum.dim_IntList(mul_155, [-1]);  mul_155 = None
        add_201 = torch.ops.aten.add.Tensor(sum_35, arg330_1);  sum_35 = arg330_1 = None
        unsqueeze_655 = torch.ops.aten.unsqueeze.default(add_201, 2);  add_201 = None
        unsqueeze_656 = torch.ops.aten.unsqueeze.default(unsqueeze_655, 3);  unsqueeze_655 = None
        neg_52 = torch.ops.aten.neg.default(unsqueeze_656)
        exp_52 = torch.ops.aten.exp.default(neg_52);  neg_52 = None
        add_202 = torch.ops.aten.add.Tensor(exp_52, 1);  exp_52 = None
        div_52 = torch.ops.aten.div.Tensor(unsqueeze_656, add_202);  unsqueeze_656 = add_202 = None
        squeeze_34 = torch.ops.aten.squeeze.dim(div_52, 3);  div_52 = None
        squeeze_35 = torch.ops.aten.squeeze.dim(squeeze_34, 2);  squeeze_34 = None
        view_106 = torch.ops.aten.view.default(arg331_1, [1152, 48]);  arg331_1 = None
        unsqueeze_663 = torch.ops.aten.unsqueeze.default(squeeze_35, 2);  squeeze_35 = None
        unsqueeze_664 = torch.ops.aten.unsqueeze.default(unsqueeze_663, 3);  unsqueeze_663 = None
        view_107 = torch.ops.aten.view.default(unsqueeze_664, [1, 48]);  unsqueeze_664 = None
        unsqueeze_665 = torch.ops.aten.unsqueeze.default(view_107, 1);  view_107 = None
        mul_156 = torch.ops.aten.mul.Tensor(unsqueeze_665, view_106);  unsqueeze_665 = view_106 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(mul_156, [-1]);  mul_156 = None
        add_203 = torch.ops.aten.add.Tensor(sum_36, arg332_1);  sum_36 = arg332_1 = None
        unsqueeze_666 = torch.ops.aten.unsqueeze.default(add_203, 2);  add_203 = None
        unsqueeze_667 = torch.ops.aten.unsqueeze.default(unsqueeze_666, 3);  unsqueeze_666 = None
        sigmoid_17 = torch.ops.aten.sigmoid.default(unsqueeze_667);  unsqueeze_667 = None
        mul_157 = torch.ops.aten.mul.Tensor(sigmoid_17, div_51);  sigmoid_17 = div_51 = None
        convolution_52 = torch.ops.aten.convolution.default(mul_157, arg333_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_157 = arg333_1 = None
        add_204 = torch.ops.aten.add.Tensor(arg335_1, 1e-05);  arg335_1 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        unsqueeze_668 = torch.ops.aten.unsqueeze.default(arg334_1, -1);  arg334_1 = None
        unsqueeze_669 = torch.ops.aten.unsqueeze.default(unsqueeze_668, -1);  unsqueeze_668 = None
        unsqueeze_670 = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_671 = torch.ops.aten.unsqueeze.default(unsqueeze_670, -1);  unsqueeze_670 = None
        sub_52 = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_669);  convolution_52 = unsqueeze_669 = None
        mul_158 = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_671);  sub_52 = unsqueeze_671 = None
        unsqueeze_672 = torch.ops.aten.unsqueeze.default(arg336_1, -1);  arg336_1 = None
        unsqueeze_673 = torch.ops.aten.unsqueeze.default(unsqueeze_672, -1);  unsqueeze_672 = None
        mul_159 = torch.ops.aten.mul.Tensor(mul_158, unsqueeze_673);  mul_158 = unsqueeze_673 = None
        unsqueeze_674 = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_675 = torch.ops.aten.unsqueeze.default(unsqueeze_674, -1);  unsqueeze_674 = None
        add_205 = torch.ops.aten.add.Tensor(mul_159, unsqueeze_675);  mul_159 = unsqueeze_675 = None
        add_206 = torch.ops.aten.add.Tensor(add_205, add_194);  add_205 = add_194 = None
        convolution_53 = torch.ops.aten.convolution.default(add_206, arg338_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg338_1 = None
        add_207 = torch.ops.aten.add.Tensor(arg340_1, 1e-05);  arg340_1 = None
        rsqrt_53 = torch.ops.aten.rsqrt.default(add_207);  add_207 = None
        unsqueeze_676 = torch.ops.aten.unsqueeze.default(arg339_1, -1);  arg339_1 = None
        unsqueeze_677 = torch.ops.aten.unsqueeze.default(unsqueeze_676, -1);  unsqueeze_676 = None
        unsqueeze_678 = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_679 = torch.ops.aten.unsqueeze.default(unsqueeze_678, -1);  unsqueeze_678 = None
        sub_53 = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_677);  convolution_53 = unsqueeze_677 = None
        mul_160 = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_679);  sub_53 = unsqueeze_679 = None
        unsqueeze_680 = torch.ops.aten.unsqueeze.default(arg341_1, -1);  arg341_1 = None
        unsqueeze_681 = torch.ops.aten.unsqueeze.default(unsqueeze_680, -1);  unsqueeze_680 = None
        mul_161 = torch.ops.aten.mul.Tensor(mul_160, unsqueeze_681);  mul_160 = unsqueeze_681 = None
        unsqueeze_682 = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_683 = torch.ops.aten.unsqueeze.default(unsqueeze_682, -1);  unsqueeze_682 = None
        add_208 = torch.ops.aten.add.Tensor(mul_161, unsqueeze_683);  mul_161 = unsqueeze_683 = None
        neg_53 = torch.ops.aten.neg.default(add_208)
        exp_53 = torch.ops.aten.exp.default(neg_53);  neg_53 = None
        add_209 = torch.ops.aten.add.Tensor(exp_53, 1);  exp_53 = None
        div_53 = torch.ops.aten.div.Tensor(add_208, add_209);  add_208 = add_209 = None
        convolution_54 = torch.ops.aten.convolution.default(div_53, arg343_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_53 = arg343_1 = None
        add_210 = torch.ops.aten.add.Tensor(arg345_1, 1e-05);  arg345_1 = None
        rsqrt_54 = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        unsqueeze_684 = torch.ops.aten.unsqueeze.default(arg344_1, -1);  arg344_1 = None
        unsqueeze_685 = torch.ops.aten.unsqueeze.default(unsqueeze_684, -1);  unsqueeze_684 = None
        unsqueeze_686 = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_687 = torch.ops.aten.unsqueeze.default(unsqueeze_686, -1);  unsqueeze_686 = None
        sub_54 = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_685);  convolution_54 = unsqueeze_685 = None
        mul_162 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_687);  sub_54 = unsqueeze_687 = None
        unsqueeze_688 = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_689 = torch.ops.aten.unsqueeze.default(unsqueeze_688, -1);  unsqueeze_688 = None
        mul_163 = torch.ops.aten.mul.Tensor(mul_162, unsqueeze_689);  mul_162 = unsqueeze_689 = None
        unsqueeze_690 = torch.ops.aten.unsqueeze.default(arg347_1, -1);  arg347_1 = None
        unsqueeze_691 = torch.ops.aten.unsqueeze.default(unsqueeze_690, -1);  unsqueeze_690 = None
        add_211 = torch.ops.aten.add.Tensor(mul_163, unsqueeze_691);  mul_163 = unsqueeze_691 = None
        neg_54 = torch.ops.aten.neg.default(add_211)
        exp_54 = torch.ops.aten.exp.default(neg_54);  neg_54 = None
        add_212 = torch.ops.aten.add.Tensor(exp_54, 1);  exp_54 = None
        div_54 = torch.ops.aten.div.Tensor(add_211, add_212);  add_211 = add_212 = None
        mean_18 = torch.ops.aten.mean.dim(div_54, [-1, -2], True)
        view_108 = torch.ops.aten.view.default(mean_18, [1, 1152]);  mean_18 = None
        unsqueeze_692 = torch.ops.aten.unsqueeze.default(view_108, 1);  view_108 = None
        view_109 = torch.ops.aten.view.default(arg348_1, [48, 1152]);  arg348_1 = None
        mul_164 = torch.ops.aten.mul.Tensor(unsqueeze_692, view_109);  unsqueeze_692 = view_109 = None
        sum_37 = torch.ops.aten.sum.dim_IntList(mul_164, [-1]);  mul_164 = None
        add_213 = torch.ops.aten.add.Tensor(sum_37, arg349_1);  sum_37 = arg349_1 = None
        unsqueeze_693 = torch.ops.aten.unsqueeze.default(add_213, 2);  add_213 = None
        unsqueeze_694 = torch.ops.aten.unsqueeze.default(unsqueeze_693, 3);  unsqueeze_693 = None
        neg_55 = torch.ops.aten.neg.default(unsqueeze_694)
        exp_55 = torch.ops.aten.exp.default(neg_55);  neg_55 = None
        add_214 = torch.ops.aten.add.Tensor(exp_55, 1);  exp_55 = None
        div_55 = torch.ops.aten.div.Tensor(unsqueeze_694, add_214);  unsqueeze_694 = add_214 = None
        squeeze_36 = torch.ops.aten.squeeze.dim(div_55, 3);  div_55 = None
        squeeze_37 = torch.ops.aten.squeeze.dim(squeeze_36, 2);  squeeze_36 = None
        view_112 = torch.ops.aten.view.default(arg350_1, [1152, 48]);  arg350_1 = None
        unsqueeze_701 = torch.ops.aten.unsqueeze.default(squeeze_37, 2);  squeeze_37 = None
        unsqueeze_702 = torch.ops.aten.unsqueeze.default(unsqueeze_701, 3);  unsqueeze_701 = None
        view_113 = torch.ops.aten.view.default(unsqueeze_702, [1, 48]);  unsqueeze_702 = None
        unsqueeze_703 = torch.ops.aten.unsqueeze.default(view_113, 1);  view_113 = None
        mul_165 = torch.ops.aten.mul.Tensor(unsqueeze_703, view_112);  unsqueeze_703 = view_112 = None
        sum_38 = torch.ops.aten.sum.dim_IntList(mul_165, [-1]);  mul_165 = None
        add_215 = torch.ops.aten.add.Tensor(sum_38, arg351_1);  sum_38 = arg351_1 = None
        unsqueeze_704 = torch.ops.aten.unsqueeze.default(add_215, 2);  add_215 = None
        unsqueeze_705 = torch.ops.aten.unsqueeze.default(unsqueeze_704, 3);  unsqueeze_704 = None
        sigmoid_18 = torch.ops.aten.sigmoid.default(unsqueeze_705);  unsqueeze_705 = None
        mul_166 = torch.ops.aten.mul.Tensor(sigmoid_18, div_54);  sigmoid_18 = div_54 = None
        convolution_55 = torch.ops.aten.convolution.default(mul_166, arg352_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_166 = arg352_1 = None
        add_216 = torch.ops.aten.add.Tensor(arg354_1, 1e-05);  arg354_1 = None
        rsqrt_55 = torch.ops.aten.rsqrt.default(add_216);  add_216 = None
        unsqueeze_706 = torch.ops.aten.unsqueeze.default(arg353_1, -1);  arg353_1 = None
        unsqueeze_707 = torch.ops.aten.unsqueeze.default(unsqueeze_706, -1);  unsqueeze_706 = None
        unsqueeze_708 = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_709 = torch.ops.aten.unsqueeze.default(unsqueeze_708, -1);  unsqueeze_708 = None
        sub_55 = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_707);  convolution_55 = unsqueeze_707 = None
        mul_167 = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_709);  sub_55 = unsqueeze_709 = None
        unsqueeze_710 = torch.ops.aten.unsqueeze.default(arg355_1, -1);  arg355_1 = None
        unsqueeze_711 = torch.ops.aten.unsqueeze.default(unsqueeze_710, -1);  unsqueeze_710 = None
        mul_168 = torch.ops.aten.mul.Tensor(mul_167, unsqueeze_711);  mul_167 = unsqueeze_711 = None
        unsqueeze_712 = torch.ops.aten.unsqueeze.default(arg356_1, -1);  arg356_1 = None
        unsqueeze_713 = torch.ops.aten.unsqueeze.default(unsqueeze_712, -1);  unsqueeze_712 = None
        add_217 = torch.ops.aten.add.Tensor(mul_168, unsqueeze_713);  mul_168 = unsqueeze_713 = None
        add_218 = torch.ops.aten.add.Tensor(add_217, add_206);  add_217 = add_206 = None
        convolution_56 = torch.ops.aten.convolution.default(add_218, arg357_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg357_1 = None
        add_219 = torch.ops.aten.add.Tensor(arg359_1, 1e-05);  arg359_1 = None
        rsqrt_56 = torch.ops.aten.rsqrt.default(add_219);  add_219 = None
        unsqueeze_714 = torch.ops.aten.unsqueeze.default(arg358_1, -1);  arg358_1 = None
        unsqueeze_715 = torch.ops.aten.unsqueeze.default(unsqueeze_714, -1);  unsqueeze_714 = None
        unsqueeze_716 = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_717 = torch.ops.aten.unsqueeze.default(unsqueeze_716, -1);  unsqueeze_716 = None
        sub_56 = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_715);  convolution_56 = unsqueeze_715 = None
        mul_169 = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_717);  sub_56 = unsqueeze_717 = None
        unsqueeze_718 = torch.ops.aten.unsqueeze.default(arg360_1, -1);  arg360_1 = None
        unsqueeze_719 = torch.ops.aten.unsqueeze.default(unsqueeze_718, -1);  unsqueeze_718 = None
        mul_170 = torch.ops.aten.mul.Tensor(mul_169, unsqueeze_719);  mul_169 = unsqueeze_719 = None
        unsqueeze_720 = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_721 = torch.ops.aten.unsqueeze.default(unsqueeze_720, -1);  unsqueeze_720 = None
        add_220 = torch.ops.aten.add.Tensor(mul_170, unsqueeze_721);  mul_170 = unsqueeze_721 = None
        neg_56 = torch.ops.aten.neg.default(add_220)
        exp_56 = torch.ops.aten.exp.default(neg_56);  neg_56 = None
        add_221 = torch.ops.aten.add.Tensor(exp_56, 1);  exp_56 = None
        div_56 = torch.ops.aten.div.Tensor(add_220, add_221);  add_220 = add_221 = None
        convolution_57 = torch.ops.aten.convolution.default(div_56, arg362_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_56 = arg362_1 = None
        add_222 = torch.ops.aten.add.Tensor(arg364_1, 1e-05);  arg364_1 = None
        rsqrt_57 = torch.ops.aten.rsqrt.default(add_222);  add_222 = None
        unsqueeze_722 = torch.ops.aten.unsqueeze.default(arg363_1, -1);  arg363_1 = None
        unsqueeze_723 = torch.ops.aten.unsqueeze.default(unsqueeze_722, -1);  unsqueeze_722 = None
        unsqueeze_724 = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_725 = torch.ops.aten.unsqueeze.default(unsqueeze_724, -1);  unsqueeze_724 = None
        sub_57 = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_723);  convolution_57 = unsqueeze_723 = None
        mul_171 = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_725);  sub_57 = unsqueeze_725 = None
        unsqueeze_726 = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_727 = torch.ops.aten.unsqueeze.default(unsqueeze_726, -1);  unsqueeze_726 = None
        mul_172 = torch.ops.aten.mul.Tensor(mul_171, unsqueeze_727);  mul_171 = unsqueeze_727 = None
        unsqueeze_728 = torch.ops.aten.unsqueeze.default(arg366_1, -1);  arg366_1 = None
        unsqueeze_729 = torch.ops.aten.unsqueeze.default(unsqueeze_728, -1);  unsqueeze_728 = None
        add_223 = torch.ops.aten.add.Tensor(mul_172, unsqueeze_729);  mul_172 = unsqueeze_729 = None
        neg_57 = torch.ops.aten.neg.default(add_223)
        exp_57 = torch.ops.aten.exp.default(neg_57);  neg_57 = None
        add_224 = torch.ops.aten.add.Tensor(exp_57, 1);  exp_57 = None
        div_57 = torch.ops.aten.div.Tensor(add_223, add_224);  add_223 = add_224 = None
        mean_19 = torch.ops.aten.mean.dim(div_57, [-1, -2], True)
        view_114 = torch.ops.aten.view.default(mean_19, [1, 1152]);  mean_19 = None
        unsqueeze_730 = torch.ops.aten.unsqueeze.default(view_114, 1);  view_114 = None
        view_115 = torch.ops.aten.view.default(arg367_1, [48, 1152]);  arg367_1 = None
        mul_173 = torch.ops.aten.mul.Tensor(unsqueeze_730, view_115);  unsqueeze_730 = view_115 = None
        sum_39 = torch.ops.aten.sum.dim_IntList(mul_173, [-1]);  mul_173 = None
        add_225 = torch.ops.aten.add.Tensor(sum_39, arg368_1);  sum_39 = arg368_1 = None
        unsqueeze_731 = torch.ops.aten.unsqueeze.default(add_225, 2);  add_225 = None
        unsqueeze_732 = torch.ops.aten.unsqueeze.default(unsqueeze_731, 3);  unsqueeze_731 = None
        neg_58 = torch.ops.aten.neg.default(unsqueeze_732)
        exp_58 = torch.ops.aten.exp.default(neg_58);  neg_58 = None
        add_226 = torch.ops.aten.add.Tensor(exp_58, 1);  exp_58 = None
        div_58 = torch.ops.aten.div.Tensor(unsqueeze_732, add_226);  unsqueeze_732 = add_226 = None
        squeeze_38 = torch.ops.aten.squeeze.dim(div_58, 3);  div_58 = None
        squeeze_39 = torch.ops.aten.squeeze.dim(squeeze_38, 2);  squeeze_38 = None
        view_118 = torch.ops.aten.view.default(arg369_1, [1152, 48]);  arg369_1 = None
        unsqueeze_739 = torch.ops.aten.unsqueeze.default(squeeze_39, 2);  squeeze_39 = None
        unsqueeze_740 = torch.ops.aten.unsqueeze.default(unsqueeze_739, 3);  unsqueeze_739 = None
        view_119 = torch.ops.aten.view.default(unsqueeze_740, [1, 48]);  unsqueeze_740 = None
        unsqueeze_741 = torch.ops.aten.unsqueeze.default(view_119, 1);  view_119 = None
        mul_174 = torch.ops.aten.mul.Tensor(unsqueeze_741, view_118);  unsqueeze_741 = view_118 = None
        sum_40 = torch.ops.aten.sum.dim_IntList(mul_174, [-1]);  mul_174 = None
        add_227 = torch.ops.aten.add.Tensor(sum_40, arg370_1);  sum_40 = arg370_1 = None
        unsqueeze_742 = torch.ops.aten.unsqueeze.default(add_227, 2);  add_227 = None
        unsqueeze_743 = torch.ops.aten.unsqueeze.default(unsqueeze_742, 3);  unsqueeze_742 = None
        sigmoid_19 = torch.ops.aten.sigmoid.default(unsqueeze_743);  unsqueeze_743 = None
        mul_175 = torch.ops.aten.mul.Tensor(sigmoid_19, div_57);  sigmoid_19 = div_57 = None
        convolution_58 = torch.ops.aten.convolution.default(mul_175, arg371_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_175 = arg371_1 = None
        add_228 = torch.ops.aten.add.Tensor(arg373_1, 1e-05);  arg373_1 = None
        rsqrt_58 = torch.ops.aten.rsqrt.default(add_228);  add_228 = None
        unsqueeze_744 = torch.ops.aten.unsqueeze.default(arg372_1, -1);  arg372_1 = None
        unsqueeze_745 = torch.ops.aten.unsqueeze.default(unsqueeze_744, -1);  unsqueeze_744 = None
        unsqueeze_746 = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_747 = torch.ops.aten.unsqueeze.default(unsqueeze_746, -1);  unsqueeze_746 = None
        sub_58 = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_745);  convolution_58 = unsqueeze_745 = None
        mul_176 = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_747);  sub_58 = unsqueeze_747 = None
        unsqueeze_748 = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_749 = torch.ops.aten.unsqueeze.default(unsqueeze_748, -1);  unsqueeze_748 = None
        mul_177 = torch.ops.aten.mul.Tensor(mul_176, unsqueeze_749);  mul_176 = unsqueeze_749 = None
        unsqueeze_750 = torch.ops.aten.unsqueeze.default(arg375_1, -1);  arg375_1 = None
        unsqueeze_751 = torch.ops.aten.unsqueeze.default(unsqueeze_750, -1);  unsqueeze_750 = None
        add_229 = torch.ops.aten.add.Tensor(mul_177, unsqueeze_751);  mul_177 = unsqueeze_751 = None
        add_230 = torch.ops.aten.add.Tensor(add_229, add_218);  add_229 = add_218 = None
        convolution_59 = torch.ops.aten.convolution.default(add_230, arg376_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg376_1 = None
        add_231 = torch.ops.aten.add.Tensor(arg378_1, 1e-05);  arg378_1 = None
        rsqrt_59 = torch.ops.aten.rsqrt.default(add_231);  add_231 = None
        unsqueeze_752 = torch.ops.aten.unsqueeze.default(arg377_1, -1);  arg377_1 = None
        unsqueeze_753 = torch.ops.aten.unsqueeze.default(unsqueeze_752, -1);  unsqueeze_752 = None
        unsqueeze_754 = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_755 = torch.ops.aten.unsqueeze.default(unsqueeze_754, -1);  unsqueeze_754 = None
        sub_59 = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_753);  convolution_59 = unsqueeze_753 = None
        mul_178 = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_755);  sub_59 = unsqueeze_755 = None
        unsqueeze_756 = torch.ops.aten.unsqueeze.default(arg379_1, -1);  arg379_1 = None
        unsqueeze_757 = torch.ops.aten.unsqueeze.default(unsqueeze_756, -1);  unsqueeze_756 = None
        mul_179 = torch.ops.aten.mul.Tensor(mul_178, unsqueeze_757);  mul_178 = unsqueeze_757 = None
        unsqueeze_758 = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_759 = torch.ops.aten.unsqueeze.default(unsqueeze_758, -1);  unsqueeze_758 = None
        add_232 = torch.ops.aten.add.Tensor(mul_179, unsqueeze_759);  mul_179 = unsqueeze_759 = None
        neg_59 = torch.ops.aten.neg.default(add_232)
        exp_59 = torch.ops.aten.exp.default(neg_59);  neg_59 = None
        add_233 = torch.ops.aten.add.Tensor(exp_59, 1);  exp_59 = None
        div_59 = torch.ops.aten.div.Tensor(add_232, add_233);  add_232 = add_233 = None
        convolution_60 = torch.ops.aten.convolution.default(div_59, arg381_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_59 = arg381_1 = None
        add_234 = torch.ops.aten.add.Tensor(arg383_1, 1e-05);  arg383_1 = None
        rsqrt_60 = torch.ops.aten.rsqrt.default(add_234);  add_234 = None
        unsqueeze_760 = torch.ops.aten.unsqueeze.default(arg382_1, -1);  arg382_1 = None
        unsqueeze_761 = torch.ops.aten.unsqueeze.default(unsqueeze_760, -1);  unsqueeze_760 = None
        unsqueeze_762 = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_763 = torch.ops.aten.unsqueeze.default(unsqueeze_762, -1);  unsqueeze_762 = None
        sub_60 = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_761);  convolution_60 = unsqueeze_761 = None
        mul_180 = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_763);  sub_60 = unsqueeze_763 = None
        unsqueeze_764 = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_765 = torch.ops.aten.unsqueeze.default(unsqueeze_764, -1);  unsqueeze_764 = None
        mul_181 = torch.ops.aten.mul.Tensor(mul_180, unsqueeze_765);  mul_180 = unsqueeze_765 = None
        unsqueeze_766 = torch.ops.aten.unsqueeze.default(arg385_1, -1);  arg385_1 = None
        unsqueeze_767 = torch.ops.aten.unsqueeze.default(unsqueeze_766, -1);  unsqueeze_766 = None
        add_235 = torch.ops.aten.add.Tensor(mul_181, unsqueeze_767);  mul_181 = unsqueeze_767 = None
        neg_60 = torch.ops.aten.neg.default(add_235)
        exp_60 = torch.ops.aten.exp.default(neg_60);  neg_60 = None
        add_236 = torch.ops.aten.add.Tensor(exp_60, 1);  exp_60 = None
        div_60 = torch.ops.aten.div.Tensor(add_235, add_236);  add_235 = add_236 = None
        mean_20 = torch.ops.aten.mean.dim(div_60, [-1, -2], True)
        view_120 = torch.ops.aten.view.default(mean_20, [1, 1152]);  mean_20 = None
        unsqueeze_768 = torch.ops.aten.unsqueeze.default(view_120, 1);  view_120 = None
        view_121 = torch.ops.aten.view.default(arg386_1, [48, 1152]);  arg386_1 = None
        mul_182 = torch.ops.aten.mul.Tensor(unsqueeze_768, view_121);  unsqueeze_768 = view_121 = None
        sum_41 = torch.ops.aten.sum.dim_IntList(mul_182, [-1]);  mul_182 = None
        add_237 = torch.ops.aten.add.Tensor(sum_41, arg387_1);  sum_41 = arg387_1 = None
        unsqueeze_769 = torch.ops.aten.unsqueeze.default(add_237, 2);  add_237 = None
        unsqueeze_770 = torch.ops.aten.unsqueeze.default(unsqueeze_769, 3);  unsqueeze_769 = None
        neg_61 = torch.ops.aten.neg.default(unsqueeze_770)
        exp_61 = torch.ops.aten.exp.default(neg_61);  neg_61 = None
        add_238 = torch.ops.aten.add.Tensor(exp_61, 1);  exp_61 = None
        div_61 = torch.ops.aten.div.Tensor(unsqueeze_770, add_238);  unsqueeze_770 = add_238 = None
        squeeze_40 = torch.ops.aten.squeeze.dim(div_61, 3);  div_61 = None
        squeeze_41 = torch.ops.aten.squeeze.dim(squeeze_40, 2);  squeeze_40 = None
        view_124 = torch.ops.aten.view.default(arg388_1, [1152, 48]);  arg388_1 = None
        unsqueeze_777 = torch.ops.aten.unsqueeze.default(squeeze_41, 2);  squeeze_41 = None
        unsqueeze_778 = torch.ops.aten.unsqueeze.default(unsqueeze_777, 3);  unsqueeze_777 = None
        view_125 = torch.ops.aten.view.default(unsqueeze_778, [1, 48]);  unsqueeze_778 = None
        unsqueeze_779 = torch.ops.aten.unsqueeze.default(view_125, 1);  view_125 = None
        mul_183 = torch.ops.aten.mul.Tensor(unsqueeze_779, view_124);  unsqueeze_779 = view_124 = None
        sum_42 = torch.ops.aten.sum.dim_IntList(mul_183, [-1]);  mul_183 = None
        add_239 = torch.ops.aten.add.Tensor(sum_42, arg389_1);  sum_42 = arg389_1 = None
        unsqueeze_780 = torch.ops.aten.unsqueeze.default(add_239, 2);  add_239 = None
        unsqueeze_781 = torch.ops.aten.unsqueeze.default(unsqueeze_780, 3);  unsqueeze_780 = None
        sigmoid_20 = torch.ops.aten.sigmoid.default(unsqueeze_781);  unsqueeze_781 = None
        mul_184 = torch.ops.aten.mul.Tensor(sigmoid_20, div_60);  sigmoid_20 = div_60 = None
        convolution_61 = torch.ops.aten.convolution.default(mul_184, arg390_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_184 = arg390_1 = None
        add_240 = torch.ops.aten.add.Tensor(arg392_1, 1e-05);  arg392_1 = None
        rsqrt_61 = torch.ops.aten.rsqrt.default(add_240);  add_240 = None
        unsqueeze_782 = torch.ops.aten.unsqueeze.default(arg391_1, -1);  arg391_1 = None
        unsqueeze_783 = torch.ops.aten.unsqueeze.default(unsqueeze_782, -1);  unsqueeze_782 = None
        unsqueeze_784 = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_785 = torch.ops.aten.unsqueeze.default(unsqueeze_784, -1);  unsqueeze_784 = None
        sub_61 = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_783);  convolution_61 = unsqueeze_783 = None
        mul_185 = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_785);  sub_61 = unsqueeze_785 = None
        unsqueeze_786 = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_787 = torch.ops.aten.unsqueeze.default(unsqueeze_786, -1);  unsqueeze_786 = None
        mul_186 = torch.ops.aten.mul.Tensor(mul_185, unsqueeze_787);  mul_185 = unsqueeze_787 = None
        unsqueeze_788 = torch.ops.aten.unsqueeze.default(arg394_1, -1);  arg394_1 = None
        unsqueeze_789 = torch.ops.aten.unsqueeze.default(unsqueeze_788, -1);  unsqueeze_788 = None
        add_241 = torch.ops.aten.add.Tensor(mul_186, unsqueeze_789);  mul_186 = unsqueeze_789 = None
        add_242 = torch.ops.aten.add.Tensor(add_241, add_230);  add_241 = add_230 = None
        convolution_62 = torch.ops.aten.convolution.default(add_242, arg395_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_242 = arg395_1 = None
        add_243 = torch.ops.aten.add.Tensor(arg397_1, 1e-05);  arg397_1 = None
        rsqrt_62 = torch.ops.aten.rsqrt.default(add_243);  add_243 = None
        unsqueeze_790 = torch.ops.aten.unsqueeze.default(arg396_1, -1);  arg396_1 = None
        unsqueeze_791 = torch.ops.aten.unsqueeze.default(unsqueeze_790, -1);  unsqueeze_790 = None
        unsqueeze_792 = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_793 = torch.ops.aten.unsqueeze.default(unsqueeze_792, -1);  unsqueeze_792 = None
        sub_62 = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_791);  convolution_62 = unsqueeze_791 = None
        mul_187 = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_793);  sub_62 = unsqueeze_793 = None
        unsqueeze_794 = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_795 = torch.ops.aten.unsqueeze.default(unsqueeze_794, -1);  unsqueeze_794 = None
        mul_188 = torch.ops.aten.mul.Tensor(mul_187, unsqueeze_795);  mul_187 = unsqueeze_795 = None
        unsqueeze_796 = torch.ops.aten.unsqueeze.default(arg399_1, -1);  arg399_1 = None
        unsqueeze_797 = torch.ops.aten.unsqueeze.default(unsqueeze_796, -1);  unsqueeze_796 = None
        add_244 = torch.ops.aten.add.Tensor(mul_188, unsqueeze_797);  mul_188 = unsqueeze_797 = None
        neg_62 = torch.ops.aten.neg.default(add_244)
        exp_62 = torch.ops.aten.exp.default(neg_62);  neg_62 = None
        add_245 = torch.ops.aten.add.Tensor(exp_62, 1);  exp_62 = None
        div_62 = torch.ops.aten.div.Tensor(add_244, add_245);  add_244 = add_245 = None
        convolution_63 = torch.ops.aten.convolution.default(div_62, arg400_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1152);  div_62 = arg400_1 = None
        add_246 = torch.ops.aten.add.Tensor(arg402_1, 1e-05);  arg402_1 = None
        rsqrt_63 = torch.ops.aten.rsqrt.default(add_246);  add_246 = None
        unsqueeze_798 = torch.ops.aten.unsqueeze.default(arg401_1, -1);  arg401_1 = None
        unsqueeze_799 = torch.ops.aten.unsqueeze.default(unsqueeze_798, -1);  unsqueeze_798 = None
        unsqueeze_800 = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_801 = torch.ops.aten.unsqueeze.default(unsqueeze_800, -1);  unsqueeze_800 = None
        sub_63 = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_799);  convolution_63 = unsqueeze_799 = None
        mul_189 = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_801);  sub_63 = unsqueeze_801 = None
        unsqueeze_802 = torch.ops.aten.unsqueeze.default(arg403_1, -1);  arg403_1 = None
        unsqueeze_803 = torch.ops.aten.unsqueeze.default(unsqueeze_802, -1);  unsqueeze_802 = None
        mul_190 = torch.ops.aten.mul.Tensor(mul_189, unsqueeze_803);  mul_189 = unsqueeze_803 = None
        unsqueeze_804 = torch.ops.aten.unsqueeze.default(arg404_1, -1);  arg404_1 = None
        unsqueeze_805 = torch.ops.aten.unsqueeze.default(unsqueeze_804, -1);  unsqueeze_804 = None
        add_247 = torch.ops.aten.add.Tensor(mul_190, unsqueeze_805);  mul_190 = unsqueeze_805 = None
        neg_63 = torch.ops.aten.neg.default(add_247)
        exp_63 = torch.ops.aten.exp.default(neg_63);  neg_63 = None
        add_248 = torch.ops.aten.add.Tensor(exp_63, 1);  exp_63 = None
        div_63 = torch.ops.aten.div.Tensor(add_247, add_248);  add_247 = add_248 = None
        mean_21 = torch.ops.aten.mean.dim(div_63, [-1, -2], True)
        view_126 = torch.ops.aten.view.default(mean_21, [1, 1152]);  mean_21 = None
        unsqueeze_806 = torch.ops.aten.unsqueeze.default(view_126, 1);  view_126 = None
        view_127 = torch.ops.aten.view.default(arg405_1, [48, 1152]);  arg405_1 = None
        mul_191 = torch.ops.aten.mul.Tensor(unsqueeze_806, view_127);  unsqueeze_806 = view_127 = None
        sum_43 = torch.ops.aten.sum.dim_IntList(mul_191, [-1]);  mul_191 = None
        add_249 = torch.ops.aten.add.Tensor(sum_43, arg406_1);  sum_43 = arg406_1 = None
        unsqueeze_807 = torch.ops.aten.unsqueeze.default(add_249, 2);  add_249 = None
        unsqueeze_808 = torch.ops.aten.unsqueeze.default(unsqueeze_807, 3);  unsqueeze_807 = None
        neg_64 = torch.ops.aten.neg.default(unsqueeze_808)
        exp_64 = torch.ops.aten.exp.default(neg_64);  neg_64 = None
        add_250 = torch.ops.aten.add.Tensor(exp_64, 1);  exp_64 = None
        div_64 = torch.ops.aten.div.Tensor(unsqueeze_808, add_250);  unsqueeze_808 = add_250 = None
        squeeze_42 = torch.ops.aten.squeeze.dim(div_64, 3);  div_64 = None
        squeeze_43 = torch.ops.aten.squeeze.dim(squeeze_42, 2);  squeeze_42 = None
        view_130 = torch.ops.aten.view.default(arg407_1, [1152, 48]);  arg407_1 = None
        unsqueeze_815 = torch.ops.aten.unsqueeze.default(squeeze_43, 2);  squeeze_43 = None
        unsqueeze_816 = torch.ops.aten.unsqueeze.default(unsqueeze_815, 3);  unsqueeze_815 = None
        view_131 = torch.ops.aten.view.default(unsqueeze_816, [1, 48]);  unsqueeze_816 = None
        unsqueeze_817 = torch.ops.aten.unsqueeze.default(view_131, 1);  view_131 = None
        mul_192 = torch.ops.aten.mul.Tensor(unsqueeze_817, view_130);  unsqueeze_817 = view_130 = None
        sum_44 = torch.ops.aten.sum.dim_IntList(mul_192, [-1]);  mul_192 = None
        add_251 = torch.ops.aten.add.Tensor(sum_44, arg408_1);  sum_44 = arg408_1 = None
        unsqueeze_818 = torch.ops.aten.unsqueeze.default(add_251, 2);  add_251 = None
        unsqueeze_819 = torch.ops.aten.unsqueeze.default(unsqueeze_818, 3);  unsqueeze_818 = None
        sigmoid_21 = torch.ops.aten.sigmoid.default(unsqueeze_819);  unsqueeze_819 = None
        mul_193 = torch.ops.aten.mul.Tensor(sigmoid_21, div_63);  sigmoid_21 = div_63 = None
        convolution_64 = torch.ops.aten.convolution.default(mul_193, arg409_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_193 = arg409_1 = None
        add_252 = torch.ops.aten.add.Tensor(arg411_1, 1e-05);  arg411_1 = None
        rsqrt_64 = torch.ops.aten.rsqrt.default(add_252);  add_252 = None
        unsqueeze_820 = torch.ops.aten.unsqueeze.default(arg410_1, -1);  arg410_1 = None
        unsqueeze_821 = torch.ops.aten.unsqueeze.default(unsqueeze_820, -1);  unsqueeze_820 = None
        unsqueeze_822 = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_823 = torch.ops.aten.unsqueeze.default(unsqueeze_822, -1);  unsqueeze_822 = None
        sub_64 = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_821);  convolution_64 = unsqueeze_821 = None
        mul_194 = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_823);  sub_64 = unsqueeze_823 = None
        unsqueeze_824 = torch.ops.aten.unsqueeze.default(arg412_1, -1);  arg412_1 = None
        unsqueeze_825 = torch.ops.aten.unsqueeze.default(unsqueeze_824, -1);  unsqueeze_824 = None
        mul_195 = torch.ops.aten.mul.Tensor(mul_194, unsqueeze_825);  mul_194 = unsqueeze_825 = None
        unsqueeze_826 = torch.ops.aten.unsqueeze.default(arg413_1, -1);  arg413_1 = None
        unsqueeze_827 = torch.ops.aten.unsqueeze.default(unsqueeze_826, -1);  unsqueeze_826 = None
        add_253 = torch.ops.aten.add.Tensor(mul_195, unsqueeze_827);  mul_195 = unsqueeze_827 = None
        convolution_65 = torch.ops.aten.convolution.default(add_253, arg414_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg414_1 = None
        add_254 = torch.ops.aten.add.Tensor(arg416_1, 1e-05);  arg416_1 = None
        rsqrt_65 = torch.ops.aten.rsqrt.default(add_254);  add_254 = None
        unsqueeze_828 = torch.ops.aten.unsqueeze.default(arg415_1, -1);  arg415_1 = None
        unsqueeze_829 = torch.ops.aten.unsqueeze.default(unsqueeze_828, -1);  unsqueeze_828 = None
        unsqueeze_830 = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_831 = torch.ops.aten.unsqueeze.default(unsqueeze_830, -1);  unsqueeze_830 = None
        sub_65 = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_829);  convolution_65 = unsqueeze_829 = None
        mul_196 = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_831);  sub_65 = unsqueeze_831 = None
        unsqueeze_832 = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_833 = torch.ops.aten.unsqueeze.default(unsqueeze_832, -1);  unsqueeze_832 = None
        mul_197 = torch.ops.aten.mul.Tensor(mul_196, unsqueeze_833);  mul_196 = unsqueeze_833 = None
        unsqueeze_834 = torch.ops.aten.unsqueeze.default(arg418_1, -1);  arg418_1 = None
        unsqueeze_835 = torch.ops.aten.unsqueeze.default(unsqueeze_834, -1);  unsqueeze_834 = None
        add_255 = torch.ops.aten.add.Tensor(mul_197, unsqueeze_835);  mul_197 = unsqueeze_835 = None
        neg_65 = torch.ops.aten.neg.default(add_255)
        exp_65 = torch.ops.aten.exp.default(neg_65);  neg_65 = None
        add_256 = torch.ops.aten.add.Tensor(exp_65, 1);  exp_65 = None
        div_65 = torch.ops.aten.div.Tensor(add_255, add_256);  add_255 = add_256 = None
        convolution_66 = torch.ops.aten.convolution.default(div_65, arg419_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1920);  div_65 = arg419_1 = None
        add_257 = torch.ops.aten.add.Tensor(arg421_1, 1e-05);  arg421_1 = None
        rsqrt_66 = torch.ops.aten.rsqrt.default(add_257);  add_257 = None
        unsqueeze_836 = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_837 = torch.ops.aten.unsqueeze.default(unsqueeze_836, -1);  unsqueeze_836 = None
        unsqueeze_838 = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_839 = torch.ops.aten.unsqueeze.default(unsqueeze_838, -1);  unsqueeze_838 = None
        sub_66 = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_837);  convolution_66 = unsqueeze_837 = None
        mul_198 = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_839);  sub_66 = unsqueeze_839 = None
        unsqueeze_840 = torch.ops.aten.unsqueeze.default(arg422_1, -1);  arg422_1 = None
        unsqueeze_841 = torch.ops.aten.unsqueeze.default(unsqueeze_840, -1);  unsqueeze_840 = None
        mul_199 = torch.ops.aten.mul.Tensor(mul_198, unsqueeze_841);  mul_198 = unsqueeze_841 = None
        unsqueeze_842 = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_843 = torch.ops.aten.unsqueeze.default(unsqueeze_842, -1);  unsqueeze_842 = None
        add_258 = torch.ops.aten.add.Tensor(mul_199, unsqueeze_843);  mul_199 = unsqueeze_843 = None
        neg_66 = torch.ops.aten.neg.default(add_258)
        exp_66 = torch.ops.aten.exp.default(neg_66);  neg_66 = None
        add_259 = torch.ops.aten.add.Tensor(exp_66, 1);  exp_66 = None
        div_66 = torch.ops.aten.div.Tensor(add_258, add_259);  add_258 = add_259 = None
        mean_22 = torch.ops.aten.mean.dim(div_66, [-1, -2], True)
        view_132 = torch.ops.aten.view.default(mean_22, [1, 1920]);  mean_22 = None
        unsqueeze_844 = torch.ops.aten.unsqueeze.default(view_132, 1);  view_132 = None
        view_133 = torch.ops.aten.view.default(arg424_1, [80, 1920]);  arg424_1 = None
        mul_200 = torch.ops.aten.mul.Tensor(unsqueeze_844, view_133);  unsqueeze_844 = view_133 = None
        sum_45 = torch.ops.aten.sum.dim_IntList(mul_200, [-1]);  mul_200 = None
        add_260 = torch.ops.aten.add.Tensor(sum_45, arg425_1);  sum_45 = arg425_1 = None
        unsqueeze_845 = torch.ops.aten.unsqueeze.default(add_260, 2);  add_260 = None
        unsqueeze_846 = torch.ops.aten.unsqueeze.default(unsqueeze_845, 3);  unsqueeze_845 = None
        neg_67 = torch.ops.aten.neg.default(unsqueeze_846)
        exp_67 = torch.ops.aten.exp.default(neg_67);  neg_67 = None
        add_261 = torch.ops.aten.add.Tensor(exp_67, 1);  exp_67 = None
        div_67 = torch.ops.aten.div.Tensor(unsqueeze_846, add_261);  unsqueeze_846 = add_261 = None
        squeeze_44 = torch.ops.aten.squeeze.dim(div_67, 3);  div_67 = None
        squeeze_45 = torch.ops.aten.squeeze.dim(squeeze_44, 2);  squeeze_44 = None
        view_136 = torch.ops.aten.view.default(arg426_1, [1920, 80]);  arg426_1 = None
        unsqueeze_853 = torch.ops.aten.unsqueeze.default(squeeze_45, 2);  squeeze_45 = None
        unsqueeze_854 = torch.ops.aten.unsqueeze.default(unsqueeze_853, 3);  unsqueeze_853 = None
        view_137 = torch.ops.aten.view.default(unsqueeze_854, [1, 80]);  unsqueeze_854 = None
        unsqueeze_855 = torch.ops.aten.unsqueeze.default(view_137, 1);  view_137 = None
        mul_201 = torch.ops.aten.mul.Tensor(unsqueeze_855, view_136);  unsqueeze_855 = view_136 = None
        sum_46 = torch.ops.aten.sum.dim_IntList(mul_201, [-1]);  mul_201 = None
        add_262 = torch.ops.aten.add.Tensor(sum_46, arg427_1);  sum_46 = arg427_1 = None
        unsqueeze_856 = torch.ops.aten.unsqueeze.default(add_262, 2);  add_262 = None
        unsqueeze_857 = torch.ops.aten.unsqueeze.default(unsqueeze_856, 3);  unsqueeze_856 = None
        sigmoid_22 = torch.ops.aten.sigmoid.default(unsqueeze_857);  unsqueeze_857 = None
        mul_202 = torch.ops.aten.mul.Tensor(sigmoid_22, div_66);  sigmoid_22 = div_66 = None
        convolution_67 = torch.ops.aten.convolution.default(mul_202, arg428_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_202 = arg428_1 = None
        add_263 = torch.ops.aten.add.Tensor(arg430_1, 1e-05);  arg430_1 = None
        rsqrt_67 = torch.ops.aten.rsqrt.default(add_263);  add_263 = None
        unsqueeze_858 = torch.ops.aten.unsqueeze.default(arg429_1, -1);  arg429_1 = None
        unsqueeze_859 = torch.ops.aten.unsqueeze.default(unsqueeze_858, -1);  unsqueeze_858 = None
        unsqueeze_860 = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_861 = torch.ops.aten.unsqueeze.default(unsqueeze_860, -1);  unsqueeze_860 = None
        sub_67 = torch.ops.aten.sub.Tensor(convolution_67, unsqueeze_859);  convolution_67 = unsqueeze_859 = None
        mul_203 = torch.ops.aten.mul.Tensor(sub_67, unsqueeze_861);  sub_67 = unsqueeze_861 = None
        unsqueeze_862 = torch.ops.aten.unsqueeze.default(arg431_1, -1);  arg431_1 = None
        unsqueeze_863 = torch.ops.aten.unsqueeze.default(unsqueeze_862, -1);  unsqueeze_862 = None
        mul_204 = torch.ops.aten.mul.Tensor(mul_203, unsqueeze_863);  mul_203 = unsqueeze_863 = None
        unsqueeze_864 = torch.ops.aten.unsqueeze.default(arg432_1, -1);  arg432_1 = None
        unsqueeze_865 = torch.ops.aten.unsqueeze.default(unsqueeze_864, -1);  unsqueeze_864 = None
        add_264 = torch.ops.aten.add.Tensor(mul_204, unsqueeze_865);  mul_204 = unsqueeze_865 = None
        add_265 = torch.ops.aten.add.Tensor(add_264, add_253);  add_264 = add_253 = None
        convolution_68 = torch.ops.aten.convolution.default(add_265, arg433_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_265 = arg433_1 = None
        add_266 = torch.ops.aten.add.Tensor(arg435_1, 1e-05);  arg435_1 = None
        rsqrt_68 = torch.ops.aten.rsqrt.default(add_266);  add_266 = None
        unsqueeze_866 = torch.ops.aten.unsqueeze.default(arg434_1, -1);  arg434_1 = None
        unsqueeze_867 = torch.ops.aten.unsqueeze.default(unsqueeze_866, -1);  unsqueeze_866 = None
        unsqueeze_868 = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_869 = torch.ops.aten.unsqueeze.default(unsqueeze_868, -1);  unsqueeze_868 = None
        sub_68 = torch.ops.aten.sub.Tensor(convolution_68, unsqueeze_867);  convolution_68 = unsqueeze_867 = None
        mul_205 = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_869);  sub_68 = unsqueeze_869 = None
        unsqueeze_870 = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_871 = torch.ops.aten.unsqueeze.default(unsqueeze_870, -1);  unsqueeze_870 = None
        mul_206 = torch.ops.aten.mul.Tensor(mul_205, unsqueeze_871);  mul_205 = unsqueeze_871 = None
        unsqueeze_872 = torch.ops.aten.unsqueeze.default(arg437_1, -1);  arg437_1 = None
        unsqueeze_873 = torch.ops.aten.unsqueeze.default(unsqueeze_872, -1);  unsqueeze_872 = None
        add_267 = torch.ops.aten.add.Tensor(mul_206, unsqueeze_873);  mul_206 = unsqueeze_873 = None
        neg_68 = torch.ops.aten.neg.default(add_267)
        exp_68 = torch.ops.aten.exp.default(neg_68);  neg_68 = None
        add_268 = torch.ops.aten.add.Tensor(exp_68, 1);  exp_68 = None
        div_68 = torch.ops.aten.div.Tensor(add_267, add_268);  add_267 = add_268 = None
        mean_23 = torch.ops.aten.mean.dim(div_68, [-1, -2], True);  div_68 = None
        view_138 = torch.ops.aten.view.default(mean_23, [1, 1280]);  mean_23 = None
        permute = torch.ops.aten.permute.default(arg438_1, [1, 0]);  arg438_1 = None
        addmm = torch.ops.aten.addmm.default(arg439_1, view_138, permute);  arg439_1 = view_138 = permute = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf0, (32, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 691200, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 240, 240), (3, 1, 720, 3), is_leaf=True)  # arg1_1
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
    buf20 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf20, (16, 1, 3, 3), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf21, (16,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf22, (16,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf23, (16,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf24, (16,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf25, (4, 16, 1, 1), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf26, (4,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf27, (16, 4, 1, 1), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf28, (16,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf29, (16, 16, 1, 1), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf30, (16,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf31, (16,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf32, (16,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf33, (16,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf34, (96, 16, 1, 1), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf35, (96,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf36, (96,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf37, (96,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf38, (96,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf39, (96, 1, 3, 3), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf40, (96,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf41, (96,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf42, (96,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf43, (96,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf44, (4, 96, 1, 1), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf45, (4,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf46, (96, 4, 1, 1), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf47, (96,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf48, (24, 96, 1, 1), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf49, (24,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf50, (24,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf51, (24,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf52, (24,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf53, (144, 24, 1, 1), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf54, (144,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf55, (144,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf56, (144,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf57, (144,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 5184, device=device(type='cuda', index=0))
    reader.tensor(buf58, (144, 1, 3, 3), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf59, (144,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf60, (144,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf61, (144,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf62, (144,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf63, (6, 144, 1, 1), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf64, (6,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf65, (144, 6, 1, 1), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf66, (144,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf67, (24, 144, 1, 1), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf68, (24,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf69, (24,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf70, (24,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf71, (24,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf72, (144, 24, 1, 1), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf73, (144,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf74, (144,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf75, (144,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf76, (144,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 5184, device=device(type='cuda', index=0))
    reader.tensor(buf77, (144, 1, 3, 3), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf78, (144,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf79, (144,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf80, (144,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf81, (144,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf82, (6, 144, 1, 1), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf83, (6,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf84, (144, 6, 1, 1), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf85, (144,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf86, (24, 144, 1, 1), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf87, (24,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf88, (24,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf89, (24,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf90, (24,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf91, (144, 24, 1, 1), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf92, (144,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf93, (144,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf94, (144,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf95, (144,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 14400, device=device(type='cuda', index=0))
    reader.tensor(buf96, (144, 1, 5, 5), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf97, (144,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf98, (144,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf99, (144,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf100, (144,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf101, (6, 144, 1, 1), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 24, device=device(type='cuda', index=0))
    reader.tensor(buf102, (6,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf103, (144, 6, 1, 1), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf104, (144,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 23040, device=device(type='cuda', index=0))
    reader.tensor(buf105, (40, 144, 1, 1), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf106, (40,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf107, (40,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf108, (40,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf109, (40,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf110, (240, 40, 1, 1), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf111, (240,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf112, (240,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf113, (240,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf114, (240,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 24000, device=device(type='cuda', index=0))
    reader.tensor(buf115, (240, 1, 5, 5), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf116, (240,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf117, (240,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf118, (240,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf119, (240,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf120, (10, 240, 1, 1), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 40, device=device(type='cuda', index=0))
    reader.tensor(buf121, (10,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf122, (240, 10, 1, 1), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf123, (240,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf124, (40, 240, 1, 1), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf125, (40,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf126, (40,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf127, (40,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf128, (40,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf129, (240, 40, 1, 1), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf130, (240,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf131, (240,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf132, (240,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf133, (240,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 24000, device=device(type='cuda', index=0))
    reader.tensor(buf134, (240, 1, 5, 5), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf135, (240,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf136, (240,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf137, (240,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf138, (240,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf139, (10, 240, 1, 1), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 40, device=device(type='cuda', index=0))
    reader.tensor(buf140, (10,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf141, (240, 10, 1, 1), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf142, (240,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf143, (40, 240, 1, 1), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf144, (40,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf145, (40,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf146, (40,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf147, (40,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf148, (240, 40, 1, 1), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf149, (240,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf150, (240,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf151, (240,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf152, (240,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf153, (240, 1, 3, 3), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf154, (240,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf155, (240,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf156, (240,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf157, (240,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf158, (10, 240, 1, 1), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 40, device=device(type='cuda', index=0))
    reader.tensor(buf159, (10,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf160, (240, 10, 1, 1), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf161, (240,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf162, (80, 240, 1, 1), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf163, (80,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf164, (80,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf165, (80,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf166, (80,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf167, (480, 80, 1, 1), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf168, (480,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf169, (480,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf170, (480,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf171, (480,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf172, (480, 1, 3, 3), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf173, (480,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf174, (480,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf175, (480,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf176, (480,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf177, (20, 480, 1, 1), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf178, (20,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf179, (480, 20, 1, 1), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf180, (480,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf181, (80, 480, 1, 1), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf182, (80,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf183, (80,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf184, (80,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf185, (80,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf186, (480, 80, 1, 1), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf187, (480,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf188, (480,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf189, (480,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf190, (480,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf191, (480, 1, 3, 3), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf192, (480,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf193, (480,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf194, (480,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf195, (480,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf196, (20, 480, 1, 1), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf197, (20,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf198, (480, 20, 1, 1), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf199, (480,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf200, (80, 480, 1, 1), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf201, (80,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf202, (80,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf203, (80,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf204, (80,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf205, (480, 80, 1, 1), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf206, (480,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf207, (480,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf208, (480,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf209, (480,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf210, (480, 1, 3, 3), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf211, (480,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf212, (480,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf213, (480,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf214, (480,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf215, (20, 480, 1, 1), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf216, (20,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf217, (480, 20, 1, 1), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf218, (480,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf219, (80, 480, 1, 1), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf220, (80,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf221, (80,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf222, (80,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf223, (80,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf224, (480, 80, 1, 1), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf225, (480,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf226, (480,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf227, (480,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf228, (480,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 48000, device=device(type='cuda', index=0))
    reader.tensor(buf229, (480, 1, 5, 5), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf230, (480,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf231, (480,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf232, (480,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf233, (480,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf234, (20, 480, 1, 1), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf235, (20,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf236, (480, 20, 1, 1), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf237, (480,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 215040, device=device(type='cuda', index=0))
    reader.tensor(buf238, (112, 480, 1, 1), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf239, (112,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf240, (112,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf241, (112,), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf242, (112,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf243, (672, 112, 1, 1), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf244, (672,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf245, (672,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf246, (672,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf247, (672,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf248, (672, 1, 5, 5), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf249, (672,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf250, (672,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf251, (672,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf252, (672,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf253, (28, 672, 1, 1), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf254, (28,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf255, (672, 28, 1, 1), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf256, (672,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf257, (112, 672, 1, 1), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf258, (112,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf259, (112,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf260, (112,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf261, (112,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf262, (672, 112, 1, 1), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf263, (672,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf264, (672,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf265, (672,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf266, (672,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf267, (672, 1, 5, 5), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf268, (672,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf269, (672,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf270, (672,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf271, (672,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf272, (28, 672, 1, 1), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf273, (28,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf274, (672, 28, 1, 1), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf275, (672,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf276, (112, 672, 1, 1), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf277, (112,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf278, (112,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf279, (112,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf280, (112,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf281, (672, 112, 1, 1), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf282, (672,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf283, (672,), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf284, (672,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf285, (672,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf286, (672, 1, 5, 5), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf287, (672,), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf288, (672,), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf289, (672,), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf290, (672,), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf291, (28, 672, 1, 1), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf292, (28,), is_leaf=True)  # arg292_1
    buf293 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf293, (672, 28, 1, 1), is_leaf=True)  # arg293_1
    buf294 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf294, (672,), is_leaf=True)  # arg294_1
    buf295 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf295, (112, 672, 1, 1), is_leaf=True)  # arg295_1
    buf296 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf296, (112,), is_leaf=True)  # arg296_1
    buf297 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf297, (112,), is_leaf=True)  # arg297_1
    buf298 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf298, (112,), is_leaf=True)  # arg298_1
    buf299 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf299, (112,), is_leaf=True)  # arg299_1
    buf300 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf300, (672, 112, 1, 1), is_leaf=True)  # arg300_1
    buf301 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf301, (672,), is_leaf=True)  # arg301_1
    buf302 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf302, (672,), is_leaf=True)  # arg302_1
    buf303 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf303, (672,), is_leaf=True)  # arg303_1
    buf304 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf304, (672,), is_leaf=True)  # arg304_1
    buf305 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf305, (672, 1, 5, 5), is_leaf=True)  # arg305_1
    buf306 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf306, (672,), is_leaf=True)  # arg306_1
    buf307 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf307, (672,), is_leaf=True)  # arg307_1
    buf308 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf308, (672,), is_leaf=True)  # arg308_1
    buf309 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf309, (672,), is_leaf=True)  # arg309_1
    buf310 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf310, (28, 672, 1, 1), is_leaf=True)  # arg310_1
    buf311 = reader.storage(None, 112, device=device(type='cuda', index=0))
    reader.tensor(buf311, (28,), is_leaf=True)  # arg311_1
    buf312 = reader.storage(None, 75264, device=device(type='cuda', index=0))
    reader.tensor(buf312, (672, 28, 1, 1), is_leaf=True)  # arg312_1
    buf313 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf313, (672,), is_leaf=True)  # arg313_1
    buf314 = reader.storage(None, 516096, device=device(type='cuda', index=0))
    reader.tensor(buf314, (192, 672, 1, 1), is_leaf=True)  # arg314_1
    buf315 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf315, (192,), is_leaf=True)  # arg315_1
    buf316 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf316, (192,), is_leaf=True)  # arg316_1
    buf317 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf317, (192,), is_leaf=True)  # arg317_1
    buf318 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf318, (192,), is_leaf=True)  # arg318_1
    buf319 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf319, (1152, 192, 1, 1), is_leaf=True)  # arg319_1
    buf320 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf320, (1152,), is_leaf=True)  # arg320_1
    buf321 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf321, (1152,), is_leaf=True)  # arg321_1
    buf322 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf322, (1152,), is_leaf=True)  # arg322_1
    buf323 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf323, (1152,), is_leaf=True)  # arg323_1
    buf324 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf324, (1152, 1, 5, 5), is_leaf=True)  # arg324_1
    buf325 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf325, (1152,), is_leaf=True)  # arg325_1
    buf326 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf326, (1152,), is_leaf=True)  # arg326_1
    buf327 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf327, (1152,), is_leaf=True)  # arg327_1
    buf328 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf328, (1152,), is_leaf=True)  # arg328_1
    buf329 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf329, (48, 1152, 1, 1), is_leaf=True)  # arg329_1
    buf330 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf330, (48,), is_leaf=True)  # arg330_1
    buf331 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf331, (1152, 48, 1, 1), is_leaf=True)  # arg331_1
    buf332 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf332, (1152,), is_leaf=True)  # arg332_1
    buf333 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf333, (192, 1152, 1, 1), is_leaf=True)  # arg333_1
    buf334 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf334, (192,), is_leaf=True)  # arg334_1
    buf335 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf335, (192,), is_leaf=True)  # arg335_1
    buf336 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf336, (192,), is_leaf=True)  # arg336_1
    buf337 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf337, (192,), is_leaf=True)  # arg337_1
    buf338 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf338, (1152, 192, 1, 1), is_leaf=True)  # arg338_1
    buf339 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf339, (1152,), is_leaf=True)  # arg339_1
    buf340 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf340, (1152,), is_leaf=True)  # arg340_1
    buf341 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf341, (1152,), is_leaf=True)  # arg341_1
    buf342 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf342, (1152,), is_leaf=True)  # arg342_1
    buf343 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf343, (1152, 1, 5, 5), is_leaf=True)  # arg343_1
    buf344 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf344, (1152,), is_leaf=True)  # arg344_1
    buf345 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf345, (1152,), is_leaf=True)  # arg345_1
    buf346 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf346, (1152,), is_leaf=True)  # arg346_1
    buf347 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf347, (1152,), is_leaf=True)  # arg347_1
    buf348 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf348, (48, 1152, 1, 1), is_leaf=True)  # arg348_1
    buf349 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf349, (48,), is_leaf=True)  # arg349_1
    buf350 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf350, (1152, 48, 1, 1), is_leaf=True)  # arg350_1
    buf351 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf351, (1152,), is_leaf=True)  # arg351_1
    buf352 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf352, (192, 1152, 1, 1), is_leaf=True)  # arg352_1
    buf353 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf353, (192,), is_leaf=True)  # arg353_1
    buf354 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf354, (192,), is_leaf=True)  # arg354_1
    buf355 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf355, (192,), is_leaf=True)  # arg355_1
    buf356 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf356, (192,), is_leaf=True)  # arg356_1
    buf357 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf357, (1152, 192, 1, 1), is_leaf=True)  # arg357_1
    buf358 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf358, (1152,), is_leaf=True)  # arg358_1
    buf359 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf359, (1152,), is_leaf=True)  # arg359_1
    buf360 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf360, (1152,), is_leaf=True)  # arg360_1
    buf361 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf361, (1152,), is_leaf=True)  # arg361_1
    buf362 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf362, (1152, 1, 5, 5), is_leaf=True)  # arg362_1
    buf363 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf363, (1152,), is_leaf=True)  # arg363_1
    buf364 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf364, (1152,), is_leaf=True)  # arg364_1
    buf365 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf365, (1152,), is_leaf=True)  # arg365_1
    buf366 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf366, (1152,), is_leaf=True)  # arg366_1
    buf367 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf367, (48, 1152, 1, 1), is_leaf=True)  # arg367_1
    buf368 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf368, (48,), is_leaf=True)  # arg368_1
    buf369 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf369, (1152, 48, 1, 1), is_leaf=True)  # arg369_1
    buf370 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf370, (1152,), is_leaf=True)  # arg370_1
    buf371 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf371, (192, 1152, 1, 1), is_leaf=True)  # arg371_1
    buf372 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf372, (192,), is_leaf=True)  # arg372_1
    buf373 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf373, (192,), is_leaf=True)  # arg373_1
    buf374 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf374, (192,), is_leaf=True)  # arg374_1
    buf375 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf375, (192,), is_leaf=True)  # arg375_1
    buf376 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf376, (1152, 192, 1, 1), is_leaf=True)  # arg376_1
    buf377 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf377, (1152,), is_leaf=True)  # arg377_1
    buf378 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf378, (1152,), is_leaf=True)  # arg378_1
    buf379 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf379, (1152,), is_leaf=True)  # arg379_1
    buf380 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf380, (1152,), is_leaf=True)  # arg380_1
    buf381 = reader.storage(None, 115200, device=device(type='cuda', index=0))
    reader.tensor(buf381, (1152, 1, 5, 5), is_leaf=True)  # arg381_1
    buf382 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf382, (1152,), is_leaf=True)  # arg382_1
    buf383 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf383, (1152,), is_leaf=True)  # arg383_1
    buf384 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf384, (1152,), is_leaf=True)  # arg384_1
    buf385 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf385, (1152,), is_leaf=True)  # arg385_1
    buf386 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf386, (48, 1152, 1, 1), is_leaf=True)  # arg386_1
    buf387 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf387, (48,), is_leaf=True)  # arg387_1
    buf388 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf388, (1152, 48, 1, 1), is_leaf=True)  # arg388_1
    buf389 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf389, (1152,), is_leaf=True)  # arg389_1
    buf390 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf390, (192, 1152, 1, 1), is_leaf=True)  # arg390_1
    buf391 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf391, (192,), is_leaf=True)  # arg391_1
    buf392 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf392, (192,), is_leaf=True)  # arg392_1
    buf393 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf393, (192,), is_leaf=True)  # arg393_1
    buf394 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf394, (192,), is_leaf=True)  # arg394_1
    buf395 = reader.storage(None, 884736, device=device(type='cuda', index=0))
    reader.tensor(buf395, (1152, 192, 1, 1), is_leaf=True)  # arg395_1
    buf396 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf396, (1152,), is_leaf=True)  # arg396_1
    buf397 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf397, (1152,), is_leaf=True)  # arg397_1
    buf398 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf398, (1152,), is_leaf=True)  # arg398_1
    buf399 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf399, (1152,), is_leaf=True)  # arg399_1
    buf400 = reader.storage(None, 41472, device=device(type='cuda', index=0))
    reader.tensor(buf400, (1152, 1, 3, 3), is_leaf=True)  # arg400_1
    buf401 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf401, (1152,), is_leaf=True)  # arg401_1
    buf402 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf402, (1152,), is_leaf=True)  # arg402_1
    buf403 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf403, (1152,), is_leaf=True)  # arg403_1
    buf404 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf404, (1152,), is_leaf=True)  # arg404_1
    buf405 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf405, (48, 1152, 1, 1), is_leaf=True)  # arg405_1
    buf406 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf406, (48,), is_leaf=True)  # arg406_1
    buf407 = reader.storage(None, 221184, device=device(type='cuda', index=0))
    reader.tensor(buf407, (1152, 48, 1, 1), is_leaf=True)  # arg407_1
    buf408 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf408, (1152,), is_leaf=True)  # arg408_1
    buf409 = reader.storage(None, 1474560, device=device(type='cuda', index=0))
    reader.tensor(buf409, (320, 1152, 1, 1), is_leaf=True)  # arg409_1
    buf410 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf410, (320,), is_leaf=True)  # arg410_1
    buf411 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf411, (320,), is_leaf=True)  # arg411_1
    buf412 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf412, (320,), is_leaf=True)  # arg412_1
    buf413 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf413, (320,), is_leaf=True)  # arg413_1
    buf414 = reader.storage(None, 2457600, device=device(type='cuda', index=0))
    reader.tensor(buf414, (1920, 320, 1, 1), is_leaf=True)  # arg414_1
    buf415 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf415, (1920,), is_leaf=True)  # arg415_1
    buf416 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf416, (1920,), is_leaf=True)  # arg416_1
    buf417 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf417, (1920,), is_leaf=True)  # arg417_1
    buf418 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf418, (1920,), is_leaf=True)  # arg418_1
    buf419 = reader.storage(None, 69120, device=device(type='cuda', index=0))
    reader.tensor(buf419, (1920, 1, 3, 3), is_leaf=True)  # arg419_1
    buf420 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf420, (1920,), is_leaf=True)  # arg420_1
    buf421 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf421, (1920,), is_leaf=True)  # arg421_1
    buf422 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf422, (1920,), is_leaf=True)  # arg422_1
    buf423 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf423, (1920,), is_leaf=True)  # arg423_1
    buf424 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf424, (80, 1920, 1, 1), is_leaf=True)  # arg424_1
    buf425 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf425, (80,), is_leaf=True)  # arg425_1
    buf426 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf426, (1920, 80, 1, 1), is_leaf=True)  # arg426_1
    buf427 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf427, (1920,), is_leaf=True)  # arg427_1
    buf428 = reader.storage(None, 2457600, device=device(type='cuda', index=0))
    reader.tensor(buf428, (320, 1920, 1, 1), is_leaf=True)  # arg428_1
    buf429 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf429, (320,), is_leaf=True)  # arg429_1
    buf430 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf430, (320,), is_leaf=True)  # arg430_1
    buf431 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf431, (320,), is_leaf=True)  # arg431_1
    buf432 = reader.storage(None, 1280, device=device(type='cuda', index=0))
    reader.tensor(buf432, (320,), is_leaf=True)  # arg432_1
    buf433 = reader.storage(None, 1638400, device=device(type='cuda', index=0))
    reader.tensor(buf433, (1280, 320, 1, 1), is_leaf=True)  # arg433_1
    buf434 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf434, (1280,), is_leaf=True)  # arg434_1
    buf435 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf435, (1280,), is_leaf=True)  # arg435_1
    buf436 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf436, (1280,), is_leaf=True)  # arg436_1
    buf437 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf437, (1280,), is_leaf=True)  # arg437_1
    buf438 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf438, (1000, 1280), is_leaf=True)  # arg438_1
    buf439 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf439, (1000,), is_leaf=True)  # arg439_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
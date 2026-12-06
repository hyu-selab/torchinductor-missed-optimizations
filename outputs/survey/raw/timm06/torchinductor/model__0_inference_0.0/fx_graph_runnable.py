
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/timm06'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1):
        convolution = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None
        add = torch.ops.aten.add.Tensor(arg4_1, 1e-05);  arg4_1 = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze = torch.ops.aten.unsqueeze.default(arg3_1, -1);  arg3_1 = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(arg6_1, -1);  arg6_1 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        mul_2 = torch.ops.aten.mul.Tensor(add_1, 0.5)
        mul_3 = torch.ops.aten.mul.Tensor(add_1, 0.7071067811865476);  add_1 = None
        erf = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None
        convolution_1 = torch.ops.aten.convolution.default(mul_4, arg7_1, arg8_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  mul_4 = arg7_1 = arg8_1 = None
        add_3 = torch.ops.aten.add.Tensor(arg10_1, 1e-05);  arg10_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(arg11_1, -1);  arg11_1 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_13);  mul_5 = unsqueeze_13 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_15);  mul_6 = unsqueeze_15 = None
        mul_7 = torch.ops.aten.mul.Tensor(add_4, 0.5)
        mul_8 = torch.ops.aten.mul.Tensor(add_4, 0.7071067811865476);  add_4 = None
        erf_1 = torch.ops.aten.erf.default(mul_8);  mul_8 = None
        add_5 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_7, add_5);  mul_7 = add_5 = None
        convolution_2 = torch.ops.aten.convolution.default(mul_9, arg13_1, arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg13_1 = arg14_1 = None
        add_6 = torch.ops.aten.add.Tensor(arg16_1, 1e-05);  arg16_1 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_21);  mul_10 = unsqueeze_21 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_7 = torch.ops.aten.add.Tensor(mul_11, unsqueeze_23);  mul_11 = unsqueeze_23 = None
        mul_12 = torch.ops.aten.mul.Tensor(add_7, 0.5)
        mul_13 = torch.ops.aten.mul.Tensor(add_7, 0.7071067811865476);  add_7 = None
        erf_2 = torch.ops.aten.erf.default(mul_13);  mul_13 = None
        add_8 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_12, add_8);  mul_12 = add_8 = None
        convolution_3 = torch.ops.aten.convolution.default(mul_14, arg19_1, arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  mul_14 = arg19_1 = arg20_1 = None
        add_9 = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        mul_15 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_29);  mul_15 = unsqueeze_29 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10 = torch.ops.aten.add.Tensor(mul_16, unsqueeze_31);  mul_16 = unsqueeze_31 = None
        mul_17 = torch.ops.aten.mul.Tensor(add_10, 0.5)
        mul_18 = torch.ops.aten.mul.Tensor(add_10, 0.7071067811865476);  add_10 = None
        erf_3 = torch.ops.aten.erf.default(mul_18);  mul_18 = None
        add_11 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_17, add_11);  mul_17 = add_11 = None
        convolution_4 = torch.ops.aten.convolution.default(mul_19, arg25_1, arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_19 = arg25_1 = arg26_1 = None
        add_12 = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_37);  mul_20 = unsqueeze_37 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_13 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_39);  mul_21 = unsqueeze_39 = None
        view = torch.ops.aten.view.default(arg31_1, [1, -1, 1, 1]);  arg31_1 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_13, view);  add_13 = view = None
        add_14 = torch.ops.aten.add.Tensor(mul_9, mul_22);  mul_9 = mul_22 = None
        convolution_5 = torch.ops.aten.convolution.default(add_14, arg32_1, arg33_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg32_1 = arg33_1 = None
        add_15 = torch.ops.aten.add.Tensor(arg35_1, 1e-05);  arg35_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(arg36_1, -1);  arg36_1 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, unsqueeze_45);  mul_23 = unsqueeze_45 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16 = torch.ops.aten.add.Tensor(mul_24, unsqueeze_47);  mul_24 = unsqueeze_47 = None
        mul_25 = torch.ops.aten.mul.Tensor(add_16, 0.5)
        mul_26 = torch.ops.aten.mul.Tensor(add_16, 0.7071067811865476);  add_16 = None
        erf_4 = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_17 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_25, add_17);  mul_25 = add_17 = None
        convolution_6 = torch.ops.aten.convolution.default(mul_27, arg38_1, arg39_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  mul_27 = arg38_1 = arg39_1 = None
        add_18 = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_53);  mul_28 = unsqueeze_53 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19 = torch.ops.aten.add.Tensor(mul_29, unsqueeze_55);  mul_29 = unsqueeze_55 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_19, 0.5)
        mul_31 = torch.ops.aten.mul.Tensor(add_19, 0.7071067811865476);  add_19 = None
        erf_5 = torch.ops.aten.erf.default(mul_31);  mul_31 = None
        add_20 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_30, add_20);  mul_30 = add_20 = None
        convolution_7 = torch.ops.aten.convolution.default(mul_32, arg44_1, arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_32 = arg44_1 = arg45_1 = None
        add_21 = torch.ops.aten.add.Tensor(arg47_1, 1e-05);  arg47_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(arg46_1, -1);  arg46_1 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        mul_33 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(arg48_1, -1);  arg48_1 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_61);  mul_33 = unsqueeze_61 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_22 = torch.ops.aten.add.Tensor(mul_34, unsqueeze_63);  mul_34 = unsqueeze_63 = None
        view_1 = torch.ops.aten.view.default(arg50_1, [1, -1, 1, 1]);  arg50_1 = None
        mul_35 = torch.ops.aten.mul.Tensor(add_22, view_1);  add_22 = view_1 = None
        add_23 = torch.ops.aten.add.Tensor(add_14, mul_35);  add_14 = mul_35 = None
        convolution_8 = torch.ops.aten.convolution.default(add_23, arg51_1, arg52_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  add_23 = arg51_1 = arg52_1 = None
        add_24 = torch.ops.aten.add.Tensor(arg54_1, 1e-05);  arg54_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(arg53_1, -1);  arg53_1 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_69);  mul_36 = unsqueeze_69 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_25 = torch.ops.aten.add.Tensor(mul_37, unsqueeze_71);  mul_37 = unsqueeze_71 = None
        convolution_9 = torch.ops.aten.convolution.default(add_25, arg57_1, arg58_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg57_1 = arg58_1 = None
        add_26 = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_77);  mul_38 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_27 = torch.ops.aten.add.Tensor(mul_39, unsqueeze_79);  mul_39 = unsqueeze_79 = None
        mul_40 = torch.ops.aten.mul.Tensor(add_27, 0.5)
        mul_41 = torch.ops.aten.mul.Tensor(add_27, 0.7071067811865476);  add_27 = None
        erf_6 = torch.ops.aten.erf.default(mul_41);  mul_41 = None
        add_28 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_42 = torch.ops.aten.mul.Tensor(mul_40, add_28);  mul_40 = add_28 = None
        convolution_10 = torch.ops.aten.convolution.default(mul_42, arg63_1, arg64_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  mul_42 = arg63_1 = arg64_1 = None
        add_29 = torch.ops.aten.add.Tensor(arg66_1, 1e-05);  arg66_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_85);  mul_43 = unsqueeze_85 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_30 = torch.ops.aten.add.Tensor(mul_44, unsqueeze_87);  mul_44 = unsqueeze_87 = None
        mul_45 = torch.ops.aten.mul.Tensor(add_30, 0.5)
        mul_46 = torch.ops.aten.mul.Tensor(add_30, 0.7071067811865476);  add_30 = None
        erf_7 = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_31 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_45, add_31);  mul_45 = add_31 = None
        convolution_11 = torch.ops.aten.convolution.default(mul_47, arg69_1, arg70_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_47 = arg69_1 = arg70_1 = None
        add_32 = torch.ops.aten.add.Tensor(arg72_1, 1e-05);  arg72_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_93);  mul_48 = unsqueeze_93 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_33 = torch.ops.aten.add.Tensor(mul_49, unsqueeze_95);  mul_49 = unsqueeze_95 = None
        view_2 = torch.ops.aten.view.default(arg75_1, [1, -1, 1, 1]);  arg75_1 = None
        mul_50 = torch.ops.aten.mul.Tensor(add_33, view_2);  add_33 = view_2 = None
        add_34 = torch.ops.aten.add.Tensor(add_25, mul_50);  add_25 = mul_50 = None
        convolution_12 = torch.ops.aten.convolution.default(add_34, arg76_1, arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg76_1 = arg77_1 = None
        add_35 = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_101);  mul_51 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_36 = torch.ops.aten.add.Tensor(mul_52, unsqueeze_103);  mul_52 = unsqueeze_103 = None
        mul_53 = torch.ops.aten.mul.Tensor(add_36, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(add_36, 0.7071067811865476);  add_36 = None
        erf_8 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_37 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_37);  mul_53 = add_37 = None
        convolution_13 = torch.ops.aten.convolution.default(mul_55, arg82_1, arg83_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  mul_55 = arg82_1 = arg83_1 = None
        add_38 = torch.ops.aten.add.Tensor(arg85_1, 1e-05);  arg85_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_109);  mul_56 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_39 = torch.ops.aten.add.Tensor(mul_57, unsqueeze_111);  mul_57 = unsqueeze_111 = None
        mul_58 = torch.ops.aten.mul.Tensor(add_39, 0.5)
        mul_59 = torch.ops.aten.mul.Tensor(add_39, 0.7071067811865476);  add_39 = None
        erf_9 = torch.ops.aten.erf.default(mul_59);  mul_59 = None
        add_40 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_58, add_40);  mul_58 = add_40 = None
        convolution_14 = torch.ops.aten.convolution.default(mul_60, arg88_1, arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_60 = arg88_1 = arg89_1 = None
        add_41 = torch.ops.aten.add.Tensor(arg91_1, 1e-05);  arg91_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_117);  mul_61 = unsqueeze_117 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_42 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_119);  mul_62 = unsqueeze_119 = None
        view_3 = torch.ops.aten.view.default(arg94_1, [1, -1, 1, 1]);  arg94_1 = None
        mul_63 = torch.ops.aten.mul.Tensor(add_42, view_3);  add_42 = view_3 = None
        add_43 = torch.ops.aten.add.Tensor(add_34, mul_63);  add_34 = mul_63 = None
        convolution_15 = torch.ops.aten.convolution.default(add_43, arg95_1, arg96_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  add_43 = arg95_1 = arg96_1 = None
        add_44 = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_125);  mul_64 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_45 = torch.ops.aten.add.Tensor(mul_65, unsqueeze_127);  mul_65 = unsqueeze_127 = None
        convolution_16 = torch.ops.aten.convolution.default(add_45, arg101_1, arg102_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg101_1 = arg102_1 = None
        add_46 = torch.ops.aten.add.Tensor(arg104_1, 1e-05);  arg104_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_133);  mul_66 = unsqueeze_133 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_47 = torch.ops.aten.add.Tensor(mul_67, unsqueeze_135);  mul_67 = unsqueeze_135 = None
        mul_68 = torch.ops.aten.mul.Tensor(add_47, 0.5)
        mul_69 = torch.ops.aten.mul.Tensor(add_47, 0.7071067811865476);  add_47 = None
        erf_10 = torch.ops.aten.erf.default(mul_69);  mul_69 = None
        add_48 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_68, add_48);  mul_68 = add_48 = None
        convolution_17 = torch.ops.aten.convolution.default(mul_70, arg107_1, arg108_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_70 = arg107_1 = arg108_1 = None
        add_49 = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        mul_71 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_141);  mul_71 = unsqueeze_141 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_50 = torch.ops.aten.add.Tensor(mul_72, unsqueeze_143);  mul_72 = unsqueeze_143 = None
        mul_73 = torch.ops.aten.mul.Tensor(add_50, 0.5)
        mul_74 = torch.ops.aten.mul.Tensor(add_50, 0.7071067811865476);  add_50 = None
        erf_11 = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_51 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_73, add_51);  mul_73 = add_51 = None
        convolution_18 = torch.ops.aten.convolution.default(mul_75, arg113_1, arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_75 = arg113_1 = arg114_1 = None
        add_52 = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_149);  mul_76 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_53 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_151);  mul_77 = unsqueeze_151 = None
        view_4 = torch.ops.aten.view.default(arg119_1, [1, -1, 1, 1]);  arg119_1 = None
        mul_78 = torch.ops.aten.mul.Tensor(add_53, view_4);  add_53 = view_4 = None
        add_54 = torch.ops.aten.add.Tensor(add_45, mul_78);  add_45 = mul_78 = None
        convolution_19 = torch.ops.aten.convolution.default(add_54, arg120_1, arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg120_1 = arg121_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg123_1, 1e-05);  arg123_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_153);  convolution_19 = unsqueeze_153 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_157);  mul_79 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_56 = torch.ops.aten.add.Tensor(mul_80, unsqueeze_159);  mul_80 = unsqueeze_159 = None
        mul_81 = torch.ops.aten.mul.Tensor(add_56, 0.5)
        mul_82 = torch.ops.aten.mul.Tensor(add_56, 0.7071067811865476);  add_56 = None
        erf_12 = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_57 = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_81, add_57);  mul_81 = add_57 = None
        convolution_20 = torch.ops.aten.convolution.default(mul_83, arg126_1, arg127_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_83 = arg126_1 = arg127_1 = None
        add_58 = torch.ops.aten.add.Tensor(arg129_1, 1e-05);  arg129_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_161);  convolution_20 = unsqueeze_161 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_165);  mul_84 = unsqueeze_165 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_59 = torch.ops.aten.add.Tensor(mul_85, unsqueeze_167);  mul_85 = unsqueeze_167 = None
        mul_86 = torch.ops.aten.mul.Tensor(add_59, 0.5)
        mul_87 = torch.ops.aten.mul.Tensor(add_59, 0.7071067811865476);  add_59 = None
        erf_13 = torch.ops.aten.erf.default(mul_87);  mul_87 = None
        add_60 = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_88 = torch.ops.aten.mul.Tensor(mul_86, add_60);  mul_86 = add_60 = None
        convolution_21 = torch.ops.aten.convolution.default(mul_88, arg132_1, arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_88 = arg132_1 = arg133_1 = None
        add_61 = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_169);  convolution_21 = unsqueeze_169 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_173);  mul_89 = unsqueeze_173 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_62 = torch.ops.aten.add.Tensor(mul_90, unsqueeze_175);  mul_90 = unsqueeze_175 = None
        view_5 = torch.ops.aten.view.default(arg138_1, [1, -1, 1, 1]);  arg138_1 = None
        mul_91 = torch.ops.aten.mul.Tensor(add_62, view_5);  add_62 = view_5 = None
        add_63 = torch.ops.aten.add.Tensor(add_54, mul_91);  add_54 = mul_91 = None
        convolution_22 = torch.ops.aten.convolution.default(add_63, arg139_1, arg140_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg139_1 = arg140_1 = None
        add_64 = torch.ops.aten.add.Tensor(arg142_1, 1e-05);  arg142_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_177);  convolution_22 = unsqueeze_177 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_181);  mul_92 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_65 = torch.ops.aten.add.Tensor(mul_93, unsqueeze_183);  mul_93 = unsqueeze_183 = None
        mul_94 = torch.ops.aten.mul.Tensor(add_65, 0.5)
        mul_95 = torch.ops.aten.mul.Tensor(add_65, 0.7071067811865476);  add_65 = None
        erf_14 = torch.ops.aten.erf.default(mul_95);  mul_95 = None
        add_66 = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_96 = torch.ops.aten.mul.Tensor(mul_94, add_66);  mul_94 = add_66 = None
        convolution_23 = torch.ops.aten.convolution.default(mul_96, arg145_1, arg146_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_96 = arg145_1 = arg146_1 = None
        add_67 = torch.ops.aten.add.Tensor(arg148_1, 1e-05);  arg148_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_185);  convolution_23 = unsqueeze_185 = None
        mul_97 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_189);  mul_97 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_68 = torch.ops.aten.add.Tensor(mul_98, unsqueeze_191);  mul_98 = unsqueeze_191 = None
        mul_99 = torch.ops.aten.mul.Tensor(add_68, 0.5)
        mul_100 = torch.ops.aten.mul.Tensor(add_68, 0.7071067811865476);  add_68 = None
        erf_15 = torch.ops.aten.erf.default(mul_100);  mul_100 = None
        add_69 = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_99, add_69);  mul_99 = add_69 = None
        convolution_24 = torch.ops.aten.convolution.default(mul_101, arg151_1, arg152_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_101 = arg151_1 = arg152_1 = None
        add_70 = torch.ops.aten.add.Tensor(arg154_1, 1e-05);  arg154_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_193);  convolution_24 = unsqueeze_193 = None
        mul_102 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_195);  sub_24 = unsqueeze_195 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_103 = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_197);  mul_102 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_71 = torch.ops.aten.add.Tensor(mul_103, unsqueeze_199);  mul_103 = unsqueeze_199 = None
        view_6 = torch.ops.aten.view.default(arg157_1, [1, -1, 1, 1]);  arg157_1 = None
        mul_104 = torch.ops.aten.mul.Tensor(add_71, view_6);  add_71 = view_6 = None
        add_72 = torch.ops.aten.add.Tensor(add_63, mul_104);  add_63 = mul_104 = None
        convolution_25 = torch.ops.aten.convolution.default(add_72, arg158_1, arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg158_1 = arg159_1 = None
        add_73 = torch.ops.aten.add.Tensor(arg161_1, 1e-05);  arg161_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_201);  convolution_25 = unsqueeze_201 = None
        mul_105 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_203);  sub_25 = unsqueeze_203 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_106 = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_205);  mul_105 = unsqueeze_205 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_74 = torch.ops.aten.add.Tensor(mul_106, unsqueeze_207);  mul_106 = unsqueeze_207 = None
        mul_107 = torch.ops.aten.mul.Tensor(add_74, 0.5)
        mul_108 = torch.ops.aten.mul.Tensor(add_74, 0.7071067811865476);  add_74 = None
        erf_16 = torch.ops.aten.erf.default(mul_108);  mul_108 = None
        add_75 = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_107, add_75);  mul_107 = add_75 = None
        convolution_26 = torch.ops.aten.convolution.default(mul_109, arg164_1, arg165_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_109 = arg164_1 = arg165_1 = None
        add_76 = torch.ops.aten.add.Tensor(arg167_1, 1e-05);  arg167_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_209);  convolution_26 = unsqueeze_209 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_211);  sub_26 = unsqueeze_211 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_213);  mul_110 = unsqueeze_213 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_77 = torch.ops.aten.add.Tensor(mul_111, unsqueeze_215);  mul_111 = unsqueeze_215 = None
        mul_112 = torch.ops.aten.mul.Tensor(add_77, 0.5)
        mul_113 = torch.ops.aten.mul.Tensor(add_77, 0.7071067811865476);  add_77 = None
        erf_17 = torch.ops.aten.erf.default(mul_113);  mul_113 = None
        add_78 = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_114 = torch.ops.aten.mul.Tensor(mul_112, add_78);  mul_112 = add_78 = None
        convolution_27 = torch.ops.aten.convolution.default(mul_114, arg170_1, arg171_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_114 = arg170_1 = arg171_1 = None
        add_79 = torch.ops.aten.add.Tensor(arg173_1, 1e-05);  arg173_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_217);  convolution_27 = unsqueeze_217 = None
        mul_115 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_219);  sub_27 = unsqueeze_219 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_221);  mul_115 = unsqueeze_221 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_80 = torch.ops.aten.add.Tensor(mul_116, unsqueeze_223);  mul_116 = unsqueeze_223 = None
        view_7 = torch.ops.aten.view.default(arg176_1, [1, -1, 1, 1]);  arg176_1 = None
        mul_117 = torch.ops.aten.mul.Tensor(add_80, view_7);  add_80 = view_7 = None
        add_81 = torch.ops.aten.add.Tensor(add_72, mul_117);  add_72 = mul_117 = None
        convolution_28 = torch.ops.aten.convolution.default(add_81, arg177_1, arg178_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg177_1 = arg178_1 = None
        add_82 = torch.ops.aten.add.Tensor(arg180_1, 1e-05);  arg180_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_225);  convolution_28 = unsqueeze_225 = None
        mul_118 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_227);  sub_28 = unsqueeze_227 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_119 = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_229);  mul_118 = unsqueeze_229 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_83 = torch.ops.aten.add.Tensor(mul_119, unsqueeze_231);  mul_119 = unsqueeze_231 = None
        convolution_29 = torch.ops.aten.convolution.default(add_83, arg183_1, arg184_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg183_1 = arg184_1 = None
        add_84 = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_233);  convolution_29 = unsqueeze_233 = None
        mul_120 = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_235);  sub_29 = unsqueeze_235 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_121 = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_237);  mul_120 = unsqueeze_237 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_85 = torch.ops.aten.add.Tensor(mul_121, unsqueeze_239);  mul_121 = unsqueeze_239 = None
        view_8 = torch.ops.aten.view.default(add_85, [1, 8, -1, 49]);  add_85 = None
        permute = torch.ops.aten.permute.default(view_8, [0, 1, 3, 2]);  view_8 = None
        convolution_30 = torch.ops.aten.convolution.default(add_83, arg189_1, arg190_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg189_1 = arg190_1 = None
        add_86 = torch.ops.aten.add.Tensor(arg192_1, 1e-05);  arg192_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_241);  convolution_30 = unsqueeze_241 = None
        mul_122 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_243);  sub_30 = unsqueeze_243 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_245);  mul_122 = unsqueeze_245 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_87 = torch.ops.aten.add.Tensor(mul_123, unsqueeze_247);  mul_123 = unsqueeze_247 = None
        view_9 = torch.ops.aten.view.default(add_87, [1, 8, -1, 49]);  add_87 = None
        permute_1 = torch.ops.aten.permute.default(view_9, [0, 1, 2, 3]);  view_9 = None
        convolution_31 = torch.ops.aten.convolution.default(add_83, arg195_1, arg196_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_83 = arg195_1 = arg196_1 = None
        add_88 = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_249);  convolution_31 = unsqueeze_249 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_251);  sub_31 = unsqueeze_251 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_253);  mul_124 = unsqueeze_253 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_89 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_255);  mul_125 = unsqueeze_255 = None
        convolution_32 = torch.ops.aten.convolution.default(add_89, arg201_1, arg202_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  arg201_1 = arg202_1 = None
        add_90 = torch.ops.aten.add.Tensor(arg204_1, 1e-05);  arg204_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_257);  convolution_32 = unsqueeze_257 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_259);  sub_32 = unsqueeze_259 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_261);  mul_126 = unsqueeze_261 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        add_91 = torch.ops.aten.add.Tensor(mul_127, unsqueeze_263);  mul_127 = unsqueeze_263 = None
        view_10 = torch.ops.aten.view.default(add_89, [1, 8, -1, 49]);  add_89 = None
        permute_2 = torch.ops.aten.permute.default(view_10, [0, 1, 3, 2]);  view_10 = None
        expand = torch.ops.aten.expand.default(permute, [1, 8, 49, 32]);  permute = None
        view_11 = torch.ops.aten.view.default(expand, [8, 49, 32]);  expand = None
        expand_1 = torch.ops.aten.expand.default(permute_1, [1, 8, 32, 49]);  permute_1 = None
        view_12 = torch.ops.aten.view.default(expand_1, [8, 32, 49]);  expand_1 = None
        bmm = torch.ops.aten.bmm.default(view_11, view_12);  view_11 = view_12 = None
        view_13 = torch.ops.aten.view.default(bmm, [1, 8, 49, 49]);  bmm = None
        mul_128 = torch.ops.aten.mul.Tensor(view_13, 0.1767766952966369);  view_13 = None
        add_92 = torch.ops.aten.add.Tensor(mul_128, arg207_1);  mul_128 = arg207_1 = None
        convolution_33 = torch.ops.aten.convolution.default(add_92, arg208_1, arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_92 = arg208_1 = arg209_1 = None
        amax = torch.ops.aten.amax.default(convolution_33, [-1], True)
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, amax);  convolution_33 = amax = None
        exp = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        convolution_34 = torch.ops.aten.convolution.default(div, arg210_1, arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div = arg210_1 = arg211_1 = None
        expand_2 = torch.ops.aten.expand.default(convolution_34, [1, 8, 49, 49]);  convolution_34 = None
        view_14 = torch.ops.aten.view.default(expand_2, [8, 49, 49]);  expand_2 = None
        expand_3 = torch.ops.aten.expand.default(permute_2, [1, 8, 49, 128]);  permute_2 = None
        view_15 = torch.ops.aten.view.default(expand_3, [8, 49, 128]);  expand_3 = None
        bmm_1 = torch.ops.aten.bmm.default(view_14, view_15);  view_14 = view_15 = None
        view_16 = torch.ops.aten.view.default(bmm_1, [1, 8, 49, 128]);  bmm_1 = None
        permute_3 = torch.ops.aten.permute.default(view_16, [0, 1, 3, 2]);  view_16 = None
        clone = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_17 = torch.ops.aten.view.default(clone, [1, 1024, 7, 7]);  clone = None
        add_93 = torch.ops.aten.add.Tensor(view_17, add_91);  view_17 = add_91 = None
        iota = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_66 = torch.ops.prims.convert_element_type.default(iota, torch.float32);  iota = None
        add_94 = torch.ops.aten.add.Tensor(convert_element_type_66, 0.5);  convert_element_type_66 = None
        mul_129 = torch.ops.aten.mul.Tensor(add_94, 0.5);  add_94 = None
        sub_34 = torch.ops.aten.sub.Tensor(mul_129, 0.5);  mul_129 = None
        clamp_min = torch.ops.aten.clamp_min.default(sub_34, 0.0);  sub_34 = None
        view_18 = torch.ops.aten.view.default(clamp_min, [14, 1]);  clamp_min = None
        convert_element_type_67 = torch.ops.prims.convert_element_type.default(view_18, torch.int64)
        add_95 = torch.ops.aten.add.Tensor(convert_element_type_67, 1)
        clamp_max = torch.ops.aten.clamp_max.default(add_95, 6);  add_95 = None
        iota_1 = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_68 = torch.ops.prims.convert_element_type.default(iota_1, torch.float32);  iota_1 = None
        add_96 = torch.ops.aten.add.Tensor(convert_element_type_68, 0.5);  convert_element_type_68 = None
        mul_130 = torch.ops.aten.mul.Tensor(add_96, 0.5);  add_96 = None
        sub_35 = torch.ops.aten.sub.Tensor(mul_130, 0.5);  mul_130 = None
        clamp_min_1 = torch.ops.aten.clamp_min.default(sub_35, 0.0);  sub_35 = None
        convert_element_type_69 = torch.ops.prims.convert_element_type.default(clamp_min_1, torch.int64)
        add_97 = torch.ops.aten.add.Tensor(convert_element_type_69, 1)
        clamp_max_1 = torch.ops.aten.clamp_max.default(add_97, 6);  add_97 = None
        _unsafe_index = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, convert_element_type_67, convert_element_type_69])
        _unsafe_index_1 = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, convert_element_type_67, clamp_max_1])
        _unsafe_index_2 = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, clamp_max, convert_element_type_69])
        _unsafe_index_3 = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, clamp_max, clamp_max_1]);  add_93 = clamp_max = clamp_max_1 = None
        sub_36 = torch.ops.aten.sub.Tensor(clamp_min_1, convert_element_type_69);  clamp_min_1 = convert_element_type_69 = None
        clamp_min_2 = torch.ops.aten.clamp_min.default(sub_36, 0.0);  sub_36 = None
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_2, 1.0);  clamp_min_2 = None
        sub_37 = torch.ops.aten.sub.Tensor(_unsafe_index_1, _unsafe_index);  _unsafe_index_1 = None
        mul_131 = torch.ops.aten.mul.Tensor(sub_37, clamp_max_2);  sub_37 = None
        add_98 = torch.ops.aten.add.Tensor(_unsafe_index, mul_131);  _unsafe_index = mul_131 = None
        sub_38 = torch.ops.aten.sub.Tensor(_unsafe_index_3, _unsafe_index_2);  _unsafe_index_3 = None
        mul_132 = torch.ops.aten.mul.Tensor(sub_38, clamp_max_2);  sub_38 = clamp_max_2 = None
        add_99 = torch.ops.aten.add.Tensor(_unsafe_index_2, mul_132);  _unsafe_index_2 = mul_132 = None
        sub_39 = torch.ops.aten.sub.Tensor(view_18, convert_element_type_67);  view_18 = convert_element_type_67 = None
        clamp_min_3 = torch.ops.aten.clamp_min.default(sub_39, 0.0);  sub_39 = None
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_3, 1.0);  clamp_min_3 = None
        sub_40 = torch.ops.aten.sub.Tensor(add_99, add_98);  add_99 = None
        mul_133 = torch.ops.aten.mul.Tensor(sub_40, clamp_max_3);  sub_40 = clamp_max_3 = None
        add_100 = torch.ops.aten.add.Tensor(add_98, mul_133);  add_98 = mul_133 = None
        mul_134 = torch.ops.aten.mul.Tensor(add_100, 0.5)
        mul_135 = torch.ops.aten.mul.Tensor(add_100, 0.7071067811865476);  add_100 = None
        erf_18 = torch.ops.aten.erf.default(mul_135);  mul_135 = None
        add_101 = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_136 = torch.ops.aten.mul.Tensor(mul_134, add_101);  mul_134 = add_101 = None
        convolution_35 = torch.ops.aten.convolution.default(mul_136, arg212_1, arg213_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_136 = arg212_1 = arg213_1 = None
        add_102 = torch.ops.aten.add.Tensor(arg215_1, 1e-05);  arg215_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_265);  convolution_35 = unsqueeze_265 = None
        mul_137 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_267);  sub_41 = unsqueeze_267 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_138 = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_269);  mul_137 = unsqueeze_269 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_103 = torch.ops.aten.add.Tensor(mul_138, unsqueeze_271);  mul_138 = unsqueeze_271 = None
        view_20 = torch.ops.aten.view.default(arg218_1, [1, -1, 1, 1]);  arg218_1 = None
        mul_139 = torch.ops.aten.mul.Tensor(add_103, view_20);  add_103 = view_20 = None
        add_104 = torch.ops.aten.add.Tensor(add_81, mul_139);  add_81 = mul_139 = None
        convolution_36 = torch.ops.aten.convolution.default(add_104, arg219_1, arg220_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg219_1 = arg220_1 = None
        add_105 = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_273);  convolution_36 = unsqueeze_273 = None
        mul_140 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_275);  sub_42 = unsqueeze_275 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_141 = torch.ops.aten.mul.Tensor(mul_140, unsqueeze_277);  mul_140 = unsqueeze_277 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_106 = torch.ops.aten.add.Tensor(mul_141, unsqueeze_279);  mul_141 = unsqueeze_279 = None
        mul_142 = torch.ops.aten.mul.Tensor(add_106, 0.5)
        mul_143 = torch.ops.aten.mul.Tensor(add_106, 0.7071067811865476);  add_106 = None
        erf_19 = torch.ops.aten.erf.default(mul_143);  mul_143 = None
        add_107 = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_144 = torch.ops.aten.mul.Tensor(mul_142, add_107);  mul_142 = add_107 = None
        convolution_37 = torch.ops.aten.convolution.default(mul_144, arg225_1, arg226_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_144 = arg225_1 = arg226_1 = None
        add_108 = torch.ops.aten.add.Tensor(arg228_1, 1e-05);  arg228_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_281);  convolution_37 = unsqueeze_281 = None
        mul_145 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_283);  sub_43 = unsqueeze_283 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_146 = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_285);  mul_145 = unsqueeze_285 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_109 = torch.ops.aten.add.Tensor(mul_146, unsqueeze_287);  mul_146 = unsqueeze_287 = None
        mul_147 = torch.ops.aten.mul.Tensor(add_109, 0.5)
        mul_148 = torch.ops.aten.mul.Tensor(add_109, 0.7071067811865476);  add_109 = None
        erf_20 = torch.ops.aten.erf.default(mul_148);  mul_148 = None
        add_110 = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_149 = torch.ops.aten.mul.Tensor(mul_147, add_110);  mul_147 = add_110 = None
        convolution_38 = torch.ops.aten.convolution.default(mul_149, arg231_1, arg232_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_149 = arg231_1 = arg232_1 = None
        add_111 = torch.ops.aten.add.Tensor(arg234_1, 1e-05);  arg234_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_289);  convolution_38 = unsqueeze_289 = None
        mul_150 = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_291);  sub_44 = unsqueeze_291 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_151 = torch.ops.aten.mul.Tensor(mul_150, unsqueeze_293);  mul_150 = unsqueeze_293 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(arg236_1, -1);  arg236_1 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_112 = torch.ops.aten.add.Tensor(mul_151, unsqueeze_295);  mul_151 = unsqueeze_295 = None
        view_21 = torch.ops.aten.view.default(arg237_1, [1, -1, 1, 1]);  arg237_1 = None
        mul_152 = torch.ops.aten.mul.Tensor(add_112, view_21);  add_112 = view_21 = None
        add_113 = torch.ops.aten.add.Tensor(add_104, mul_152);  add_104 = mul_152 = None
        convolution_39 = torch.ops.aten.convolution.default(add_113, arg238_1, arg239_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg238_1 = arg239_1 = None
        add_114 = torch.ops.aten.add.Tensor(arg241_1, 1e-05);  arg241_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_297);  convolution_39 = unsqueeze_297 = None
        mul_153 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_299);  sub_45 = unsqueeze_299 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_154 = torch.ops.aten.mul.Tensor(mul_153, unsqueeze_301);  mul_153 = unsqueeze_301 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_115 = torch.ops.aten.add.Tensor(mul_154, unsqueeze_303);  mul_154 = unsqueeze_303 = None
        convolution_40 = torch.ops.aten.convolution.default(add_115, arg244_1, arg245_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg244_1 = arg245_1 = None
        add_116 = torch.ops.aten.add.Tensor(arg247_1, 1e-05);  arg247_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(arg246_1, -1);  arg246_1 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_305);  convolution_40 = unsqueeze_305 = None
        mul_155 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_307);  sub_46 = unsqueeze_307 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_156 = torch.ops.aten.mul.Tensor(mul_155, unsqueeze_309);  mul_155 = unsqueeze_309 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_117 = torch.ops.aten.add.Tensor(mul_156, unsqueeze_311);  mul_156 = unsqueeze_311 = None
        view_22 = torch.ops.aten.view.default(add_117, [1, 8, -1, 49]);  add_117 = None
        permute_4 = torch.ops.aten.permute.default(view_22, [0, 1, 3, 2]);  view_22 = None
        convolution_41 = torch.ops.aten.convolution.default(add_115, arg250_1, arg251_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg250_1 = arg251_1 = None
        add_118 = torch.ops.aten.add.Tensor(arg253_1, 1e-05);  arg253_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        sub_47 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_313);  convolution_41 = unsqueeze_313 = None
        mul_157 = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_315);  sub_47 = unsqueeze_315 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_158 = torch.ops.aten.mul.Tensor(mul_157, unsqueeze_317);  mul_157 = unsqueeze_317 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(arg255_1, -1);  arg255_1 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_119 = torch.ops.aten.add.Tensor(mul_158, unsqueeze_319);  mul_158 = unsqueeze_319 = None
        view_23 = torch.ops.aten.view.default(add_119, [1, 8, -1, 49]);  add_119 = None
        permute_5 = torch.ops.aten.permute.default(view_23, [0, 1, 2, 3]);  view_23 = None
        convolution_42 = torch.ops.aten.convolution.default(add_115, arg256_1, arg257_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_115 = arg256_1 = arg257_1 = None
        add_120 = torch.ops.aten.add.Tensor(arg259_1, 1e-05);  arg259_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        sub_48 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_321);  convolution_42 = unsqueeze_321 = None
        mul_159 = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_323);  sub_48 = unsqueeze_323 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_160 = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_325);  mul_159 = unsqueeze_325 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_121 = torch.ops.aten.add.Tensor(mul_160, unsqueeze_327);  mul_160 = unsqueeze_327 = None
        convolution_43 = torch.ops.aten.convolution.default(add_121, arg262_1, arg263_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  arg262_1 = arg263_1 = None
        add_122 = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        sub_49 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_329);  convolution_43 = unsqueeze_329 = None
        mul_161 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_331);  sub_49 = unsqueeze_331 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_162 = torch.ops.aten.mul.Tensor(mul_161, unsqueeze_333);  mul_161 = unsqueeze_333 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_123 = torch.ops.aten.add.Tensor(mul_162, unsqueeze_335);  mul_162 = unsqueeze_335 = None
        view_24 = torch.ops.aten.view.default(add_121, [1, 8, -1, 49]);  add_121 = None
        permute_6 = torch.ops.aten.permute.default(view_24, [0, 1, 3, 2]);  view_24 = None
        expand_4 = torch.ops.aten.expand.default(permute_4, [1, 8, 49, 32]);  permute_4 = None
        view_25 = torch.ops.aten.view.default(expand_4, [8, 49, 32]);  expand_4 = None
        expand_5 = torch.ops.aten.expand.default(permute_5, [1, 8, 32, 49]);  permute_5 = None
        view_26 = torch.ops.aten.view.default(expand_5, [8, 32, 49]);  expand_5 = None
        bmm_2 = torch.ops.aten.bmm.default(view_25, view_26);  view_25 = view_26 = None
        view_27 = torch.ops.aten.view.default(bmm_2, [1, 8, 49, 49]);  bmm_2 = None
        mul_163 = torch.ops.aten.mul.Tensor(view_27, 0.1767766952966369);  view_27 = None
        add_124 = torch.ops.aten.add.Tensor(mul_163, arg268_1);  mul_163 = arg268_1 = None
        convolution_44 = torch.ops.aten.convolution.default(add_124, arg269_1, arg270_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_124 = arg269_1 = arg270_1 = None
        amax_1 = torch.ops.aten.amax.default(convolution_44, [-1], True)
        sub_50 = torch.ops.aten.sub.Tensor(convolution_44, amax_1);  convolution_44 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_50);  sub_50 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_1 = torch.ops.aten.div.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
        convolution_45 = torch.ops.aten.convolution.default(div_1, arg271_1, arg272_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_1 = arg271_1 = arg272_1 = None
        expand_6 = torch.ops.aten.expand.default(convolution_45, [1, 8, 49, 49]);  convolution_45 = None
        view_28 = torch.ops.aten.view.default(expand_6, [8, 49, 49]);  expand_6 = None
        expand_7 = torch.ops.aten.expand.default(permute_6, [1, 8, 49, 128]);  permute_6 = None
        view_29 = torch.ops.aten.view.default(expand_7, [8, 49, 128]);  expand_7 = None
        bmm_3 = torch.ops.aten.bmm.default(view_28, view_29);  view_28 = view_29 = None
        view_30 = torch.ops.aten.view.default(bmm_3, [1, 8, 49, 128]);  bmm_3 = None
        permute_7 = torch.ops.aten.permute.default(view_30, [0, 1, 3, 2]);  view_30 = None
        clone_1 = torch.ops.aten.clone.default(permute_7, memory_format = torch.contiguous_format);  permute_7 = None
        view_31 = torch.ops.aten.view.default(clone_1, [1, 1024, 7, 7]);  clone_1 = None
        add_125 = torch.ops.aten.add.Tensor(view_31, add_123);  view_31 = add_123 = None
        iota_2 = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_88 = torch.ops.prims.convert_element_type.default(iota_2, torch.float32);  iota_2 = None
        add_126 = torch.ops.aten.add.Tensor(convert_element_type_88, 0.5);  convert_element_type_88 = None
        mul_164 = torch.ops.aten.mul.Tensor(add_126, 0.5);  add_126 = None
        sub_51 = torch.ops.aten.sub.Tensor(mul_164, 0.5);  mul_164 = None
        clamp_min_4 = torch.ops.aten.clamp_min.default(sub_51, 0.0);  sub_51 = None
        view_32 = torch.ops.aten.view.default(clamp_min_4, [14, 1]);  clamp_min_4 = None
        convert_element_type_89 = torch.ops.prims.convert_element_type.default(view_32, torch.int64)
        add_127 = torch.ops.aten.add.Tensor(convert_element_type_89, 1)
        clamp_max_4 = torch.ops.aten.clamp_max.default(add_127, 6);  add_127 = None
        iota_3 = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_90 = torch.ops.prims.convert_element_type.default(iota_3, torch.float32);  iota_3 = None
        add_128 = torch.ops.aten.add.Tensor(convert_element_type_90, 0.5);  convert_element_type_90 = None
        mul_165 = torch.ops.aten.mul.Tensor(add_128, 0.5);  add_128 = None
        sub_52 = torch.ops.aten.sub.Tensor(mul_165, 0.5);  mul_165 = None
        clamp_min_5 = torch.ops.aten.clamp_min.default(sub_52, 0.0);  sub_52 = None
        convert_element_type_91 = torch.ops.prims.convert_element_type.default(clamp_min_5, torch.int64)
        add_129 = torch.ops.aten.add.Tensor(convert_element_type_91, 1)
        clamp_max_5 = torch.ops.aten.clamp_max.default(add_129, 6);  add_129 = None
        _unsafe_index_4 = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, convert_element_type_89, convert_element_type_91])
        _unsafe_index_5 = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, convert_element_type_89, clamp_max_5])
        _unsafe_index_6 = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, clamp_max_4, convert_element_type_91])
        _unsafe_index_7 = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, clamp_max_4, clamp_max_5]);  add_125 = clamp_max_4 = clamp_max_5 = None
        sub_53 = torch.ops.aten.sub.Tensor(clamp_min_5, convert_element_type_91);  clamp_min_5 = convert_element_type_91 = None
        clamp_min_6 = torch.ops.aten.clamp_min.default(sub_53, 0.0);  sub_53 = None
        clamp_max_6 = torch.ops.aten.clamp_max.default(clamp_min_6, 1.0);  clamp_min_6 = None
        sub_54 = torch.ops.aten.sub.Tensor(_unsafe_index_5, _unsafe_index_4);  _unsafe_index_5 = None
        mul_166 = torch.ops.aten.mul.Tensor(sub_54, clamp_max_6);  sub_54 = None
        add_130 = torch.ops.aten.add.Tensor(_unsafe_index_4, mul_166);  _unsafe_index_4 = mul_166 = None
        sub_55 = torch.ops.aten.sub.Tensor(_unsafe_index_7, _unsafe_index_6);  _unsafe_index_7 = None
        mul_167 = torch.ops.aten.mul.Tensor(sub_55, clamp_max_6);  sub_55 = clamp_max_6 = None
        add_131 = torch.ops.aten.add.Tensor(_unsafe_index_6, mul_167);  _unsafe_index_6 = mul_167 = None
        sub_56 = torch.ops.aten.sub.Tensor(view_32, convert_element_type_89);  view_32 = convert_element_type_89 = None
        clamp_min_7 = torch.ops.aten.clamp_min.default(sub_56, 0.0);  sub_56 = None
        clamp_max_7 = torch.ops.aten.clamp_max.default(clamp_min_7, 1.0);  clamp_min_7 = None
        sub_57 = torch.ops.aten.sub.Tensor(add_131, add_130);  add_131 = None
        mul_168 = torch.ops.aten.mul.Tensor(sub_57, clamp_max_7);  sub_57 = clamp_max_7 = None
        add_132 = torch.ops.aten.add.Tensor(add_130, mul_168);  add_130 = mul_168 = None
        mul_169 = torch.ops.aten.mul.Tensor(add_132, 0.5)
        mul_170 = torch.ops.aten.mul.Tensor(add_132, 0.7071067811865476);  add_132 = None
        erf_21 = torch.ops.aten.erf.default(mul_170);  mul_170 = None
        add_133 = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_171 = torch.ops.aten.mul.Tensor(mul_169, add_133);  mul_169 = add_133 = None
        convolution_46 = torch.ops.aten.convolution.default(mul_171, arg273_1, arg274_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_171 = arg273_1 = arg274_1 = None
        add_134 = torch.ops.aten.add.Tensor(arg276_1, 1e-05);  arg276_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        sub_58 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_337);  convolution_46 = unsqueeze_337 = None
        mul_172 = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_339);  sub_58 = unsqueeze_339 = None
        unsqueeze_340 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_341 = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        mul_173 = torch.ops.aten.mul.Tensor(mul_172, unsqueeze_341);  mul_172 = unsqueeze_341 = None
        unsqueeze_342 = torch.ops.aten.unsqueeze.default(arg278_1, -1);  arg278_1 = None
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        add_135 = torch.ops.aten.add.Tensor(mul_173, unsqueeze_343);  mul_173 = unsqueeze_343 = None
        view_34 = torch.ops.aten.view.default(arg279_1, [1, -1, 1, 1]);  arg279_1 = None
        mul_174 = torch.ops.aten.mul.Tensor(add_135, view_34);  add_135 = view_34 = None
        add_136 = torch.ops.aten.add.Tensor(add_113, mul_174);  add_113 = mul_174 = None
        convolution_47 = torch.ops.aten.convolution.default(add_136, arg280_1, arg281_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg280_1 = arg281_1 = None
        add_137 = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_137);  add_137 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        sub_59 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_345);  convolution_47 = unsqueeze_345 = None
        mul_175 = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_347);  sub_59 = unsqueeze_347 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        mul_176 = torch.ops.aten.mul.Tensor(mul_175, unsqueeze_349);  mul_175 = unsqueeze_349 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        add_138 = torch.ops.aten.add.Tensor(mul_176, unsqueeze_351);  mul_176 = unsqueeze_351 = None
        mul_177 = torch.ops.aten.mul.Tensor(add_138, 0.5)
        mul_178 = torch.ops.aten.mul.Tensor(add_138, 0.7071067811865476);  add_138 = None
        erf_22 = torch.ops.aten.erf.default(mul_178);  mul_178 = None
        add_139 = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_179 = torch.ops.aten.mul.Tensor(mul_177, add_139);  mul_177 = add_139 = None
        convolution_48 = torch.ops.aten.convolution.default(mul_179, arg286_1, arg287_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_179 = arg286_1 = arg287_1 = None
        add_140 = torch.ops.aten.add.Tensor(arg289_1, 1e-05);  arg289_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(arg288_1, -1);  arg288_1 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        sub_60 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_353);  convolution_48 = unsqueeze_353 = None
        mul_180 = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_355);  sub_60 = unsqueeze_355 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        mul_181 = torch.ops.aten.mul.Tensor(mul_180, unsqueeze_357);  mul_180 = unsqueeze_357 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        add_141 = torch.ops.aten.add.Tensor(mul_181, unsqueeze_359);  mul_181 = unsqueeze_359 = None
        mul_182 = torch.ops.aten.mul.Tensor(add_141, 0.5)
        mul_183 = torch.ops.aten.mul.Tensor(add_141, 0.7071067811865476);  add_141 = None
        erf_23 = torch.ops.aten.erf.default(mul_183);  mul_183 = None
        add_142 = torch.ops.aten.add.Tensor(erf_23, 1);  erf_23 = None
        mul_184 = torch.ops.aten.mul.Tensor(mul_182, add_142);  mul_182 = add_142 = None
        convolution_49 = torch.ops.aten.convolution.default(mul_184, arg292_1, arg293_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_184 = arg292_1 = arg293_1 = None
        add_143 = torch.ops.aten.add.Tensor(arg295_1, 1e-05);  arg295_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(arg294_1, -1);  arg294_1 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        sub_61 = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_361);  convolution_49 = unsqueeze_361 = None
        mul_185 = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_363);  sub_61 = unsqueeze_363 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        mul_186 = torch.ops.aten.mul.Tensor(mul_185, unsqueeze_365);  mul_185 = unsqueeze_365 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(arg297_1, -1);  arg297_1 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        add_144 = torch.ops.aten.add.Tensor(mul_186, unsqueeze_367);  mul_186 = unsqueeze_367 = None
        view_35 = torch.ops.aten.view.default(arg298_1, [1, -1, 1, 1]);  arg298_1 = None
        mul_187 = torch.ops.aten.mul.Tensor(add_144, view_35);  add_144 = view_35 = None
        add_145 = torch.ops.aten.add.Tensor(add_136, mul_187);  add_136 = mul_187 = None
        convolution_50 = torch.ops.aten.convolution.default(add_145, arg299_1, arg300_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg299_1 = arg300_1 = None
        add_146 = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        sub_62 = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_369);  convolution_50 = unsqueeze_369 = None
        mul_188 = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_371);  sub_62 = unsqueeze_371 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_189 = torch.ops.aten.mul.Tensor(mul_188, unsqueeze_373);  mul_188 = unsqueeze_373 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(arg304_1, -1);  arg304_1 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        add_147 = torch.ops.aten.add.Tensor(mul_189, unsqueeze_375);  mul_189 = unsqueeze_375 = None
        convolution_51 = torch.ops.aten.convolution.default(add_145, arg305_1, arg306_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg305_1 = arg306_1 = None
        avg_pool2d = torch.ops.aten.avg_pool2d.default(add_145, [1, 1], [2, 2])
        add_148 = torch.ops.aten.add.Tensor(convolution_51, avg_pool2d);  convolution_51 = avg_pool2d = None
        convolution_52 = torch.ops.aten.convolution.default(add_148, arg307_1, arg308_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_148 = arg307_1 = arg308_1 = None
        add_149 = torch.ops.aten.add.Tensor(arg310_1, 1e-05);  arg310_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_149);  add_149 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_377 = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        unsqueeze_378 = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        sub_63 = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_377);  convolution_52 = unsqueeze_377 = None
        mul_190 = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_379);  sub_63 = unsqueeze_379 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(arg311_1, -1);  arg311_1 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_191 = torch.ops.aten.mul.Tensor(mul_190, unsqueeze_381);  mul_190 = unsqueeze_381 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(arg312_1, -1);  arg312_1 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        add_150 = torch.ops.aten.add.Tensor(mul_191, unsqueeze_383);  mul_191 = unsqueeze_383 = None
        view_36 = torch.ops.aten.view.default(add_150, [1, 8, -1, 49]);  add_150 = None
        permute_8 = torch.ops.aten.permute.default(view_36, [0, 1, 3, 2]);  view_36 = None
        convolution_53 = torch.ops.aten.convolution.default(add_145, arg313_1, arg314_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg313_1 = arg314_1 = None
        add_151 = torch.ops.aten.add.Tensor(arg316_1, 1e-05);  arg316_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        sub_64 = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_385);  convolution_53 = unsqueeze_385 = None
        mul_192 = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_387);  sub_64 = unsqueeze_387 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        mul_193 = torch.ops.aten.mul.Tensor(mul_192, unsqueeze_389);  mul_192 = unsqueeze_389 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(arg318_1, -1);  arg318_1 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        add_152 = torch.ops.aten.add.Tensor(mul_193, unsqueeze_391);  mul_193 = unsqueeze_391 = None
        view_37 = torch.ops.aten.view.default(add_152, [1, 8, -1, 196]);  add_152 = None
        permute_9 = torch.ops.aten.permute.default(view_37, [0, 1, 2, 3]);  view_37 = None
        convolution_54 = torch.ops.aten.convolution.default(add_145, arg319_1, arg320_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_145 = arg319_1 = arg320_1 = None
        add_153 = torch.ops.aten.add.Tensor(arg322_1, 1e-05);  arg322_1 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(arg321_1, -1);  arg321_1 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        sub_65 = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_393);  convolution_54 = unsqueeze_393 = None
        mul_194 = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_395);  sub_65 = unsqueeze_395 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        mul_195 = torch.ops.aten.mul.Tensor(mul_194, unsqueeze_397);  mul_194 = unsqueeze_397 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(arg324_1, -1);  arg324_1 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        add_154 = torch.ops.aten.add.Tensor(mul_195, unsqueeze_399);  mul_195 = unsqueeze_399 = None
        convolution_55 = torch.ops.aten.convolution.default(add_154, arg325_1, arg326_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 512);  arg325_1 = arg326_1 = None
        add_155 = torch.ops.aten.add.Tensor(arg328_1, 1e-05);  arg328_1 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(arg327_1, -1);  arg327_1 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        sub_66 = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_401);  convolution_55 = unsqueeze_401 = None
        mul_196 = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_403);  sub_66 = unsqueeze_403 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(arg329_1, -1);  arg329_1 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_197 = torch.ops.aten.mul.Tensor(mul_196, unsqueeze_405);  mul_196 = unsqueeze_405 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(arg330_1, -1);  arg330_1 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_156 = torch.ops.aten.add.Tensor(mul_197, unsqueeze_407);  mul_197 = unsqueeze_407 = None
        view_38 = torch.ops.aten.view.default(add_154, [1, 8, -1, 196]);  add_154 = None
        permute_10 = torch.ops.aten.permute.default(view_38, [0, 1, 3, 2]);  view_38 = None
        expand_8 = torch.ops.aten.expand.default(permute_8, [1, 8, 49, 16]);  permute_8 = None
        view_39 = torch.ops.aten.view.default(expand_8, [8, 49, 16]);  expand_8 = None
        expand_9 = torch.ops.aten.expand.default(permute_9, [1, 8, 16, 196]);  permute_9 = None
        view_40 = torch.ops.aten.view.default(expand_9, [8, 16, 196]);  expand_9 = None
        bmm_4 = torch.ops.aten.bmm.default(view_39, view_40);  view_39 = view_40 = None
        view_41 = torch.ops.aten.view.default(bmm_4, [1, 8, 49, 196]);  bmm_4 = None
        mul_198 = torch.ops.aten.mul.Tensor(view_41, 0.25);  view_41 = None
        add_157 = torch.ops.aten.add.Tensor(mul_198, arg331_1);  mul_198 = arg331_1 = None
        amax_2 = torch.ops.aten.amax.default(add_157, [-1], True)
        sub_67 = torch.ops.aten.sub.Tensor(add_157, amax_2);  add_157 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_67);  sub_67 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_2, [-1], True)
        div_2 = torch.ops.aten.div.Tensor(exp_2, sum_3);  exp_2 = sum_3 = None
        expand_10 = torch.ops.aten.expand.default(div_2, [1, 8, 49, 196]);  div_2 = None
        view_42 = torch.ops.aten.view.default(expand_10, [8, 49, 196]);  expand_10 = None
        expand_11 = torch.ops.aten.expand.default(permute_10, [1, 8, 196, 64]);  permute_10 = None
        view_43 = torch.ops.aten.view.default(expand_11, [8, 196, 64]);  expand_11 = None
        bmm_5 = torch.ops.aten.bmm.default(view_42, view_43);  view_42 = view_43 = None
        view_44 = torch.ops.aten.view.default(bmm_5, [1, 8, 49, 64]);  bmm_5 = None
        permute_11 = torch.ops.aten.permute.default(view_44, [0, 1, 3, 2]);  view_44 = None
        clone_2 = torch.ops.aten.clone.default(permute_11, memory_format = torch.contiguous_format);  permute_11 = None
        view_45 = torch.ops.aten.view.default(clone_2, [1, 512, 7, 7]);  clone_2 = None
        add_158 = torch.ops.aten.add.Tensor(view_45, add_156);  view_45 = add_156 = None
        mul_199 = torch.ops.aten.mul.Tensor(add_158, 0.5)
        mul_200 = torch.ops.aten.mul.Tensor(add_158, 0.7071067811865476);  add_158 = None
        erf_24 = torch.ops.aten.erf.default(mul_200);  mul_200 = None
        add_159 = torch.ops.aten.add.Tensor(erf_24, 1);  erf_24 = None
        mul_201 = torch.ops.aten.mul.Tensor(mul_199, add_159);  mul_199 = add_159 = None
        convolution_56 = torch.ops.aten.convolution.default(mul_201, arg332_1, arg333_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_201 = arg332_1 = arg333_1 = None
        add_160 = torch.ops.aten.add.Tensor(arg335_1, 1e-05);  arg335_1 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_160);  add_160 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(arg334_1, -1);  arg334_1 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        sub_68 = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_409);  convolution_56 = unsqueeze_409 = None
        mul_202 = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_411);  sub_68 = unsqueeze_411 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(arg336_1, -1);  arg336_1 = None
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_203 = torch.ops.aten.mul.Tensor(mul_202, unsqueeze_413);  mul_202 = unsqueeze_413 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_161 = torch.ops.aten.add.Tensor(mul_203, unsqueeze_415);  mul_203 = unsqueeze_415 = None
        add_162 = torch.ops.aten.add.Tensor(add_161, add_147);  add_161 = add_147 = None
        convolution_57 = torch.ops.aten.convolution.default(add_162, arg338_1, arg339_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg338_1 = arg339_1 = None
        add_163 = torch.ops.aten.add.Tensor(arg341_1, 1e-05);  arg341_1 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(arg340_1, -1);  arg340_1 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        sub_69 = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_417);  convolution_57 = unsqueeze_417 = None
        mul_204 = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_419);  sub_69 = unsqueeze_419 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        mul_205 = torch.ops.aten.mul.Tensor(mul_204, unsqueeze_421);  mul_204 = unsqueeze_421 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(arg343_1, -1);  arg343_1 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        add_164 = torch.ops.aten.add.Tensor(mul_205, unsqueeze_423);  mul_205 = unsqueeze_423 = None
        mul_206 = torch.ops.aten.mul.Tensor(add_164, 0.5)
        mul_207 = torch.ops.aten.mul.Tensor(add_164, 0.7071067811865476);  add_164 = None
        erf_25 = torch.ops.aten.erf.default(mul_207);  mul_207 = None
        add_165 = torch.ops.aten.add.Tensor(erf_25, 1);  erf_25 = None
        mul_208 = torch.ops.aten.mul.Tensor(mul_206, add_165);  mul_206 = add_165 = None
        convolution_58 = torch.ops.aten.convolution.default(mul_208, arg344_1, arg345_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 704);  mul_208 = arg344_1 = arg345_1 = None
        add_166 = torch.ops.aten.add.Tensor(arg347_1, 1e-05);  arg347_1 = None
        rsqrt_53 = torch.ops.aten.rsqrt.default(add_166);  add_166 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        sub_70 = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_425);  convolution_58 = unsqueeze_425 = None
        mul_209 = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_427);  sub_70 = unsqueeze_427 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(arg348_1, -1);  arg348_1 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_210 = torch.ops.aten.mul.Tensor(mul_209, unsqueeze_429);  mul_209 = unsqueeze_429 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(arg349_1, -1);  arg349_1 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        add_167 = torch.ops.aten.add.Tensor(mul_210, unsqueeze_431);  mul_210 = unsqueeze_431 = None
        mul_211 = torch.ops.aten.mul.Tensor(add_167, 0.5)
        mul_212 = torch.ops.aten.mul.Tensor(add_167, 0.7071067811865476);  add_167 = None
        erf_26 = torch.ops.aten.erf.default(mul_212);  mul_212 = None
        add_168 = torch.ops.aten.add.Tensor(erf_26, 1);  erf_26 = None
        mul_213 = torch.ops.aten.mul.Tensor(mul_211, add_168);  mul_211 = add_168 = None
        convolution_59 = torch.ops.aten.convolution.default(mul_213, arg350_1, arg351_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_213 = arg350_1 = arg351_1 = None
        add_169 = torch.ops.aten.add.Tensor(arg353_1, 1e-05);  arg353_1 = None
        rsqrt_54 = torch.ops.aten.rsqrt.default(add_169);  add_169 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(arg352_1, -1);  arg352_1 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        sub_71 = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_433);  convolution_59 = unsqueeze_433 = None
        mul_214 = torch.ops.aten.mul.Tensor(sub_71, unsqueeze_435);  sub_71 = unsqueeze_435 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(arg354_1, -1);  arg354_1 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        mul_215 = torch.ops.aten.mul.Tensor(mul_214, unsqueeze_437);  mul_214 = unsqueeze_437 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(arg355_1, -1);  arg355_1 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        add_170 = torch.ops.aten.add.Tensor(mul_215, unsqueeze_439);  mul_215 = unsqueeze_439 = None
        view_46 = torch.ops.aten.view.default(arg356_1, [1, -1, 1, 1]);  arg356_1 = None
        mul_216 = torch.ops.aten.mul.Tensor(add_170, view_46);  add_170 = view_46 = None
        add_171 = torch.ops.aten.add.Tensor(add_162, mul_216);  add_162 = mul_216 = None
        convolution_60 = torch.ops.aten.convolution.default(add_171, arg357_1, arg358_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg357_1 = arg358_1 = None
        add_172 = torch.ops.aten.add.Tensor(arg360_1, 1e-05);  arg360_1 = None
        rsqrt_55 = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(arg359_1, -1);  arg359_1 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        sub_72 = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_441);  convolution_60 = unsqueeze_441 = None
        mul_217 = torch.ops.aten.mul.Tensor(sub_72, unsqueeze_443);  sub_72 = unsqueeze_443 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_218 = torch.ops.aten.mul.Tensor(mul_217, unsqueeze_445);  mul_217 = unsqueeze_445 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(arg362_1, -1);  arg362_1 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        add_173 = torch.ops.aten.add.Tensor(mul_218, unsqueeze_447);  mul_218 = unsqueeze_447 = None
        mul_219 = torch.ops.aten.mul.Tensor(add_173, 0.5)
        mul_220 = torch.ops.aten.mul.Tensor(add_173, 0.7071067811865476);  add_173 = None
        erf_27 = torch.ops.aten.erf.default(mul_220);  mul_220 = None
        add_174 = torch.ops.aten.add.Tensor(erf_27, 1);  erf_27 = None
        mul_221 = torch.ops.aten.mul.Tensor(mul_219, add_174);  mul_219 = add_174 = None
        convolution_61 = torch.ops.aten.convolution.default(mul_221, arg363_1, arg364_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  mul_221 = arg363_1 = arg364_1 = None
        add_175 = torch.ops.aten.add.Tensor(arg366_1, 1e-05);  arg366_1 = None
        rsqrt_56 = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        sub_73 = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_449);  convolution_61 = unsqueeze_449 = None
        mul_222 = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_451);  sub_73 = unsqueeze_451 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(arg367_1, -1);  arg367_1 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_223 = torch.ops.aten.mul.Tensor(mul_222, unsqueeze_453);  mul_222 = unsqueeze_453 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(arg368_1, -1);  arg368_1 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_176 = torch.ops.aten.add.Tensor(mul_223, unsqueeze_455);  mul_223 = unsqueeze_455 = None
        mul_224 = torch.ops.aten.mul.Tensor(add_176, 0.5)
        mul_225 = torch.ops.aten.mul.Tensor(add_176, 0.7071067811865476);  add_176 = None
        erf_28 = torch.ops.aten.erf.default(mul_225);  mul_225 = None
        add_177 = torch.ops.aten.add.Tensor(erf_28, 1);  erf_28 = None
        mul_226 = torch.ops.aten.mul.Tensor(mul_224, add_177);  mul_224 = add_177 = None
        convolution_62 = torch.ops.aten.convolution.default(mul_226, arg369_1, arg370_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_226 = arg369_1 = arg370_1 = None
        add_178 = torch.ops.aten.add.Tensor(arg372_1, 1e-05);  arg372_1 = None
        rsqrt_57 = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(arg371_1, -1);  arg371_1 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        sub_74 = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_457);  convolution_62 = unsqueeze_457 = None
        mul_227 = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_459);  sub_74 = unsqueeze_459 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(arg373_1, -1);  arg373_1 = None
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_228 = torch.ops.aten.mul.Tensor(mul_227, unsqueeze_461);  mul_227 = unsqueeze_461 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_179 = torch.ops.aten.add.Tensor(mul_228, unsqueeze_463);  mul_228 = unsqueeze_463 = None
        view_47 = torch.ops.aten.view.default(arg375_1, [1, -1, 1, 1]);  arg375_1 = None
        mul_229 = torch.ops.aten.mul.Tensor(add_179, view_47);  add_179 = view_47 = None
        add_180 = torch.ops.aten.add.Tensor(add_171, mul_229);  add_171 = mul_229 = None
        convolution_63 = torch.ops.aten.convolution.default(add_180, arg376_1, arg377_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg376_1 = arg377_1 = None
        add_181 = torch.ops.aten.add.Tensor(arg379_1, 1e-05);  arg379_1 = None
        rsqrt_58 = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(arg378_1, -1);  arg378_1 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        sub_75 = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_465);  convolution_63 = unsqueeze_465 = None
        mul_230 = torch.ops.aten.mul.Tensor(sub_75, unsqueeze_467);  sub_75 = unsqueeze_467 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_231 = torch.ops.aten.mul.Tensor(mul_230, unsqueeze_469);  mul_230 = unsqueeze_469 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(arg381_1, -1);  arg381_1 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_182 = torch.ops.aten.add.Tensor(mul_231, unsqueeze_471);  mul_231 = unsqueeze_471 = None
        view_48 = torch.ops.aten.view.default(add_182, [1, 8, -1, 49]);  add_182 = None
        permute_12 = torch.ops.aten.permute.default(view_48, [0, 1, 3, 2]);  view_48 = None
        convolution_64 = torch.ops.aten.convolution.default(add_180, arg382_1, arg383_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg382_1 = arg383_1 = None
        add_183 = torch.ops.aten.add.Tensor(arg385_1, 1e-05);  arg385_1 = None
        rsqrt_59 = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        sub_76 = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_473);  convolution_64 = unsqueeze_473 = None
        mul_232 = torch.ops.aten.mul.Tensor(sub_76, unsqueeze_475);  sub_76 = unsqueeze_475 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(arg386_1, -1);  arg386_1 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_233 = torch.ops.aten.mul.Tensor(mul_232, unsqueeze_477);  mul_232 = unsqueeze_477 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(arg387_1, -1);  arg387_1 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_184 = torch.ops.aten.add.Tensor(mul_233, unsqueeze_479);  mul_233 = unsqueeze_479 = None
        view_49 = torch.ops.aten.view.default(add_184, [1, 8, -1, 49]);  add_184 = None
        permute_13 = torch.ops.aten.permute.default(view_49, [0, 1, 2, 3]);  view_49 = None
        convolution_65 = torch.ops.aten.convolution.default(add_180, arg388_1, arg389_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg388_1 = arg389_1 = None
        add_185 = torch.ops.aten.add.Tensor(arg391_1, 1e-05);  arg391_1 = None
        rsqrt_60 = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(arg390_1, -1);  arg390_1 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        sub_77 = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_481);  convolution_65 = unsqueeze_481 = None
        mul_234 = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_483);  sub_77 = unsqueeze_483 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(arg392_1, -1);  arg392_1 = None
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_235 = torch.ops.aten.mul.Tensor(mul_234, unsqueeze_485);  mul_234 = unsqueeze_485 = None
        unsqueeze_486 = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_186 = torch.ops.aten.add.Tensor(mul_235, unsqueeze_487);  mul_235 = unsqueeze_487 = None
        convolution_66 = torch.ops.aten.convolution.default(add_186, arg394_1, arg395_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  arg394_1 = arg395_1 = None
        add_187 = torch.ops.aten.add.Tensor(arg397_1, 1e-05);  arg397_1 = None
        rsqrt_61 = torch.ops.aten.rsqrt.default(add_187);  add_187 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(arg396_1, -1);  arg396_1 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        sub_78 = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_489);  convolution_66 = unsqueeze_489 = None
        mul_236 = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_491);  sub_78 = unsqueeze_491 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_237 = torch.ops.aten.mul.Tensor(mul_236, unsqueeze_493);  mul_236 = unsqueeze_493 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(arg399_1, -1);  arg399_1 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_188 = torch.ops.aten.add.Tensor(mul_237, unsqueeze_495);  mul_237 = unsqueeze_495 = None
        view_50 = torch.ops.aten.view.default(add_186, [1, 8, -1, 49]);  add_186 = None
        permute_14 = torch.ops.aten.permute.default(view_50, [0, 1, 3, 2]);  view_50 = None
        expand_12 = torch.ops.aten.expand.default(permute_12, [1, 8, 49, 32]);  permute_12 = None
        view_51 = torch.ops.aten.view.default(expand_12, [8, 49, 32]);  expand_12 = None
        expand_13 = torch.ops.aten.expand.default(permute_13, [1, 8, 32, 49]);  permute_13 = None
        view_52 = torch.ops.aten.view.default(expand_13, [8, 32, 49]);  expand_13 = None
        bmm_6 = torch.ops.aten.bmm.default(view_51, view_52);  view_51 = view_52 = None
        view_53 = torch.ops.aten.view.default(bmm_6, [1, 8, 49, 49]);  bmm_6 = None
        mul_238 = torch.ops.aten.mul.Tensor(view_53, 0.1767766952966369);  view_53 = None
        add_189 = torch.ops.aten.add.Tensor(mul_238, arg400_1);  mul_238 = arg400_1 = None
        convolution_67 = torch.ops.aten.convolution.default(add_189, arg401_1, arg402_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_189 = arg401_1 = arg402_1 = None
        amax_3 = torch.ops.aten.amax.default(convolution_67, [-1], True)
        sub_79 = torch.ops.aten.sub.Tensor(convolution_67, amax_3);  convolution_67 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_79);  sub_79 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_3 = torch.ops.aten.div.Tensor(exp_3, sum_4);  exp_3 = sum_4 = None
        convolution_68 = torch.ops.aten.convolution.default(div_3, arg403_1, arg404_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_3 = arg403_1 = arg404_1 = None
        expand_14 = torch.ops.aten.expand.default(convolution_68, [1, 8, 49, 49]);  convolution_68 = None
        view_54 = torch.ops.aten.view.default(expand_14, [8, 49, 49]);  expand_14 = None
        expand_15 = torch.ops.aten.expand.default(permute_14, [1, 8, 49, 128]);  permute_14 = None
        view_55 = torch.ops.aten.view.default(expand_15, [8, 49, 128]);  expand_15 = None
        bmm_7 = torch.ops.aten.bmm.default(view_54, view_55);  view_54 = view_55 = None
        view_56 = torch.ops.aten.view.default(bmm_7, [1, 8, 49, 128]);  bmm_7 = None
        permute_15 = torch.ops.aten.permute.default(view_56, [0, 1, 3, 2]);  view_56 = None
        clone_3 = torch.ops.aten.clone.default(permute_15, memory_format = torch.contiguous_format);  permute_15 = None
        view_57 = torch.ops.aten.view.default(clone_3, [1, 1024, 7, 7]);  clone_3 = None
        add_190 = torch.ops.aten.add.Tensor(view_57, add_188);  view_57 = add_188 = None
        mul_239 = torch.ops.aten.mul.Tensor(add_190, 0.5)
        mul_240 = torch.ops.aten.mul.Tensor(add_190, 0.7071067811865476);  add_190 = None
        erf_29 = torch.ops.aten.erf.default(mul_240);  mul_240 = None
        add_191 = torch.ops.aten.add.Tensor(erf_29, 1);  erf_29 = None
        mul_241 = torch.ops.aten.mul.Tensor(mul_239, add_191);  mul_239 = add_191 = None
        convolution_69 = torch.ops.aten.convolution.default(mul_241, arg405_1, arg406_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_241 = arg405_1 = arg406_1 = None
        add_192 = torch.ops.aten.add.Tensor(arg408_1, 1e-05);  arg408_1 = None
        rsqrt_62 = torch.ops.aten.rsqrt.default(add_192);  add_192 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(arg407_1, -1);  arg407_1 = None
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        sub_80 = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_497);  convolution_69 = unsqueeze_497 = None
        mul_242 = torch.ops.aten.mul.Tensor(sub_80, unsqueeze_499);  sub_80 = unsqueeze_499 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(arg409_1, -1);  arg409_1 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_243 = torch.ops.aten.mul.Tensor(mul_242, unsqueeze_501);  mul_242 = unsqueeze_501 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(arg410_1, -1);  arg410_1 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_193 = torch.ops.aten.add.Tensor(mul_243, unsqueeze_503);  mul_243 = unsqueeze_503 = None
        view_58 = torch.ops.aten.view.default(arg411_1, [1, -1, 1, 1]);  arg411_1 = None
        mul_244 = torch.ops.aten.mul.Tensor(add_193, view_58);  add_193 = view_58 = None
        add_194 = torch.ops.aten.add.Tensor(add_180, mul_244);  add_180 = mul_244 = None
        convolution_70 = torch.ops.aten.convolution.default(add_194, arg412_1, arg413_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg412_1 = arg413_1 = None
        add_195 = torch.ops.aten.add.Tensor(arg415_1, 1e-05);  arg415_1 = None
        rsqrt_63 = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(arg414_1, -1);  arg414_1 = None
        unsqueeze_505 = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        unsqueeze_506 = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_507 = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        sub_81 = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_505);  convolution_70 = unsqueeze_505 = None
        mul_245 = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_507);  sub_81 = unsqueeze_507 = None
        unsqueeze_508 = torch.ops.aten.unsqueeze.default(arg416_1, -1);  arg416_1 = None
        unsqueeze_509 = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        mul_246 = torch.ops.aten.mul.Tensor(mul_245, unsqueeze_509);  mul_245 = unsqueeze_509 = None
        unsqueeze_510 = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        add_196 = torch.ops.aten.add.Tensor(mul_246, unsqueeze_511);  mul_246 = unsqueeze_511 = None
        mul_247 = torch.ops.aten.mul.Tensor(add_196, 0.5)
        mul_248 = torch.ops.aten.mul.Tensor(add_196, 0.7071067811865476);  add_196 = None
        erf_30 = torch.ops.aten.erf.default(mul_248);  mul_248 = None
        add_197 = torch.ops.aten.add.Tensor(erf_30, 1);  erf_30 = None
        mul_249 = torch.ops.aten.mul.Tensor(mul_247, add_197);  mul_247 = add_197 = None
        convolution_71 = torch.ops.aten.convolution.default(mul_249, arg418_1, arg419_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  mul_249 = arg418_1 = arg419_1 = None
        add_198 = torch.ops.aten.add.Tensor(arg421_1, 1e-05);  arg421_1 = None
        rsqrt_64 = torch.ops.aten.rsqrt.default(add_198);  add_198 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_513 = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        unsqueeze_514 = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_515 = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        sub_82 = torch.ops.aten.sub.Tensor(convolution_71, unsqueeze_513);  convolution_71 = unsqueeze_513 = None
        mul_250 = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_515);  sub_82 = unsqueeze_515 = None
        unsqueeze_516 = torch.ops.aten.unsqueeze.default(arg422_1, -1);  arg422_1 = None
        unsqueeze_517 = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_251 = torch.ops.aten.mul.Tensor(mul_250, unsqueeze_517);  mul_250 = unsqueeze_517 = None
        unsqueeze_518 = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_199 = torch.ops.aten.add.Tensor(mul_251, unsqueeze_519);  mul_251 = unsqueeze_519 = None
        mul_252 = torch.ops.aten.mul.Tensor(add_199, 0.5)
        mul_253 = torch.ops.aten.mul.Tensor(add_199, 0.7071067811865476);  add_199 = None
        erf_31 = torch.ops.aten.erf.default(mul_253);  mul_253 = None
        add_200 = torch.ops.aten.add.Tensor(erf_31, 1);  erf_31 = None
        mul_254 = torch.ops.aten.mul.Tensor(mul_252, add_200);  mul_252 = add_200 = None
        convolution_72 = torch.ops.aten.convolution.default(mul_254, arg424_1, arg425_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_254 = arg424_1 = arg425_1 = None
        add_201 = torch.ops.aten.add.Tensor(arg427_1, 1e-05);  arg427_1 = None
        rsqrt_65 = torch.ops.aten.rsqrt.default(add_201);  add_201 = None
        unsqueeze_520 = torch.ops.aten.unsqueeze.default(arg426_1, -1);  arg426_1 = None
        unsqueeze_521 = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        unsqueeze_522 = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        sub_83 = torch.ops.aten.sub.Tensor(convolution_72, unsqueeze_521);  convolution_72 = unsqueeze_521 = None
        mul_255 = torch.ops.aten.mul.Tensor(sub_83, unsqueeze_523);  sub_83 = unsqueeze_523 = None
        unsqueeze_524 = torch.ops.aten.unsqueeze.default(arg428_1, -1);  arg428_1 = None
        unsqueeze_525 = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        mul_256 = torch.ops.aten.mul.Tensor(mul_255, unsqueeze_525);  mul_255 = unsqueeze_525 = None
        unsqueeze_526 = torch.ops.aten.unsqueeze.default(arg429_1, -1);  arg429_1 = None
        unsqueeze_527 = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        add_202 = torch.ops.aten.add.Tensor(mul_256, unsqueeze_527);  mul_256 = unsqueeze_527 = None
        view_59 = torch.ops.aten.view.default(arg430_1, [1, -1, 1, 1]);  arg430_1 = None
        mul_257 = torch.ops.aten.mul.Tensor(add_202, view_59);  add_202 = view_59 = None
        add_203 = torch.ops.aten.add.Tensor(add_194, mul_257);  add_194 = mul_257 = None
        convolution_73 = torch.ops.aten.convolution.default(add_203, arg431_1, arg432_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg431_1 = arg432_1 = None
        add_204 = torch.ops.aten.add.Tensor(arg434_1, 1e-05);  arg434_1 = None
        rsqrt_66 = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        unsqueeze_528 = torch.ops.aten.unsqueeze.default(arg433_1, -1);  arg433_1 = None
        unsqueeze_529 = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        unsqueeze_530 = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_531 = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        sub_84 = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_529);  convolution_73 = unsqueeze_529 = None
        mul_258 = torch.ops.aten.mul.Tensor(sub_84, unsqueeze_531);  sub_84 = unsqueeze_531 = None
        unsqueeze_532 = torch.ops.aten.unsqueeze.default(arg435_1, -1);  arg435_1 = None
        unsqueeze_533 = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        mul_259 = torch.ops.aten.mul.Tensor(mul_258, unsqueeze_533);  mul_258 = unsqueeze_533 = None
        unsqueeze_534 = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_535 = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        add_205 = torch.ops.aten.add.Tensor(mul_259, unsqueeze_535);  mul_259 = unsqueeze_535 = None
        view_60 = torch.ops.aten.view.default(add_205, [1, 8, -1, 49]);  add_205 = None
        permute_16 = torch.ops.aten.permute.default(view_60, [0, 1, 3, 2]);  view_60 = None
        convolution_74 = torch.ops.aten.convolution.default(add_203, arg437_1, arg438_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg437_1 = arg438_1 = None
        add_206 = torch.ops.aten.add.Tensor(arg440_1, 1e-05);  arg440_1 = None
        rsqrt_67 = torch.ops.aten.rsqrt.default(add_206);  add_206 = None
        unsqueeze_536 = torch.ops.aten.unsqueeze.default(arg439_1, -1);  arg439_1 = None
        unsqueeze_537 = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        unsqueeze_538 = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_539 = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        sub_85 = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_537);  convolution_74 = unsqueeze_537 = None
        mul_260 = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_539);  sub_85 = unsqueeze_539 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(arg441_1, -1);  arg441_1 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        mul_261 = torch.ops.aten.mul.Tensor(mul_260, unsqueeze_541);  mul_260 = unsqueeze_541 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(arg442_1, -1);  arg442_1 = None
        unsqueeze_543 = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        add_207 = torch.ops.aten.add.Tensor(mul_261, unsqueeze_543);  mul_261 = unsqueeze_543 = None
        view_61 = torch.ops.aten.view.default(add_207, [1, 8, -1, 49]);  add_207 = None
        permute_17 = torch.ops.aten.permute.default(view_61, [0, 1, 2, 3]);  view_61 = None
        convolution_75 = torch.ops.aten.convolution.default(add_203, arg443_1, arg444_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg443_1 = arg444_1 = None
        add_208 = torch.ops.aten.add.Tensor(arg446_1, 1e-05);  arg446_1 = None
        rsqrt_68 = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        unsqueeze_544 = torch.ops.aten.unsqueeze.default(arg445_1, -1);  arg445_1 = None
        unsqueeze_545 = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        unsqueeze_546 = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_547 = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        sub_86 = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_545);  convolution_75 = unsqueeze_545 = None
        mul_262 = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_547);  sub_86 = unsqueeze_547 = None
        unsqueeze_548 = torch.ops.aten.unsqueeze.default(arg447_1, -1);  arg447_1 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        mul_263 = torch.ops.aten.mul.Tensor(mul_262, unsqueeze_549);  mul_262 = unsqueeze_549 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(arg448_1, -1);  arg448_1 = None
        unsqueeze_551 = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        add_209 = torch.ops.aten.add.Tensor(mul_263, unsqueeze_551);  mul_263 = unsqueeze_551 = None
        convolution_76 = torch.ops.aten.convolution.default(add_209, arg449_1, arg450_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  arg449_1 = arg450_1 = None
        add_210 = torch.ops.aten.add.Tensor(arg452_1, 1e-05);  arg452_1 = None
        rsqrt_69 = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        unsqueeze_552 = torch.ops.aten.unsqueeze.default(arg451_1, -1);  arg451_1 = None
        unsqueeze_553 = torch.ops.aten.unsqueeze.default(unsqueeze_552, -1);  unsqueeze_552 = None
        unsqueeze_554 = torch.ops.aten.unsqueeze.default(rsqrt_69, -1);  rsqrt_69 = None
        unsqueeze_555 = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        sub_87 = torch.ops.aten.sub.Tensor(convolution_76, unsqueeze_553);  convolution_76 = unsqueeze_553 = None
        mul_264 = torch.ops.aten.mul.Tensor(sub_87, unsqueeze_555);  sub_87 = unsqueeze_555 = None
        unsqueeze_556 = torch.ops.aten.unsqueeze.default(arg453_1, -1);  arg453_1 = None
        unsqueeze_557 = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        mul_265 = torch.ops.aten.mul.Tensor(mul_264, unsqueeze_557);  mul_264 = unsqueeze_557 = None
        unsqueeze_558 = torch.ops.aten.unsqueeze.default(arg454_1, -1);  arg454_1 = None
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        add_211 = torch.ops.aten.add.Tensor(mul_265, unsqueeze_559);  mul_265 = unsqueeze_559 = None
        view_62 = torch.ops.aten.view.default(add_209, [1, 8, -1, 49]);  add_209 = None
        permute_18 = torch.ops.aten.permute.default(view_62, [0, 1, 3, 2]);  view_62 = None
        expand_16 = torch.ops.aten.expand.default(permute_16, [1, 8, 49, 32]);  permute_16 = None
        view_63 = torch.ops.aten.view.default(expand_16, [8, 49, 32]);  expand_16 = None
        expand_17 = torch.ops.aten.expand.default(permute_17, [1, 8, 32, 49]);  permute_17 = None
        view_64 = torch.ops.aten.view.default(expand_17, [8, 32, 49]);  expand_17 = None
        bmm_8 = torch.ops.aten.bmm.default(view_63, view_64);  view_63 = view_64 = None
        view_65 = torch.ops.aten.view.default(bmm_8, [1, 8, 49, 49]);  bmm_8 = None
        mul_266 = torch.ops.aten.mul.Tensor(view_65, 0.1767766952966369);  view_65 = None
        add_212 = torch.ops.aten.add.Tensor(mul_266, arg455_1);  mul_266 = arg455_1 = None
        convolution_77 = torch.ops.aten.convolution.default(add_212, arg456_1, arg457_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_212 = arg456_1 = arg457_1 = None
        amax_4 = torch.ops.aten.amax.default(convolution_77, [-1], True)
        sub_88 = torch.ops.aten.sub.Tensor(convolution_77, amax_4);  convolution_77 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_88);  sub_88 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_4, [-1], True)
        div_4 = torch.ops.aten.div.Tensor(exp_4, sum_5);  exp_4 = sum_5 = None
        convolution_78 = torch.ops.aten.convolution.default(div_4, arg458_1, arg459_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg458_1 = arg459_1 = None
        expand_18 = torch.ops.aten.expand.default(convolution_78, [1, 8, 49, 49]);  convolution_78 = None
        view_66 = torch.ops.aten.view.default(expand_18, [8, 49, 49]);  expand_18 = None
        expand_19 = torch.ops.aten.expand.default(permute_18, [1, 8, 49, 128]);  permute_18 = None
        view_67 = torch.ops.aten.view.default(expand_19, [8, 49, 128]);  expand_19 = None
        bmm_9 = torch.ops.aten.bmm.default(view_66, view_67);  view_66 = view_67 = None
        view_68 = torch.ops.aten.view.default(bmm_9, [1, 8, 49, 128]);  bmm_9 = None
        permute_19 = torch.ops.aten.permute.default(view_68, [0, 1, 3, 2]);  view_68 = None
        clone_4 = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None
        view_69 = torch.ops.aten.view.default(clone_4, [1, 1024, 7, 7]);  clone_4 = None
        add_213 = torch.ops.aten.add.Tensor(view_69, add_211);  view_69 = add_211 = None
        mul_267 = torch.ops.aten.mul.Tensor(add_213, 0.5)
        mul_268 = torch.ops.aten.mul.Tensor(add_213, 0.7071067811865476);  add_213 = None
        erf_32 = torch.ops.aten.erf.default(mul_268);  mul_268 = None
        add_214 = torch.ops.aten.add.Tensor(erf_32, 1);  erf_32 = None
        mul_269 = torch.ops.aten.mul.Tensor(mul_267, add_214);  mul_267 = add_214 = None
        convolution_79 = torch.ops.aten.convolution.default(mul_269, arg460_1, arg461_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_269 = arg460_1 = arg461_1 = None
        add_215 = torch.ops.aten.add.Tensor(arg463_1, 1e-05);  arg463_1 = None
        rsqrt_70 = torch.ops.aten.rsqrt.default(add_215);  add_215 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(arg462_1, -1);  arg462_1 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        unsqueeze_562 = torch.ops.aten.unsqueeze.default(rsqrt_70, -1);  rsqrt_70 = None
        unsqueeze_563 = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        sub_89 = torch.ops.aten.sub.Tensor(convolution_79, unsqueeze_561);  convolution_79 = unsqueeze_561 = None
        mul_270 = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_563);  sub_89 = unsqueeze_563 = None
        unsqueeze_564 = torch.ops.aten.unsqueeze.default(arg464_1, -1);  arg464_1 = None
        unsqueeze_565 = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        mul_271 = torch.ops.aten.mul.Tensor(mul_270, unsqueeze_565);  mul_270 = unsqueeze_565 = None
        unsqueeze_566 = torch.ops.aten.unsqueeze.default(arg465_1, -1);  arg465_1 = None
        unsqueeze_567 = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        add_216 = torch.ops.aten.add.Tensor(mul_271, unsqueeze_567);  mul_271 = unsqueeze_567 = None
        view_70 = torch.ops.aten.view.default(arg466_1, [1, -1, 1, 1]);  arg466_1 = None
        mul_272 = torch.ops.aten.mul.Tensor(add_216, view_70);  add_216 = view_70 = None
        add_217 = torch.ops.aten.add.Tensor(add_203, mul_272);  add_203 = mul_272 = None
        convolution_80 = torch.ops.aten.convolution.default(add_217, arg467_1, arg468_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg467_1 = arg468_1 = None
        add_218 = torch.ops.aten.add.Tensor(arg470_1, 1e-05);  arg470_1 = None
        rsqrt_71 = torch.ops.aten.rsqrt.default(add_218);  add_218 = None
        unsqueeze_568 = torch.ops.aten.unsqueeze.default(arg469_1, -1);  arg469_1 = None
        unsqueeze_569 = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        unsqueeze_570 = torch.ops.aten.unsqueeze.default(rsqrt_71, -1);  rsqrt_71 = None
        unsqueeze_571 = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        sub_90 = torch.ops.aten.sub.Tensor(convolution_80, unsqueeze_569);  convolution_80 = unsqueeze_569 = None
        mul_273 = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_571);  sub_90 = unsqueeze_571 = None
        unsqueeze_572 = torch.ops.aten.unsqueeze.default(arg471_1, -1);  arg471_1 = None
        unsqueeze_573 = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        mul_274 = torch.ops.aten.mul.Tensor(mul_273, unsqueeze_573);  mul_273 = unsqueeze_573 = None
        unsqueeze_574 = torch.ops.aten.unsqueeze.default(arg472_1, -1);  arg472_1 = None
        unsqueeze_575 = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        add_219 = torch.ops.aten.add.Tensor(mul_274, unsqueeze_575);  mul_274 = unsqueeze_575 = None
        mul_275 = torch.ops.aten.mul.Tensor(add_219, 0.5)
        mul_276 = torch.ops.aten.mul.Tensor(add_219, 0.7071067811865476);  add_219 = None
        erf_33 = torch.ops.aten.erf.default(mul_276);  mul_276 = None
        add_220 = torch.ops.aten.add.Tensor(erf_33, 1);  erf_33 = None
        mul_277 = torch.ops.aten.mul.Tensor(mul_275, add_220);  mul_275 = add_220 = None
        convolution_81 = torch.ops.aten.convolution.default(mul_277, arg473_1, arg474_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 704);  mul_277 = arg473_1 = arg474_1 = None
        add_221 = torch.ops.aten.add.Tensor(arg476_1, 1e-05);  arg476_1 = None
        rsqrt_72 = torch.ops.aten.rsqrt.default(add_221);  add_221 = None
        unsqueeze_576 = torch.ops.aten.unsqueeze.default(arg475_1, -1);  arg475_1 = None
        unsqueeze_577 = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(rsqrt_72, -1);  rsqrt_72 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        sub_91 = torch.ops.aten.sub.Tensor(convolution_81, unsqueeze_577);  convolution_81 = unsqueeze_577 = None
        mul_278 = torch.ops.aten.mul.Tensor(sub_91, unsqueeze_579);  sub_91 = unsqueeze_579 = None
        unsqueeze_580 = torch.ops.aten.unsqueeze.default(arg477_1, -1);  arg477_1 = None
        unsqueeze_581 = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        mul_279 = torch.ops.aten.mul.Tensor(mul_278, unsqueeze_581);  mul_278 = unsqueeze_581 = None
        unsqueeze_582 = torch.ops.aten.unsqueeze.default(arg478_1, -1);  arg478_1 = None
        unsqueeze_583 = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        add_222 = torch.ops.aten.add.Tensor(mul_279, unsqueeze_583);  mul_279 = unsqueeze_583 = None
        mul_280 = torch.ops.aten.mul.Tensor(add_222, 0.5)
        mul_281 = torch.ops.aten.mul.Tensor(add_222, 0.7071067811865476);  add_222 = None
        erf_34 = torch.ops.aten.erf.default(mul_281);  mul_281 = None
        add_223 = torch.ops.aten.add.Tensor(erf_34, 1);  erf_34 = None
        mul_282 = torch.ops.aten.mul.Tensor(mul_280, add_223);  mul_280 = add_223 = None
        convolution_82 = torch.ops.aten.convolution.default(mul_282, arg479_1, arg480_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_282 = arg479_1 = arg480_1 = None
        add_224 = torch.ops.aten.add.Tensor(arg482_1, 1e-05);  arg482_1 = None
        rsqrt_73 = torch.ops.aten.rsqrt.default(add_224);  add_224 = None
        unsqueeze_584 = torch.ops.aten.unsqueeze.default(arg481_1, -1);  arg481_1 = None
        unsqueeze_585 = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        unsqueeze_586 = torch.ops.aten.unsqueeze.default(rsqrt_73, -1);  rsqrt_73 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(unsqueeze_586, -1);  unsqueeze_586 = None
        sub_92 = torch.ops.aten.sub.Tensor(convolution_82, unsqueeze_585);  convolution_82 = unsqueeze_585 = None
        mul_283 = torch.ops.aten.mul.Tensor(sub_92, unsqueeze_587);  sub_92 = unsqueeze_587 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(arg483_1, -1);  arg483_1 = None
        unsqueeze_589 = torch.ops.aten.unsqueeze.default(unsqueeze_588, -1);  unsqueeze_588 = None
        mul_284 = torch.ops.aten.mul.Tensor(mul_283, unsqueeze_589);  mul_283 = unsqueeze_589 = None
        unsqueeze_590 = torch.ops.aten.unsqueeze.default(arg484_1, -1);  arg484_1 = None
        unsqueeze_591 = torch.ops.aten.unsqueeze.default(unsqueeze_590, -1);  unsqueeze_590 = None
        add_225 = torch.ops.aten.add.Tensor(mul_284, unsqueeze_591);  mul_284 = unsqueeze_591 = None
        view_71 = torch.ops.aten.view.default(arg485_1, [1, -1, 1, 1]);  arg485_1 = None
        mul_285 = torch.ops.aten.mul.Tensor(add_225, view_71);  add_225 = view_71 = None
        add_226 = torch.ops.aten.add.Tensor(add_217, mul_285);  add_217 = mul_285 = None
        add_227 = torch.ops.aten.add.Tensor(arg487_1, 1e-05);  arg487_1 = None
        rsqrt_74 = torch.ops.aten.rsqrt.default(add_227);  add_227 = None
        unsqueeze_592 = torch.ops.aten.unsqueeze.default(arg486_1, -1);  arg486_1 = None
        unsqueeze_593 = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        unsqueeze_594 = torch.ops.aten.unsqueeze.default(rsqrt_74, -1);  rsqrt_74 = None
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        sub_93 = torch.ops.aten.sub.Tensor(add_226, unsqueeze_593);  add_226 = unsqueeze_593 = None
        mul_286 = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_595);  sub_93 = unsqueeze_595 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(arg488_1, -1);  arg488_1 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        mul_287 = torch.ops.aten.mul.Tensor(mul_286, unsqueeze_597);  mul_286 = unsqueeze_597 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(arg489_1, -1);  arg489_1 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        add_228 = torch.ops.aten.add.Tensor(mul_287, unsqueeze_599);  mul_287 = unsqueeze_599 = None
        mean = torch.ops.aten.mean.dim(add_228, [2, 3]);  add_228 = None
        permute_20 = torch.ops.aten.permute.default(arg490_1, [1, 0]);  arg490_1 = None
        addmm = torch.ops.aten.addmm.default(arg491_1, mean, permute_20);  arg491_1 = permute_20 = None
        permute_21 = torch.ops.aten.permute.default(arg492_1, [1, 0]);  arg492_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg493_1, mean, permute_21);  arg493_1 = mean = permute_21 = None
        add_229 = torch.ops.aten.add.Tensor(addmm, addmm_1);  addmm = addmm_1 = None
        div_5 = torch.ops.aten.div.Tensor(add_229, 2);  add_229 = None
        return (div_5,)

def load_args(reader):
    buf0 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf0, (16, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf1, (16,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf2, (1, 3, 224, 224), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf5, (16,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf6, (16,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf7, (32, 16, 3, 3), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf8, (32,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf9, (32,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf10, (32,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf11, (32,), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf12, (32,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf13, (128, 32, 1, 1), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf14, (128,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf15, (128,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf16, (128,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf17, (128,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf18, (128,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf19, (128, 1, 3, 3), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf20, (128,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf21, (128,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf22, (128,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf23, (128,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf24, (128,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf25, (32, 128, 1, 1), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf26, (32,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf27, (32,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf28, (32,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf29, (32,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf30, (32,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf31, (32,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf32, (128, 32, 1, 1), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf33, (128,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf34, (128,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf35, (128,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf36, (128,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf37, (128,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 4608, device=device(type='cuda', index=0))
    reader.tensor(buf38, (128, 1, 3, 3), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf39, (128,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf40, (128,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf41, (128,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf42, (128,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf43, (128,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf44, (32, 128, 1, 1), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf45, (32,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf46, (32,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf47, (32,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf48, (32,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf49, (32,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf50, (32,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 55296, device=device(type='cuda', index=0))
    reader.tensor(buf51, (48, 32, 3, 3), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf52, (48,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf53, (48,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf54, (48,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf55, (48,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf56, (48,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf57, (192, 48, 1, 1), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf58, (192,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf59, (192,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf60, (192,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf61, (192,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf62, (192,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf63, (192, 1, 3, 3), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf64, (192,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf65, (192,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf66, (192,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf67, (192,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf68, (192,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf69, (48, 192, 1, 1), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf70, (48,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf71, (48,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf72, (48,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf73, (48,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf74, (48,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf75, (48,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf76, (192, 48, 1, 1), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf77, (192,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf78, (192,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf79, (192,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf80, (192,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf81, (192,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf82, (192, 1, 3, 3), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf83, (192,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf84, (192,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf85, (192,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf86, (192,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf87, (192,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf88, (48, 192, 1, 1), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf89, (48,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf90, (48,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf91, (48,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf92, (48,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf93, (48,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf94, (48,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 165888, device=device(type='cuda', index=0))
    reader.tensor(buf95, (96, 48, 3, 3), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf96, (96,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf97, (96,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf98, (96,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf99, (96,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf100, (96,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf101, (384, 96, 1, 1), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf102, (384,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf103, (384,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf104, (384,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf105, (384,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf106, (384,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf107, (384, 1, 3, 3), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf108, (384,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf109, (384,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf110, (384,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf111, (384,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf112, (384,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf113, (96, 384, 1, 1), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf114, (96,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf115, (96,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf116, (96,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf117, (96,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf118, (96,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf119, (96,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf120, (288, 96, 1, 1), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf121, (288,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf122, (288,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf123, (288,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf124, (288,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf125, (288,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 10368, device=device(type='cuda', index=0))
    reader.tensor(buf126, (288, 1, 3, 3), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf127, (288,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf128, (288,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf129, (288,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf130, (288,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf131, (288,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf132, (96, 288, 1, 1), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf133, (96,), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf134, (96,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf135, (96,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf136, (96,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf137, (96,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf138, (96,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf139, (288, 96, 1, 1), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf140, (288,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf141, (288,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf142, (288,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf143, (288,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf144, (288,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 10368, device=device(type='cuda', index=0))
    reader.tensor(buf145, (288, 1, 3, 3), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf146, (288,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf147, (288,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf148, (288,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf149, (288,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf150, (288,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf151, (96, 288, 1, 1), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf152, (96,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf153, (96,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf154, (96,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf155, (96,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf156, (96,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf157, (96,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf158, (288, 96, 1, 1), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf159, (288,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf160, (288,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf161, (288,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf162, (288,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf163, (288,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 10368, device=device(type='cuda', index=0))
    reader.tensor(buf164, (288, 1, 3, 3), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf165, (288,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf166, (288,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf167, (288,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf168, (288,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf169, (288,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 110592, device=device(type='cuda', index=0))
    reader.tensor(buf170, (96, 288, 1, 1), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf171, (96,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf172, (96,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf173, (96,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf174, (96,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf175, (96,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf176, (96,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf177, (96, 1, 3, 3), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf178, (96,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf179, (96,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf180, (96,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf181, (96,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf182, (96,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf183, (256, 96, 1, 1), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf184, (256,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf185, (256,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf186, (256,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf187, (256,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf188, (256,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf189, (256, 96, 1, 1), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf190, (256,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf191, (256,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf192, (256,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf193, (256,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf194, (256,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf195, (1024, 96, 1, 1), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf196, (1024,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf197, (1024,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf198, (1024,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf199, (1024,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf200, (1024,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf201, (1024, 1, 3, 3), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf202, (1024,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf203, (1024,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf204, (1024,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf205, (1024,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf206, (1024,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 76832, device=device(type='cuda', index=0))
    reader.tensor(buf207, (8, 49, 49), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf208, (8, 8, 1, 1), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf209, (8,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf210, (8, 8, 1, 1), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf211, (8,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf212, (96, 1024, 1, 1), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf213, (96,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf214, (96,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf215, (96,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf216, (96,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf217, (96,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf218, (96,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf219, (384, 96, 1, 1), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf220, (384,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf221, (384,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf222, (384,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf223, (384,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf224, (384,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf225, (384, 1, 3, 3), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf226, (384,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf227, (384,), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf228, (384,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf229, (384,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf230, (384,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf231, (96, 384, 1, 1), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf232, (96,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf233, (96,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf234, (96,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf235, (96,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf236, (96,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf237, (96,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf238, (96, 1, 3, 3), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf239, (96,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf240, (96,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf241, (96,), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf242, (96,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf243, (96,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf244, (256, 96, 1, 1), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf245, (256,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf246, (256,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf247, (256,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf248, (256,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf249, (256,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 98304, device=device(type='cuda', index=0))
    reader.tensor(buf250, (256, 96, 1, 1), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf251, (256,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf252, (256,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf253, (256,), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf254, (256,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf255, (256,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf256, (1024, 96, 1, 1), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf257, (1024,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf258, (1024,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf259, (1024,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf260, (1024,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf261, (1024,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf262, (1024, 1, 3, 3), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf263, (1024,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf264, (1024,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf265, (1024,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf266, (1024,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf267, (1024,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 76832, device=device(type='cuda', index=0))
    reader.tensor(buf268, (8, 49, 49), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf269, (8, 8, 1, 1), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf270, (8,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf271, (8, 8, 1, 1), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf272, (8,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 393216, device=device(type='cuda', index=0))
    reader.tensor(buf273, (96, 1024, 1, 1), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf274, (96,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf275, (96,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf276, (96,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf277, (96,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf278, (96,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf279, (96,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf280, (384, 96, 1, 1), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf281, (384,), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf282, (384,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf283, (384,), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf284, (384,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf285, (384,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 13824, device=device(type='cuda', index=0))
    reader.tensor(buf286, (384, 1, 3, 3), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf287, (384,), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf288, (384,), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf289, (384,), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf290, (384,), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 1536, device=device(type='cuda', index=0))
    reader.tensor(buf291, (384,), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf292, (96, 384, 1, 1), is_leaf=True)  # arg292_1
    buf293 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf293, (96,), is_leaf=True)  # arg293_1
    buf294 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf294, (96,), is_leaf=True)  # arg294_1
    buf295 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf295, (96,), is_leaf=True)  # arg295_1
    buf296 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf296, (96,), is_leaf=True)  # arg296_1
    buf297 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf297, (96,), is_leaf=True)  # arg297_1
    buf298 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf298, (96,), is_leaf=True)  # arg298_1
    buf299 = reader.storage(None, 608256, device=device(type='cuda', index=0))
    reader.tensor(buf299, (176, 96, 3, 3), is_leaf=True)  # arg299_1
    buf300 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf300, (176,), is_leaf=True)  # arg300_1
    buf301 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf301, (176,), is_leaf=True)  # arg301_1
    buf302 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf302, (176,), is_leaf=True)  # arg302_1
    buf303 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf303, (176,), is_leaf=True)  # arg303_1
    buf304 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf304, (176,), is_leaf=True)  # arg304_1
    buf305 = reader.storage(None, 3456, device=device(type='cuda', index=0))
    reader.tensor(buf305, (96, 1, 3, 3), is_leaf=True)  # arg305_1
    buf306 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf306, (96,), is_leaf=True)  # arg306_1
    buf307 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf307, (128, 96, 1, 1), is_leaf=True)  # arg307_1
    buf308 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf308, (128,), is_leaf=True)  # arg308_1
    buf309 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf309, (128,), is_leaf=True)  # arg309_1
    buf310 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf310, (128,), is_leaf=True)  # arg310_1
    buf311 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf311, (128,), is_leaf=True)  # arg311_1
    buf312 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf312, (128,), is_leaf=True)  # arg312_1
    buf313 = reader.storage(None, 49152, device=device(type='cuda', index=0))
    reader.tensor(buf313, (128, 96, 1, 1), is_leaf=True)  # arg313_1
    buf314 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf314, (128,), is_leaf=True)  # arg314_1
    buf315 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf315, (128,), is_leaf=True)  # arg315_1
    buf316 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf316, (128,), is_leaf=True)  # arg316_1
    buf317 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf317, (128,), is_leaf=True)  # arg317_1
    buf318 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf318, (128,), is_leaf=True)  # arg318_1
    buf319 = reader.storage(None, 196608, device=device(type='cuda', index=0))
    reader.tensor(buf319, (512, 96, 1, 1), is_leaf=True)  # arg319_1
    buf320 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf320, (512,), is_leaf=True)  # arg320_1
    buf321 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf321, (512,), is_leaf=True)  # arg321_1
    buf322 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf322, (512,), is_leaf=True)  # arg322_1
    buf323 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf323, (512,), is_leaf=True)  # arg323_1
    buf324 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf324, (512,), is_leaf=True)  # arg324_1
    buf325 = reader.storage(None, 18432, device=device(type='cuda', index=0))
    reader.tensor(buf325, (512, 1, 3, 3), is_leaf=True)  # arg325_1
    buf326 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf326, (512,), is_leaf=True)  # arg326_1
    buf327 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf327, (512,), is_leaf=True)  # arg327_1
    buf328 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf328, (512,), is_leaf=True)  # arg328_1
    buf329 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf329, (512,), is_leaf=True)  # arg329_1
    buf330 = reader.storage(None, 2048, device=device(type='cuda', index=0))
    reader.tensor(buf330, (512,), is_leaf=True)  # arg330_1
    buf331 = reader.storage(None, 307328, device=device(type='cuda', index=0))
    reader.tensor(buf331, (8, 49, 196), is_leaf=True)  # arg331_1
    buf332 = reader.storage(None, 360448, device=device(type='cuda', index=0))
    reader.tensor(buf332, (176, 512, 1, 1), is_leaf=True)  # arg332_1
    buf333 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf333, (176,), is_leaf=True)  # arg333_1
    buf334 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf334, (176,), is_leaf=True)  # arg334_1
    buf335 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf335, (176,), is_leaf=True)  # arg335_1
    buf336 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf336, (176,), is_leaf=True)  # arg336_1
    buf337 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf337, (176,), is_leaf=True)  # arg337_1
    buf338 = reader.storage(None, 495616, device=device(type='cuda', index=0))
    reader.tensor(buf338, (704, 176, 1, 1), is_leaf=True)  # arg338_1
    buf339 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf339, (704,), is_leaf=True)  # arg339_1
    buf340 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf340, (704,), is_leaf=True)  # arg340_1
    buf341 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf341, (704,), is_leaf=True)  # arg341_1
    buf342 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf342, (704,), is_leaf=True)  # arg342_1
    buf343 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf343, (704,), is_leaf=True)  # arg343_1
    buf344 = reader.storage(None, 25344, device=device(type='cuda', index=0))
    reader.tensor(buf344, (704, 1, 3, 3), is_leaf=True)  # arg344_1
    buf345 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf345, (704,), is_leaf=True)  # arg345_1
    buf346 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf346, (704,), is_leaf=True)  # arg346_1
    buf347 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf347, (704,), is_leaf=True)  # arg347_1
    buf348 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf348, (704,), is_leaf=True)  # arg348_1
    buf349 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf349, (704,), is_leaf=True)  # arg349_1
    buf350 = reader.storage(None, 495616, device=device(type='cuda', index=0))
    reader.tensor(buf350, (176, 704, 1, 1), is_leaf=True)  # arg350_1
    buf351 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf351, (176,), is_leaf=True)  # arg351_1
    buf352 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf352, (176,), is_leaf=True)  # arg352_1
    buf353 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf353, (176,), is_leaf=True)  # arg353_1
    buf354 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf354, (176,), is_leaf=True)  # arg354_1
    buf355 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf355, (176,), is_leaf=True)  # arg355_1
    buf356 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf356, (176,), is_leaf=True)  # arg356_1
    buf357 = reader.storage(None, 371712, device=device(type='cuda', index=0))
    reader.tensor(buf357, (528, 176, 1, 1), is_leaf=True)  # arg357_1
    buf358 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf358, (528,), is_leaf=True)  # arg358_1
    buf359 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf359, (528,), is_leaf=True)  # arg359_1
    buf360 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf360, (528,), is_leaf=True)  # arg360_1
    buf361 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf361, (528,), is_leaf=True)  # arg361_1
    buf362 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf362, (528,), is_leaf=True)  # arg362_1
    buf363 = reader.storage(None, 19008, device=device(type='cuda', index=0))
    reader.tensor(buf363, (528, 1, 3, 3), is_leaf=True)  # arg363_1
    buf364 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf364, (528,), is_leaf=True)  # arg364_1
    buf365 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf365, (528,), is_leaf=True)  # arg365_1
    buf366 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf366, (528,), is_leaf=True)  # arg366_1
    buf367 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf367, (528,), is_leaf=True)  # arg367_1
    buf368 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf368, (528,), is_leaf=True)  # arg368_1
    buf369 = reader.storage(None, 371712, device=device(type='cuda', index=0))
    reader.tensor(buf369, (176, 528, 1, 1), is_leaf=True)  # arg369_1
    buf370 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf370, (176,), is_leaf=True)  # arg370_1
    buf371 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf371, (176,), is_leaf=True)  # arg371_1
    buf372 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf372, (176,), is_leaf=True)  # arg372_1
    buf373 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf373, (176,), is_leaf=True)  # arg373_1
    buf374 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf374, (176,), is_leaf=True)  # arg374_1
    buf375 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf375, (176,), is_leaf=True)  # arg375_1
    buf376 = reader.storage(None, 180224, device=device(type='cuda', index=0))
    reader.tensor(buf376, (256, 176, 1, 1), is_leaf=True)  # arg376_1
    buf377 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf377, (256,), is_leaf=True)  # arg377_1
    buf378 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf378, (256,), is_leaf=True)  # arg378_1
    buf379 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf379, (256,), is_leaf=True)  # arg379_1
    buf380 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf380, (256,), is_leaf=True)  # arg380_1
    buf381 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf381, (256,), is_leaf=True)  # arg381_1
    buf382 = reader.storage(None, 180224, device=device(type='cuda', index=0))
    reader.tensor(buf382, (256, 176, 1, 1), is_leaf=True)  # arg382_1
    buf383 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf383, (256,), is_leaf=True)  # arg383_1
    buf384 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf384, (256,), is_leaf=True)  # arg384_1
    buf385 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf385, (256,), is_leaf=True)  # arg385_1
    buf386 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf386, (256,), is_leaf=True)  # arg386_1
    buf387 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf387, (256,), is_leaf=True)  # arg387_1
    buf388 = reader.storage(None, 720896, device=device(type='cuda', index=0))
    reader.tensor(buf388, (1024, 176, 1, 1), is_leaf=True)  # arg388_1
    buf389 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf389, (1024,), is_leaf=True)  # arg389_1
    buf390 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf390, (1024,), is_leaf=True)  # arg390_1
    buf391 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf391, (1024,), is_leaf=True)  # arg391_1
    buf392 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf392, (1024,), is_leaf=True)  # arg392_1
    buf393 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf393, (1024,), is_leaf=True)  # arg393_1
    buf394 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf394, (1024, 1, 3, 3), is_leaf=True)  # arg394_1
    buf395 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf395, (1024,), is_leaf=True)  # arg395_1
    buf396 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf396, (1024,), is_leaf=True)  # arg396_1
    buf397 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf397, (1024,), is_leaf=True)  # arg397_1
    buf398 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf398, (1024,), is_leaf=True)  # arg398_1
    buf399 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf399, (1024,), is_leaf=True)  # arg399_1
    buf400 = reader.storage(None, 76832, device=device(type='cuda', index=0))
    reader.tensor(buf400, (8, 49, 49), is_leaf=True)  # arg400_1
    buf401 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf401, (8, 8, 1, 1), is_leaf=True)  # arg401_1
    buf402 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf402, (8,), is_leaf=True)  # arg402_1
    buf403 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf403, (8, 8, 1, 1), is_leaf=True)  # arg403_1
    buf404 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf404, (8,), is_leaf=True)  # arg404_1
    buf405 = reader.storage(None, 720896, device=device(type='cuda', index=0))
    reader.tensor(buf405, (176, 1024, 1, 1), is_leaf=True)  # arg405_1
    buf406 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf406, (176,), is_leaf=True)  # arg406_1
    buf407 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf407, (176,), is_leaf=True)  # arg407_1
    buf408 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf408, (176,), is_leaf=True)  # arg408_1
    buf409 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf409, (176,), is_leaf=True)  # arg409_1
    buf410 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf410, (176,), is_leaf=True)  # arg410_1
    buf411 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf411, (176,), is_leaf=True)  # arg411_1
    buf412 = reader.storage(None, 371712, device=device(type='cuda', index=0))
    reader.tensor(buf412, (528, 176, 1, 1), is_leaf=True)  # arg412_1
    buf413 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf413, (528,), is_leaf=True)  # arg413_1
    buf414 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf414, (528,), is_leaf=True)  # arg414_1
    buf415 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf415, (528,), is_leaf=True)  # arg415_1
    buf416 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf416, (528,), is_leaf=True)  # arg416_1
    buf417 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf417, (528,), is_leaf=True)  # arg417_1
    buf418 = reader.storage(None, 19008, device=device(type='cuda', index=0))
    reader.tensor(buf418, (528, 1, 3, 3), is_leaf=True)  # arg418_1
    buf419 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf419, (528,), is_leaf=True)  # arg419_1
    buf420 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf420, (528,), is_leaf=True)  # arg420_1
    buf421 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf421, (528,), is_leaf=True)  # arg421_1
    buf422 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf422, (528,), is_leaf=True)  # arg422_1
    buf423 = reader.storage(None, 2112, device=device(type='cuda', index=0))
    reader.tensor(buf423, (528,), is_leaf=True)  # arg423_1
    buf424 = reader.storage(None, 371712, device=device(type='cuda', index=0))
    reader.tensor(buf424, (176, 528, 1, 1), is_leaf=True)  # arg424_1
    buf425 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf425, (176,), is_leaf=True)  # arg425_1
    buf426 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf426, (176,), is_leaf=True)  # arg426_1
    buf427 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf427, (176,), is_leaf=True)  # arg427_1
    buf428 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf428, (176,), is_leaf=True)  # arg428_1
    buf429 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf429, (176,), is_leaf=True)  # arg429_1
    buf430 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf430, (176,), is_leaf=True)  # arg430_1
    buf431 = reader.storage(None, 180224, device=device(type='cuda', index=0))
    reader.tensor(buf431, (256, 176, 1, 1), is_leaf=True)  # arg431_1
    buf432 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf432, (256,), is_leaf=True)  # arg432_1
    buf433 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf433, (256,), is_leaf=True)  # arg433_1
    buf434 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf434, (256,), is_leaf=True)  # arg434_1
    buf435 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf435, (256,), is_leaf=True)  # arg435_1
    buf436 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf436, (256,), is_leaf=True)  # arg436_1
    buf437 = reader.storage(None, 180224, device=device(type='cuda', index=0))
    reader.tensor(buf437, (256, 176, 1, 1), is_leaf=True)  # arg437_1
    buf438 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf438, (256,), is_leaf=True)  # arg438_1
    buf439 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf439, (256,), is_leaf=True)  # arg439_1
    buf440 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf440, (256,), is_leaf=True)  # arg440_1
    buf441 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf441, (256,), is_leaf=True)  # arg441_1
    buf442 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf442, (256,), is_leaf=True)  # arg442_1
    buf443 = reader.storage(None, 720896, device=device(type='cuda', index=0))
    reader.tensor(buf443, (1024, 176, 1, 1), is_leaf=True)  # arg443_1
    buf444 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf444, (1024,), is_leaf=True)  # arg444_1
    buf445 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf445, (1024,), is_leaf=True)  # arg445_1
    buf446 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf446, (1024,), is_leaf=True)  # arg446_1
    buf447 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf447, (1024,), is_leaf=True)  # arg447_1
    buf448 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf448, (1024,), is_leaf=True)  # arg448_1
    buf449 = reader.storage(None, 36864, device=device(type='cuda', index=0))
    reader.tensor(buf449, (1024, 1, 3, 3), is_leaf=True)  # arg449_1
    buf450 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf450, (1024,), is_leaf=True)  # arg450_1
    buf451 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf451, (1024,), is_leaf=True)  # arg451_1
    buf452 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf452, (1024,), is_leaf=True)  # arg452_1
    buf453 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf453, (1024,), is_leaf=True)  # arg453_1
    buf454 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf454, (1024,), is_leaf=True)  # arg454_1
    buf455 = reader.storage(None, 76832, device=device(type='cuda', index=0))
    reader.tensor(buf455, (8, 49, 49), is_leaf=True)  # arg455_1
    buf456 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf456, (8, 8, 1, 1), is_leaf=True)  # arg456_1
    buf457 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf457, (8,), is_leaf=True)  # arg457_1
    buf458 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf458, (8, 8, 1, 1), is_leaf=True)  # arg458_1
    buf459 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf459, (8,), is_leaf=True)  # arg459_1
    buf460 = reader.storage(None, 720896, device=device(type='cuda', index=0))
    reader.tensor(buf460, (176, 1024, 1, 1), is_leaf=True)  # arg460_1
    buf461 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf461, (176,), is_leaf=True)  # arg461_1
    buf462 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf462, (176,), is_leaf=True)  # arg462_1
    buf463 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf463, (176,), is_leaf=True)  # arg463_1
    buf464 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf464, (176,), is_leaf=True)  # arg464_1
    buf465 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf465, (176,), is_leaf=True)  # arg465_1
    buf466 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf466, (176,), is_leaf=True)  # arg466_1
    buf467 = reader.storage(None, 495616, device=device(type='cuda', index=0))
    reader.tensor(buf467, (704, 176, 1, 1), is_leaf=True)  # arg467_1
    buf468 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf468, (704,), is_leaf=True)  # arg468_1
    buf469 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf469, (704,), is_leaf=True)  # arg469_1
    buf470 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf470, (704,), is_leaf=True)  # arg470_1
    buf471 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf471, (704,), is_leaf=True)  # arg471_1
    buf472 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf472, (704,), is_leaf=True)  # arg472_1
    buf473 = reader.storage(None, 25344, device=device(type='cuda', index=0))
    reader.tensor(buf473, (704, 1, 3, 3), is_leaf=True)  # arg473_1
    buf474 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf474, (704,), is_leaf=True)  # arg474_1
    buf475 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf475, (704,), is_leaf=True)  # arg475_1
    buf476 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf476, (704,), is_leaf=True)  # arg476_1
    buf477 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf477, (704,), is_leaf=True)  # arg477_1
    buf478 = reader.storage(None, 2816, device=device(type='cuda', index=0))
    reader.tensor(buf478, (704,), is_leaf=True)  # arg478_1
    buf479 = reader.storage(None, 495616, device=device(type='cuda', index=0))
    reader.tensor(buf479, (176, 704, 1, 1), is_leaf=True)  # arg479_1
    buf480 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf480, (176,), is_leaf=True)  # arg480_1
    buf481 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf481, (176,), is_leaf=True)  # arg481_1
    buf482 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf482, (176,), is_leaf=True)  # arg482_1
    buf483 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf483, (176,), is_leaf=True)  # arg483_1
    buf484 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf484, (176,), is_leaf=True)  # arg484_1
    buf485 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf485, (176,), is_leaf=True)  # arg485_1
    buf486 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf486, (176,), is_leaf=True)  # arg486_1
    buf487 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf487, (176,), is_leaf=True)  # arg487_1
    buf488 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf488, (176,), is_leaf=True)  # arg488_1
    buf489 = reader.storage(None, 704, device=device(type='cuda', index=0))
    reader.tensor(buf489, (176,), is_leaf=True)  # arg489_1
    buf490 = reader.storage(None, 704000, device=device(type='cuda', index=0))
    reader.tensor(buf490, (1000, 176), is_leaf=True)  # arg490_1
    buf491 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf491, (1000,), is_leaf=True)  # arg491_1
    buf492 = reader.storage(None, 704000, device=device(type='cuda', index=0))
    reader.tensor(buf492, (1000, 176), is_leaf=True)  # arg492_1
    buf493 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf493, (1000,), is_leaf=True)  # arg493_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
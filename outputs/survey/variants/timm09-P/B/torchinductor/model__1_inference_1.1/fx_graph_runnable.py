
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/variants/timm09-P/B'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1, arg534_1, arg535_1, arg536_1, arg537_1, arg538_1, arg539_1, arg540_1, arg541_1, arg542_1, arg543_1, arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1, arg552_1, arg553_1, arg554_1, arg555_1, arg556_1, arg557_1, arg558_1, arg559_1, arg560_1):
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
        convolution_1 = torch.ops.aten.convolution.default(relu, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None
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
        convolution_2 = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 4);  arg11_1 = None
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
        add_6 = torch.ops.aten.add.Tensor(arg17_1, 1e-05);  arg17_1 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3 = torch.ops.aten.sub.Tensor(relu_1, unsqueeze_25);  relu_1 = unsqueeze_25 = None
        mul_6 = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7 = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None
        add_8 = torch.ops.aten.add.Tensor(add_5, add_7);  add_5 = add_7 = None
        relu_2 = torch.ops.aten.relu.default(add_8);  add_8 = None
        convolution_3 = torch.ops.aten.convolution.default(relu_2, arg20_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_2 = arg20_1 = None
        add_9 = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_33);  convolution_3 = unsqueeze_33 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_10 = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None
        convolution_4 = torch.ops.aten.convolution.default(add_10, arg25_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8);  arg25_1 = None
        add_11 = torch.ops.aten.add.Tensor(arg27_1, 1e-05);  arg27_1 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_41);  convolution_4 = unsqueeze_41 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_12 = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None
        add_13 = torch.ops.aten.add.Tensor(arg31_1, 1e-05);  arg31_1 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_10, unsqueeze_49);  add_10 = unsqueeze_49 = None
        mul_12 = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_14 = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        add_15 = torch.ops.aten.add.Tensor(add_12, add_14);  add_12 = add_14 = None
        add_16 = torch.ops.aten.add.Tensor(add_15, relu);  add_15 = relu = None
        convolution_5 = torch.ops.aten.convolution.default(add_16, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg34_1 = None
        add_17 = torch.ops.aten.add.Tensor(arg36_1, 1e-05);  arg36_1 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_57);  convolution_5 = unsqueeze_57 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_18 = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None
        relu_3 = torch.ops.aten.relu.default(add_18);  add_18 = None
        convolution_6 = torch.ops.aten.convolution.default(relu_3, arg39_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg39_1 = None
        add_19 = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_65);  convolution_6 = unsqueeze_65 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_20 = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None
        add_21 = torch.ops.aten.add.Tensor(arg45_1, 1e-05);  arg45_1 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9 = torch.ops.aten.sub.Tensor(relu_3, unsqueeze_73);  relu_3 = unsqueeze_73 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(arg46_1, -1);  arg46_1 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_22 = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None
        add_23 = torch.ops.aten.add.Tensor(add_20, add_22);  add_20 = add_22 = None
        relu_4 = torch.ops.aten.relu.default(add_23);  add_23 = None
        convolution_7 = torch.ops.aten.convolution.default(relu_4, arg48_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 12);  relu_4 = arg48_1 = None
        add_24 = torch.ops.aten.add.Tensor(arg50_1, 1e-05);  arg50_1 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_81);  convolution_7 = unsqueeze_81 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(arg51_1, -1);  arg51_1 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_25 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None
        convolution_8 = torch.ops.aten.convolution.default(add_25, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_25 = arg53_1 = None
        add_26 = torch.ops.aten.add.Tensor(arg55_1, 1e-05);  arg55_1 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_89);  convolution_8 = unsqueeze_89 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_27 = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None
        convolution_9 = torch.ops.aten.convolution.default(add_27, arg58_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg58_1 = None
        add_28 = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_97);  convolution_9 = unsqueeze_97 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_29 = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None
        add_30 = torch.ops.aten.add.Tensor(arg64_1, 1e-05);  arg64_1 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_27, unsqueeze_105);  add_27 = unsqueeze_105 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_31 = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None
        add_32 = torch.ops.aten.add.Tensor(add_29, add_31);  add_29 = add_31 = None
        convolution_10 = torch.ops.aten.convolution.default(add_16, arg67_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 8);  add_16 = arg67_1 = None
        add_33 = torch.ops.aten.add.Tensor(arg69_1, 1e-05);  arg69_1 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_113);  convolution_10 = unsqueeze_113 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_34 = torch.ops.aten.add.Tensor(mul_29, unsqueeze_119);  mul_29 = unsqueeze_119 = None
        convolution_11 = torch.ops.aten.convolution.default(add_34, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_34 = arg72_1 = None
        add_35 = torch.ops.aten.add.Tensor(arg74_1, 1e-05);  arg74_1 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_121);  convolution_11 = unsqueeze_121 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_36 = torch.ops.aten.add.Tensor(mul_31, unsqueeze_127);  mul_31 = unsqueeze_127 = None
        add_37 = torch.ops.aten.add.Tensor(add_32, add_36);  add_32 = add_36 = None
        convolution_12 = torch.ops.aten.convolution.default(add_37, arg77_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg77_1 = None
        add_38 = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_129);  convolution_12 = unsqueeze_129 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_133);  mul_32 = unsqueeze_133 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_39 = torch.ops.aten.add.Tensor(mul_33, unsqueeze_135);  mul_33 = unsqueeze_135 = None
        relu_5 = torch.ops.aten.relu.default(add_39);  add_39 = None
        convolution_13 = torch.ops.aten.convolution.default(relu_5, arg82_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg82_1 = None
        add_40 = torch.ops.aten.add.Tensor(arg84_1, 1e-05);  arg84_1 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_137);  convolution_13 = unsqueeze_137 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_141);  mul_34 = unsqueeze_141 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_41 = torch.ops.aten.add.Tensor(mul_35, unsqueeze_143);  mul_35 = unsqueeze_143 = None
        add_42 = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_18 = torch.ops.aten.sub.Tensor(relu_5, unsqueeze_145);  relu_5 = unsqueeze_145 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_149);  mul_36 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_43 = torch.ops.aten.add.Tensor(mul_37, unsqueeze_151);  mul_37 = unsqueeze_151 = None
        add_44 = torch.ops.aten.add.Tensor(add_41, add_43);  add_41 = add_43 = None
        relu_6 = torch.ops.aten.relu.default(add_44);  add_44 = None
        convolution_14 = torch.ops.aten.convolution.default(relu_6, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_6 = arg91_1 = None
        add_45 = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_153);  convolution_14 = unsqueeze_153 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_157);  mul_38 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_46 = torch.ops.aten.add.Tensor(mul_39, unsqueeze_159);  mul_39 = unsqueeze_159 = None
        convolution_15 = torch.ops.aten.convolution.default(add_46, arg96_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg96_1 = None
        add_47 = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_161);  convolution_15 = unsqueeze_161 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, unsqueeze_165);  mul_40 = unsqueeze_165 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_48 = torch.ops.aten.add.Tensor(mul_41, unsqueeze_167);  mul_41 = unsqueeze_167 = None
        add_49 = torch.ops.aten.add.Tensor(arg102_1, 1e-05);  arg102_1 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_46, unsqueeze_169);  add_46 = unsqueeze_169 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_173);  mul_42 = unsqueeze_173 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_50 = torch.ops.aten.add.Tensor(mul_43, unsqueeze_175);  mul_43 = unsqueeze_175 = None
        add_51 = torch.ops.aten.add.Tensor(add_48, add_50);  add_48 = add_50 = None
        add_52 = torch.ops.aten.add.Tensor(add_51, add_37);  add_51 = add_37 = None
        convolution_16 = torch.ops.aten.convolution.default(add_52, arg105_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg105_1 = None
        add_53 = torch.ops.aten.add.Tensor(arg107_1, 1e-05);  arg107_1 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_177);  convolution_16 = unsqueeze_177 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_181);  mul_44 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_54 = torch.ops.aten.add.Tensor(mul_45, unsqueeze_183);  mul_45 = unsqueeze_183 = None
        relu_7 = torch.ops.aten.relu.default(add_54);  add_54 = None
        convolution_17 = torch.ops.aten.convolution.default(relu_7, arg110_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg110_1 = None
        add_55 = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_185);  convolution_17 = unsqueeze_185 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_189);  mul_46 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_56 = torch.ops.aten.add.Tensor(mul_47, unsqueeze_191);  mul_47 = unsqueeze_191 = None
        add_57 = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_24 = torch.ops.aten.sub.Tensor(relu_7, unsqueeze_193);  relu_7 = unsqueeze_193 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_195);  sub_24 = unsqueeze_195 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_197);  mul_48 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_58 = torch.ops.aten.add.Tensor(mul_49, unsqueeze_199);  mul_49 = unsqueeze_199 = None
        add_59 = torch.ops.aten.add.Tensor(add_56, add_58);  add_56 = add_58 = None
        relu_8 = torch.ops.aten.relu.default(add_59);  add_59 = None
        convolution_18 = torch.ops.aten.convolution.default(relu_8, arg119_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 20);  relu_8 = arg119_1 = None
        add_60 = torch.ops.aten.add.Tensor(arg121_1, 1e-05);  arg121_1 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_201);  convolution_18 = unsqueeze_201 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_203);  sub_25 = unsqueeze_203 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_205);  mul_50 = unsqueeze_205 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(arg123_1, -1);  arg123_1 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_61 = torch.ops.aten.add.Tensor(mul_51, unsqueeze_207);  mul_51 = unsqueeze_207 = None
        mean = torch.ops.aten.mean.dim(add_61, [2, 3], True)
        view = torch.ops.aten.view.default(mean, [1, 20]);  mean = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1 = torch.ops.aten.view.default(arg124_1, [8, 20]);  arg124_1 = None
        mul_52 = torch.ops.aten.mul.Tensor(unsqueeze_208, view_1);  unsqueeze_208 = view_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_52, [-1]);  mul_52 = None
        add_62 = torch.ops.aten.add.Tensor(sum_1, arg125_1);  sum_1 = arg125_1 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(add_62, 2);  add_62 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(unsqueeze_209, 3);  unsqueeze_209 = None
        relu_9 = torch.ops.aten.relu.default(unsqueeze_210);  unsqueeze_210 = None
        squeeze = torch.ops.aten.squeeze.dim(relu_9, 3);  relu_9 = None
        squeeze_1 = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None
        view_4 = torch.ops.aten.view.default(arg126_1, [20, 8]);  arg126_1 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(unsqueeze_217, 3);  unsqueeze_217 = None
        view_5 = torch.ops.aten.view.default(unsqueeze_218, [1, 8]);  unsqueeze_218 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        mul_53 = torch.ops.aten.mul.Tensor(unsqueeze_219, view_4);  unsqueeze_219 = view_4 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_53, [-1]);  mul_53 = None
        add_63 = torch.ops.aten.add.Tensor(sum_2, arg127_1);  sum_2 = arg127_1 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(add_63, 2);  add_63 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, 3);  unsqueeze_220 = None
        add_64 = torch.ops.aten.add.Tensor(unsqueeze_221, 3);  unsqueeze_221 = None
        clamp_min = torch.ops.aten.clamp_min.default(add_64, 0);  add_64 = None
        clamp_max = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        div = torch.ops.aten.div.Tensor(clamp_max, 6);  clamp_max = None
        mul_54 = torch.ops.aten.mul.Tensor(add_61, div);  add_61 = div = None
        convolution_19 = torch.ops.aten.convolution.default(mul_54, arg128_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_54 = arg128_1 = None
        add_65 = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_223);  convolution_19 = unsqueeze_223 = None
        mul_55 = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_225);  sub_26 = unsqueeze_225 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_227);  mul_55 = unsqueeze_227 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        add_66 = torch.ops.aten.add.Tensor(mul_56, unsqueeze_229);  mul_56 = unsqueeze_229 = None
        convolution_20 = torch.ops.aten.convolution.default(add_66, arg133_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg133_1 = None
        add_67 = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_231);  convolution_20 = unsqueeze_231 = None
        mul_57 = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_233);  sub_27 = unsqueeze_233 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_235);  mul_57 = unsqueeze_235 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        add_68 = torch.ops.aten.add.Tensor(mul_58, unsqueeze_237);  mul_58 = unsqueeze_237 = None
        add_69 = torch.ops.aten.add.Tensor(arg139_1, 1e-05);  arg139_1 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_66, unsqueeze_239);  add_66 = unsqueeze_239 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_241);  sub_28 = unsqueeze_241 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_243);  mul_59 = unsqueeze_243 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        add_70 = torch.ops.aten.add.Tensor(mul_60, unsqueeze_245);  mul_60 = unsqueeze_245 = None
        add_71 = torch.ops.aten.add.Tensor(add_68, add_70);  add_68 = add_70 = None
        convolution_21 = torch.ops.aten.convolution.default(add_52, arg142_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 12);  add_52 = arg142_1 = None
        add_72 = torch.ops.aten.add.Tensor(arg144_1, 1e-05);  arg144_1 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_247);  convolution_21 = unsqueeze_247 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_249);  sub_29 = unsqueeze_249 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(arg145_1, -1);  arg145_1 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_251);  mul_61 = unsqueeze_251 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        add_73 = torch.ops.aten.add.Tensor(mul_62, unsqueeze_253);  mul_62 = unsqueeze_253 = None
        convolution_22 = torch.ops.aten.convolution.default(add_73, arg147_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_73 = arg147_1 = None
        add_74 = torch.ops.aten.add.Tensor(arg149_1, 1e-05);  arg149_1 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(arg148_1, -1);  arg148_1 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_255);  convolution_22 = unsqueeze_255 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_257);  sub_30 = unsqueeze_257 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_259);  mul_63 = unsqueeze_259 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        add_75 = torch.ops.aten.add.Tensor(mul_64, unsqueeze_261);  mul_64 = unsqueeze_261 = None
        add_76 = torch.ops.aten.add.Tensor(add_71, add_75);  add_71 = add_75 = None
        convolution_23 = torch.ops.aten.convolution.default(add_76, arg152_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg152_1 = None
        add_77 = torch.ops.aten.add.Tensor(arg154_1, 1e-05);  arg154_1 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_263);  convolution_23 = unsqueeze_263 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_265);  sub_31 = unsqueeze_265 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_267);  mul_65 = unsqueeze_267 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        add_78 = torch.ops.aten.add.Tensor(mul_66, unsqueeze_269);  mul_66 = unsqueeze_269 = None
        relu_10 = torch.ops.aten.relu.default(add_78);  add_78 = None
        convolution_24 = torch.ops.aten.convolution.default(relu_10, arg157_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  arg157_1 = None
        add_79 = torch.ops.aten.add.Tensor(arg159_1, 1e-05);  arg159_1 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(arg158_1, -1);  arg158_1 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_271);  convolution_24 = unsqueeze_271 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_273);  sub_32 = unsqueeze_273 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_275);  mul_67 = unsqueeze_275 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        add_80 = torch.ops.aten.add.Tensor(mul_68, unsqueeze_277);  mul_68 = unsqueeze_277 = None
        add_81 = torch.ops.aten.add.Tensor(arg163_1, 1e-05);  arg163_1 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_33 = torch.ops.aten.sub.Tensor(relu_10, unsqueeze_279);  relu_10 = unsqueeze_279 = None
        mul_69 = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_281);  sub_33 = unsqueeze_281 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_283);  mul_69 = unsqueeze_283 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        add_82 = torch.ops.aten.add.Tensor(mul_70, unsqueeze_285);  mul_70 = unsqueeze_285 = None
        add_83 = torch.ops.aten.add.Tensor(add_80, add_82);  add_80 = add_82 = None
        relu_11 = torch.ops.aten.relu.default(add_83);  add_83 = None
        mean_1 = torch.ops.aten.mean.dim(relu_11, [2, 3], True)
        view_6 = torch.ops.aten.view.default(mean_1, [1, 32]);  mean_1 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7 = torch.ops.aten.view.default(arg166_1, [8, 32]);  arg166_1 = None
        mul_71 = torch.ops.aten.mul.Tensor(unsqueeze_286, view_7);  unsqueeze_286 = view_7 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_71, [-1]);  mul_71 = None
        add_84 = torch.ops.aten.add.Tensor(sum_3, arg167_1);  sum_3 = arg167_1 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(add_84, 2);  add_84 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(unsqueeze_287, 3);  unsqueeze_287 = None
        relu_12 = torch.ops.aten.relu.default(unsqueeze_288);  unsqueeze_288 = None
        squeeze_2 = torch.ops.aten.squeeze.dim(relu_12, 3);  relu_12 = None
        squeeze_3 = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None
        view_10 = torch.ops.aten.view.default(arg168_1, [32, 8]);  arg168_1 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(unsqueeze_295, 3);  unsqueeze_295 = None
        view_11 = torch.ops.aten.view.default(unsqueeze_296, [1, 8]);  unsqueeze_296 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_72 = torch.ops.aten.mul.Tensor(unsqueeze_297, view_10);  unsqueeze_297 = view_10 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_72, [-1]);  mul_72 = None
        add_85 = torch.ops.aten.add.Tensor(sum_4, arg169_1);  sum_4 = arg169_1 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(add_85, 2);  add_85 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, 3);  unsqueeze_298 = None
        add_86 = torch.ops.aten.add.Tensor(unsqueeze_299, 3);  unsqueeze_299 = None
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_86, 0);  add_86 = None
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1 = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_73 = torch.ops.aten.mul.Tensor(relu_11, div_1);  relu_11 = div_1 = None
        convolution_25 = torch.ops.aten.convolution.default(mul_73, arg170_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_73 = arg170_1 = None
        add_87 = torch.ops.aten.add.Tensor(arg172_1, 1e-05);  arg172_1 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_301);  convolution_25 = unsqueeze_301 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_303);  sub_34 = unsqueeze_303 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_305);  mul_74 = unsqueeze_305 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        add_88 = torch.ops.aten.add.Tensor(mul_75, unsqueeze_307);  mul_75 = unsqueeze_307 = None
        convolution_26 = torch.ops.aten.convolution.default(add_88, arg175_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg175_1 = None
        add_89 = torch.ops.aten.add.Tensor(arg177_1, 1e-05);  arg177_1 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        sub_35 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_309);  convolution_26 = unsqueeze_309 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_311);  sub_35 = unsqueeze_311 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_313);  mul_76 = unsqueeze_313 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        add_90 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_315);  mul_77 = unsqueeze_315 = None
        add_91 = torch.ops.aten.add.Tensor(arg181_1, 1e-05);  arg181_1 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        sub_36 = torch.ops.aten.sub.Tensor(add_88, unsqueeze_317);  add_88 = unsqueeze_317 = None
        mul_78 = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_319);  sub_36 = unsqueeze_319 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_321);  mul_78 = unsqueeze_321 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        add_92 = torch.ops.aten.add.Tensor(mul_79, unsqueeze_323);  mul_79 = unsqueeze_323 = None
        add_93 = torch.ops.aten.add.Tensor(add_90, add_92);  add_90 = add_92 = None
        add_94 = torch.ops.aten.add.Tensor(add_93, add_76);  add_93 = add_76 = None
        convolution_27 = torch.ops.aten.convolution.default(add_94, arg184_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg184_1 = None
        add_95 = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_325);  convolution_27 = unsqueeze_325 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_327);  sub_37 = unsqueeze_327 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_329);  mul_80 = unsqueeze_329 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        add_96 = torch.ops.aten.add.Tensor(mul_81, unsqueeze_331);  mul_81 = unsqueeze_331 = None
        relu_13 = torch.ops.aten.relu.default(add_96);  add_96 = None
        convolution_28 = torch.ops.aten.convolution.default(relu_13, arg189_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg189_1 = None
        add_97 = torch.ops.aten.add.Tensor(arg191_1, 1e-05);  arg191_1 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_97);  add_97 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_333);  convolution_28 = unsqueeze_333 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_335);  sub_38 = unsqueeze_335 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_337);  mul_82 = unsqueeze_337 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        add_98 = torch.ops.aten.add.Tensor(mul_83, unsqueeze_339);  mul_83 = unsqueeze_339 = None
        add_99 = torch.ops.aten.add.Tensor(arg195_1, 1e-05);  arg195_1 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_340 = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_341 = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        unsqueeze_342 = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        sub_39 = torch.ops.aten.sub.Tensor(relu_13, unsqueeze_341);  relu_13 = unsqueeze_341 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_343);  sub_39 = unsqueeze_343 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(arg196_1, -1);  arg196_1 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_345);  mul_84 = unsqueeze_345 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        add_100 = torch.ops.aten.add.Tensor(mul_85, unsqueeze_347);  mul_85 = unsqueeze_347 = None
        add_101 = torch.ops.aten.add.Tensor(add_98, add_100);  add_98 = add_100 = None
        relu_14 = torch.ops.aten.relu.default(add_101);  add_101 = None
        convolution_29 = torch.ops.aten.convolution.default(relu_14, arg198_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 60);  relu_14 = arg198_1 = None
        add_102 = torch.ops.aten.add.Tensor(arg200_1, 1e-05);  arg200_1 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_349);  convolution_29 = unsqueeze_349 = None
        mul_86 = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_351);  sub_40 = unsqueeze_351 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_353);  mul_86 = unsqueeze_353 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        add_103 = torch.ops.aten.add.Tensor(mul_87, unsqueeze_355);  mul_87 = unsqueeze_355 = None
        convolution_30 = torch.ops.aten.convolution.default(add_103, arg203_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_103 = arg203_1 = None
        add_104 = torch.ops.aten.add.Tensor(arg205_1, 1e-05);  arg205_1 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_357);  convolution_30 = unsqueeze_357 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_359);  sub_41 = unsqueeze_359 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_361);  mul_88 = unsqueeze_361 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        add_105 = torch.ops.aten.add.Tensor(mul_89, unsqueeze_363);  mul_89 = unsqueeze_363 = None
        convolution_31 = torch.ops.aten.convolution.default(add_105, arg208_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg208_1 = None
        add_106 = torch.ops.aten.add.Tensor(arg210_1, 1e-05);  arg210_1 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_365);  convolution_31 = unsqueeze_365 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_367);  sub_42 = unsqueeze_367 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(arg211_1, -1);  arg211_1 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_369);  mul_90 = unsqueeze_369 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        add_107 = torch.ops.aten.add.Tensor(mul_91, unsqueeze_371);  mul_91 = unsqueeze_371 = None
        add_108 = torch.ops.aten.add.Tensor(arg214_1, 1e-05);  arg214_1 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        sub_43 = torch.ops.aten.sub.Tensor(add_105, unsqueeze_373);  add_105 = unsqueeze_373 = None
        mul_92 = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_375);  sub_43 = unsqueeze_375 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_377 = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        mul_93 = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_377);  mul_92 = unsqueeze_377 = None
        unsqueeze_378 = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        add_109 = torch.ops.aten.add.Tensor(mul_93, unsqueeze_379);  mul_93 = unsqueeze_379 = None
        add_110 = torch.ops.aten.add.Tensor(add_107, add_109);  add_107 = add_109 = None
        convolution_32 = torch.ops.aten.convolution.default(add_94, arg217_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 20);  add_94 = arg217_1 = None
        add_111 = torch.ops.aten.add.Tensor(arg219_1, 1e-05);  arg219_1 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_381);  convolution_32 = unsqueeze_381 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_383);  sub_44 = unsqueeze_383 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_385);  mul_94 = unsqueeze_385 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        add_112 = torch.ops.aten.add.Tensor(mul_95, unsqueeze_387);  mul_95 = unsqueeze_387 = None
        convolution_33 = torch.ops.aten.convolution.default(add_112, arg222_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_112 = arg222_1 = None
        add_113 = torch.ops.aten.add.Tensor(arg224_1, 1e-05);  arg224_1 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_389);  convolution_33 = unsqueeze_389 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_391);  sub_45 = unsqueeze_391 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_393);  mul_96 = unsqueeze_393 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_114 = torch.ops.aten.add.Tensor(mul_97, unsqueeze_395);  mul_97 = unsqueeze_395 = None
        add_115 = torch.ops.aten.add.Tensor(add_110, add_114);  add_110 = add_114 = None
        convolution_34 = torch.ops.aten.convolution.default(add_115, arg227_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg227_1 = None
        add_116 = torch.ops.aten.add.Tensor(arg229_1, 1e-05);  arg229_1 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        sub_46 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_397);  convolution_34 = unsqueeze_397 = None
        mul_98 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_399);  sub_46 = unsqueeze_399 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_401);  mul_98 = unsqueeze_401 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(arg231_1, -1);  arg231_1 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        add_117 = torch.ops.aten.add.Tensor(mul_99, unsqueeze_403);  mul_99 = unsqueeze_403 = None
        relu_15 = torch.ops.aten.relu.default(add_117);  add_117 = None
        convolution_35 = torch.ops.aten.convolution.default(relu_15, arg232_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 52);  arg232_1 = None
        add_118 = torch.ops.aten.add.Tensor(arg234_1, 1e-05);  arg234_1 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        sub_47 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_405);  convolution_35 = unsqueeze_405 = None
        mul_100 = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_407);  sub_47 = unsqueeze_407 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_409);  mul_100 = unsqueeze_409 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(arg236_1, -1);  arg236_1 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        add_119 = torch.ops.aten.add.Tensor(mul_101, unsqueeze_411);  mul_101 = unsqueeze_411 = None
        add_120 = torch.ops.aten.add.Tensor(arg238_1, 1e-05);  arg238_1 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        sub_48 = torch.ops.aten.sub.Tensor(relu_15, unsqueeze_413);  relu_15 = unsqueeze_413 = None
        mul_102 = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_415);  sub_48 = unsqueeze_415 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        mul_103 = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_417);  mul_102 = unsqueeze_417 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        add_121 = torch.ops.aten.add.Tensor(mul_103, unsqueeze_419);  mul_103 = unsqueeze_419 = None
        add_122 = torch.ops.aten.add.Tensor(add_119, add_121);  add_119 = add_121 = None
        relu_16 = torch.ops.aten.relu.default(add_122);  add_122 = None
        convolution_36 = torch.ops.aten.convolution.default(relu_16, arg241_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg241_1 = None
        add_123 = torch.ops.aten.add.Tensor(arg243_1, 1e-05);  arg243_1 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        sub_49 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_421);  convolution_36 = unsqueeze_421 = None
        mul_104 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_423);  sub_49 = unsqueeze_423 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_104, unsqueeze_425);  mul_104 = unsqueeze_425 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        add_124 = torch.ops.aten.add.Tensor(mul_105, unsqueeze_427);  mul_105 = unsqueeze_427 = None
        convolution_37 = torch.ops.aten.convolution.default(add_124, arg246_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg246_1 = None
        add_125 = torch.ops.aten.add.Tensor(arg248_1, 1e-05);  arg248_1 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        sub_50 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_429);  convolution_37 = unsqueeze_429 = None
        mul_106 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_431);  sub_50 = unsqueeze_431 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        mul_107 = torch.ops.aten.mul.Tensor(mul_106, unsqueeze_433);  mul_106 = unsqueeze_433 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(arg250_1, -1);  arg250_1 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        add_126 = torch.ops.aten.add.Tensor(mul_107, unsqueeze_435);  mul_107 = unsqueeze_435 = None
        add_127 = torch.ops.aten.add.Tensor(arg252_1, 1e-05);  arg252_1 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(arg251_1, -1);  arg251_1 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        sub_51 = torch.ops.aten.sub.Tensor(add_124, unsqueeze_437);  add_124 = unsqueeze_437 = None
        mul_108 = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_439);  sub_51 = unsqueeze_439 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(arg253_1, -1);  arg253_1 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_441);  mul_108 = unsqueeze_441 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        add_128 = torch.ops.aten.add.Tensor(mul_109, unsqueeze_443);  mul_109 = unsqueeze_443 = None
        add_129 = torch.ops.aten.add.Tensor(add_126, add_128);  add_126 = add_128 = None
        add_130 = torch.ops.aten.add.Tensor(add_129, add_115);  add_129 = add_115 = None
        convolution_38 = torch.ops.aten.convolution.default(add_130, arg255_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg255_1 = None
        add_131 = torch.ops.aten.add.Tensor(arg257_1, 1e-05);  arg257_1 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_131);  add_131 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        sub_52 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_445);  convolution_38 = unsqueeze_445 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_447);  sub_52 = unsqueeze_447 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_449);  mul_110 = unsqueeze_449 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        add_132 = torch.ops.aten.add.Tensor(mul_111, unsqueeze_451);  mul_111 = unsqueeze_451 = None
        relu_17 = torch.ops.aten.relu.default(add_132);  add_132 = None
        convolution_39 = torch.ops.aten.convolution.default(relu_17, arg260_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg260_1 = None
        add_133 = torch.ops.aten.add.Tensor(arg262_1, 1e-05);  arg262_1 = None
        rsqrt_53 = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        sub_53 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_453);  convolution_39 = unsqueeze_453 = None
        mul_112 = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_455);  sub_53 = unsqueeze_455 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        mul_113 = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_457);  mul_112 = unsqueeze_457 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        add_134 = torch.ops.aten.add.Tensor(mul_113, unsqueeze_459);  mul_113 = unsqueeze_459 = None
        add_135 = torch.ops.aten.add.Tensor(arg266_1, 1e-05);  arg266_1 = None
        rsqrt_54 = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        sub_54 = torch.ops.aten.sub.Tensor(relu_17, unsqueeze_461);  relu_17 = unsqueeze_461 = None
        mul_114 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_463);  sub_54 = unsqueeze_463 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        mul_115 = torch.ops.aten.mul.Tensor(mul_114, unsqueeze_465);  mul_114 = unsqueeze_465 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(arg268_1, -1);  arg268_1 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        add_136 = torch.ops.aten.add.Tensor(mul_115, unsqueeze_467);  mul_115 = unsqueeze_467 = None
        add_137 = torch.ops.aten.add.Tensor(add_134, add_136);  add_134 = add_136 = None
        relu_18 = torch.ops.aten.relu.default(add_137);  add_137 = None
        convolution_40 = torch.ops.aten.convolution.default(relu_18, arg269_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_18 = arg269_1 = None
        add_138 = torch.ops.aten.add.Tensor(arg271_1, 1e-05);  arg271_1 = None
        rsqrt_55 = torch.ops.aten.rsqrt.default(add_138);  add_138 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        sub_55 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_469);  convolution_40 = unsqueeze_469 = None
        mul_116 = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_471);  sub_55 = unsqueeze_471 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        mul_117 = torch.ops.aten.mul.Tensor(mul_116, unsqueeze_473);  mul_116 = unsqueeze_473 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(arg273_1, -1);  arg273_1 = None
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        add_139 = torch.ops.aten.add.Tensor(mul_117, unsqueeze_475);  mul_117 = unsqueeze_475 = None
        convolution_41 = torch.ops.aten.convolution.default(add_139, arg274_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg274_1 = None
        add_140 = torch.ops.aten.add.Tensor(arg276_1, 1e-05);  arg276_1 = None
        rsqrt_56 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        sub_56 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_477);  convolution_41 = unsqueeze_477 = None
        mul_118 = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_479);  sub_56 = unsqueeze_479 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        mul_119 = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_481);  mul_118 = unsqueeze_481 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(arg278_1, -1);  arg278_1 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        add_141 = torch.ops.aten.add.Tensor(mul_119, unsqueeze_483);  mul_119 = unsqueeze_483 = None
        add_142 = torch.ops.aten.add.Tensor(arg280_1, 1e-05);  arg280_1 = None
        rsqrt_57 = torch.ops.aten.rsqrt.default(add_142);  add_142 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        unsqueeze_486 = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        sub_57 = torch.ops.aten.sub.Tensor(add_139, unsqueeze_485);  add_139 = unsqueeze_485 = None
        mul_120 = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_487);  sub_57 = unsqueeze_487 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(arg281_1, -1);  arg281_1 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        mul_121 = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_489);  mul_120 = unsqueeze_489 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        add_143 = torch.ops.aten.add.Tensor(mul_121, unsqueeze_491);  mul_121 = unsqueeze_491 = None
        add_144 = torch.ops.aten.add.Tensor(add_141, add_143);  add_141 = add_143 = None
        add_145 = torch.ops.aten.add.Tensor(add_144, add_130);  add_144 = add_130 = None
        convolution_42 = torch.ops.aten.convolution.default(add_145, arg283_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg283_1 = None
        add_146 = torch.ops.aten.add.Tensor(arg285_1, 1e-05);  arg285_1 = None
        rsqrt_58 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        sub_58 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_493);  convolution_42 = unsqueeze_493 = None
        mul_122 = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_495);  sub_58 = unsqueeze_495 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(arg286_1, -1);  arg286_1 = None
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_497);  mul_122 = unsqueeze_497 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(arg287_1, -1);  arg287_1 = None
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        add_147 = torch.ops.aten.add.Tensor(mul_123, unsqueeze_499);  mul_123 = unsqueeze_499 = None
        relu_19 = torch.ops.aten.relu.default(add_147);  add_147 = None
        convolution_43 = torch.ops.aten.convolution.default(relu_19, arg288_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg288_1 = None
        add_148 = torch.ops.aten.add.Tensor(arg290_1, 1e-05);  arg290_1 = None
        rsqrt_59 = torch.ops.aten.rsqrt.default(add_148);  add_148 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(arg289_1, -1);  arg289_1 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        sub_59 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_501);  convolution_43 = unsqueeze_501 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_503);  sub_59 = unsqueeze_503 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_505 = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_505);  mul_124 = unsqueeze_505 = None
        unsqueeze_506 = torch.ops.aten.unsqueeze.default(arg292_1, -1);  arg292_1 = None
        unsqueeze_507 = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        add_149 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_507);  mul_125 = unsqueeze_507 = None
        add_150 = torch.ops.aten.add.Tensor(arg294_1, 1e-05);  arg294_1 = None
        rsqrt_60 = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        unsqueeze_508 = torch.ops.aten.unsqueeze.default(arg293_1, -1);  arg293_1 = None
        unsqueeze_509 = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        unsqueeze_510 = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        sub_60 = torch.ops.aten.sub.Tensor(relu_19, unsqueeze_509);  relu_19 = unsqueeze_509 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_511);  sub_60 = unsqueeze_511 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_513 = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_513);  mul_126 = unsqueeze_513 = None
        unsqueeze_514 = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_515 = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        add_151 = torch.ops.aten.add.Tensor(mul_127, unsqueeze_515);  mul_127 = unsqueeze_515 = None
        add_152 = torch.ops.aten.add.Tensor(add_149, add_151);  add_149 = add_151 = None
        relu_20 = torch.ops.aten.relu.default(add_152);  add_152 = None
        convolution_44 = torch.ops.aten.convolution.default(relu_20, arg297_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_20 = arg297_1 = None
        add_153 = torch.ops.aten.add.Tensor(arg299_1, 1e-05);  arg299_1 = None
        rsqrt_61 = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_516 = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_517 = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        unsqueeze_518 = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        sub_61 = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_517);  convolution_44 = unsqueeze_517 = None
        mul_128 = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_519);  sub_61 = unsqueeze_519 = None
        unsqueeze_520 = torch.ops.aten.unsqueeze.default(arg300_1, -1);  arg300_1 = None
        unsqueeze_521 = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        mul_129 = torch.ops.aten.mul.Tensor(mul_128, unsqueeze_521);  mul_128 = unsqueeze_521 = None
        unsqueeze_522 = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        add_154 = torch.ops.aten.add.Tensor(mul_129, unsqueeze_523);  mul_129 = unsqueeze_523 = None
        convolution_45 = torch.ops.aten.convolution.default(add_154, arg302_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg302_1 = None
        add_155 = torch.ops.aten.add.Tensor(arg304_1, 1e-05);  arg304_1 = None
        rsqrt_62 = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_524 = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_525 = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        unsqueeze_526 = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_527 = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        sub_62 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_525);  convolution_45 = unsqueeze_525 = None
        mul_130 = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_527);  sub_62 = unsqueeze_527 = None
        unsqueeze_528 = torch.ops.aten.unsqueeze.default(arg305_1, -1);  arg305_1 = None
        unsqueeze_529 = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        mul_131 = torch.ops.aten.mul.Tensor(mul_130, unsqueeze_529);  mul_130 = unsqueeze_529 = None
        unsqueeze_530 = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_531 = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        add_156 = torch.ops.aten.add.Tensor(mul_131, unsqueeze_531);  mul_131 = unsqueeze_531 = None
        add_157 = torch.ops.aten.add.Tensor(arg308_1, 1e-05);  arg308_1 = None
        rsqrt_63 = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        unsqueeze_532 = torch.ops.aten.unsqueeze.default(arg307_1, -1);  arg307_1 = None
        unsqueeze_533 = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        unsqueeze_534 = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_535 = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        sub_63 = torch.ops.aten.sub.Tensor(add_154, unsqueeze_533);  add_154 = unsqueeze_533 = None
        mul_132 = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_535);  sub_63 = unsqueeze_535 = None
        unsqueeze_536 = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_537 = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        mul_133 = torch.ops.aten.mul.Tensor(mul_132, unsqueeze_537);  mul_132 = unsqueeze_537 = None
        unsqueeze_538 = torch.ops.aten.unsqueeze.default(arg310_1, -1);  arg310_1 = None
        unsqueeze_539 = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        add_158 = torch.ops.aten.add.Tensor(mul_133, unsqueeze_539);  mul_133 = unsqueeze_539 = None
        add_159 = torch.ops.aten.add.Tensor(add_156, add_158);  add_156 = add_158 = None
        add_160 = torch.ops.aten.add.Tensor(add_159, add_145);  add_159 = add_145 = None
        convolution_46 = torch.ops.aten.convolution.default(add_160, arg311_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg311_1 = None
        add_161 = torch.ops.aten.add.Tensor(arg313_1, 1e-05);  arg313_1 = None
        rsqrt_64 = torch.ops.aten.rsqrt.default(add_161);  add_161 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(arg312_1, -1);  arg312_1 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_543 = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        sub_64 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_541);  convolution_46 = unsqueeze_541 = None
        mul_134 = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_543);  sub_64 = unsqueeze_543 = None
        unsqueeze_544 = torch.ops.aten.unsqueeze.default(arg314_1, -1);  arg314_1 = None
        unsqueeze_545 = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        mul_135 = torch.ops.aten.mul.Tensor(mul_134, unsqueeze_545);  mul_134 = unsqueeze_545 = None
        unsqueeze_546 = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_547 = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        add_162 = torch.ops.aten.add.Tensor(mul_135, unsqueeze_547);  mul_135 = unsqueeze_547 = None
        relu_21 = torch.ops.aten.relu.default(add_162);  add_162 = None
        convolution_47 = torch.ops.aten.convolution.default(relu_21, arg316_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 120);  arg316_1 = None
        add_163 = torch.ops.aten.add.Tensor(arg318_1, 1e-05);  arg318_1 = None
        rsqrt_65 = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
        unsqueeze_548 = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_551 = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        sub_65 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_549);  convolution_47 = unsqueeze_549 = None
        mul_136 = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_551);  sub_65 = unsqueeze_551 = None
        unsqueeze_552 = torch.ops.aten.unsqueeze.default(arg319_1, -1);  arg319_1 = None
        unsqueeze_553 = torch.ops.aten.unsqueeze.default(unsqueeze_552, -1);  unsqueeze_552 = None
        mul_137 = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_553);  mul_136 = unsqueeze_553 = None
        unsqueeze_554 = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_555 = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        add_164 = torch.ops.aten.add.Tensor(mul_137, unsqueeze_555);  mul_137 = unsqueeze_555 = None
        add_165 = torch.ops.aten.add.Tensor(arg322_1, 1e-05);  arg322_1 = None
        rsqrt_66 = torch.ops.aten.rsqrt.default(add_165);  add_165 = None
        unsqueeze_556 = torch.ops.aten.unsqueeze.default(arg321_1, -1);  arg321_1 = None
        unsqueeze_557 = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        unsqueeze_558 = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        sub_66 = torch.ops.aten.sub.Tensor(relu_21, unsqueeze_557);  relu_21 = unsqueeze_557 = None
        mul_138 = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_559);  sub_66 = unsqueeze_559 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        mul_139 = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_561);  mul_138 = unsqueeze_561 = None
        unsqueeze_562 = torch.ops.aten.unsqueeze.default(arg324_1, -1);  arg324_1 = None
        unsqueeze_563 = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        add_166 = torch.ops.aten.add.Tensor(mul_139, unsqueeze_563);  mul_139 = unsqueeze_563 = None
        add_167 = torch.ops.aten.add.Tensor(add_164, add_166);  add_164 = add_166 = None
        relu_22 = torch.ops.aten.relu.default(add_167);  add_167 = None
        mean_2 = torch.ops.aten.mean.dim(relu_22, [2, 3], True)
        view_12 = torch.ops.aten.view.default(mean_2, [1, 120]);  mean_2 = None
        unsqueeze_564 = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13 = torch.ops.aten.view.default(arg325_1, [32, 120]);  arg325_1 = None
        mul_140 = torch.ops.aten.mul.Tensor(unsqueeze_564, view_13);  unsqueeze_564 = view_13 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_140, [-1]);  mul_140 = None
        add_168 = torch.ops.aten.add.Tensor(sum_5, arg326_1);  sum_5 = arg326_1 = None
        unsqueeze_565 = torch.ops.aten.unsqueeze.default(add_168, 2);  add_168 = None
        unsqueeze_566 = torch.ops.aten.unsqueeze.default(unsqueeze_565, 3);  unsqueeze_565 = None
        relu_23 = torch.ops.aten.relu.default(unsqueeze_566);  unsqueeze_566 = None
        squeeze_4 = torch.ops.aten.squeeze.dim(relu_23, 3);  relu_23 = None
        squeeze_5 = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None
        view_16 = torch.ops.aten.view.default(arg327_1, [120, 32]);  arg327_1 = None
        unsqueeze_573 = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_574 = torch.ops.aten.unsqueeze.default(unsqueeze_573, 3);  unsqueeze_573 = None
        view_17 = torch.ops.aten.view.default(unsqueeze_574, [1, 32]);  unsqueeze_574 = None
        unsqueeze_575 = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        mul_141 = torch.ops.aten.mul.Tensor(unsqueeze_575, view_16);  unsqueeze_575 = view_16 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_141, [-1]);  mul_141 = None
        add_169 = torch.ops.aten.add.Tensor(sum_6, arg328_1);  sum_6 = arg328_1 = None
        unsqueeze_576 = torch.ops.aten.unsqueeze.default(add_169, 2);  add_169 = None
        unsqueeze_577 = torch.ops.aten.unsqueeze.default(unsqueeze_576, 3);  unsqueeze_576 = None
        add_170 = torch.ops.aten.add.Tensor(unsqueeze_577, 3);  unsqueeze_577 = None
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_170, 0);  add_170 = None
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2 = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_142 = torch.ops.aten.mul.Tensor(relu_22, div_2);  relu_22 = div_2 = None
        convolution_48 = torch.ops.aten.convolution.default(mul_142, arg329_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_142 = arg329_1 = None
        add_171 = torch.ops.aten.add.Tensor(arg331_1, 1e-05);  arg331_1 = None
        rsqrt_67 = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(arg330_1, -1);  arg330_1 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        unsqueeze_580 = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_581 = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        sub_67 = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_579);  convolution_48 = unsqueeze_579 = None
        mul_143 = torch.ops.aten.mul.Tensor(sub_67, unsqueeze_581);  sub_67 = unsqueeze_581 = None
        unsqueeze_582 = torch.ops.aten.unsqueeze.default(arg332_1, -1);  arg332_1 = None
        unsqueeze_583 = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        mul_144 = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_583);  mul_143 = unsqueeze_583 = None
        unsqueeze_584 = torch.ops.aten.unsqueeze.default(arg333_1, -1);  arg333_1 = None
        unsqueeze_585 = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        add_172 = torch.ops.aten.add.Tensor(mul_144, unsqueeze_585);  mul_144 = unsqueeze_585 = None
        convolution_49 = torch.ops.aten.convolution.default(add_172, arg334_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg334_1 = None
        add_173 = torch.ops.aten.add.Tensor(arg336_1, 1e-05);  arg336_1 = None
        rsqrt_68 = torch.ops.aten.rsqrt.default(add_173);  add_173 = None
        unsqueeze_586 = torch.ops.aten.unsqueeze.default(arg335_1, -1);  arg335_1 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(unsqueeze_586, -1);  unsqueeze_586 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_589 = torch.ops.aten.unsqueeze.default(unsqueeze_588, -1);  unsqueeze_588 = None
        sub_68 = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_587);  convolution_49 = unsqueeze_587 = None
        mul_145 = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_589);  sub_68 = unsqueeze_589 = None
        unsqueeze_590 = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_591 = torch.ops.aten.unsqueeze.default(unsqueeze_590, -1);  unsqueeze_590 = None
        mul_146 = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_591);  mul_145 = unsqueeze_591 = None
        unsqueeze_592 = torch.ops.aten.unsqueeze.default(arg338_1, -1);  arg338_1 = None
        unsqueeze_593 = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        add_174 = torch.ops.aten.add.Tensor(mul_146, unsqueeze_593);  mul_146 = unsqueeze_593 = None
        add_175 = torch.ops.aten.add.Tensor(arg340_1, 1e-05);  arg340_1 = None
        rsqrt_69 = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
        unsqueeze_594 = torch.ops.aten.unsqueeze.default(arg339_1, -1);  arg339_1 = None
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(rsqrt_69, -1);  rsqrt_69 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        sub_69 = torch.ops.aten.sub.Tensor(add_172, unsqueeze_595);  add_172 = unsqueeze_595 = None
        mul_147 = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_597);  sub_69 = unsqueeze_597 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(arg341_1, -1);  arg341_1 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_599);  mul_147 = unsqueeze_599 = None
        unsqueeze_600 = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_601 = torch.ops.aten.unsqueeze.default(unsqueeze_600, -1);  unsqueeze_600 = None
        add_176 = torch.ops.aten.add.Tensor(mul_148, unsqueeze_601);  mul_148 = unsqueeze_601 = None
        add_177 = torch.ops.aten.add.Tensor(add_174, add_176);  add_174 = add_176 = None
        convolution_50 = torch.ops.aten.convolution.default(add_160, arg343_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  add_160 = arg343_1 = None
        add_178 = torch.ops.aten.add.Tensor(arg345_1, 1e-05);  arg345_1 = None
        rsqrt_70 = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        unsqueeze_602 = torch.ops.aten.unsqueeze.default(arg344_1, -1);  arg344_1 = None
        unsqueeze_603 = torch.ops.aten.unsqueeze.default(unsqueeze_602, -1);  unsqueeze_602 = None
        unsqueeze_604 = torch.ops.aten.unsqueeze.default(rsqrt_70, -1);  rsqrt_70 = None
        unsqueeze_605 = torch.ops.aten.unsqueeze.default(unsqueeze_604, -1);  unsqueeze_604 = None
        sub_70 = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_603);  convolution_50 = unsqueeze_603 = None
        mul_149 = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_605);  sub_70 = unsqueeze_605 = None
        unsqueeze_606 = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_607 = torch.ops.aten.unsqueeze.default(unsqueeze_606, -1);  unsqueeze_606 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_149, unsqueeze_607);  mul_149 = unsqueeze_607 = None
        unsqueeze_608 = torch.ops.aten.unsqueeze.default(arg347_1, -1);  arg347_1 = None
        unsqueeze_609 = torch.ops.aten.unsqueeze.default(unsqueeze_608, -1);  unsqueeze_608 = None
        add_179 = torch.ops.aten.add.Tensor(mul_150, unsqueeze_609);  mul_150 = unsqueeze_609 = None
        convolution_51 = torch.ops.aten.convolution.default(add_179, arg348_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_179 = arg348_1 = None
        add_180 = torch.ops.aten.add.Tensor(arg350_1, 1e-05);  arg350_1 = None
        rsqrt_71 = torch.ops.aten.rsqrt.default(add_180);  add_180 = None
        unsqueeze_610 = torch.ops.aten.unsqueeze.default(arg349_1, -1);  arg349_1 = None
        unsqueeze_611 = torch.ops.aten.unsqueeze.default(unsqueeze_610, -1);  unsqueeze_610 = None
        unsqueeze_612 = torch.ops.aten.unsqueeze.default(rsqrt_71, -1);  rsqrt_71 = None
        unsqueeze_613 = torch.ops.aten.unsqueeze.default(unsqueeze_612, -1);  unsqueeze_612 = None
        sub_71 = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_611);  convolution_51 = unsqueeze_611 = None
        mul_151 = torch.ops.aten.mul.Tensor(sub_71, unsqueeze_613);  sub_71 = unsqueeze_613 = None
        unsqueeze_614 = torch.ops.aten.unsqueeze.default(arg351_1, -1);  arg351_1 = None
        unsqueeze_615 = torch.ops.aten.unsqueeze.default(unsqueeze_614, -1);  unsqueeze_614 = None
        mul_152 = torch.ops.aten.mul.Tensor(mul_151, unsqueeze_615);  mul_151 = unsqueeze_615 = None
        unsqueeze_616 = torch.ops.aten.unsqueeze.default(arg352_1, -1);  arg352_1 = None
        unsqueeze_617 = torch.ops.aten.unsqueeze.default(unsqueeze_616, -1);  unsqueeze_616 = None
        add_181 = torch.ops.aten.add.Tensor(mul_152, unsqueeze_617);  mul_152 = unsqueeze_617 = None
        add_182 = torch.ops.aten.add.Tensor(add_177, add_181);  add_177 = add_181 = None
        convolution_52 = torch.ops.aten.convolution.default(add_182, arg353_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg353_1 = None
        add_183 = torch.ops.aten.add.Tensor(arg355_1, 1e-05);  arg355_1 = None
        rsqrt_72 = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_618 = torch.ops.aten.unsqueeze.default(arg354_1, -1);  arg354_1 = None
        unsqueeze_619 = torch.ops.aten.unsqueeze.default(unsqueeze_618, -1);  unsqueeze_618 = None
        unsqueeze_620 = torch.ops.aten.unsqueeze.default(rsqrt_72, -1);  rsqrt_72 = None
        unsqueeze_621 = torch.ops.aten.unsqueeze.default(unsqueeze_620, -1);  unsqueeze_620 = None
        sub_72 = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_619);  convolution_52 = unsqueeze_619 = None
        mul_153 = torch.ops.aten.mul.Tensor(sub_72, unsqueeze_621);  sub_72 = unsqueeze_621 = None
        unsqueeze_622 = torch.ops.aten.unsqueeze.default(arg356_1, -1);  arg356_1 = None
        unsqueeze_623 = torch.ops.aten.unsqueeze.default(unsqueeze_622, -1);  unsqueeze_622 = None
        mul_154 = torch.ops.aten.mul.Tensor(mul_153, unsqueeze_623);  mul_153 = unsqueeze_623 = None
        unsqueeze_624 = torch.ops.aten.unsqueeze.default(arg357_1, -1);  arg357_1 = None
        unsqueeze_625 = torch.ops.aten.unsqueeze.default(unsqueeze_624, -1);  unsqueeze_624 = None
        add_184 = torch.ops.aten.add.Tensor(mul_154, unsqueeze_625);  mul_154 = unsqueeze_625 = None
        relu_24 = torch.ops.aten.relu.default(add_184);  add_184 = None
        convolution_53 = torch.ops.aten.convolution.default(relu_24, arg358_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 168);  arg358_1 = None
        add_185 = torch.ops.aten.add.Tensor(arg360_1, 1e-05);  arg360_1 = None
        rsqrt_73 = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_626 = torch.ops.aten.unsqueeze.default(arg359_1, -1);  arg359_1 = None
        unsqueeze_627 = torch.ops.aten.unsqueeze.default(unsqueeze_626, -1);  unsqueeze_626 = None
        unsqueeze_628 = torch.ops.aten.unsqueeze.default(rsqrt_73, -1);  rsqrt_73 = None
        unsqueeze_629 = torch.ops.aten.unsqueeze.default(unsqueeze_628, -1);  unsqueeze_628 = None
        sub_73 = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_627);  convolution_53 = unsqueeze_627 = None
        mul_155 = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_629);  sub_73 = unsqueeze_629 = None
        unsqueeze_630 = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_631 = torch.ops.aten.unsqueeze.default(unsqueeze_630, -1);  unsqueeze_630 = None
        mul_156 = torch.ops.aten.mul.Tensor(mul_155, unsqueeze_631);  mul_155 = unsqueeze_631 = None
        unsqueeze_632 = torch.ops.aten.unsqueeze.default(arg362_1, -1);  arg362_1 = None
        unsqueeze_633 = torch.ops.aten.unsqueeze.default(unsqueeze_632, -1);  unsqueeze_632 = None
        add_186 = torch.ops.aten.add.Tensor(mul_156, unsqueeze_633);  mul_156 = unsqueeze_633 = None
        add_187 = torch.ops.aten.add.Tensor(arg364_1, 1e-05);  arg364_1 = None
        rsqrt_74 = torch.ops.aten.rsqrt.default(add_187);  add_187 = None
        unsqueeze_634 = torch.ops.aten.unsqueeze.default(arg363_1, -1);  arg363_1 = None
        unsqueeze_635 = torch.ops.aten.unsqueeze.default(unsqueeze_634, -1);  unsqueeze_634 = None
        unsqueeze_636 = torch.ops.aten.unsqueeze.default(rsqrt_74, -1);  rsqrt_74 = None
        unsqueeze_637 = torch.ops.aten.unsqueeze.default(unsqueeze_636, -1);  unsqueeze_636 = None
        sub_74 = torch.ops.aten.sub.Tensor(relu_24, unsqueeze_635);  relu_24 = unsqueeze_635 = None
        mul_157 = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_637);  sub_74 = unsqueeze_637 = None
        unsqueeze_638 = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_639 = torch.ops.aten.unsqueeze.default(unsqueeze_638, -1);  unsqueeze_638 = None
        mul_158 = torch.ops.aten.mul.Tensor(mul_157, unsqueeze_639);  mul_157 = unsqueeze_639 = None
        unsqueeze_640 = torch.ops.aten.unsqueeze.default(arg366_1, -1);  arg366_1 = None
        unsqueeze_641 = torch.ops.aten.unsqueeze.default(unsqueeze_640, -1);  unsqueeze_640 = None
        add_188 = torch.ops.aten.add.Tensor(mul_158, unsqueeze_641);  mul_158 = unsqueeze_641 = None
        add_189 = torch.ops.aten.add.Tensor(add_186, add_188);  add_186 = add_188 = None
        relu_25 = torch.ops.aten.relu.default(add_189);  add_189 = None
        mean_3 = torch.ops.aten.mean.dim(relu_25, [2, 3], True)
        view_18 = torch.ops.aten.view.default(mean_3, [1, 168]);  mean_3 = None
        unsqueeze_642 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19 = torch.ops.aten.view.default(arg367_1, [44, 168]);  arg367_1 = None
        mul_159 = torch.ops.aten.mul.Tensor(unsqueeze_642, view_19);  unsqueeze_642 = view_19 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_159, [-1]);  mul_159 = None
        add_190 = torch.ops.aten.add.Tensor(sum_7, arg368_1);  sum_7 = arg368_1 = None
        unsqueeze_643 = torch.ops.aten.unsqueeze.default(add_190, 2);  add_190 = None
        unsqueeze_644 = torch.ops.aten.unsqueeze.default(unsqueeze_643, 3);  unsqueeze_643 = None
        relu_26 = torch.ops.aten.relu.default(unsqueeze_644);  unsqueeze_644 = None
        squeeze_6 = torch.ops.aten.squeeze.dim(relu_26, 3);  relu_26 = None
        squeeze_7 = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None
        view_22 = torch.ops.aten.view.default(arg369_1, [168, 44]);  arg369_1 = None
        unsqueeze_651 = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_652 = torch.ops.aten.unsqueeze.default(unsqueeze_651, 3);  unsqueeze_651 = None
        view_23 = torch.ops.aten.view.default(unsqueeze_652, [1, 44]);  unsqueeze_652 = None
        unsqueeze_653 = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        mul_160 = torch.ops.aten.mul.Tensor(unsqueeze_653, view_22);  unsqueeze_653 = view_22 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_160, [-1]);  mul_160 = None
        add_191 = torch.ops.aten.add.Tensor(sum_8, arg370_1);  sum_8 = arg370_1 = None
        unsqueeze_654 = torch.ops.aten.unsqueeze.default(add_191, 2);  add_191 = None
        unsqueeze_655 = torch.ops.aten.unsqueeze.default(unsqueeze_654, 3);  unsqueeze_654 = None
        add_192 = torch.ops.aten.add.Tensor(unsqueeze_655, 3);  unsqueeze_655 = None
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_192, 0);  add_192 = None
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3 = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_161 = torch.ops.aten.mul.Tensor(relu_25, div_3);  relu_25 = div_3 = None
        convolution_54 = torch.ops.aten.convolution.default(mul_161, arg371_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_161 = arg371_1 = None
        add_193 = torch.ops.aten.add.Tensor(arg373_1, 1e-05);  arg373_1 = None
        rsqrt_75 = torch.ops.aten.rsqrt.default(add_193);  add_193 = None
        unsqueeze_656 = torch.ops.aten.unsqueeze.default(arg372_1, -1);  arg372_1 = None
        unsqueeze_657 = torch.ops.aten.unsqueeze.default(unsqueeze_656, -1);  unsqueeze_656 = None
        unsqueeze_658 = torch.ops.aten.unsqueeze.default(rsqrt_75, -1);  rsqrt_75 = None
        unsqueeze_659 = torch.ops.aten.unsqueeze.default(unsqueeze_658, -1);  unsqueeze_658 = None
        sub_75 = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_657);  convolution_54 = unsqueeze_657 = None
        mul_162 = torch.ops.aten.mul.Tensor(sub_75, unsqueeze_659);  sub_75 = unsqueeze_659 = None
        unsqueeze_660 = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_661 = torch.ops.aten.unsqueeze.default(unsqueeze_660, -1);  unsqueeze_660 = None
        mul_163 = torch.ops.aten.mul.Tensor(mul_162, unsqueeze_661);  mul_162 = unsqueeze_661 = None
        unsqueeze_662 = torch.ops.aten.unsqueeze.default(arg375_1, -1);  arg375_1 = None
        unsqueeze_663 = torch.ops.aten.unsqueeze.default(unsqueeze_662, -1);  unsqueeze_662 = None
        add_194 = torch.ops.aten.add.Tensor(mul_163, unsqueeze_663);  mul_163 = unsqueeze_663 = None
        convolution_55 = torch.ops.aten.convolution.default(add_194, arg376_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg376_1 = None
        add_195 = torch.ops.aten.add.Tensor(arg378_1, 1e-05);  arg378_1 = None
        rsqrt_76 = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_664 = torch.ops.aten.unsqueeze.default(arg377_1, -1);  arg377_1 = None
        unsqueeze_665 = torch.ops.aten.unsqueeze.default(unsqueeze_664, -1);  unsqueeze_664 = None
        unsqueeze_666 = torch.ops.aten.unsqueeze.default(rsqrt_76, -1);  rsqrt_76 = None
        unsqueeze_667 = torch.ops.aten.unsqueeze.default(unsqueeze_666, -1);  unsqueeze_666 = None
        sub_76 = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_665);  convolution_55 = unsqueeze_665 = None
        mul_164 = torch.ops.aten.mul.Tensor(sub_76, unsqueeze_667);  sub_76 = unsqueeze_667 = None
        unsqueeze_668 = torch.ops.aten.unsqueeze.default(arg379_1, -1);  arg379_1 = None
        unsqueeze_669 = torch.ops.aten.unsqueeze.default(unsqueeze_668, -1);  unsqueeze_668 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_164, unsqueeze_669);  mul_164 = unsqueeze_669 = None
        unsqueeze_670 = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_671 = torch.ops.aten.unsqueeze.default(unsqueeze_670, -1);  unsqueeze_670 = None
        add_196 = torch.ops.aten.add.Tensor(mul_165, unsqueeze_671);  mul_165 = unsqueeze_671 = None
        add_197 = torch.ops.aten.add.Tensor(arg382_1, 1e-05);  arg382_1 = None
        rsqrt_77 = torch.ops.aten.rsqrt.default(add_197);  add_197 = None
        unsqueeze_672 = torch.ops.aten.unsqueeze.default(arg381_1, -1);  arg381_1 = None
        unsqueeze_673 = torch.ops.aten.unsqueeze.default(unsqueeze_672, -1);  unsqueeze_672 = None
        unsqueeze_674 = torch.ops.aten.unsqueeze.default(rsqrt_77, -1);  rsqrt_77 = None
        unsqueeze_675 = torch.ops.aten.unsqueeze.default(unsqueeze_674, -1);  unsqueeze_674 = None
        sub_77 = torch.ops.aten.sub.Tensor(add_194, unsqueeze_673);  add_194 = unsqueeze_673 = None
        mul_166 = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_675);  sub_77 = unsqueeze_675 = None
        unsqueeze_676 = torch.ops.aten.unsqueeze.default(arg383_1, -1);  arg383_1 = None
        unsqueeze_677 = torch.ops.aten.unsqueeze.default(unsqueeze_676, -1);  unsqueeze_676 = None
        mul_167 = torch.ops.aten.mul.Tensor(mul_166, unsqueeze_677);  mul_166 = unsqueeze_677 = None
        unsqueeze_678 = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_679 = torch.ops.aten.unsqueeze.default(unsqueeze_678, -1);  unsqueeze_678 = None
        add_198 = torch.ops.aten.add.Tensor(mul_167, unsqueeze_679);  mul_167 = unsqueeze_679 = None
        add_199 = torch.ops.aten.add.Tensor(add_196, add_198);  add_196 = add_198 = None
        add_200 = torch.ops.aten.add.Tensor(add_199, add_182);  add_199 = add_182 = None
        convolution_56 = torch.ops.aten.convolution.default(add_200, arg385_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg385_1 = None
        add_201 = torch.ops.aten.add.Tensor(arg387_1, 1e-05);  arg387_1 = None
        rsqrt_78 = torch.ops.aten.rsqrt.default(add_201);  add_201 = None
        unsqueeze_680 = torch.ops.aten.unsqueeze.default(arg386_1, -1);  arg386_1 = None
        unsqueeze_681 = torch.ops.aten.unsqueeze.default(unsqueeze_680, -1);  unsqueeze_680 = None
        unsqueeze_682 = torch.ops.aten.unsqueeze.default(rsqrt_78, -1);  rsqrt_78 = None
        unsqueeze_683 = torch.ops.aten.unsqueeze.default(unsqueeze_682, -1);  unsqueeze_682 = None
        sub_78 = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_681);  convolution_56 = unsqueeze_681 = None
        mul_168 = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_683);  sub_78 = unsqueeze_683 = None
        unsqueeze_684 = torch.ops.aten.unsqueeze.default(arg388_1, -1);  arg388_1 = None
        unsqueeze_685 = torch.ops.aten.unsqueeze.default(unsqueeze_684, -1);  unsqueeze_684 = None
        mul_169 = torch.ops.aten.mul.Tensor(mul_168, unsqueeze_685);  mul_168 = unsqueeze_685 = None
        unsqueeze_686 = torch.ops.aten.unsqueeze.default(arg389_1, -1);  arg389_1 = None
        unsqueeze_687 = torch.ops.aten.unsqueeze.default(unsqueeze_686, -1);  unsqueeze_686 = None
        add_202 = torch.ops.aten.add.Tensor(mul_169, unsqueeze_687);  mul_169 = unsqueeze_687 = None
        relu_27 = torch.ops.aten.relu.default(add_202);  add_202 = None
        convolution_57 = torch.ops.aten.convolution.default(relu_27, arg390_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 168);  arg390_1 = None
        add_203 = torch.ops.aten.add.Tensor(arg392_1, 1e-05);  arg392_1 = None
        rsqrt_79 = torch.ops.aten.rsqrt.default(add_203);  add_203 = None
        unsqueeze_688 = torch.ops.aten.unsqueeze.default(arg391_1, -1);  arg391_1 = None
        unsqueeze_689 = torch.ops.aten.unsqueeze.default(unsqueeze_688, -1);  unsqueeze_688 = None
        unsqueeze_690 = torch.ops.aten.unsqueeze.default(rsqrt_79, -1);  rsqrt_79 = None
        unsqueeze_691 = torch.ops.aten.unsqueeze.default(unsqueeze_690, -1);  unsqueeze_690 = None
        sub_79 = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_689);  convolution_57 = unsqueeze_689 = None
        mul_170 = torch.ops.aten.mul.Tensor(sub_79, unsqueeze_691);  sub_79 = unsqueeze_691 = None
        unsqueeze_692 = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_693 = torch.ops.aten.unsqueeze.default(unsqueeze_692, -1);  unsqueeze_692 = None
        mul_171 = torch.ops.aten.mul.Tensor(mul_170, unsqueeze_693);  mul_170 = unsqueeze_693 = None
        unsqueeze_694 = torch.ops.aten.unsqueeze.default(arg394_1, -1);  arg394_1 = None
        unsqueeze_695 = torch.ops.aten.unsqueeze.default(unsqueeze_694, -1);  unsqueeze_694 = None
        add_204 = torch.ops.aten.add.Tensor(mul_171, unsqueeze_695);  mul_171 = unsqueeze_695 = None
        add_205 = torch.ops.aten.add.Tensor(arg396_1, 1e-05);  arg396_1 = None
        rsqrt_80 = torch.ops.aten.rsqrt.default(add_205);  add_205 = None
        unsqueeze_696 = torch.ops.aten.unsqueeze.default(arg395_1, -1);  arg395_1 = None
        unsqueeze_697 = torch.ops.aten.unsqueeze.default(unsqueeze_696, -1);  unsqueeze_696 = None
        unsqueeze_698 = torch.ops.aten.unsqueeze.default(rsqrt_80, -1);  rsqrt_80 = None
        unsqueeze_699 = torch.ops.aten.unsqueeze.default(unsqueeze_698, -1);  unsqueeze_698 = None
        sub_80 = torch.ops.aten.sub.Tensor(relu_27, unsqueeze_697);  relu_27 = unsqueeze_697 = None
        mul_172 = torch.ops.aten.mul.Tensor(sub_80, unsqueeze_699);  sub_80 = unsqueeze_699 = None
        unsqueeze_700 = torch.ops.aten.unsqueeze.default(arg397_1, -1);  arg397_1 = None
        unsqueeze_701 = torch.ops.aten.unsqueeze.default(unsqueeze_700, -1);  unsqueeze_700 = None
        mul_173 = torch.ops.aten.mul.Tensor(mul_172, unsqueeze_701);  mul_172 = unsqueeze_701 = None
        unsqueeze_702 = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_703 = torch.ops.aten.unsqueeze.default(unsqueeze_702, -1);  unsqueeze_702 = None
        add_206 = torch.ops.aten.add.Tensor(mul_173, unsqueeze_703);  mul_173 = unsqueeze_703 = None
        add_207 = torch.ops.aten.add.Tensor(add_204, add_206);  add_204 = add_206 = None
        relu_28 = torch.ops.aten.relu.default(add_207);  add_207 = None
        convolution_58 = torch.ops.aten.convolution.default(relu_28, arg399_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 168);  relu_28 = arg399_1 = None
        add_208 = torch.ops.aten.add.Tensor(arg401_1, 1e-05);  arg401_1 = None
        rsqrt_81 = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        unsqueeze_704 = torch.ops.aten.unsqueeze.default(arg400_1, -1);  arg400_1 = None
        unsqueeze_705 = torch.ops.aten.unsqueeze.default(unsqueeze_704, -1);  unsqueeze_704 = None
        unsqueeze_706 = torch.ops.aten.unsqueeze.default(rsqrt_81, -1);  rsqrt_81 = None
        unsqueeze_707 = torch.ops.aten.unsqueeze.default(unsqueeze_706, -1);  unsqueeze_706 = None
        sub_81 = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_705);  convolution_58 = unsqueeze_705 = None
        mul_174 = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_707);  sub_81 = unsqueeze_707 = None
        unsqueeze_708 = torch.ops.aten.unsqueeze.default(arg402_1, -1);  arg402_1 = None
        unsqueeze_709 = torch.ops.aten.unsqueeze.default(unsqueeze_708, -1);  unsqueeze_708 = None
        mul_175 = torch.ops.aten.mul.Tensor(mul_174, unsqueeze_709);  mul_174 = unsqueeze_709 = None
        unsqueeze_710 = torch.ops.aten.unsqueeze.default(arg403_1, -1);  arg403_1 = None
        unsqueeze_711 = torch.ops.aten.unsqueeze.default(unsqueeze_710, -1);  unsqueeze_710 = None
        add_209 = torch.ops.aten.add.Tensor(mul_175, unsqueeze_711);  mul_175 = unsqueeze_711 = None
        mean_4 = torch.ops.aten.mean.dim(add_209, [2, 3], True)
        view_24 = torch.ops.aten.view.default(mean_4, [1, 168]);  mean_4 = None
        unsqueeze_712 = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25 = torch.ops.aten.view.default(arg404_1, [44, 168]);  arg404_1 = None
        mul_176 = torch.ops.aten.mul.Tensor(unsqueeze_712, view_25);  unsqueeze_712 = view_25 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_176, [-1]);  mul_176 = None
        add_210 = torch.ops.aten.add.Tensor(sum_9, arg405_1);  sum_9 = arg405_1 = None
        unsqueeze_713 = torch.ops.aten.unsqueeze.default(add_210, 2);  add_210 = None
        unsqueeze_714 = torch.ops.aten.unsqueeze.default(unsqueeze_713, 3);  unsqueeze_713 = None
        relu_29 = torch.ops.aten.relu.default(unsqueeze_714);  unsqueeze_714 = None
        squeeze_8 = torch.ops.aten.squeeze.dim(relu_29, 3);  relu_29 = None
        squeeze_9 = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None
        view_28 = torch.ops.aten.view.default(arg406_1, [168, 44]);  arg406_1 = None
        unsqueeze_721 = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_722 = torch.ops.aten.unsqueeze.default(unsqueeze_721, 3);  unsqueeze_721 = None
        view_29 = torch.ops.aten.view.default(unsqueeze_722, [1, 44]);  unsqueeze_722 = None
        unsqueeze_723 = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        mul_177 = torch.ops.aten.mul.Tensor(unsqueeze_723, view_28);  unsqueeze_723 = view_28 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_177, [-1]);  mul_177 = None
        add_211 = torch.ops.aten.add.Tensor(sum_10, arg407_1);  sum_10 = arg407_1 = None
        unsqueeze_724 = torch.ops.aten.unsqueeze.default(add_211, 2);  add_211 = None
        unsqueeze_725 = torch.ops.aten.unsqueeze.default(unsqueeze_724, 3);  unsqueeze_724 = None
        add_212 = torch.ops.aten.add.Tensor(unsqueeze_725, 3);  unsqueeze_725 = None
        clamp_min_4 = torch.ops.aten.clamp_min.default(add_212, 0);  add_212 = None
        clamp_max_4 = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        div_4 = torch.ops.aten.div.Tensor(clamp_max_4, 6);  clamp_max_4 = None
        mul_178 = torch.ops.aten.mul.Tensor(add_209, div_4);  add_209 = div_4 = None
        convolution_59 = torch.ops.aten.convolution.default(mul_178, arg408_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_178 = arg408_1 = None
        add_213 = torch.ops.aten.add.Tensor(arg410_1, 1e-05);  arg410_1 = None
        rsqrt_82 = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        unsqueeze_726 = torch.ops.aten.unsqueeze.default(arg409_1, -1);  arg409_1 = None
        unsqueeze_727 = torch.ops.aten.unsqueeze.default(unsqueeze_726, -1);  unsqueeze_726 = None
        unsqueeze_728 = torch.ops.aten.unsqueeze.default(rsqrt_82, -1);  rsqrt_82 = None
        unsqueeze_729 = torch.ops.aten.unsqueeze.default(unsqueeze_728, -1);  unsqueeze_728 = None
        sub_82 = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_727);  convolution_59 = unsqueeze_727 = None
        mul_179 = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_729);  sub_82 = unsqueeze_729 = None
        unsqueeze_730 = torch.ops.aten.unsqueeze.default(arg411_1, -1);  arg411_1 = None
        unsqueeze_731 = torch.ops.aten.unsqueeze.default(unsqueeze_730, -1);  unsqueeze_730 = None
        mul_180 = torch.ops.aten.mul.Tensor(mul_179, unsqueeze_731);  mul_179 = unsqueeze_731 = None
        unsqueeze_732 = torch.ops.aten.unsqueeze.default(arg412_1, -1);  arg412_1 = None
        unsqueeze_733 = torch.ops.aten.unsqueeze.default(unsqueeze_732, -1);  unsqueeze_732 = None
        add_214 = torch.ops.aten.add.Tensor(mul_180, unsqueeze_733);  mul_180 = unsqueeze_733 = None
        convolution_60 = torch.ops.aten.convolution.default(add_214, arg413_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg413_1 = None
        add_215 = torch.ops.aten.add.Tensor(arg415_1, 1e-05);  arg415_1 = None
        rsqrt_83 = torch.ops.aten.rsqrt.default(add_215);  add_215 = None
        unsqueeze_734 = torch.ops.aten.unsqueeze.default(arg414_1, -1);  arg414_1 = None
        unsqueeze_735 = torch.ops.aten.unsqueeze.default(unsqueeze_734, -1);  unsqueeze_734 = None
        unsqueeze_736 = torch.ops.aten.unsqueeze.default(rsqrt_83, -1);  rsqrt_83 = None
        unsqueeze_737 = torch.ops.aten.unsqueeze.default(unsqueeze_736, -1);  unsqueeze_736 = None
        sub_83 = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_735);  convolution_60 = unsqueeze_735 = None
        mul_181 = torch.ops.aten.mul.Tensor(sub_83, unsqueeze_737);  sub_83 = unsqueeze_737 = None
        unsqueeze_738 = torch.ops.aten.unsqueeze.default(arg416_1, -1);  arg416_1 = None
        unsqueeze_739 = torch.ops.aten.unsqueeze.default(unsqueeze_738, -1);  unsqueeze_738 = None
        mul_182 = torch.ops.aten.mul.Tensor(mul_181, unsqueeze_739);  mul_181 = unsqueeze_739 = None
        unsqueeze_740 = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_741 = torch.ops.aten.unsqueeze.default(unsqueeze_740, -1);  unsqueeze_740 = None
        add_216 = torch.ops.aten.add.Tensor(mul_182, unsqueeze_741);  mul_182 = unsqueeze_741 = None
        add_217 = torch.ops.aten.add.Tensor(arg419_1, 1e-05);  arg419_1 = None
        rsqrt_84 = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        unsqueeze_742 = torch.ops.aten.unsqueeze.default(arg418_1, -1);  arg418_1 = None
        unsqueeze_743 = torch.ops.aten.unsqueeze.default(unsqueeze_742, -1);  unsqueeze_742 = None
        unsqueeze_744 = torch.ops.aten.unsqueeze.default(rsqrt_84, -1);  rsqrt_84 = None
        unsqueeze_745 = torch.ops.aten.unsqueeze.default(unsqueeze_744, -1);  unsqueeze_744 = None
        sub_84 = torch.ops.aten.sub.Tensor(add_214, unsqueeze_743);  add_214 = unsqueeze_743 = None
        mul_183 = torch.ops.aten.mul.Tensor(sub_84, unsqueeze_745);  sub_84 = unsqueeze_745 = None
        unsqueeze_746 = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_747 = torch.ops.aten.unsqueeze.default(unsqueeze_746, -1);  unsqueeze_746 = None
        mul_184 = torch.ops.aten.mul.Tensor(mul_183, unsqueeze_747);  mul_183 = unsqueeze_747 = None
        unsqueeze_748 = torch.ops.aten.unsqueeze.default(arg421_1, -1);  arg421_1 = None
        unsqueeze_749 = torch.ops.aten.unsqueeze.default(unsqueeze_748, -1);  unsqueeze_748 = None
        add_218 = torch.ops.aten.add.Tensor(mul_184, unsqueeze_749);  mul_184 = unsqueeze_749 = None
        add_219 = torch.ops.aten.add.Tensor(add_216, add_218);  add_216 = add_218 = None
        convolution_61 = torch.ops.aten.convolution.default(add_200, arg422_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 56);  add_200 = arg422_1 = None
        add_220 = torch.ops.aten.add.Tensor(arg424_1, 1e-05);  arg424_1 = None
        rsqrt_85 = torch.ops.aten.rsqrt.default(add_220);  add_220 = None
        unsqueeze_750 = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_751 = torch.ops.aten.unsqueeze.default(unsqueeze_750, -1);  unsqueeze_750 = None
        unsqueeze_752 = torch.ops.aten.unsqueeze.default(rsqrt_85, -1);  rsqrt_85 = None
        unsqueeze_753 = torch.ops.aten.unsqueeze.default(unsqueeze_752, -1);  unsqueeze_752 = None
        sub_85 = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_751);  convolution_61 = unsqueeze_751 = None
        mul_185 = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_753);  sub_85 = unsqueeze_753 = None
        unsqueeze_754 = torch.ops.aten.unsqueeze.default(arg425_1, -1);  arg425_1 = None
        unsqueeze_755 = torch.ops.aten.unsqueeze.default(unsqueeze_754, -1);  unsqueeze_754 = None
        mul_186 = torch.ops.aten.mul.Tensor(mul_185, unsqueeze_755);  mul_185 = unsqueeze_755 = None
        unsqueeze_756 = torch.ops.aten.unsqueeze.default(arg426_1, -1);  arg426_1 = None
        unsqueeze_757 = torch.ops.aten.unsqueeze.default(unsqueeze_756, -1);  unsqueeze_756 = None
        add_221 = torch.ops.aten.add.Tensor(mul_186, unsqueeze_757);  mul_186 = unsqueeze_757 = None
        convolution_62 = torch.ops.aten.convolution.default(add_221, arg427_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_221 = arg427_1 = None
        add_222 = torch.ops.aten.add.Tensor(arg429_1, 1e-05);  arg429_1 = None
        rsqrt_86 = torch.ops.aten.rsqrt.default(add_222);  add_222 = None
        unsqueeze_758 = torch.ops.aten.unsqueeze.default(arg428_1, -1);  arg428_1 = None
        unsqueeze_759 = torch.ops.aten.unsqueeze.default(unsqueeze_758, -1);  unsqueeze_758 = None
        unsqueeze_760 = torch.ops.aten.unsqueeze.default(rsqrt_86, -1);  rsqrt_86 = None
        unsqueeze_761 = torch.ops.aten.unsqueeze.default(unsqueeze_760, -1);  unsqueeze_760 = None
        sub_86 = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_759);  convolution_62 = unsqueeze_759 = None
        mul_187 = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_761);  sub_86 = unsqueeze_761 = None
        unsqueeze_762 = torch.ops.aten.unsqueeze.default(arg430_1, -1);  arg430_1 = None
        unsqueeze_763 = torch.ops.aten.unsqueeze.default(unsqueeze_762, -1);  unsqueeze_762 = None
        mul_188 = torch.ops.aten.mul.Tensor(mul_187, unsqueeze_763);  mul_187 = unsqueeze_763 = None
        unsqueeze_764 = torch.ops.aten.unsqueeze.default(arg431_1, -1);  arg431_1 = None
        unsqueeze_765 = torch.ops.aten.unsqueeze.default(unsqueeze_764, -1);  unsqueeze_764 = None
        add_223 = torch.ops.aten.add.Tensor(mul_188, unsqueeze_765);  mul_188 = unsqueeze_765 = None
        add_224 = torch.ops.aten.add.Tensor(add_219, add_223);  add_219 = add_223 = None
        convolution_63 = torch.ops.aten.convolution.default(add_224, arg432_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg432_1 = None
        add_225 = torch.ops.aten.add.Tensor(arg434_1, 1e-05);  arg434_1 = None
        rsqrt_87 = torch.ops.aten.rsqrt.default(add_225);  add_225 = None
        unsqueeze_766 = torch.ops.aten.unsqueeze.default(arg433_1, -1);  arg433_1 = None
        unsqueeze_767 = torch.ops.aten.unsqueeze.default(unsqueeze_766, -1);  unsqueeze_766 = None
        unsqueeze_768 = torch.ops.aten.unsqueeze.default(rsqrt_87, -1);  rsqrt_87 = None
        unsqueeze_769 = torch.ops.aten.unsqueeze.default(unsqueeze_768, -1);  unsqueeze_768 = None
        sub_87 = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_767);  convolution_63 = unsqueeze_767 = None
        mul_189 = torch.ops.aten.mul.Tensor(sub_87, unsqueeze_769);  sub_87 = unsqueeze_769 = None
        unsqueeze_770 = torch.ops.aten.unsqueeze.default(arg435_1, -1);  arg435_1 = None
        unsqueeze_771 = torch.ops.aten.unsqueeze.default(unsqueeze_770, -1);  unsqueeze_770 = None
        mul_190 = torch.ops.aten.mul.Tensor(mul_189, unsqueeze_771);  mul_189 = unsqueeze_771 = None
        unsqueeze_772 = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_773 = torch.ops.aten.unsqueeze.default(unsqueeze_772, -1);  unsqueeze_772 = None
        add_226 = torch.ops.aten.add.Tensor(mul_190, unsqueeze_773);  mul_190 = unsqueeze_773 = None
        relu_30 = torch.ops.aten.relu.default(add_226);  add_226 = None
        convolution_64 = torch.ops.aten.convolution.default(relu_30, arg437_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg437_1 = None
        add_227 = torch.ops.aten.add.Tensor(arg439_1, 1e-05);  arg439_1 = None
        rsqrt_88 = torch.ops.aten.rsqrt.default(add_227);  add_227 = None
        unsqueeze_774 = torch.ops.aten.unsqueeze.default(arg438_1, -1);  arg438_1 = None
        unsqueeze_775 = torch.ops.aten.unsqueeze.default(unsqueeze_774, -1);  unsqueeze_774 = None
        unsqueeze_776 = torch.ops.aten.unsqueeze.default(rsqrt_88, -1);  rsqrt_88 = None
        unsqueeze_777 = torch.ops.aten.unsqueeze.default(unsqueeze_776, -1);  unsqueeze_776 = None
        sub_88 = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_775);  convolution_64 = unsqueeze_775 = None
        mul_191 = torch.ops.aten.mul.Tensor(sub_88, unsqueeze_777);  sub_88 = unsqueeze_777 = None
        unsqueeze_778 = torch.ops.aten.unsqueeze.default(arg440_1, -1);  arg440_1 = None
        unsqueeze_779 = torch.ops.aten.unsqueeze.default(unsqueeze_778, -1);  unsqueeze_778 = None
        mul_192 = torch.ops.aten.mul.Tensor(mul_191, unsqueeze_779);  mul_191 = unsqueeze_779 = None
        unsqueeze_780 = torch.ops.aten.unsqueeze.default(arg441_1, -1);  arg441_1 = None
        unsqueeze_781 = torch.ops.aten.unsqueeze.default(unsqueeze_780, -1);  unsqueeze_780 = None
        add_228 = torch.ops.aten.add.Tensor(mul_192, unsqueeze_781);  mul_192 = unsqueeze_781 = None
        add_229 = torch.ops.aten.add.Tensor(arg443_1, 1e-05);  arg443_1 = None
        rsqrt_89 = torch.ops.aten.rsqrt.default(add_229);  add_229 = None
        unsqueeze_782 = torch.ops.aten.unsqueeze.default(arg442_1, -1);  arg442_1 = None
        unsqueeze_783 = torch.ops.aten.unsqueeze.default(unsqueeze_782, -1);  unsqueeze_782 = None
        unsqueeze_784 = torch.ops.aten.unsqueeze.default(rsqrt_89, -1);  rsqrt_89 = None
        unsqueeze_785 = torch.ops.aten.unsqueeze.default(unsqueeze_784, -1);  unsqueeze_784 = None
        sub_89 = torch.ops.aten.sub.Tensor(relu_30, unsqueeze_783);  relu_30 = unsqueeze_783 = None
        mul_193 = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_785);  sub_89 = unsqueeze_785 = None
        unsqueeze_786 = torch.ops.aten.unsqueeze.default(arg444_1, -1);  arg444_1 = None
        unsqueeze_787 = torch.ops.aten.unsqueeze.default(unsqueeze_786, -1);  unsqueeze_786 = None
        mul_194 = torch.ops.aten.mul.Tensor(mul_193, unsqueeze_787);  mul_193 = unsqueeze_787 = None
        unsqueeze_788 = torch.ops.aten.unsqueeze.default(arg445_1, -1);  arg445_1 = None
        unsqueeze_789 = torch.ops.aten.unsqueeze.default(unsqueeze_788, -1);  unsqueeze_788 = None
        add_230 = torch.ops.aten.add.Tensor(mul_194, unsqueeze_789);  mul_194 = unsqueeze_789 = None
        add_231 = torch.ops.aten.add.Tensor(add_228, add_230);  add_228 = add_230 = None
        relu_31 = torch.ops.aten.relu.default(add_231);  add_231 = None
        convolution_65 = torch.ops.aten.convolution.default(relu_31, arg446_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_31 = arg446_1 = None
        add_232 = torch.ops.aten.add.Tensor(arg448_1, 1e-05);  arg448_1 = None
        rsqrt_90 = torch.ops.aten.rsqrt.default(add_232);  add_232 = None
        unsqueeze_790 = torch.ops.aten.unsqueeze.default(arg447_1, -1);  arg447_1 = None
        unsqueeze_791 = torch.ops.aten.unsqueeze.default(unsqueeze_790, -1);  unsqueeze_790 = None
        unsqueeze_792 = torch.ops.aten.unsqueeze.default(rsqrt_90, -1);  rsqrt_90 = None
        unsqueeze_793 = torch.ops.aten.unsqueeze.default(unsqueeze_792, -1);  unsqueeze_792 = None
        sub_90 = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_791);  convolution_65 = unsqueeze_791 = None
        mul_195 = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_793);  sub_90 = unsqueeze_793 = None
        unsqueeze_794 = torch.ops.aten.unsqueeze.default(arg449_1, -1);  arg449_1 = None
        unsqueeze_795 = torch.ops.aten.unsqueeze.default(unsqueeze_794, -1);  unsqueeze_794 = None
        mul_196 = torch.ops.aten.mul.Tensor(mul_195, unsqueeze_795);  mul_195 = unsqueeze_795 = None
        unsqueeze_796 = torch.ops.aten.unsqueeze.default(arg450_1, -1);  arg450_1 = None
        unsqueeze_797 = torch.ops.aten.unsqueeze.default(unsqueeze_796, -1);  unsqueeze_796 = None
        add_233 = torch.ops.aten.add.Tensor(mul_196, unsqueeze_797);  mul_196 = unsqueeze_797 = None
        convolution_66 = torch.ops.aten.convolution.default(add_233, arg451_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg451_1 = None
        add_234 = torch.ops.aten.add.Tensor(arg453_1, 1e-05);  arg453_1 = None
        rsqrt_91 = torch.ops.aten.rsqrt.default(add_234);  add_234 = None
        unsqueeze_798 = torch.ops.aten.unsqueeze.default(arg452_1, -1);  arg452_1 = None
        unsqueeze_799 = torch.ops.aten.unsqueeze.default(unsqueeze_798, -1);  unsqueeze_798 = None
        unsqueeze_800 = torch.ops.aten.unsqueeze.default(rsqrt_91, -1);  rsqrt_91 = None
        unsqueeze_801 = torch.ops.aten.unsqueeze.default(unsqueeze_800, -1);  unsqueeze_800 = None
        sub_91 = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_799);  convolution_66 = unsqueeze_799 = None
        mul_197 = torch.ops.aten.mul.Tensor(sub_91, unsqueeze_801);  sub_91 = unsqueeze_801 = None
        unsqueeze_802 = torch.ops.aten.unsqueeze.default(arg454_1, -1);  arg454_1 = None
        unsqueeze_803 = torch.ops.aten.unsqueeze.default(unsqueeze_802, -1);  unsqueeze_802 = None
        mul_198 = torch.ops.aten.mul.Tensor(mul_197, unsqueeze_803);  mul_197 = unsqueeze_803 = None
        unsqueeze_804 = torch.ops.aten.unsqueeze.default(arg455_1, -1);  arg455_1 = None
        unsqueeze_805 = torch.ops.aten.unsqueeze.default(unsqueeze_804, -1);  unsqueeze_804 = None
        add_235 = torch.ops.aten.add.Tensor(mul_198, unsqueeze_805);  mul_198 = unsqueeze_805 = None
        add_236 = torch.ops.aten.add.Tensor(arg457_1, 1e-05);  arg457_1 = None
        rsqrt_92 = torch.ops.aten.rsqrt.default(add_236);  add_236 = None
        unsqueeze_806 = torch.ops.aten.unsqueeze.default(arg456_1, -1);  arg456_1 = None
        unsqueeze_807 = torch.ops.aten.unsqueeze.default(unsqueeze_806, -1);  unsqueeze_806 = None
        unsqueeze_808 = torch.ops.aten.unsqueeze.default(rsqrt_92, -1);  rsqrt_92 = None
        unsqueeze_809 = torch.ops.aten.unsqueeze.default(unsqueeze_808, -1);  unsqueeze_808 = None
        sub_92 = torch.ops.aten.sub.Tensor(add_233, unsqueeze_807);  add_233 = unsqueeze_807 = None
        mul_199 = torch.ops.aten.mul.Tensor(sub_92, unsqueeze_809);  sub_92 = unsqueeze_809 = None
        unsqueeze_810 = torch.ops.aten.unsqueeze.default(arg458_1, -1);  arg458_1 = None
        unsqueeze_811 = torch.ops.aten.unsqueeze.default(unsqueeze_810, -1);  unsqueeze_810 = None
        mul_200 = torch.ops.aten.mul.Tensor(mul_199, unsqueeze_811);  mul_199 = unsqueeze_811 = None
        unsqueeze_812 = torch.ops.aten.unsqueeze.default(arg459_1, -1);  arg459_1 = None
        unsqueeze_813 = torch.ops.aten.unsqueeze.default(unsqueeze_812, -1);  unsqueeze_812 = None
        add_237 = torch.ops.aten.add.Tensor(mul_200, unsqueeze_813);  mul_200 = unsqueeze_813 = None
        add_238 = torch.ops.aten.add.Tensor(add_235, add_237);  add_235 = add_237 = None
        add_239 = torch.ops.aten.add.Tensor(add_238, add_224);  add_238 = add_224 = None
        convolution_67 = torch.ops.aten.convolution.default(add_239, arg460_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg460_1 = None
        add_240 = torch.ops.aten.add.Tensor(arg462_1, 1e-05);  arg462_1 = None
        rsqrt_93 = torch.ops.aten.rsqrt.default(add_240);  add_240 = None
        unsqueeze_814 = torch.ops.aten.unsqueeze.default(arg461_1, -1);  arg461_1 = None
        unsqueeze_815 = torch.ops.aten.unsqueeze.default(unsqueeze_814, -1);  unsqueeze_814 = None
        unsqueeze_816 = torch.ops.aten.unsqueeze.default(rsqrt_93, -1);  rsqrt_93 = None
        unsqueeze_817 = torch.ops.aten.unsqueeze.default(unsqueeze_816, -1);  unsqueeze_816 = None
        sub_93 = torch.ops.aten.sub.Tensor(convolution_67, unsqueeze_815);  convolution_67 = unsqueeze_815 = None
        mul_201 = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_817);  sub_93 = unsqueeze_817 = None
        unsqueeze_818 = torch.ops.aten.unsqueeze.default(arg463_1, -1);  arg463_1 = None
        unsqueeze_819 = torch.ops.aten.unsqueeze.default(unsqueeze_818, -1);  unsqueeze_818 = None
        mul_202 = torch.ops.aten.mul.Tensor(mul_201, unsqueeze_819);  mul_201 = unsqueeze_819 = None
        unsqueeze_820 = torch.ops.aten.unsqueeze.default(arg464_1, -1);  arg464_1 = None
        unsqueeze_821 = torch.ops.aten.unsqueeze.default(unsqueeze_820, -1);  unsqueeze_820 = None
        add_241 = torch.ops.aten.add.Tensor(mul_202, unsqueeze_821);  mul_202 = unsqueeze_821 = None
        relu_32 = torch.ops.aten.relu.default(add_241);  add_241 = None
        convolution_68 = torch.ops.aten.convolution.default(relu_32, arg465_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg465_1 = None
        add_242 = torch.ops.aten.add.Tensor(arg467_1, 1e-05);  arg467_1 = None
        rsqrt_94 = torch.ops.aten.rsqrt.default(add_242);  add_242 = None
        unsqueeze_822 = torch.ops.aten.unsqueeze.default(arg466_1, -1);  arg466_1 = None
        unsqueeze_823 = torch.ops.aten.unsqueeze.default(unsqueeze_822, -1);  unsqueeze_822 = None
        unsqueeze_824 = torch.ops.aten.unsqueeze.default(rsqrt_94, -1);  rsqrt_94 = None
        unsqueeze_825 = torch.ops.aten.unsqueeze.default(unsqueeze_824, -1);  unsqueeze_824 = None
        sub_94 = torch.ops.aten.sub.Tensor(convolution_68, unsqueeze_823);  convolution_68 = unsqueeze_823 = None
        mul_203 = torch.ops.aten.mul.Tensor(sub_94, unsqueeze_825);  sub_94 = unsqueeze_825 = None
        unsqueeze_826 = torch.ops.aten.unsqueeze.default(arg468_1, -1);  arg468_1 = None
        unsqueeze_827 = torch.ops.aten.unsqueeze.default(unsqueeze_826, -1);  unsqueeze_826 = None
        mul_204 = torch.ops.aten.mul.Tensor(mul_203, unsqueeze_827);  mul_203 = unsqueeze_827 = None
        unsqueeze_828 = torch.ops.aten.unsqueeze.default(arg469_1, -1);  arg469_1 = None
        unsqueeze_829 = torch.ops.aten.unsqueeze.default(unsqueeze_828, -1);  unsqueeze_828 = None
        add_243 = torch.ops.aten.add.Tensor(mul_204, unsqueeze_829);  mul_204 = unsqueeze_829 = None
        add_244 = torch.ops.aten.add.Tensor(arg471_1, 1e-05);  arg471_1 = None
        rsqrt_95 = torch.ops.aten.rsqrt.default(add_244);  add_244 = None
        unsqueeze_830 = torch.ops.aten.unsqueeze.default(arg470_1, -1);  arg470_1 = None
        unsqueeze_831 = torch.ops.aten.unsqueeze.default(unsqueeze_830, -1);  unsqueeze_830 = None
        unsqueeze_832 = torch.ops.aten.unsqueeze.default(rsqrt_95, -1);  rsqrt_95 = None
        unsqueeze_833 = torch.ops.aten.unsqueeze.default(unsqueeze_832, -1);  unsqueeze_832 = None
        sub_95 = torch.ops.aten.sub.Tensor(relu_32, unsqueeze_831);  relu_32 = unsqueeze_831 = None
        mul_205 = torch.ops.aten.mul.Tensor(sub_95, unsqueeze_833);  sub_95 = unsqueeze_833 = None
        unsqueeze_834 = torch.ops.aten.unsqueeze.default(arg472_1, -1);  arg472_1 = None
        unsqueeze_835 = torch.ops.aten.unsqueeze.default(unsqueeze_834, -1);  unsqueeze_834 = None
        mul_206 = torch.ops.aten.mul.Tensor(mul_205, unsqueeze_835);  mul_205 = unsqueeze_835 = None
        unsqueeze_836 = torch.ops.aten.unsqueeze.default(arg473_1, -1);  arg473_1 = None
        unsqueeze_837 = torch.ops.aten.unsqueeze.default(unsqueeze_836, -1);  unsqueeze_836 = None
        add_245 = torch.ops.aten.add.Tensor(mul_206, unsqueeze_837);  mul_206 = unsqueeze_837 = None
        add_246 = torch.ops.aten.add.Tensor(add_243, add_245);  add_243 = add_245 = None
        relu_33 = torch.ops.aten.relu.default(add_246);  add_246 = None
        mean_5 = torch.ops.aten.mean.dim(relu_33, [2, 3], True)
        view_30 = torch.ops.aten.view.default(mean_5, [1, 240]);  mean_5 = None
        unsqueeze_838 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31 = torch.ops.aten.view.default(arg474_1, [60, 240]);  arg474_1 = None
        mul_207 = torch.ops.aten.mul.Tensor(unsqueeze_838, view_31);  unsqueeze_838 = view_31 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_207, [-1]);  mul_207 = None
        add_247 = torch.ops.aten.add.Tensor(sum_11, arg475_1);  sum_11 = arg475_1 = None
        unsqueeze_839 = torch.ops.aten.unsqueeze.default(add_247, 2);  add_247 = None
        unsqueeze_840 = torch.ops.aten.unsqueeze.default(unsqueeze_839, 3);  unsqueeze_839 = None
        relu_34 = torch.ops.aten.relu.default(unsqueeze_840);  unsqueeze_840 = None
        squeeze_10 = torch.ops.aten.squeeze.dim(relu_34, 3);  relu_34 = None
        squeeze_11 = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None
        view_34 = torch.ops.aten.view.default(arg476_1, [240, 60]);  arg476_1 = None
        unsqueeze_847 = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_848 = torch.ops.aten.unsqueeze.default(unsqueeze_847, 3);  unsqueeze_847 = None
        view_35 = torch.ops.aten.view.default(unsqueeze_848, [1, 60]);  unsqueeze_848 = None
        unsqueeze_849 = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        mul_208 = torch.ops.aten.mul.Tensor(unsqueeze_849, view_34);  unsqueeze_849 = view_34 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_208, [-1]);  mul_208 = None
        add_248 = torch.ops.aten.add.Tensor(sum_12, arg477_1);  sum_12 = arg477_1 = None
        unsqueeze_850 = torch.ops.aten.unsqueeze.default(add_248, 2);  add_248 = None
        unsqueeze_851 = torch.ops.aten.unsqueeze.default(unsqueeze_850, 3);  unsqueeze_850 = None
        add_249 = torch.ops.aten.add.Tensor(unsqueeze_851, 3);  unsqueeze_851 = None
        clamp_min_5 = torch.ops.aten.clamp_min.default(add_249, 0);  add_249 = None
        clamp_max_5 = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        div_5 = torch.ops.aten.div.Tensor(clamp_max_5, 6);  clamp_max_5 = None
        mul_209 = torch.ops.aten.mul.Tensor(relu_33, div_5);  relu_33 = div_5 = None
        convolution_69 = torch.ops.aten.convolution.default(mul_209, arg478_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_209 = arg478_1 = None
        add_250 = torch.ops.aten.add.Tensor(arg480_1, 1e-05);  arg480_1 = None
        rsqrt_96 = torch.ops.aten.rsqrt.default(add_250);  add_250 = None
        unsqueeze_852 = torch.ops.aten.unsqueeze.default(arg479_1, -1);  arg479_1 = None
        unsqueeze_853 = torch.ops.aten.unsqueeze.default(unsqueeze_852, -1);  unsqueeze_852 = None
        unsqueeze_854 = torch.ops.aten.unsqueeze.default(rsqrt_96, -1);  rsqrt_96 = None
        unsqueeze_855 = torch.ops.aten.unsqueeze.default(unsqueeze_854, -1);  unsqueeze_854 = None
        sub_96 = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_853);  convolution_69 = unsqueeze_853 = None
        mul_210 = torch.ops.aten.mul.Tensor(sub_96, unsqueeze_855);  sub_96 = unsqueeze_855 = None
        unsqueeze_856 = torch.ops.aten.unsqueeze.default(arg481_1, -1);  arg481_1 = None
        unsqueeze_857 = torch.ops.aten.unsqueeze.default(unsqueeze_856, -1);  unsqueeze_856 = None
        mul_211 = torch.ops.aten.mul.Tensor(mul_210, unsqueeze_857);  mul_210 = unsqueeze_857 = None
        unsqueeze_858 = torch.ops.aten.unsqueeze.default(arg482_1, -1);  arg482_1 = None
        unsqueeze_859 = torch.ops.aten.unsqueeze.default(unsqueeze_858, -1);  unsqueeze_858 = None
        add_251 = torch.ops.aten.add.Tensor(mul_211, unsqueeze_859);  mul_211 = unsqueeze_859 = None
        convolution_70 = torch.ops.aten.convolution.default(add_251, arg483_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg483_1 = None
        add_252 = torch.ops.aten.add.Tensor(arg485_1, 1e-05);  arg485_1 = None
        rsqrt_97 = torch.ops.aten.rsqrt.default(add_252);  add_252 = None
        unsqueeze_860 = torch.ops.aten.unsqueeze.default(arg484_1, -1);  arg484_1 = None
        unsqueeze_861 = torch.ops.aten.unsqueeze.default(unsqueeze_860, -1);  unsqueeze_860 = None
        unsqueeze_862 = torch.ops.aten.unsqueeze.default(rsqrt_97, -1);  rsqrt_97 = None
        unsqueeze_863 = torch.ops.aten.unsqueeze.default(unsqueeze_862, -1);  unsqueeze_862 = None
        sub_97 = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_861);  convolution_70 = unsqueeze_861 = None
        mul_212 = torch.ops.aten.mul.Tensor(sub_97, unsqueeze_863);  sub_97 = unsqueeze_863 = None
        unsqueeze_864 = torch.ops.aten.unsqueeze.default(arg486_1, -1);  arg486_1 = None
        unsqueeze_865 = torch.ops.aten.unsqueeze.default(unsqueeze_864, -1);  unsqueeze_864 = None
        mul_213 = torch.ops.aten.mul.Tensor(mul_212, unsqueeze_865);  mul_212 = unsqueeze_865 = None
        unsqueeze_866 = torch.ops.aten.unsqueeze.default(arg487_1, -1);  arg487_1 = None
        unsqueeze_867 = torch.ops.aten.unsqueeze.default(unsqueeze_866, -1);  unsqueeze_866 = None
        add_253 = torch.ops.aten.add.Tensor(mul_213, unsqueeze_867);  mul_213 = unsqueeze_867 = None
        add_254 = torch.ops.aten.add.Tensor(arg489_1, 1e-05);  arg489_1 = None
        rsqrt_98 = torch.ops.aten.rsqrt.default(add_254);  add_254 = None
        unsqueeze_868 = torch.ops.aten.unsqueeze.default(arg488_1, -1);  arg488_1 = None
        unsqueeze_869 = torch.ops.aten.unsqueeze.default(unsqueeze_868, -1);  unsqueeze_868 = None
        unsqueeze_870 = torch.ops.aten.unsqueeze.default(rsqrt_98, -1);  rsqrt_98 = None
        unsqueeze_871 = torch.ops.aten.unsqueeze.default(unsqueeze_870, -1);  unsqueeze_870 = None
        sub_98 = torch.ops.aten.sub.Tensor(add_251, unsqueeze_869);  add_251 = unsqueeze_869 = None
        mul_214 = torch.ops.aten.mul.Tensor(sub_98, unsqueeze_871);  sub_98 = unsqueeze_871 = None
        unsqueeze_872 = torch.ops.aten.unsqueeze.default(arg490_1, -1);  arg490_1 = None
        unsqueeze_873 = torch.ops.aten.unsqueeze.default(unsqueeze_872, -1);  unsqueeze_872 = None
        mul_215 = torch.ops.aten.mul.Tensor(mul_214, unsqueeze_873);  mul_214 = unsqueeze_873 = None
        unsqueeze_874 = torch.ops.aten.unsqueeze.default(arg491_1, -1);  arg491_1 = None
        unsqueeze_875 = torch.ops.aten.unsqueeze.default(unsqueeze_874, -1);  unsqueeze_874 = None
        add_255 = torch.ops.aten.add.Tensor(mul_215, unsqueeze_875);  mul_215 = unsqueeze_875 = None
        add_256 = torch.ops.aten.add.Tensor(add_253, add_255);  add_253 = add_255 = None
        add_257 = torch.ops.aten.add.Tensor(add_256, add_239);  add_256 = add_239 = None
        convolution_71 = torch.ops.aten.convolution.default(add_257, arg492_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg492_1 = None
        add_258 = torch.ops.aten.add.Tensor(arg494_1, 1e-05);  arg494_1 = None
        rsqrt_99 = torch.ops.aten.rsqrt.default(add_258);  add_258 = None
        unsqueeze_876 = torch.ops.aten.unsqueeze.default(arg493_1, -1);  arg493_1 = None
        unsqueeze_877 = torch.ops.aten.unsqueeze.default(unsqueeze_876, -1);  unsqueeze_876 = None
        unsqueeze_878 = torch.ops.aten.unsqueeze.default(rsqrt_99, -1);  rsqrt_99 = None
        unsqueeze_879 = torch.ops.aten.unsqueeze.default(unsqueeze_878, -1);  unsqueeze_878 = None
        sub_99 = torch.ops.aten.sub.Tensor(convolution_71, unsqueeze_877);  convolution_71 = unsqueeze_877 = None
        mul_216 = torch.ops.aten.mul.Tensor(sub_99, unsqueeze_879);  sub_99 = unsqueeze_879 = None
        unsqueeze_880 = torch.ops.aten.unsqueeze.default(arg495_1, -1);  arg495_1 = None
        unsqueeze_881 = torch.ops.aten.unsqueeze.default(unsqueeze_880, -1);  unsqueeze_880 = None
        mul_217 = torch.ops.aten.mul.Tensor(mul_216, unsqueeze_881);  mul_216 = unsqueeze_881 = None
        unsqueeze_882 = torch.ops.aten.unsqueeze.default(arg496_1, -1);  arg496_1 = None
        unsqueeze_883 = torch.ops.aten.unsqueeze.default(unsqueeze_882, -1);  unsqueeze_882 = None
        add_259 = torch.ops.aten.add.Tensor(mul_217, unsqueeze_883);  mul_217 = unsqueeze_883 = None
        relu_35 = torch.ops.aten.relu.default(add_259);  add_259 = None
        convolution_72 = torch.ops.aten.convolution.default(relu_35, arg497_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg497_1 = None
        add_260 = torch.ops.aten.add.Tensor(arg499_1, 1e-05);  arg499_1 = None
        rsqrt_100 = torch.ops.aten.rsqrt.default(add_260);  add_260 = None
        unsqueeze_884 = torch.ops.aten.unsqueeze.default(arg498_1, -1);  arg498_1 = None
        unsqueeze_885 = torch.ops.aten.unsqueeze.default(unsqueeze_884, -1);  unsqueeze_884 = None
        unsqueeze_886 = torch.ops.aten.unsqueeze.default(rsqrt_100, -1);  rsqrt_100 = None
        unsqueeze_887 = torch.ops.aten.unsqueeze.default(unsqueeze_886, -1);  unsqueeze_886 = None
        sub_100 = torch.ops.aten.sub.Tensor(convolution_72, unsqueeze_885);  convolution_72 = unsqueeze_885 = None
        mul_218 = torch.ops.aten.mul.Tensor(sub_100, unsqueeze_887);  sub_100 = unsqueeze_887 = None
        unsqueeze_888 = torch.ops.aten.unsqueeze.default(arg500_1, -1);  arg500_1 = None
        unsqueeze_889 = torch.ops.aten.unsqueeze.default(unsqueeze_888, -1);  unsqueeze_888 = None
        mul_219 = torch.ops.aten.mul.Tensor(mul_218, unsqueeze_889);  mul_218 = unsqueeze_889 = None
        unsqueeze_890 = torch.ops.aten.unsqueeze.default(arg501_1, -1);  arg501_1 = None
        unsqueeze_891 = torch.ops.aten.unsqueeze.default(unsqueeze_890, -1);  unsqueeze_890 = None
        add_261 = torch.ops.aten.add.Tensor(mul_219, unsqueeze_891);  mul_219 = unsqueeze_891 = None
        add_262 = torch.ops.aten.add.Tensor(arg503_1, 1e-05);  arg503_1 = None
        rsqrt_101 = torch.ops.aten.rsqrt.default(add_262);  add_262 = None
        unsqueeze_892 = torch.ops.aten.unsqueeze.default(arg502_1, -1);  arg502_1 = None
        unsqueeze_893 = torch.ops.aten.unsqueeze.default(unsqueeze_892, -1);  unsqueeze_892 = None
        unsqueeze_894 = torch.ops.aten.unsqueeze.default(rsqrt_101, -1);  rsqrt_101 = None
        unsqueeze_895 = torch.ops.aten.unsqueeze.default(unsqueeze_894, -1);  unsqueeze_894 = None
        sub_101 = torch.ops.aten.sub.Tensor(relu_35, unsqueeze_893);  relu_35 = unsqueeze_893 = None
        mul_220 = torch.ops.aten.mul.Tensor(sub_101, unsqueeze_895);  sub_101 = unsqueeze_895 = None
        unsqueeze_896 = torch.ops.aten.unsqueeze.default(arg504_1, -1);  arg504_1 = None
        unsqueeze_897 = torch.ops.aten.unsqueeze.default(unsqueeze_896, -1);  unsqueeze_896 = None
        mul_221 = torch.ops.aten.mul.Tensor(mul_220, unsqueeze_897);  mul_220 = unsqueeze_897 = None
        unsqueeze_898 = torch.ops.aten.unsqueeze.default(arg505_1, -1);  arg505_1 = None
        unsqueeze_899 = torch.ops.aten.unsqueeze.default(unsqueeze_898, -1);  unsqueeze_898 = None
        add_263 = torch.ops.aten.add.Tensor(mul_221, unsqueeze_899);  mul_221 = unsqueeze_899 = None
        add_264 = torch.ops.aten.add.Tensor(add_261, add_263);  add_261 = add_263 = None
        relu_36 = torch.ops.aten.relu.default(add_264);  add_264 = None
        convolution_73 = torch.ops.aten.convolution.default(relu_36, arg506_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_36 = arg506_1 = None
        add_265 = torch.ops.aten.add.Tensor(arg508_1, 1e-05);  arg508_1 = None
        rsqrt_102 = torch.ops.aten.rsqrt.default(add_265);  add_265 = None
        unsqueeze_900 = torch.ops.aten.unsqueeze.default(arg507_1, -1);  arg507_1 = None
        unsqueeze_901 = torch.ops.aten.unsqueeze.default(unsqueeze_900, -1);  unsqueeze_900 = None
        unsqueeze_902 = torch.ops.aten.unsqueeze.default(rsqrt_102, -1);  rsqrt_102 = None
        unsqueeze_903 = torch.ops.aten.unsqueeze.default(unsqueeze_902, -1);  unsqueeze_902 = None
        sub_102 = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_901);  convolution_73 = unsqueeze_901 = None
        mul_222 = torch.ops.aten.mul.Tensor(sub_102, unsqueeze_903);  sub_102 = unsqueeze_903 = None
        unsqueeze_904 = torch.ops.aten.unsqueeze.default(arg509_1, -1);  arg509_1 = None
        unsqueeze_905 = torch.ops.aten.unsqueeze.default(unsqueeze_904, -1);  unsqueeze_904 = None
        mul_223 = torch.ops.aten.mul.Tensor(mul_222, unsqueeze_905);  mul_222 = unsqueeze_905 = None
        unsqueeze_906 = torch.ops.aten.unsqueeze.default(arg510_1, -1);  arg510_1 = None
        unsqueeze_907 = torch.ops.aten.unsqueeze.default(unsqueeze_906, -1);  unsqueeze_906 = None
        add_266 = torch.ops.aten.add.Tensor(mul_223, unsqueeze_907);  mul_223 = unsqueeze_907 = None
        convolution_74 = torch.ops.aten.convolution.default(add_266, arg511_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg511_1 = None
        add_267 = torch.ops.aten.add.Tensor(arg513_1, 1e-05);  arg513_1 = None
        rsqrt_103 = torch.ops.aten.rsqrt.default(add_267);  add_267 = None
        unsqueeze_908 = torch.ops.aten.unsqueeze.default(arg512_1, -1);  arg512_1 = None
        unsqueeze_909 = torch.ops.aten.unsqueeze.default(unsqueeze_908, -1);  unsqueeze_908 = None
        unsqueeze_910 = torch.ops.aten.unsqueeze.default(rsqrt_103, -1);  rsqrt_103 = None
        unsqueeze_911 = torch.ops.aten.unsqueeze.default(unsqueeze_910, -1);  unsqueeze_910 = None
        sub_103 = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_909);  convolution_74 = unsqueeze_909 = None
        mul_224 = torch.ops.aten.mul.Tensor(sub_103, unsqueeze_911);  sub_103 = unsqueeze_911 = None
        unsqueeze_912 = torch.ops.aten.unsqueeze.default(arg514_1, -1);  arg514_1 = None
        unsqueeze_913 = torch.ops.aten.unsqueeze.default(unsqueeze_912, -1);  unsqueeze_912 = None
        mul_225 = torch.ops.aten.mul.Tensor(mul_224, unsqueeze_913);  mul_224 = unsqueeze_913 = None
        unsqueeze_914 = torch.ops.aten.unsqueeze.default(arg515_1, -1);  arg515_1 = None
        unsqueeze_915 = torch.ops.aten.unsqueeze.default(unsqueeze_914, -1);  unsqueeze_914 = None
        add_268 = torch.ops.aten.add.Tensor(mul_225, unsqueeze_915);  mul_225 = unsqueeze_915 = None
        add_269 = torch.ops.aten.add.Tensor(arg517_1, 1e-05);  arg517_1 = None
        rsqrt_104 = torch.ops.aten.rsqrt.default(add_269);  add_269 = None
        unsqueeze_916 = torch.ops.aten.unsqueeze.default(arg516_1, -1);  arg516_1 = None
        unsqueeze_917 = torch.ops.aten.unsqueeze.default(unsqueeze_916, -1);  unsqueeze_916 = None
        unsqueeze_918 = torch.ops.aten.unsqueeze.default(rsqrt_104, -1);  rsqrt_104 = None
        unsqueeze_919 = torch.ops.aten.unsqueeze.default(unsqueeze_918, -1);  unsqueeze_918 = None
        sub_104 = torch.ops.aten.sub.Tensor(add_266, unsqueeze_917);  add_266 = unsqueeze_917 = None
        mul_226 = torch.ops.aten.mul.Tensor(sub_104, unsqueeze_919);  sub_104 = unsqueeze_919 = None
        unsqueeze_920 = torch.ops.aten.unsqueeze.default(arg518_1, -1);  arg518_1 = None
        unsqueeze_921 = torch.ops.aten.unsqueeze.default(unsqueeze_920, -1);  unsqueeze_920 = None
        mul_227 = torch.ops.aten.mul.Tensor(mul_226, unsqueeze_921);  mul_226 = unsqueeze_921 = None
        unsqueeze_922 = torch.ops.aten.unsqueeze.default(arg519_1, -1);  arg519_1 = None
        unsqueeze_923 = torch.ops.aten.unsqueeze.default(unsqueeze_922, -1);  unsqueeze_922 = None
        add_270 = torch.ops.aten.add.Tensor(mul_227, unsqueeze_923);  mul_227 = unsqueeze_923 = None
        add_271 = torch.ops.aten.add.Tensor(add_268, add_270);  add_268 = add_270 = None
        add_272 = torch.ops.aten.add.Tensor(add_271, add_257);  add_271 = add_257 = None
        convolution_75 = torch.ops.aten.convolution.default(add_272, arg520_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg520_1 = None
        add_273 = torch.ops.aten.add.Tensor(arg522_1, 1e-05);  arg522_1 = None
        rsqrt_105 = torch.ops.aten.rsqrt.default(add_273);  add_273 = None
        unsqueeze_924 = torch.ops.aten.unsqueeze.default(arg521_1, -1);  arg521_1 = None
        unsqueeze_925 = torch.ops.aten.unsqueeze.default(unsqueeze_924, -1);  unsqueeze_924 = None
        unsqueeze_926 = torch.ops.aten.unsqueeze.default(rsqrt_105, -1);  rsqrt_105 = None
        unsqueeze_927 = torch.ops.aten.unsqueeze.default(unsqueeze_926, -1);  unsqueeze_926 = None
        sub_105 = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_925);  convolution_75 = unsqueeze_925 = None
        mul_228 = torch.ops.aten.mul.Tensor(sub_105, unsqueeze_927);  sub_105 = unsqueeze_927 = None
        unsqueeze_928 = torch.ops.aten.unsqueeze.default(arg523_1, -1);  arg523_1 = None
        unsqueeze_929 = torch.ops.aten.unsqueeze.default(unsqueeze_928, -1);  unsqueeze_928 = None
        mul_229 = torch.ops.aten.mul.Tensor(mul_228, unsqueeze_929);  mul_228 = unsqueeze_929 = None
        unsqueeze_930 = torch.ops.aten.unsqueeze.default(arg524_1, -1);  arg524_1 = None
        unsqueeze_931 = torch.ops.aten.unsqueeze.default(unsqueeze_930, -1);  unsqueeze_930 = None
        add_274 = torch.ops.aten.add.Tensor(mul_229, unsqueeze_931);  mul_229 = unsqueeze_931 = None
        relu_37 = torch.ops.aten.relu.default(add_274);  add_274 = None
        convolution_76 = torch.ops.aten.convolution.default(relu_37, arg525_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg525_1 = None
        add_275 = torch.ops.aten.add.Tensor(arg527_1, 1e-05);  arg527_1 = None
        rsqrt_106 = torch.ops.aten.rsqrt.default(add_275);  add_275 = None
        unsqueeze_932 = torch.ops.aten.unsqueeze.default(arg526_1, -1);  arg526_1 = None
        unsqueeze_933 = torch.ops.aten.unsqueeze.default(unsqueeze_932, -1);  unsqueeze_932 = None
        unsqueeze_934 = torch.ops.aten.unsqueeze.default(rsqrt_106, -1);  rsqrt_106 = None
        unsqueeze_935 = torch.ops.aten.unsqueeze.default(unsqueeze_934, -1);  unsqueeze_934 = None
        sub_106 = torch.ops.aten.sub.Tensor(convolution_76, unsqueeze_933);  convolution_76 = unsqueeze_933 = None
        mul_230 = torch.ops.aten.mul.Tensor(sub_106, unsqueeze_935);  sub_106 = unsqueeze_935 = None
        unsqueeze_936 = torch.ops.aten.unsqueeze.default(arg528_1, -1);  arg528_1 = None
        unsqueeze_937 = torch.ops.aten.unsqueeze.default(unsqueeze_936, -1);  unsqueeze_936 = None
        mul_231 = torch.ops.aten.mul.Tensor(mul_230, unsqueeze_937);  mul_230 = unsqueeze_937 = None
        unsqueeze_938 = torch.ops.aten.unsqueeze.default(arg529_1, -1);  arg529_1 = None
        unsqueeze_939 = torch.ops.aten.unsqueeze.default(unsqueeze_938, -1);  unsqueeze_938 = None
        add_276 = torch.ops.aten.add.Tensor(mul_231, unsqueeze_939);  mul_231 = unsqueeze_939 = None
        add_277 = torch.ops.aten.add.Tensor(arg531_1, 1e-05);  arg531_1 = None
        rsqrt_107 = torch.ops.aten.rsqrt.default(add_277);  add_277 = None
        unsqueeze_940 = torch.ops.aten.unsqueeze.default(arg530_1, -1);  arg530_1 = None
        unsqueeze_941 = torch.ops.aten.unsqueeze.default(unsqueeze_940, -1);  unsqueeze_940 = None
        unsqueeze_942 = torch.ops.aten.unsqueeze.default(rsqrt_107, -1);  rsqrt_107 = None
        unsqueeze_943 = torch.ops.aten.unsqueeze.default(unsqueeze_942, -1);  unsqueeze_942 = None
        sub_107 = torch.ops.aten.sub.Tensor(relu_37, unsqueeze_941);  relu_37 = unsqueeze_941 = None
        mul_232 = torch.ops.aten.mul.Tensor(sub_107, unsqueeze_943);  sub_107 = unsqueeze_943 = None
        unsqueeze_944 = torch.ops.aten.unsqueeze.default(arg532_1, -1);  arg532_1 = None
        unsqueeze_945 = torch.ops.aten.unsqueeze.default(unsqueeze_944, -1);  unsqueeze_944 = None
        mul_233 = torch.ops.aten.mul.Tensor(mul_232, unsqueeze_945);  mul_232 = unsqueeze_945 = None
        unsqueeze_946 = torch.ops.aten.unsqueeze.default(arg533_1, -1);  arg533_1 = None
        unsqueeze_947 = torch.ops.aten.unsqueeze.default(unsqueeze_946, -1);  unsqueeze_946 = None
        add_278 = torch.ops.aten.add.Tensor(mul_233, unsqueeze_947);  mul_233 = unsqueeze_947 = None
        add_279 = torch.ops.aten.add.Tensor(add_276, add_278);  add_276 = add_278 = None
        relu_38 = torch.ops.aten.relu.default(add_279);  add_279 = None
        mean_6 = torch.ops.aten.mean.dim(relu_38, [2, 3], True)
        view_36 = torch.ops.aten.view.default(mean_6, [1, 240]);  mean_6 = None
        unsqueeze_948 = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37 = torch.ops.aten.view.default(arg534_1, [60, 240]);  arg534_1 = None
        mul_234 = torch.ops.aten.mul.Tensor(unsqueeze_948, view_37);  unsqueeze_948 = view_37 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_234, [-1]);  mul_234 = None
        add_280 = torch.ops.aten.add.Tensor(sum_13, arg535_1);  sum_13 = arg535_1 = None
        unsqueeze_949 = torch.ops.aten.unsqueeze.default(add_280, 2);  add_280 = None
        unsqueeze_950 = torch.ops.aten.unsqueeze.default(unsqueeze_949, 3);  unsqueeze_949 = None
        relu_39 = torch.ops.aten.relu.default(unsqueeze_950);  unsqueeze_950 = None
        squeeze_12 = torch.ops.aten.squeeze.dim(relu_39, 3);  relu_39 = None
        squeeze_13 = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None
        view_40 = torch.ops.aten.view.default(arg536_1, [240, 60]);  arg536_1 = None
        unsqueeze_957 = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_958 = torch.ops.aten.unsqueeze.default(unsqueeze_957, 3);  unsqueeze_957 = None
        view_41 = torch.ops.aten.view.default(unsqueeze_958, [1, 60]);  unsqueeze_958 = None
        unsqueeze_959 = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        mul_235 = torch.ops.aten.mul.Tensor(unsqueeze_959, view_40);  unsqueeze_959 = view_40 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_235, [-1]);  mul_235 = None
        add_281 = torch.ops.aten.add.Tensor(sum_14, arg537_1);  sum_14 = arg537_1 = None
        unsqueeze_960 = torch.ops.aten.unsqueeze.default(add_281, 2);  add_281 = None
        unsqueeze_961 = torch.ops.aten.unsqueeze.default(unsqueeze_960, 3);  unsqueeze_960 = None
        add_282 = torch.ops.aten.add.Tensor(unsqueeze_961, 3);  unsqueeze_961 = None
        clamp_min_6 = torch.ops.aten.clamp_min.default(add_282, 0);  add_282 = None
        clamp_max_6 = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        div_6 = torch.ops.aten.div.Tensor(clamp_max_6, 6);  clamp_max_6 = None
        mul_236 = torch.ops.aten.mul.Tensor(relu_38, div_6);  relu_38 = div_6 = None
        convolution_77 = torch.ops.aten.convolution.default(mul_236, arg538_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_236 = arg538_1 = None
        add_283 = torch.ops.aten.add.Tensor(arg540_1, 1e-05);  arg540_1 = None
        rsqrt_108 = torch.ops.aten.rsqrt.default(add_283);  add_283 = None
        unsqueeze_962 = torch.ops.aten.unsqueeze.default(arg539_1, -1);  arg539_1 = None
        unsqueeze_963 = torch.ops.aten.unsqueeze.default(unsqueeze_962, -1);  unsqueeze_962 = None
        unsqueeze_964 = torch.ops.aten.unsqueeze.default(rsqrt_108, -1);  rsqrt_108 = None
        unsqueeze_965 = torch.ops.aten.unsqueeze.default(unsqueeze_964, -1);  unsqueeze_964 = None
        sub_108 = torch.ops.aten.sub.Tensor(convolution_77, unsqueeze_963);  convolution_77 = unsqueeze_963 = None
        mul_237 = torch.ops.aten.mul.Tensor(sub_108, unsqueeze_965);  sub_108 = unsqueeze_965 = None
        unsqueeze_966 = torch.ops.aten.unsqueeze.default(arg541_1, -1);  arg541_1 = None
        unsqueeze_967 = torch.ops.aten.unsqueeze.default(unsqueeze_966, -1);  unsqueeze_966 = None
        mul_238 = torch.ops.aten.mul.Tensor(mul_237, unsqueeze_967);  mul_237 = unsqueeze_967 = None
        unsqueeze_968 = torch.ops.aten.unsqueeze.default(arg542_1, -1);  arg542_1 = None
        unsqueeze_969 = torch.ops.aten.unsqueeze.default(unsqueeze_968, -1);  unsqueeze_968 = None
        add_284 = torch.ops.aten.add.Tensor(mul_238, unsqueeze_969);  mul_238 = unsqueeze_969 = None
        convolution_78 = torch.ops.aten.convolution.default(add_284, arg543_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg543_1 = None
        add_285 = torch.ops.aten.add.Tensor(arg545_1, 1e-05);  arg545_1 = None
        rsqrt_109 = torch.ops.aten.rsqrt.default(add_285);  add_285 = None
        unsqueeze_970 = torch.ops.aten.unsqueeze.default(arg544_1, -1);  arg544_1 = None
        unsqueeze_971 = torch.ops.aten.unsqueeze.default(unsqueeze_970, -1);  unsqueeze_970 = None
        unsqueeze_972 = torch.ops.aten.unsqueeze.default(rsqrt_109, -1);  rsqrt_109 = None
        unsqueeze_973 = torch.ops.aten.unsqueeze.default(unsqueeze_972, -1);  unsqueeze_972 = None
        sub_109 = torch.ops.aten.sub.Tensor(convolution_78, unsqueeze_971);  convolution_78 = unsqueeze_971 = None
        mul_239 = torch.ops.aten.mul.Tensor(sub_109, unsqueeze_973);  sub_109 = unsqueeze_973 = None
        unsqueeze_974 = torch.ops.aten.unsqueeze.default(arg546_1, -1);  arg546_1 = None
        unsqueeze_975 = torch.ops.aten.unsqueeze.default(unsqueeze_974, -1);  unsqueeze_974 = None
        mul_240 = torch.ops.aten.mul.Tensor(mul_239, unsqueeze_975);  mul_239 = unsqueeze_975 = None
        unsqueeze_976 = torch.ops.aten.unsqueeze.default(arg547_1, -1);  arg547_1 = None
        unsqueeze_977 = torch.ops.aten.unsqueeze.default(unsqueeze_976, -1);  unsqueeze_976 = None
        add_286 = torch.ops.aten.add.Tensor(mul_240, unsqueeze_977);  mul_240 = unsqueeze_977 = None
        add_287 = torch.ops.aten.add.Tensor(arg549_1, 1e-05);  arg549_1 = None
        rsqrt_110 = torch.ops.aten.rsqrt.default(add_287);  add_287 = None
        unsqueeze_978 = torch.ops.aten.unsqueeze.default(arg548_1, -1);  arg548_1 = None
        unsqueeze_979 = torch.ops.aten.unsqueeze.default(unsqueeze_978, -1);  unsqueeze_978 = None
        unsqueeze_980 = torch.ops.aten.unsqueeze.default(rsqrt_110, -1);  rsqrt_110 = None
        unsqueeze_981 = torch.ops.aten.unsqueeze.default(unsqueeze_980, -1);  unsqueeze_980 = None
        sub_110 = torch.ops.aten.sub.Tensor(add_284, unsqueeze_979);  add_284 = unsqueeze_979 = None
        mul_241 = torch.ops.aten.mul.Tensor(sub_110, unsqueeze_981);  sub_110 = unsqueeze_981 = None
        unsqueeze_982 = torch.ops.aten.unsqueeze.default(arg550_1, -1);  arg550_1 = None
        unsqueeze_983 = torch.ops.aten.unsqueeze.default(unsqueeze_982, -1);  unsqueeze_982 = None
        mul_242 = torch.ops.aten.mul.Tensor(mul_241, unsqueeze_983);  mul_241 = unsqueeze_983 = None
        unsqueeze_984 = torch.ops.aten.unsqueeze.default(arg551_1, -1);  arg551_1 = None
        unsqueeze_985 = torch.ops.aten.unsqueeze.default(unsqueeze_984, -1);  unsqueeze_984 = None
        add_288 = torch.ops.aten.add.Tensor(mul_242, unsqueeze_985);  mul_242 = unsqueeze_985 = None
        add_289 = torch.ops.aten.add.Tensor(add_286, add_288);  add_286 = add_288 = None
        add_290 = torch.ops.aten.add.Tensor(add_289, add_272);  add_289 = add_272 = None
        convolution_79 = torch.ops.aten.convolution.default(add_290, arg552_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_290 = arg552_1 = None
        add_291 = torch.ops.aten.add.Tensor(arg554_1, 1e-05);  arg554_1 = None
        rsqrt_111 = torch.ops.aten.rsqrt.default(add_291);  add_291 = None
        unsqueeze_986 = torch.ops.aten.unsqueeze.default(arg553_1, -1);  arg553_1 = None
        unsqueeze_987 = torch.ops.aten.unsqueeze.default(unsqueeze_986, -1);  unsqueeze_986 = None
        unsqueeze_988 = torch.ops.aten.unsqueeze.default(rsqrt_111, -1);  rsqrt_111 = None
        unsqueeze_989 = torch.ops.aten.unsqueeze.default(unsqueeze_988, -1);  unsqueeze_988 = None
        sub_111 = torch.ops.aten.sub.Tensor(convolution_79, unsqueeze_987);  convolution_79 = unsqueeze_987 = None
        mul_243 = torch.ops.aten.mul.Tensor(sub_111, unsqueeze_989);  sub_111 = unsqueeze_989 = None
        unsqueeze_990 = torch.ops.aten.unsqueeze.default(arg555_1, -1);  arg555_1 = None
        unsqueeze_991 = torch.ops.aten.unsqueeze.default(unsqueeze_990, -1);  unsqueeze_990 = None
        mul_244 = torch.ops.aten.mul.Tensor(mul_243, unsqueeze_991);  mul_243 = unsqueeze_991 = None
        unsqueeze_992 = torch.ops.aten.unsqueeze.default(arg556_1, -1);  arg556_1 = None
        unsqueeze_993 = torch.ops.aten.unsqueeze.default(unsqueeze_992, -1);  unsqueeze_992 = None
        add_292 = torch.ops.aten.add.Tensor(mul_244, unsqueeze_993);  mul_244 = unsqueeze_993 = None
        relu_40 = torch.ops.aten.relu.default(add_292);  add_292 = None
        mean_7 = torch.ops.aten.mean.dim(relu_40, [-1, -2], True);  relu_40 = None
        view_42 = torch.ops.aten.view.default(mean_7, [1, 480]);  mean_7 = None
        unsqueeze_994 = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43 = torch.ops.aten.view.default(arg557_1, [1280, 480]);  arg557_1 = None
        mul_245 = torch.ops.aten.mul.Tensor(unsqueeze_994, view_43);  unsqueeze_994 = view_43 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_245, [-1]);  mul_245 = None
        add_293 = torch.ops.aten.add.Tensor(sum_15, arg558_1);  sum_15 = arg558_1 = None
        unsqueeze_995 = torch.ops.aten.unsqueeze.default(add_293, 2);  add_293 = None
        unsqueeze_996 = torch.ops.aten.unsqueeze.default(unsqueeze_995, 3);  unsqueeze_995 = None
        relu_41 = torch.ops.aten.relu.default(unsqueeze_996);  unsqueeze_996 = None
        squeeze_14 = torch.ops.aten.squeeze.dim(relu_41, 3);  relu_41 = None
        squeeze_15 = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None
        permute = torch.ops.aten.permute.default(arg559_1, [1, 0]);  arg559_1 = None
        unsqueeze_1000 = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_1001 = torch.ops.aten.unsqueeze.default(unsqueeze_1000, 3);  unsqueeze_1000 = None
        view_45 = torch.ops.aten.view.default(unsqueeze_1001, [1, 1280]);  unsqueeze_1001 = None
        addmm = torch.ops.aten.addmm.default(arg560_1, view_45, permute);  arg560_1 = view_45 = permute = None
        return (addmm,)

def load_args(reader):
    buf0 = reader.storage(None, 864, device=device(type='cuda', index=0))
    reader.tensor(buf0, (8, 3, 3, 3), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf1, (1, 3, 224, 224), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf2, (8,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf3, (8,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf4, (8,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf5, (8,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf6, (4, 8, 1, 1), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf7, (4,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf8, (4,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf9, (4,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf10, (4,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 144, device=device(type='cuda', index=0))
    reader.tensor(buf11, (4, 1, 3, 3), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf12, (4,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf13, (4,), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf14, (4,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf15, (4,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf16, (4,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf17, (4,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf18, (4,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf19, (4,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf20, (8, 4, 1, 1), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf21, (8,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf22, (8,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf23, (8,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf24, (8,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf25, (8, 1, 3, 3), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf26, (8,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf27, (8,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf28, (8,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf29, (8,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf30, (8,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf31, (8,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf32, (8,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf33, (8,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf34, (12, 8, 1, 1), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf35, (12,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf36, (12,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf37, (12,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf38, (12,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 432, device=device(type='cuda', index=0))
    reader.tensor(buf39, (12, 1, 3, 3), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf40, (12,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf41, (12,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf42, (12,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf43, (12,), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf44, (12,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf45, (12,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf46, (12,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf47, (12,), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 432, device=device(type='cuda', index=0))
    reader.tensor(buf48, (12, 1, 3, 3), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf49, (12,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf50, (12,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf51, (12,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf52, (12,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf53, (12, 12, 1, 1), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf54, (12,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf55, (12,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf56, (12,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf57, (12,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 432, device=device(type='cuda', index=0))
    reader.tensor(buf58, (12, 1, 3, 3), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf59, (12,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf60, (12,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf61, (12,), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf62, (12,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf63, (12,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf64, (12,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf65, (12,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf66, (12,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf67, (8, 1, 3, 3), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf68, (8,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf69, (8,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf70, (8,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf71, (8,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 384, device=device(type='cuda', index=0))
    reader.tensor(buf72, (12, 8, 1, 1), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf73, (12,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf74, (12,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf75, (12,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf76, (12,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf77, (20, 12, 1, 1), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf78, (20,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf79, (20,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf80, (20,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf81, (20,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 720, device=device(type='cuda', index=0))
    reader.tensor(buf82, (20, 1, 3, 3), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf83, (20,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf84, (20,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf85, (20,), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf86, (20,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf87, (20,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf88, (20,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf89, (20,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf90, (20,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf91, (12, 20, 1, 1), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf92, (12,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf93, (12,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf94, (12,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf95, (12,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 432, device=device(type='cuda', index=0))
    reader.tensor(buf96, (12, 1, 3, 3), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf97, (12,), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf98, (12,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf99, (12,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf100, (12,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf101, (12,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf102, (12,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf103, (12,), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf104, (12,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf105, (20, 12, 1, 1), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf106, (20,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf107, (20,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf108, (20,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf109, (20,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 720, device=device(type='cuda', index=0))
    reader.tensor(buf110, (20, 1, 3, 3), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf111, (20,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf112, (20,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf113, (20,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf114, (20,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf115, (20,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf116, (20,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf117, (20,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf118, (20,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 2000, device=device(type='cuda', index=0))
    reader.tensor(buf119, (20, 1, 5, 5), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf120, (20,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf121, (20,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf122, (20,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf123, (20,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf124, (8, 20, 1, 1), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf125, (8,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf126, (20, 8, 1, 1), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf127, (20,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 1600, device=device(type='cuda', index=0))
    reader.tensor(buf128, (20, 20, 1, 1), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf129, (20,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf130, (20,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf131, (20,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf132, (20,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 720, device=device(type='cuda', index=0))
    reader.tensor(buf133, (20, 1, 3, 3), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf134, (20,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf135, (20,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf136, (20,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf137, (20,), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf138, (20,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf139, (20,), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf140, (20,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf141, (20,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1200, device=device(type='cuda', index=0))
    reader.tensor(buf142, (12, 1, 5, 5), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf143, (12,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf144, (12,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf145, (12,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 48, device=device(type='cuda', index=0))
    reader.tensor(buf146, (12,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf147, (20, 12, 1, 1), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf148, (20,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf149, (20,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf150, (20,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf151, (20,), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf152, (32, 20, 1, 1), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf153, (32,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf154, (32,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf155, (32,), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf156, (32,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 1152, device=device(type='cuda', index=0))
    reader.tensor(buf157, (32, 1, 3, 3), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf158, (32,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf159, (32,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf160, (32,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf161, (32,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf162, (32,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf163, (32,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf164, (32,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf165, (32,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf166, (8, 32, 1, 1), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 32, device=device(type='cuda', index=0))
    reader.tensor(buf167, (8,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf168, (32, 8, 1, 1), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf169, (32,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 2560, device=device(type='cuda', index=0))
    reader.tensor(buf170, (20, 32, 1, 1), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf171, (20,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf172, (20,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf173, (20,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf174, (20,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 720, device=device(type='cuda', index=0))
    reader.tensor(buf175, (20, 1, 3, 3), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf176, (20,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf177, (20,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf178, (20,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf179, (20,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf180, (20,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf181, (20,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf182, (20,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf183, (20,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 4800, device=device(type='cuda', index=0))
    reader.tensor(buf184, (60, 20, 1, 1), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf185, (60,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf186, (60,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf187, (60,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf188, (60,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 2160, device=device(type='cuda', index=0))
    reader.tensor(buf189, (60, 1, 3, 3), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf190, (60,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf191, (60,), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf192, (60,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf193, (60,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf194, (60,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf195, (60,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf196, (60,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf197, (60,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 2160, device=device(type='cuda', index=0))
    reader.tensor(buf198, (60, 1, 3, 3), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf199, (60,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf200, (60,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf201, (60,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf202, (60,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf203, (40, 60, 1, 1), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf204, (40,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf205, (40,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf206, (40,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf207, (40,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 1440, device=device(type='cuda', index=0))
    reader.tensor(buf208, (40, 1, 3, 3), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf209, (40,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf210, (40,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf211, (40,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf212, (40,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf213, (40,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf214, (40,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf215, (40,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf216, (40,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 720, device=device(type='cuda', index=0))
    reader.tensor(buf217, (20, 1, 3, 3), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf218, (20,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf219, (20,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf220, (20,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 80, device=device(type='cuda', index=0))
    reader.tensor(buf221, (20,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 3200, device=device(type='cuda', index=0))
    reader.tensor(buf222, (40, 20, 1, 1), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf223, (40,), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf224, (40,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf225, (40,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf226, (40,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 8320, device=device(type='cuda', index=0))
    reader.tensor(buf227, (52, 40, 1, 1), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf228, (52,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf229, (52,), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf230, (52,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf231, (52,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 1872, device=device(type='cuda', index=0))
    reader.tensor(buf232, (52, 1, 3, 3), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf233, (52,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf234, (52,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf235, (52,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf236, (52,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf237, (52,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf238, (52,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf239, (52,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 208, device=device(type='cuda', index=0))
    reader.tensor(buf240, (52,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 8320, device=device(type='cuda', index=0))
    reader.tensor(buf241, (40, 52, 1, 1), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf242, (40,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf243, (40,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf244, (40,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf245, (40,), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 1440, device=device(type='cuda', index=0))
    reader.tensor(buf246, (40, 1, 3, 3), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf247, (40,), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf248, (40,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf249, (40,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf250, (40,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf251, (40,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf252, (40,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf253, (40,), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf254, (40,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf255, (60, 40, 1, 1), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf256, (60,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf257, (60,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf258, (60,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf259, (60,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 2160, device=device(type='cuda', index=0))
    reader.tensor(buf260, (60, 1, 3, 3), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf261, (60,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf262, (60,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf263, (60,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf264, (60,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf265, (60,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf266, (60,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf267, (60,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf268, (60,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf269, (40, 60, 1, 1), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf270, (40,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf271, (40,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf272, (40,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf273, (40,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 1440, device=device(type='cuda', index=0))
    reader.tensor(buf274, (40, 1, 3, 3), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf275, (40,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf276, (40,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf277, (40,), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf278, (40,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf279, (40,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf280, (40,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf281, (40,), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf282, (40,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf283, (60, 40, 1, 1), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf284, (60,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf285, (60,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf286, (60,), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf287, (60,), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 2160, device=device(type='cuda', index=0))
    reader.tensor(buf288, (60, 1, 3, 3), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf289, (60,), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf290, (60,), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf291, (60,), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf292, (60,), is_leaf=True)  # arg292_1
    buf293 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf293, (60,), is_leaf=True)  # arg293_1
    buf294 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf294, (60,), is_leaf=True)  # arg294_1
    buf295 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf295, (60,), is_leaf=True)  # arg295_1
    buf296 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf296, (60,), is_leaf=True)  # arg296_1
    buf297 = reader.storage(None, 9600, device=device(type='cuda', index=0))
    reader.tensor(buf297, (40, 60, 1, 1), is_leaf=True)  # arg297_1
    buf298 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf298, (40,), is_leaf=True)  # arg298_1
    buf299 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf299, (40,), is_leaf=True)  # arg299_1
    buf300 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf300, (40,), is_leaf=True)  # arg300_1
    buf301 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf301, (40,), is_leaf=True)  # arg301_1
    buf302 = reader.storage(None, 1440, device=device(type='cuda', index=0))
    reader.tensor(buf302, (40, 1, 3, 3), is_leaf=True)  # arg302_1
    buf303 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf303, (40,), is_leaf=True)  # arg303_1
    buf304 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf304, (40,), is_leaf=True)  # arg304_1
    buf305 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf305, (40,), is_leaf=True)  # arg305_1
    buf306 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf306, (40,), is_leaf=True)  # arg306_1
    buf307 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf307, (40,), is_leaf=True)  # arg307_1
    buf308 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf308, (40,), is_leaf=True)  # arg308_1
    buf309 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf309, (40,), is_leaf=True)  # arg309_1
    buf310 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf310, (40,), is_leaf=True)  # arg310_1
    buf311 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf311, (120, 40, 1, 1), is_leaf=True)  # arg311_1
    buf312 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf312, (120,), is_leaf=True)  # arg312_1
    buf313 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf313, (120,), is_leaf=True)  # arg313_1
    buf314 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf314, (120,), is_leaf=True)  # arg314_1
    buf315 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf315, (120,), is_leaf=True)  # arg315_1
    buf316 = reader.storage(None, 4320, device=device(type='cuda', index=0))
    reader.tensor(buf316, (120, 1, 3, 3), is_leaf=True)  # arg316_1
    buf317 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf317, (120,), is_leaf=True)  # arg317_1
    buf318 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf318, (120,), is_leaf=True)  # arg318_1
    buf319 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf319, (120,), is_leaf=True)  # arg319_1
    buf320 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf320, (120,), is_leaf=True)  # arg320_1
    buf321 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf321, (120,), is_leaf=True)  # arg321_1
    buf322 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf322, (120,), is_leaf=True)  # arg322_1
    buf323 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf323, (120,), is_leaf=True)  # arg323_1
    buf324 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf324, (120,), is_leaf=True)  # arg324_1
    buf325 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf325, (32, 120, 1, 1), is_leaf=True)  # arg325_1
    buf326 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf326, (32,), is_leaf=True)  # arg326_1
    buf327 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf327, (120, 32, 1, 1), is_leaf=True)  # arg327_1
    buf328 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf328, (120,), is_leaf=True)  # arg328_1
    buf329 = reader.storage(None, 26880, device=device(type='cuda', index=0))
    reader.tensor(buf329, (56, 120, 1, 1), is_leaf=True)  # arg329_1
    buf330 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf330, (56,), is_leaf=True)  # arg330_1
    buf331 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf331, (56,), is_leaf=True)  # arg331_1
    buf332 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf332, (56,), is_leaf=True)  # arg332_1
    buf333 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf333, (56,), is_leaf=True)  # arg333_1
    buf334 = reader.storage(None, 2016, device=device(type='cuda', index=0))
    reader.tensor(buf334, (56, 1, 3, 3), is_leaf=True)  # arg334_1
    buf335 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf335, (56,), is_leaf=True)  # arg335_1
    buf336 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf336, (56,), is_leaf=True)  # arg336_1
    buf337 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf337, (56,), is_leaf=True)  # arg337_1
    buf338 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf338, (56,), is_leaf=True)  # arg338_1
    buf339 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf339, (56,), is_leaf=True)  # arg339_1
    buf340 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf340, (56,), is_leaf=True)  # arg340_1
    buf341 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf341, (56,), is_leaf=True)  # arg341_1
    buf342 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf342, (56,), is_leaf=True)  # arg342_1
    buf343 = reader.storage(None, 1440, device=device(type='cuda', index=0))
    reader.tensor(buf343, (40, 1, 3, 3), is_leaf=True)  # arg343_1
    buf344 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf344, (40,), is_leaf=True)  # arg344_1
    buf345 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf345, (40,), is_leaf=True)  # arg345_1
    buf346 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf346, (40,), is_leaf=True)  # arg346_1
    buf347 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf347, (40,), is_leaf=True)  # arg347_1
    buf348 = reader.storage(None, 8960, device=device(type='cuda', index=0))
    reader.tensor(buf348, (56, 40, 1, 1), is_leaf=True)  # arg348_1
    buf349 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf349, (56,), is_leaf=True)  # arg349_1
    buf350 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf350, (56,), is_leaf=True)  # arg350_1
    buf351 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf351, (56,), is_leaf=True)  # arg351_1
    buf352 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf352, (56,), is_leaf=True)  # arg352_1
    buf353 = reader.storage(None, 37632, device=device(type='cuda', index=0))
    reader.tensor(buf353, (168, 56, 1, 1), is_leaf=True)  # arg353_1
    buf354 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf354, (168,), is_leaf=True)  # arg354_1
    buf355 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf355, (168,), is_leaf=True)  # arg355_1
    buf356 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf356, (168,), is_leaf=True)  # arg356_1
    buf357 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf357, (168,), is_leaf=True)  # arg357_1
    buf358 = reader.storage(None, 6048, device=device(type='cuda', index=0))
    reader.tensor(buf358, (168, 1, 3, 3), is_leaf=True)  # arg358_1
    buf359 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf359, (168,), is_leaf=True)  # arg359_1
    buf360 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf360, (168,), is_leaf=True)  # arg360_1
    buf361 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf361, (168,), is_leaf=True)  # arg361_1
    buf362 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf362, (168,), is_leaf=True)  # arg362_1
    buf363 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf363, (168,), is_leaf=True)  # arg363_1
    buf364 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf364, (168,), is_leaf=True)  # arg364_1
    buf365 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf365, (168,), is_leaf=True)  # arg365_1
    buf366 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf366, (168,), is_leaf=True)  # arg366_1
    buf367 = reader.storage(None, 29568, device=device(type='cuda', index=0))
    reader.tensor(buf367, (44, 168, 1, 1), is_leaf=True)  # arg367_1
    buf368 = reader.storage(None, 176, device=device(type='cuda', index=0))
    reader.tensor(buf368, (44,), is_leaf=True)  # arg368_1
    buf369 = reader.storage(None, 29568, device=device(type='cuda', index=0))
    reader.tensor(buf369, (168, 44, 1, 1), is_leaf=True)  # arg369_1
    buf370 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf370, (168,), is_leaf=True)  # arg370_1
    buf371 = reader.storage(None, 37632, device=device(type='cuda', index=0))
    reader.tensor(buf371, (56, 168, 1, 1), is_leaf=True)  # arg371_1
    buf372 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf372, (56,), is_leaf=True)  # arg372_1
    buf373 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf373, (56,), is_leaf=True)  # arg373_1
    buf374 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf374, (56,), is_leaf=True)  # arg374_1
    buf375 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf375, (56,), is_leaf=True)  # arg375_1
    buf376 = reader.storage(None, 2016, device=device(type='cuda', index=0))
    reader.tensor(buf376, (56, 1, 3, 3), is_leaf=True)  # arg376_1
    buf377 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf377, (56,), is_leaf=True)  # arg377_1
    buf378 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf378, (56,), is_leaf=True)  # arg378_1
    buf379 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf379, (56,), is_leaf=True)  # arg379_1
    buf380 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf380, (56,), is_leaf=True)  # arg380_1
    buf381 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf381, (56,), is_leaf=True)  # arg381_1
    buf382 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf382, (56,), is_leaf=True)  # arg382_1
    buf383 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf383, (56,), is_leaf=True)  # arg383_1
    buf384 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf384, (56,), is_leaf=True)  # arg384_1
    buf385 = reader.storage(None, 37632, device=device(type='cuda', index=0))
    reader.tensor(buf385, (168, 56, 1, 1), is_leaf=True)  # arg385_1
    buf386 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf386, (168,), is_leaf=True)  # arg386_1
    buf387 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf387, (168,), is_leaf=True)  # arg387_1
    buf388 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf388, (168,), is_leaf=True)  # arg388_1
    buf389 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf389, (168,), is_leaf=True)  # arg389_1
    buf390 = reader.storage(None, 6048, device=device(type='cuda', index=0))
    reader.tensor(buf390, (168, 1, 3, 3), is_leaf=True)  # arg390_1
    buf391 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf391, (168,), is_leaf=True)  # arg391_1
    buf392 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf392, (168,), is_leaf=True)  # arg392_1
    buf393 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf393, (168,), is_leaf=True)  # arg393_1
    buf394 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf394, (168,), is_leaf=True)  # arg394_1
    buf395 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf395, (168,), is_leaf=True)  # arg395_1
    buf396 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf396, (168,), is_leaf=True)  # arg396_1
    buf397 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf397, (168,), is_leaf=True)  # arg397_1
    buf398 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf398, (168,), is_leaf=True)  # arg398_1
    buf399 = reader.storage(None, 16800, device=device(type='cuda', index=0))
    reader.tensor(buf399, (168, 1, 5, 5), is_leaf=True)  # arg399_1
    buf400 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf400, (168,), is_leaf=True)  # arg400_1
    buf401 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf401, (168,), is_leaf=True)  # arg401_1
    buf402 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf402, (168,), is_leaf=True)  # arg402_1
    buf403 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf403, (168,), is_leaf=True)  # arg403_1
    buf404 = reader.storage(None, 29568, device=device(type='cuda', index=0))
    reader.tensor(buf404, (44, 168, 1, 1), is_leaf=True)  # arg404_1
    buf405 = reader.storage(None, 176, device=device(type='cuda', index=0))
    reader.tensor(buf405, (44,), is_leaf=True)  # arg405_1
    buf406 = reader.storage(None, 29568, device=device(type='cuda', index=0))
    reader.tensor(buf406, (168, 44, 1, 1), is_leaf=True)  # arg406_1
    buf407 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf407, (168,), is_leaf=True)  # arg407_1
    buf408 = reader.storage(None, 53760, device=device(type='cuda', index=0))
    reader.tensor(buf408, (80, 168, 1, 1), is_leaf=True)  # arg408_1
    buf409 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf409, (80,), is_leaf=True)  # arg409_1
    buf410 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf410, (80,), is_leaf=True)  # arg410_1
    buf411 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf411, (80,), is_leaf=True)  # arg411_1
    buf412 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf412, (80,), is_leaf=True)  # arg412_1
    buf413 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf413, (80, 1, 3, 3), is_leaf=True)  # arg413_1
    buf414 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf414, (80,), is_leaf=True)  # arg414_1
    buf415 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf415, (80,), is_leaf=True)  # arg415_1
    buf416 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf416, (80,), is_leaf=True)  # arg416_1
    buf417 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf417, (80,), is_leaf=True)  # arg417_1
    buf418 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf418, (80,), is_leaf=True)  # arg418_1
    buf419 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf419, (80,), is_leaf=True)  # arg419_1
    buf420 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf420, (80,), is_leaf=True)  # arg420_1
    buf421 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf421, (80,), is_leaf=True)  # arg421_1
    buf422 = reader.storage(None, 5600, device=device(type='cuda', index=0))
    reader.tensor(buf422, (56, 1, 5, 5), is_leaf=True)  # arg422_1
    buf423 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf423, (56,), is_leaf=True)  # arg423_1
    buf424 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf424, (56,), is_leaf=True)  # arg424_1
    buf425 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf425, (56,), is_leaf=True)  # arg425_1
    buf426 = reader.storage(None, 224, device=device(type='cuda', index=0))
    reader.tensor(buf426, (56,), is_leaf=True)  # arg426_1
    buf427 = reader.storage(None, 17920, device=device(type='cuda', index=0))
    reader.tensor(buf427, (80, 56, 1, 1), is_leaf=True)  # arg427_1
    buf428 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf428, (80,), is_leaf=True)  # arg428_1
    buf429 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf429, (80,), is_leaf=True)  # arg429_1
    buf430 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf430, (80,), is_leaf=True)  # arg430_1
    buf431 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf431, (80,), is_leaf=True)  # arg431_1
    buf432 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf432, (240, 80, 1, 1), is_leaf=True)  # arg432_1
    buf433 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf433, (240,), is_leaf=True)  # arg433_1
    buf434 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf434, (240,), is_leaf=True)  # arg434_1
    buf435 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf435, (240,), is_leaf=True)  # arg435_1
    buf436 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf436, (240,), is_leaf=True)  # arg436_1
    buf437 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf437, (240, 1, 3, 3), is_leaf=True)  # arg437_1
    buf438 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf438, (240,), is_leaf=True)  # arg438_1
    buf439 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf439, (240,), is_leaf=True)  # arg439_1
    buf440 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf440, (240,), is_leaf=True)  # arg440_1
    buf441 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf441, (240,), is_leaf=True)  # arg441_1
    buf442 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf442, (240,), is_leaf=True)  # arg442_1
    buf443 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf443, (240,), is_leaf=True)  # arg443_1
    buf444 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf444, (240,), is_leaf=True)  # arg444_1
    buf445 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf445, (240,), is_leaf=True)  # arg445_1
    buf446 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf446, (80, 240, 1, 1), is_leaf=True)  # arg446_1
    buf447 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf447, (80,), is_leaf=True)  # arg447_1
    buf448 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf448, (80,), is_leaf=True)  # arg448_1
    buf449 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf449, (80,), is_leaf=True)  # arg449_1
    buf450 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf450, (80,), is_leaf=True)  # arg450_1
    buf451 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf451, (80, 1, 3, 3), is_leaf=True)  # arg451_1
    buf452 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf452, (80,), is_leaf=True)  # arg452_1
    buf453 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf453, (80,), is_leaf=True)  # arg453_1
    buf454 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf454, (80,), is_leaf=True)  # arg454_1
    buf455 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf455, (80,), is_leaf=True)  # arg455_1
    buf456 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf456, (80,), is_leaf=True)  # arg456_1
    buf457 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf457, (80,), is_leaf=True)  # arg457_1
    buf458 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf458, (80,), is_leaf=True)  # arg458_1
    buf459 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf459, (80,), is_leaf=True)  # arg459_1
    buf460 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf460, (240, 80, 1, 1), is_leaf=True)  # arg460_1
    buf461 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf461, (240,), is_leaf=True)  # arg461_1
    buf462 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf462, (240,), is_leaf=True)  # arg462_1
    buf463 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf463, (240,), is_leaf=True)  # arg463_1
    buf464 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf464, (240,), is_leaf=True)  # arg464_1
    buf465 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf465, (240, 1, 3, 3), is_leaf=True)  # arg465_1
    buf466 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf466, (240,), is_leaf=True)  # arg466_1
    buf467 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf467, (240,), is_leaf=True)  # arg467_1
    buf468 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf468, (240,), is_leaf=True)  # arg468_1
    buf469 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf469, (240,), is_leaf=True)  # arg469_1
    buf470 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf470, (240,), is_leaf=True)  # arg470_1
    buf471 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf471, (240,), is_leaf=True)  # arg471_1
    buf472 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf472, (240,), is_leaf=True)  # arg472_1
    buf473 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf473, (240,), is_leaf=True)  # arg473_1
    buf474 = reader.storage(None, 57600, device=device(type='cuda', index=0))
    reader.tensor(buf474, (60, 240, 1, 1), is_leaf=True)  # arg474_1
    buf475 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf475, (60,), is_leaf=True)  # arg475_1
    buf476 = reader.storage(None, 57600, device=device(type='cuda', index=0))
    reader.tensor(buf476, (240, 60, 1, 1), is_leaf=True)  # arg476_1
    buf477 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf477, (240,), is_leaf=True)  # arg477_1
    buf478 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf478, (80, 240, 1, 1), is_leaf=True)  # arg478_1
    buf479 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf479, (80,), is_leaf=True)  # arg479_1
    buf480 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf480, (80,), is_leaf=True)  # arg480_1
    buf481 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf481, (80,), is_leaf=True)  # arg481_1
    buf482 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf482, (80,), is_leaf=True)  # arg482_1
    buf483 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf483, (80, 1, 3, 3), is_leaf=True)  # arg483_1
    buf484 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf484, (80,), is_leaf=True)  # arg484_1
    buf485 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf485, (80,), is_leaf=True)  # arg485_1
    buf486 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf486, (80,), is_leaf=True)  # arg486_1
    buf487 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf487, (80,), is_leaf=True)  # arg487_1
    buf488 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf488, (80,), is_leaf=True)  # arg488_1
    buf489 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf489, (80,), is_leaf=True)  # arg489_1
    buf490 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf490, (80,), is_leaf=True)  # arg490_1
    buf491 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf491, (80,), is_leaf=True)  # arg491_1
    buf492 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf492, (240, 80, 1, 1), is_leaf=True)  # arg492_1
    buf493 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf493, (240,), is_leaf=True)  # arg493_1
    buf494 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf494, (240,), is_leaf=True)  # arg494_1
    buf495 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf495, (240,), is_leaf=True)  # arg495_1
    buf496 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf496, (240,), is_leaf=True)  # arg496_1
    buf497 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf497, (240, 1, 3, 3), is_leaf=True)  # arg497_1
    buf498 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf498, (240,), is_leaf=True)  # arg498_1
    buf499 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf499, (240,), is_leaf=True)  # arg499_1
    buf500 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf500, (240,), is_leaf=True)  # arg500_1
    buf501 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf501, (240,), is_leaf=True)  # arg501_1
    buf502 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf502, (240,), is_leaf=True)  # arg502_1
    buf503 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf503, (240,), is_leaf=True)  # arg503_1
    buf504 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf504, (240,), is_leaf=True)  # arg504_1
    buf505 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf505, (240,), is_leaf=True)  # arg505_1
    buf506 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf506, (80, 240, 1, 1), is_leaf=True)  # arg506_1
    buf507 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf507, (80,), is_leaf=True)  # arg507_1
    buf508 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf508, (80,), is_leaf=True)  # arg508_1
    buf509 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf509, (80,), is_leaf=True)  # arg509_1
    buf510 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf510, (80,), is_leaf=True)  # arg510_1
    buf511 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf511, (80, 1, 3, 3), is_leaf=True)  # arg511_1
    buf512 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf512, (80,), is_leaf=True)  # arg512_1
    buf513 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf513, (80,), is_leaf=True)  # arg513_1
    buf514 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf514, (80,), is_leaf=True)  # arg514_1
    buf515 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf515, (80,), is_leaf=True)  # arg515_1
    buf516 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf516, (80,), is_leaf=True)  # arg516_1
    buf517 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf517, (80,), is_leaf=True)  # arg517_1
    buf518 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf518, (80,), is_leaf=True)  # arg518_1
    buf519 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf519, (80,), is_leaf=True)  # arg519_1
    buf520 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf520, (240, 80, 1, 1), is_leaf=True)  # arg520_1
    buf521 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf521, (240,), is_leaf=True)  # arg521_1
    buf522 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf522, (240,), is_leaf=True)  # arg522_1
    buf523 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf523, (240,), is_leaf=True)  # arg523_1
    buf524 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf524, (240,), is_leaf=True)  # arg524_1
    buf525 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf525, (240, 1, 3, 3), is_leaf=True)  # arg525_1
    buf526 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf526, (240,), is_leaf=True)  # arg526_1
    buf527 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf527, (240,), is_leaf=True)  # arg527_1
    buf528 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf528, (240,), is_leaf=True)  # arg528_1
    buf529 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf529, (240,), is_leaf=True)  # arg529_1
    buf530 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf530, (240,), is_leaf=True)  # arg530_1
    buf531 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf531, (240,), is_leaf=True)  # arg531_1
    buf532 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf532, (240,), is_leaf=True)  # arg532_1
    buf533 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf533, (240,), is_leaf=True)  # arg533_1
    buf534 = reader.storage(None, 57600, device=device(type='cuda', index=0))
    reader.tensor(buf534, (60, 240, 1, 1), is_leaf=True)  # arg534_1
    buf535 = reader.storage(None, 240, device=device(type='cuda', index=0))
    reader.tensor(buf535, (60,), is_leaf=True)  # arg535_1
    buf536 = reader.storage(None, 57600, device=device(type='cuda', index=0))
    reader.tensor(buf536, (240, 60, 1, 1), is_leaf=True)  # arg536_1
    buf537 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf537, (240,), is_leaf=True)  # arg537_1
    buf538 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf538, (80, 240, 1, 1), is_leaf=True)  # arg538_1
    buf539 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf539, (80,), is_leaf=True)  # arg539_1
    buf540 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf540, (80,), is_leaf=True)  # arg540_1
    buf541 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf541, (80,), is_leaf=True)  # arg541_1
    buf542 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf542, (80,), is_leaf=True)  # arg542_1
    buf543 = reader.storage(None, 2880, device=device(type='cuda', index=0))
    reader.tensor(buf543, (80, 1, 3, 3), is_leaf=True)  # arg543_1
    buf544 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf544, (80,), is_leaf=True)  # arg544_1
    buf545 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf545, (80,), is_leaf=True)  # arg545_1
    buf546 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf546, (80,), is_leaf=True)  # arg546_1
    buf547 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf547, (80,), is_leaf=True)  # arg547_1
    buf548 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf548, (80,), is_leaf=True)  # arg548_1
    buf549 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf549, (80,), is_leaf=True)  # arg549_1
    buf550 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf550, (80,), is_leaf=True)  # arg550_1
    buf551 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf551, (80,), is_leaf=True)  # arg551_1
    buf552 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf552, (480, 80, 1, 1), is_leaf=True)  # arg552_1
    buf553 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf553, (480,), is_leaf=True)  # arg553_1
    buf554 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf554, (480,), is_leaf=True)  # arg554_1
    buf555 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf555, (480,), is_leaf=True)  # arg555_1
    buf556 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf556, (480,), is_leaf=True)  # arg556_1
    buf557 = reader.storage(None, 2457600, device=device(type='cuda', index=0))
    reader.tensor(buf557, (1280, 480, 1, 1), is_leaf=True)  # arg557_1
    buf558 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf558, (1280,), is_leaf=True)  # arg558_1
    buf559 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf559, (1000, 1280), is_leaf=True)  # arg559_1
    buf560 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf560, (1000,), is_leaf=True)  # arg560_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
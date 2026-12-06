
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/variants/timm11-V/B'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1):
        convolution = torch.ops.aten.convolution.default(arg0_1, arg1_1, arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1);  arg0_1 = arg1_1 = arg2_1 = None
        view = torch.ops.aten.view.default(convolution, [1, 192, 196]);  convolution = None
        permute = torch.ops.aten.permute.default(view, [0, 2, 1]);  view = None
        add = torch.ops.aten.add.Tensor(permute, arg3_1);  permute = arg3_1 = None
        clone = torch.ops.aten.clone.default(add, memory_format = torch.contiguous_format)
        var_mean = torch.ops.aten.var_mean.correction(clone, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_1 = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg5_1);  mul = arg5_1 = None
        add_2 = torch.ops.aten.add.Tensor(mul_1, arg6_1);  mul_1 = arg6_1 = None
        view_1 = torch.ops.aten.view.default(add_2, [196, 192]);  add_2 = None
        permute_1 = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        addmm = torch.ops.aten.addmm.default(arg8_1, view_1, permute_1);  arg8_1 = view_1 = permute_1 = None
        view_2 = torch.ops.aten.view.default(addmm, [1, 196, 576]);  addmm = None
        view_3 = torch.ops.aten.view.default(view_2, [1, 196, 3, 4, 48]);  view_2 = None
        permute_2 = torch.ops.aten.permute.default(view_3, [2, 0, 3, 1, 4]);  view_3 = None
        select = torch.ops.aten.select.int(permute_2, 0, 0)
        mul_2 = torch.ops.aten.mul.Tensor(select, 0.14433756729740643);  select = None
        select_1 = torch.ops.aten.select.int(permute_2, 0, 1)
        select_2 = torch.ops.aten.select.int(permute_2, 0, 2);  permute_2 = None
        permute_3 = torch.ops.aten.permute.default(select_1, [0, 1, 3, 2]);  select_1 = None
        expand = torch.ops.aten.expand.default(mul_2, [1, 4, 196, 48]);  mul_2 = None
        view_4 = torch.ops.aten.view.default(expand, [4, 196, 48]);  expand = None
        expand_1 = torch.ops.aten.expand.default(permute_3, [1, 4, 48, 196]);  permute_3 = None
        view_5 = torch.ops.aten.view.default(expand_1, [4, 48, 196]);  expand_1 = None
        bmm = torch.ops.aten.bmm.default(view_4, view_5);  view_4 = view_5 = None
        view_6 = torch.ops.aten.view.default(bmm, [1, 4, 196, 196]);  bmm = None
        permute_4 = torch.ops.aten.permute.default(view_6, [0, 2, 3, 1]);  view_6 = None
        view_7 = torch.ops.aten.view.default(permute_4, [38416, 4]);  permute_4 = None
        permute_5 = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        mm = torch.ops.aten.mm.default(view_7, permute_5);  view_7 = permute_5 = None
        add_3 = torch.ops.aten.add.Tensor(mm, arg10_1);  mm = arg10_1 = None
        view_8 = torch.ops.aten.view.default(add_3, [1, 196, 196, 4]);  add_3 = None
        permute_6 = torch.ops.aten.permute.default(view_8, [0, 3, 1, 2]);  view_8 = None
        clone_1 = torch.ops.aten.clone.default(permute_6, memory_format = torch.contiguous_format);  permute_6 = None
        amax = torch.ops.aten.amax.default(clone_1, [-1], True)
        sub_1 = torch.ops.aten.sub.Tensor(clone_1, amax);  clone_1 = amax = None
        exp = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        permute_7 = torch.ops.aten.permute.default(div, [0, 2, 3, 1]);  div = None
        view_9 = torch.ops.aten.view.default(permute_7, [38416, 4]);  permute_7 = None
        permute_8 = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        mm_1 = torch.ops.aten.mm.default(view_9, permute_8);  view_9 = permute_8 = None
        add_4 = torch.ops.aten.add.Tensor(mm_1, arg12_1);  mm_1 = arg12_1 = None
        view_10 = torch.ops.aten.view.default(add_4, [1, 196, 196, 4]);  add_4 = None
        permute_9 = torch.ops.aten.permute.default(view_10, [0, 3, 1, 2]);  view_10 = None
        expand_2 = torch.ops.aten.expand.default(permute_9, [1, 4, 196, 196]);  permute_9 = None
        view_11 = torch.ops.aten.view.default(expand_2, [4, 196, 196]);  expand_2 = None
        expand_3 = torch.ops.aten.expand.default(select_2, [1, 4, 196, 48]);  select_2 = None
        view_12 = torch.ops.aten.view.default(expand_3, [4, 196, 48]);  expand_3 = None
        bmm_1 = torch.ops.aten.bmm.default(view_11, view_12);  view_11 = view_12 = None
        view_13 = torch.ops.aten.view.default(bmm_1, [1, 4, 196, 48]);  bmm_1 = None
        permute_10 = torch.ops.aten.permute.default(view_13, [0, 2, 1, 3]);  view_13 = None
        clone_2 = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format);  permute_10 = None
        view_14 = torch.ops.aten.view.default(clone_2, [1, 196, 192]);  clone_2 = None
        view_15 = torch.ops.aten.view.default(view_14, [196, 192]);  view_14 = None
        permute_11 = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg14_1, view_15, permute_11);  arg14_1 = view_15 = permute_11 = None
        view_16 = torch.ops.aten.view.default(addmm_1, [1, 196, 192]);  addmm_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(arg4_1, view_16);  arg4_1 = view_16 = None
        add_5 = torch.ops.aten.add.Tensor(add, mul_3);  add = mul_3 = None
        clone_3 = torch.ops.aten.clone.default(add_5, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_3, [2], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_6 = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        sub_2 = torch.ops.aten.sub.Tensor(clone_3, getitem_3);  clone_3 = getitem_3 = None
        mul_4 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_1);  sub_2 = rsqrt_1 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, arg16_1);  mul_4 = arg16_1 = None
        add_7 = torch.ops.aten.add.Tensor(mul_5, arg17_1);  mul_5 = arg17_1 = None
        view_17 = torch.ops.aten.view.default(add_7, [196, 192]);  add_7 = None
        permute_12 = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg19_1, view_17, permute_12);  arg19_1 = view_17 = permute_12 = None
        view_18 = torch.ops.aten.view.default(addmm_2, [1, 196, 768]);  addmm_2 = None
        mul_6 = torch.ops.aten.mul.Tensor(view_18, 0.5)
        mul_7 = torch.ops.aten.mul.Tensor(view_18, 0.7071067811865476);  view_18 = None
        erf = torch.ops.aten.erf.default(mul_7);  mul_7 = None
        add_8 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_6, add_8);  mul_6 = add_8 = None
        view_19 = torch.ops.aten.view.default(mul_8, [196, 768]);  mul_8 = None
        permute_13 = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg21_1, view_19, permute_13);  arg21_1 = view_19 = permute_13 = None
        view_20 = torch.ops.aten.view.default(addmm_3, [1, 196, 192]);  addmm_3 = None
        mul_9 = torch.ops.aten.mul.Tensor(arg15_1, view_20);  arg15_1 = view_20 = None
        add_9 = torch.ops.aten.add.Tensor(add_5, mul_9);  add_5 = mul_9 = None
        clone_4 = torch.ops.aten.clone.default(add_9, memory_format = torch.contiguous_format)
        var_mean_2 = torch.ops.aten.var_mean.correction(clone_4, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_10 = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        sub_3 = torch.ops.aten.sub.Tensor(clone_4, getitem_5);  clone_4 = getitem_5 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_2);  sub_3 = rsqrt_2 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, arg23_1);  mul_10 = arg23_1 = None
        add_11 = torch.ops.aten.add.Tensor(mul_11, arg24_1);  mul_11 = arg24_1 = None
        view_21 = torch.ops.aten.view.default(add_11, [196, 192]);  add_11 = None
        permute_14 = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg26_1, view_21, permute_14);  arg26_1 = view_21 = permute_14 = None
        view_22 = torch.ops.aten.view.default(addmm_4, [1, 196, 576]);  addmm_4 = None
        view_23 = torch.ops.aten.view.default(view_22, [1, 196, 3, 4, 48]);  view_22 = None
        permute_15 = torch.ops.aten.permute.default(view_23, [2, 0, 3, 1, 4]);  view_23 = None
        select_3 = torch.ops.aten.select.int(permute_15, 0, 0)
        mul_12 = torch.ops.aten.mul.Tensor(select_3, 0.14433756729740643);  select_3 = None
        select_4 = torch.ops.aten.select.int(permute_15, 0, 1)
        select_5 = torch.ops.aten.select.int(permute_15, 0, 2);  permute_15 = None
        permute_16 = torch.ops.aten.permute.default(select_4, [0, 1, 3, 2]);  select_4 = None
        expand_4 = torch.ops.aten.expand.default(mul_12, [1, 4, 196, 48]);  mul_12 = None
        view_24 = torch.ops.aten.view.default(expand_4, [4, 196, 48]);  expand_4 = None
        expand_5 = torch.ops.aten.expand.default(permute_16, [1, 4, 48, 196]);  permute_16 = None
        view_25 = torch.ops.aten.view.default(expand_5, [4, 48, 196]);  expand_5 = None
        bmm_2 = torch.ops.aten.bmm.default(view_24, view_25);  view_24 = view_25 = None
        view_26 = torch.ops.aten.view.default(bmm_2, [1, 4, 196, 196]);  bmm_2 = None
        permute_17 = torch.ops.aten.permute.default(view_26, [0, 2, 3, 1]);  view_26 = None
        view_27 = torch.ops.aten.view.default(permute_17, [38416, 4]);  permute_17 = None
        permute_18 = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        mm_2 = torch.ops.aten.mm.default(view_27, permute_18);  view_27 = permute_18 = None
        add_12 = torch.ops.aten.add.Tensor(mm_2, arg28_1);  mm_2 = arg28_1 = None
        view_28 = torch.ops.aten.view.default(add_12, [1, 196, 196, 4]);  add_12 = None
        permute_19 = torch.ops.aten.permute.default(view_28, [0, 3, 1, 2]);  view_28 = None
        clone_5 = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None
        amax_1 = torch.ops.aten.amax.default(clone_5, [-1], True)
        sub_4 = torch.ops.aten.sub.Tensor(clone_5, amax_1);  clone_5 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_4);  sub_4 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_1 = torch.ops.aten.div.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
        permute_20 = torch.ops.aten.permute.default(div_1, [0, 2, 3, 1]);  div_1 = None
        view_29 = torch.ops.aten.view.default(permute_20, [38416, 4]);  permute_20 = None
        permute_21 = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        mm_3 = torch.ops.aten.mm.default(view_29, permute_21);  view_29 = permute_21 = None
        add_13 = torch.ops.aten.add.Tensor(mm_3, arg30_1);  mm_3 = arg30_1 = None
        view_30 = torch.ops.aten.view.default(add_13, [1, 196, 196, 4]);  add_13 = None
        permute_22 = torch.ops.aten.permute.default(view_30, [0, 3, 1, 2]);  view_30 = None
        expand_6 = torch.ops.aten.expand.default(permute_22, [1, 4, 196, 196]);  permute_22 = None
        view_31 = torch.ops.aten.view.default(expand_6, [4, 196, 196]);  expand_6 = None
        expand_7 = torch.ops.aten.expand.default(select_5, [1, 4, 196, 48]);  select_5 = None
        view_32 = torch.ops.aten.view.default(expand_7, [4, 196, 48]);  expand_7 = None
        bmm_3 = torch.ops.aten.bmm.default(view_31, view_32);  view_31 = view_32 = None
        view_33 = torch.ops.aten.view.default(bmm_3, [1, 4, 196, 48]);  bmm_3 = None
        permute_23 = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3]);  view_33 = None
        clone_6 = torch.ops.aten.clone.default(permute_23, memory_format = torch.contiguous_format);  permute_23 = None
        view_34 = torch.ops.aten.view.default(clone_6, [1, 196, 192]);  clone_6 = None
        view_35 = torch.ops.aten.view.default(view_34, [196, 192]);  view_34 = None
        permute_24 = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg32_1, view_35, permute_24);  arg32_1 = view_35 = permute_24 = None
        view_36 = torch.ops.aten.view.default(addmm_5, [1, 196, 192]);  addmm_5 = None
        mul_13 = torch.ops.aten.mul.Tensor(arg22_1, view_36);  arg22_1 = view_36 = None
        add_14 = torch.ops.aten.add.Tensor(add_9, mul_13);  add_9 = mul_13 = None
        clone_7 = torch.ops.aten.clone.default(add_14, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_7, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_15 = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        sub_5 = torch.ops.aten.sub.Tensor(clone_7, getitem_7);  clone_7 = getitem_7 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg34_1);  mul_14 = arg34_1 = None
        add_16 = torch.ops.aten.add.Tensor(mul_15, arg35_1);  mul_15 = arg35_1 = None
        view_37 = torch.ops.aten.view.default(add_16, [196, 192]);  add_16 = None
        permute_25 = torch.ops.aten.permute.default(arg36_1, [1, 0]);  arg36_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg37_1, view_37, permute_25);  arg37_1 = view_37 = permute_25 = None
        view_38 = torch.ops.aten.view.default(addmm_6, [1, 196, 768]);  addmm_6 = None
        mul_16 = torch.ops.aten.mul.Tensor(view_38, 0.5)
        mul_17 = torch.ops.aten.mul.Tensor(view_38, 0.7071067811865476);  view_38 = None
        erf_1 = torch.ops.aten.erf.default(mul_17);  mul_17 = None
        add_17 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_16, add_17);  mul_16 = add_17 = None
        view_39 = torch.ops.aten.view.default(mul_18, [196, 768]);  mul_18 = None
        permute_26 = torch.ops.aten.permute.default(arg38_1, [1, 0]);  arg38_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg39_1, view_39, permute_26);  arg39_1 = view_39 = permute_26 = None
        view_40 = torch.ops.aten.view.default(addmm_7, [1, 196, 192]);  addmm_7 = None
        mul_19 = torch.ops.aten.mul.Tensor(arg33_1, view_40);  arg33_1 = view_40 = None
        add_18 = torch.ops.aten.add.Tensor(add_14, mul_19);  add_14 = mul_19 = None
        clone_8 = torch.ops.aten.clone.default(add_18, memory_format = torch.contiguous_format)
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_8, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_19 = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        sub_6 = torch.ops.aten.sub.Tensor(clone_8, getitem_9);  clone_8 = getitem_9 = None
        mul_20 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_20, arg41_1);  mul_20 = arg41_1 = None
        add_20 = torch.ops.aten.add.Tensor(mul_21, arg42_1);  mul_21 = arg42_1 = None
        view_41 = torch.ops.aten.view.default(add_20, [196, 192]);  add_20 = None
        permute_27 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg44_1, view_41, permute_27);  arg44_1 = view_41 = permute_27 = None
        view_42 = torch.ops.aten.view.default(addmm_8, [1, 196, 576]);  addmm_8 = None
        view_43 = torch.ops.aten.view.default(view_42, [1, 196, 3, 4, 48]);  view_42 = None
        permute_28 = torch.ops.aten.permute.default(view_43, [2, 0, 3, 1, 4]);  view_43 = None
        select_6 = torch.ops.aten.select.int(permute_28, 0, 0)
        mul_22 = torch.ops.aten.mul.Tensor(select_6, 0.14433756729740643);  select_6 = None
        select_7 = torch.ops.aten.select.int(permute_28, 0, 1)
        select_8 = torch.ops.aten.select.int(permute_28, 0, 2);  permute_28 = None
        permute_29 = torch.ops.aten.permute.default(select_7, [0, 1, 3, 2]);  select_7 = None
        expand_8 = torch.ops.aten.expand.default(mul_22, [1, 4, 196, 48]);  mul_22 = None
        view_44 = torch.ops.aten.view.default(expand_8, [4, 196, 48]);  expand_8 = None
        expand_9 = torch.ops.aten.expand.default(permute_29, [1, 4, 48, 196]);  permute_29 = None
        view_45 = torch.ops.aten.view.default(expand_9, [4, 48, 196]);  expand_9 = None
        bmm_4 = torch.ops.aten.bmm.default(view_44, view_45);  view_44 = view_45 = None
        view_46 = torch.ops.aten.view.default(bmm_4, [1, 4, 196, 196]);  bmm_4 = None
        permute_30 = torch.ops.aten.permute.default(view_46, [0, 2, 3, 1]);  view_46 = None
        view_47 = torch.ops.aten.view.default(permute_30, [38416, 4]);  permute_30 = None
        permute_31 = torch.ops.aten.permute.default(arg45_1, [1, 0]);  arg45_1 = None
        mm_4 = torch.ops.aten.mm.default(view_47, permute_31);  view_47 = permute_31 = None
        add_21 = torch.ops.aten.add.Tensor(mm_4, arg46_1);  mm_4 = arg46_1 = None
        view_48 = torch.ops.aten.view.default(add_21, [1, 196, 196, 4]);  add_21 = None
        permute_32 = torch.ops.aten.permute.default(view_48, [0, 3, 1, 2]);  view_48 = None
        clone_9 = torch.ops.aten.clone.default(permute_32, memory_format = torch.contiguous_format);  permute_32 = None
        amax_2 = torch.ops.aten.amax.default(clone_9, [-1], True)
        sub_7 = torch.ops.aten.sub.Tensor(clone_9, amax_2);  clone_9 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_7);  sub_7 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_2, [-1], True)
        div_2 = torch.ops.aten.div.Tensor(exp_2, sum_3);  exp_2 = sum_3 = None
        permute_33 = torch.ops.aten.permute.default(div_2, [0, 2, 3, 1]);  div_2 = None
        view_49 = torch.ops.aten.view.default(permute_33, [38416, 4]);  permute_33 = None
        permute_34 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        mm_5 = torch.ops.aten.mm.default(view_49, permute_34);  view_49 = permute_34 = None
        add_22 = torch.ops.aten.add.Tensor(mm_5, arg48_1);  mm_5 = arg48_1 = None
        view_50 = torch.ops.aten.view.default(add_22, [1, 196, 196, 4]);  add_22 = None
        permute_35 = torch.ops.aten.permute.default(view_50, [0, 3, 1, 2]);  view_50 = None
        expand_10 = torch.ops.aten.expand.default(permute_35, [1, 4, 196, 196]);  permute_35 = None
        view_51 = torch.ops.aten.view.default(expand_10, [4, 196, 196]);  expand_10 = None
        expand_11 = torch.ops.aten.expand.default(select_8, [1, 4, 196, 48]);  select_8 = None
        view_52 = torch.ops.aten.view.default(expand_11, [4, 196, 48]);  expand_11 = None
        bmm_5 = torch.ops.aten.bmm.default(view_51, view_52);  view_51 = view_52 = None
        view_53 = torch.ops.aten.view.default(bmm_5, [1, 4, 196, 48]);  bmm_5 = None
        permute_36 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        clone_10 = torch.ops.aten.clone.default(permute_36, memory_format = torch.contiguous_format);  permute_36 = None
        view_54 = torch.ops.aten.view.default(clone_10, [1, 196, 192]);  clone_10 = None
        view_55 = torch.ops.aten.view.default(view_54, [196, 192]);  view_54 = None
        permute_37 = torch.ops.aten.permute.default(arg49_1, [1, 0]);  arg49_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg50_1, view_55, permute_37);  arg50_1 = view_55 = permute_37 = None
        view_56 = torch.ops.aten.view.default(addmm_9, [1, 196, 192]);  addmm_9 = None
        mul_23 = torch.ops.aten.mul.Tensor(arg40_1, view_56);  arg40_1 = view_56 = None
        add_23 = torch.ops.aten.add.Tensor(add_18, mul_23);  add_18 = mul_23 = None
        clone_11 = torch.ops.aten.clone.default(add_23, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_24 = torch.ops.aten.add.Tensor(getitem_10, 1e-06);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        sub_8 = torch.ops.aten.sub.Tensor(clone_11, getitem_11);  clone_11 = getitem_11 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg52_1);  mul_24 = arg52_1 = None
        add_25 = torch.ops.aten.add.Tensor(mul_25, arg53_1);  mul_25 = arg53_1 = None
        view_57 = torch.ops.aten.view.default(add_25, [196, 192]);  add_25 = None
        permute_38 = torch.ops.aten.permute.default(arg54_1, [1, 0]);  arg54_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg55_1, view_57, permute_38);  arg55_1 = view_57 = permute_38 = None
        view_58 = torch.ops.aten.view.default(addmm_10, [1, 196, 768]);  addmm_10 = None
        mul_26 = torch.ops.aten.mul.Tensor(view_58, 0.5)
        mul_27 = torch.ops.aten.mul.Tensor(view_58, 0.7071067811865476);  view_58 = None
        erf_2 = torch.ops.aten.erf.default(mul_27);  mul_27 = None
        add_26 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_26, add_26);  mul_26 = add_26 = None
        view_59 = torch.ops.aten.view.default(mul_28, [196, 768]);  mul_28 = None
        permute_39 = torch.ops.aten.permute.default(arg56_1, [1, 0]);  arg56_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg57_1, view_59, permute_39);  arg57_1 = view_59 = permute_39 = None
        view_60 = torch.ops.aten.view.default(addmm_11, [1, 196, 192]);  addmm_11 = None
        mul_29 = torch.ops.aten.mul.Tensor(arg51_1, view_60);  arg51_1 = view_60 = None
        add_27 = torch.ops.aten.add.Tensor(add_23, mul_29);  add_23 = mul_29 = None
        clone_12 = torch.ops.aten.clone.default(add_27, memory_format = torch.contiguous_format)
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_9 = torch.ops.aten.sub.Tensor(clone_12, getitem_13);  clone_12 = getitem_13 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_6);  sub_9 = rsqrt_6 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg59_1);  mul_30 = arg59_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_31, arg60_1);  mul_31 = arg60_1 = None
        view_61 = torch.ops.aten.view.default(add_29, [196, 192]);  add_29 = None
        permute_40 = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg62_1, view_61, permute_40);  arg62_1 = view_61 = permute_40 = None
        view_62 = torch.ops.aten.view.default(addmm_12, [1, 196, 576]);  addmm_12 = None
        view_63 = torch.ops.aten.view.default(view_62, [1, 196, 3, 4, 48]);  view_62 = None
        permute_41 = torch.ops.aten.permute.default(view_63, [2, 0, 3, 1, 4]);  view_63 = None
        select_9 = torch.ops.aten.select.int(permute_41, 0, 0)
        mul_32 = torch.ops.aten.mul.Tensor(select_9, 0.14433756729740643);  select_9 = None
        select_10 = torch.ops.aten.select.int(permute_41, 0, 1)
        select_11 = torch.ops.aten.select.int(permute_41, 0, 2);  permute_41 = None
        permute_42 = torch.ops.aten.permute.default(select_10, [0, 1, 3, 2]);  select_10 = None
        expand_12 = torch.ops.aten.expand.default(mul_32, [1, 4, 196, 48]);  mul_32 = None
        view_64 = torch.ops.aten.view.default(expand_12, [4, 196, 48]);  expand_12 = None
        expand_13 = torch.ops.aten.expand.default(permute_42, [1, 4, 48, 196]);  permute_42 = None
        view_65 = torch.ops.aten.view.default(expand_13, [4, 48, 196]);  expand_13 = None
        bmm_6 = torch.ops.aten.bmm.default(view_64, view_65);  view_64 = view_65 = None
        view_66 = torch.ops.aten.view.default(bmm_6, [1, 4, 196, 196]);  bmm_6 = None
        permute_43 = torch.ops.aten.permute.default(view_66, [0, 2, 3, 1]);  view_66 = None
        view_67 = torch.ops.aten.view.default(permute_43, [38416, 4]);  permute_43 = None
        permute_44 = torch.ops.aten.permute.default(arg63_1, [1, 0]);  arg63_1 = None
        mm_6 = torch.ops.aten.mm.default(view_67, permute_44);  view_67 = permute_44 = None
        add_30 = torch.ops.aten.add.Tensor(mm_6, arg64_1);  mm_6 = arg64_1 = None
        view_68 = torch.ops.aten.view.default(add_30, [1, 196, 196, 4]);  add_30 = None
        permute_45 = torch.ops.aten.permute.default(view_68, [0, 3, 1, 2]);  view_68 = None
        clone_13 = torch.ops.aten.clone.default(permute_45, memory_format = torch.contiguous_format);  permute_45 = None
        amax_3 = torch.ops.aten.amax.default(clone_13, [-1], True)
        sub_10 = torch.ops.aten.sub.Tensor(clone_13, amax_3);  clone_13 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_10);  sub_10 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_3 = torch.ops.aten.div.Tensor(exp_3, sum_4);  exp_3 = sum_4 = None
        permute_46 = torch.ops.aten.permute.default(div_3, [0, 2, 3, 1]);  div_3 = None
        view_69 = torch.ops.aten.view.default(permute_46, [38416, 4]);  permute_46 = None
        permute_47 = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        mm_7 = torch.ops.aten.mm.default(view_69, permute_47);  view_69 = permute_47 = None
        add_31 = torch.ops.aten.add.Tensor(mm_7, arg66_1);  mm_7 = arg66_1 = None
        view_70 = torch.ops.aten.view.default(add_31, [1, 196, 196, 4]);  add_31 = None
        permute_48 = torch.ops.aten.permute.default(view_70, [0, 3, 1, 2]);  view_70 = None
        expand_14 = torch.ops.aten.expand.default(permute_48, [1, 4, 196, 196]);  permute_48 = None
        view_71 = torch.ops.aten.view.default(expand_14, [4, 196, 196]);  expand_14 = None
        expand_15 = torch.ops.aten.expand.default(select_11, [1, 4, 196, 48]);  select_11 = None
        view_72 = torch.ops.aten.view.default(expand_15, [4, 196, 48]);  expand_15 = None
        bmm_7 = torch.ops.aten.bmm.default(view_71, view_72);  view_71 = view_72 = None
        view_73 = torch.ops.aten.view.default(bmm_7, [1, 4, 196, 48]);  bmm_7 = None
        permute_49 = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3]);  view_73 = None
        clone_14 = torch.ops.aten.clone.default(permute_49, memory_format = torch.contiguous_format);  permute_49 = None
        view_74 = torch.ops.aten.view.default(clone_14, [1, 196, 192]);  clone_14 = None
        view_75 = torch.ops.aten.view.default(view_74, [196, 192]);  view_74 = None
        permute_50 = torch.ops.aten.permute.default(arg67_1, [1, 0]);  arg67_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg68_1, view_75, permute_50);  arg68_1 = view_75 = permute_50 = None
        view_76 = torch.ops.aten.view.default(addmm_13, [1, 196, 192]);  addmm_13 = None
        mul_33 = torch.ops.aten.mul.Tensor(arg58_1, view_76);  arg58_1 = view_76 = None
        add_32 = torch.ops.aten.add.Tensor(add_27, mul_33);  add_27 = mul_33 = None
        clone_15 = torch.ops.aten.clone.default(add_32, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_33 = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        sub_11 = torch.ops.aten.sub.Tensor(clone_15, getitem_15);  clone_15 = getitem_15 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_7);  sub_11 = rsqrt_7 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, arg70_1);  mul_34 = arg70_1 = None
        add_34 = torch.ops.aten.add.Tensor(mul_35, arg71_1);  mul_35 = arg71_1 = None
        view_77 = torch.ops.aten.view.default(add_34, [196, 192]);  add_34 = None
        permute_51 = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg73_1, view_77, permute_51);  arg73_1 = view_77 = permute_51 = None
        view_78 = torch.ops.aten.view.default(addmm_14, [1, 196, 768]);  addmm_14 = None
        mul_36 = torch.ops.aten.mul.Tensor(view_78, 0.5)
        mul_37 = torch.ops.aten.mul.Tensor(view_78, 0.7071067811865476);  view_78 = None
        erf_3 = torch.ops.aten.erf.default(mul_37);  mul_37 = None
        add_35 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_36, add_35);  mul_36 = add_35 = None
        view_79 = torch.ops.aten.view.default(mul_38, [196, 768]);  mul_38 = None
        permute_52 = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg75_1, view_79, permute_52);  arg75_1 = view_79 = permute_52 = None
        view_80 = torch.ops.aten.view.default(addmm_15, [1, 196, 192]);  addmm_15 = None
        mul_39 = torch.ops.aten.mul.Tensor(arg69_1, view_80);  arg69_1 = view_80 = None
        add_36 = torch.ops.aten.add.Tensor(add_32, mul_39);  add_32 = mul_39 = None
        clone_16 = torch.ops.aten.clone.default(add_36, memory_format = torch.contiguous_format)
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_37 = torch.ops.aten.add.Tensor(getitem_16, 1e-06);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        sub_12 = torch.ops.aten.sub.Tensor(clone_16, getitem_17);  clone_16 = getitem_17 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_8);  sub_12 = rsqrt_8 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg77_1);  mul_40 = arg77_1 = None
        add_38 = torch.ops.aten.add.Tensor(mul_41, arg78_1);  mul_41 = arg78_1 = None
        view_81 = torch.ops.aten.view.default(add_38, [196, 192]);  add_38 = None
        permute_53 = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg80_1, view_81, permute_53);  arg80_1 = view_81 = permute_53 = None
        view_82 = torch.ops.aten.view.default(addmm_16, [1, 196, 576]);  addmm_16 = None
        view_83 = torch.ops.aten.view.default(view_82, [1, 196, 3, 4, 48]);  view_82 = None
        permute_54 = torch.ops.aten.permute.default(view_83, [2, 0, 3, 1, 4]);  view_83 = None
        select_12 = torch.ops.aten.select.int(permute_54, 0, 0)
        mul_42 = torch.ops.aten.mul.Tensor(select_12, 0.14433756729740643);  select_12 = None
        select_13 = torch.ops.aten.select.int(permute_54, 0, 1)
        select_14 = torch.ops.aten.select.int(permute_54, 0, 2);  permute_54 = None
        permute_55 = torch.ops.aten.permute.default(select_13, [0, 1, 3, 2]);  select_13 = None
        expand_16 = torch.ops.aten.expand.default(mul_42, [1, 4, 196, 48]);  mul_42 = None
        view_84 = torch.ops.aten.view.default(expand_16, [4, 196, 48]);  expand_16 = None
        expand_17 = torch.ops.aten.expand.default(permute_55, [1, 4, 48, 196]);  permute_55 = None
        view_85 = torch.ops.aten.view.default(expand_17, [4, 48, 196]);  expand_17 = None
        bmm_8 = torch.ops.aten.bmm.default(view_84, view_85);  view_84 = view_85 = None
        view_86 = torch.ops.aten.view.default(bmm_8, [1, 4, 196, 196]);  bmm_8 = None
        permute_56 = torch.ops.aten.permute.default(view_86, [0, 2, 3, 1]);  view_86 = None
        view_87 = torch.ops.aten.view.default(permute_56, [38416, 4]);  permute_56 = None
        permute_57 = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        mm_8 = torch.ops.aten.mm.default(view_87, permute_57);  view_87 = permute_57 = None
        add_39 = torch.ops.aten.add.Tensor(mm_8, arg82_1);  mm_8 = arg82_1 = None
        view_88 = torch.ops.aten.view.default(add_39, [1, 196, 196, 4]);  add_39 = None
        permute_58 = torch.ops.aten.permute.default(view_88, [0, 3, 1, 2]);  view_88 = None
        clone_17 = torch.ops.aten.clone.default(permute_58, memory_format = torch.contiguous_format);  permute_58 = None
        amax_4 = torch.ops.aten.amax.default(clone_17, [-1], True)
        sub_13 = torch.ops.aten.sub.Tensor(clone_17, amax_4);  clone_17 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_13);  sub_13 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_4, [-1], True)
        div_4 = torch.ops.aten.div.Tensor(exp_4, sum_5);  exp_4 = sum_5 = None
        permute_59 = torch.ops.aten.permute.default(div_4, [0, 2, 3, 1]);  div_4 = None
        view_89 = torch.ops.aten.view.default(permute_59, [38416, 4]);  permute_59 = None
        permute_60 = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        mm_9 = torch.ops.aten.mm.default(view_89, permute_60);  view_89 = permute_60 = None
        add_40 = torch.ops.aten.add.Tensor(mm_9, arg84_1);  mm_9 = arg84_1 = None
        view_90 = torch.ops.aten.view.default(add_40, [1, 196, 196, 4]);  add_40 = None
        permute_61 = torch.ops.aten.permute.default(view_90, [0, 3, 1, 2]);  view_90 = None
        expand_18 = torch.ops.aten.expand.default(permute_61, [1, 4, 196, 196]);  permute_61 = None
        view_91 = torch.ops.aten.view.default(expand_18, [4, 196, 196]);  expand_18 = None
        expand_19 = torch.ops.aten.expand.default(select_14, [1, 4, 196, 48]);  select_14 = None
        view_92 = torch.ops.aten.view.default(expand_19, [4, 196, 48]);  expand_19 = None
        bmm_9 = torch.ops.aten.bmm.default(view_91, view_92);  view_91 = view_92 = None
        view_93 = torch.ops.aten.view.default(bmm_9, [1, 4, 196, 48]);  bmm_9 = None
        permute_62 = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None
        clone_18 = torch.ops.aten.clone.default(permute_62, memory_format = torch.contiguous_format);  permute_62 = None
        view_94 = torch.ops.aten.view.default(clone_18, [1, 196, 192]);  clone_18 = None
        view_95 = torch.ops.aten.view.default(view_94, [196, 192]);  view_94 = None
        permute_63 = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg86_1, view_95, permute_63);  arg86_1 = view_95 = permute_63 = None
        view_96 = torch.ops.aten.view.default(addmm_17, [1, 196, 192]);  addmm_17 = None
        mul_43 = torch.ops.aten.mul.Tensor(arg76_1, view_96);  arg76_1 = view_96 = None
        add_41 = torch.ops.aten.add.Tensor(add_36, mul_43);  add_36 = mul_43 = None
        clone_19 = torch.ops.aten.clone.default(add_41, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_19, [2], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_18, 1e-06);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_14 = torch.ops.aten.sub.Tensor(clone_19, getitem_19);  clone_19 = getitem_19 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_9);  sub_14 = rsqrt_9 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg88_1);  mul_44 = arg88_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_45, arg89_1);  mul_45 = arg89_1 = None
        view_97 = torch.ops.aten.view.default(add_43, [196, 192]);  add_43 = None
        permute_64 = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg91_1, view_97, permute_64);  arg91_1 = view_97 = permute_64 = None
        view_98 = torch.ops.aten.view.default(addmm_18, [1, 196, 768]);  addmm_18 = None
        mul_46 = torch.ops.aten.mul.Tensor(view_98, 0.5)
        mul_47 = torch.ops.aten.mul.Tensor(view_98, 0.7071067811865476);  view_98 = None
        erf_4 = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_44 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_46, add_44);  mul_46 = add_44 = None
        view_99 = torch.ops.aten.view.default(mul_48, [196, 768]);  mul_48 = None
        permute_65 = torch.ops.aten.permute.default(arg92_1, [1, 0]);  arg92_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg93_1, view_99, permute_65);  arg93_1 = view_99 = permute_65 = None
        view_100 = torch.ops.aten.view.default(addmm_19, [1, 196, 192]);  addmm_19 = None
        mul_49 = torch.ops.aten.mul.Tensor(arg87_1, view_100);  arg87_1 = view_100 = None
        add_45 = torch.ops.aten.add.Tensor(add_41, mul_49);  add_41 = mul_49 = None
        clone_20 = torch.ops.aten.clone.default(add_45, memory_format = torch.contiguous_format)
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_20, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_20, 1e-06);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_15 = torch.ops.aten.sub.Tensor(clone_20, getitem_21);  clone_20 = getitem_21 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_10);  sub_15 = rsqrt_10 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, arg95_1);  mul_50 = arg95_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_51, arg96_1);  mul_51 = arg96_1 = None
        view_101 = torch.ops.aten.view.default(add_47, [196, 192]);  add_47 = None
        permute_66 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg98_1, view_101, permute_66);  arg98_1 = view_101 = permute_66 = None
        view_102 = torch.ops.aten.view.default(addmm_20, [1, 196, 576]);  addmm_20 = None
        view_103 = torch.ops.aten.view.default(view_102, [1, 196, 3, 4, 48]);  view_102 = None
        permute_67 = torch.ops.aten.permute.default(view_103, [2, 0, 3, 1, 4]);  view_103 = None
        select_15 = torch.ops.aten.select.int(permute_67, 0, 0)
        mul_52 = torch.ops.aten.mul.Tensor(select_15, 0.14433756729740643);  select_15 = None
        select_16 = torch.ops.aten.select.int(permute_67, 0, 1)
        select_17 = torch.ops.aten.select.int(permute_67, 0, 2);  permute_67 = None
        permute_68 = torch.ops.aten.permute.default(select_16, [0, 1, 3, 2]);  select_16 = None
        expand_20 = torch.ops.aten.expand.default(mul_52, [1, 4, 196, 48]);  mul_52 = None
        view_104 = torch.ops.aten.view.default(expand_20, [4, 196, 48]);  expand_20 = None
        expand_21 = torch.ops.aten.expand.default(permute_68, [1, 4, 48, 196]);  permute_68 = None
        view_105 = torch.ops.aten.view.default(expand_21, [4, 48, 196]);  expand_21 = None
        bmm_10 = torch.ops.aten.bmm.default(view_104, view_105);  view_104 = view_105 = None
        view_106 = torch.ops.aten.view.default(bmm_10, [1, 4, 196, 196]);  bmm_10 = None
        permute_69 = torch.ops.aten.permute.default(view_106, [0, 2, 3, 1]);  view_106 = None
        view_107 = torch.ops.aten.view.default(permute_69, [38416, 4]);  permute_69 = None
        permute_70 = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        mm_10 = torch.ops.aten.mm.default(view_107, permute_70);  view_107 = permute_70 = None
        add_48 = torch.ops.aten.add.Tensor(mm_10, arg100_1);  mm_10 = arg100_1 = None
        view_108 = torch.ops.aten.view.default(add_48, [1, 196, 196, 4]);  add_48 = None
        permute_71 = torch.ops.aten.permute.default(view_108, [0, 3, 1, 2]);  view_108 = None
        clone_21 = torch.ops.aten.clone.default(permute_71, memory_format = torch.contiguous_format);  permute_71 = None
        amax_5 = torch.ops.aten.amax.default(clone_21, [-1], True)
        sub_16 = torch.ops.aten.sub.Tensor(clone_21, amax_5);  clone_21 = amax_5 = None
        exp_5 = torch.ops.aten.exp.default(sub_16);  sub_16 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_5, [-1], True)
        div_5 = torch.ops.aten.div.Tensor(exp_5, sum_6);  exp_5 = sum_6 = None
        permute_72 = torch.ops.aten.permute.default(div_5, [0, 2, 3, 1]);  div_5 = None
        view_109 = torch.ops.aten.view.default(permute_72, [38416, 4]);  permute_72 = None
        permute_73 = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        mm_11 = torch.ops.aten.mm.default(view_109, permute_73);  view_109 = permute_73 = None
        add_49 = torch.ops.aten.add.Tensor(mm_11, arg102_1);  mm_11 = arg102_1 = None
        view_110 = torch.ops.aten.view.default(add_49, [1, 196, 196, 4]);  add_49 = None
        permute_74 = torch.ops.aten.permute.default(view_110, [0, 3, 1, 2]);  view_110 = None
        expand_22 = torch.ops.aten.expand.default(permute_74, [1, 4, 196, 196]);  permute_74 = None
        view_111 = torch.ops.aten.view.default(expand_22, [4, 196, 196]);  expand_22 = None
        expand_23 = torch.ops.aten.expand.default(select_17, [1, 4, 196, 48]);  select_17 = None
        view_112 = torch.ops.aten.view.default(expand_23, [4, 196, 48]);  expand_23 = None
        bmm_11 = torch.ops.aten.bmm.default(view_111, view_112);  view_111 = view_112 = None
        view_113 = torch.ops.aten.view.default(bmm_11, [1, 4, 196, 48]);  bmm_11 = None
        permute_75 = torch.ops.aten.permute.default(view_113, [0, 2, 1, 3]);  view_113 = None
        clone_22 = torch.ops.aten.clone.default(permute_75, memory_format = torch.contiguous_format);  permute_75 = None
        view_114 = torch.ops.aten.view.default(clone_22, [1, 196, 192]);  clone_22 = None
        view_115 = torch.ops.aten.view.default(view_114, [196, 192]);  view_114 = None
        permute_76 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg104_1, view_115, permute_76);  arg104_1 = view_115 = permute_76 = None
        view_116 = torch.ops.aten.view.default(addmm_21, [1, 196, 192]);  addmm_21 = None
        mul_53 = torch.ops.aten.mul.Tensor(arg94_1, view_116);  arg94_1 = view_116 = None
        add_50 = torch.ops.aten.add.Tensor(add_45, mul_53);  add_45 = mul_53 = None
        clone_23 = torch.ops.aten.clone.default(add_50, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_23, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_51 = torch.ops.aten.add.Tensor(getitem_22, 1e-06);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        sub_17 = torch.ops.aten.sub.Tensor(clone_23, getitem_23);  clone_23 = getitem_23 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_11);  sub_17 = rsqrt_11 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, arg106_1);  mul_54 = arg106_1 = None
        add_52 = torch.ops.aten.add.Tensor(mul_55, arg107_1);  mul_55 = arg107_1 = None
        view_117 = torch.ops.aten.view.default(add_52, [196, 192]);  add_52 = None
        permute_77 = torch.ops.aten.permute.default(arg108_1, [1, 0]);  arg108_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg109_1, view_117, permute_77);  arg109_1 = view_117 = permute_77 = None
        view_118 = torch.ops.aten.view.default(addmm_22, [1, 196, 768]);  addmm_22 = None
        mul_56 = torch.ops.aten.mul.Tensor(view_118, 0.5)
        mul_57 = torch.ops.aten.mul.Tensor(view_118, 0.7071067811865476);  view_118 = None
        erf_5 = torch.ops.aten.erf.default(mul_57);  mul_57 = None
        add_53 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_58 = torch.ops.aten.mul.Tensor(mul_56, add_53);  mul_56 = add_53 = None
        view_119 = torch.ops.aten.view.default(mul_58, [196, 768]);  mul_58 = None
        permute_78 = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg111_1, view_119, permute_78);  arg111_1 = view_119 = permute_78 = None
        view_120 = torch.ops.aten.view.default(addmm_23, [1, 196, 192]);  addmm_23 = None
        mul_59 = torch.ops.aten.mul.Tensor(arg105_1, view_120);  arg105_1 = view_120 = None
        add_54 = torch.ops.aten.add.Tensor(add_50, mul_59);  add_50 = mul_59 = None
        clone_24 = torch.ops.aten.clone.default(add_54, memory_format = torch.contiguous_format)
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_24, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_55 = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        sub_18 = torch.ops.aten.sub.Tensor(clone_24, getitem_25);  clone_24 = getitem_25 = None
        mul_60 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_12);  sub_18 = rsqrt_12 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, arg113_1);  mul_60 = arg113_1 = None
        add_56 = torch.ops.aten.add.Tensor(mul_61, arg114_1);  mul_61 = arg114_1 = None
        view_121 = torch.ops.aten.view.default(add_56, [196, 192]);  add_56 = None
        permute_79 = torch.ops.aten.permute.default(arg115_1, [1, 0]);  arg115_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg116_1, view_121, permute_79);  arg116_1 = view_121 = permute_79 = None
        view_122 = torch.ops.aten.view.default(addmm_24, [1, 196, 576]);  addmm_24 = None
        view_123 = torch.ops.aten.view.default(view_122, [1, 196, 3, 4, 48]);  view_122 = None
        permute_80 = torch.ops.aten.permute.default(view_123, [2, 0, 3, 1, 4]);  view_123 = None
        select_18 = torch.ops.aten.select.int(permute_80, 0, 0)
        mul_62 = torch.ops.aten.mul.Tensor(select_18, 0.14433756729740643);  select_18 = None
        select_19 = torch.ops.aten.select.int(permute_80, 0, 1)
        select_20 = torch.ops.aten.select.int(permute_80, 0, 2);  permute_80 = None
        permute_81 = torch.ops.aten.permute.default(select_19, [0, 1, 3, 2]);  select_19 = None
        expand_24 = torch.ops.aten.expand.default(mul_62, [1, 4, 196, 48]);  mul_62 = None
        view_124 = torch.ops.aten.view.default(expand_24, [4, 196, 48]);  expand_24 = None
        expand_25 = torch.ops.aten.expand.default(permute_81, [1, 4, 48, 196]);  permute_81 = None
        view_125 = torch.ops.aten.view.default(expand_25, [4, 48, 196]);  expand_25 = None
        bmm_12 = torch.ops.aten.bmm.default(view_124, view_125);  view_124 = view_125 = None
        view_126 = torch.ops.aten.view.default(bmm_12, [1, 4, 196, 196]);  bmm_12 = None
        permute_82 = torch.ops.aten.permute.default(view_126, [0, 2, 3, 1]);  view_126 = None
        view_127 = torch.ops.aten.view.default(permute_82, [38416, 4]);  permute_82 = None
        permute_83 = torch.ops.aten.permute.default(arg117_1, [1, 0]);  arg117_1 = None
        mm_12 = torch.ops.aten.mm.default(view_127, permute_83);  view_127 = permute_83 = None
        add_57 = torch.ops.aten.add.Tensor(mm_12, arg118_1);  mm_12 = arg118_1 = None
        view_128 = torch.ops.aten.view.default(add_57, [1, 196, 196, 4]);  add_57 = None
        permute_84 = torch.ops.aten.permute.default(view_128, [0, 3, 1, 2]);  view_128 = None
        clone_25 = torch.ops.aten.clone.default(permute_84, memory_format = torch.contiguous_format);  permute_84 = None
        amax_6 = torch.ops.aten.amax.default(clone_25, [-1], True)
        sub_19 = torch.ops.aten.sub.Tensor(clone_25, amax_6);  clone_25 = amax_6 = None
        exp_6 = torch.ops.aten.exp.default(sub_19);  sub_19 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_6, [-1], True)
        div_6 = torch.ops.aten.div.Tensor(exp_6, sum_7);  exp_6 = sum_7 = None
        permute_85 = torch.ops.aten.permute.default(div_6, [0, 2, 3, 1]);  div_6 = None
        view_129 = torch.ops.aten.view.default(permute_85, [38416, 4]);  permute_85 = None
        permute_86 = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        mm_13 = torch.ops.aten.mm.default(view_129, permute_86);  view_129 = permute_86 = None
        add_58 = torch.ops.aten.add.Tensor(mm_13, arg120_1);  mm_13 = arg120_1 = None
        view_130 = torch.ops.aten.view.default(add_58, [1, 196, 196, 4]);  add_58 = None
        permute_87 = torch.ops.aten.permute.default(view_130, [0, 3, 1, 2]);  view_130 = None
        expand_26 = torch.ops.aten.expand.default(permute_87, [1, 4, 196, 196]);  permute_87 = None
        view_131 = torch.ops.aten.view.default(expand_26, [4, 196, 196]);  expand_26 = None
        expand_27 = torch.ops.aten.expand.default(select_20, [1, 4, 196, 48]);  select_20 = None
        view_132 = torch.ops.aten.view.default(expand_27, [4, 196, 48]);  expand_27 = None
        bmm_13 = torch.ops.aten.bmm.default(view_131, view_132);  view_131 = view_132 = None
        view_133 = torch.ops.aten.view.default(bmm_13, [1, 4, 196, 48]);  bmm_13 = None
        permute_88 = torch.ops.aten.permute.default(view_133, [0, 2, 1, 3]);  view_133 = None
        clone_26 = torch.ops.aten.clone.default(permute_88, memory_format = torch.contiguous_format);  permute_88 = None
        view_134 = torch.ops.aten.view.default(clone_26, [1, 196, 192]);  clone_26 = None
        view_135 = torch.ops.aten.view.default(view_134, [196, 192]);  view_134 = None
        permute_89 = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg122_1, view_135, permute_89);  arg122_1 = view_135 = permute_89 = None
        view_136 = torch.ops.aten.view.default(addmm_25, [1, 196, 192]);  addmm_25 = None
        mul_63 = torch.ops.aten.mul.Tensor(arg112_1, view_136);  arg112_1 = view_136 = None
        add_59 = torch.ops.aten.add.Tensor(add_54, mul_63);  add_54 = mul_63 = None
        clone_27 = torch.ops.aten.clone.default(add_59, memory_format = torch.contiguous_format)
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_27, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_20 = torch.ops.aten.sub.Tensor(clone_27, getitem_27);  clone_27 = getitem_27 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_13);  sub_20 = rsqrt_13 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg124_1);  mul_64 = arg124_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_65, arg125_1);  mul_65 = arg125_1 = None
        view_137 = torch.ops.aten.view.default(add_61, [196, 192]);  add_61 = None
        permute_90 = torch.ops.aten.permute.default(arg126_1, [1, 0]);  arg126_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg127_1, view_137, permute_90);  arg127_1 = view_137 = permute_90 = None
        view_138 = torch.ops.aten.view.default(addmm_26, [1, 196, 768]);  addmm_26 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_138, 0.5)
        mul_67 = torch.ops.aten.mul.Tensor(view_138, 0.7071067811865476);  view_138 = None
        erf_6 = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_62 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_66, add_62);  mul_66 = add_62 = None
        view_139 = torch.ops.aten.view.default(mul_68, [196, 768]);  mul_68 = None
        permute_91 = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg129_1, view_139, permute_91);  arg129_1 = view_139 = permute_91 = None
        view_140 = torch.ops.aten.view.default(addmm_27, [1, 196, 192]);  addmm_27 = None
        mul_69 = torch.ops.aten.mul.Tensor(arg123_1, view_140);  arg123_1 = view_140 = None
        add_63 = torch.ops.aten.add.Tensor(add_59, mul_69);  add_59 = mul_69 = None
        clone_28 = torch.ops.aten.clone.default(add_63, memory_format = torch.contiguous_format)
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_28, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_28, 1e-06);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_21 = torch.ops.aten.sub.Tensor(clone_28, getitem_29);  clone_28 = getitem_29 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_14);  sub_21 = rsqrt_14 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg131_1);  mul_70 = arg131_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_71, arg132_1);  mul_71 = arg132_1 = None
        view_141 = torch.ops.aten.view.default(add_65, [196, 192]);  add_65 = None
        permute_92 = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg134_1, view_141, permute_92);  arg134_1 = view_141 = permute_92 = None
        view_142 = torch.ops.aten.view.default(addmm_28, [1, 196, 576]);  addmm_28 = None
        view_143 = torch.ops.aten.view.default(view_142, [1, 196, 3, 4, 48]);  view_142 = None
        permute_93 = torch.ops.aten.permute.default(view_143, [2, 0, 3, 1, 4]);  view_143 = None
        select_21 = torch.ops.aten.select.int(permute_93, 0, 0)
        mul_72 = torch.ops.aten.mul.Tensor(select_21, 0.14433756729740643);  select_21 = None
        select_22 = torch.ops.aten.select.int(permute_93, 0, 1)
        select_23 = torch.ops.aten.select.int(permute_93, 0, 2);  permute_93 = None
        permute_94 = torch.ops.aten.permute.default(select_22, [0, 1, 3, 2]);  select_22 = None
        expand_28 = torch.ops.aten.expand.default(mul_72, [1, 4, 196, 48]);  mul_72 = None
        view_144 = torch.ops.aten.view.default(expand_28, [4, 196, 48]);  expand_28 = None
        expand_29 = torch.ops.aten.expand.default(permute_94, [1, 4, 48, 196]);  permute_94 = None
        view_145 = torch.ops.aten.view.default(expand_29, [4, 48, 196]);  expand_29 = None
        bmm_14 = torch.ops.aten.bmm.default(view_144, view_145);  view_144 = view_145 = None
        view_146 = torch.ops.aten.view.default(bmm_14, [1, 4, 196, 196]);  bmm_14 = None
        permute_95 = torch.ops.aten.permute.default(view_146, [0, 2, 3, 1]);  view_146 = None
        view_147 = torch.ops.aten.view.default(permute_95, [38416, 4]);  permute_95 = None
        permute_96 = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        mm_14 = torch.ops.aten.mm.default(view_147, permute_96);  view_147 = permute_96 = None
        add_66 = torch.ops.aten.add.Tensor(mm_14, arg136_1);  mm_14 = arg136_1 = None
        view_148 = torch.ops.aten.view.default(add_66, [1, 196, 196, 4]);  add_66 = None
        permute_97 = torch.ops.aten.permute.default(view_148, [0, 3, 1, 2]);  view_148 = None
        clone_29 = torch.ops.aten.clone.default(permute_97, memory_format = torch.contiguous_format);  permute_97 = None
        amax_7 = torch.ops.aten.amax.default(clone_29, [-1], True)
        sub_22 = torch.ops.aten.sub.Tensor(clone_29, amax_7);  clone_29 = amax_7 = None
        exp_7 = torch.ops.aten.exp.default(sub_22);  sub_22 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(exp_7, [-1], True)
        div_7 = torch.ops.aten.div.Tensor(exp_7, sum_8);  exp_7 = sum_8 = None
        permute_98 = torch.ops.aten.permute.default(div_7, [0, 2, 3, 1]);  div_7 = None
        view_149 = torch.ops.aten.view.default(permute_98, [38416, 4]);  permute_98 = None
        permute_99 = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        mm_15 = torch.ops.aten.mm.default(view_149, permute_99);  view_149 = permute_99 = None
        add_67 = torch.ops.aten.add.Tensor(mm_15, arg138_1);  mm_15 = arg138_1 = None
        view_150 = torch.ops.aten.view.default(add_67, [1, 196, 196, 4]);  add_67 = None
        permute_100 = torch.ops.aten.permute.default(view_150, [0, 3, 1, 2]);  view_150 = None
        expand_30 = torch.ops.aten.expand.default(permute_100, [1, 4, 196, 196]);  permute_100 = None
        view_151 = torch.ops.aten.view.default(expand_30, [4, 196, 196]);  expand_30 = None
        expand_31 = torch.ops.aten.expand.default(select_23, [1, 4, 196, 48]);  select_23 = None
        view_152 = torch.ops.aten.view.default(expand_31, [4, 196, 48]);  expand_31 = None
        bmm_15 = torch.ops.aten.bmm.default(view_151, view_152);  view_151 = view_152 = None
        view_153 = torch.ops.aten.view.default(bmm_15, [1, 4, 196, 48]);  bmm_15 = None
        permute_101 = torch.ops.aten.permute.default(view_153, [0, 2, 1, 3]);  view_153 = None
        clone_30 = torch.ops.aten.clone.default(permute_101, memory_format = torch.contiguous_format);  permute_101 = None
        view_154 = torch.ops.aten.view.default(clone_30, [1, 196, 192]);  clone_30 = None
        view_155 = torch.ops.aten.view.default(view_154, [196, 192]);  view_154 = None
        permute_102 = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg140_1, view_155, permute_102);  arg140_1 = view_155 = permute_102 = None
        view_156 = torch.ops.aten.view.default(addmm_29, [1, 196, 192]);  addmm_29 = None
        mul_73 = torch.ops.aten.mul.Tensor(arg130_1, view_156);  arg130_1 = view_156 = None
        add_68 = torch.ops.aten.add.Tensor(add_63, mul_73);  add_63 = mul_73 = None
        clone_31 = torch.ops.aten.clone.default(add_68, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_31, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_69 = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        sub_23 = torch.ops.aten.sub.Tensor(clone_31, getitem_31);  clone_31 = getitem_31 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_15);  sub_23 = rsqrt_15 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, arg142_1);  mul_74 = arg142_1 = None
        add_70 = torch.ops.aten.add.Tensor(mul_75, arg143_1);  mul_75 = arg143_1 = None
        view_157 = torch.ops.aten.view.default(add_70, [196, 192]);  add_70 = None
        permute_103 = torch.ops.aten.permute.default(arg144_1, [1, 0]);  arg144_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg145_1, view_157, permute_103);  arg145_1 = view_157 = permute_103 = None
        view_158 = torch.ops.aten.view.default(addmm_30, [1, 196, 768]);  addmm_30 = None
        mul_76 = torch.ops.aten.mul.Tensor(view_158, 0.5)
        mul_77 = torch.ops.aten.mul.Tensor(view_158, 0.7071067811865476);  view_158 = None
        erf_7 = torch.ops.aten.erf.default(mul_77);  mul_77 = None
        add_71 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_76, add_71);  mul_76 = add_71 = None
        view_159 = torch.ops.aten.view.default(mul_78, [196, 768]);  mul_78 = None
        permute_104 = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg147_1, view_159, permute_104);  arg147_1 = view_159 = permute_104 = None
        view_160 = torch.ops.aten.view.default(addmm_31, [1, 196, 192]);  addmm_31 = None
        mul_79 = torch.ops.aten.mul.Tensor(arg141_1, view_160);  arg141_1 = view_160 = None
        add_72 = torch.ops.aten.add.Tensor(add_68, mul_79);  add_68 = mul_79 = None
        clone_32 = torch.ops.aten.clone.default(add_72, memory_format = torch.contiguous_format)
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_32, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_73 = torch.ops.aten.add.Tensor(getitem_32, 1e-06);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        sub_24 = torch.ops.aten.sub.Tensor(clone_32, getitem_33);  clone_32 = getitem_33 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_16);  sub_24 = rsqrt_16 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, arg149_1);  mul_80 = arg149_1 = None
        add_74 = torch.ops.aten.add.Tensor(mul_81, arg150_1);  mul_81 = arg150_1 = None
        view_161 = torch.ops.aten.view.default(add_74, [196, 192]);  add_74 = None
        permute_105 = torch.ops.aten.permute.default(arg151_1, [1, 0]);  arg151_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg152_1, view_161, permute_105);  arg152_1 = view_161 = permute_105 = None
        view_162 = torch.ops.aten.view.default(addmm_32, [1, 196, 576]);  addmm_32 = None
        view_163 = torch.ops.aten.view.default(view_162, [1, 196, 3, 4, 48]);  view_162 = None
        permute_106 = torch.ops.aten.permute.default(view_163, [2, 0, 3, 1, 4]);  view_163 = None
        select_24 = torch.ops.aten.select.int(permute_106, 0, 0)
        mul_82 = torch.ops.aten.mul.Tensor(select_24, 0.14433756729740643);  select_24 = None
        select_25 = torch.ops.aten.select.int(permute_106, 0, 1)
        select_26 = torch.ops.aten.select.int(permute_106, 0, 2);  permute_106 = None
        permute_107 = torch.ops.aten.permute.default(select_25, [0, 1, 3, 2]);  select_25 = None
        expand_32 = torch.ops.aten.expand.default(mul_82, [1, 4, 196, 48]);  mul_82 = None
        view_164 = torch.ops.aten.view.default(expand_32, [4, 196, 48]);  expand_32 = None
        expand_33 = torch.ops.aten.expand.default(permute_107, [1, 4, 48, 196]);  permute_107 = None
        view_165 = torch.ops.aten.view.default(expand_33, [4, 48, 196]);  expand_33 = None
        bmm_16 = torch.ops.aten.bmm.default(view_164, view_165);  view_164 = view_165 = None
        view_166 = torch.ops.aten.view.default(bmm_16, [1, 4, 196, 196]);  bmm_16 = None
        permute_108 = torch.ops.aten.permute.default(view_166, [0, 2, 3, 1]);  view_166 = None
        view_167 = torch.ops.aten.view.default(permute_108, [38416, 4]);  permute_108 = None
        permute_109 = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        mm_16 = torch.ops.aten.mm.default(view_167, permute_109);  view_167 = permute_109 = None
        add_75 = torch.ops.aten.add.Tensor(mm_16, arg154_1);  mm_16 = arg154_1 = None
        view_168 = torch.ops.aten.view.default(add_75, [1, 196, 196, 4]);  add_75 = None
        permute_110 = torch.ops.aten.permute.default(view_168, [0, 3, 1, 2]);  view_168 = None
        clone_33 = torch.ops.aten.clone.default(permute_110, memory_format = torch.contiguous_format);  permute_110 = None
        amax_8 = torch.ops.aten.amax.default(clone_33, [-1], True)
        sub_25 = torch.ops.aten.sub.Tensor(clone_33, amax_8);  clone_33 = amax_8 = None
        exp_8 = torch.ops.aten.exp.default(sub_25);  sub_25 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_8, [-1], True)
        div_8 = torch.ops.aten.div.Tensor(exp_8, sum_9);  exp_8 = sum_9 = None
        permute_111 = torch.ops.aten.permute.default(div_8, [0, 2, 3, 1]);  div_8 = None
        view_169 = torch.ops.aten.view.default(permute_111, [38416, 4]);  permute_111 = None
        permute_112 = torch.ops.aten.permute.default(arg155_1, [1, 0]);  arg155_1 = None
        mm_17 = torch.ops.aten.mm.default(view_169, permute_112);  view_169 = permute_112 = None
        add_76 = torch.ops.aten.add.Tensor(mm_17, arg156_1);  mm_17 = arg156_1 = None
        view_170 = torch.ops.aten.view.default(add_76, [1, 196, 196, 4]);  add_76 = None
        permute_113 = torch.ops.aten.permute.default(view_170, [0, 3, 1, 2]);  view_170 = None
        expand_34 = torch.ops.aten.expand.default(permute_113, [1, 4, 196, 196]);  permute_113 = None
        view_171 = torch.ops.aten.view.default(expand_34, [4, 196, 196]);  expand_34 = None
        expand_35 = torch.ops.aten.expand.default(select_26, [1, 4, 196, 48]);  select_26 = None
        view_172 = torch.ops.aten.view.default(expand_35, [4, 196, 48]);  expand_35 = None
        bmm_17 = torch.ops.aten.bmm.default(view_171, view_172);  view_171 = view_172 = None
        view_173 = torch.ops.aten.view.default(bmm_17, [1, 4, 196, 48]);  bmm_17 = None
        permute_114 = torch.ops.aten.permute.default(view_173, [0, 2, 1, 3]);  view_173 = None
        clone_34 = torch.ops.aten.clone.default(permute_114, memory_format = torch.contiguous_format);  permute_114 = None
        view_174 = torch.ops.aten.view.default(clone_34, [1, 196, 192]);  clone_34 = None
        view_175 = torch.ops.aten.view.default(view_174, [196, 192]);  view_174 = None
        permute_115 = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg158_1, view_175, permute_115);  arg158_1 = view_175 = permute_115 = None
        view_176 = torch.ops.aten.view.default(addmm_33, [1, 196, 192]);  addmm_33 = None
        mul_83 = torch.ops.aten.mul.Tensor(arg148_1, view_176);  arg148_1 = view_176 = None
        add_77 = torch.ops.aten.add.Tensor(add_72, mul_83);  add_72 = mul_83 = None
        clone_35 = torch.ops.aten.clone.default(add_77, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_35, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_78 = torch.ops.aten.add.Tensor(getitem_34, 1e-06);  getitem_34 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        sub_26 = torch.ops.aten.sub.Tensor(clone_35, getitem_35);  clone_35 = getitem_35 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_17);  sub_26 = rsqrt_17 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, arg160_1);  mul_84 = arg160_1 = None
        add_79 = torch.ops.aten.add.Tensor(mul_85, arg161_1);  mul_85 = arg161_1 = None
        view_177 = torch.ops.aten.view.default(add_79, [196, 192]);  add_79 = None
        permute_116 = torch.ops.aten.permute.default(arg162_1, [1, 0]);  arg162_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg163_1, view_177, permute_116);  arg163_1 = view_177 = permute_116 = None
        view_178 = torch.ops.aten.view.default(addmm_34, [1, 196, 768]);  addmm_34 = None
        mul_86 = torch.ops.aten.mul.Tensor(view_178, 0.5)
        mul_87 = torch.ops.aten.mul.Tensor(view_178, 0.7071067811865476);  view_178 = None
        erf_8 = torch.ops.aten.erf.default(mul_87);  mul_87 = None
        add_80 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_88 = torch.ops.aten.mul.Tensor(mul_86, add_80);  mul_86 = add_80 = None
        view_179 = torch.ops.aten.view.default(mul_88, [196, 768]);  mul_88 = None
        permute_117 = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg165_1, view_179, permute_117);  arg165_1 = view_179 = permute_117 = None
        view_180 = torch.ops.aten.view.default(addmm_35, [1, 196, 192]);  addmm_35 = None
        mul_89 = torch.ops.aten.mul.Tensor(arg159_1, view_180);  arg159_1 = view_180 = None
        add_81 = torch.ops.aten.add.Tensor(add_77, mul_89);  add_77 = mul_89 = None
        clone_36 = torch.ops.aten.clone.default(add_81, memory_format = torch.contiguous_format)
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_36, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_82 = torch.ops.aten.add.Tensor(getitem_36, 1e-06);  getitem_36 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        sub_27 = torch.ops.aten.sub.Tensor(clone_36, getitem_37);  clone_36 = getitem_37 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_18);  sub_27 = rsqrt_18 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, arg167_1);  mul_90 = arg167_1 = None
        add_83 = torch.ops.aten.add.Tensor(mul_91, arg168_1);  mul_91 = arg168_1 = None
        view_181 = torch.ops.aten.view.default(add_83, [196, 192]);  add_83 = None
        permute_118 = torch.ops.aten.permute.default(arg169_1, [1, 0]);  arg169_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg170_1, view_181, permute_118);  arg170_1 = view_181 = permute_118 = None
        view_182 = torch.ops.aten.view.default(addmm_36, [1, 196, 576]);  addmm_36 = None
        view_183 = torch.ops.aten.view.default(view_182, [1, 196, 3, 4, 48]);  view_182 = None
        permute_119 = torch.ops.aten.permute.default(view_183, [2, 0, 3, 1, 4]);  view_183 = None
        select_27 = torch.ops.aten.select.int(permute_119, 0, 0)
        mul_92 = torch.ops.aten.mul.Tensor(select_27, 0.14433756729740643);  select_27 = None
        select_28 = torch.ops.aten.select.int(permute_119, 0, 1)
        select_29 = torch.ops.aten.select.int(permute_119, 0, 2);  permute_119 = None
        permute_120 = torch.ops.aten.permute.default(select_28, [0, 1, 3, 2]);  select_28 = None
        expand_36 = torch.ops.aten.expand.default(mul_92, [1, 4, 196, 48]);  mul_92 = None
        view_184 = torch.ops.aten.view.default(expand_36, [4, 196, 48]);  expand_36 = None
        expand_37 = torch.ops.aten.expand.default(permute_120, [1, 4, 48, 196]);  permute_120 = None
        view_185 = torch.ops.aten.view.default(expand_37, [4, 48, 196]);  expand_37 = None
        bmm_18 = torch.ops.aten.bmm.default(view_184, view_185);  view_184 = view_185 = None
        view_186 = torch.ops.aten.view.default(bmm_18, [1, 4, 196, 196]);  bmm_18 = None
        permute_121 = torch.ops.aten.permute.default(view_186, [0, 2, 3, 1]);  view_186 = None
        view_187 = torch.ops.aten.view.default(permute_121, [38416, 4]);  permute_121 = None
        permute_122 = torch.ops.aten.permute.default(arg171_1, [1, 0]);  arg171_1 = None
        mm_18 = torch.ops.aten.mm.default(view_187, permute_122);  view_187 = permute_122 = None
        add_84 = torch.ops.aten.add.Tensor(mm_18, arg172_1);  mm_18 = arg172_1 = None
        view_188 = torch.ops.aten.view.default(add_84, [1, 196, 196, 4]);  add_84 = None
        permute_123 = torch.ops.aten.permute.default(view_188, [0, 3, 1, 2]);  view_188 = None
        clone_37 = torch.ops.aten.clone.default(permute_123, memory_format = torch.contiguous_format);  permute_123 = None
        amax_9 = torch.ops.aten.amax.default(clone_37, [-1], True)
        sub_28 = torch.ops.aten.sub.Tensor(clone_37, amax_9);  clone_37 = amax_9 = None
        exp_9 = torch.ops.aten.exp.default(sub_28);  sub_28 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(exp_9, [-1], True)
        div_9 = torch.ops.aten.div.Tensor(exp_9, sum_10);  exp_9 = sum_10 = None
        permute_124 = torch.ops.aten.permute.default(div_9, [0, 2, 3, 1]);  div_9 = None
        view_189 = torch.ops.aten.view.default(permute_124, [38416, 4]);  permute_124 = None
        permute_125 = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        mm_19 = torch.ops.aten.mm.default(view_189, permute_125);  view_189 = permute_125 = None
        add_85 = torch.ops.aten.add.Tensor(mm_19, arg174_1);  mm_19 = arg174_1 = None
        view_190 = torch.ops.aten.view.default(add_85, [1, 196, 196, 4]);  add_85 = None
        permute_126 = torch.ops.aten.permute.default(view_190, [0, 3, 1, 2]);  view_190 = None
        expand_38 = torch.ops.aten.expand.default(permute_126, [1, 4, 196, 196]);  permute_126 = None
        view_191 = torch.ops.aten.view.default(expand_38, [4, 196, 196]);  expand_38 = None
        expand_39 = torch.ops.aten.expand.default(select_29, [1, 4, 196, 48]);  select_29 = None
        view_192 = torch.ops.aten.view.default(expand_39, [4, 196, 48]);  expand_39 = None
        bmm_19 = torch.ops.aten.bmm.default(view_191, view_192);  view_191 = view_192 = None
        view_193 = torch.ops.aten.view.default(bmm_19, [1, 4, 196, 48]);  bmm_19 = None
        permute_127 = torch.ops.aten.permute.default(view_193, [0, 2, 1, 3]);  view_193 = None
        clone_38 = torch.ops.aten.clone.default(permute_127, memory_format = torch.contiguous_format);  permute_127 = None
        view_194 = torch.ops.aten.view.default(clone_38, [1, 196, 192]);  clone_38 = None
        view_195 = torch.ops.aten.view.default(view_194, [196, 192]);  view_194 = None
        permute_128 = torch.ops.aten.permute.default(arg175_1, [1, 0]);  arg175_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg176_1, view_195, permute_128);  arg176_1 = view_195 = permute_128 = None
        view_196 = torch.ops.aten.view.default(addmm_37, [1, 196, 192]);  addmm_37 = None
        mul_93 = torch.ops.aten.mul.Tensor(arg166_1, view_196);  arg166_1 = view_196 = None
        add_86 = torch.ops.aten.add.Tensor(add_81, mul_93);  add_81 = mul_93 = None
        clone_39 = torch.ops.aten.clone.default(add_86, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_39, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_87 = torch.ops.aten.add.Tensor(getitem_38, 1e-06);  getitem_38 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        sub_29 = torch.ops.aten.sub.Tensor(clone_39, getitem_39);  clone_39 = getitem_39 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_19);  sub_29 = rsqrt_19 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, arg178_1);  mul_94 = arg178_1 = None
        add_88 = torch.ops.aten.add.Tensor(mul_95, arg179_1);  mul_95 = arg179_1 = None
        view_197 = torch.ops.aten.view.default(add_88, [196, 192]);  add_88 = None
        permute_129 = torch.ops.aten.permute.default(arg180_1, [1, 0]);  arg180_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg181_1, view_197, permute_129);  arg181_1 = view_197 = permute_129 = None
        view_198 = torch.ops.aten.view.default(addmm_38, [1, 196, 768]);  addmm_38 = None
        mul_96 = torch.ops.aten.mul.Tensor(view_198, 0.5)
        mul_97 = torch.ops.aten.mul.Tensor(view_198, 0.7071067811865476);  view_198 = None
        erf_9 = torch.ops.aten.erf.default(mul_97);  mul_97 = None
        add_89 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_96, add_89);  mul_96 = add_89 = None
        view_199 = torch.ops.aten.view.default(mul_98, [196, 768]);  mul_98 = None
        permute_130 = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg183_1, view_199, permute_130);  arg183_1 = view_199 = permute_130 = None
        view_200 = torch.ops.aten.view.default(addmm_39, [1, 196, 192]);  addmm_39 = None
        mul_99 = torch.ops.aten.mul.Tensor(arg177_1, view_200);  arg177_1 = view_200 = None
        add_90 = torch.ops.aten.add.Tensor(add_86, mul_99);  add_86 = mul_99 = None
        clone_40 = torch.ops.aten.clone.default(add_90, memory_format = torch.contiguous_format)
        var_mean_20 = torch.ops.aten.var_mean.correction(clone_40, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_91 = torch.ops.aten.add.Tensor(getitem_40, 1e-06);  getitem_40 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        sub_30 = torch.ops.aten.sub.Tensor(clone_40, getitem_41);  clone_40 = getitem_41 = None
        mul_100 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_20);  sub_30 = rsqrt_20 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_100, arg185_1);  mul_100 = arg185_1 = None
        add_92 = torch.ops.aten.add.Tensor(mul_101, arg186_1);  mul_101 = arg186_1 = None
        view_201 = torch.ops.aten.view.default(add_92, [196, 192]);  add_92 = None
        permute_131 = torch.ops.aten.permute.default(arg187_1, [1, 0]);  arg187_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg188_1, view_201, permute_131);  arg188_1 = view_201 = permute_131 = None
        view_202 = torch.ops.aten.view.default(addmm_40, [1, 196, 576]);  addmm_40 = None
        view_203 = torch.ops.aten.view.default(view_202, [1, 196, 3, 4, 48]);  view_202 = None
        permute_132 = torch.ops.aten.permute.default(view_203, [2, 0, 3, 1, 4]);  view_203 = None
        select_30 = torch.ops.aten.select.int(permute_132, 0, 0)
        mul_102 = torch.ops.aten.mul.Tensor(select_30, 0.14433756729740643);  select_30 = None
        select_31 = torch.ops.aten.select.int(permute_132, 0, 1)
        select_32 = torch.ops.aten.select.int(permute_132, 0, 2);  permute_132 = None
        permute_133 = torch.ops.aten.permute.default(select_31, [0, 1, 3, 2]);  select_31 = None
        expand_40 = torch.ops.aten.expand.default(mul_102, [1, 4, 196, 48]);  mul_102 = None
        view_204 = torch.ops.aten.view.default(expand_40, [4, 196, 48]);  expand_40 = None
        expand_41 = torch.ops.aten.expand.default(permute_133, [1, 4, 48, 196]);  permute_133 = None
        view_205 = torch.ops.aten.view.default(expand_41, [4, 48, 196]);  expand_41 = None
        bmm_20 = torch.ops.aten.bmm.default(view_204, view_205);  view_204 = view_205 = None
        view_206 = torch.ops.aten.view.default(bmm_20, [1, 4, 196, 196]);  bmm_20 = None
        permute_134 = torch.ops.aten.permute.default(view_206, [0, 2, 3, 1]);  view_206 = None
        view_207 = torch.ops.aten.view.default(permute_134, [38416, 4]);  permute_134 = None
        permute_135 = torch.ops.aten.permute.default(arg189_1, [1, 0]);  arg189_1 = None
        mm_20 = torch.ops.aten.mm.default(view_207, permute_135);  view_207 = permute_135 = None
        add_93 = torch.ops.aten.add.Tensor(mm_20, arg190_1);  mm_20 = arg190_1 = None
        view_208 = torch.ops.aten.view.default(add_93, [1, 196, 196, 4]);  add_93 = None
        permute_136 = torch.ops.aten.permute.default(view_208, [0, 3, 1, 2]);  view_208 = None
        clone_41 = torch.ops.aten.clone.default(permute_136, memory_format = torch.contiguous_format);  permute_136 = None
        amax_10 = torch.ops.aten.amax.default(clone_41, [-1], True)
        sub_31 = torch.ops.aten.sub.Tensor(clone_41, amax_10);  clone_41 = amax_10 = None
        exp_10 = torch.ops.aten.exp.default(sub_31);  sub_31 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(exp_10, [-1], True)
        div_10 = torch.ops.aten.div.Tensor(exp_10, sum_11);  exp_10 = sum_11 = None
        permute_137 = torch.ops.aten.permute.default(div_10, [0, 2, 3, 1]);  div_10 = None
        view_209 = torch.ops.aten.view.default(permute_137, [38416, 4]);  permute_137 = None
        permute_138 = torch.ops.aten.permute.default(arg191_1, [1, 0]);  arg191_1 = None
        mm_21 = torch.ops.aten.mm.default(view_209, permute_138);  view_209 = permute_138 = None
        add_94 = torch.ops.aten.add.Tensor(mm_21, arg192_1);  mm_21 = arg192_1 = None
        view_210 = torch.ops.aten.view.default(add_94, [1, 196, 196, 4]);  add_94 = None
        permute_139 = torch.ops.aten.permute.default(view_210, [0, 3, 1, 2]);  view_210 = None
        expand_42 = torch.ops.aten.expand.default(permute_139, [1, 4, 196, 196]);  permute_139 = None
        view_211 = torch.ops.aten.view.default(expand_42, [4, 196, 196]);  expand_42 = None
        expand_43 = torch.ops.aten.expand.default(select_32, [1, 4, 196, 48]);  select_32 = None
        view_212 = torch.ops.aten.view.default(expand_43, [4, 196, 48]);  expand_43 = None
        bmm_21 = torch.ops.aten.bmm.default(view_211, view_212);  view_211 = view_212 = None
        view_213 = torch.ops.aten.view.default(bmm_21, [1, 4, 196, 48]);  bmm_21 = None
        permute_140 = torch.ops.aten.permute.default(view_213, [0, 2, 1, 3]);  view_213 = None
        clone_42 = torch.ops.aten.clone.default(permute_140, memory_format = torch.contiguous_format);  permute_140 = None
        view_214 = torch.ops.aten.view.default(clone_42, [1, 196, 192]);  clone_42 = None
        view_215 = torch.ops.aten.view.default(view_214, [196, 192]);  view_214 = None
        permute_141 = torch.ops.aten.permute.default(arg193_1, [1, 0]);  arg193_1 = None
        addmm_41 = torch.ops.aten.addmm.default(arg194_1, view_215, permute_141);  arg194_1 = view_215 = permute_141 = None
        view_216 = torch.ops.aten.view.default(addmm_41, [1, 196, 192]);  addmm_41 = None
        mul_103 = torch.ops.aten.mul.Tensor(arg184_1, view_216);  arg184_1 = view_216 = None
        add_95 = torch.ops.aten.add.Tensor(add_90, mul_103);  add_90 = mul_103 = None
        clone_43 = torch.ops.aten.clone.default(add_95, memory_format = torch.contiguous_format)
        var_mean_21 = torch.ops.aten.var_mean.correction(clone_43, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_42, 1e-06);  getitem_42 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_32 = torch.ops.aten.sub.Tensor(clone_43, getitem_43);  clone_43 = getitem_43 = None
        mul_104 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_21);  sub_32 = rsqrt_21 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_104, arg196_1);  mul_104 = arg196_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_105, arg197_1);  mul_105 = arg197_1 = None
        view_217 = torch.ops.aten.view.default(add_97, [196, 192]);  add_97 = None
        permute_142 = torch.ops.aten.permute.default(arg198_1, [1, 0]);  arg198_1 = None
        addmm_42 = torch.ops.aten.addmm.default(arg199_1, view_217, permute_142);  arg199_1 = view_217 = permute_142 = None
        view_218 = torch.ops.aten.view.default(addmm_42, [1, 196, 768]);  addmm_42 = None
        mul_106 = torch.ops.aten.mul.Tensor(view_218, 0.5)
        mul_107 = torch.ops.aten.mul.Tensor(view_218, 0.7071067811865476);  view_218 = None
        erf_10 = torch.ops.aten.erf.default(mul_107);  mul_107 = None
        add_98 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_108 = torch.ops.aten.mul.Tensor(mul_106, add_98);  mul_106 = add_98 = None
        view_219 = torch.ops.aten.view.default(mul_108, [196, 768]);  mul_108 = None
        permute_143 = torch.ops.aten.permute.default(arg200_1, [1, 0]);  arg200_1 = None
        addmm_43 = torch.ops.aten.addmm.default(arg201_1, view_219, permute_143);  arg201_1 = view_219 = permute_143 = None
        view_220 = torch.ops.aten.view.default(addmm_43, [1, 196, 192]);  addmm_43 = None
        mul_109 = torch.ops.aten.mul.Tensor(arg195_1, view_220);  arg195_1 = view_220 = None
        add_99 = torch.ops.aten.add.Tensor(add_95, mul_109);  add_95 = mul_109 = None
        clone_44 = torch.ops.aten.clone.default(add_99, memory_format = torch.contiguous_format)
        var_mean_22 = torch.ops.aten.var_mean.correction(clone_44, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_44, 1e-06);  getitem_44 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_33 = torch.ops.aten.sub.Tensor(clone_44, getitem_45);  clone_44 = getitem_45 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_22);  sub_33 = rsqrt_22 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, arg203_1);  mul_110 = arg203_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_111, arg204_1);  mul_111 = arg204_1 = None
        view_221 = torch.ops.aten.view.default(add_101, [196, 192]);  add_101 = None
        permute_144 = torch.ops.aten.permute.default(arg205_1, [1, 0]);  arg205_1 = None
        addmm_44 = torch.ops.aten.addmm.default(arg206_1, view_221, permute_144);  arg206_1 = view_221 = permute_144 = None
        view_222 = torch.ops.aten.view.default(addmm_44, [1, 196, 576]);  addmm_44 = None
        view_223 = torch.ops.aten.view.default(view_222, [1, 196, 3, 4, 48]);  view_222 = None
        permute_145 = torch.ops.aten.permute.default(view_223, [2, 0, 3, 1, 4]);  view_223 = None
        select_33 = torch.ops.aten.select.int(permute_145, 0, 0)
        mul_112 = torch.ops.aten.mul.Tensor(select_33, 0.14433756729740643);  select_33 = None
        select_34 = torch.ops.aten.select.int(permute_145, 0, 1)
        select_35 = torch.ops.aten.select.int(permute_145, 0, 2);  permute_145 = None
        permute_146 = torch.ops.aten.permute.default(select_34, [0, 1, 3, 2]);  select_34 = None
        expand_44 = torch.ops.aten.expand.default(mul_112, [1, 4, 196, 48]);  mul_112 = None
        view_224 = torch.ops.aten.view.default(expand_44, [4, 196, 48]);  expand_44 = None
        expand_45 = torch.ops.aten.expand.default(permute_146, [1, 4, 48, 196]);  permute_146 = None
        view_225 = torch.ops.aten.view.default(expand_45, [4, 48, 196]);  expand_45 = None
        bmm_22 = torch.ops.aten.bmm.default(view_224, view_225);  view_224 = view_225 = None
        view_226 = torch.ops.aten.view.default(bmm_22, [1, 4, 196, 196]);  bmm_22 = None
        permute_147 = torch.ops.aten.permute.default(view_226, [0, 2, 3, 1]);  view_226 = None
        view_227 = torch.ops.aten.view.default(permute_147, [38416, 4]);  permute_147 = None
        permute_148 = torch.ops.aten.permute.default(arg207_1, [1, 0]);  arg207_1 = None
        mm_22 = torch.ops.aten.mm.default(view_227, permute_148);  view_227 = permute_148 = None
        add_102 = torch.ops.aten.add.Tensor(mm_22, arg208_1);  mm_22 = arg208_1 = None
        view_228 = torch.ops.aten.view.default(add_102, [1, 196, 196, 4]);  add_102 = None
        permute_149 = torch.ops.aten.permute.default(view_228, [0, 3, 1, 2]);  view_228 = None
        clone_45 = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None
        amax_11 = torch.ops.aten.amax.default(clone_45, [-1], True)
        sub_34 = torch.ops.aten.sub.Tensor(clone_45, amax_11);  clone_45 = amax_11 = None
        exp_11 = torch.ops.aten.exp.default(sub_34);  sub_34 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(exp_11, [-1], True)
        div_11 = torch.ops.aten.div.Tensor(exp_11, sum_12);  exp_11 = sum_12 = None
        permute_150 = torch.ops.aten.permute.default(div_11, [0, 2, 3, 1]);  div_11 = None
        view_229 = torch.ops.aten.view.default(permute_150, [38416, 4]);  permute_150 = None
        permute_151 = torch.ops.aten.permute.default(arg209_1, [1, 0]);  arg209_1 = None
        mm_23 = torch.ops.aten.mm.default(view_229, permute_151);  view_229 = permute_151 = None
        add_103 = torch.ops.aten.add.Tensor(mm_23, arg210_1);  mm_23 = arg210_1 = None
        view_230 = torch.ops.aten.view.default(add_103, [1, 196, 196, 4]);  add_103 = None
        permute_152 = torch.ops.aten.permute.default(view_230, [0, 3, 1, 2]);  view_230 = None
        expand_46 = torch.ops.aten.expand.default(permute_152, [1, 4, 196, 196]);  permute_152 = None
        view_231 = torch.ops.aten.view.default(expand_46, [4, 196, 196]);  expand_46 = None
        expand_47 = torch.ops.aten.expand.default(select_35, [1, 4, 196, 48]);  select_35 = None
        view_232 = torch.ops.aten.view.default(expand_47, [4, 196, 48]);  expand_47 = None
        bmm_23 = torch.ops.aten.bmm.default(view_231, view_232);  view_231 = view_232 = None
        view_233 = torch.ops.aten.view.default(bmm_23, [1, 4, 196, 48]);  bmm_23 = None
        permute_153 = torch.ops.aten.permute.default(view_233, [0, 2, 1, 3]);  view_233 = None
        clone_46 = torch.ops.aten.clone.default(permute_153, memory_format = torch.contiguous_format);  permute_153 = None
        view_234 = torch.ops.aten.view.default(clone_46, [1, 196, 192]);  clone_46 = None
        view_235 = torch.ops.aten.view.default(view_234, [196, 192]);  view_234 = None
        permute_154 = torch.ops.aten.permute.default(arg211_1, [1, 0]);  arg211_1 = None
        addmm_45 = torch.ops.aten.addmm.default(arg212_1, view_235, permute_154);  arg212_1 = view_235 = permute_154 = None
        view_236 = torch.ops.aten.view.default(addmm_45, [1, 196, 192]);  addmm_45 = None
        mul_113 = torch.ops.aten.mul.Tensor(arg202_1, view_236);  arg202_1 = view_236 = None
        add_104 = torch.ops.aten.add.Tensor(add_99, mul_113);  add_99 = mul_113 = None
        clone_47 = torch.ops.aten.clone.default(add_104, memory_format = torch.contiguous_format)
        var_mean_23 = torch.ops.aten.var_mean.correction(clone_47, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_105 = torch.ops.aten.add.Tensor(getitem_46, 1e-06);  getitem_46 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        sub_35 = torch.ops.aten.sub.Tensor(clone_47, getitem_47);  clone_47 = getitem_47 = None
        mul_114 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_23);  sub_35 = rsqrt_23 = None
        mul_115 = torch.ops.aten.mul.Tensor(mul_114, arg214_1);  mul_114 = arg214_1 = None
        add_106 = torch.ops.aten.add.Tensor(mul_115, arg215_1);  mul_115 = arg215_1 = None
        view_237 = torch.ops.aten.view.default(add_106, [196, 192]);  add_106 = None
        permute_155 = torch.ops.aten.permute.default(arg216_1, [1, 0]);  arg216_1 = None
        addmm_46 = torch.ops.aten.addmm.default(arg217_1, view_237, permute_155);  arg217_1 = view_237 = permute_155 = None
        view_238 = torch.ops.aten.view.default(addmm_46, [1, 196, 768]);  addmm_46 = None
        mul_116 = torch.ops.aten.mul.Tensor(view_238, 0.5)
        mul_117 = torch.ops.aten.mul.Tensor(view_238, 0.7071067811865476);  view_238 = None
        erf_11 = torch.ops.aten.erf.default(mul_117);  mul_117 = None
        add_107 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_118 = torch.ops.aten.mul.Tensor(mul_116, add_107);  mul_116 = add_107 = None
        view_239 = torch.ops.aten.view.default(mul_118, [196, 768]);  mul_118 = None
        permute_156 = torch.ops.aten.permute.default(arg218_1, [1, 0]);  arg218_1 = None
        addmm_47 = torch.ops.aten.addmm.default(arg219_1, view_239, permute_156);  arg219_1 = view_239 = permute_156 = None
        view_240 = torch.ops.aten.view.default(addmm_47, [1, 196, 192]);  addmm_47 = None
        mul_119 = torch.ops.aten.mul.Tensor(arg213_1, view_240);  arg213_1 = view_240 = None
        add_108 = torch.ops.aten.add.Tensor(add_104, mul_119);  add_104 = mul_119 = None
        clone_48 = torch.ops.aten.clone.default(add_108, memory_format = torch.contiguous_format)
        var_mean_24 = torch.ops.aten.var_mean.correction(clone_48, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_109 = torch.ops.aten.add.Tensor(getitem_48, 1e-06);  getitem_48 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        sub_36 = torch.ops.aten.sub.Tensor(clone_48, getitem_49);  clone_48 = getitem_49 = None
        mul_120 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_24);  sub_36 = rsqrt_24 = None
        mul_121 = torch.ops.aten.mul.Tensor(mul_120, arg221_1);  mul_120 = arg221_1 = None
        add_110 = torch.ops.aten.add.Tensor(mul_121, arg222_1);  mul_121 = arg222_1 = None
        view_241 = torch.ops.aten.view.default(add_110, [196, 192]);  add_110 = None
        permute_157 = torch.ops.aten.permute.default(arg223_1, [1, 0]);  arg223_1 = None
        addmm_48 = torch.ops.aten.addmm.default(arg224_1, view_241, permute_157);  arg224_1 = view_241 = permute_157 = None
        view_242 = torch.ops.aten.view.default(addmm_48, [1, 196, 576]);  addmm_48 = None
        view_243 = torch.ops.aten.view.default(view_242, [1, 196, 3, 4, 48]);  view_242 = None
        permute_158 = torch.ops.aten.permute.default(view_243, [2, 0, 3, 1, 4]);  view_243 = None
        select_36 = torch.ops.aten.select.int(permute_158, 0, 0)
        mul_122 = torch.ops.aten.mul.Tensor(select_36, 0.14433756729740643);  select_36 = None
        select_37 = torch.ops.aten.select.int(permute_158, 0, 1)
        select_38 = torch.ops.aten.select.int(permute_158, 0, 2);  permute_158 = None
        permute_159 = torch.ops.aten.permute.default(select_37, [0, 1, 3, 2]);  select_37 = None
        expand_48 = torch.ops.aten.expand.default(mul_122, [1, 4, 196, 48]);  mul_122 = None
        view_244 = torch.ops.aten.view.default(expand_48, [4, 196, 48]);  expand_48 = None
        expand_49 = torch.ops.aten.expand.default(permute_159, [1, 4, 48, 196]);  permute_159 = None
        view_245 = torch.ops.aten.view.default(expand_49, [4, 48, 196]);  expand_49 = None
        bmm_24 = torch.ops.aten.bmm.default(view_244, view_245);  view_244 = view_245 = None
        view_246 = torch.ops.aten.view.default(bmm_24, [1, 4, 196, 196]);  bmm_24 = None
        permute_160 = torch.ops.aten.permute.default(view_246, [0, 2, 3, 1]);  view_246 = None
        view_247 = torch.ops.aten.view.default(permute_160, [38416, 4]);  permute_160 = None
        permute_161 = torch.ops.aten.permute.default(arg225_1, [1, 0]);  arg225_1 = None
        mm_24 = torch.ops.aten.mm.default(view_247, permute_161);  view_247 = permute_161 = None
        add_111 = torch.ops.aten.add.Tensor(mm_24, arg226_1);  mm_24 = arg226_1 = None
        view_248 = torch.ops.aten.view.default(add_111, [1, 196, 196, 4]);  add_111 = None
        permute_162 = torch.ops.aten.permute.default(view_248, [0, 3, 1, 2]);  view_248 = None
        clone_49 = torch.ops.aten.clone.default(permute_162, memory_format = torch.contiguous_format);  permute_162 = None
        amax_12 = torch.ops.aten.amax.default(clone_49, [-1], True)
        sub_37 = torch.ops.aten.sub.Tensor(clone_49, amax_12);  clone_49 = amax_12 = None
        exp_12 = torch.ops.aten.exp.default(sub_37);  sub_37 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(exp_12, [-1], True)
        div_12 = torch.ops.aten.div.Tensor(exp_12, sum_13);  exp_12 = sum_13 = None
        permute_163 = torch.ops.aten.permute.default(div_12, [0, 2, 3, 1]);  div_12 = None
        view_249 = torch.ops.aten.view.default(permute_163, [38416, 4]);  permute_163 = None
        permute_164 = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        mm_25 = torch.ops.aten.mm.default(view_249, permute_164);  view_249 = permute_164 = None
        add_112 = torch.ops.aten.add.Tensor(mm_25, arg228_1);  mm_25 = arg228_1 = None
        view_250 = torch.ops.aten.view.default(add_112, [1, 196, 196, 4]);  add_112 = None
        permute_165 = torch.ops.aten.permute.default(view_250, [0, 3, 1, 2]);  view_250 = None
        expand_50 = torch.ops.aten.expand.default(permute_165, [1, 4, 196, 196]);  permute_165 = None
        view_251 = torch.ops.aten.view.default(expand_50, [4, 196, 196]);  expand_50 = None
        expand_51 = torch.ops.aten.expand.default(select_38, [1, 4, 196, 48]);  select_38 = None
        view_252 = torch.ops.aten.view.default(expand_51, [4, 196, 48]);  expand_51 = None
        bmm_25 = torch.ops.aten.bmm.default(view_251, view_252);  view_251 = view_252 = None
        view_253 = torch.ops.aten.view.default(bmm_25, [1, 4, 196, 48]);  bmm_25 = None
        permute_166 = torch.ops.aten.permute.default(view_253, [0, 2, 1, 3]);  view_253 = None
        clone_50 = torch.ops.aten.clone.default(permute_166, memory_format = torch.contiguous_format);  permute_166 = None
        view_254 = torch.ops.aten.view.default(clone_50, [1, 196, 192]);  clone_50 = None
        view_255 = torch.ops.aten.view.default(view_254, [196, 192]);  view_254 = None
        permute_167 = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        addmm_49 = torch.ops.aten.addmm.default(arg230_1, view_255, permute_167);  arg230_1 = view_255 = permute_167 = None
        view_256 = torch.ops.aten.view.default(addmm_49, [1, 196, 192]);  addmm_49 = None
        mul_123 = torch.ops.aten.mul.Tensor(arg220_1, view_256);  arg220_1 = view_256 = None
        add_113 = torch.ops.aten.add.Tensor(add_108, mul_123);  add_108 = mul_123 = None
        clone_51 = torch.ops.aten.clone.default(add_113, memory_format = torch.contiguous_format)
        var_mean_25 = torch.ops.aten.var_mean.correction(clone_51, [2], correction = 0, keepdim = True)
        getitem_50 = var_mean_25[0]
        getitem_51 = var_mean_25[1];  var_mean_25 = None
        add_114 = torch.ops.aten.add.Tensor(getitem_50, 1e-06);  getitem_50 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        sub_38 = torch.ops.aten.sub.Tensor(clone_51, getitem_51);  clone_51 = getitem_51 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_38, rsqrt_25);  sub_38 = rsqrt_25 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, arg232_1);  mul_124 = arg232_1 = None
        add_115 = torch.ops.aten.add.Tensor(mul_125, arg233_1);  mul_125 = arg233_1 = None
        view_257 = torch.ops.aten.view.default(add_115, [196, 192]);  add_115 = None
        permute_168 = torch.ops.aten.permute.default(arg234_1, [1, 0]);  arg234_1 = None
        addmm_50 = torch.ops.aten.addmm.default(arg235_1, view_257, permute_168);  arg235_1 = view_257 = permute_168 = None
        view_258 = torch.ops.aten.view.default(addmm_50, [1, 196, 768]);  addmm_50 = None
        mul_126 = torch.ops.aten.mul.Tensor(view_258, 0.5)
        mul_127 = torch.ops.aten.mul.Tensor(view_258, 0.7071067811865476);  view_258 = None
        erf_12 = torch.ops.aten.erf.default(mul_127);  mul_127 = None
        add_116 = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_128 = torch.ops.aten.mul.Tensor(mul_126, add_116);  mul_126 = add_116 = None
        view_259 = torch.ops.aten.view.default(mul_128, [196, 768]);  mul_128 = None
        permute_169 = torch.ops.aten.permute.default(arg236_1, [1, 0]);  arg236_1 = None
        addmm_51 = torch.ops.aten.addmm.default(arg237_1, view_259, permute_169);  arg237_1 = view_259 = permute_169 = None
        view_260 = torch.ops.aten.view.default(addmm_51, [1, 196, 192]);  addmm_51 = None
        mul_129 = torch.ops.aten.mul.Tensor(arg231_1, view_260);  arg231_1 = view_260 = None
        add_117 = torch.ops.aten.add.Tensor(add_113, mul_129);  add_113 = mul_129 = None
        clone_52 = torch.ops.aten.clone.default(add_117, memory_format = torch.contiguous_format)
        var_mean_26 = torch.ops.aten.var_mean.correction(clone_52, [2], correction = 0, keepdim = True)
        getitem_52 = var_mean_26[0]
        getitem_53 = var_mean_26[1];  var_mean_26 = None
        add_118 = torch.ops.aten.add.Tensor(getitem_52, 1e-06);  getitem_52 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        sub_39 = torch.ops.aten.sub.Tensor(clone_52, getitem_53);  clone_52 = getitem_53 = None
        mul_130 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_26);  sub_39 = rsqrt_26 = None
        mul_131 = torch.ops.aten.mul.Tensor(mul_130, arg239_1);  mul_130 = arg239_1 = None
        add_119 = torch.ops.aten.add.Tensor(mul_131, arg240_1);  mul_131 = arg240_1 = None
        view_261 = torch.ops.aten.view.default(add_119, [196, 192]);  add_119 = None
        permute_170 = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        addmm_52 = torch.ops.aten.addmm.default(arg242_1, view_261, permute_170);  arg242_1 = view_261 = permute_170 = None
        view_262 = torch.ops.aten.view.default(addmm_52, [1, 196, 576]);  addmm_52 = None
        view_263 = torch.ops.aten.view.default(view_262, [1, 196, 3, 4, 48]);  view_262 = None
        permute_171 = torch.ops.aten.permute.default(view_263, [2, 0, 3, 1, 4]);  view_263 = None
        select_39 = torch.ops.aten.select.int(permute_171, 0, 0)
        mul_132 = torch.ops.aten.mul.Tensor(select_39, 0.14433756729740643);  select_39 = None
        select_40 = torch.ops.aten.select.int(permute_171, 0, 1)
        select_41 = torch.ops.aten.select.int(permute_171, 0, 2);  permute_171 = None
        permute_172 = torch.ops.aten.permute.default(select_40, [0, 1, 3, 2]);  select_40 = None
        expand_52 = torch.ops.aten.expand.default(mul_132, [1, 4, 196, 48]);  mul_132 = None
        view_264 = torch.ops.aten.view.default(expand_52, [4, 196, 48]);  expand_52 = None
        expand_53 = torch.ops.aten.expand.default(permute_172, [1, 4, 48, 196]);  permute_172 = None
        view_265 = torch.ops.aten.view.default(expand_53, [4, 48, 196]);  expand_53 = None
        bmm_26 = torch.ops.aten.bmm.default(view_264, view_265);  view_264 = view_265 = None
        view_266 = torch.ops.aten.view.default(bmm_26, [1, 4, 196, 196]);  bmm_26 = None
        permute_173 = torch.ops.aten.permute.default(view_266, [0, 2, 3, 1]);  view_266 = None
        view_267 = torch.ops.aten.view.default(permute_173, [38416, 4]);  permute_173 = None
        permute_174 = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        mm_26 = torch.ops.aten.mm.default(view_267, permute_174);  view_267 = permute_174 = None
        add_120 = torch.ops.aten.add.Tensor(mm_26, arg244_1);  mm_26 = arg244_1 = None
        view_268 = torch.ops.aten.view.default(add_120, [1, 196, 196, 4]);  add_120 = None
        permute_175 = torch.ops.aten.permute.default(view_268, [0, 3, 1, 2]);  view_268 = None
        clone_53 = torch.ops.aten.clone.default(permute_175, memory_format = torch.contiguous_format);  permute_175 = None
        amax_13 = torch.ops.aten.amax.default(clone_53, [-1], True)
        sub_40 = torch.ops.aten.sub.Tensor(clone_53, amax_13);  clone_53 = amax_13 = None
        exp_13 = torch.ops.aten.exp.default(sub_40);  sub_40 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(exp_13, [-1], True)
        div_13 = torch.ops.aten.div.Tensor(exp_13, sum_14);  exp_13 = sum_14 = None
        permute_176 = torch.ops.aten.permute.default(div_13, [0, 2, 3, 1]);  div_13 = None
        view_269 = torch.ops.aten.view.default(permute_176, [38416, 4]);  permute_176 = None
        permute_177 = torch.ops.aten.permute.default(arg245_1, [1, 0]);  arg245_1 = None
        mm_27 = torch.ops.aten.mm.default(view_269, permute_177);  view_269 = permute_177 = None
        add_121 = torch.ops.aten.add.Tensor(mm_27, arg246_1);  mm_27 = arg246_1 = None
        view_270 = torch.ops.aten.view.default(add_121, [1, 196, 196, 4]);  add_121 = None
        permute_178 = torch.ops.aten.permute.default(view_270, [0, 3, 1, 2]);  view_270 = None
        expand_54 = torch.ops.aten.expand.default(permute_178, [1, 4, 196, 196]);  permute_178 = None
        view_271 = torch.ops.aten.view.default(expand_54, [4, 196, 196]);  expand_54 = None
        expand_55 = torch.ops.aten.expand.default(select_41, [1, 4, 196, 48]);  select_41 = None
        view_272 = torch.ops.aten.view.default(expand_55, [4, 196, 48]);  expand_55 = None
        bmm_27 = torch.ops.aten.bmm.default(view_271, view_272);  view_271 = view_272 = None
        view_273 = torch.ops.aten.view.default(bmm_27, [1, 4, 196, 48]);  bmm_27 = None
        permute_179 = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None
        clone_54 = torch.ops.aten.clone.default(permute_179, memory_format = torch.contiguous_format);  permute_179 = None
        view_274 = torch.ops.aten.view.default(clone_54, [1, 196, 192]);  clone_54 = None
        view_275 = torch.ops.aten.view.default(view_274, [196, 192]);  view_274 = None
        permute_180 = torch.ops.aten.permute.default(arg247_1, [1, 0]);  arg247_1 = None
        addmm_53 = torch.ops.aten.addmm.default(arg248_1, view_275, permute_180);  arg248_1 = view_275 = permute_180 = None
        view_276 = torch.ops.aten.view.default(addmm_53, [1, 196, 192]);  addmm_53 = None
        mul_133 = torch.ops.aten.mul.Tensor(arg238_1, view_276);  arg238_1 = view_276 = None
        add_122 = torch.ops.aten.add.Tensor(add_117, mul_133);  add_117 = mul_133 = None
        clone_55 = torch.ops.aten.clone.default(add_122, memory_format = torch.contiguous_format)
        var_mean_27 = torch.ops.aten.var_mean.correction(clone_55, [2], correction = 0, keepdim = True)
        getitem_54 = var_mean_27[0]
        getitem_55 = var_mean_27[1];  var_mean_27 = None
        add_123 = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        sub_41 = torch.ops.aten.sub.Tensor(clone_55, getitem_55);  clone_55 = getitem_55 = None
        mul_134 = torch.ops.aten.mul.Tensor(sub_41, rsqrt_27);  sub_41 = rsqrt_27 = None
        mul_135 = torch.ops.aten.mul.Tensor(mul_134, arg250_1);  mul_134 = arg250_1 = None
        add_124 = torch.ops.aten.add.Tensor(mul_135, arg251_1);  mul_135 = arg251_1 = None
        view_277 = torch.ops.aten.view.default(add_124, [196, 192]);  add_124 = None
        permute_181 = torch.ops.aten.permute.default(arg252_1, [1, 0]);  arg252_1 = None
        addmm_54 = torch.ops.aten.addmm.default(arg253_1, view_277, permute_181);  arg253_1 = view_277 = permute_181 = None
        view_278 = torch.ops.aten.view.default(addmm_54, [1, 196, 768]);  addmm_54 = None
        mul_136 = torch.ops.aten.mul.Tensor(view_278, 0.5)
        mul_137 = torch.ops.aten.mul.Tensor(view_278, 0.7071067811865476);  view_278 = None
        erf_13 = torch.ops.aten.erf.default(mul_137);  mul_137 = None
        add_125 = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_138 = torch.ops.aten.mul.Tensor(mul_136, add_125);  mul_136 = add_125 = None
        view_279 = torch.ops.aten.view.default(mul_138, [196, 768]);  mul_138 = None
        permute_182 = torch.ops.aten.permute.default(arg254_1, [1, 0]);  arg254_1 = None
        addmm_55 = torch.ops.aten.addmm.default(arg255_1, view_279, permute_182);  arg255_1 = view_279 = permute_182 = None
        view_280 = torch.ops.aten.view.default(addmm_55, [1, 196, 192]);  addmm_55 = None
        mul_139 = torch.ops.aten.mul.Tensor(arg249_1, view_280);  arg249_1 = view_280 = None
        add_126 = torch.ops.aten.add.Tensor(add_122, mul_139);  add_122 = mul_139 = None
        clone_56 = torch.ops.aten.clone.default(add_126, memory_format = torch.contiguous_format)
        var_mean_28 = torch.ops.aten.var_mean.correction(clone_56, [2], correction = 0, keepdim = True)
        getitem_56 = var_mean_28[0]
        getitem_57 = var_mean_28[1];  var_mean_28 = None
        add_127 = torch.ops.aten.add.Tensor(getitem_56, 1e-06);  getitem_56 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        sub_42 = torch.ops.aten.sub.Tensor(clone_56, getitem_57);  clone_56 = getitem_57 = None
        mul_140 = torch.ops.aten.mul.Tensor(sub_42, rsqrt_28);  sub_42 = rsqrt_28 = None
        mul_141 = torch.ops.aten.mul.Tensor(mul_140, arg257_1);  mul_140 = arg257_1 = None
        add_128 = torch.ops.aten.add.Tensor(mul_141, arg258_1);  mul_141 = arg258_1 = None
        view_281 = torch.ops.aten.view.default(add_128, [196, 192]);  add_128 = None
        permute_183 = torch.ops.aten.permute.default(arg259_1, [1, 0]);  arg259_1 = None
        addmm_56 = torch.ops.aten.addmm.default(arg260_1, view_281, permute_183);  arg260_1 = view_281 = permute_183 = None
        view_282 = torch.ops.aten.view.default(addmm_56, [1, 196, 576]);  addmm_56 = None
        view_283 = torch.ops.aten.view.default(view_282, [1, 196, 3, 4, 48]);  view_282 = None
        permute_184 = torch.ops.aten.permute.default(view_283, [2, 0, 3, 1, 4]);  view_283 = None
        select_42 = torch.ops.aten.select.int(permute_184, 0, 0)
        mul_142 = torch.ops.aten.mul.Tensor(select_42, 0.14433756729740643);  select_42 = None
        select_43 = torch.ops.aten.select.int(permute_184, 0, 1)
        select_44 = torch.ops.aten.select.int(permute_184, 0, 2);  permute_184 = None
        permute_185 = torch.ops.aten.permute.default(select_43, [0, 1, 3, 2]);  select_43 = None
        expand_56 = torch.ops.aten.expand.default(mul_142, [1, 4, 196, 48]);  mul_142 = None
        view_284 = torch.ops.aten.view.default(expand_56, [4, 196, 48]);  expand_56 = None
        expand_57 = torch.ops.aten.expand.default(permute_185, [1, 4, 48, 196]);  permute_185 = None
        view_285 = torch.ops.aten.view.default(expand_57, [4, 48, 196]);  expand_57 = None
        bmm_28 = torch.ops.aten.bmm.default(view_284, view_285);  view_284 = view_285 = None
        view_286 = torch.ops.aten.view.default(bmm_28, [1, 4, 196, 196]);  bmm_28 = None
        permute_186 = torch.ops.aten.permute.default(view_286, [0, 2, 3, 1]);  view_286 = None
        view_287 = torch.ops.aten.view.default(permute_186, [38416, 4]);  permute_186 = None
        permute_187 = torch.ops.aten.permute.default(arg261_1, [1, 0]);  arg261_1 = None
        mm_28 = torch.ops.aten.mm.default(view_287, permute_187);  view_287 = permute_187 = None
        add_129 = torch.ops.aten.add.Tensor(mm_28, arg262_1);  mm_28 = arg262_1 = None
        view_288 = torch.ops.aten.view.default(add_129, [1, 196, 196, 4]);  add_129 = None
        permute_188 = torch.ops.aten.permute.default(view_288, [0, 3, 1, 2]);  view_288 = None
        clone_57 = torch.ops.aten.clone.default(permute_188, memory_format = torch.contiguous_format);  permute_188 = None
        amax_14 = torch.ops.aten.amax.default(clone_57, [-1], True)
        sub_43 = torch.ops.aten.sub.Tensor(clone_57, amax_14);  clone_57 = amax_14 = None
        exp_14 = torch.ops.aten.exp.default(sub_43);  sub_43 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(exp_14, [-1], True)
        div_14 = torch.ops.aten.div.Tensor(exp_14, sum_15);  exp_14 = sum_15 = None
        permute_189 = torch.ops.aten.permute.default(div_14, [0, 2, 3, 1]);  div_14 = None
        view_289 = torch.ops.aten.view.default(permute_189, [38416, 4]);  permute_189 = None
        permute_190 = torch.ops.aten.permute.default(arg263_1, [1, 0]);  arg263_1 = None
        mm_29 = torch.ops.aten.mm.default(view_289, permute_190);  view_289 = permute_190 = None
        add_130 = torch.ops.aten.add.Tensor(mm_29, arg264_1);  mm_29 = arg264_1 = None
        view_290 = torch.ops.aten.view.default(add_130, [1, 196, 196, 4]);  add_130 = None
        permute_191 = torch.ops.aten.permute.default(view_290, [0, 3, 1, 2]);  view_290 = None
        expand_58 = torch.ops.aten.expand.default(permute_191, [1, 4, 196, 196]);  permute_191 = None
        view_291 = torch.ops.aten.view.default(expand_58, [4, 196, 196]);  expand_58 = None
        expand_59 = torch.ops.aten.expand.default(select_44, [1, 4, 196, 48]);  select_44 = None
        view_292 = torch.ops.aten.view.default(expand_59, [4, 196, 48]);  expand_59 = None
        bmm_29 = torch.ops.aten.bmm.default(view_291, view_292);  view_291 = view_292 = None
        view_293 = torch.ops.aten.view.default(bmm_29, [1, 4, 196, 48]);  bmm_29 = None
        permute_192 = torch.ops.aten.permute.default(view_293, [0, 2, 1, 3]);  view_293 = None
        clone_58 = torch.ops.aten.clone.default(permute_192, memory_format = torch.contiguous_format);  permute_192 = None
        view_294 = torch.ops.aten.view.default(clone_58, [1, 196, 192]);  clone_58 = None
        view_295 = torch.ops.aten.view.default(view_294, [196, 192]);  view_294 = None
        permute_193 = torch.ops.aten.permute.default(arg265_1, [1, 0]);  arg265_1 = None
        addmm_57 = torch.ops.aten.addmm.default(arg266_1, view_295, permute_193);  arg266_1 = view_295 = permute_193 = None
        view_296 = torch.ops.aten.view.default(addmm_57, [1, 196, 192]);  addmm_57 = None
        mul_143 = torch.ops.aten.mul.Tensor(arg256_1, view_296);  arg256_1 = view_296 = None
        add_131 = torch.ops.aten.add.Tensor(add_126, mul_143);  add_126 = mul_143 = None
        clone_59 = torch.ops.aten.clone.default(add_131, memory_format = torch.contiguous_format)
        var_mean_29 = torch.ops.aten.var_mean.correction(clone_59, [2], correction = 0, keepdim = True)
        getitem_58 = var_mean_29[0]
        getitem_59 = var_mean_29[1];  var_mean_29 = None
        add_132 = torch.ops.aten.add.Tensor(getitem_58, 1e-06);  getitem_58 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        sub_44 = torch.ops.aten.sub.Tensor(clone_59, getitem_59);  clone_59 = getitem_59 = None
        mul_144 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_29);  sub_44 = rsqrt_29 = None
        mul_145 = torch.ops.aten.mul.Tensor(mul_144, arg268_1);  mul_144 = arg268_1 = None
        add_133 = torch.ops.aten.add.Tensor(mul_145, arg269_1);  mul_145 = arg269_1 = None
        view_297 = torch.ops.aten.view.default(add_133, [196, 192]);  add_133 = None
        permute_194 = torch.ops.aten.permute.default(arg270_1, [1, 0]);  arg270_1 = None
        addmm_58 = torch.ops.aten.addmm.default(arg271_1, view_297, permute_194);  arg271_1 = view_297 = permute_194 = None
        view_298 = torch.ops.aten.view.default(addmm_58, [1, 196, 768]);  addmm_58 = None
        mul_146 = torch.ops.aten.mul.Tensor(view_298, 0.5)
        mul_147 = torch.ops.aten.mul.Tensor(view_298, 0.7071067811865476);  view_298 = None
        erf_14 = torch.ops.aten.erf.default(mul_147);  mul_147 = None
        add_134 = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_146, add_134);  mul_146 = add_134 = None
        view_299 = torch.ops.aten.view.default(mul_148, [196, 768]);  mul_148 = None
        permute_195 = torch.ops.aten.permute.default(arg272_1, [1, 0]);  arg272_1 = None
        addmm_59 = torch.ops.aten.addmm.default(arg273_1, view_299, permute_195);  arg273_1 = view_299 = permute_195 = None
        view_300 = torch.ops.aten.view.default(addmm_59, [1, 196, 192]);  addmm_59 = None
        mul_149 = torch.ops.aten.mul.Tensor(arg267_1, view_300);  arg267_1 = view_300 = None
        add_135 = torch.ops.aten.add.Tensor(add_131, mul_149);  add_131 = mul_149 = None
        clone_60 = torch.ops.aten.clone.default(add_135, memory_format = torch.contiguous_format)
        var_mean_30 = torch.ops.aten.var_mean.correction(clone_60, [2], correction = 0, keepdim = True)
        getitem_60 = var_mean_30[0]
        getitem_61 = var_mean_30[1];  var_mean_30 = None
        add_136 = torch.ops.aten.add.Tensor(getitem_60, 1e-06);  getitem_60 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        sub_45 = torch.ops.aten.sub.Tensor(clone_60, getitem_61);  clone_60 = getitem_61 = None
        mul_150 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_30);  sub_45 = rsqrt_30 = None
        mul_151 = torch.ops.aten.mul.Tensor(mul_150, arg275_1);  mul_150 = arg275_1 = None
        add_137 = torch.ops.aten.add.Tensor(mul_151, arg276_1);  mul_151 = arg276_1 = None
        view_301 = torch.ops.aten.view.default(add_137, [196, 192]);  add_137 = None
        permute_196 = torch.ops.aten.permute.default(arg277_1, [1, 0]);  arg277_1 = None
        addmm_60 = torch.ops.aten.addmm.default(arg278_1, view_301, permute_196);  arg278_1 = view_301 = permute_196 = None
        view_302 = torch.ops.aten.view.default(addmm_60, [1, 196, 576]);  addmm_60 = None
        view_303 = torch.ops.aten.view.default(view_302, [1, 196, 3, 4, 48]);  view_302 = None
        permute_197 = torch.ops.aten.permute.default(view_303, [2, 0, 3, 1, 4]);  view_303 = None
        select_45 = torch.ops.aten.select.int(permute_197, 0, 0)
        mul_152 = torch.ops.aten.mul.Tensor(select_45, 0.14433756729740643);  select_45 = None
        select_46 = torch.ops.aten.select.int(permute_197, 0, 1)
        select_47 = torch.ops.aten.select.int(permute_197, 0, 2);  permute_197 = None
        permute_198 = torch.ops.aten.permute.default(select_46, [0, 1, 3, 2]);  select_46 = None
        expand_60 = torch.ops.aten.expand.default(mul_152, [1, 4, 196, 48]);  mul_152 = None
        view_304 = torch.ops.aten.view.default(expand_60, [4, 196, 48]);  expand_60 = None
        expand_61 = torch.ops.aten.expand.default(permute_198, [1, 4, 48, 196]);  permute_198 = None
        view_305 = torch.ops.aten.view.default(expand_61, [4, 48, 196]);  expand_61 = None
        bmm_30 = torch.ops.aten.bmm.default(view_304, view_305);  view_304 = view_305 = None
        view_306 = torch.ops.aten.view.default(bmm_30, [1, 4, 196, 196]);  bmm_30 = None
        permute_199 = torch.ops.aten.permute.default(view_306, [0, 2, 3, 1]);  view_306 = None
        view_307 = torch.ops.aten.view.default(permute_199, [38416, 4]);  permute_199 = None
        permute_200 = torch.ops.aten.permute.default(arg279_1, [1, 0]);  arg279_1 = None
        mm_30 = torch.ops.aten.mm.default(view_307, permute_200);  view_307 = permute_200 = None
        add_138 = torch.ops.aten.add.Tensor(mm_30, arg280_1);  mm_30 = arg280_1 = None
        view_308 = torch.ops.aten.view.default(add_138, [1, 196, 196, 4]);  add_138 = None
        permute_201 = torch.ops.aten.permute.default(view_308, [0, 3, 1, 2]);  view_308 = None
        clone_61 = torch.ops.aten.clone.default(permute_201, memory_format = torch.contiguous_format);  permute_201 = None
        amax_15 = torch.ops.aten.amax.default(clone_61, [-1], True)
        sub_46 = torch.ops.aten.sub.Tensor(clone_61, amax_15);  clone_61 = amax_15 = None
        exp_15 = torch.ops.aten.exp.default(sub_46);  sub_46 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(exp_15, [-1], True)
        div_15 = torch.ops.aten.div.Tensor(exp_15, sum_16);  exp_15 = sum_16 = None
        permute_202 = torch.ops.aten.permute.default(div_15, [0, 2, 3, 1]);  div_15 = None
        view_309 = torch.ops.aten.view.default(permute_202, [38416, 4]);  permute_202 = None
        permute_203 = torch.ops.aten.permute.default(arg281_1, [1, 0]);  arg281_1 = None
        mm_31 = torch.ops.aten.mm.default(view_309, permute_203);  view_309 = permute_203 = None
        add_139 = torch.ops.aten.add.Tensor(mm_31, arg282_1);  mm_31 = arg282_1 = None
        view_310 = torch.ops.aten.view.default(add_139, [1, 196, 196, 4]);  add_139 = None
        permute_204 = torch.ops.aten.permute.default(view_310, [0, 3, 1, 2]);  view_310 = None
        expand_62 = torch.ops.aten.expand.default(permute_204, [1, 4, 196, 196]);  permute_204 = None
        view_311 = torch.ops.aten.view.default(expand_62, [4, 196, 196]);  expand_62 = None
        expand_63 = torch.ops.aten.expand.default(select_47, [1, 4, 196, 48]);  select_47 = None
        view_312 = torch.ops.aten.view.default(expand_63, [4, 196, 48]);  expand_63 = None
        bmm_31 = torch.ops.aten.bmm.default(view_311, view_312);  view_311 = view_312 = None
        view_313 = torch.ops.aten.view.default(bmm_31, [1, 4, 196, 48]);  bmm_31 = None
        permute_205 = torch.ops.aten.permute.default(view_313, [0, 2, 1, 3]);  view_313 = None
        clone_62 = torch.ops.aten.clone.default(permute_205, memory_format = torch.contiguous_format);  permute_205 = None
        view_314 = torch.ops.aten.view.default(clone_62, [1, 196, 192]);  clone_62 = None
        view_315 = torch.ops.aten.view.default(view_314, [196, 192]);  view_314 = None
        permute_206 = torch.ops.aten.permute.default(arg283_1, [1, 0]);  arg283_1 = None
        addmm_61 = torch.ops.aten.addmm.default(arg284_1, view_315, permute_206);  arg284_1 = view_315 = permute_206 = None
        view_316 = torch.ops.aten.view.default(addmm_61, [1, 196, 192]);  addmm_61 = None
        mul_153 = torch.ops.aten.mul.Tensor(arg274_1, view_316);  arg274_1 = view_316 = None
        add_140 = torch.ops.aten.add.Tensor(add_135, mul_153);  add_135 = mul_153 = None
        clone_63 = torch.ops.aten.clone.default(add_140, memory_format = torch.contiguous_format)
        var_mean_31 = torch.ops.aten.var_mean.correction(clone_63, [2], correction = 0, keepdim = True)
        getitem_62 = var_mean_31[0]
        getitem_63 = var_mean_31[1];  var_mean_31 = None
        add_141 = torch.ops.aten.add.Tensor(getitem_62, 1e-06);  getitem_62 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_141);  add_141 = None
        sub_47 = torch.ops.aten.sub.Tensor(clone_63, getitem_63);  clone_63 = getitem_63 = None
        mul_154 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_31);  sub_47 = rsqrt_31 = None
        mul_155 = torch.ops.aten.mul.Tensor(mul_154, arg286_1);  mul_154 = arg286_1 = None
        add_142 = torch.ops.aten.add.Tensor(mul_155, arg287_1);  mul_155 = arg287_1 = None
        view_317 = torch.ops.aten.view.default(add_142, [196, 192]);  add_142 = None
        permute_207 = torch.ops.aten.permute.default(arg288_1, [1, 0]);  arg288_1 = None
        addmm_62 = torch.ops.aten.addmm.default(arg289_1, view_317, permute_207);  arg289_1 = view_317 = permute_207 = None
        view_318 = torch.ops.aten.view.default(addmm_62, [1, 196, 768]);  addmm_62 = None
        mul_156 = torch.ops.aten.mul.Tensor(view_318, 0.5)
        mul_157 = torch.ops.aten.mul.Tensor(view_318, 0.7071067811865476);  view_318 = None
        erf_15 = torch.ops.aten.erf.default(mul_157);  mul_157 = None
        add_143 = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_158 = torch.ops.aten.mul.Tensor(mul_156, add_143);  mul_156 = add_143 = None
        view_319 = torch.ops.aten.view.default(mul_158, [196, 768]);  mul_158 = None
        permute_208 = torch.ops.aten.permute.default(arg290_1, [1, 0]);  arg290_1 = None
        addmm_63 = torch.ops.aten.addmm.default(arg291_1, view_319, permute_208);  arg291_1 = view_319 = permute_208 = None
        view_320 = torch.ops.aten.view.default(addmm_63, [1, 196, 192]);  addmm_63 = None
        mul_159 = torch.ops.aten.mul.Tensor(arg285_1, view_320);  arg285_1 = view_320 = None
        add_144 = torch.ops.aten.add.Tensor(add_140, mul_159);  add_140 = mul_159 = None
        clone_64 = torch.ops.aten.clone.default(add_144, memory_format = torch.contiguous_format)
        var_mean_32 = torch.ops.aten.var_mean.correction(clone_64, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_32[0]
        getitem_65 = var_mean_32[1];  var_mean_32 = None
        add_145 = torch.ops.aten.add.Tensor(getitem_64, 1e-06);  getitem_64 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_145);  add_145 = None
        sub_48 = torch.ops.aten.sub.Tensor(clone_64, getitem_65);  clone_64 = getitem_65 = None
        mul_160 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_32);  sub_48 = rsqrt_32 = None
        mul_161 = torch.ops.aten.mul.Tensor(mul_160, arg293_1);  mul_160 = arg293_1 = None
        add_146 = torch.ops.aten.add.Tensor(mul_161, arg294_1);  mul_161 = arg294_1 = None
        view_321 = torch.ops.aten.view.default(add_146, [196, 192]);  add_146 = None
        permute_209 = torch.ops.aten.permute.default(arg295_1, [1, 0]);  arg295_1 = None
        addmm_64 = torch.ops.aten.addmm.default(arg296_1, view_321, permute_209);  arg296_1 = view_321 = permute_209 = None
        view_322 = torch.ops.aten.view.default(addmm_64, [1, 196, 576]);  addmm_64 = None
        view_323 = torch.ops.aten.view.default(view_322, [1, 196, 3, 4, 48]);  view_322 = None
        permute_210 = torch.ops.aten.permute.default(view_323, [2, 0, 3, 1, 4]);  view_323 = None
        select_48 = torch.ops.aten.select.int(permute_210, 0, 0)
        mul_162 = torch.ops.aten.mul.Tensor(select_48, 0.14433756729740643);  select_48 = None
        select_49 = torch.ops.aten.select.int(permute_210, 0, 1)
        select_50 = torch.ops.aten.select.int(permute_210, 0, 2);  permute_210 = None
        permute_211 = torch.ops.aten.permute.default(select_49, [0, 1, 3, 2]);  select_49 = None
        expand_64 = torch.ops.aten.expand.default(mul_162, [1, 4, 196, 48]);  mul_162 = None
        view_324 = torch.ops.aten.view.default(expand_64, [4, 196, 48]);  expand_64 = None
        expand_65 = torch.ops.aten.expand.default(permute_211, [1, 4, 48, 196]);  permute_211 = None
        view_325 = torch.ops.aten.view.default(expand_65, [4, 48, 196]);  expand_65 = None
        bmm_32 = torch.ops.aten.bmm.default(view_324, view_325);  view_324 = view_325 = None
        view_326 = torch.ops.aten.view.default(bmm_32, [1, 4, 196, 196]);  bmm_32 = None
        permute_212 = torch.ops.aten.permute.default(view_326, [0, 2, 3, 1]);  view_326 = None
        view_327 = torch.ops.aten.view.default(permute_212, [38416, 4]);  permute_212 = None
        permute_213 = torch.ops.aten.permute.default(arg297_1, [1, 0]);  arg297_1 = None
        mm_32 = torch.ops.aten.mm.default(view_327, permute_213);  view_327 = permute_213 = None
        add_147 = torch.ops.aten.add.Tensor(mm_32, arg298_1);  mm_32 = arg298_1 = None
        view_328 = torch.ops.aten.view.default(add_147, [1, 196, 196, 4]);  add_147 = None
        permute_214 = torch.ops.aten.permute.default(view_328, [0, 3, 1, 2]);  view_328 = None
        clone_65 = torch.ops.aten.clone.default(permute_214, memory_format = torch.contiguous_format);  permute_214 = None
        amax_16 = torch.ops.aten.amax.default(clone_65, [-1], True)
        sub_49 = torch.ops.aten.sub.Tensor(clone_65, amax_16);  clone_65 = amax_16 = None
        exp_16 = torch.ops.aten.exp.default(sub_49);  sub_49 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(exp_16, [-1], True)
        div_16 = torch.ops.aten.div.Tensor(exp_16, sum_17);  exp_16 = sum_17 = None
        permute_215 = torch.ops.aten.permute.default(div_16, [0, 2, 3, 1]);  div_16 = None
        view_329 = torch.ops.aten.view.default(permute_215, [38416, 4]);  permute_215 = None
        permute_216 = torch.ops.aten.permute.default(arg299_1, [1, 0]);  arg299_1 = None
        mm_33 = torch.ops.aten.mm.default(view_329, permute_216);  view_329 = permute_216 = None
        add_148 = torch.ops.aten.add.Tensor(mm_33, arg300_1);  mm_33 = arg300_1 = None
        view_330 = torch.ops.aten.view.default(add_148, [1, 196, 196, 4]);  add_148 = None
        permute_217 = torch.ops.aten.permute.default(view_330, [0, 3, 1, 2]);  view_330 = None
        expand_66 = torch.ops.aten.expand.default(permute_217, [1, 4, 196, 196]);  permute_217 = None
        view_331 = torch.ops.aten.view.default(expand_66, [4, 196, 196]);  expand_66 = None
        expand_67 = torch.ops.aten.expand.default(select_50, [1, 4, 196, 48]);  select_50 = None
        view_332 = torch.ops.aten.view.default(expand_67, [4, 196, 48]);  expand_67 = None
        bmm_33 = torch.ops.aten.bmm.default(view_331, view_332);  view_331 = view_332 = None
        view_333 = torch.ops.aten.view.default(bmm_33, [1, 4, 196, 48]);  bmm_33 = None
        permute_218 = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None
        clone_66 = torch.ops.aten.clone.default(permute_218, memory_format = torch.contiguous_format);  permute_218 = None
        view_334 = torch.ops.aten.view.default(clone_66, [1, 196, 192]);  clone_66 = None
        view_335 = torch.ops.aten.view.default(view_334, [196, 192]);  view_334 = None
        permute_219 = torch.ops.aten.permute.default(arg301_1, [1, 0]);  arg301_1 = None
        addmm_65 = torch.ops.aten.addmm.default(arg302_1, view_335, permute_219);  arg302_1 = view_335 = permute_219 = None
        view_336 = torch.ops.aten.view.default(addmm_65, [1, 196, 192]);  addmm_65 = None
        mul_163 = torch.ops.aten.mul.Tensor(arg292_1, view_336);  arg292_1 = view_336 = None
        add_149 = torch.ops.aten.add.Tensor(add_144, mul_163);  add_144 = mul_163 = None
        clone_67 = torch.ops.aten.clone.default(add_149, memory_format = torch.contiguous_format)
        var_mean_33 = torch.ops.aten.var_mean.correction(clone_67, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_33[0]
        getitem_67 = var_mean_33[1];  var_mean_33 = None
        add_150 = torch.ops.aten.add.Tensor(getitem_66, 1e-06);  getitem_66 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        sub_50 = torch.ops.aten.sub.Tensor(clone_67, getitem_67);  clone_67 = getitem_67 = None
        mul_164 = torch.ops.aten.mul.Tensor(sub_50, rsqrt_33);  sub_50 = rsqrt_33 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_164, arg304_1);  mul_164 = arg304_1 = None
        add_151 = torch.ops.aten.add.Tensor(mul_165, arg305_1);  mul_165 = arg305_1 = None
        view_337 = torch.ops.aten.view.default(add_151, [196, 192]);  add_151 = None
        permute_220 = torch.ops.aten.permute.default(arg306_1, [1, 0]);  arg306_1 = None
        addmm_66 = torch.ops.aten.addmm.default(arg307_1, view_337, permute_220);  arg307_1 = view_337 = permute_220 = None
        view_338 = torch.ops.aten.view.default(addmm_66, [1, 196, 768]);  addmm_66 = None
        mul_166 = torch.ops.aten.mul.Tensor(view_338, 0.5)
        mul_167 = torch.ops.aten.mul.Tensor(view_338, 0.7071067811865476);  view_338 = None
        erf_16 = torch.ops.aten.erf.default(mul_167);  mul_167 = None
        add_152 = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_168 = torch.ops.aten.mul.Tensor(mul_166, add_152);  mul_166 = add_152 = None
        view_339 = torch.ops.aten.view.default(mul_168, [196, 768]);  mul_168 = None
        permute_221 = torch.ops.aten.permute.default(arg308_1, [1, 0]);  arg308_1 = None
        addmm_67 = torch.ops.aten.addmm.default(arg309_1, view_339, permute_221);  arg309_1 = view_339 = permute_221 = None
        view_340 = torch.ops.aten.view.default(addmm_67, [1, 196, 192]);  addmm_67 = None
        mul_169 = torch.ops.aten.mul.Tensor(arg303_1, view_340);  arg303_1 = view_340 = None
        add_153 = torch.ops.aten.add.Tensor(add_149, mul_169);  add_149 = mul_169 = None
        clone_68 = torch.ops.aten.clone.default(add_153, memory_format = torch.contiguous_format)
        var_mean_34 = torch.ops.aten.var_mean.correction(clone_68, [2], correction = 0, keepdim = True)
        getitem_68 = var_mean_34[0]
        getitem_69 = var_mean_34[1];  var_mean_34 = None
        add_154 = torch.ops.aten.add.Tensor(getitem_68, 1e-06);  getitem_68 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_154);  add_154 = None
        sub_51 = torch.ops.aten.sub.Tensor(clone_68, getitem_69);  clone_68 = getitem_69 = None
        mul_170 = torch.ops.aten.mul.Tensor(sub_51, rsqrt_34);  sub_51 = rsqrt_34 = None
        mul_171 = torch.ops.aten.mul.Tensor(mul_170, arg311_1);  mul_170 = arg311_1 = None
        add_155 = torch.ops.aten.add.Tensor(mul_171, arg312_1);  mul_171 = arg312_1 = None
        view_341 = torch.ops.aten.view.default(add_155, [196, 192]);  add_155 = None
        permute_222 = torch.ops.aten.permute.default(arg313_1, [1, 0]);  arg313_1 = None
        addmm_68 = torch.ops.aten.addmm.default(arg314_1, view_341, permute_222);  arg314_1 = view_341 = permute_222 = None
        view_342 = torch.ops.aten.view.default(addmm_68, [1, 196, 576]);  addmm_68 = None
        view_343 = torch.ops.aten.view.default(view_342, [1, 196, 3, 4, 48]);  view_342 = None
        permute_223 = torch.ops.aten.permute.default(view_343, [2, 0, 3, 1, 4]);  view_343 = None
        select_51 = torch.ops.aten.select.int(permute_223, 0, 0)
        mul_172 = torch.ops.aten.mul.Tensor(select_51, 0.14433756729740643);  select_51 = None
        select_52 = torch.ops.aten.select.int(permute_223, 0, 1)
        select_53 = torch.ops.aten.select.int(permute_223, 0, 2);  permute_223 = None
        permute_224 = torch.ops.aten.permute.default(select_52, [0, 1, 3, 2]);  select_52 = None
        expand_68 = torch.ops.aten.expand.default(mul_172, [1, 4, 196, 48]);  mul_172 = None
        view_344 = torch.ops.aten.view.default(expand_68, [4, 196, 48]);  expand_68 = None
        expand_69 = torch.ops.aten.expand.default(permute_224, [1, 4, 48, 196]);  permute_224 = None
        view_345 = torch.ops.aten.view.default(expand_69, [4, 48, 196]);  expand_69 = None
        bmm_34 = torch.ops.aten.bmm.default(view_344, view_345);  view_344 = view_345 = None
        view_346 = torch.ops.aten.view.default(bmm_34, [1, 4, 196, 196]);  bmm_34 = None
        permute_225 = torch.ops.aten.permute.default(view_346, [0, 2, 3, 1]);  view_346 = None
        view_347 = torch.ops.aten.view.default(permute_225, [38416, 4]);  permute_225 = None
        permute_226 = torch.ops.aten.permute.default(arg315_1, [1, 0]);  arg315_1 = None
        mm_34 = torch.ops.aten.mm.default(view_347, permute_226);  view_347 = permute_226 = None
        add_156 = torch.ops.aten.add.Tensor(mm_34, arg316_1);  mm_34 = arg316_1 = None
        view_348 = torch.ops.aten.view.default(add_156, [1, 196, 196, 4]);  add_156 = None
        permute_227 = torch.ops.aten.permute.default(view_348, [0, 3, 1, 2]);  view_348 = None
        clone_69 = torch.ops.aten.clone.default(permute_227, memory_format = torch.contiguous_format);  permute_227 = None
        amax_17 = torch.ops.aten.amax.default(clone_69, [-1], True)
        sub_52 = torch.ops.aten.sub.Tensor(clone_69, amax_17);  clone_69 = amax_17 = None
        exp_17 = torch.ops.aten.exp.default(sub_52);  sub_52 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(exp_17, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_17, sum_18);  exp_17 = sum_18 = None
        permute_228 = torch.ops.aten.permute.default(div_17, [0, 2, 3, 1]);  div_17 = None
        view_349 = torch.ops.aten.view.default(permute_228, [38416, 4]);  permute_228 = None
        permute_229 = torch.ops.aten.permute.default(arg317_1, [1, 0]);  arg317_1 = None
        mm_35 = torch.ops.aten.mm.default(view_349, permute_229);  view_349 = permute_229 = None
        add_157 = torch.ops.aten.add.Tensor(mm_35, arg318_1);  mm_35 = arg318_1 = None
        view_350 = torch.ops.aten.view.default(add_157, [1, 196, 196, 4]);  add_157 = None
        permute_230 = torch.ops.aten.permute.default(view_350, [0, 3, 1, 2]);  view_350 = None
        expand_70 = torch.ops.aten.expand.default(permute_230, [1, 4, 196, 196]);  permute_230 = None
        view_351 = torch.ops.aten.view.default(expand_70, [4, 196, 196]);  expand_70 = None
        expand_71 = torch.ops.aten.expand.default(select_53, [1, 4, 196, 48]);  select_53 = None
        view_352 = torch.ops.aten.view.default(expand_71, [4, 196, 48]);  expand_71 = None
        bmm_35 = torch.ops.aten.bmm.default(view_351, view_352);  view_351 = view_352 = None
        view_353 = torch.ops.aten.view.default(bmm_35, [1, 4, 196, 48]);  bmm_35 = None
        permute_231 = torch.ops.aten.permute.default(view_353, [0, 2, 1, 3]);  view_353 = None
        clone_70 = torch.ops.aten.clone.default(permute_231, memory_format = torch.contiguous_format);  permute_231 = None
        view_354 = torch.ops.aten.view.default(clone_70, [1, 196, 192]);  clone_70 = None
        view_355 = torch.ops.aten.view.default(view_354, [196, 192]);  view_354 = None
        permute_232 = torch.ops.aten.permute.default(arg319_1, [1, 0]);  arg319_1 = None
        addmm_69 = torch.ops.aten.addmm.default(arg320_1, view_355, permute_232);  arg320_1 = view_355 = permute_232 = None
        view_356 = torch.ops.aten.view.default(addmm_69, [1, 196, 192]);  addmm_69 = None
        mul_173 = torch.ops.aten.mul.Tensor(arg310_1, view_356);  arg310_1 = view_356 = None
        add_158 = torch.ops.aten.add.Tensor(add_153, mul_173);  add_153 = mul_173 = None
        clone_71 = torch.ops.aten.clone.default(add_158, memory_format = torch.contiguous_format)
        var_mean_35 = torch.ops.aten.var_mean.correction(clone_71, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_35[0]
        getitem_71 = var_mean_35[1];  var_mean_35 = None
        add_159 = torch.ops.aten.add.Tensor(getitem_70, 1e-06);  getitem_70 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        sub_53 = torch.ops.aten.sub.Tensor(clone_71, getitem_71);  clone_71 = getitem_71 = None
        mul_174 = torch.ops.aten.mul.Tensor(sub_53, rsqrt_35);  sub_53 = rsqrt_35 = None
        mul_175 = torch.ops.aten.mul.Tensor(mul_174, arg322_1);  mul_174 = arg322_1 = None
        add_160 = torch.ops.aten.add.Tensor(mul_175, arg323_1);  mul_175 = arg323_1 = None
        view_357 = torch.ops.aten.view.default(add_160, [196, 192]);  add_160 = None
        permute_233 = torch.ops.aten.permute.default(arg324_1, [1, 0]);  arg324_1 = None
        addmm_70 = torch.ops.aten.addmm.default(arg325_1, view_357, permute_233);  arg325_1 = view_357 = permute_233 = None
        view_358 = torch.ops.aten.view.default(addmm_70, [1, 196, 768]);  addmm_70 = None
        mul_176 = torch.ops.aten.mul.Tensor(view_358, 0.5)
        mul_177 = torch.ops.aten.mul.Tensor(view_358, 0.7071067811865476);  view_358 = None
        erf_17 = torch.ops.aten.erf.default(mul_177);  mul_177 = None
        add_161 = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_178 = torch.ops.aten.mul.Tensor(mul_176, add_161);  mul_176 = add_161 = None
        view_359 = torch.ops.aten.view.default(mul_178, [196, 768]);  mul_178 = None
        permute_234 = torch.ops.aten.permute.default(arg326_1, [1, 0]);  arg326_1 = None
        addmm_71 = torch.ops.aten.addmm.default(arg327_1, view_359, permute_234);  arg327_1 = view_359 = permute_234 = None
        view_360 = torch.ops.aten.view.default(addmm_71, [1, 196, 192]);  addmm_71 = None
        mul_179 = torch.ops.aten.mul.Tensor(arg321_1, view_360);  arg321_1 = view_360 = None
        add_162 = torch.ops.aten.add.Tensor(add_158, mul_179);  add_158 = mul_179 = None
        clone_72 = torch.ops.aten.clone.default(add_162, memory_format = torch.contiguous_format)
        var_mean_36 = torch.ops.aten.var_mean.correction(clone_72, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_36[0]
        getitem_73 = var_mean_36[1];  var_mean_36 = None
        add_163 = torch.ops.aten.add.Tensor(getitem_72, 1e-06);  getitem_72 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
        sub_54 = torch.ops.aten.sub.Tensor(clone_72, getitem_73);  clone_72 = getitem_73 = None
        mul_180 = torch.ops.aten.mul.Tensor(sub_54, rsqrt_36);  sub_54 = rsqrt_36 = None
        mul_181 = torch.ops.aten.mul.Tensor(mul_180, arg329_1);  mul_180 = arg329_1 = None
        add_164 = torch.ops.aten.add.Tensor(mul_181, arg330_1);  mul_181 = arg330_1 = None
        view_361 = torch.ops.aten.view.default(add_164, [196, 192]);  add_164 = None
        permute_235 = torch.ops.aten.permute.default(arg331_1, [1, 0]);  arg331_1 = None
        addmm_72 = torch.ops.aten.addmm.default(arg332_1, view_361, permute_235);  arg332_1 = view_361 = permute_235 = None
        view_362 = torch.ops.aten.view.default(addmm_72, [1, 196, 576]);  addmm_72 = None
        view_363 = torch.ops.aten.view.default(view_362, [1, 196, 3, 4, 48]);  view_362 = None
        permute_236 = torch.ops.aten.permute.default(view_363, [2, 0, 3, 1, 4]);  view_363 = None
        select_54 = torch.ops.aten.select.int(permute_236, 0, 0)
        mul_182 = torch.ops.aten.mul.Tensor(select_54, 0.14433756729740643);  select_54 = None
        select_55 = torch.ops.aten.select.int(permute_236, 0, 1)
        select_56 = torch.ops.aten.select.int(permute_236, 0, 2);  permute_236 = None
        permute_237 = torch.ops.aten.permute.default(select_55, [0, 1, 3, 2]);  select_55 = None
        expand_72 = torch.ops.aten.expand.default(mul_182, [1, 4, 196, 48]);  mul_182 = None
        view_364 = torch.ops.aten.view.default(expand_72, [4, 196, 48]);  expand_72 = None
        expand_73 = torch.ops.aten.expand.default(permute_237, [1, 4, 48, 196]);  permute_237 = None
        view_365 = torch.ops.aten.view.default(expand_73, [4, 48, 196]);  expand_73 = None
        bmm_36 = torch.ops.aten.bmm.default(view_364, view_365);  view_364 = view_365 = None
        view_366 = torch.ops.aten.view.default(bmm_36, [1, 4, 196, 196]);  bmm_36 = None
        permute_238 = torch.ops.aten.permute.default(view_366, [0, 2, 3, 1]);  view_366 = None
        view_367 = torch.ops.aten.view.default(permute_238, [38416, 4]);  permute_238 = None
        permute_239 = torch.ops.aten.permute.default(arg333_1, [1, 0]);  arg333_1 = None
        mm_36 = torch.ops.aten.mm.default(view_367, permute_239);  view_367 = permute_239 = None
        add_165 = torch.ops.aten.add.Tensor(mm_36, arg334_1);  mm_36 = arg334_1 = None
        view_368 = torch.ops.aten.view.default(add_165, [1, 196, 196, 4]);  add_165 = None
        permute_240 = torch.ops.aten.permute.default(view_368, [0, 3, 1, 2]);  view_368 = None
        clone_73 = torch.ops.aten.clone.default(permute_240, memory_format = torch.contiguous_format);  permute_240 = None
        amax_18 = torch.ops.aten.amax.default(clone_73, [-1], True)
        sub_55 = torch.ops.aten.sub.Tensor(clone_73, amax_18);  clone_73 = amax_18 = None
        exp_18 = torch.ops.aten.exp.default(sub_55);  sub_55 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(exp_18, [-1], True)
        div_18 = torch.ops.aten.div.Tensor(exp_18, sum_19);  exp_18 = sum_19 = None
        permute_241 = torch.ops.aten.permute.default(div_18, [0, 2, 3, 1]);  div_18 = None
        view_369 = torch.ops.aten.view.default(permute_241, [38416, 4]);  permute_241 = None
        permute_242 = torch.ops.aten.permute.default(arg335_1, [1, 0]);  arg335_1 = None
        mm_37 = torch.ops.aten.mm.default(view_369, permute_242);  view_369 = permute_242 = None
        add_166 = torch.ops.aten.add.Tensor(mm_37, arg336_1);  mm_37 = arg336_1 = None
        view_370 = torch.ops.aten.view.default(add_166, [1, 196, 196, 4]);  add_166 = None
        permute_243 = torch.ops.aten.permute.default(view_370, [0, 3, 1, 2]);  view_370 = None
        expand_74 = torch.ops.aten.expand.default(permute_243, [1, 4, 196, 196]);  permute_243 = None
        view_371 = torch.ops.aten.view.default(expand_74, [4, 196, 196]);  expand_74 = None
        expand_75 = torch.ops.aten.expand.default(select_56, [1, 4, 196, 48]);  select_56 = None
        view_372 = torch.ops.aten.view.default(expand_75, [4, 196, 48]);  expand_75 = None
        bmm_37 = torch.ops.aten.bmm.default(view_371, view_372);  view_371 = view_372 = None
        view_373 = torch.ops.aten.view.default(bmm_37, [1, 4, 196, 48]);  bmm_37 = None
        permute_244 = torch.ops.aten.permute.default(view_373, [0, 2, 1, 3]);  view_373 = None
        clone_74 = torch.ops.aten.clone.default(permute_244, memory_format = torch.contiguous_format);  permute_244 = None
        view_374 = torch.ops.aten.view.default(clone_74, [1, 196, 192]);  clone_74 = None
        view_375 = torch.ops.aten.view.default(view_374, [196, 192]);  view_374 = None
        permute_245 = torch.ops.aten.permute.default(arg337_1, [1, 0]);  arg337_1 = None
        addmm_73 = torch.ops.aten.addmm.default(arg338_1, view_375, permute_245);  arg338_1 = view_375 = permute_245 = None
        view_376 = torch.ops.aten.view.default(addmm_73, [1, 196, 192]);  addmm_73 = None
        mul_183 = torch.ops.aten.mul.Tensor(arg328_1, view_376);  arg328_1 = view_376 = None
        add_167 = torch.ops.aten.add.Tensor(add_162, mul_183);  add_162 = mul_183 = None
        clone_75 = torch.ops.aten.clone.default(add_167, memory_format = torch.contiguous_format)
        var_mean_37 = torch.ops.aten.var_mean.correction(clone_75, [2], correction = 0, keepdim = True)
        getitem_74 = var_mean_37[0]
        getitem_75 = var_mean_37[1];  var_mean_37 = None
        add_168 = torch.ops.aten.add.Tensor(getitem_74, 1e-06);  getitem_74 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        sub_56 = torch.ops.aten.sub.Tensor(clone_75, getitem_75);  clone_75 = getitem_75 = None
        mul_184 = torch.ops.aten.mul.Tensor(sub_56, rsqrt_37);  sub_56 = rsqrt_37 = None
        mul_185 = torch.ops.aten.mul.Tensor(mul_184, arg340_1);  mul_184 = arg340_1 = None
        add_169 = torch.ops.aten.add.Tensor(mul_185, arg341_1);  mul_185 = arg341_1 = None
        view_377 = torch.ops.aten.view.default(add_169, [196, 192]);  add_169 = None
        permute_246 = torch.ops.aten.permute.default(arg342_1, [1, 0]);  arg342_1 = None
        addmm_74 = torch.ops.aten.addmm.default(arg343_1, view_377, permute_246);  arg343_1 = view_377 = permute_246 = None
        view_378 = torch.ops.aten.view.default(addmm_74, [1, 196, 768]);  addmm_74 = None
        mul_186 = torch.ops.aten.mul.Tensor(view_378, 0.5)
        mul_187 = torch.ops.aten.mul.Tensor(view_378, 0.7071067811865476);  view_378 = None
        erf_18 = torch.ops.aten.erf.default(mul_187);  mul_187 = None
        add_170 = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_188 = torch.ops.aten.mul.Tensor(mul_186, add_170);  mul_186 = add_170 = None
        view_379 = torch.ops.aten.view.default(mul_188, [196, 768]);  mul_188 = None
        permute_247 = torch.ops.aten.permute.default(arg344_1, [1, 0]);  arg344_1 = None
        addmm_75 = torch.ops.aten.addmm.default(arg345_1, view_379, permute_247);  arg345_1 = view_379 = permute_247 = None
        view_380 = torch.ops.aten.view.default(addmm_75, [1, 196, 192]);  addmm_75 = None
        mul_189 = torch.ops.aten.mul.Tensor(arg339_1, view_380);  arg339_1 = view_380 = None
        add_171 = torch.ops.aten.add.Tensor(add_167, mul_189);  add_167 = mul_189 = None
        clone_76 = torch.ops.aten.clone.default(add_171, memory_format = torch.contiguous_format)
        var_mean_38 = torch.ops.aten.var_mean.correction(clone_76, [2], correction = 0, keepdim = True)
        getitem_76 = var_mean_38[0]
        getitem_77 = var_mean_38[1];  var_mean_38 = None
        add_172 = torch.ops.aten.add.Tensor(getitem_76, 1e-06);  getitem_76 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
        sub_57 = torch.ops.aten.sub.Tensor(clone_76, getitem_77);  clone_76 = getitem_77 = None
        mul_190 = torch.ops.aten.mul.Tensor(sub_57, rsqrt_38);  sub_57 = rsqrt_38 = None
        mul_191 = torch.ops.aten.mul.Tensor(mul_190, arg347_1);  mul_190 = arg347_1 = None
        add_173 = torch.ops.aten.add.Tensor(mul_191, arg348_1);  mul_191 = arg348_1 = None
        view_381 = torch.ops.aten.view.default(add_173, [196, 192]);  add_173 = None
        permute_248 = torch.ops.aten.permute.default(arg349_1, [1, 0]);  arg349_1 = None
        addmm_76 = torch.ops.aten.addmm.default(arg350_1, view_381, permute_248);  arg350_1 = view_381 = permute_248 = None
        view_382 = torch.ops.aten.view.default(addmm_76, [1, 196, 576]);  addmm_76 = None
        view_383 = torch.ops.aten.view.default(view_382, [1, 196, 3, 4, 48]);  view_382 = None
        permute_249 = torch.ops.aten.permute.default(view_383, [2, 0, 3, 1, 4]);  view_383 = None
        select_57 = torch.ops.aten.select.int(permute_249, 0, 0)
        mul_192 = torch.ops.aten.mul.Tensor(select_57, 0.14433756729740643);  select_57 = None
        select_58 = torch.ops.aten.select.int(permute_249, 0, 1)
        select_59 = torch.ops.aten.select.int(permute_249, 0, 2);  permute_249 = None
        permute_250 = torch.ops.aten.permute.default(select_58, [0, 1, 3, 2]);  select_58 = None
        expand_76 = torch.ops.aten.expand.default(mul_192, [1, 4, 196, 48]);  mul_192 = None
        view_384 = torch.ops.aten.view.default(expand_76, [4, 196, 48]);  expand_76 = None
        expand_77 = torch.ops.aten.expand.default(permute_250, [1, 4, 48, 196]);  permute_250 = None
        view_385 = torch.ops.aten.view.default(expand_77, [4, 48, 196]);  expand_77 = None
        bmm_38 = torch.ops.aten.bmm.default(view_384, view_385);  view_384 = view_385 = None
        view_386 = torch.ops.aten.view.default(bmm_38, [1, 4, 196, 196]);  bmm_38 = None
        permute_251 = torch.ops.aten.permute.default(view_386, [0, 2, 3, 1]);  view_386 = None
        view_387 = torch.ops.aten.view.default(permute_251, [38416, 4]);  permute_251 = None
        permute_252 = torch.ops.aten.permute.default(arg351_1, [1, 0]);  arg351_1 = None
        mm_38 = torch.ops.aten.mm.default(view_387, permute_252);  view_387 = permute_252 = None
        add_174 = torch.ops.aten.add.Tensor(mm_38, arg352_1);  mm_38 = arg352_1 = None
        view_388 = torch.ops.aten.view.default(add_174, [1, 196, 196, 4]);  add_174 = None
        permute_253 = torch.ops.aten.permute.default(view_388, [0, 3, 1, 2]);  view_388 = None
        clone_77 = torch.ops.aten.clone.default(permute_253, memory_format = torch.contiguous_format);  permute_253 = None
        amax_19 = torch.ops.aten.amax.default(clone_77, [-1], True)
        sub_58 = torch.ops.aten.sub.Tensor(clone_77, amax_19);  clone_77 = amax_19 = None
        exp_19 = torch.ops.aten.exp.default(sub_58);  sub_58 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(exp_19, [-1], True)
        div_19 = torch.ops.aten.div.Tensor(exp_19, sum_20);  exp_19 = sum_20 = None
        permute_254 = torch.ops.aten.permute.default(div_19, [0, 2, 3, 1]);  div_19 = None
        view_389 = torch.ops.aten.view.default(permute_254, [38416, 4]);  permute_254 = None
        permute_255 = torch.ops.aten.permute.default(arg353_1, [1, 0]);  arg353_1 = None
        mm_39 = torch.ops.aten.mm.default(view_389, permute_255);  view_389 = permute_255 = None
        add_175 = torch.ops.aten.add.Tensor(mm_39, arg354_1);  mm_39 = arg354_1 = None
        view_390 = torch.ops.aten.view.default(add_175, [1, 196, 196, 4]);  add_175 = None
        permute_256 = torch.ops.aten.permute.default(view_390, [0, 3, 1, 2]);  view_390 = None
        expand_78 = torch.ops.aten.expand.default(permute_256, [1, 4, 196, 196]);  permute_256 = None
        view_391 = torch.ops.aten.view.default(expand_78, [4, 196, 196]);  expand_78 = None
        expand_79 = torch.ops.aten.expand.default(select_59, [1, 4, 196, 48]);  select_59 = None
        view_392 = torch.ops.aten.view.default(expand_79, [4, 196, 48]);  expand_79 = None
        bmm_39 = torch.ops.aten.bmm.default(view_391, view_392);  view_391 = view_392 = None
        view_393 = torch.ops.aten.view.default(bmm_39, [1, 4, 196, 48]);  bmm_39 = None
        permute_257 = torch.ops.aten.permute.default(view_393, [0, 2, 1, 3]);  view_393 = None
        clone_78 = torch.ops.aten.clone.default(permute_257, memory_format = torch.contiguous_format);  permute_257 = None
        view_394 = torch.ops.aten.view.default(clone_78, [1, 196, 192]);  clone_78 = None
        view_395 = torch.ops.aten.view.default(view_394, [196, 192]);  view_394 = None
        permute_258 = torch.ops.aten.permute.default(arg355_1, [1, 0]);  arg355_1 = None
        addmm_77 = torch.ops.aten.addmm.default(arg356_1, view_395, permute_258);  arg356_1 = view_395 = permute_258 = None
        view_396 = torch.ops.aten.view.default(addmm_77, [1, 196, 192]);  addmm_77 = None
        mul_193 = torch.ops.aten.mul.Tensor(arg346_1, view_396);  arg346_1 = view_396 = None
        add_176 = torch.ops.aten.add.Tensor(add_171, mul_193);  add_171 = mul_193 = None
        clone_79 = torch.ops.aten.clone.default(add_176, memory_format = torch.contiguous_format)
        var_mean_39 = torch.ops.aten.var_mean.correction(clone_79, [2], correction = 0, keepdim = True)
        getitem_78 = var_mean_39[0]
        getitem_79 = var_mean_39[1];  var_mean_39 = None
        add_177 = torch.ops.aten.add.Tensor(getitem_78, 1e-06);  getitem_78 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_177);  add_177 = None
        sub_59 = torch.ops.aten.sub.Tensor(clone_79, getitem_79);  clone_79 = getitem_79 = None
        mul_194 = torch.ops.aten.mul.Tensor(sub_59, rsqrt_39);  sub_59 = rsqrt_39 = None
        mul_195 = torch.ops.aten.mul.Tensor(mul_194, arg358_1);  mul_194 = arg358_1 = None
        add_178 = torch.ops.aten.add.Tensor(mul_195, arg359_1);  mul_195 = arg359_1 = None
        view_397 = torch.ops.aten.view.default(add_178, [196, 192]);  add_178 = None
        permute_259 = torch.ops.aten.permute.default(arg360_1, [1, 0]);  arg360_1 = None
        addmm_78 = torch.ops.aten.addmm.default(arg361_1, view_397, permute_259);  arg361_1 = view_397 = permute_259 = None
        view_398 = torch.ops.aten.view.default(addmm_78, [1, 196, 768]);  addmm_78 = None
        mul_196 = torch.ops.aten.mul.Tensor(view_398, 0.5)
        mul_197 = torch.ops.aten.mul.Tensor(view_398, 0.7071067811865476);  view_398 = None
        erf_19 = torch.ops.aten.erf.default(mul_197);  mul_197 = None
        add_179 = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_198 = torch.ops.aten.mul.Tensor(mul_196, add_179);  mul_196 = add_179 = None
        view_399 = torch.ops.aten.view.default(mul_198, [196, 768]);  mul_198 = None
        permute_260 = torch.ops.aten.permute.default(arg362_1, [1, 0]);  arg362_1 = None
        addmm_79 = torch.ops.aten.addmm.default(arg363_1, view_399, permute_260);  arg363_1 = view_399 = permute_260 = None
        view_400 = torch.ops.aten.view.default(addmm_79, [1, 196, 192]);  addmm_79 = None
        mul_199 = torch.ops.aten.mul.Tensor(arg357_1, view_400);  arg357_1 = view_400 = None
        add_180 = torch.ops.aten.add.Tensor(add_176, mul_199);  add_176 = mul_199 = None
        clone_80 = torch.ops.aten.clone.default(add_180, memory_format = torch.contiguous_format)
        var_mean_40 = torch.ops.aten.var_mean.correction(clone_80, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_40[0]
        getitem_81 = var_mean_40[1];  var_mean_40 = None
        add_181 = torch.ops.aten.add.Tensor(getitem_80, 1e-06);  getitem_80 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        sub_60 = torch.ops.aten.sub.Tensor(clone_80, getitem_81);  clone_80 = getitem_81 = None
        mul_200 = torch.ops.aten.mul.Tensor(sub_60, rsqrt_40);  sub_60 = rsqrt_40 = None
        mul_201 = torch.ops.aten.mul.Tensor(mul_200, arg365_1);  mul_200 = arg365_1 = None
        add_182 = torch.ops.aten.add.Tensor(mul_201, arg366_1);  mul_201 = arg366_1 = None
        view_401 = torch.ops.aten.view.default(add_182, [196, 192]);  add_182 = None
        permute_261 = torch.ops.aten.permute.default(arg367_1, [1, 0]);  arg367_1 = None
        addmm_80 = torch.ops.aten.addmm.default(arg368_1, view_401, permute_261);  arg368_1 = view_401 = permute_261 = None
        view_402 = torch.ops.aten.view.default(addmm_80, [1, 196, 576]);  addmm_80 = None
        view_403 = torch.ops.aten.view.default(view_402, [1, 196, 3, 4, 48]);  view_402 = None
        permute_262 = torch.ops.aten.permute.default(view_403, [2, 0, 3, 1, 4]);  view_403 = None
        select_60 = torch.ops.aten.select.int(permute_262, 0, 0)
        mul_202 = torch.ops.aten.mul.Tensor(select_60, 0.14433756729740643);  select_60 = None
        select_61 = torch.ops.aten.select.int(permute_262, 0, 1)
        select_62 = torch.ops.aten.select.int(permute_262, 0, 2);  permute_262 = None
        permute_263 = torch.ops.aten.permute.default(select_61, [0, 1, 3, 2]);  select_61 = None
        expand_80 = torch.ops.aten.expand.default(mul_202, [1, 4, 196, 48]);  mul_202 = None
        view_404 = torch.ops.aten.view.default(expand_80, [4, 196, 48]);  expand_80 = None
        expand_81 = torch.ops.aten.expand.default(permute_263, [1, 4, 48, 196]);  permute_263 = None
        view_405 = torch.ops.aten.view.default(expand_81, [4, 48, 196]);  expand_81 = None
        bmm_40 = torch.ops.aten.bmm.default(view_404, view_405);  view_404 = view_405 = None
        view_406 = torch.ops.aten.view.default(bmm_40, [1, 4, 196, 196]);  bmm_40 = None
        permute_264 = torch.ops.aten.permute.default(view_406, [0, 2, 3, 1]);  view_406 = None
        view_407 = torch.ops.aten.view.default(permute_264, [38416, 4]);  permute_264 = None
        permute_265 = torch.ops.aten.permute.default(arg369_1, [1, 0]);  arg369_1 = None
        mm_40 = torch.ops.aten.mm.default(view_407, permute_265);  view_407 = permute_265 = None
        add_183 = torch.ops.aten.add.Tensor(mm_40, arg370_1);  mm_40 = arg370_1 = None
        view_408 = torch.ops.aten.view.default(add_183, [1, 196, 196, 4]);  add_183 = None
        permute_266 = torch.ops.aten.permute.default(view_408, [0, 3, 1, 2]);  view_408 = None
        clone_81 = torch.ops.aten.clone.default(permute_266, memory_format = torch.contiguous_format);  permute_266 = None
        amax_20 = torch.ops.aten.amax.default(clone_81, [-1], True)
        sub_61 = torch.ops.aten.sub.Tensor(clone_81, amax_20);  clone_81 = amax_20 = None
        exp_20 = torch.ops.aten.exp.default(sub_61);  sub_61 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(exp_20, [-1], True)
        div_20 = torch.ops.aten.div.Tensor(exp_20, sum_21);  exp_20 = sum_21 = None
        permute_267 = torch.ops.aten.permute.default(div_20, [0, 2, 3, 1]);  div_20 = None
        view_409 = torch.ops.aten.view.default(permute_267, [38416, 4]);  permute_267 = None
        permute_268 = torch.ops.aten.permute.default(arg371_1, [1, 0]);  arg371_1 = None
        mm_41 = torch.ops.aten.mm.default(view_409, permute_268);  view_409 = permute_268 = None
        add_184 = torch.ops.aten.add.Tensor(mm_41, arg372_1);  mm_41 = arg372_1 = None
        view_410 = torch.ops.aten.view.default(add_184, [1, 196, 196, 4]);  add_184 = None
        permute_269 = torch.ops.aten.permute.default(view_410, [0, 3, 1, 2]);  view_410 = None
        expand_82 = torch.ops.aten.expand.default(permute_269, [1, 4, 196, 196]);  permute_269 = None
        view_411 = torch.ops.aten.view.default(expand_82, [4, 196, 196]);  expand_82 = None
        expand_83 = torch.ops.aten.expand.default(select_62, [1, 4, 196, 48]);  select_62 = None
        view_412 = torch.ops.aten.view.default(expand_83, [4, 196, 48]);  expand_83 = None
        bmm_41 = torch.ops.aten.bmm.default(view_411, view_412);  view_411 = view_412 = None
        view_413 = torch.ops.aten.view.default(bmm_41, [1, 4, 196, 48]);  bmm_41 = None
        permute_270 = torch.ops.aten.permute.default(view_413, [0, 2, 1, 3]);  view_413 = None
        clone_82 = torch.ops.aten.clone.default(permute_270, memory_format = torch.contiguous_format);  permute_270 = None
        view_414 = torch.ops.aten.view.default(clone_82, [1, 196, 192]);  clone_82 = None
        view_415 = torch.ops.aten.view.default(view_414, [196, 192]);  view_414 = None
        permute_271 = torch.ops.aten.permute.default(arg373_1, [1, 0]);  arg373_1 = None
        addmm_81 = torch.ops.aten.addmm.default(arg374_1, view_415, permute_271);  arg374_1 = view_415 = permute_271 = None
        view_416 = torch.ops.aten.view.default(addmm_81, [1, 196, 192]);  addmm_81 = None
        mul_203 = torch.ops.aten.mul.Tensor(arg364_1, view_416);  arg364_1 = view_416 = None
        add_185 = torch.ops.aten.add.Tensor(add_180, mul_203);  add_180 = mul_203 = None
        clone_83 = torch.ops.aten.clone.default(add_185, memory_format = torch.contiguous_format)
        var_mean_41 = torch.ops.aten.var_mean.correction(clone_83, [2], correction = 0, keepdim = True)
        getitem_82 = var_mean_41[0]
        getitem_83 = var_mean_41[1];  var_mean_41 = None
        add_186 = torch.ops.aten.add.Tensor(getitem_82, 1e-06);  getitem_82 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_186);  add_186 = None
        sub_62 = torch.ops.aten.sub.Tensor(clone_83, getitem_83);  clone_83 = getitem_83 = None
        mul_204 = torch.ops.aten.mul.Tensor(sub_62, rsqrt_41);  sub_62 = rsqrt_41 = None
        mul_205 = torch.ops.aten.mul.Tensor(mul_204, arg376_1);  mul_204 = arg376_1 = None
        add_187 = torch.ops.aten.add.Tensor(mul_205, arg377_1);  mul_205 = arg377_1 = None
        view_417 = torch.ops.aten.view.default(add_187, [196, 192]);  add_187 = None
        permute_272 = torch.ops.aten.permute.default(arg378_1, [1, 0]);  arg378_1 = None
        addmm_82 = torch.ops.aten.addmm.default(arg379_1, view_417, permute_272);  arg379_1 = view_417 = permute_272 = None
        view_418 = torch.ops.aten.view.default(addmm_82, [1, 196, 768]);  addmm_82 = None
        mul_206 = torch.ops.aten.mul.Tensor(view_418, 0.5)
        mul_207 = torch.ops.aten.mul.Tensor(view_418, 0.7071067811865476);  view_418 = None
        erf_20 = torch.ops.aten.erf.default(mul_207);  mul_207 = None
        add_188 = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_208 = torch.ops.aten.mul.Tensor(mul_206, add_188);  mul_206 = add_188 = None
        view_419 = torch.ops.aten.view.default(mul_208, [196, 768]);  mul_208 = None
        permute_273 = torch.ops.aten.permute.default(arg380_1, [1, 0]);  arg380_1 = None
        addmm_83 = torch.ops.aten.addmm.default(arg381_1, view_419, permute_273);  arg381_1 = view_419 = permute_273 = None
        view_420 = torch.ops.aten.view.default(addmm_83, [1, 196, 192]);  addmm_83 = None
        mul_209 = torch.ops.aten.mul.Tensor(arg375_1, view_420);  arg375_1 = view_420 = None
        add_189 = torch.ops.aten.add.Tensor(add_185, mul_209);  add_185 = mul_209 = None
        clone_84 = torch.ops.aten.clone.default(add_189, memory_format = torch.contiguous_format)
        var_mean_42 = torch.ops.aten.var_mean.correction(clone_84, [2], correction = 0, keepdim = True)
        getitem_84 = var_mean_42[0]
        getitem_85 = var_mean_42[1];  var_mean_42 = None
        add_190 = torch.ops.aten.add.Tensor(getitem_84, 1e-06);  getitem_84 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_190);  add_190 = None
        sub_63 = torch.ops.aten.sub.Tensor(clone_84, getitem_85);  clone_84 = getitem_85 = None
        mul_210 = torch.ops.aten.mul.Tensor(sub_63, rsqrt_42);  sub_63 = rsqrt_42 = None
        mul_211 = torch.ops.aten.mul.Tensor(mul_210, arg383_1);  mul_210 = arg383_1 = None
        add_191 = torch.ops.aten.add.Tensor(mul_211, arg384_1);  mul_211 = arg384_1 = None
        view_421 = torch.ops.aten.view.default(add_191, [196, 192]);  add_191 = None
        permute_274 = torch.ops.aten.permute.default(arg385_1, [1, 0]);  arg385_1 = None
        addmm_84 = torch.ops.aten.addmm.default(arg386_1, view_421, permute_274);  arg386_1 = view_421 = permute_274 = None
        view_422 = torch.ops.aten.view.default(addmm_84, [1, 196, 576]);  addmm_84 = None
        view_423 = torch.ops.aten.view.default(view_422, [1, 196, 3, 4, 48]);  view_422 = None
        permute_275 = torch.ops.aten.permute.default(view_423, [2, 0, 3, 1, 4]);  view_423 = None
        select_63 = torch.ops.aten.select.int(permute_275, 0, 0)
        mul_212 = torch.ops.aten.mul.Tensor(select_63, 0.14433756729740643);  select_63 = None
        select_64 = torch.ops.aten.select.int(permute_275, 0, 1)
        select_65 = torch.ops.aten.select.int(permute_275, 0, 2);  permute_275 = None
        permute_276 = torch.ops.aten.permute.default(select_64, [0, 1, 3, 2]);  select_64 = None
        expand_84 = torch.ops.aten.expand.default(mul_212, [1, 4, 196, 48]);  mul_212 = None
        view_424 = torch.ops.aten.view.default(expand_84, [4, 196, 48]);  expand_84 = None
        expand_85 = torch.ops.aten.expand.default(permute_276, [1, 4, 48, 196]);  permute_276 = None
        view_425 = torch.ops.aten.view.default(expand_85, [4, 48, 196]);  expand_85 = None
        bmm_42 = torch.ops.aten.bmm.default(view_424, view_425);  view_424 = view_425 = None
        view_426 = torch.ops.aten.view.default(bmm_42, [1, 4, 196, 196]);  bmm_42 = None
        permute_277 = torch.ops.aten.permute.default(view_426, [0, 2, 3, 1]);  view_426 = None
        view_427 = torch.ops.aten.view.default(permute_277, [38416, 4]);  permute_277 = None
        permute_278 = torch.ops.aten.permute.default(arg387_1, [1, 0]);  arg387_1 = None
        mm_42 = torch.ops.aten.mm.default(view_427, permute_278);  view_427 = permute_278 = None
        add_192 = torch.ops.aten.add.Tensor(mm_42, arg388_1);  mm_42 = arg388_1 = None
        view_428 = torch.ops.aten.view.default(add_192, [1, 196, 196, 4]);  add_192 = None
        permute_279 = torch.ops.aten.permute.default(view_428, [0, 3, 1, 2]);  view_428 = None
        clone_85 = torch.ops.aten.clone.default(permute_279, memory_format = torch.contiguous_format);  permute_279 = None
        amax_21 = torch.ops.aten.amax.default(clone_85, [-1], True)
        sub_64 = torch.ops.aten.sub.Tensor(clone_85, amax_21);  clone_85 = amax_21 = None
        exp_21 = torch.ops.aten.exp.default(sub_64);  sub_64 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(exp_21, [-1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_21, sum_22);  exp_21 = sum_22 = None
        permute_280 = torch.ops.aten.permute.default(div_21, [0, 2, 3, 1]);  div_21 = None
        view_429 = torch.ops.aten.view.default(permute_280, [38416, 4]);  permute_280 = None
        permute_281 = torch.ops.aten.permute.default(arg389_1, [1, 0]);  arg389_1 = None
        mm_43 = torch.ops.aten.mm.default(view_429, permute_281);  view_429 = permute_281 = None
        add_193 = torch.ops.aten.add.Tensor(mm_43, arg390_1);  mm_43 = arg390_1 = None
        view_430 = torch.ops.aten.view.default(add_193, [1, 196, 196, 4]);  add_193 = None
        permute_282 = torch.ops.aten.permute.default(view_430, [0, 3, 1, 2]);  view_430 = None
        expand_86 = torch.ops.aten.expand.default(permute_282, [1, 4, 196, 196]);  permute_282 = None
        view_431 = torch.ops.aten.view.default(expand_86, [4, 196, 196]);  expand_86 = None
        expand_87 = torch.ops.aten.expand.default(select_65, [1, 4, 196, 48]);  select_65 = None
        view_432 = torch.ops.aten.view.default(expand_87, [4, 196, 48]);  expand_87 = None
        bmm_43 = torch.ops.aten.bmm.default(view_431, view_432);  view_431 = view_432 = None
        view_433 = torch.ops.aten.view.default(bmm_43, [1, 4, 196, 48]);  bmm_43 = None
        permute_283 = torch.ops.aten.permute.default(view_433, [0, 2, 1, 3]);  view_433 = None
        clone_86 = torch.ops.aten.clone.default(permute_283, memory_format = torch.contiguous_format);  permute_283 = None
        view_434 = torch.ops.aten.view.default(clone_86, [1, 196, 192]);  clone_86 = None
        view_435 = torch.ops.aten.view.default(view_434, [196, 192]);  view_434 = None
        permute_284 = torch.ops.aten.permute.default(arg391_1, [1, 0]);  arg391_1 = None
        addmm_85 = torch.ops.aten.addmm.default(arg392_1, view_435, permute_284);  arg392_1 = view_435 = permute_284 = None
        view_436 = torch.ops.aten.view.default(addmm_85, [1, 196, 192]);  addmm_85 = None
        mul_213 = torch.ops.aten.mul.Tensor(arg382_1, view_436);  arg382_1 = view_436 = None
        add_194 = torch.ops.aten.add.Tensor(add_189, mul_213);  add_189 = mul_213 = None
        clone_87 = torch.ops.aten.clone.default(add_194, memory_format = torch.contiguous_format)
        var_mean_43 = torch.ops.aten.var_mean.correction(clone_87, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_43[0]
        getitem_87 = var_mean_43[1];  var_mean_43 = None
        add_195 = torch.ops.aten.add.Tensor(getitem_86, 1e-06);  getitem_86 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        sub_65 = torch.ops.aten.sub.Tensor(clone_87, getitem_87);  clone_87 = getitem_87 = None
        mul_214 = torch.ops.aten.mul.Tensor(sub_65, rsqrt_43);  sub_65 = rsqrt_43 = None
        mul_215 = torch.ops.aten.mul.Tensor(mul_214, arg394_1);  mul_214 = arg394_1 = None
        add_196 = torch.ops.aten.add.Tensor(mul_215, arg395_1);  mul_215 = arg395_1 = None
        view_437 = torch.ops.aten.view.default(add_196, [196, 192]);  add_196 = None
        permute_285 = torch.ops.aten.permute.default(arg396_1, [1, 0]);  arg396_1 = None
        addmm_86 = torch.ops.aten.addmm.default(arg397_1, view_437, permute_285);  arg397_1 = view_437 = permute_285 = None
        view_438 = torch.ops.aten.view.default(addmm_86, [1, 196, 768]);  addmm_86 = None
        mul_216 = torch.ops.aten.mul.Tensor(view_438, 0.5)
        mul_217 = torch.ops.aten.mul.Tensor(view_438, 0.7071067811865476);  view_438 = None
        erf_21 = torch.ops.aten.erf.default(mul_217);  mul_217 = None
        add_197 = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_218 = torch.ops.aten.mul.Tensor(mul_216, add_197);  mul_216 = add_197 = None
        view_439 = torch.ops.aten.view.default(mul_218, [196, 768]);  mul_218 = None
        permute_286 = torch.ops.aten.permute.default(arg398_1, [1, 0]);  arg398_1 = None
        addmm_87 = torch.ops.aten.addmm.default(arg399_1, view_439, permute_286);  arg399_1 = view_439 = permute_286 = None
        view_440 = torch.ops.aten.view.default(addmm_87, [1, 196, 192]);  addmm_87 = None
        mul_219 = torch.ops.aten.mul.Tensor(arg393_1, view_440);  arg393_1 = view_440 = None
        add_198 = torch.ops.aten.add.Tensor(add_194, mul_219);  add_194 = mul_219 = None
        clone_88 = torch.ops.aten.clone.default(add_198, memory_format = torch.contiguous_format)
        var_mean_44 = torch.ops.aten.var_mean.correction(clone_88, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_44[0]
        getitem_89 = var_mean_44[1];  var_mean_44 = None
        add_199 = torch.ops.aten.add.Tensor(getitem_88, 1e-06);  getitem_88 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_199);  add_199 = None
        sub_66 = torch.ops.aten.sub.Tensor(clone_88, getitem_89);  clone_88 = getitem_89 = None
        mul_220 = torch.ops.aten.mul.Tensor(sub_66, rsqrt_44);  sub_66 = rsqrt_44 = None
        mul_221 = torch.ops.aten.mul.Tensor(mul_220, arg401_1);  mul_220 = arg401_1 = None
        add_200 = torch.ops.aten.add.Tensor(mul_221, arg402_1);  mul_221 = arg402_1 = None
        view_441 = torch.ops.aten.view.default(add_200, [196, 192]);  add_200 = None
        permute_287 = torch.ops.aten.permute.default(arg403_1, [1, 0]);  arg403_1 = None
        addmm_88 = torch.ops.aten.addmm.default(arg404_1, view_441, permute_287);  arg404_1 = view_441 = permute_287 = None
        view_442 = torch.ops.aten.view.default(addmm_88, [1, 196, 576]);  addmm_88 = None
        view_443 = torch.ops.aten.view.default(view_442, [1, 196, 3, 4, 48]);  view_442 = None
        permute_288 = torch.ops.aten.permute.default(view_443, [2, 0, 3, 1, 4]);  view_443 = None
        select_66 = torch.ops.aten.select.int(permute_288, 0, 0)
        mul_222 = torch.ops.aten.mul.Tensor(select_66, 0.14433756729740643);  select_66 = None
        select_67 = torch.ops.aten.select.int(permute_288, 0, 1)
        select_68 = torch.ops.aten.select.int(permute_288, 0, 2);  permute_288 = None
        permute_289 = torch.ops.aten.permute.default(select_67, [0, 1, 3, 2]);  select_67 = None
        expand_88 = torch.ops.aten.expand.default(mul_222, [1, 4, 196, 48]);  mul_222 = None
        view_444 = torch.ops.aten.view.default(expand_88, [4, 196, 48]);  expand_88 = None
        expand_89 = torch.ops.aten.expand.default(permute_289, [1, 4, 48, 196]);  permute_289 = None
        view_445 = torch.ops.aten.view.default(expand_89, [4, 48, 196]);  expand_89 = None
        bmm_44 = torch.ops.aten.bmm.default(view_444, view_445);  view_444 = view_445 = None
        view_446 = torch.ops.aten.view.default(bmm_44, [1, 4, 196, 196]);  bmm_44 = None
        permute_290 = torch.ops.aten.permute.default(view_446, [0, 2, 3, 1]);  view_446 = None
        view_447 = torch.ops.aten.view.default(permute_290, [38416, 4]);  permute_290 = None
        permute_291 = torch.ops.aten.permute.default(arg405_1, [1, 0]);  arg405_1 = None
        mm_44 = torch.ops.aten.mm.default(view_447, permute_291);  view_447 = permute_291 = None
        add_201 = torch.ops.aten.add.Tensor(mm_44, arg406_1);  mm_44 = arg406_1 = None
        view_448 = torch.ops.aten.view.default(add_201, [1, 196, 196, 4]);  add_201 = None
        permute_292 = torch.ops.aten.permute.default(view_448, [0, 3, 1, 2]);  view_448 = None
        clone_89 = torch.ops.aten.clone.default(permute_292, memory_format = torch.contiguous_format);  permute_292 = None
        amax_22 = torch.ops.aten.amax.default(clone_89, [-1], True)
        sub_67 = torch.ops.aten.sub.Tensor(clone_89, amax_22);  clone_89 = amax_22 = None
        exp_22 = torch.ops.aten.exp.default(sub_67);  sub_67 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(exp_22, [-1], True)
        div_22 = torch.ops.aten.div.Tensor(exp_22, sum_23);  exp_22 = sum_23 = None
        permute_293 = torch.ops.aten.permute.default(div_22, [0, 2, 3, 1]);  div_22 = None
        view_449 = torch.ops.aten.view.default(permute_293, [38416, 4]);  permute_293 = None
        permute_294 = torch.ops.aten.permute.default(arg407_1, [1, 0]);  arg407_1 = None
        mm_45 = torch.ops.aten.mm.default(view_449, permute_294);  view_449 = permute_294 = None
        add_202 = torch.ops.aten.add.Tensor(mm_45, arg408_1);  mm_45 = arg408_1 = None
        view_450 = torch.ops.aten.view.default(add_202, [1, 196, 196, 4]);  add_202 = None
        permute_295 = torch.ops.aten.permute.default(view_450, [0, 3, 1, 2]);  view_450 = None
        expand_90 = torch.ops.aten.expand.default(permute_295, [1, 4, 196, 196]);  permute_295 = None
        view_451 = torch.ops.aten.view.default(expand_90, [4, 196, 196]);  expand_90 = None
        expand_91 = torch.ops.aten.expand.default(select_68, [1, 4, 196, 48]);  select_68 = None
        view_452 = torch.ops.aten.view.default(expand_91, [4, 196, 48]);  expand_91 = None
        bmm_45 = torch.ops.aten.bmm.default(view_451, view_452);  view_451 = view_452 = None
        view_453 = torch.ops.aten.view.default(bmm_45, [1, 4, 196, 48]);  bmm_45 = None
        permute_296 = torch.ops.aten.permute.default(view_453, [0, 2, 1, 3]);  view_453 = None
        clone_90 = torch.ops.aten.clone.default(permute_296, memory_format = torch.contiguous_format);  permute_296 = None
        view_454 = torch.ops.aten.view.default(clone_90, [1, 196, 192]);  clone_90 = None
        view_455 = torch.ops.aten.view.default(view_454, [196, 192]);  view_454 = None
        permute_297 = torch.ops.aten.permute.default(arg409_1, [1, 0]);  arg409_1 = None
        addmm_89 = torch.ops.aten.addmm.default(arg410_1, view_455, permute_297);  arg410_1 = view_455 = permute_297 = None
        view_456 = torch.ops.aten.view.default(addmm_89, [1, 196, 192]);  addmm_89 = None
        mul_223 = torch.ops.aten.mul.Tensor(arg400_1, view_456);  arg400_1 = view_456 = None
        add_203 = torch.ops.aten.add.Tensor(add_198, mul_223);  add_198 = mul_223 = None
        clone_91 = torch.ops.aten.clone.default(add_203, memory_format = torch.contiguous_format)
        var_mean_45 = torch.ops.aten.var_mean.correction(clone_91, [2], correction = 0, keepdim = True)
        getitem_90 = var_mean_45[0]
        getitem_91 = var_mean_45[1];  var_mean_45 = None
        add_204 = torch.ops.aten.add.Tensor(getitem_90, 1e-06);  getitem_90 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        sub_68 = torch.ops.aten.sub.Tensor(clone_91, getitem_91);  clone_91 = getitem_91 = None
        mul_224 = torch.ops.aten.mul.Tensor(sub_68, rsqrt_45);  sub_68 = rsqrt_45 = None
        mul_225 = torch.ops.aten.mul.Tensor(mul_224, arg412_1);  mul_224 = arg412_1 = None
        add_205 = torch.ops.aten.add.Tensor(mul_225, arg413_1);  mul_225 = arg413_1 = None
        view_457 = torch.ops.aten.view.default(add_205, [196, 192]);  add_205 = None
        permute_298 = torch.ops.aten.permute.default(arg414_1, [1, 0]);  arg414_1 = None
        addmm_90 = torch.ops.aten.addmm.default(arg415_1, view_457, permute_298);  arg415_1 = view_457 = permute_298 = None
        view_458 = torch.ops.aten.view.default(addmm_90, [1, 196, 768]);  addmm_90 = None
        mul_226 = torch.ops.aten.mul.Tensor(view_458, 0.5)
        mul_227 = torch.ops.aten.mul.Tensor(view_458, 0.7071067811865476);  view_458 = None
        erf_22 = torch.ops.aten.erf.default(mul_227);  mul_227 = None
        add_206 = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_228 = torch.ops.aten.mul.Tensor(mul_226, add_206);  mul_226 = add_206 = None
        view_459 = torch.ops.aten.view.default(mul_228, [196, 768]);  mul_228 = None
        permute_299 = torch.ops.aten.permute.default(arg416_1, [1, 0]);  arg416_1 = None
        addmm_91 = torch.ops.aten.addmm.default(arg417_1, view_459, permute_299);  arg417_1 = view_459 = permute_299 = None
        view_460 = torch.ops.aten.view.default(addmm_91, [1, 196, 192]);  addmm_91 = None
        mul_229 = torch.ops.aten.mul.Tensor(arg411_1, view_460);  arg411_1 = view_460 = None
        add_207 = torch.ops.aten.add.Tensor(add_203, mul_229);  add_203 = mul_229 = None
        clone_92 = torch.ops.aten.clone.default(add_207, memory_format = torch.contiguous_format)
        var_mean_46 = torch.ops.aten.var_mean.correction(clone_92, [2], correction = 0, keepdim = True)
        getitem_92 = var_mean_46[0]
        getitem_93 = var_mean_46[1];  var_mean_46 = None
        add_208 = torch.ops.aten.add.Tensor(getitem_92, 1e-06);  getitem_92 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        sub_69 = torch.ops.aten.sub.Tensor(clone_92, getitem_93);  clone_92 = getitem_93 = None
        mul_230 = torch.ops.aten.mul.Tensor(sub_69, rsqrt_46);  sub_69 = rsqrt_46 = None
        mul_231 = torch.ops.aten.mul.Tensor(mul_230, arg419_1);  mul_230 = arg419_1 = None
        add_209 = torch.ops.aten.add.Tensor(mul_231, arg420_1);  mul_231 = arg420_1 = None
        view_461 = torch.ops.aten.view.default(add_209, [196, 192]);  add_209 = None
        permute_300 = torch.ops.aten.permute.default(arg421_1, [1, 0]);  arg421_1 = None
        addmm_92 = torch.ops.aten.addmm.default(arg422_1, view_461, permute_300);  arg422_1 = view_461 = permute_300 = None
        view_462 = torch.ops.aten.view.default(addmm_92, [1, 196, 576]);  addmm_92 = None
        view_463 = torch.ops.aten.view.default(view_462, [1, 196, 3, 4, 48]);  view_462 = None
        permute_301 = torch.ops.aten.permute.default(view_463, [2, 0, 3, 1, 4]);  view_463 = None
        select_69 = torch.ops.aten.select.int(permute_301, 0, 0)
        mul_232 = torch.ops.aten.mul.Tensor(select_69, 0.14433756729740643);  select_69 = None
        select_70 = torch.ops.aten.select.int(permute_301, 0, 1)
        select_71 = torch.ops.aten.select.int(permute_301, 0, 2);  permute_301 = None
        permute_302 = torch.ops.aten.permute.default(select_70, [0, 1, 3, 2]);  select_70 = None
        expand_92 = torch.ops.aten.expand.default(mul_232, [1, 4, 196, 48]);  mul_232 = None
        view_464 = torch.ops.aten.view.default(expand_92, [4, 196, 48]);  expand_92 = None
        expand_93 = torch.ops.aten.expand.default(permute_302, [1, 4, 48, 196]);  permute_302 = None
        view_465 = torch.ops.aten.view.default(expand_93, [4, 48, 196]);  expand_93 = None
        bmm_46 = torch.ops.aten.bmm.default(view_464, view_465);  view_464 = view_465 = None
        view_466 = torch.ops.aten.view.default(bmm_46, [1, 4, 196, 196]);  bmm_46 = None
        permute_303 = torch.ops.aten.permute.default(view_466, [0, 2, 3, 1]);  view_466 = None
        view_467 = torch.ops.aten.view.default(permute_303, [38416, 4]);  permute_303 = None
        permute_304 = torch.ops.aten.permute.default(arg423_1, [1, 0]);  arg423_1 = None
        mm_46 = torch.ops.aten.mm.default(view_467, permute_304);  view_467 = permute_304 = None
        add_210 = torch.ops.aten.add.Tensor(mm_46, arg424_1);  mm_46 = arg424_1 = None
        view_468 = torch.ops.aten.view.default(add_210, [1, 196, 196, 4]);  add_210 = None
        permute_305 = torch.ops.aten.permute.default(view_468, [0, 3, 1, 2]);  view_468 = None
        clone_93 = torch.ops.aten.clone.default(permute_305, memory_format = torch.contiguous_format);  permute_305 = None
        amax_23 = torch.ops.aten.amax.default(clone_93, [-1], True)
        sub_70 = torch.ops.aten.sub.Tensor(clone_93, amax_23);  clone_93 = amax_23 = None
        exp_23 = torch.ops.aten.exp.default(sub_70);  sub_70 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(exp_23, [-1], True)
        div_23 = torch.ops.aten.div.Tensor(exp_23, sum_24);  exp_23 = sum_24 = None
        permute_306 = torch.ops.aten.permute.default(div_23, [0, 2, 3, 1]);  div_23 = None
        view_469 = torch.ops.aten.view.default(permute_306, [38416, 4]);  permute_306 = None
        permute_307 = torch.ops.aten.permute.default(arg425_1, [1, 0]);  arg425_1 = None
        mm_47 = torch.ops.aten.mm.default(view_469, permute_307);  view_469 = permute_307 = None
        add_211 = torch.ops.aten.add.Tensor(mm_47, arg426_1);  mm_47 = arg426_1 = None
        view_470 = torch.ops.aten.view.default(add_211, [1, 196, 196, 4]);  add_211 = None
        permute_308 = torch.ops.aten.permute.default(view_470, [0, 3, 1, 2]);  view_470 = None
        expand_94 = torch.ops.aten.expand.default(permute_308, [1, 4, 196, 196]);  permute_308 = None
        view_471 = torch.ops.aten.view.default(expand_94, [4, 196, 196]);  expand_94 = None
        expand_95 = torch.ops.aten.expand.default(select_71, [1, 4, 196, 48]);  select_71 = None
        view_472 = torch.ops.aten.view.default(expand_95, [4, 196, 48]);  expand_95 = None
        bmm_47 = torch.ops.aten.bmm.default(view_471, view_472);  view_471 = view_472 = None
        view_473 = torch.ops.aten.view.default(bmm_47, [1, 4, 196, 48]);  bmm_47 = None
        permute_309 = torch.ops.aten.permute.default(view_473, [0, 2, 1, 3]);  view_473 = None
        clone_94 = torch.ops.aten.clone.default(permute_309, memory_format = torch.contiguous_format);  permute_309 = None
        view_474 = torch.ops.aten.view.default(clone_94, [1, 196, 192]);  clone_94 = None
        view_475 = torch.ops.aten.view.default(view_474, [196, 192]);  view_474 = None
        permute_310 = torch.ops.aten.permute.default(arg427_1, [1, 0]);  arg427_1 = None
        addmm_93 = torch.ops.aten.addmm.default(arg428_1, view_475, permute_310);  arg428_1 = view_475 = permute_310 = None
        view_476 = torch.ops.aten.view.default(addmm_93, [1, 196, 192]);  addmm_93 = None
        mul_233 = torch.ops.aten.mul.Tensor(arg418_1, view_476);  arg418_1 = view_476 = None
        add_212 = torch.ops.aten.add.Tensor(add_207, mul_233);  add_207 = mul_233 = None
        clone_95 = torch.ops.aten.clone.default(add_212, memory_format = torch.contiguous_format)
        var_mean_47 = torch.ops.aten.var_mean.correction(clone_95, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_47[0]
        getitem_95 = var_mean_47[1];  var_mean_47 = None
        add_213 = torch.ops.aten.add.Tensor(getitem_94, 1e-06);  getitem_94 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        sub_71 = torch.ops.aten.sub.Tensor(clone_95, getitem_95);  clone_95 = getitem_95 = None
        mul_234 = torch.ops.aten.mul.Tensor(sub_71, rsqrt_47);  sub_71 = rsqrt_47 = None
        mul_235 = torch.ops.aten.mul.Tensor(mul_234, arg430_1);  mul_234 = arg430_1 = None
        add_214 = torch.ops.aten.add.Tensor(mul_235, arg431_1);  mul_235 = arg431_1 = None
        view_477 = torch.ops.aten.view.default(add_214, [196, 192]);  add_214 = None
        permute_311 = torch.ops.aten.permute.default(arg432_1, [1, 0]);  arg432_1 = None
        addmm_94 = torch.ops.aten.addmm.default(arg433_1, view_477, permute_311);  arg433_1 = view_477 = permute_311 = None
        view_478 = torch.ops.aten.view.default(addmm_94, [1, 196, 768]);  addmm_94 = None
        mul_236 = torch.ops.aten.mul.Tensor(view_478, 0.5)
        mul_237 = torch.ops.aten.mul.Tensor(view_478, 0.7071067811865476);  view_478 = None
        erf_23 = torch.ops.aten.erf.default(mul_237);  mul_237 = None
        add_215 = torch.ops.aten.add.Tensor(erf_23, 1);  erf_23 = None
        mul_238 = torch.ops.aten.mul.Tensor(mul_236, add_215);  mul_236 = add_215 = None
        view_479 = torch.ops.aten.view.default(mul_238, [196, 768]);  mul_238 = None
        permute_312 = torch.ops.aten.permute.default(arg434_1, [1, 0]);  arg434_1 = None
        addmm_95 = torch.ops.aten.addmm.default(arg435_1, view_479, permute_312);  arg435_1 = view_479 = permute_312 = None
        view_480 = torch.ops.aten.view.default(addmm_95, [1, 196, 192]);  addmm_95 = None
        mul_239 = torch.ops.aten.mul.Tensor(arg429_1, view_480);  arg429_1 = view_480 = None
        add_216 = torch.ops.aten.add.Tensor(add_212, mul_239);  add_212 = mul_239 = None
        expand_96 = torch.ops.aten.expand.default(arg436_1, [1, -1, -1]);  arg436_1 = None
        cat = torch.ops.aten.cat.default([expand_96, add_216], 1)
        var_mean_48 = torch.ops.aten.var_mean.correction(cat, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean_48[0]
        getitem_97 = var_mean_48[1];  var_mean_48 = None
        add_217 = torch.ops.aten.add.Tensor(getitem_96, 1e-06);  getitem_96 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        sub_72 = torch.ops.aten.sub.Tensor(cat, getitem_97);  cat = getitem_97 = None
        mul_240 = torch.ops.aten.mul.Tensor(sub_72, rsqrt_48);  sub_72 = rsqrt_48 = None
        mul_241 = torch.ops.aten.mul.Tensor(mul_240, arg438_1);  mul_240 = arg438_1 = None
        add_218 = torch.ops.aten.add.Tensor(mul_241, arg439_1);  mul_241 = arg439_1 = None
        select_72 = torch.ops.aten.select.int(add_218, 1, 0)
        permute_313 = torch.ops.aten.permute.default(arg440_1, [1, 0]);  arg440_1 = None
        addmm_96 = torch.ops.aten.addmm.default(arg441_1, select_72, permute_313);  arg441_1 = select_72 = permute_313 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(addmm_96, 1);  addmm_96 = None
        view_481 = torch.ops.aten.view.default(unsqueeze, [1, 1, 4, 48]);  unsqueeze = None
        permute_314 = torch.ops.aten.permute.default(view_481, [0, 2, 1, 3]);  view_481 = None
        view_482 = torch.ops.aten.view.default(add_218, [197, 192])
        permute_315 = torch.ops.aten.permute.default(arg442_1, [1, 0]);  arg442_1 = None
        addmm_97 = torch.ops.aten.addmm.default(arg443_1, view_482, permute_315);  arg443_1 = view_482 = permute_315 = None
        view_483 = torch.ops.aten.view.default(addmm_97, [1, 197, 192]);  addmm_97 = None
        view_484 = torch.ops.aten.view.default(view_483, [1, 197, 4, 48]);  view_483 = None
        permute_316 = torch.ops.aten.permute.default(view_484, [0, 2, 1, 3]);  view_484 = None
        view_485 = torch.ops.aten.view.default(add_218, [197, 192]);  add_218 = None
        permute_317 = torch.ops.aten.permute.default(arg444_1, [1, 0]);  arg444_1 = None
        addmm_98 = torch.ops.aten.addmm.default(arg445_1, view_485, permute_317);  arg445_1 = view_485 = permute_317 = None
        view_486 = torch.ops.aten.view.default(addmm_98, [1, 197, 192]);  addmm_98 = None
        view_487 = torch.ops.aten.view.default(view_486, [1, 197, 4, 48]);  view_486 = None
        permute_318 = torch.ops.aten.permute.default(view_487, [0, 2, 1, 3]);  view_487 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_314, permute_316, permute_318, None, False);  permute_314 = permute_316 = permute_318 = None
        getitem_98 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_319 = torch.ops.aten.permute.default(getitem_98, [0, 2, 1, 3]);  getitem_98 = None
        view_488 = torch.ops.aten.view.default(permute_319, [1, 1, 192]);  permute_319 = None
        view_489 = torch.ops.aten.view.default(view_488, [1, 192]);  view_488 = None
        permute_320 = torch.ops.aten.permute.default(arg446_1, [1, 0]);  arg446_1 = None
        addmm_99 = torch.ops.aten.addmm.default(arg447_1, view_489, permute_320);  arg447_1 = view_489 = permute_320 = None
        view_490 = torch.ops.aten.view.default(addmm_99, [1, 1, 192]);  addmm_99 = None
        mul_242 = torch.ops.aten.mul.Tensor(arg437_1, view_490);  arg437_1 = view_490 = None
        add_219 = torch.ops.aten.add.Tensor(expand_96, mul_242);  expand_96 = mul_242 = None
        var_mean_49 = torch.ops.aten.var_mean.correction(add_219, [2], correction = 0, keepdim = True)
        getitem_102 = var_mean_49[0]
        getitem_103 = var_mean_49[1];  var_mean_49 = None
        add_220 = torch.ops.aten.add.Tensor(getitem_102, 1e-06);  getitem_102 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_220);  add_220 = None
        sub_73 = torch.ops.aten.sub.Tensor(add_219, getitem_103);  getitem_103 = None
        mul_243 = torch.ops.aten.mul.Tensor(sub_73, rsqrt_49);  sub_73 = rsqrt_49 = None
        mul_244 = torch.ops.aten.mul.Tensor(mul_243, arg449_1);  mul_243 = arg449_1 = None
        add_221 = torch.ops.aten.add.Tensor(mul_244, arg450_1);  mul_244 = arg450_1 = None
        view_491 = torch.ops.aten.view.default(add_221, [1, 192]);  add_221 = None
        permute_321 = torch.ops.aten.permute.default(arg451_1, [1, 0]);  arg451_1 = None
        addmm_100 = torch.ops.aten.addmm.default(arg452_1, view_491, permute_321);  arg452_1 = view_491 = permute_321 = None
        view_492 = torch.ops.aten.view.default(addmm_100, [1, 1, 768]);  addmm_100 = None
        mul_245 = torch.ops.aten.mul.Tensor(view_492, 0.5)
        mul_246 = torch.ops.aten.mul.Tensor(view_492, 0.7071067811865476);  view_492 = None
        erf_24 = torch.ops.aten.erf.default(mul_246);  mul_246 = None
        add_222 = torch.ops.aten.add.Tensor(erf_24, 1);  erf_24 = None
        mul_247 = torch.ops.aten.mul.Tensor(mul_245, add_222);  mul_245 = add_222 = None
        view_493 = torch.ops.aten.view.default(mul_247, [1, 768]);  mul_247 = None
        permute_322 = torch.ops.aten.permute.default(arg453_1, [1, 0]);  arg453_1 = None
        addmm_101 = torch.ops.aten.addmm.default(arg454_1, view_493, permute_322);  arg454_1 = view_493 = permute_322 = None
        view_494 = torch.ops.aten.view.default(addmm_101, [1, 1, 192]);  addmm_101 = None
        mul_248 = torch.ops.aten.mul.Tensor(arg448_1, view_494);  arg448_1 = view_494 = None
        add_223 = torch.ops.aten.add.Tensor(add_219, mul_248);  add_219 = mul_248 = None
        cat_1 = torch.ops.aten.cat.default([add_223, add_216], 1)
        var_mean_50 = torch.ops.aten.var_mean.correction(cat_1, [2], correction = 0, keepdim = True)
        getitem_104 = var_mean_50[0]
        getitem_105 = var_mean_50[1];  var_mean_50 = None
        add_224 = torch.ops.aten.add.Tensor(getitem_104, 1e-06);  getitem_104 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_224);  add_224 = None
        sub_74 = torch.ops.aten.sub.Tensor(cat_1, getitem_105);  cat_1 = getitem_105 = None
        mul_249 = torch.ops.aten.mul.Tensor(sub_74, rsqrt_50);  sub_74 = rsqrt_50 = None
        mul_250 = torch.ops.aten.mul.Tensor(mul_249, arg456_1);  mul_249 = arg456_1 = None
        add_225 = torch.ops.aten.add.Tensor(mul_250, arg457_1);  mul_250 = arg457_1 = None
        select_73 = torch.ops.aten.select.int(add_225, 1, 0)
        permute_323 = torch.ops.aten.permute.default(arg458_1, [1, 0]);  arg458_1 = None
        addmm_102 = torch.ops.aten.addmm.default(arg459_1, select_73, permute_323);  arg459_1 = select_73 = permute_323 = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(addmm_102, 1);  addmm_102 = None
        view_495 = torch.ops.aten.view.default(unsqueeze_1, [1, 1, 4, 48]);  unsqueeze_1 = None
        permute_324 = torch.ops.aten.permute.default(view_495, [0, 2, 1, 3]);  view_495 = None
        view_496 = torch.ops.aten.view.default(add_225, [197, 192])
        permute_325 = torch.ops.aten.permute.default(arg460_1, [1, 0]);  arg460_1 = None
        addmm_103 = torch.ops.aten.addmm.default(arg461_1, view_496, permute_325);  arg461_1 = view_496 = permute_325 = None
        view_497 = torch.ops.aten.view.default(addmm_103, [1, 197, 192]);  addmm_103 = None
        view_498 = torch.ops.aten.view.default(view_497, [1, 197, 4, 48]);  view_497 = None
        permute_326 = torch.ops.aten.permute.default(view_498, [0, 2, 1, 3]);  view_498 = None
        view_499 = torch.ops.aten.view.default(add_225, [197, 192]);  add_225 = None
        permute_327 = torch.ops.aten.permute.default(arg462_1, [1, 0]);  arg462_1 = None
        addmm_104 = torch.ops.aten.addmm.default(arg463_1, view_499, permute_327);  arg463_1 = view_499 = permute_327 = None
        view_500 = torch.ops.aten.view.default(addmm_104, [1, 197, 192]);  addmm_104 = None
        view_501 = torch.ops.aten.view.default(view_500, [1, 197, 4, 48]);  view_500 = None
        permute_328 = torch.ops.aten.permute.default(view_501, [0, 2, 1, 3]);  view_501 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_324, permute_326, permute_328, None, False);  permute_324 = permute_326 = permute_328 = None
        getitem_106 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_329 = torch.ops.aten.permute.default(getitem_106, [0, 2, 1, 3]);  getitem_106 = None
        view_502 = torch.ops.aten.view.default(permute_329, [1, 1, 192]);  permute_329 = None
        view_503 = torch.ops.aten.view.default(view_502, [1, 192]);  view_502 = None
        permute_330 = torch.ops.aten.permute.default(arg464_1, [1, 0]);  arg464_1 = None
        addmm_105 = torch.ops.aten.addmm.default(arg465_1, view_503, permute_330);  arg465_1 = view_503 = permute_330 = None
        view_504 = torch.ops.aten.view.default(addmm_105, [1, 1, 192]);  addmm_105 = None
        mul_251 = torch.ops.aten.mul.Tensor(arg455_1, view_504);  arg455_1 = view_504 = None
        add_226 = torch.ops.aten.add.Tensor(add_223, mul_251);  add_223 = mul_251 = None
        var_mean_51 = torch.ops.aten.var_mean.correction(add_226, [2], correction = 0, keepdim = True)
        getitem_110 = var_mean_51[0]
        getitem_111 = var_mean_51[1];  var_mean_51 = None
        add_227 = torch.ops.aten.add.Tensor(getitem_110, 1e-06);  getitem_110 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_227);  add_227 = None
        sub_75 = torch.ops.aten.sub.Tensor(add_226, getitem_111);  getitem_111 = None
        mul_252 = torch.ops.aten.mul.Tensor(sub_75, rsqrt_51);  sub_75 = rsqrt_51 = None
        mul_253 = torch.ops.aten.mul.Tensor(mul_252, arg467_1);  mul_252 = arg467_1 = None
        add_228 = torch.ops.aten.add.Tensor(mul_253, arg468_1);  mul_253 = arg468_1 = None
        view_505 = torch.ops.aten.view.default(add_228, [1, 192]);  add_228 = None
        permute_331 = torch.ops.aten.permute.default(arg469_1, [1, 0]);  arg469_1 = None
        addmm_106 = torch.ops.aten.addmm.default(arg470_1, view_505, permute_331);  arg470_1 = view_505 = permute_331 = None
        view_506 = torch.ops.aten.view.default(addmm_106, [1, 1, 768]);  addmm_106 = None
        mul_254 = torch.ops.aten.mul.Tensor(view_506, 0.5)
        mul_255 = torch.ops.aten.mul.Tensor(view_506, 0.7071067811865476);  view_506 = None
        erf_25 = torch.ops.aten.erf.default(mul_255);  mul_255 = None
        add_229 = torch.ops.aten.add.Tensor(erf_25, 1);  erf_25 = None
        mul_256 = torch.ops.aten.mul.Tensor(mul_254, add_229);  mul_254 = add_229 = None
        view_507 = torch.ops.aten.view.default(mul_256, [1, 768]);  mul_256 = None
        permute_332 = torch.ops.aten.permute.default(arg471_1, [1, 0]);  arg471_1 = None
        addmm_107 = torch.ops.aten.addmm.default(arg472_1, view_507, permute_332);  arg472_1 = view_507 = permute_332 = None
        view_508 = torch.ops.aten.view.default(addmm_107, [1, 1, 192]);  addmm_107 = None
        mul_257 = torch.ops.aten.mul.Tensor(arg466_1, view_508);  arg466_1 = view_508 = None
        add_230 = torch.ops.aten.add.Tensor(add_226, mul_257);  add_226 = mul_257 = None
        cat_2 = torch.ops.aten.cat.default([add_230, add_216], 1);  add_230 = add_216 = None
        var_mean_52 = torch.ops.aten.var_mean.correction(cat_2, [2], correction = 0, keepdim = True)
        getitem_112 = var_mean_52[0]
        getitem_113 = var_mean_52[1];  var_mean_52 = None
        add_231 = torch.ops.aten.add.Tensor(getitem_112, 1e-06);  getitem_112 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_231);  add_231 = None
        sub_76 = torch.ops.aten.sub.Tensor(cat_2, getitem_113);  cat_2 = getitem_113 = None
        mul_258 = torch.ops.aten.mul.Tensor(sub_76, rsqrt_52);  sub_76 = rsqrt_52 = None
        mul_259 = torch.ops.aten.mul.Tensor(mul_258, arg473_1);  mul_258 = arg473_1 = None
        add_232 = torch.ops.aten.add.Tensor(mul_259, arg474_1);  mul_259 = arg474_1 = None
        select_74 = torch.ops.aten.select.int(add_232, 1, 0);  add_232 = None
        permute_333 = torch.ops.aten.permute.default(arg475_1, [1, 0]);  arg475_1 = None
        addmm_108 = torch.ops.aten.addmm.default(arg476_1, select_74, permute_333);  arg476_1 = select_74 = permute_333 = None
        return (addmm_108,)

def load_args(reader):
    buf0 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf0, (1, 3, 224, 224), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf1, (192, 3, 16, 16), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf2, (192,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 150528, device=device(type='cuda', index=0))
    reader.tensor(buf3, (1, 196, 192), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf4, (192,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf5, (192,), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf6, (192,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf7, (576, 192), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf8, (576,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf9, (4, 4), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf10, (4,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf11, (4, 4), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf12, (4,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf13, (192, 192), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf14, (192,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf15, (192,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf16, (192,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf17, (192,), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf18, (768, 192), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf19, (768,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf20, (192, 768), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf21, (192,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf22, (192,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf23, (192,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf24, (192,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf25, (576, 192), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf26, (576,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf27, (4, 4), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf28, (4,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf29, (4, 4), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf30, (4,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf31, (192, 192), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf32, (192,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf33, (192,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf34, (192,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf35, (192,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf36, (768, 192), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf37, (768,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf38, (192, 768), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf39, (192,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf40, (192,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf41, (192,), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf42, (192,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf43, (576, 192), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf44, (576,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf45, (4, 4), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf46, (4,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf47, (4, 4), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf48, (4,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf49, (192, 192), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf50, (192,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf51, (192,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf52, (192,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf53, (192,), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf54, (768, 192), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf55, (768,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf56, (192, 768), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf57, (192,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf58, (192,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf59, (192,), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf60, (192,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf61, (576, 192), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf62, (576,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf63, (4, 4), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf64, (4,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf65, (4, 4), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf66, (4,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf67, (192, 192), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf68, (192,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf69, (192,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf70, (192,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf71, (192,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf72, (768, 192), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf73, (768,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf74, (192, 768), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf75, (192,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf76, (192,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf77, (192,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf78, (192,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf79, (576, 192), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf80, (576,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf81, (4, 4), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf82, (4,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf83, (4, 4), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf84, (4,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf85, (192, 192), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf86, (192,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf87, (192,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf88, (192,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf89, (192,), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf90, (768, 192), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf91, (768,), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf92, (192, 768), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf93, (192,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf94, (192,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf95, (192,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf96, (192,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf97, (576, 192), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf98, (576,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf99, (4, 4), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf100, (4,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf101, (4, 4), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf102, (4,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf103, (192, 192), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf104, (192,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf105, (192,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf106, (192,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf107, (192,), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf108, (768, 192), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf109, (768,), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf110, (192, 768), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf111, (192,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf112, (192,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf113, (192,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf114, (192,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf115, (576, 192), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf116, (576,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf117, (4, 4), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf118, (4,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf119, (4, 4), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf120, (4,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf121, (192, 192), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf122, (192,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf123, (192,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf124, (192,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf125, (192,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf126, (768, 192), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf127, (768,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf128, (192, 768), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf129, (192,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf130, (192,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf131, (192,), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf132, (192,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf133, (576, 192), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf134, (576,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf135, (4, 4), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf136, (4,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf137, (4, 4), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf138, (4,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf139, (192, 192), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf140, (192,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf141, (192,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf142, (192,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf143, (192,), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf144, (768, 192), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf145, (768,), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf146, (192, 768), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf147, (192,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf148, (192,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf149, (192,), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf150, (192,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf151, (576, 192), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf152, (576,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf153, (4, 4), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf154, (4,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf155, (4, 4), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf156, (4,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf157, (192, 192), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf158, (192,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf159, (192,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf160, (192,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf161, (192,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf162, (768, 192), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf163, (768,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf164, (192, 768), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf165, (192,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf166, (192,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf167, (192,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf168, (192,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf169, (576, 192), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf170, (576,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf171, (4, 4), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf172, (4,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf173, (4, 4), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf174, (4,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf175, (192, 192), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf176, (192,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf177, (192,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf178, (192,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf179, (192,), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf180, (768, 192), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf181, (768,), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf182, (192, 768), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf183, (192,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf184, (192,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf185, (192,), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf186, (192,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf187, (576, 192), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf188, (576,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf189, (4, 4), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf190, (4,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf191, (4, 4), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf192, (4,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf193, (192, 192), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf194, (192,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf195, (192,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf196, (192,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf197, (192,), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf198, (768, 192), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf199, (768,), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf200, (192, 768), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf201, (192,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf202, (192,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf203, (192,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf204, (192,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf205, (576, 192), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf206, (576,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf207, (4, 4), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf208, (4,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf209, (4, 4), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf210, (4,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf211, (192, 192), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf212, (192,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf213, (192,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf214, (192,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf215, (192,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf216, (768, 192), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf217, (768,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf218, (192, 768), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf219, (192,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf220, (192,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf221, (192,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf222, (192,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf223, (576, 192), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf224, (576,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf225, (4, 4), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf226, (4,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf227, (4, 4), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf228, (4,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf229, (192, 192), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf230, (192,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf231, (192,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf232, (192,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf233, (192,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf234, (768, 192), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf235, (768,), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf236, (192, 768), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf237, (192,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf238, (192,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf239, (192,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf240, (192,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf241, (576, 192), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf242, (576,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf243, (4, 4), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf244, (4,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf245, (4, 4), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf246, (4,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf247, (192, 192), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf248, (192,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf249, (192,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf250, (192,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf251, (192,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf252, (768, 192), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf253, (768,), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf254, (192, 768), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf255, (192,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf256, (192,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf257, (192,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf258, (192,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf259, (576, 192), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf260, (576,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf261, (4, 4), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf262, (4,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf263, (4, 4), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf264, (4,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf265, (192, 192), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf266, (192,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf267, (192,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf268, (192,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf269, (192,), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf270, (768, 192), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf271, (768,), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf272, (192, 768), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf273, (192,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf274, (192,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf275, (192,), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf276, (192,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf277, (576, 192), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf278, (576,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf279, (4, 4), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf280, (4,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf281, (4, 4), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf282, (4,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf283, (192, 192), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf284, (192,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf285, (192,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf286, (192,), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf287, (192,), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf288, (768, 192), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf289, (768,), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf290, (192, 768), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf291, (192,), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf292, (192,), is_leaf=True)  # arg292_1
    buf293 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf293, (192,), is_leaf=True)  # arg293_1
    buf294 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf294, (192,), is_leaf=True)  # arg294_1
    buf295 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf295, (576, 192), is_leaf=True)  # arg295_1
    buf296 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf296, (576,), is_leaf=True)  # arg296_1
    buf297 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf297, (4, 4), is_leaf=True)  # arg297_1
    buf298 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf298, (4,), is_leaf=True)  # arg298_1
    buf299 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf299, (4, 4), is_leaf=True)  # arg299_1
    buf300 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf300, (4,), is_leaf=True)  # arg300_1
    buf301 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf301, (192, 192), is_leaf=True)  # arg301_1
    buf302 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf302, (192,), is_leaf=True)  # arg302_1
    buf303 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf303, (192,), is_leaf=True)  # arg303_1
    buf304 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf304, (192,), is_leaf=True)  # arg304_1
    buf305 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf305, (192,), is_leaf=True)  # arg305_1
    buf306 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf306, (768, 192), is_leaf=True)  # arg306_1
    buf307 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf307, (768,), is_leaf=True)  # arg307_1
    buf308 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf308, (192, 768), is_leaf=True)  # arg308_1
    buf309 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf309, (192,), is_leaf=True)  # arg309_1
    buf310 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf310, (192,), is_leaf=True)  # arg310_1
    buf311 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf311, (192,), is_leaf=True)  # arg311_1
    buf312 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf312, (192,), is_leaf=True)  # arg312_1
    buf313 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf313, (576, 192), is_leaf=True)  # arg313_1
    buf314 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf314, (576,), is_leaf=True)  # arg314_1
    buf315 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf315, (4, 4), is_leaf=True)  # arg315_1
    buf316 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf316, (4,), is_leaf=True)  # arg316_1
    buf317 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf317, (4, 4), is_leaf=True)  # arg317_1
    buf318 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf318, (4,), is_leaf=True)  # arg318_1
    buf319 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf319, (192, 192), is_leaf=True)  # arg319_1
    buf320 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf320, (192,), is_leaf=True)  # arg320_1
    buf321 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf321, (192,), is_leaf=True)  # arg321_1
    buf322 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf322, (192,), is_leaf=True)  # arg322_1
    buf323 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf323, (192,), is_leaf=True)  # arg323_1
    buf324 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf324, (768, 192), is_leaf=True)  # arg324_1
    buf325 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf325, (768,), is_leaf=True)  # arg325_1
    buf326 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf326, (192, 768), is_leaf=True)  # arg326_1
    buf327 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf327, (192,), is_leaf=True)  # arg327_1
    buf328 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf328, (192,), is_leaf=True)  # arg328_1
    buf329 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf329, (192,), is_leaf=True)  # arg329_1
    buf330 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf330, (192,), is_leaf=True)  # arg330_1
    buf331 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf331, (576, 192), is_leaf=True)  # arg331_1
    buf332 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf332, (576,), is_leaf=True)  # arg332_1
    buf333 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf333, (4, 4), is_leaf=True)  # arg333_1
    buf334 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf334, (4,), is_leaf=True)  # arg334_1
    buf335 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf335, (4, 4), is_leaf=True)  # arg335_1
    buf336 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf336, (4,), is_leaf=True)  # arg336_1
    buf337 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf337, (192, 192), is_leaf=True)  # arg337_1
    buf338 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf338, (192,), is_leaf=True)  # arg338_1
    buf339 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf339, (192,), is_leaf=True)  # arg339_1
    buf340 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf340, (192,), is_leaf=True)  # arg340_1
    buf341 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf341, (192,), is_leaf=True)  # arg341_1
    buf342 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf342, (768, 192), is_leaf=True)  # arg342_1
    buf343 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf343, (768,), is_leaf=True)  # arg343_1
    buf344 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf344, (192, 768), is_leaf=True)  # arg344_1
    buf345 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf345, (192,), is_leaf=True)  # arg345_1
    buf346 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf346, (192,), is_leaf=True)  # arg346_1
    buf347 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf347, (192,), is_leaf=True)  # arg347_1
    buf348 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf348, (192,), is_leaf=True)  # arg348_1
    buf349 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf349, (576, 192), is_leaf=True)  # arg349_1
    buf350 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf350, (576,), is_leaf=True)  # arg350_1
    buf351 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf351, (4, 4), is_leaf=True)  # arg351_1
    buf352 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf352, (4,), is_leaf=True)  # arg352_1
    buf353 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf353, (4, 4), is_leaf=True)  # arg353_1
    buf354 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf354, (4,), is_leaf=True)  # arg354_1
    buf355 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf355, (192, 192), is_leaf=True)  # arg355_1
    buf356 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf356, (192,), is_leaf=True)  # arg356_1
    buf357 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf357, (192,), is_leaf=True)  # arg357_1
    buf358 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf358, (192,), is_leaf=True)  # arg358_1
    buf359 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf359, (192,), is_leaf=True)  # arg359_1
    buf360 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf360, (768, 192), is_leaf=True)  # arg360_1
    buf361 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf361, (768,), is_leaf=True)  # arg361_1
    buf362 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf362, (192, 768), is_leaf=True)  # arg362_1
    buf363 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf363, (192,), is_leaf=True)  # arg363_1
    buf364 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf364, (192,), is_leaf=True)  # arg364_1
    buf365 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf365, (192,), is_leaf=True)  # arg365_1
    buf366 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf366, (192,), is_leaf=True)  # arg366_1
    buf367 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf367, (576, 192), is_leaf=True)  # arg367_1
    buf368 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf368, (576,), is_leaf=True)  # arg368_1
    buf369 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf369, (4, 4), is_leaf=True)  # arg369_1
    buf370 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf370, (4,), is_leaf=True)  # arg370_1
    buf371 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf371, (4, 4), is_leaf=True)  # arg371_1
    buf372 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf372, (4,), is_leaf=True)  # arg372_1
    buf373 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf373, (192, 192), is_leaf=True)  # arg373_1
    buf374 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf374, (192,), is_leaf=True)  # arg374_1
    buf375 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf375, (192,), is_leaf=True)  # arg375_1
    buf376 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf376, (192,), is_leaf=True)  # arg376_1
    buf377 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf377, (192,), is_leaf=True)  # arg377_1
    buf378 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf378, (768, 192), is_leaf=True)  # arg378_1
    buf379 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf379, (768,), is_leaf=True)  # arg379_1
    buf380 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf380, (192, 768), is_leaf=True)  # arg380_1
    buf381 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf381, (192,), is_leaf=True)  # arg381_1
    buf382 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf382, (192,), is_leaf=True)  # arg382_1
    buf383 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf383, (192,), is_leaf=True)  # arg383_1
    buf384 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf384, (192,), is_leaf=True)  # arg384_1
    buf385 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf385, (576, 192), is_leaf=True)  # arg385_1
    buf386 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf386, (576,), is_leaf=True)  # arg386_1
    buf387 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf387, (4, 4), is_leaf=True)  # arg387_1
    buf388 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf388, (4,), is_leaf=True)  # arg388_1
    buf389 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf389, (4, 4), is_leaf=True)  # arg389_1
    buf390 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf390, (4,), is_leaf=True)  # arg390_1
    buf391 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf391, (192, 192), is_leaf=True)  # arg391_1
    buf392 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf392, (192,), is_leaf=True)  # arg392_1
    buf393 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf393, (192,), is_leaf=True)  # arg393_1
    buf394 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf394, (192,), is_leaf=True)  # arg394_1
    buf395 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf395, (192,), is_leaf=True)  # arg395_1
    buf396 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf396, (768, 192), is_leaf=True)  # arg396_1
    buf397 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf397, (768,), is_leaf=True)  # arg397_1
    buf398 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf398, (192, 768), is_leaf=True)  # arg398_1
    buf399 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf399, (192,), is_leaf=True)  # arg399_1
    buf400 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf400, (192,), is_leaf=True)  # arg400_1
    buf401 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf401, (192,), is_leaf=True)  # arg401_1
    buf402 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf402, (192,), is_leaf=True)  # arg402_1
    buf403 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf403, (576, 192), is_leaf=True)  # arg403_1
    buf404 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf404, (576,), is_leaf=True)  # arg404_1
    buf405 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf405, (4, 4), is_leaf=True)  # arg405_1
    buf406 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf406, (4,), is_leaf=True)  # arg406_1
    buf407 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf407, (4, 4), is_leaf=True)  # arg407_1
    buf408 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf408, (4,), is_leaf=True)  # arg408_1
    buf409 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf409, (192, 192), is_leaf=True)  # arg409_1
    buf410 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf410, (192,), is_leaf=True)  # arg410_1
    buf411 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf411, (192,), is_leaf=True)  # arg411_1
    buf412 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf412, (192,), is_leaf=True)  # arg412_1
    buf413 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf413, (192,), is_leaf=True)  # arg413_1
    buf414 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf414, (768, 192), is_leaf=True)  # arg414_1
    buf415 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf415, (768,), is_leaf=True)  # arg415_1
    buf416 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf416, (192, 768), is_leaf=True)  # arg416_1
    buf417 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf417, (192,), is_leaf=True)  # arg417_1
    buf418 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf418, (192,), is_leaf=True)  # arg418_1
    buf419 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf419, (192,), is_leaf=True)  # arg419_1
    buf420 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf420, (192,), is_leaf=True)  # arg420_1
    buf421 = reader.storage(None, 442368, device=device(type='cuda', index=0))
    reader.tensor(buf421, (576, 192), is_leaf=True)  # arg421_1
    buf422 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf422, (576,), is_leaf=True)  # arg422_1
    buf423 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf423, (4, 4), is_leaf=True)  # arg423_1
    buf424 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf424, (4,), is_leaf=True)  # arg424_1
    buf425 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf425, (4, 4), is_leaf=True)  # arg425_1
    buf426 = reader.storage(None, 16, device=device(type='cuda', index=0))
    reader.tensor(buf426, (4,), is_leaf=True)  # arg426_1
    buf427 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf427, (192, 192), is_leaf=True)  # arg427_1
    buf428 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf428, (192,), is_leaf=True)  # arg428_1
    buf429 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf429, (192,), is_leaf=True)  # arg429_1
    buf430 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf430, (192,), is_leaf=True)  # arg430_1
    buf431 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf431, (192,), is_leaf=True)  # arg431_1
    buf432 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf432, (768, 192), is_leaf=True)  # arg432_1
    buf433 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf433, (768,), is_leaf=True)  # arg433_1
    buf434 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf434, (192, 768), is_leaf=True)  # arg434_1
    buf435 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf435, (192,), is_leaf=True)  # arg435_1
    buf436 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf436, (1, 1, 192), is_leaf=True)  # arg436_1
    buf437 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf437, (192,), is_leaf=True)  # arg437_1
    buf438 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf438, (192,), is_leaf=True)  # arg438_1
    buf439 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf439, (192,), is_leaf=True)  # arg439_1
    buf440 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf440, (192, 192), is_leaf=True)  # arg440_1
    buf441 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf441, (192,), is_leaf=True)  # arg441_1
    buf442 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf442, (192, 192), is_leaf=True)  # arg442_1
    buf443 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf443, (192,), is_leaf=True)  # arg443_1
    buf444 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf444, (192, 192), is_leaf=True)  # arg444_1
    buf445 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf445, (192,), is_leaf=True)  # arg445_1
    buf446 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf446, (192, 192), is_leaf=True)  # arg446_1
    buf447 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf447, (192,), is_leaf=True)  # arg447_1
    buf448 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf448, (192,), is_leaf=True)  # arg448_1
    buf449 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf449, (192,), is_leaf=True)  # arg449_1
    buf450 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf450, (192,), is_leaf=True)  # arg450_1
    buf451 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf451, (768, 192), is_leaf=True)  # arg451_1
    buf452 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf452, (768,), is_leaf=True)  # arg452_1
    buf453 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf453, (192, 768), is_leaf=True)  # arg453_1
    buf454 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf454, (192,), is_leaf=True)  # arg454_1
    buf455 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf455, (192,), is_leaf=True)  # arg455_1
    buf456 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf456, (192,), is_leaf=True)  # arg456_1
    buf457 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf457, (192,), is_leaf=True)  # arg457_1
    buf458 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf458, (192, 192), is_leaf=True)  # arg458_1
    buf459 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf459, (192,), is_leaf=True)  # arg459_1
    buf460 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf460, (192, 192), is_leaf=True)  # arg460_1
    buf461 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf461, (192,), is_leaf=True)  # arg461_1
    buf462 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf462, (192, 192), is_leaf=True)  # arg462_1
    buf463 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf463, (192,), is_leaf=True)  # arg463_1
    buf464 = reader.storage(None, 147456, device=device(type='cuda', index=0))
    reader.tensor(buf464, (192, 192), is_leaf=True)  # arg464_1
    buf465 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf465, (192,), is_leaf=True)  # arg465_1
    buf466 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf466, (192,), is_leaf=True)  # arg466_1
    buf467 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf467, (192,), is_leaf=True)  # arg467_1
    buf468 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf468, (192,), is_leaf=True)  # arg468_1
    buf469 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf469, (768, 192), is_leaf=True)  # arg469_1
    buf470 = reader.storage(None, 3072, device=device(type='cuda', index=0))
    reader.tensor(buf470, (768,), is_leaf=True)  # arg470_1
    buf471 = reader.storage(None, 589824, device=device(type='cuda', index=0))
    reader.tensor(buf471, (192, 768), is_leaf=True)  # arg471_1
    buf472 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf472, (192,), is_leaf=True)  # arg472_1
    buf473 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf473, (192,), is_leaf=True)  # arg473_1
    buf474 = reader.storage(None, 768, device=device(type='cuda', index=0))
    reader.tensor(buf474, (192,), is_leaf=True)  # arg474_1
    buf475 = reader.storage(None, 768000, device=device(type='cuda', index=0))
    reader.tensor(buf475, (1000, 192), is_leaf=True)  # arg475_1
    buf476 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf476, (1000,), is_leaf=True)  # arg476_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
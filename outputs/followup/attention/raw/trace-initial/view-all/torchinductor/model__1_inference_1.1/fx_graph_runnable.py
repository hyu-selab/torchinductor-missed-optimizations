
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/followup-attention/cache/tmphuu67_gz'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/followup-attention/cache/tmphuu67_gz/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '3'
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
torch._inductor.config.max_autotune = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/followup/attention/raw/trace-initial/view-all'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1):
        slice_1 = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 128);  arg2_1 = None
        expand = torch.ops.aten.expand.default(slice_1, [4, 128]);  slice_1 = None
        slice_2 = torch.ops.aten.slice.Tensor(arg3_1, 1, 0, 128);  arg3_1 = None
        embedding = torch.ops.aten.embedding.default(arg4_1, arg0_1, 0);  arg4_1 = arg0_1 = None
        embedding_1 = torch.ops.aten.embedding.default(arg5_1, slice_2);  arg5_1 = slice_2 = None
        embedding_2 = torch.ops.aten.embedding.default(arg6_1, expand);  arg6_1 = expand = None
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        add_1 = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_2 = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg7_1);  mul = arg7_1 = None
        add_3 = torch.ops.aten.add.Tensor(mul_1, arg8_1);  mul_1 = arg8_1 = None
        view = torch.ops.aten.view.default(add_3, [512, 128]);  add_3 = None
        permute = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        addmm = torch.ops.aten.addmm.default(arg10_1, view, permute);  arg10_1 = view = permute = None
        view_1 = torch.ops.aten.view.default(addmm, [4, 128, 256]);  addmm = None
        convert_element_type = torch.ops.prims.convert_element_type.default(arg1_1, torch.bool);  arg1_1 = None
        iota = torch.ops.prims.iota.default(4, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_3 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3);  unsqueeze_4 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(iota_3, 0);  iota_3 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_7, 2);  unsqueeze_7 = None
        full_default = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default, ge);  full_default = ge = None
        index = torch.ops.aten.index.Tensor(convert_element_type, [unsqueeze_2, unsqueeze_8]);  convert_element_type = unsqueeze_2 = unsqueeze_8 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None
        expand_1 = torch.ops.aten.expand.default(bitwise_and_1, [4, -1, 128, 128]);  bitwise_and_1 = None
        full_default_1 = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_1, full_default_1, full_default_2);  expand_1 = full_default_1 = full_default_2 = None
        view_2 = torch.ops.aten.view.default(view_1, [512, 256])
        permute_1 = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        addmm_1 = torch.ops.aten.addmm.default(arg12_1, view_2, permute_1);  arg12_1 = view_2 = permute_1 = None
        view_3 = torch.ops.aten.view.default(addmm_1, [4, 128, 128]);  addmm_1 = None
        view_4 = torch.ops.aten.view.default(view_1, [512, 256])
        permute_2 = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        addmm_2 = torch.ops.aten.addmm.default(arg14_1, view_4, permute_2);  arg14_1 = view_4 = permute_2 = None
        view_5 = torch.ops.aten.view.default(addmm_2, [4, 128, 128]);  addmm_2 = None
        permute_3 = torch.ops.aten.permute.default(view_1, [0, 2, 1])
        convolution = torch.ops.aten.convolution.default(permute_3, arg15_1, None, [1], [4], [1], False, [0], 256);  permute_3 = arg15_1 = None
        convolution_1 = torch.ops.aten.convolution.default(convolution, arg16_1, None, [1], [0], [1], False, [0], 1);  convolution = arg16_1 = None
        add_6 = torch.ops.aten.add.Tensor(convolution_1, arg17_1);  convolution_1 = arg17_1 = None
        view_6 = torch.ops.aten.view.default(view_1, [512, 256])
        permute_5 = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        addmm_3 = torch.ops.aten.addmm.default(arg19_1, view_6, permute_5);  arg19_1 = view_6 = permute_5 = None
        view_7 = torch.ops.aten.view.default(addmm_3, [4, 128, 128]);  addmm_3 = None
        view_8 = torch.ops.aten.view.default(view_7, [4, 128, -1, 64])
        permute_6 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        view_9 = torch.ops.aten.view.default(view_3, [4, 128, -1, 64]);  view_3 = None
        permute_7 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None
        view_10 = torch.ops.aten.view.default(view_5, [4, 128, -1, 64]);  view_5 = None
        permute_8 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        permute_9 = torch.ops.aten.permute.default(add_6, [0, 2, 1]);  add_6 = None
        mul_2 = torch.ops.aten.mul.Tensor(permute_9, view_7);  permute_9 = view_7 = None
        permute_10 = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        clone = torch.ops.aten.clone.default(mul_2, memory_format = torch.contiguous_format);  mul_2 = None
        view_11 = torch.ops.aten.view.default(clone, [512, 128]);  clone = None
        mm = torch.ops.aten.mm.default(view_11, permute_10);  view_11 = permute_10 = None
        view_12 = torch.ops.aten.view.default(mm, [4, 128, 18]);  mm = None
        add_7 = torch.ops.aten.add.Tensor(view_12, arg21_1);  view_12 = arg21_1 = None
        view_13 = torch.ops.aten.view.default(add_7, [-1, 9, 1]);  add_7 = None
        amax = torch.ops.aten.amax.default(view_13, [1], True)
        sub_1 = torch.ops.aten.sub.Tensor(view_13, amax);  view_13 = amax = None
        exp = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        view_14 = torch.ops.aten.view.default(view_1, [512, 256])
        permute_11 = torch.ops.aten.permute.default(arg22_1, [1, 0]);  arg22_1 = None
        addmm_4 = torch.ops.aten.addmm.default(arg23_1, view_14, permute_11);  arg23_1 = view_14 = permute_11 = None
        view_15 = torch.ops.aten.view.default(addmm_4, [4, 128, 128]);  addmm_4 = None
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(view_15, [0, 0, 4, 4], 0.0);  view_15 = None
        unfold = torch.ops.aten.unfold.default(constant_pad_nd, 1, 9, 1);  constant_pad_nd = None
        view_16 = torch.ops.aten.view.default(unfold, [4, 128, 2, 64, 9]);  unfold = None
        view_17 = torch.ops.aten.view.default(div, [4, 128, 2, 1, 9]);  div = None
        mul_3 = torch.ops.aten.mul.Tensor(view_16, view_17);  view_16 = view_17 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_3, [-1]);  mul_3 = None
        permute_12 = torch.ops.aten.permute.default(permute_7, [0, 1, 3, 2]);  permute_7 = None
        expand_2 = torch.ops.aten.expand.default(permute_6, [4, 2, 128, 64]);  permute_6 = None
        clone_1 = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view_19 = torch.ops.aten.view.default(clone_1, [8, 128, 64]);  clone_1 = None
        expand_3 = torch.ops.aten.expand.default(permute_12, [4, 2, 64, 128]);  permute_12 = None
        clone_2 = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_20 = torch.ops.aten.view.default(clone_2, [8, 64, 128]);  clone_2 = None
        bmm = torch.ops.aten.bmm.default(view_19, view_20);  view_19 = view_20 = None
        view_21 = torch.ops.aten.view.default(bmm, [4, 2, 128, 128]);  bmm = None
        div_1 = torch.ops.aten.div.Tensor(view_21, 8.0);  view_21 = None
        add_8 = torch.ops.aten.add.Tensor(div_1, where);  div_1 = None
        amax_1 = torch.ops.aten.amax.default(add_8, [-1], True)
        sub_2 = torch.ops.aten.sub.Tensor(add_8, amax_1);  add_8 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_2);  sub_2 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_2 = torch.ops.aten.div.Tensor(exp_1, sum_3);  exp_1 = sum_3 = None
        expand_4 = torch.ops.aten.expand.default(div_2, [4, 2, 128, 128]);  div_2 = None
        view_22 = torch.ops.aten.view.default(expand_4, [8, 128, 128]);  expand_4 = None
        expand_5 = torch.ops.aten.expand.default(permute_8, [4, 2, 128, 64]);  permute_8 = None
        clone_3 = torch.ops.aten.clone.default(expand_5, memory_format = torch.contiguous_format);  expand_5 = None
        view_23 = torch.ops.aten.view.default(clone_3, [8, 128, 64]);  clone_3 = None
        bmm_1 = torch.ops.aten.bmm.default(view_22, view_23);  view_22 = view_23 = None
        view_24 = torch.ops.aten.view.default(bmm_1, [4, 2, 128, 64]);  bmm_1 = None
        permute_13 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        clone_4 = torch.ops.aten.clone.default(permute_13, memory_format = torch.contiguous_format);  permute_13 = None
        cat = torch.ops.aten.cat.default([clone_4, sum_2], 2);  clone_4 = sum_2 = None
        view_26 = torch.ops.aten.view.default(cat, [4, 128, 256]);  cat = None
        view_27 = torch.ops.aten.view.default(view_26, [512, 256]);  view_26 = None
        permute_14 = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg25_1, view_27, permute_14);  arg25_1 = view_27 = permute_14 = None
        view_28 = torch.ops.aten.view.default(addmm_5, [4, 128, 256]);  addmm_5 = None
        add_9 = torch.ops.aten.add.Tensor(view_28, view_1);  view_28 = view_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_9, [2], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_10 = torch.ops.aten.add.Tensor(getitem_2, 1e-12);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_9, getitem_3);  add_9 = getitem_3 = None
        mul_4 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_1);  sub_3 = rsqrt_1 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, arg26_1);  mul_4 = arg26_1 = None
        add_11 = torch.ops.aten.add.Tensor(mul_5, arg27_1);  mul_5 = arg27_1 = None
        view_29 = torch.ops.aten.view.default(add_11, [512, 256])
        permute_15 = torch.ops.aten.permute.default(arg28_1, [1, 0]);  arg28_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg29_1, view_29, permute_15);  arg29_1 = view_29 = permute_15 = None
        view_30 = torch.ops.aten.view.default(addmm_6, [4, 128, 1024]);  addmm_6 = None
        mul_6 = torch.ops.aten.mul.Tensor(view_30, 0.5)
        mul_7 = torch.ops.aten.mul.Tensor(view_30, 0.7071067811865476);  view_30 = None
        erf = torch.ops.aten.erf.default(mul_7);  mul_7 = None
        add_12 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_6, add_12);  mul_6 = add_12 = None
        view_31 = torch.ops.aten.view.default(mul_8, [512, 1024]);  mul_8 = None
        permute_16 = torch.ops.aten.permute.default(arg30_1, [1, 0]);  arg30_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg31_1, view_31, permute_16);  arg31_1 = view_31 = permute_16 = None
        view_32 = torch.ops.aten.view.default(addmm_7, [4, 128, 256]);  addmm_7 = None
        add_13 = torch.ops.aten.add.Tensor(view_32, add_11);  view_32 = add_11 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_14 = torch.ops.aten.add.Tensor(getitem_4, 1e-12);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_13, getitem_5);  add_13 = getitem_5 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg32_1);  mul_9 = arg32_1 = None
        add_15 = torch.ops.aten.add.Tensor(mul_10, arg33_1);  mul_10 = arg33_1 = None
        view_33 = torch.ops.aten.view.default(add_15, [512, 256])
        permute_17 = torch.ops.aten.permute.default(arg34_1, [1, 0]);  arg34_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg35_1, view_33, permute_17);  arg35_1 = view_33 = permute_17 = None
        view_34 = torch.ops.aten.view.default(addmm_8, [4, 128, 128]);  addmm_8 = None
        view_35 = torch.ops.aten.view.default(add_15, [512, 256])
        permute_18 = torch.ops.aten.permute.default(arg36_1, [1, 0]);  arg36_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg37_1, view_35, permute_18);  arg37_1 = view_35 = permute_18 = None
        view_36 = torch.ops.aten.view.default(addmm_9, [4, 128, 128]);  addmm_9 = None
        permute_19 = torch.ops.aten.permute.default(add_15, [0, 2, 1])
        convolution_2 = torch.ops.aten.convolution.default(permute_19, arg38_1, None, [1], [4], [1], False, [0], 256);  permute_19 = arg38_1 = None
        convolution_3 = torch.ops.aten.convolution.default(convolution_2, arg39_1, None, [1], [0], [1], False, [0], 1);  convolution_2 = arg39_1 = None
        add_16 = torch.ops.aten.add.Tensor(convolution_3, arg40_1);  convolution_3 = arg40_1 = None
        view_37 = torch.ops.aten.view.default(add_15, [512, 256])
        permute_21 = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg42_1, view_37, permute_21);  arg42_1 = view_37 = permute_21 = None
        view_38 = torch.ops.aten.view.default(addmm_10, [4, 128, 128]);  addmm_10 = None
        view_39 = torch.ops.aten.view.default(view_38, [4, 128, -1, 64])
        permute_22 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        view_40 = torch.ops.aten.view.default(view_34, [4, 128, -1, 64]);  view_34 = None
        permute_23 = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None
        view_41 = torch.ops.aten.view.default(view_36, [4, 128, -1, 64]);  view_36 = None
        permute_24 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3]);  view_41 = None
        permute_25 = torch.ops.aten.permute.default(add_16, [0, 2, 1]);  add_16 = None
        mul_11 = torch.ops.aten.mul.Tensor(permute_25, view_38);  permute_25 = view_38 = None
        permute_26 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        clone_5 = torch.ops.aten.clone.default(mul_11, memory_format = torch.contiguous_format);  mul_11 = None
        view_42 = torch.ops.aten.view.default(clone_5, [512, 128]);  clone_5 = None
        mm_1 = torch.ops.aten.mm.default(view_42, permute_26);  view_42 = permute_26 = None
        view_43 = torch.ops.aten.view.default(mm_1, [4, 128, 18]);  mm_1 = None
        add_17 = torch.ops.aten.add.Tensor(view_43, arg44_1);  view_43 = arg44_1 = None
        view_44 = torch.ops.aten.view.default(add_17, [-1, 9, 1]);  add_17 = None
        amax_2 = torch.ops.aten.amax.default(view_44, [1], True)
        sub_5 = torch.ops.aten.sub.Tensor(view_44, amax_2);  view_44 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_5);  sub_5 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_2, [1], True)
        div_3 = torch.ops.aten.div.Tensor(exp_2, sum_4);  exp_2 = sum_4 = None
        view_45 = torch.ops.aten.view.default(add_15, [512, 256])
        permute_27 = torch.ops.aten.permute.default(arg45_1, [1, 0]);  arg45_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg46_1, view_45, permute_27);  arg46_1 = view_45 = permute_27 = None
        view_46 = torch.ops.aten.view.default(addmm_11, [4, 128, 128]);  addmm_11 = None
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(view_46, [0, 0, 4, 4], 0.0);  view_46 = None
        unfold_1 = torch.ops.aten.unfold.default(constant_pad_nd_1, 1, 9, 1);  constant_pad_nd_1 = None
        view_47 = torch.ops.aten.view.default(unfold_1, [4, 128, 2, 64, 9]);  unfold_1 = None
        view_48 = torch.ops.aten.view.default(div_3, [4, 128, 2, 1, 9]);  div_3 = None
        mul_12 = torch.ops.aten.mul.Tensor(view_47, view_48);  view_47 = view_48 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_12, [-1]);  mul_12 = None
        permute_28 = torch.ops.aten.permute.default(permute_23, [0, 1, 3, 2]);  permute_23 = None
        expand_6 = torch.ops.aten.expand.default(permute_22, [4, 2, 128, 64]);  permute_22 = None
        clone_6 = torch.ops.aten.clone.default(expand_6, memory_format = torch.contiguous_format);  expand_6 = None
        view_50 = torch.ops.aten.view.default(clone_6, [8, 128, 64]);  clone_6 = None
        expand_7 = torch.ops.aten.expand.default(permute_28, [4, 2, 64, 128]);  permute_28 = None
        clone_7 = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_51 = torch.ops.aten.view.default(clone_7, [8, 64, 128]);  clone_7 = None
        bmm_2 = torch.ops.aten.bmm.default(view_50, view_51);  view_50 = view_51 = None
        view_52 = torch.ops.aten.view.default(bmm_2, [4, 2, 128, 128]);  bmm_2 = None
        div_4 = torch.ops.aten.div.Tensor(view_52, 8.0);  view_52 = None
        add_18 = torch.ops.aten.add.Tensor(div_4, where);  div_4 = None
        amax_3 = torch.ops.aten.amax.default(add_18, [-1], True)
        sub_6 = torch.ops.aten.sub.Tensor(add_18, amax_3);  add_18 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_6);  sub_6 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_5 = torch.ops.aten.div.Tensor(exp_3, sum_6);  exp_3 = sum_6 = None
        expand_8 = torch.ops.aten.expand.default(div_5, [4, 2, 128, 128]);  div_5 = None
        view_53 = torch.ops.aten.view.default(expand_8, [8, 128, 128]);  expand_8 = None
        expand_9 = torch.ops.aten.expand.default(permute_24, [4, 2, 128, 64]);  permute_24 = None
        clone_8 = torch.ops.aten.clone.default(expand_9, memory_format = torch.contiguous_format);  expand_9 = None
        view_54 = torch.ops.aten.view.default(clone_8, [8, 128, 64]);  clone_8 = None
        bmm_3 = torch.ops.aten.bmm.default(view_53, view_54);  view_53 = view_54 = None
        view_55 = torch.ops.aten.view.default(bmm_3, [4, 2, 128, 64]);  bmm_3 = None
        permute_29 = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None
        clone_9 = torch.ops.aten.clone.default(permute_29, memory_format = torch.contiguous_format);  permute_29 = None
        cat_1 = torch.ops.aten.cat.default([clone_9, sum_5], 2);  clone_9 = sum_5 = None
        view_57 = torch.ops.aten.view.default(cat_1, [4, 128, 256]);  cat_1 = None
        view_58 = torch.ops.aten.view.default(view_57, [512, 256]);  view_57 = None
        permute_30 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg48_1, view_58, permute_30);  arg48_1 = view_58 = permute_30 = None
        view_59 = torch.ops.aten.view.default(addmm_12, [4, 128, 256]);  addmm_12 = None
        add_19 = torch.ops.aten.add.Tensor(view_59, add_15);  view_59 = add_15 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_19, getitem_7);  add_19 = getitem_7 = None
        mul_13 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_3);  sub_7 = rsqrt_3 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_13, arg49_1);  mul_13 = arg49_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_14, arg50_1);  mul_14 = arg50_1 = None
        view_60 = torch.ops.aten.view.default(add_21, [512, 256])
        permute_31 = torch.ops.aten.permute.default(arg51_1, [1, 0]);  arg51_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg52_1, view_60, permute_31);  arg52_1 = view_60 = permute_31 = None
        view_61 = torch.ops.aten.view.default(addmm_13, [4, 128, 1024]);  addmm_13 = None
        mul_15 = torch.ops.aten.mul.Tensor(view_61, 0.5)
        mul_16 = torch.ops.aten.mul.Tensor(view_61, 0.7071067811865476);  view_61 = None
        erf_1 = torch.ops.aten.erf.default(mul_16);  mul_16 = None
        add_22 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_15, add_22);  mul_15 = add_22 = None
        view_62 = torch.ops.aten.view.default(mul_17, [512, 1024]);  mul_17 = None
        permute_32 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg54_1, view_62, permute_32);  arg54_1 = view_62 = permute_32 = None
        view_63 = torch.ops.aten.view.default(addmm_14, [4, 128, 256]);  addmm_14 = None
        add_23 = torch.ops.aten.add.Tensor(view_63, add_21);  view_63 = add_21 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_23, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_24 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_23, getitem_9);  add_23 = getitem_9 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_4);  sub_8 = rsqrt_4 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, arg55_1);  mul_18 = arg55_1 = None
        add_25 = torch.ops.aten.add.Tensor(mul_19, arg56_1);  mul_19 = arg56_1 = None
        view_64 = torch.ops.aten.view.default(add_25, [512, 256])
        permute_33 = torch.ops.aten.permute.default(arg57_1, [1, 0]);  arg57_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg58_1, view_64, permute_33);  arg58_1 = view_64 = permute_33 = None
        view_65 = torch.ops.aten.view.default(addmm_15, [4, 128, 128]);  addmm_15 = None
        view_66 = torch.ops.aten.view.default(add_25, [512, 256])
        permute_34 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg60_1, view_66, permute_34);  arg60_1 = view_66 = permute_34 = None
        view_67 = torch.ops.aten.view.default(addmm_16, [4, 128, 128]);  addmm_16 = None
        permute_35 = torch.ops.aten.permute.default(add_25, [0, 2, 1])
        convolution_4 = torch.ops.aten.convolution.default(permute_35, arg61_1, None, [1], [4], [1], False, [0], 256);  permute_35 = arg61_1 = None
        convolution_5 = torch.ops.aten.convolution.default(convolution_4, arg62_1, None, [1], [0], [1], False, [0], 1);  convolution_4 = arg62_1 = None
        add_26 = torch.ops.aten.add.Tensor(convolution_5, arg63_1);  convolution_5 = arg63_1 = None
        view_68 = torch.ops.aten.view.default(add_25, [512, 256])
        permute_37 = torch.ops.aten.permute.default(arg64_1, [1, 0]);  arg64_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg65_1, view_68, permute_37);  arg65_1 = view_68 = permute_37 = None
        view_69 = torch.ops.aten.view.default(addmm_17, [4, 128, 128]);  addmm_17 = None
        view_70 = torch.ops.aten.view.default(view_69, [4, 128, -1, 64])
        permute_38 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        view_71 = torch.ops.aten.view.default(view_65, [4, 128, -1, 64]);  view_65 = None
        permute_39 = torch.ops.aten.permute.default(view_71, [0, 2, 1, 3]);  view_71 = None
        view_72 = torch.ops.aten.view.default(view_67, [4, 128, -1, 64]);  view_67 = None
        permute_40 = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None
        permute_41 = torch.ops.aten.permute.default(add_26, [0, 2, 1]);  add_26 = None
        mul_20 = torch.ops.aten.mul.Tensor(permute_41, view_69);  permute_41 = view_69 = None
        permute_42 = torch.ops.aten.permute.default(arg66_1, [1, 0]);  arg66_1 = None
        clone_10 = torch.ops.aten.clone.default(mul_20, memory_format = torch.contiguous_format);  mul_20 = None
        view_73 = torch.ops.aten.view.default(clone_10, [512, 128]);  clone_10 = None
        mm_2 = torch.ops.aten.mm.default(view_73, permute_42);  view_73 = permute_42 = None
        view_74 = torch.ops.aten.view.default(mm_2, [4, 128, 18]);  mm_2 = None
        add_27 = torch.ops.aten.add.Tensor(view_74, arg67_1);  view_74 = arg67_1 = None
        view_75 = torch.ops.aten.view.default(add_27, [-1, 9, 1]);  add_27 = None
        amax_4 = torch.ops.aten.amax.default(view_75, [1], True)
        sub_9 = torch.ops.aten.sub.Tensor(view_75, amax_4);  view_75 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_9);  sub_9 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_4, [1], True)
        div_6 = torch.ops.aten.div.Tensor(exp_4, sum_7);  exp_4 = sum_7 = None
        view_76 = torch.ops.aten.view.default(add_25, [512, 256])
        permute_43 = torch.ops.aten.permute.default(arg68_1, [1, 0]);  arg68_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg69_1, view_76, permute_43);  arg69_1 = view_76 = permute_43 = None
        view_77 = torch.ops.aten.view.default(addmm_18, [4, 128, 128]);  addmm_18 = None
        constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(view_77, [0, 0, 4, 4], 0.0);  view_77 = None
        unfold_2 = torch.ops.aten.unfold.default(constant_pad_nd_2, 1, 9, 1);  constant_pad_nd_2 = None
        view_78 = torch.ops.aten.view.default(unfold_2, [4, 128, 2, 64, 9]);  unfold_2 = None
        view_79 = torch.ops.aten.view.default(div_6, [4, 128, 2, 1, 9]);  div_6 = None
        mul_21 = torch.ops.aten.mul.Tensor(view_78, view_79);  view_78 = view_79 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_21, [-1]);  mul_21 = None
        permute_44 = torch.ops.aten.permute.default(permute_39, [0, 1, 3, 2]);  permute_39 = None
        expand_10 = torch.ops.aten.expand.default(permute_38, [4, 2, 128, 64]);  permute_38 = None
        clone_11 = torch.ops.aten.clone.default(expand_10, memory_format = torch.contiguous_format);  expand_10 = None
        view_81 = torch.ops.aten.view.default(clone_11, [8, 128, 64]);  clone_11 = None
        expand_11 = torch.ops.aten.expand.default(permute_44, [4, 2, 64, 128]);  permute_44 = None
        clone_12 = torch.ops.aten.clone.default(expand_11, memory_format = torch.contiguous_format);  expand_11 = None
        view_82 = torch.ops.aten.view.default(clone_12, [8, 64, 128]);  clone_12 = None
        bmm_4 = torch.ops.aten.bmm.default(view_81, view_82);  view_81 = view_82 = None
        view_83 = torch.ops.aten.view.default(bmm_4, [4, 2, 128, 128]);  bmm_4 = None
        div_7 = torch.ops.aten.div.Tensor(view_83, 8.0);  view_83 = None
        add_28 = torch.ops.aten.add.Tensor(div_7, where);  div_7 = None
        amax_5 = torch.ops.aten.amax.default(add_28, [-1], True)
        sub_10 = torch.ops.aten.sub.Tensor(add_28, amax_5);  add_28 = amax_5 = None
        exp_5 = torch.ops.aten.exp.default(sub_10);  sub_10 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_5, [-1], True)
        div_8 = torch.ops.aten.div.Tensor(exp_5, sum_9);  exp_5 = sum_9 = None
        expand_12 = torch.ops.aten.expand.default(div_8, [4, 2, 128, 128]);  div_8 = None
        view_84 = torch.ops.aten.view.default(expand_12, [8, 128, 128]);  expand_12 = None
        expand_13 = torch.ops.aten.expand.default(permute_40, [4, 2, 128, 64]);  permute_40 = None
        clone_13 = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_85 = torch.ops.aten.view.default(clone_13, [8, 128, 64]);  clone_13 = None
        bmm_5 = torch.ops.aten.bmm.default(view_84, view_85);  view_84 = view_85 = None
        view_86 = torch.ops.aten.view.default(bmm_5, [4, 2, 128, 64]);  bmm_5 = None
        permute_45 = torch.ops.aten.permute.default(view_86, [0, 2, 1, 3]);  view_86 = None
        clone_14 = torch.ops.aten.clone.default(permute_45, memory_format = torch.contiguous_format);  permute_45 = None
        cat_2 = torch.ops.aten.cat.default([clone_14, sum_8], 2);  clone_14 = sum_8 = None
        view_88 = torch.ops.aten.view.default(cat_2, [4, 128, 256]);  cat_2 = None
        view_89 = torch.ops.aten.view.default(view_88, [512, 256]);  view_88 = None
        permute_46 = torch.ops.aten.permute.default(arg70_1, [1, 0]);  arg70_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg71_1, view_89, permute_46);  arg71_1 = view_89 = permute_46 = None
        view_90 = torch.ops.aten.view.default(addmm_19, [4, 128, 256]);  addmm_19 = None
        add_29 = torch.ops.aten.add.Tensor(view_90, add_25);  view_90 = add_25 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_10, 1e-12);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_29, getitem_11);  add_29 = getitem_11 = None
        mul_22 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_5);  sub_11 = rsqrt_5 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_22, arg72_1);  mul_22 = arg72_1 = None
        add_31 = torch.ops.aten.add.Tensor(mul_23, arg73_1);  mul_23 = arg73_1 = None
        view_91 = torch.ops.aten.view.default(add_31, [512, 256])
        permute_47 = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg75_1, view_91, permute_47);  arg75_1 = view_91 = permute_47 = None
        view_92 = torch.ops.aten.view.default(addmm_20, [4, 128, 1024]);  addmm_20 = None
        mul_24 = torch.ops.aten.mul.Tensor(view_92, 0.5)
        mul_25 = torch.ops.aten.mul.Tensor(view_92, 0.7071067811865476);  view_92 = None
        erf_2 = torch.ops.aten.erf.default(mul_25);  mul_25 = None
        add_32 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_24, add_32);  mul_24 = add_32 = None
        view_93 = torch.ops.aten.view.default(mul_26, [512, 1024]);  mul_26 = None
        permute_48 = torch.ops.aten.permute.default(arg76_1, [1, 0]);  arg76_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg77_1, view_93, permute_48);  arg77_1 = view_93 = permute_48 = None
        view_94 = torch.ops.aten.view.default(addmm_21, [4, 128, 256]);  addmm_21 = None
        add_33 = torch.ops.aten.add.Tensor(view_94, add_31);  view_94 = add_31 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_33, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_34 = torch.ops.aten.add.Tensor(getitem_12, 1e-12);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_33, getitem_13);  add_33 = getitem_13 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_6);  sub_12 = rsqrt_6 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, arg78_1);  mul_27 = arg78_1 = None
        add_35 = torch.ops.aten.add.Tensor(mul_28, arg79_1);  mul_28 = arg79_1 = None
        view_95 = torch.ops.aten.view.default(add_35, [512, 256])
        permute_49 = torch.ops.aten.permute.default(arg80_1, [1, 0]);  arg80_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg81_1, view_95, permute_49);  arg81_1 = view_95 = permute_49 = None
        view_96 = torch.ops.aten.view.default(addmm_22, [4, 128, 128]);  addmm_22 = None
        view_97 = torch.ops.aten.view.default(add_35, [512, 256])
        permute_50 = torch.ops.aten.permute.default(arg82_1, [1, 0]);  arg82_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg83_1, view_97, permute_50);  arg83_1 = view_97 = permute_50 = None
        view_98 = torch.ops.aten.view.default(addmm_23, [4, 128, 128]);  addmm_23 = None
        permute_51 = torch.ops.aten.permute.default(add_35, [0, 2, 1])
        convolution_6 = torch.ops.aten.convolution.default(permute_51, arg84_1, None, [1], [4], [1], False, [0], 256);  permute_51 = arg84_1 = None
        convolution_7 = torch.ops.aten.convolution.default(convolution_6, arg85_1, None, [1], [0], [1], False, [0], 1);  convolution_6 = arg85_1 = None
        add_36 = torch.ops.aten.add.Tensor(convolution_7, arg86_1);  convolution_7 = arg86_1 = None
        view_99 = torch.ops.aten.view.default(add_35, [512, 256])
        permute_53 = torch.ops.aten.permute.default(arg87_1, [1, 0]);  arg87_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg88_1, view_99, permute_53);  arg88_1 = view_99 = permute_53 = None
        view_100 = torch.ops.aten.view.default(addmm_24, [4, 128, 128]);  addmm_24 = None
        view_101 = torch.ops.aten.view.default(view_100, [4, 128, -1, 64])
        permute_54 = torch.ops.aten.permute.default(view_101, [0, 2, 1, 3]);  view_101 = None
        view_102 = torch.ops.aten.view.default(view_96, [4, 128, -1, 64]);  view_96 = None
        permute_55 = torch.ops.aten.permute.default(view_102, [0, 2, 1, 3]);  view_102 = None
        view_103 = torch.ops.aten.view.default(view_98, [4, 128, -1, 64]);  view_98 = None
        permute_56 = torch.ops.aten.permute.default(view_103, [0, 2, 1, 3]);  view_103 = None
        permute_57 = torch.ops.aten.permute.default(add_36, [0, 2, 1]);  add_36 = None
        mul_29 = torch.ops.aten.mul.Tensor(permute_57, view_100);  permute_57 = view_100 = None
        permute_58 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        clone_15 = torch.ops.aten.clone.default(mul_29, memory_format = torch.contiguous_format);  mul_29 = None
        view_104 = torch.ops.aten.view.default(clone_15, [512, 128]);  clone_15 = None
        mm_3 = torch.ops.aten.mm.default(view_104, permute_58);  view_104 = permute_58 = None
        view_105 = torch.ops.aten.view.default(mm_3, [4, 128, 18]);  mm_3 = None
        add_37 = torch.ops.aten.add.Tensor(view_105, arg90_1);  view_105 = arg90_1 = None
        view_106 = torch.ops.aten.view.default(add_37, [-1, 9, 1]);  add_37 = None
        amax_6 = torch.ops.aten.amax.default(view_106, [1], True)
        sub_13 = torch.ops.aten.sub.Tensor(view_106, amax_6);  view_106 = amax_6 = None
        exp_6 = torch.ops.aten.exp.default(sub_13);  sub_13 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(exp_6, [1], True)
        div_9 = torch.ops.aten.div.Tensor(exp_6, sum_10);  exp_6 = sum_10 = None
        view_107 = torch.ops.aten.view.default(add_35, [512, 256])
        permute_59 = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg92_1, view_107, permute_59);  arg92_1 = view_107 = permute_59 = None
        view_108 = torch.ops.aten.view.default(addmm_25, [4, 128, 128]);  addmm_25 = None
        constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(view_108, [0, 0, 4, 4], 0.0);  view_108 = None
        unfold_3 = torch.ops.aten.unfold.default(constant_pad_nd_3, 1, 9, 1);  constant_pad_nd_3 = None
        view_109 = torch.ops.aten.view.default(unfold_3, [4, 128, 2, 64, 9]);  unfold_3 = None
        view_110 = torch.ops.aten.view.default(div_9, [4, 128, 2, 1, 9]);  div_9 = None
        mul_30 = torch.ops.aten.mul.Tensor(view_109, view_110);  view_109 = view_110 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_30, [-1]);  mul_30 = None
        permute_60 = torch.ops.aten.permute.default(permute_55, [0, 1, 3, 2]);  permute_55 = None
        expand_14 = torch.ops.aten.expand.default(permute_54, [4, 2, 128, 64]);  permute_54 = None
        clone_16 = torch.ops.aten.clone.default(expand_14, memory_format = torch.contiguous_format);  expand_14 = None
        view_112 = torch.ops.aten.view.default(clone_16, [8, 128, 64]);  clone_16 = None
        expand_15 = torch.ops.aten.expand.default(permute_60, [4, 2, 64, 128]);  permute_60 = None
        clone_17 = torch.ops.aten.clone.default(expand_15, memory_format = torch.contiguous_format);  expand_15 = None
        view_113 = torch.ops.aten.view.default(clone_17, [8, 64, 128]);  clone_17 = None
        bmm_6 = torch.ops.aten.bmm.default(view_112, view_113);  view_112 = view_113 = None
        view_114 = torch.ops.aten.view.default(bmm_6, [4, 2, 128, 128]);  bmm_6 = None
        div_10 = torch.ops.aten.div.Tensor(view_114, 8.0);  view_114 = None
        add_38 = torch.ops.aten.add.Tensor(div_10, where);  div_10 = None
        amax_7 = torch.ops.aten.amax.default(add_38, [-1], True)
        sub_14 = torch.ops.aten.sub.Tensor(add_38, amax_7);  add_38 = amax_7 = None
        exp_7 = torch.ops.aten.exp.default(sub_14);  sub_14 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(exp_7, [-1], True)
        div_11 = torch.ops.aten.div.Tensor(exp_7, sum_12);  exp_7 = sum_12 = None
        expand_16 = torch.ops.aten.expand.default(div_11, [4, 2, 128, 128]);  div_11 = None
        view_115 = torch.ops.aten.view.default(expand_16, [8, 128, 128]);  expand_16 = None
        expand_17 = torch.ops.aten.expand.default(permute_56, [4, 2, 128, 64]);  permute_56 = None
        clone_18 = torch.ops.aten.clone.default(expand_17, memory_format = torch.contiguous_format);  expand_17 = None
        view_116 = torch.ops.aten.view.default(clone_18, [8, 128, 64]);  clone_18 = None
        bmm_7 = torch.ops.aten.bmm.default(view_115, view_116);  view_115 = view_116 = None
        view_117 = torch.ops.aten.view.default(bmm_7, [4, 2, 128, 64]);  bmm_7 = None
        permute_61 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None
        clone_19 = torch.ops.aten.clone.default(permute_61, memory_format = torch.contiguous_format);  permute_61 = None
        cat_3 = torch.ops.aten.cat.default([clone_19, sum_11], 2);  clone_19 = sum_11 = None
        view_119 = torch.ops.aten.view.default(cat_3, [4, 128, 256]);  cat_3 = None
        view_120 = torch.ops.aten.view.default(view_119, [512, 256]);  view_119 = None
        permute_62 = torch.ops.aten.permute.default(arg93_1, [1, 0]);  arg93_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg94_1, view_120, permute_62);  arg94_1 = view_120 = permute_62 = None
        view_121 = torch.ops.aten.view.default(addmm_26, [4, 128, 256]);  addmm_26 = None
        add_39 = torch.ops.aten.add.Tensor(view_121, add_35);  view_121 = add_35 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_39, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_40 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_39, getitem_15);  add_39 = getitem_15 = None
        mul_31 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_7);  sub_15 = rsqrt_7 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_31, arg95_1);  mul_31 = arg95_1 = None
        add_41 = torch.ops.aten.add.Tensor(mul_32, arg96_1);  mul_32 = arg96_1 = None
        view_122 = torch.ops.aten.view.default(add_41, [512, 256])
        permute_63 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg98_1, view_122, permute_63);  arg98_1 = view_122 = permute_63 = None
        view_123 = torch.ops.aten.view.default(addmm_27, [4, 128, 1024]);  addmm_27 = None
        mul_33 = torch.ops.aten.mul.Tensor(view_123, 0.5)
        mul_34 = torch.ops.aten.mul.Tensor(view_123, 0.7071067811865476);  view_123 = None
        erf_3 = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_42 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_33, add_42);  mul_33 = add_42 = None
        view_124 = torch.ops.aten.view.default(mul_35, [512, 1024]);  mul_35 = None
        permute_64 = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg100_1, view_124, permute_64);  arg100_1 = view_124 = permute_64 = None
        view_125 = torch.ops.aten.view.default(addmm_28, [4, 128, 256]);  addmm_28 = None
        add_43 = torch.ops.aten.add.Tensor(view_125, add_41);  view_125 = add_41 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_43, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_44 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_43, getitem_17);  add_43 = getitem_17 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_8);  sub_16 = rsqrt_8 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg101_1);  mul_36 = arg101_1 = None
        add_45 = torch.ops.aten.add.Tensor(mul_37, arg102_1);  mul_37 = arg102_1 = None
        view_126 = torch.ops.aten.view.default(add_45, [512, 256])
        permute_65 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg104_1, view_126, permute_65);  arg104_1 = view_126 = permute_65 = None
        view_127 = torch.ops.aten.view.default(addmm_29, [4, 128, 128]);  addmm_29 = None
        view_128 = torch.ops.aten.view.default(add_45, [512, 256])
        permute_66 = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg106_1, view_128, permute_66);  arg106_1 = view_128 = permute_66 = None
        view_129 = torch.ops.aten.view.default(addmm_30, [4, 128, 128]);  addmm_30 = None
        permute_67 = torch.ops.aten.permute.default(add_45, [0, 2, 1])
        convolution_8 = torch.ops.aten.convolution.default(permute_67, arg107_1, None, [1], [4], [1], False, [0], 256);  permute_67 = arg107_1 = None
        convolution_9 = torch.ops.aten.convolution.default(convolution_8, arg108_1, None, [1], [0], [1], False, [0], 1);  convolution_8 = arg108_1 = None
        add_46 = torch.ops.aten.add.Tensor(convolution_9, arg109_1);  convolution_9 = arg109_1 = None
        view_130 = torch.ops.aten.view.default(add_45, [512, 256])
        permute_69 = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg111_1, view_130, permute_69);  arg111_1 = view_130 = permute_69 = None
        view_131 = torch.ops.aten.view.default(addmm_31, [4, 128, 128]);  addmm_31 = None
        view_132 = torch.ops.aten.view.default(view_131, [4, 128, -1, 64])
        permute_70 = torch.ops.aten.permute.default(view_132, [0, 2, 1, 3]);  view_132 = None
        view_133 = torch.ops.aten.view.default(view_127, [4, 128, -1, 64]);  view_127 = None
        permute_71 = torch.ops.aten.permute.default(view_133, [0, 2, 1, 3]);  view_133 = None
        view_134 = torch.ops.aten.view.default(view_129, [4, 128, -1, 64]);  view_129 = None
        permute_72 = torch.ops.aten.permute.default(view_134, [0, 2, 1, 3]);  view_134 = None
        permute_73 = torch.ops.aten.permute.default(add_46, [0, 2, 1]);  add_46 = None
        mul_38 = torch.ops.aten.mul.Tensor(permute_73, view_131);  permute_73 = view_131 = None
        permute_74 = torch.ops.aten.permute.default(arg112_1, [1, 0]);  arg112_1 = None
        clone_20 = torch.ops.aten.clone.default(mul_38, memory_format = torch.contiguous_format);  mul_38 = None
        view_135 = torch.ops.aten.view.default(clone_20, [512, 128]);  clone_20 = None
        mm_4 = torch.ops.aten.mm.default(view_135, permute_74);  view_135 = permute_74 = None
        view_136 = torch.ops.aten.view.default(mm_4, [4, 128, 18]);  mm_4 = None
        add_47 = torch.ops.aten.add.Tensor(view_136, arg113_1);  view_136 = arg113_1 = None
        view_137 = torch.ops.aten.view.default(add_47, [-1, 9, 1]);  add_47 = None
        amax_8 = torch.ops.aten.amax.default(view_137, [1], True)
        sub_17 = torch.ops.aten.sub.Tensor(view_137, amax_8);  view_137 = amax_8 = None
        exp_8 = torch.ops.aten.exp.default(sub_17);  sub_17 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(exp_8, [1], True)
        div_12 = torch.ops.aten.div.Tensor(exp_8, sum_13);  exp_8 = sum_13 = None
        view_138 = torch.ops.aten.view.default(add_45, [512, 256])
        permute_75 = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg115_1, view_138, permute_75);  arg115_1 = view_138 = permute_75 = None
        view_139 = torch.ops.aten.view.default(addmm_32, [4, 128, 128]);  addmm_32 = None
        constant_pad_nd_4 = torch.ops.aten.constant_pad_nd.default(view_139, [0, 0, 4, 4], 0.0);  view_139 = None
        unfold_4 = torch.ops.aten.unfold.default(constant_pad_nd_4, 1, 9, 1);  constant_pad_nd_4 = None
        view_140 = torch.ops.aten.view.default(unfold_4, [4, 128, 2, 64, 9]);  unfold_4 = None
        view_141 = torch.ops.aten.view.default(div_12, [4, 128, 2, 1, 9]);  div_12 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_140, view_141);  view_140 = view_141 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_39, [-1]);  mul_39 = None
        permute_76 = torch.ops.aten.permute.default(permute_71, [0, 1, 3, 2]);  permute_71 = None
        expand_18 = torch.ops.aten.expand.default(permute_70, [4, 2, 128, 64]);  permute_70 = None
        clone_21 = torch.ops.aten.clone.default(expand_18, memory_format = torch.contiguous_format);  expand_18 = None
        view_143 = torch.ops.aten.view.default(clone_21, [8, 128, 64]);  clone_21 = None
        expand_19 = torch.ops.aten.expand.default(permute_76, [4, 2, 64, 128]);  permute_76 = None
        clone_22 = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_144 = torch.ops.aten.view.default(clone_22, [8, 64, 128]);  clone_22 = None
        bmm_8 = torch.ops.aten.bmm.default(view_143, view_144);  view_143 = view_144 = None
        view_145 = torch.ops.aten.view.default(bmm_8, [4, 2, 128, 128]);  bmm_8 = None
        div_13 = torch.ops.aten.div.Tensor(view_145, 8.0);  view_145 = None
        add_48 = torch.ops.aten.add.Tensor(div_13, where);  div_13 = None
        amax_9 = torch.ops.aten.amax.default(add_48, [-1], True)
        sub_18 = torch.ops.aten.sub.Tensor(add_48, amax_9);  add_48 = amax_9 = None
        exp_9 = torch.ops.aten.exp.default(sub_18);  sub_18 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(exp_9, [-1], True)
        div_14 = torch.ops.aten.div.Tensor(exp_9, sum_15);  exp_9 = sum_15 = None
        expand_20 = torch.ops.aten.expand.default(div_14, [4, 2, 128, 128]);  div_14 = None
        view_146 = torch.ops.aten.view.default(expand_20, [8, 128, 128]);  expand_20 = None
        expand_21 = torch.ops.aten.expand.default(permute_72, [4, 2, 128, 64]);  permute_72 = None
        clone_23 = torch.ops.aten.clone.default(expand_21, memory_format = torch.contiguous_format);  expand_21 = None
        view_147 = torch.ops.aten.view.default(clone_23, [8, 128, 64]);  clone_23 = None
        bmm_9 = torch.ops.aten.bmm.default(view_146, view_147);  view_146 = view_147 = None
        view_148 = torch.ops.aten.view.default(bmm_9, [4, 2, 128, 64]);  bmm_9 = None
        permute_77 = torch.ops.aten.permute.default(view_148, [0, 2, 1, 3]);  view_148 = None
        clone_24 = torch.ops.aten.clone.default(permute_77, memory_format = torch.contiguous_format);  permute_77 = None
        cat_4 = torch.ops.aten.cat.default([clone_24, sum_14], 2);  clone_24 = sum_14 = None
        view_150 = torch.ops.aten.view.default(cat_4, [4, 128, 256]);  cat_4 = None
        view_151 = torch.ops.aten.view.default(view_150, [512, 256]);  view_150 = None
        permute_78 = torch.ops.aten.permute.default(arg116_1, [1, 0]);  arg116_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg117_1, view_151, permute_78);  arg117_1 = view_151 = permute_78 = None
        view_152 = torch.ops.aten.view.default(addmm_33, [4, 128, 256]);  addmm_33 = None
        add_49 = torch.ops.aten.add.Tensor(view_152, add_45);  view_152 = add_45 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_49, [2], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_50 = torch.ops.aten.add.Tensor(getitem_18, 1e-12);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_49, getitem_19);  add_49 = getitem_19 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_9);  sub_19 = rsqrt_9 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg118_1);  mul_40 = arg118_1 = None
        add_51 = torch.ops.aten.add.Tensor(mul_41, arg119_1);  mul_41 = arg119_1 = None
        view_153 = torch.ops.aten.view.default(add_51, [512, 256])
        permute_79 = torch.ops.aten.permute.default(arg120_1, [1, 0]);  arg120_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg121_1, view_153, permute_79);  arg121_1 = view_153 = permute_79 = None
        view_154 = torch.ops.aten.view.default(addmm_34, [4, 128, 1024]);  addmm_34 = None
        mul_42 = torch.ops.aten.mul.Tensor(view_154, 0.5)
        mul_43 = torch.ops.aten.mul.Tensor(view_154, 0.7071067811865476);  view_154 = None
        erf_4 = torch.ops.aten.erf.default(mul_43);  mul_43 = None
        add_52 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_42, add_52);  mul_42 = add_52 = None
        view_155 = torch.ops.aten.view.default(mul_44, [512, 1024]);  mul_44 = None
        permute_80 = torch.ops.aten.permute.default(arg122_1, [1, 0]);  arg122_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg123_1, view_155, permute_80);  arg123_1 = view_155 = permute_80 = None
        view_156 = torch.ops.aten.view.default(addmm_35, [4, 128, 256]);  addmm_35 = None
        add_53 = torch.ops.aten.add.Tensor(view_156, add_51);  view_156 = add_51 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_53, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_54 = torch.ops.aten.add.Tensor(getitem_20, 1e-12);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_53, getitem_21);  add_53 = getitem_21 = None
        mul_45 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_10);  sub_20 = rsqrt_10 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_45, arg124_1);  mul_45 = arg124_1 = None
        add_55 = torch.ops.aten.add.Tensor(mul_46, arg125_1);  mul_46 = arg125_1 = None
        view_157 = torch.ops.aten.view.default(add_55, [512, 256])
        permute_81 = torch.ops.aten.permute.default(arg126_1, [1, 0]);  arg126_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg127_1, view_157, permute_81);  arg127_1 = view_157 = permute_81 = None
        view_158 = torch.ops.aten.view.default(addmm_36, [4, 128, 128]);  addmm_36 = None
        view_159 = torch.ops.aten.view.default(add_55, [512, 256])
        permute_82 = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg129_1, view_159, permute_82);  arg129_1 = view_159 = permute_82 = None
        view_160 = torch.ops.aten.view.default(addmm_37, [4, 128, 128]);  addmm_37 = None
        permute_83 = torch.ops.aten.permute.default(add_55, [0, 2, 1])
        convolution_10 = torch.ops.aten.convolution.default(permute_83, arg130_1, None, [1], [4], [1], False, [0], 256);  permute_83 = arg130_1 = None
        convolution_11 = torch.ops.aten.convolution.default(convolution_10, arg131_1, None, [1], [0], [1], False, [0], 1);  convolution_10 = arg131_1 = None
        add_56 = torch.ops.aten.add.Tensor(convolution_11, arg132_1);  convolution_11 = arg132_1 = None
        view_161 = torch.ops.aten.view.default(add_55, [512, 256])
        permute_85 = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg134_1, view_161, permute_85);  arg134_1 = view_161 = permute_85 = None
        view_162 = torch.ops.aten.view.default(addmm_38, [4, 128, 128]);  addmm_38 = None
        view_163 = torch.ops.aten.view.default(view_162, [4, 128, -1, 64])
        permute_86 = torch.ops.aten.permute.default(view_163, [0, 2, 1, 3]);  view_163 = None
        view_164 = torch.ops.aten.view.default(view_158, [4, 128, -1, 64]);  view_158 = None
        permute_87 = torch.ops.aten.permute.default(view_164, [0, 2, 1, 3]);  view_164 = None
        view_165 = torch.ops.aten.view.default(view_160, [4, 128, -1, 64]);  view_160 = None
        permute_88 = torch.ops.aten.permute.default(view_165, [0, 2, 1, 3]);  view_165 = None
        permute_89 = torch.ops.aten.permute.default(add_56, [0, 2, 1]);  add_56 = None
        mul_47 = torch.ops.aten.mul.Tensor(permute_89, view_162);  permute_89 = view_162 = None
        permute_90 = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        clone_25 = torch.ops.aten.clone.default(mul_47, memory_format = torch.contiguous_format);  mul_47 = None
        view_166 = torch.ops.aten.view.default(clone_25, [512, 128]);  clone_25 = None
        mm_5 = torch.ops.aten.mm.default(view_166, permute_90);  view_166 = permute_90 = None
        view_167 = torch.ops.aten.view.default(mm_5, [4, 128, 18]);  mm_5 = None
        add_57 = torch.ops.aten.add.Tensor(view_167, arg136_1);  view_167 = arg136_1 = None
        view_168 = torch.ops.aten.view.default(add_57, [-1, 9, 1]);  add_57 = None
        amax_10 = torch.ops.aten.amax.default(view_168, [1], True)
        sub_21 = torch.ops.aten.sub.Tensor(view_168, amax_10);  view_168 = amax_10 = None
        exp_10 = torch.ops.aten.exp.default(sub_21);  sub_21 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(exp_10, [1], True)
        div_15 = torch.ops.aten.div.Tensor(exp_10, sum_16);  exp_10 = sum_16 = None
        view_169 = torch.ops.aten.view.default(add_55, [512, 256])
        permute_91 = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg138_1, view_169, permute_91);  arg138_1 = view_169 = permute_91 = None
        view_170 = torch.ops.aten.view.default(addmm_39, [4, 128, 128]);  addmm_39 = None
        constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(view_170, [0, 0, 4, 4], 0.0);  view_170 = None
        unfold_5 = torch.ops.aten.unfold.default(constant_pad_nd_5, 1, 9, 1);  constant_pad_nd_5 = None
        view_171 = torch.ops.aten.view.default(unfold_5, [4, 128, 2, 64, 9]);  unfold_5 = None
        view_172 = torch.ops.aten.view.default(div_15, [4, 128, 2, 1, 9]);  div_15 = None
        mul_48 = torch.ops.aten.mul.Tensor(view_171, view_172);  view_171 = view_172 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(mul_48, [-1]);  mul_48 = None
        permute_92 = torch.ops.aten.permute.default(permute_87, [0, 1, 3, 2]);  permute_87 = None
        expand_22 = torch.ops.aten.expand.default(permute_86, [4, 2, 128, 64]);  permute_86 = None
        clone_26 = torch.ops.aten.clone.default(expand_22, memory_format = torch.contiguous_format);  expand_22 = None
        view_174 = torch.ops.aten.view.default(clone_26, [8, 128, 64]);  clone_26 = None
        expand_23 = torch.ops.aten.expand.default(permute_92, [4, 2, 64, 128]);  permute_92 = None
        clone_27 = torch.ops.aten.clone.default(expand_23, memory_format = torch.contiguous_format);  expand_23 = None
        view_175 = torch.ops.aten.view.default(clone_27, [8, 64, 128]);  clone_27 = None
        bmm_10 = torch.ops.aten.bmm.default(view_174, view_175);  view_174 = view_175 = None
        view_176 = torch.ops.aten.view.default(bmm_10, [4, 2, 128, 128]);  bmm_10 = None
        div_16 = torch.ops.aten.div.Tensor(view_176, 8.0);  view_176 = None
        add_58 = torch.ops.aten.add.Tensor(div_16, where);  div_16 = None
        amax_11 = torch.ops.aten.amax.default(add_58, [-1], True)
        sub_22 = torch.ops.aten.sub.Tensor(add_58, amax_11);  add_58 = amax_11 = None
        exp_11 = torch.ops.aten.exp.default(sub_22);  sub_22 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(exp_11, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_11, sum_18);  exp_11 = sum_18 = None
        expand_24 = torch.ops.aten.expand.default(div_17, [4, 2, 128, 128]);  div_17 = None
        view_177 = torch.ops.aten.view.default(expand_24, [8, 128, 128]);  expand_24 = None
        expand_25 = torch.ops.aten.expand.default(permute_88, [4, 2, 128, 64]);  permute_88 = None
        clone_28 = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_178 = torch.ops.aten.view.default(clone_28, [8, 128, 64]);  clone_28 = None
        bmm_11 = torch.ops.aten.bmm.default(view_177, view_178);  view_177 = view_178 = None
        view_179 = torch.ops.aten.view.default(bmm_11, [4, 2, 128, 64]);  bmm_11 = None
        permute_93 = torch.ops.aten.permute.default(view_179, [0, 2, 1, 3]);  view_179 = None
        clone_29 = torch.ops.aten.clone.default(permute_93, memory_format = torch.contiguous_format);  permute_93 = None
        cat_5 = torch.ops.aten.cat.default([clone_29, sum_17], 2);  clone_29 = sum_17 = None
        view_181 = torch.ops.aten.view.default(cat_5, [4, 128, 256]);  cat_5 = None
        view_182 = torch.ops.aten.view.default(view_181, [512, 256]);  view_181 = None
        permute_94 = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg140_1, view_182, permute_94);  arg140_1 = view_182 = permute_94 = None
        view_183 = torch.ops.aten.view.default(addmm_40, [4, 128, 256]);  addmm_40 = None
        add_59 = torch.ops.aten.add.Tensor(view_183, add_55);  view_183 = add_55 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_59, getitem_23);  add_59 = getitem_23 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_11);  sub_23 = rsqrt_11 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg141_1);  mul_49 = arg141_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_50, arg142_1);  mul_50 = arg142_1 = None
        view_184 = torch.ops.aten.view.default(add_61, [512, 256])
        permute_95 = torch.ops.aten.permute.default(arg143_1, [1, 0]);  arg143_1 = None
        addmm_41 = torch.ops.aten.addmm.default(arg144_1, view_184, permute_95);  arg144_1 = view_184 = permute_95 = None
        view_185 = torch.ops.aten.view.default(addmm_41, [4, 128, 1024]);  addmm_41 = None
        mul_51 = torch.ops.aten.mul.Tensor(view_185, 0.5)
        mul_52 = torch.ops.aten.mul.Tensor(view_185, 0.7071067811865476);  view_185 = None
        erf_5 = torch.ops.aten.erf.default(mul_52);  mul_52 = None
        add_62 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_51, add_62);  mul_51 = add_62 = None
        view_186 = torch.ops.aten.view.default(mul_53, [512, 1024]);  mul_53 = None
        permute_96 = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_42 = torch.ops.aten.addmm.default(arg146_1, view_186, permute_96);  arg146_1 = view_186 = permute_96 = None
        view_187 = torch.ops.aten.view.default(addmm_42, [4, 128, 256]);  addmm_42 = None
        add_63 = torch.ops.aten.add.Tensor(view_187, add_61);  view_187 = add_61 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_63, getitem_25);  add_63 = getitem_25 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_12);  sub_24 = rsqrt_12 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, arg147_1);  mul_54 = arg147_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_55, arg148_1);  mul_55 = arg148_1 = None
        view_188 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_97 = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        addmm_43 = torch.ops.aten.addmm.default(arg150_1, view_188, permute_97);  arg150_1 = view_188 = permute_97 = None
        view_189 = torch.ops.aten.view.default(addmm_43, [4, 128, 128]);  addmm_43 = None
        view_190 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_98 = torch.ops.aten.permute.default(arg151_1, [1, 0]);  arg151_1 = None
        addmm_44 = torch.ops.aten.addmm.default(arg152_1, view_190, permute_98);  arg152_1 = view_190 = permute_98 = None
        view_191 = torch.ops.aten.view.default(addmm_44, [4, 128, 128]);  addmm_44 = None
        permute_99 = torch.ops.aten.permute.default(add_65, [0, 2, 1])
        convolution_12 = torch.ops.aten.convolution.default(permute_99, arg153_1, None, [1], [4], [1], False, [0], 256);  permute_99 = arg153_1 = None
        convolution_13 = torch.ops.aten.convolution.default(convolution_12, arg154_1, None, [1], [0], [1], False, [0], 1);  convolution_12 = arg154_1 = None
        add_66 = torch.ops.aten.add.Tensor(convolution_13, arg155_1);  convolution_13 = arg155_1 = None
        view_192 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_101 = torch.ops.aten.permute.default(arg156_1, [1, 0]);  arg156_1 = None
        addmm_45 = torch.ops.aten.addmm.default(arg157_1, view_192, permute_101);  arg157_1 = view_192 = permute_101 = None
        view_193 = torch.ops.aten.view.default(addmm_45, [4, 128, 128]);  addmm_45 = None
        view_194 = torch.ops.aten.view.default(view_193, [4, 128, -1, 64])
        permute_102 = torch.ops.aten.permute.default(view_194, [0, 2, 1, 3]);  view_194 = None
        view_195 = torch.ops.aten.view.default(view_189, [4, 128, -1, 64]);  view_189 = None
        permute_103 = torch.ops.aten.permute.default(view_195, [0, 2, 1, 3]);  view_195 = None
        view_196 = torch.ops.aten.view.default(view_191, [4, 128, -1, 64]);  view_191 = None
        permute_104 = torch.ops.aten.permute.default(view_196, [0, 2, 1, 3]);  view_196 = None
        permute_105 = torch.ops.aten.permute.default(add_66, [0, 2, 1]);  add_66 = None
        mul_56 = torch.ops.aten.mul.Tensor(permute_105, view_193);  permute_105 = view_193 = None
        permute_106 = torch.ops.aten.permute.default(arg158_1, [1, 0]);  arg158_1 = None
        clone_30 = torch.ops.aten.clone.default(mul_56, memory_format = torch.contiguous_format);  mul_56 = None
        view_197 = torch.ops.aten.view.default(clone_30, [512, 128]);  clone_30 = None
        mm_6 = torch.ops.aten.mm.default(view_197, permute_106);  view_197 = permute_106 = None
        view_198 = torch.ops.aten.view.default(mm_6, [4, 128, 18]);  mm_6 = None
        add_67 = torch.ops.aten.add.Tensor(view_198, arg159_1);  view_198 = arg159_1 = None
        view_199 = torch.ops.aten.view.default(add_67, [-1, 9, 1]);  add_67 = None
        amax_12 = torch.ops.aten.amax.default(view_199, [1], True)
        sub_25 = torch.ops.aten.sub.Tensor(view_199, amax_12);  view_199 = amax_12 = None
        exp_12 = torch.ops.aten.exp.default(sub_25);  sub_25 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(exp_12, [1], True)
        div_18 = torch.ops.aten.div.Tensor(exp_12, sum_19);  exp_12 = sum_19 = None
        view_200 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_107 = torch.ops.aten.permute.default(arg160_1, [1, 0]);  arg160_1 = None
        addmm_46 = torch.ops.aten.addmm.default(arg161_1, view_200, permute_107);  arg161_1 = view_200 = permute_107 = None
        view_201 = torch.ops.aten.view.default(addmm_46, [4, 128, 128]);  addmm_46 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(view_201, [0, 0, 4, 4], 0.0);  view_201 = None
        unfold_6 = torch.ops.aten.unfold.default(constant_pad_nd_6, 1, 9, 1);  constant_pad_nd_6 = None
        view_202 = torch.ops.aten.view.default(unfold_6, [4, 128, 2, 64, 9]);  unfold_6 = None
        view_203 = torch.ops.aten.view.default(div_18, [4, 128, 2, 1, 9]);  div_18 = None
        mul_57 = torch.ops.aten.mul.Tensor(view_202, view_203);  view_202 = view_203 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_57, [-1]);  mul_57 = None
        permute_108 = torch.ops.aten.permute.default(permute_103, [0, 1, 3, 2]);  permute_103 = None
        expand_26 = torch.ops.aten.expand.default(permute_102, [4, 2, 128, 64]);  permute_102 = None
        clone_31 = torch.ops.aten.clone.default(expand_26, memory_format = torch.contiguous_format);  expand_26 = None
        view_205 = torch.ops.aten.view.default(clone_31, [8, 128, 64]);  clone_31 = None
        expand_27 = torch.ops.aten.expand.default(permute_108, [4, 2, 64, 128]);  permute_108 = None
        clone_32 = torch.ops.aten.clone.default(expand_27, memory_format = torch.contiguous_format);  expand_27 = None
        view_206 = torch.ops.aten.view.default(clone_32, [8, 64, 128]);  clone_32 = None
        bmm_12 = torch.ops.aten.bmm.default(view_205, view_206);  view_205 = view_206 = None
        view_207 = torch.ops.aten.view.default(bmm_12, [4, 2, 128, 128]);  bmm_12 = None
        div_19 = torch.ops.aten.div.Tensor(view_207, 8.0);  view_207 = None
        add_68 = torch.ops.aten.add.Tensor(div_19, where);  div_19 = None
        amax_13 = torch.ops.aten.amax.default(add_68, [-1], True)
        sub_26 = torch.ops.aten.sub.Tensor(add_68, amax_13);  add_68 = amax_13 = None
        exp_13 = torch.ops.aten.exp.default(sub_26);  sub_26 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(exp_13, [-1], True)
        div_20 = torch.ops.aten.div.Tensor(exp_13, sum_21);  exp_13 = sum_21 = None
        expand_28 = torch.ops.aten.expand.default(div_20, [4, 2, 128, 128]);  div_20 = None
        view_208 = torch.ops.aten.view.default(expand_28, [8, 128, 128]);  expand_28 = None
        expand_29 = torch.ops.aten.expand.default(permute_104, [4, 2, 128, 64]);  permute_104 = None
        clone_33 = torch.ops.aten.clone.default(expand_29, memory_format = torch.contiguous_format);  expand_29 = None
        view_209 = torch.ops.aten.view.default(clone_33, [8, 128, 64]);  clone_33 = None
        bmm_13 = torch.ops.aten.bmm.default(view_208, view_209);  view_208 = view_209 = None
        view_210 = torch.ops.aten.view.default(bmm_13, [4, 2, 128, 64]);  bmm_13 = None
        permute_109 = torch.ops.aten.permute.default(view_210, [0, 2, 1, 3]);  view_210 = None
        clone_34 = torch.ops.aten.clone.default(permute_109, memory_format = torch.contiguous_format);  permute_109 = None
        cat_6 = torch.ops.aten.cat.default([clone_34, sum_20], 2);  clone_34 = sum_20 = None
        view_212 = torch.ops.aten.view.default(cat_6, [4, 128, 256]);  cat_6 = None
        view_213 = torch.ops.aten.view.default(view_212, [512, 256]);  view_212 = None
        permute_110 = torch.ops.aten.permute.default(arg162_1, [1, 0]);  arg162_1 = None
        addmm_47 = torch.ops.aten.addmm.default(arg163_1, view_213, permute_110);  arg163_1 = view_213 = permute_110 = None
        view_214 = torch.ops.aten.view.default(addmm_47, [4, 128, 256]);  addmm_47 = None
        add_69 = torch.ops.aten.add.Tensor(view_214, add_65);  view_214 = add_65 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_69, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_70 = torch.ops.aten.add.Tensor(getitem_26, 1e-12);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_69, getitem_27);  add_69 = getitem_27 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_13);  sub_27 = rsqrt_13 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg164_1);  mul_58 = arg164_1 = None
        add_71 = torch.ops.aten.add.Tensor(mul_59, arg165_1);  mul_59 = arg165_1 = None
        view_215 = torch.ops.aten.view.default(add_71, [512, 256])
        permute_111 = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        addmm_48 = torch.ops.aten.addmm.default(arg167_1, view_215, permute_111);  arg167_1 = view_215 = permute_111 = None
        view_216 = torch.ops.aten.view.default(addmm_48, [4, 128, 1024]);  addmm_48 = None
        mul_60 = torch.ops.aten.mul.Tensor(view_216, 0.5)
        mul_61 = torch.ops.aten.mul.Tensor(view_216, 0.7071067811865476);  view_216 = None
        erf_6 = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_72 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_60, add_72);  mul_60 = add_72 = None
        view_217 = torch.ops.aten.view.default(mul_62, [512, 1024]);  mul_62 = None
        permute_112 = torch.ops.aten.permute.default(arg168_1, [1, 0]);  arg168_1 = None
        addmm_49 = torch.ops.aten.addmm.default(arg169_1, view_217, permute_112);  arg169_1 = view_217 = permute_112 = None
        view_218 = torch.ops.aten.view.default(addmm_49, [4, 128, 256]);  addmm_49 = None
        add_73 = torch.ops.aten.add.Tensor(view_218, add_71);  view_218 = add_71 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_28, 1e-12);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_73, getitem_29);  add_73 = getitem_29 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_14);  sub_28 = rsqrt_14 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, arg170_1);  mul_63 = arg170_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_64, arg171_1);  mul_64 = arg171_1 = None
        view_219 = torch.ops.aten.view.default(add_75, [512, 256])
        permute_113 = torch.ops.aten.permute.default(arg172_1, [1, 0]);  arg172_1 = None
        addmm_50 = torch.ops.aten.addmm.default(arg173_1, view_219, permute_113);  arg173_1 = view_219 = permute_113 = None
        view_220 = torch.ops.aten.view.default(addmm_50, [4, 128, 128]);  addmm_50 = None
        view_221 = torch.ops.aten.view.default(add_75, [512, 256])
        permute_114 = torch.ops.aten.permute.default(arg174_1, [1, 0]);  arg174_1 = None
        addmm_51 = torch.ops.aten.addmm.default(arg175_1, view_221, permute_114);  arg175_1 = view_221 = permute_114 = None
        view_222 = torch.ops.aten.view.default(addmm_51, [4, 128, 128]);  addmm_51 = None
        permute_115 = torch.ops.aten.permute.default(add_75, [0, 2, 1])
        convolution_14 = torch.ops.aten.convolution.default(permute_115, arg176_1, None, [1], [4], [1], False, [0], 256);  permute_115 = arg176_1 = None
        convolution_15 = torch.ops.aten.convolution.default(convolution_14, arg177_1, None, [1], [0], [1], False, [0], 1);  convolution_14 = arg177_1 = None
        add_76 = torch.ops.aten.add.Tensor(convolution_15, arg178_1);  convolution_15 = arg178_1 = None
        view_223 = torch.ops.aten.view.default(add_75, [512, 256])
        permute_117 = torch.ops.aten.permute.default(arg179_1, [1, 0]);  arg179_1 = None
        addmm_52 = torch.ops.aten.addmm.default(arg180_1, view_223, permute_117);  arg180_1 = view_223 = permute_117 = None
        view_224 = torch.ops.aten.view.default(addmm_52, [4, 128, 128]);  addmm_52 = None
        view_225 = torch.ops.aten.view.default(view_224, [4, 128, -1, 64])
        permute_118 = torch.ops.aten.permute.default(view_225, [0, 2, 1, 3]);  view_225 = None
        view_226 = torch.ops.aten.view.default(view_220, [4, 128, -1, 64]);  view_220 = None
        permute_119 = torch.ops.aten.permute.default(view_226, [0, 2, 1, 3]);  view_226 = None
        view_227 = torch.ops.aten.view.default(view_222, [4, 128, -1, 64]);  view_222 = None
        permute_120 = torch.ops.aten.permute.default(view_227, [0, 2, 1, 3]);  view_227 = None
        permute_121 = torch.ops.aten.permute.default(add_76, [0, 2, 1]);  add_76 = None
        mul_65 = torch.ops.aten.mul.Tensor(permute_121, view_224);  permute_121 = view_224 = None
        permute_122 = torch.ops.aten.permute.default(arg181_1, [1, 0]);  arg181_1 = None
        clone_35 = torch.ops.aten.clone.default(mul_65, memory_format = torch.contiguous_format);  mul_65 = None
        view_228 = torch.ops.aten.view.default(clone_35, [512, 128]);  clone_35 = None
        mm_7 = torch.ops.aten.mm.default(view_228, permute_122);  view_228 = permute_122 = None
        view_229 = torch.ops.aten.view.default(mm_7, [4, 128, 18]);  mm_7 = None
        add_77 = torch.ops.aten.add.Tensor(view_229, arg182_1);  view_229 = arg182_1 = None
        view_230 = torch.ops.aten.view.default(add_77, [-1, 9, 1]);  add_77 = None
        amax_14 = torch.ops.aten.amax.default(view_230, [1], True)
        sub_29 = torch.ops.aten.sub.Tensor(view_230, amax_14);  view_230 = amax_14 = None
        exp_14 = torch.ops.aten.exp.default(sub_29);  sub_29 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(exp_14, [1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_14, sum_22);  exp_14 = sum_22 = None
        view_231 = torch.ops.aten.view.default(add_75, [512, 256])
        permute_123 = torch.ops.aten.permute.default(arg183_1, [1, 0]);  arg183_1 = None
        addmm_53 = torch.ops.aten.addmm.default(arg184_1, view_231, permute_123);  arg184_1 = view_231 = permute_123 = None
        view_232 = torch.ops.aten.view.default(addmm_53, [4, 128, 128]);  addmm_53 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(view_232, [0, 0, 4, 4], 0.0);  view_232 = None
        unfold_7 = torch.ops.aten.unfold.default(constant_pad_nd_7, 1, 9, 1);  constant_pad_nd_7 = None
        view_233 = torch.ops.aten.view.default(unfold_7, [4, 128, 2, 64, 9]);  unfold_7 = None
        view_234 = torch.ops.aten.view.default(div_21, [4, 128, 2, 1, 9]);  div_21 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_233, view_234);  view_233 = view_234 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(mul_66, [-1]);  mul_66 = None
        permute_124 = torch.ops.aten.permute.default(permute_119, [0, 1, 3, 2]);  permute_119 = None
        expand_30 = torch.ops.aten.expand.default(permute_118, [4, 2, 128, 64]);  permute_118 = None
        clone_36 = torch.ops.aten.clone.default(expand_30, memory_format = torch.contiguous_format);  expand_30 = None
        view_236 = torch.ops.aten.view.default(clone_36, [8, 128, 64]);  clone_36 = None
        expand_31 = torch.ops.aten.expand.default(permute_124, [4, 2, 64, 128]);  permute_124 = None
        clone_37 = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_237 = torch.ops.aten.view.default(clone_37, [8, 64, 128]);  clone_37 = None
        bmm_14 = torch.ops.aten.bmm.default(view_236, view_237);  view_236 = view_237 = None
        view_238 = torch.ops.aten.view.default(bmm_14, [4, 2, 128, 128]);  bmm_14 = None
        div_22 = torch.ops.aten.div.Tensor(view_238, 8.0);  view_238 = None
        add_78 = torch.ops.aten.add.Tensor(div_22, where);  div_22 = None
        amax_15 = torch.ops.aten.amax.default(add_78, [-1], True)
        sub_30 = torch.ops.aten.sub.Tensor(add_78, amax_15);  add_78 = amax_15 = None
        exp_15 = torch.ops.aten.exp.default(sub_30);  sub_30 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(exp_15, [-1], True)
        div_23 = torch.ops.aten.div.Tensor(exp_15, sum_24);  exp_15 = sum_24 = None
        expand_32 = torch.ops.aten.expand.default(div_23, [4, 2, 128, 128]);  div_23 = None
        view_239 = torch.ops.aten.view.default(expand_32, [8, 128, 128]);  expand_32 = None
        expand_33 = torch.ops.aten.expand.default(permute_120, [4, 2, 128, 64]);  permute_120 = None
        clone_38 = torch.ops.aten.clone.default(expand_33, memory_format = torch.contiguous_format);  expand_33 = None
        view_240 = torch.ops.aten.view.default(clone_38, [8, 128, 64]);  clone_38 = None
        bmm_15 = torch.ops.aten.bmm.default(view_239, view_240);  view_239 = view_240 = None
        view_241 = torch.ops.aten.view.default(bmm_15, [4, 2, 128, 64]);  bmm_15 = None
        permute_125 = torch.ops.aten.permute.default(view_241, [0, 2, 1, 3]);  view_241 = None
        clone_39 = torch.ops.aten.clone.default(permute_125, memory_format = torch.contiguous_format);  permute_125 = None
        cat_7 = torch.ops.aten.cat.default([clone_39, sum_23], 2);  clone_39 = sum_23 = None
        view_243 = torch.ops.aten.view.default(cat_7, [4, 128, 256]);  cat_7 = None
        view_244 = torch.ops.aten.view.default(view_243, [512, 256]);  view_243 = None
        permute_126 = torch.ops.aten.permute.default(arg185_1, [1, 0]);  arg185_1 = None
        addmm_54 = torch.ops.aten.addmm.default(arg186_1, view_244, permute_126);  arg186_1 = view_244 = permute_126 = None
        view_245 = torch.ops.aten.view.default(addmm_54, [4, 128, 256]);  addmm_54 = None
        add_79 = torch.ops.aten.add.Tensor(view_245, add_75);  view_245 = add_75 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_79, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_80 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        sub_31 = torch.ops.aten.sub.Tensor(add_79, getitem_31);  add_79 = getitem_31 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_15);  sub_31 = rsqrt_15 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, arg187_1);  mul_67 = arg187_1 = None
        add_81 = torch.ops.aten.add.Tensor(mul_68, arg188_1);  mul_68 = arg188_1 = None
        view_246 = torch.ops.aten.view.default(add_81, [512, 256])
        permute_127 = torch.ops.aten.permute.default(arg189_1, [1, 0]);  arg189_1 = None
        addmm_55 = torch.ops.aten.addmm.default(arg190_1, view_246, permute_127);  arg190_1 = view_246 = permute_127 = None
        view_247 = torch.ops.aten.view.default(addmm_55, [4, 128, 1024]);  addmm_55 = None
        mul_69 = torch.ops.aten.mul.Tensor(view_247, 0.5)
        mul_70 = torch.ops.aten.mul.Tensor(view_247, 0.7071067811865476);  view_247 = None
        erf_7 = torch.ops.aten.erf.default(mul_70);  mul_70 = None
        add_82 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_69, add_82);  mul_69 = add_82 = None
        view_248 = torch.ops.aten.view.default(mul_71, [512, 1024]);  mul_71 = None
        permute_128 = torch.ops.aten.permute.default(arg191_1, [1, 0]);  arg191_1 = None
        addmm_56 = torch.ops.aten.addmm.default(arg192_1, view_248, permute_128);  arg192_1 = view_248 = permute_128 = None
        view_249 = torch.ops.aten.view.default(addmm_56, [4, 128, 256]);  addmm_56 = None
        add_83 = torch.ops.aten.add.Tensor(view_249, add_81);  view_249 = add_81 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_32 = torch.ops.aten.sub.Tensor(add_83, getitem_33);  add_83 = getitem_33 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_16);  sub_32 = rsqrt_16 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg193_1);  mul_72 = arg193_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_73, arg194_1);  mul_73 = arg194_1 = None
        view_250 = torch.ops.aten.view.default(add_85, [512, 256])
        permute_129 = torch.ops.aten.permute.default(arg195_1, [1, 0]);  arg195_1 = None
        addmm_57 = torch.ops.aten.addmm.default(arg196_1, view_250, permute_129);  arg196_1 = view_250 = permute_129 = None
        view_251 = torch.ops.aten.view.default(addmm_57, [4, 128, 128]);  addmm_57 = None
        view_252 = torch.ops.aten.view.default(add_85, [512, 256])
        permute_130 = torch.ops.aten.permute.default(arg197_1, [1, 0]);  arg197_1 = None
        addmm_58 = torch.ops.aten.addmm.default(arg198_1, view_252, permute_130);  arg198_1 = view_252 = permute_130 = None
        view_253 = torch.ops.aten.view.default(addmm_58, [4, 128, 128]);  addmm_58 = None
        permute_131 = torch.ops.aten.permute.default(add_85, [0, 2, 1])
        convolution_16 = torch.ops.aten.convolution.default(permute_131, arg199_1, None, [1], [4], [1], False, [0], 256);  permute_131 = arg199_1 = None
        convolution_17 = torch.ops.aten.convolution.default(convolution_16, arg200_1, None, [1], [0], [1], False, [0], 1);  convolution_16 = arg200_1 = None
        add_86 = torch.ops.aten.add.Tensor(convolution_17, arg201_1);  convolution_17 = arg201_1 = None
        view_254 = torch.ops.aten.view.default(add_85, [512, 256])
        permute_133 = torch.ops.aten.permute.default(arg202_1, [1, 0]);  arg202_1 = None
        addmm_59 = torch.ops.aten.addmm.default(arg203_1, view_254, permute_133);  arg203_1 = view_254 = permute_133 = None
        view_255 = torch.ops.aten.view.default(addmm_59, [4, 128, 128]);  addmm_59 = None
        view_256 = torch.ops.aten.view.default(view_255, [4, 128, -1, 64])
        permute_134 = torch.ops.aten.permute.default(view_256, [0, 2, 1, 3]);  view_256 = None
        view_257 = torch.ops.aten.view.default(view_251, [4, 128, -1, 64]);  view_251 = None
        permute_135 = torch.ops.aten.permute.default(view_257, [0, 2, 1, 3]);  view_257 = None
        view_258 = torch.ops.aten.view.default(view_253, [4, 128, -1, 64]);  view_253 = None
        permute_136 = torch.ops.aten.permute.default(view_258, [0, 2, 1, 3]);  view_258 = None
        permute_137 = torch.ops.aten.permute.default(add_86, [0, 2, 1]);  add_86 = None
        mul_74 = torch.ops.aten.mul.Tensor(permute_137, view_255);  permute_137 = view_255 = None
        permute_138 = torch.ops.aten.permute.default(arg204_1, [1, 0]);  arg204_1 = None
        clone_40 = torch.ops.aten.clone.default(mul_74, memory_format = torch.contiguous_format);  mul_74 = None
        view_259 = torch.ops.aten.view.default(clone_40, [512, 128]);  clone_40 = None
        mm_8 = torch.ops.aten.mm.default(view_259, permute_138);  view_259 = permute_138 = None
        view_260 = torch.ops.aten.view.default(mm_8, [4, 128, 18]);  mm_8 = None
        add_87 = torch.ops.aten.add.Tensor(view_260, arg205_1);  view_260 = arg205_1 = None
        view_261 = torch.ops.aten.view.default(add_87, [-1, 9, 1]);  add_87 = None
        amax_16 = torch.ops.aten.amax.default(view_261, [1], True)
        sub_33 = torch.ops.aten.sub.Tensor(view_261, amax_16);  view_261 = amax_16 = None
        exp_16 = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(exp_16, [1], True)
        div_24 = torch.ops.aten.div.Tensor(exp_16, sum_25);  exp_16 = sum_25 = None
        view_262 = torch.ops.aten.view.default(add_85, [512, 256])
        permute_139 = torch.ops.aten.permute.default(arg206_1, [1, 0]);  arg206_1 = None
        addmm_60 = torch.ops.aten.addmm.default(arg207_1, view_262, permute_139);  arg207_1 = view_262 = permute_139 = None
        view_263 = torch.ops.aten.view.default(addmm_60, [4, 128, 128]);  addmm_60 = None
        constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(view_263, [0, 0, 4, 4], 0.0);  view_263 = None
        unfold_8 = torch.ops.aten.unfold.default(constant_pad_nd_8, 1, 9, 1);  constant_pad_nd_8 = None
        view_264 = torch.ops.aten.view.default(unfold_8, [4, 128, 2, 64, 9]);  unfold_8 = None
        view_265 = torch.ops.aten.view.default(div_24, [4, 128, 2, 1, 9]);  div_24 = None
        mul_75 = torch.ops.aten.mul.Tensor(view_264, view_265);  view_264 = view_265 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_75, [-1]);  mul_75 = None
        permute_140 = torch.ops.aten.permute.default(permute_135, [0, 1, 3, 2]);  permute_135 = None
        expand_34 = torch.ops.aten.expand.default(permute_134, [4, 2, 128, 64]);  permute_134 = None
        clone_41 = torch.ops.aten.clone.default(expand_34, memory_format = torch.contiguous_format);  expand_34 = None
        view_267 = torch.ops.aten.view.default(clone_41, [8, 128, 64]);  clone_41 = None
        expand_35 = torch.ops.aten.expand.default(permute_140, [4, 2, 64, 128]);  permute_140 = None
        clone_42 = torch.ops.aten.clone.default(expand_35, memory_format = torch.contiguous_format);  expand_35 = None
        view_268 = torch.ops.aten.view.default(clone_42, [8, 64, 128]);  clone_42 = None
        bmm_16 = torch.ops.aten.bmm.default(view_267, view_268);  view_267 = view_268 = None
        view_269 = torch.ops.aten.view.default(bmm_16, [4, 2, 128, 128]);  bmm_16 = None
        div_25 = torch.ops.aten.div.Tensor(view_269, 8.0);  view_269 = None
        add_88 = torch.ops.aten.add.Tensor(div_25, where);  div_25 = None
        amax_17 = torch.ops.aten.amax.default(add_88, [-1], True)
        sub_34 = torch.ops.aten.sub.Tensor(add_88, amax_17);  add_88 = amax_17 = None
        exp_17 = torch.ops.aten.exp.default(sub_34);  sub_34 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(exp_17, [-1], True)
        div_26 = torch.ops.aten.div.Tensor(exp_17, sum_27);  exp_17 = sum_27 = None
        expand_36 = torch.ops.aten.expand.default(div_26, [4, 2, 128, 128]);  div_26 = None
        view_270 = torch.ops.aten.view.default(expand_36, [8, 128, 128]);  expand_36 = None
        expand_37 = torch.ops.aten.expand.default(permute_136, [4, 2, 128, 64]);  permute_136 = None
        clone_43 = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_271 = torch.ops.aten.view.default(clone_43, [8, 128, 64]);  clone_43 = None
        bmm_17 = torch.ops.aten.bmm.default(view_270, view_271);  view_270 = view_271 = None
        view_272 = torch.ops.aten.view.default(bmm_17, [4, 2, 128, 64]);  bmm_17 = None
        permute_141 = torch.ops.aten.permute.default(view_272, [0, 2, 1, 3]);  view_272 = None
        clone_44 = torch.ops.aten.clone.default(permute_141, memory_format = torch.contiguous_format);  permute_141 = None
        cat_8 = torch.ops.aten.cat.default([clone_44, sum_26], 2);  clone_44 = sum_26 = None
        view_274 = torch.ops.aten.view.default(cat_8, [4, 128, 256]);  cat_8 = None
        view_275 = torch.ops.aten.view.default(view_274, [512, 256]);  view_274 = None
        permute_142 = torch.ops.aten.permute.default(arg208_1, [1, 0]);  arg208_1 = None
        addmm_61 = torch.ops.aten.addmm.default(arg209_1, view_275, permute_142);  arg209_1 = view_275 = permute_142 = None
        view_276 = torch.ops.aten.view.default(addmm_61, [4, 128, 256]);  addmm_61 = None
        add_89 = torch.ops.aten.add.Tensor(view_276, add_85);  view_276 = add_85 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_89, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_90 = torch.ops.aten.add.Tensor(getitem_34, 1e-12);  getitem_34 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        sub_35 = torch.ops.aten.sub.Tensor(add_89, getitem_35);  add_89 = getitem_35 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_17);  sub_35 = rsqrt_17 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, arg210_1);  mul_76 = arg210_1 = None
        add_91 = torch.ops.aten.add.Tensor(mul_77, arg211_1);  mul_77 = arg211_1 = None
        view_277 = torch.ops.aten.view.default(add_91, [512, 256])
        permute_143 = torch.ops.aten.permute.default(arg212_1, [1, 0]);  arg212_1 = None
        addmm_62 = torch.ops.aten.addmm.default(arg213_1, view_277, permute_143);  arg213_1 = view_277 = permute_143 = None
        view_278 = torch.ops.aten.view.default(addmm_62, [4, 128, 1024]);  addmm_62 = None
        mul_78 = torch.ops.aten.mul.Tensor(view_278, 0.5)
        mul_79 = torch.ops.aten.mul.Tensor(view_278, 0.7071067811865476);  view_278 = None
        erf_8 = torch.ops.aten.erf.default(mul_79);  mul_79 = None
        add_92 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_78, add_92);  mul_78 = add_92 = None
        view_279 = torch.ops.aten.view.default(mul_80, [512, 1024]);  mul_80 = None
        permute_144 = torch.ops.aten.permute.default(arg214_1, [1, 0]);  arg214_1 = None
        addmm_63 = torch.ops.aten.addmm.default(arg215_1, view_279, permute_144);  arg215_1 = view_279 = permute_144 = None
        view_280 = torch.ops.aten.view.default(addmm_63, [4, 128, 256]);  addmm_63 = None
        add_93 = torch.ops.aten.add.Tensor(view_280, add_91);  view_280 = add_91 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_93, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_94 = torch.ops.aten.add.Tensor(getitem_36, 1e-12);  getitem_36 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_94);  add_94 = None
        sub_36 = torch.ops.aten.sub.Tensor(add_93, getitem_37);  add_93 = getitem_37 = None
        mul_81 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_18);  sub_36 = rsqrt_18 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, arg216_1);  mul_81 = arg216_1 = None
        add_95 = torch.ops.aten.add.Tensor(mul_82, arg217_1);  mul_82 = arg217_1 = None
        view_281 = torch.ops.aten.view.default(add_95, [512, 256])
        permute_145 = torch.ops.aten.permute.default(arg218_1, [1, 0]);  arg218_1 = None
        addmm_64 = torch.ops.aten.addmm.default(arg219_1, view_281, permute_145);  arg219_1 = view_281 = permute_145 = None
        view_282 = torch.ops.aten.view.default(addmm_64, [4, 128, 128]);  addmm_64 = None
        view_283 = torch.ops.aten.view.default(add_95, [512, 256])
        permute_146 = torch.ops.aten.permute.default(arg220_1, [1, 0]);  arg220_1 = None
        addmm_65 = torch.ops.aten.addmm.default(arg221_1, view_283, permute_146);  arg221_1 = view_283 = permute_146 = None
        view_284 = torch.ops.aten.view.default(addmm_65, [4, 128, 128]);  addmm_65 = None
        permute_147 = torch.ops.aten.permute.default(add_95, [0, 2, 1])
        convolution_18 = torch.ops.aten.convolution.default(permute_147, arg222_1, None, [1], [4], [1], False, [0], 256);  permute_147 = arg222_1 = None
        convolution_19 = torch.ops.aten.convolution.default(convolution_18, arg223_1, None, [1], [0], [1], False, [0], 1);  convolution_18 = arg223_1 = None
        add_96 = torch.ops.aten.add.Tensor(convolution_19, arg224_1);  convolution_19 = arg224_1 = None
        view_285 = torch.ops.aten.view.default(add_95, [512, 256])
        permute_149 = torch.ops.aten.permute.default(arg225_1, [1, 0]);  arg225_1 = None
        addmm_66 = torch.ops.aten.addmm.default(arg226_1, view_285, permute_149);  arg226_1 = view_285 = permute_149 = None
        view_286 = torch.ops.aten.view.default(addmm_66, [4, 128, 128]);  addmm_66 = None
        view_287 = torch.ops.aten.view.default(view_286, [4, 128, -1, 64])
        permute_150 = torch.ops.aten.permute.default(view_287, [0, 2, 1, 3]);  view_287 = None
        view_288 = torch.ops.aten.view.default(view_282, [4, 128, -1, 64]);  view_282 = None
        permute_151 = torch.ops.aten.permute.default(view_288, [0, 2, 1, 3]);  view_288 = None
        view_289 = torch.ops.aten.view.default(view_284, [4, 128, -1, 64]);  view_284 = None
        permute_152 = torch.ops.aten.permute.default(view_289, [0, 2, 1, 3]);  view_289 = None
        permute_153 = torch.ops.aten.permute.default(add_96, [0, 2, 1]);  add_96 = None
        mul_83 = torch.ops.aten.mul.Tensor(permute_153, view_286);  permute_153 = view_286 = None
        permute_154 = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        clone_45 = torch.ops.aten.clone.default(mul_83, memory_format = torch.contiguous_format);  mul_83 = None
        view_290 = torch.ops.aten.view.default(clone_45, [512, 128]);  clone_45 = None
        mm_9 = torch.ops.aten.mm.default(view_290, permute_154);  view_290 = permute_154 = None
        view_291 = torch.ops.aten.view.default(mm_9, [4, 128, 18]);  mm_9 = None
        add_97 = torch.ops.aten.add.Tensor(view_291, arg228_1);  view_291 = arg228_1 = None
        view_292 = torch.ops.aten.view.default(add_97, [-1, 9, 1]);  add_97 = None
        amax_18 = torch.ops.aten.amax.default(view_292, [1], True)
        sub_37 = torch.ops.aten.sub.Tensor(view_292, amax_18);  view_292 = amax_18 = None
        exp_18 = torch.ops.aten.exp.default(sub_37);  sub_37 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(exp_18, [1], True)
        div_27 = torch.ops.aten.div.Tensor(exp_18, sum_28);  exp_18 = sum_28 = None
        view_293 = torch.ops.aten.view.default(add_95, [512, 256])
        permute_155 = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        addmm_67 = torch.ops.aten.addmm.default(arg230_1, view_293, permute_155);  arg230_1 = view_293 = permute_155 = None
        view_294 = torch.ops.aten.view.default(addmm_67, [4, 128, 128]);  addmm_67 = None
        constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(view_294, [0, 0, 4, 4], 0.0);  view_294 = None
        unfold_9 = torch.ops.aten.unfold.default(constant_pad_nd_9, 1, 9, 1);  constant_pad_nd_9 = None
        view_295 = torch.ops.aten.view.default(unfold_9, [4, 128, 2, 64, 9]);  unfold_9 = None
        view_296 = torch.ops.aten.view.default(div_27, [4, 128, 2, 1, 9]);  div_27 = None
        mul_84 = torch.ops.aten.mul.Tensor(view_295, view_296);  view_295 = view_296 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_84, [-1]);  mul_84 = None
        permute_156 = torch.ops.aten.permute.default(permute_151, [0, 1, 3, 2]);  permute_151 = None
        expand_38 = torch.ops.aten.expand.default(permute_150, [4, 2, 128, 64]);  permute_150 = None
        clone_46 = torch.ops.aten.clone.default(expand_38, memory_format = torch.contiguous_format);  expand_38 = None
        view_298 = torch.ops.aten.view.default(clone_46, [8, 128, 64]);  clone_46 = None
        expand_39 = torch.ops.aten.expand.default(permute_156, [4, 2, 64, 128]);  permute_156 = None
        clone_47 = torch.ops.aten.clone.default(expand_39, memory_format = torch.contiguous_format);  expand_39 = None
        view_299 = torch.ops.aten.view.default(clone_47, [8, 64, 128]);  clone_47 = None
        bmm_18 = torch.ops.aten.bmm.default(view_298, view_299);  view_298 = view_299 = None
        view_300 = torch.ops.aten.view.default(bmm_18, [4, 2, 128, 128]);  bmm_18 = None
        div_28 = torch.ops.aten.div.Tensor(view_300, 8.0);  view_300 = None
        add_98 = torch.ops.aten.add.Tensor(div_28, where);  div_28 = None
        amax_19 = torch.ops.aten.amax.default(add_98, [-1], True)
        sub_38 = torch.ops.aten.sub.Tensor(add_98, amax_19);  add_98 = amax_19 = None
        exp_19 = torch.ops.aten.exp.default(sub_38);  sub_38 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(exp_19, [-1], True)
        div_29 = torch.ops.aten.div.Tensor(exp_19, sum_30);  exp_19 = sum_30 = None
        expand_40 = torch.ops.aten.expand.default(div_29, [4, 2, 128, 128]);  div_29 = None
        view_301 = torch.ops.aten.view.default(expand_40, [8, 128, 128]);  expand_40 = None
        expand_41 = torch.ops.aten.expand.default(permute_152, [4, 2, 128, 64]);  permute_152 = None
        clone_48 = torch.ops.aten.clone.default(expand_41, memory_format = torch.contiguous_format);  expand_41 = None
        view_302 = torch.ops.aten.view.default(clone_48, [8, 128, 64]);  clone_48 = None
        bmm_19 = torch.ops.aten.bmm.default(view_301, view_302);  view_301 = view_302 = None
        view_303 = torch.ops.aten.view.default(bmm_19, [4, 2, 128, 64]);  bmm_19 = None
        permute_157 = torch.ops.aten.permute.default(view_303, [0, 2, 1, 3]);  view_303 = None
        clone_49 = torch.ops.aten.clone.default(permute_157, memory_format = torch.contiguous_format);  permute_157 = None
        cat_9 = torch.ops.aten.cat.default([clone_49, sum_29], 2);  clone_49 = sum_29 = None
        view_305 = torch.ops.aten.view.default(cat_9, [4, 128, 256]);  cat_9 = None
        view_306 = torch.ops.aten.view.default(view_305, [512, 256]);  view_305 = None
        permute_158 = torch.ops.aten.permute.default(arg231_1, [1, 0]);  arg231_1 = None
        addmm_68 = torch.ops.aten.addmm.default(arg232_1, view_306, permute_158);  arg232_1 = view_306 = permute_158 = None
        view_307 = torch.ops.aten.view.default(addmm_68, [4, 128, 256]);  addmm_68 = None
        add_99 = torch.ops.aten.add.Tensor(view_307, add_95);  view_307 = add_95 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_99, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_39 = torch.ops.aten.sub.Tensor(add_99, getitem_39);  add_99 = getitem_39 = None
        mul_85 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_19);  sub_39 = rsqrt_19 = None
        mul_86 = torch.ops.aten.mul.Tensor(mul_85, arg233_1);  mul_85 = arg233_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_86, arg234_1);  mul_86 = arg234_1 = None
        view_308 = torch.ops.aten.view.default(add_101, [512, 256])
        permute_159 = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        addmm_69 = torch.ops.aten.addmm.default(arg236_1, view_308, permute_159);  arg236_1 = view_308 = permute_159 = None
        view_309 = torch.ops.aten.view.default(addmm_69, [4, 128, 1024]);  addmm_69 = None
        mul_87 = torch.ops.aten.mul.Tensor(view_309, 0.5)
        mul_88 = torch.ops.aten.mul.Tensor(view_309, 0.7071067811865476);  view_309 = None
        erf_9 = torch.ops.aten.erf.default(mul_88);  mul_88 = None
        add_102 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_87, add_102);  mul_87 = add_102 = None
        view_310 = torch.ops.aten.view.default(mul_89, [512, 1024]);  mul_89 = None
        permute_160 = torch.ops.aten.permute.default(arg237_1, [1, 0]);  arg237_1 = None
        addmm_70 = torch.ops.aten.addmm.default(arg238_1, view_310, permute_160);  arg238_1 = view_310 = permute_160 = None
        view_311 = torch.ops.aten.view.default(addmm_70, [4, 128, 256]);  addmm_70 = None
        add_103 = torch.ops.aten.add.Tensor(view_311, add_101);  view_311 = add_101 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_103, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_104 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        sub_40 = torch.ops.aten.sub.Tensor(add_103, getitem_41);  add_103 = getitem_41 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_20);  sub_40 = rsqrt_20 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, arg239_1);  mul_90 = arg239_1 = None
        add_105 = torch.ops.aten.add.Tensor(mul_91, arg240_1);  mul_91 = arg240_1 = None
        view_312 = torch.ops.aten.view.default(add_105, [512, 256])
        permute_161 = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        addmm_71 = torch.ops.aten.addmm.default(arg242_1, view_312, permute_161);  arg242_1 = view_312 = permute_161 = None
        view_313 = torch.ops.aten.view.default(addmm_71, [4, 128, 128]);  addmm_71 = None
        view_314 = torch.ops.aten.view.default(add_105, [512, 256])
        permute_162 = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        addmm_72 = torch.ops.aten.addmm.default(arg244_1, view_314, permute_162);  arg244_1 = view_314 = permute_162 = None
        view_315 = torch.ops.aten.view.default(addmm_72, [4, 128, 128]);  addmm_72 = None
        permute_163 = torch.ops.aten.permute.default(add_105, [0, 2, 1])
        convolution_20 = torch.ops.aten.convolution.default(permute_163, arg245_1, None, [1], [4], [1], False, [0], 256);  permute_163 = arg245_1 = None
        convolution_21 = torch.ops.aten.convolution.default(convolution_20, arg246_1, None, [1], [0], [1], False, [0], 1);  convolution_20 = arg246_1 = None
        add_106 = torch.ops.aten.add.Tensor(convolution_21, arg247_1);  convolution_21 = arg247_1 = None
        view_316 = torch.ops.aten.view.default(add_105, [512, 256])
        permute_165 = torch.ops.aten.permute.default(arg248_1, [1, 0]);  arg248_1 = None
        addmm_73 = torch.ops.aten.addmm.default(arg249_1, view_316, permute_165);  arg249_1 = view_316 = permute_165 = None
        view_317 = torch.ops.aten.view.default(addmm_73, [4, 128, 128]);  addmm_73 = None
        view_318 = torch.ops.aten.view.default(view_317, [4, 128, -1, 64])
        permute_166 = torch.ops.aten.permute.default(view_318, [0, 2, 1, 3]);  view_318 = None
        view_319 = torch.ops.aten.view.default(view_313, [4, 128, -1, 64]);  view_313 = None
        permute_167 = torch.ops.aten.permute.default(view_319, [0, 2, 1, 3]);  view_319 = None
        view_320 = torch.ops.aten.view.default(view_315, [4, 128, -1, 64]);  view_315 = None
        permute_168 = torch.ops.aten.permute.default(view_320, [0, 2, 1, 3]);  view_320 = None
        permute_169 = torch.ops.aten.permute.default(add_106, [0, 2, 1]);  add_106 = None
        mul_92 = torch.ops.aten.mul.Tensor(permute_169, view_317);  permute_169 = view_317 = None
        permute_170 = torch.ops.aten.permute.default(arg250_1, [1, 0]);  arg250_1 = None
        clone_50 = torch.ops.aten.clone.default(mul_92, memory_format = torch.contiguous_format);  mul_92 = None
        view_321 = torch.ops.aten.view.default(clone_50, [512, 128]);  clone_50 = None
        mm_10 = torch.ops.aten.mm.default(view_321, permute_170);  view_321 = permute_170 = None
        view_322 = torch.ops.aten.view.default(mm_10, [4, 128, 18]);  mm_10 = None
        add_107 = torch.ops.aten.add.Tensor(view_322, arg251_1);  view_322 = arg251_1 = None
        view_323 = torch.ops.aten.view.default(add_107, [-1, 9, 1]);  add_107 = None
        amax_20 = torch.ops.aten.amax.default(view_323, [1], True)
        sub_41 = torch.ops.aten.sub.Tensor(view_323, amax_20);  view_323 = amax_20 = None
        exp_20 = torch.ops.aten.exp.default(sub_41);  sub_41 = None
        sum_31 = torch.ops.aten.sum.dim_IntList(exp_20, [1], True)
        div_30 = torch.ops.aten.div.Tensor(exp_20, sum_31);  exp_20 = sum_31 = None
        view_324 = torch.ops.aten.view.default(add_105, [512, 256])
        permute_171 = torch.ops.aten.permute.default(arg252_1, [1, 0]);  arg252_1 = None
        addmm_74 = torch.ops.aten.addmm.default(arg253_1, view_324, permute_171);  arg253_1 = view_324 = permute_171 = None
        view_325 = torch.ops.aten.view.default(addmm_74, [4, 128, 128]);  addmm_74 = None
        constant_pad_nd_10 = torch.ops.aten.constant_pad_nd.default(view_325, [0, 0, 4, 4], 0.0);  view_325 = None
        unfold_10 = torch.ops.aten.unfold.default(constant_pad_nd_10, 1, 9, 1);  constant_pad_nd_10 = None
        view_326 = torch.ops.aten.view.default(unfold_10, [4, 128, 2, 64, 9]);  unfold_10 = None
        view_327 = torch.ops.aten.view.default(div_30, [4, 128, 2, 1, 9]);  div_30 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_326, view_327);  view_326 = view_327 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(mul_93, [-1]);  mul_93 = None
        permute_172 = torch.ops.aten.permute.default(permute_167, [0, 1, 3, 2]);  permute_167 = None
        expand_42 = torch.ops.aten.expand.default(permute_166, [4, 2, 128, 64]);  permute_166 = None
        clone_51 = torch.ops.aten.clone.default(expand_42, memory_format = torch.contiguous_format);  expand_42 = None
        view_329 = torch.ops.aten.view.default(clone_51, [8, 128, 64]);  clone_51 = None
        expand_43 = torch.ops.aten.expand.default(permute_172, [4, 2, 64, 128]);  permute_172 = None
        clone_52 = torch.ops.aten.clone.default(expand_43, memory_format = torch.contiguous_format);  expand_43 = None
        view_330 = torch.ops.aten.view.default(clone_52, [8, 64, 128]);  clone_52 = None
        bmm_20 = torch.ops.aten.bmm.default(view_329, view_330);  view_329 = view_330 = None
        view_331 = torch.ops.aten.view.default(bmm_20, [4, 2, 128, 128]);  bmm_20 = None
        div_31 = torch.ops.aten.div.Tensor(view_331, 8.0);  view_331 = None
        add_108 = torch.ops.aten.add.Tensor(div_31, where);  div_31 = None
        amax_21 = torch.ops.aten.amax.default(add_108, [-1], True)
        sub_42 = torch.ops.aten.sub.Tensor(add_108, amax_21);  add_108 = amax_21 = None
        exp_21 = torch.ops.aten.exp.default(sub_42);  sub_42 = None
        sum_33 = torch.ops.aten.sum.dim_IntList(exp_21, [-1], True)
        div_32 = torch.ops.aten.div.Tensor(exp_21, sum_33);  exp_21 = sum_33 = None
        expand_44 = torch.ops.aten.expand.default(div_32, [4, 2, 128, 128]);  div_32 = None
        view_332 = torch.ops.aten.view.default(expand_44, [8, 128, 128]);  expand_44 = None
        expand_45 = torch.ops.aten.expand.default(permute_168, [4, 2, 128, 64]);  permute_168 = None
        clone_53 = torch.ops.aten.clone.default(expand_45, memory_format = torch.contiguous_format);  expand_45 = None
        view_333 = torch.ops.aten.view.default(clone_53, [8, 128, 64]);  clone_53 = None
        bmm_21 = torch.ops.aten.bmm.default(view_332, view_333);  view_332 = view_333 = None
        view_334 = torch.ops.aten.view.default(bmm_21, [4, 2, 128, 64]);  bmm_21 = None
        permute_173 = torch.ops.aten.permute.default(view_334, [0, 2, 1, 3]);  view_334 = None
        clone_54 = torch.ops.aten.clone.default(permute_173, memory_format = torch.contiguous_format);  permute_173 = None
        cat_10 = torch.ops.aten.cat.default([clone_54, sum_32], 2);  clone_54 = sum_32 = None
        view_336 = torch.ops.aten.view.default(cat_10, [4, 128, 256]);  cat_10 = None
        view_337 = torch.ops.aten.view.default(view_336, [512, 256]);  view_336 = None
        permute_174 = torch.ops.aten.permute.default(arg254_1, [1, 0]);  arg254_1 = None
        addmm_75 = torch.ops.aten.addmm.default(arg255_1, view_337, permute_174);  arg255_1 = view_337 = permute_174 = None
        view_338 = torch.ops.aten.view.default(addmm_75, [4, 128, 256]);  addmm_75 = None
        add_109 = torch.ops.aten.add.Tensor(view_338, add_105);  view_338 = add_105 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_109, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_110 = torch.ops.aten.add.Tensor(getitem_42, 1e-12);  getitem_42 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_110);  add_110 = None
        sub_43 = torch.ops.aten.sub.Tensor(add_109, getitem_43);  add_109 = getitem_43 = None
        mul_94 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_21);  sub_43 = rsqrt_21 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_94, arg256_1);  mul_94 = arg256_1 = None
        add_111 = torch.ops.aten.add.Tensor(mul_95, arg257_1);  mul_95 = arg257_1 = None
        view_339 = torch.ops.aten.view.default(add_111, [512, 256])
        permute_175 = torch.ops.aten.permute.default(arg258_1, [1, 0]);  arg258_1 = None
        addmm_76 = torch.ops.aten.addmm.default(arg259_1, view_339, permute_175);  arg259_1 = view_339 = permute_175 = None
        view_340 = torch.ops.aten.view.default(addmm_76, [4, 128, 1024]);  addmm_76 = None
        mul_96 = torch.ops.aten.mul.Tensor(view_340, 0.5)
        mul_97 = torch.ops.aten.mul.Tensor(view_340, 0.7071067811865476);  view_340 = None
        erf_10 = torch.ops.aten.erf.default(mul_97);  mul_97 = None
        add_112 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_98 = torch.ops.aten.mul.Tensor(mul_96, add_112);  mul_96 = add_112 = None
        view_341 = torch.ops.aten.view.default(mul_98, [512, 1024]);  mul_98 = None
        permute_176 = torch.ops.aten.permute.default(arg260_1, [1, 0]);  arg260_1 = None
        addmm_77 = torch.ops.aten.addmm.default(arg261_1, view_341, permute_176);  arg261_1 = view_341 = permute_176 = None
        view_342 = torch.ops.aten.view.default(addmm_77, [4, 128, 256]);  addmm_77 = None
        add_113 = torch.ops.aten.add.Tensor(view_342, add_111);  view_342 = add_111 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_113, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_114 = torch.ops.aten.add.Tensor(getitem_44, 1e-12);  getitem_44 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        sub_44 = torch.ops.aten.sub.Tensor(add_113, getitem_45);  add_113 = getitem_45 = None
        mul_99 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_22);  sub_44 = rsqrt_22 = None
        mul_100 = torch.ops.aten.mul.Tensor(mul_99, arg262_1);  mul_99 = arg262_1 = None
        add_115 = torch.ops.aten.add.Tensor(mul_100, arg263_1);  mul_100 = arg263_1 = None
        view_343 = torch.ops.aten.view.default(add_115, [512, 256])
        permute_177 = torch.ops.aten.permute.default(arg264_1, [1, 0]);  arg264_1 = None
        addmm_78 = torch.ops.aten.addmm.default(arg265_1, view_343, permute_177);  arg265_1 = view_343 = permute_177 = None
        view_344 = torch.ops.aten.view.default(addmm_78, [4, 128, 128]);  addmm_78 = None
        view_345 = torch.ops.aten.view.default(add_115, [512, 256])
        permute_178 = torch.ops.aten.permute.default(arg266_1, [1, 0]);  arg266_1 = None
        addmm_79 = torch.ops.aten.addmm.default(arg267_1, view_345, permute_178);  arg267_1 = view_345 = permute_178 = None
        view_346 = torch.ops.aten.view.default(addmm_79, [4, 128, 128]);  addmm_79 = None
        permute_179 = torch.ops.aten.permute.default(add_115, [0, 2, 1])
        convolution_22 = torch.ops.aten.convolution.default(permute_179, arg268_1, None, [1], [4], [1], False, [0], 256);  permute_179 = arg268_1 = None
        convolution_23 = torch.ops.aten.convolution.default(convolution_22, arg269_1, None, [1], [0], [1], False, [0], 1);  convolution_22 = arg269_1 = None
        add_116 = torch.ops.aten.add.Tensor(convolution_23, arg270_1);  convolution_23 = arg270_1 = None
        view_347 = torch.ops.aten.view.default(add_115, [512, 256])
        permute_181 = torch.ops.aten.permute.default(arg271_1, [1, 0]);  arg271_1 = None
        addmm_80 = torch.ops.aten.addmm.default(arg272_1, view_347, permute_181);  arg272_1 = view_347 = permute_181 = None
        view_348 = torch.ops.aten.view.default(addmm_80, [4, 128, 128]);  addmm_80 = None
        view_349 = torch.ops.aten.view.default(view_348, [4, 128, -1, 64])
        permute_182 = torch.ops.aten.permute.default(view_349, [0, 2, 1, 3]);  view_349 = None
        view_350 = torch.ops.aten.view.default(view_344, [4, 128, -1, 64]);  view_344 = None
        permute_183 = torch.ops.aten.permute.default(view_350, [0, 2, 1, 3]);  view_350 = None
        view_351 = torch.ops.aten.view.default(view_346, [4, 128, -1, 64]);  view_346 = None
        permute_184 = torch.ops.aten.permute.default(view_351, [0, 2, 1, 3]);  view_351 = None
        permute_185 = torch.ops.aten.permute.default(add_116, [0, 2, 1]);  add_116 = None
        mul_101 = torch.ops.aten.mul.Tensor(permute_185, view_348);  permute_185 = view_348 = None
        permute_186 = torch.ops.aten.permute.default(arg273_1, [1, 0]);  arg273_1 = None
        clone_55 = torch.ops.aten.clone.default(mul_101, memory_format = torch.contiguous_format);  mul_101 = None
        view_352 = torch.ops.aten.view.default(clone_55, [512, 128]);  clone_55 = None
        mm_11 = torch.ops.aten.mm.default(view_352, permute_186);  view_352 = permute_186 = None
        view_353 = torch.ops.aten.view.default(mm_11, [4, 128, 18]);  mm_11 = None
        add_117 = torch.ops.aten.add.Tensor(view_353, arg274_1);  view_353 = arg274_1 = None
        view_354 = torch.ops.aten.view.default(add_117, [-1, 9, 1]);  add_117 = None
        amax_22 = torch.ops.aten.amax.default(view_354, [1], True)
        sub_45 = torch.ops.aten.sub.Tensor(view_354, amax_22);  view_354 = amax_22 = None
        exp_22 = torch.ops.aten.exp.default(sub_45);  sub_45 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(exp_22, [1], True)
        div_33 = torch.ops.aten.div.Tensor(exp_22, sum_34);  exp_22 = sum_34 = None
        view_355 = torch.ops.aten.view.default(add_115, [512, 256])
        permute_187 = torch.ops.aten.permute.default(arg275_1, [1, 0]);  arg275_1 = None
        addmm_81 = torch.ops.aten.addmm.default(arg276_1, view_355, permute_187);  arg276_1 = view_355 = permute_187 = None
        view_356 = torch.ops.aten.view.default(addmm_81, [4, 128, 128]);  addmm_81 = None
        constant_pad_nd_11 = torch.ops.aten.constant_pad_nd.default(view_356, [0, 0, 4, 4], 0.0);  view_356 = None
        unfold_11 = torch.ops.aten.unfold.default(constant_pad_nd_11, 1, 9, 1);  constant_pad_nd_11 = None
        view_357 = torch.ops.aten.view.default(unfold_11, [4, 128, 2, 64, 9]);  unfold_11 = None
        view_358 = torch.ops.aten.view.default(div_33, [4, 128, 2, 1, 9]);  div_33 = None
        mul_102 = torch.ops.aten.mul.Tensor(view_357, view_358);  view_357 = view_358 = None
        sum_35 = torch.ops.aten.sum.dim_IntList(mul_102, [-1]);  mul_102 = None
        permute_188 = torch.ops.aten.permute.default(permute_183, [0, 1, 3, 2]);  permute_183 = None
        expand_46 = torch.ops.aten.expand.default(permute_182, [4, 2, 128, 64]);  permute_182 = None
        clone_56 = torch.ops.aten.clone.default(expand_46, memory_format = torch.contiguous_format);  expand_46 = None
        view_360 = torch.ops.aten.view.default(clone_56, [8, 128, 64]);  clone_56 = None
        expand_47 = torch.ops.aten.expand.default(permute_188, [4, 2, 64, 128]);  permute_188 = None
        clone_57 = torch.ops.aten.clone.default(expand_47, memory_format = torch.contiguous_format);  expand_47 = None
        view_361 = torch.ops.aten.view.default(clone_57, [8, 64, 128]);  clone_57 = None
        bmm_22 = torch.ops.aten.bmm.default(view_360, view_361);  view_360 = view_361 = None
        view_362 = torch.ops.aten.view.default(bmm_22, [4, 2, 128, 128]);  bmm_22 = None
        div_34 = torch.ops.aten.div.Tensor(view_362, 8.0);  view_362 = None
        add_118 = torch.ops.aten.add.Tensor(div_34, where);  div_34 = where = None
        amax_23 = torch.ops.aten.amax.default(add_118, [-1], True)
        sub_46 = torch.ops.aten.sub.Tensor(add_118, amax_23);  add_118 = amax_23 = None
        exp_23 = torch.ops.aten.exp.default(sub_46);  sub_46 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(exp_23, [-1], True)
        div_35 = torch.ops.aten.div.Tensor(exp_23, sum_36);  exp_23 = sum_36 = None
        expand_48 = torch.ops.aten.expand.default(div_35, [4, 2, 128, 128]);  div_35 = None
        view_363 = torch.ops.aten.view.default(expand_48, [8, 128, 128]);  expand_48 = None
        expand_49 = torch.ops.aten.expand.default(permute_184, [4, 2, 128, 64]);  permute_184 = None
        clone_58 = torch.ops.aten.clone.default(expand_49, memory_format = torch.contiguous_format);  expand_49 = None
        view_364 = torch.ops.aten.view.default(clone_58, [8, 128, 64]);  clone_58 = None
        bmm_23 = torch.ops.aten.bmm.default(view_363, view_364);  view_363 = view_364 = None
        view_365 = torch.ops.aten.view.default(bmm_23, [4, 2, 128, 64]);  bmm_23 = None
        permute_189 = torch.ops.aten.permute.default(view_365, [0, 2, 1, 3]);  view_365 = None
        clone_59 = torch.ops.aten.clone.default(permute_189, memory_format = torch.contiguous_format);  permute_189 = None
        cat_11 = torch.ops.aten.cat.default([clone_59, sum_35], 2);  clone_59 = sum_35 = None
        view_367 = torch.ops.aten.view.default(cat_11, [4, 128, 256]);  cat_11 = None
        view_368 = torch.ops.aten.view.default(view_367, [512, 256]);  view_367 = None
        permute_190 = torch.ops.aten.permute.default(arg277_1, [1, 0]);  arg277_1 = None
        addmm_82 = torch.ops.aten.addmm.default(arg278_1, view_368, permute_190);  arg278_1 = view_368 = permute_190 = None
        view_369 = torch.ops.aten.view.default(addmm_82, [4, 128, 256]);  addmm_82 = None
        add_119 = torch.ops.aten.add.Tensor(view_369, add_115);  view_369 = add_115 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_119, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_120 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        sub_47 = torch.ops.aten.sub.Tensor(add_119, getitem_47);  add_119 = getitem_47 = None
        mul_103 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_23);  sub_47 = rsqrt_23 = None
        mul_104 = torch.ops.aten.mul.Tensor(mul_103, arg279_1);  mul_103 = arg279_1 = None
        add_121 = torch.ops.aten.add.Tensor(mul_104, arg280_1);  mul_104 = arg280_1 = None
        view_370 = torch.ops.aten.view.default(add_121, [512, 256])
        permute_191 = torch.ops.aten.permute.default(arg281_1, [1, 0]);  arg281_1 = None
        addmm_83 = torch.ops.aten.addmm.default(arg282_1, view_370, permute_191);  arg282_1 = view_370 = permute_191 = None
        view_371 = torch.ops.aten.view.default(addmm_83, [4, 128, 1024]);  addmm_83 = None
        mul_105 = torch.ops.aten.mul.Tensor(view_371, 0.5)
        mul_106 = torch.ops.aten.mul.Tensor(view_371, 0.7071067811865476);  view_371 = None
        erf_11 = torch.ops.aten.erf.default(mul_106);  mul_106 = None
        add_122 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_107 = torch.ops.aten.mul.Tensor(mul_105, add_122);  mul_105 = add_122 = None
        view_372 = torch.ops.aten.view.default(mul_107, [512, 1024]);  mul_107 = None
        permute_192 = torch.ops.aten.permute.default(arg283_1, [1, 0]);  arg283_1 = None
        addmm_84 = torch.ops.aten.addmm.default(arg284_1, view_372, permute_192);  arg284_1 = view_372 = permute_192 = None
        view_373 = torch.ops.aten.view.default(addmm_84, [4, 128, 256]);  addmm_84 = None
        add_123 = torch.ops.aten.add.Tensor(view_373, add_121);  view_373 = add_121 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_123, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_124 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        sub_48 = torch.ops.aten.sub.Tensor(add_123, getitem_49);  add_123 = getitem_49 = None
        mul_108 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_24);  sub_48 = rsqrt_24 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, arg285_1);  mul_108 = arg285_1 = None
        add_125 = torch.ops.aten.add.Tensor(mul_109, arg286_1);  mul_109 = arg286_1 = None
        return (add_125,)

def load_args(reader):
    buf0 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (4, 128), dtype=torch.int64, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf1, (4, 128), dtype=torch.int64, is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf2, (1, 512), dtype=torch.int64, is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 4096, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf3, (1, 512), dtype=torch.int64, is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 15627264, device=device(type='cuda', index=0))
    reader.tensor(buf4, (30522, 128), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf5, (512, 128), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf6, (2, 128), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf7, (128,), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf8, (128,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf9, (256, 128), (1, 256), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf10, (256,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf11, (128, 256), (1, 128), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf12, (128,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf13, (128, 256), (1, 128), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf14, (128,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf15, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf16, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf17, (128, 1), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf18, (128, 256), (1, 128), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf19, (128,), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf20, (18, 128), (1, 18), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf21, (18,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf22, (128, 256), (1, 128), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf23, (128,), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf24, (256, 256), (1, 256), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf25, (256,), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf26, (256,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf27, (256,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf28, (1024, 256), (1, 1024), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf29, (1024,), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf30, (256, 1024), (1, 256), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf31, (256,), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf32, (256,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf33, (256,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf34, (128, 256), (1, 128), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf35, (128,), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf36, (128, 256), (1, 128), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf37, (128,), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf38, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf39, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf40, (128, 1), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf41, (128, 256), (1, 128), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf42, (128,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf43, (18, 128), (1, 18), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf44, (18,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf45, (128, 256), (1, 128), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf46, (128,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf47, (256, 256), (1, 256), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf48, (256,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf49, (256,), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf50, (256,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf51, (1024, 256), (1, 1024), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf52, (1024,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf53, (256, 1024), (1, 256), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf54, (256,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf55, (256,), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf56, (256,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf57, (128, 256), (1, 128), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf58, (128,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf59, (128, 256), (1, 128), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf60, (128,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf61, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf62, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf63, (128, 1), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf64, (128, 256), (1, 128), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf65, (128,), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf66, (18, 128), (1, 18), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf67, (18,), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf68, (128, 256), (1, 128), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf69, (128,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf70, (256, 256), (1, 256), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf71, (256,), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf72, (256,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf73, (256,), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf74, (1024, 256), (1, 1024), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf75, (1024,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf76, (256, 1024), (1, 256), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf77, (256,), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf78, (256,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf79, (256,), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf80, (128, 256), (1, 128), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf81, (128,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf82, (128, 256), (1, 128), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf83, (128,), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf84, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf85, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf86, (128, 1), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf87, (128, 256), (1, 128), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf88, (128,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf89, (18, 128), (1, 18), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf90, (18,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf91, (128, 256), (1, 128), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf92, (128,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf93, (256, 256), (1, 256), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf94, (256,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf95, (256,), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf96, (256,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf97, (1024, 256), (1, 1024), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf98, (1024,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf99, (256, 1024), (1, 256), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf100, (256,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf101, (256,), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf102, (256,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf103, (128, 256), (1, 128), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf104, (128,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf105, (128, 256), (1, 128), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf106, (128,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf107, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf108, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf109, (128, 1), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf110, (128, 256), (1, 128), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf111, (128,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf112, (18, 128), (1, 18), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf113, (18,), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf114, (128, 256), (1, 128), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf115, (128,), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf116, (256, 256), (1, 256), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf117, (256,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf118, (256,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf119, (256,), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf120, (1024, 256), (1, 1024), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf121, (1024,), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf122, (256, 1024), (1, 256), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf123, (256,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf124, (256,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf125, (256,), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf126, (128, 256), (1, 128), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf127, (128,), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf128, (128, 256), (1, 128), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf129, (128,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf130, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf131, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf132, (128, 1), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf133, (128, 256), (1, 128), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf134, (128,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf135, (18, 128), (1, 18), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf136, (18,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf137, (128, 256), (1, 128), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf138, (128,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf139, (256, 256), (1, 256), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf140, (256,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf141, (256,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf142, (256,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf143, (1024, 256), (1, 1024), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf144, (1024,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf145, (256, 1024), (1, 256), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf146, (256,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf147, (256,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf148, (256,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf149, (128, 256), (1, 128), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf150, (128,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf151, (128, 256), (1, 128), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf152, (128,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf153, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf154, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf155, (128, 1), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf156, (128, 256), (1, 128), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf157, (128,), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf158, (18, 128), (1, 18), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf159, (18,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf160, (128, 256), (1, 128), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf161, (128,), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf162, (256, 256), (1, 256), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf163, (256,), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf164, (256,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf165, (256,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf166, (1024, 256), (1, 1024), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf167, (1024,), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf168, (256, 1024), (1, 256), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf169, (256,), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf170, (256,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf171, (256,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf172, (128, 256), (1, 128), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf173, (128,), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf174, (128, 256), (1, 128), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf175, (128,), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf176, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf177, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf178, (128, 1), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf179, (128, 256), (1, 128), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf180, (128,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf181, (18, 128), (1, 18), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf182, (18,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf183, (128, 256), (1, 128), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf184, (128,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf185, (256, 256), (1, 256), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf186, (256,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf187, (256,), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf188, (256,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf189, (1024, 256), (1, 1024), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf190, (1024,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf191, (256, 1024), (1, 256), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf192, (256,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf193, (256,), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf194, (256,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf195, (128, 256), (1, 128), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf196, (128,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf197, (128, 256), (1, 128), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf198, (128,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf199, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf200, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf201, (128, 1), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf202, (128, 256), (1, 128), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf203, (128,), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf204, (18, 128), (1, 18), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf205, (18,), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf206, (128, 256), (1, 128), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf207, (128,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf208, (256, 256), (1, 256), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf209, (256,), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf210, (256,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf211, (256,), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf212, (1024, 256), (1, 1024), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf213, (1024,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf214, (256, 1024), (1, 256), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf215, (256,), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf216, (256,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf217, (256,), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf218, (128, 256), (1, 128), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf219, (128,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf220, (128, 256), (1, 128), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf221, (128,), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf222, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf223, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf224, (128, 1), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf225, (128, 256), (1, 128), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf226, (128,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf227, (18, 128), (1, 18), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf228, (18,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf229, (128, 256), (1, 128), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf230, (128,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf231, (256, 256), (1, 256), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf232, (256,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf233, (256,), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf234, (256,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf235, (1024, 256), (1, 1024), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf236, (1024,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf237, (256, 1024), (1, 256), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf238, (256,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf239, (256,), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf240, (256,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf241, (128, 256), (1, 128), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf242, (128,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf243, (128, 256), (1, 128), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf244, (128,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf245, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf246, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf247, (128, 1), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf248, (128, 256), (1, 128), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf249, (128,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf250, (18, 128), (1, 18), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf251, (18,), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf252, (128, 256), (1, 128), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf253, (128,), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf254, (256, 256), (1, 256), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf255, (256,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf256, (256,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf257, (256,), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf258, (1024, 256), (1, 1024), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf259, (1024,), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf260, (256, 1024), (1, 256), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf261, (256,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf262, (256,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf263, (256,), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf264, (128, 256), (1, 128), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf265, (128,), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf266, (128, 256), (1, 128), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf267, (128,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf268, (256, 1, 9), (1, 1, 256), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf269, (128, 256, 1), (1, 128, 32768), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf270, (128, 1), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf271, (128, 256), (1, 128), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf272, (128,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 9216, device=device(type='cuda', index=0))
    reader.tensor(buf273, (18, 128), (1, 18), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 72, device=device(type='cuda', index=0))
    reader.tensor(buf274, (18,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 131072, device=device(type='cuda', index=0))
    reader.tensor(buf275, (128, 256), (1, 128), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf276, (128,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 262144, device=device(type='cuda', index=0))
    reader.tensor(buf277, (256, 256), (1, 256), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf278, (256,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf279, (256,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf280, (256,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf281, (1024, 256), (1, 1024), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf282, (1024,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 1048576, device=device(type='cuda', index=0))
    reader.tensor(buf283, (256, 1024), (1, 256), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf284, (256,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf285, (256,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf286, (256,), is_leaf=True)  # arg286_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
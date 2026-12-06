
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/followup-attention/cache/tmpoju2fh69'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/followup-attention/cache/tmpoju2fh69/triton'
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
torch._inductor.config.fx_graph_cache = False
torch._inductor.config.max_autotune = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/followup/attention/raw/consumer-trace/A-off'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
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
        permute_12 = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None
        clone_1 = torch.ops.aten.clone.default(permute_12, memory_format = torch.contiguous_format);  permute_12 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(clone_1, -1);  clone_1 = None
        iota_4 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(iota_4, 0);  iota_4 = None
        iota_5 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(iota_5, -1);  iota_5 = None
        add_8 = torch.ops.aten.add.Tensor(unsqueeze_10, unsqueeze_11);  unsqueeze_10 = unsqueeze_11 = None
        iota_6 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(iota_6, 0);  iota_6 = None
        iota_7 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(iota_7, -1);  iota_7 = None
        add_9 = torch.ops.aten.add.Tensor(unsqueeze_12, unsqueeze_13);  unsqueeze_12 = unsqueeze_13 = None
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(unsqueeze_9, [0, 0, 4, 4], 0.0);  unsqueeze_9 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(add_8, -1);  add_8 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        index_1 = torch.ops.aten.index.Tensor(constant_pad_nd, [None, None, unsqueeze_15, add_9]);  constant_pad_nd = unsqueeze_15 = add_9 = None
        permute_13 = torch.ops.aten.permute.default(index_1, [0, 1, 2, 4, 3, 5]);  index_1 = None
        view_17 = torch.ops.aten.view.default(permute_13, [4, 1152, 128]);  permute_13 = None
        permute_14 = torch.ops.aten.permute.default(view_17, [0, 2, 1]);  view_17 = None
        view_18 = torch.ops.aten.view.default(permute_14, [4, 128, 128, 9]);  permute_14 = None
        clone_2 = torch.ops.aten.clone.default(view_18, memory_format = torch.contiguous_format);  view_18 = None
        view_19 = torch.ops.aten.view.default(clone_2, [1024, 64, 9]);  clone_2 = None
        expand_2 = torch.ops.aten.expand.default(view_19, [1024, 64, 9]);  view_19 = None
        expand_3 = torch.ops.aten.expand.default(div, [1024, 9, 1]);  div = None
        bmm = torch.ops.aten.bmm.default(expand_2, expand_3);  expand_2 = expand_3 = None
        view_23 = torch.ops.aten.view.default(bmm, [-1, 128]);  bmm = None
        permute_15 = torch.ops.aten.permute.default(permute_7, [0, 1, 3, 2]);  permute_7 = None
        expand_4 = torch.ops.aten.expand.default(permute_6, [4, 2, 128, 64]);  permute_6 = None
        clone_3 = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_24 = torch.ops.aten.view.default(clone_3, [8, 128, 64]);  clone_3 = None
        expand_5 = torch.ops.aten.expand.default(permute_15, [4, 2, 64, 128]);  permute_15 = None
        clone_4 = torch.ops.aten.clone.default(expand_5, memory_format = torch.contiguous_format);  expand_5 = None
        view_25 = torch.ops.aten.view.default(clone_4, [8, 64, 128]);  clone_4 = None
        bmm_1 = torch.ops.aten.bmm.default(view_24, view_25);  view_24 = view_25 = None
        view_26 = torch.ops.aten.view.default(bmm_1, [4, 2, 128, 128]);  bmm_1 = None
        div_1 = torch.ops.aten.div.Tensor(view_26, 8.0);  view_26 = None
        add_10 = torch.ops.aten.add.Tensor(div_1, where);  div_1 = None
        amax_1 = torch.ops.aten.amax.default(add_10, [-1], True)
        sub_2 = torch.ops.aten.sub.Tensor(add_10, amax_1);  add_10 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_2);  sub_2 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_2 = torch.ops.aten.div.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
        expand_6 = torch.ops.aten.expand.default(div_2, [4, 2, 128, 128]);  div_2 = None
        view_27 = torch.ops.aten.view.default(expand_6, [8, 128, 128]);  expand_6 = None
        expand_7 = torch.ops.aten.expand.default(permute_8, [4, 2, 128, 64]);  permute_8 = None
        clone_5 = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_28 = torch.ops.aten.view.default(clone_5, [8, 128, 64]);  clone_5 = None
        bmm_2 = torch.ops.aten.bmm.default(view_27, view_28);  view_27 = view_28 = None
        view_29 = torch.ops.aten.view.default(bmm_2, [4, 2, 128, 64]);  bmm_2 = None
        permute_16 = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3]);  view_29 = None
        clone_6 = torch.ops.aten.clone.default(permute_16, memory_format = torch.contiguous_format);  permute_16 = None
        view_30 = torch.ops.aten.view.default(view_23, [4, -1, 2, 64]);  view_23 = None
        cat = torch.ops.aten.cat.default([clone_6, view_30], 2);  clone_6 = view_30 = None
        view_31 = torch.ops.aten.view.default(cat, [4, 128, 256]);  cat = None
        view_32 = torch.ops.aten.view.default(view_31, [512, 256]);  view_31 = None
        permute_17 = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        addmm_5 = torch.ops.aten.addmm.default(arg25_1, view_32, permute_17);  arg25_1 = view_32 = permute_17 = None
        view_33 = torch.ops.aten.view.default(addmm_5, [4, 128, 256]);  addmm_5 = None
        add_11 = torch.ops.aten.add.Tensor(view_33, view_1);  view_33 = view_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_2, 1e-12);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_11, getitem_3);  add_11 = getitem_3 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_1);  sub_3 = rsqrt_1 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, arg26_1);  mul_3 = arg26_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_4, arg27_1);  mul_4 = arg27_1 = None
        view_34 = torch.ops.aten.view.default(add_13, [512, 256])
        permute_18 = torch.ops.aten.permute.default(arg28_1, [1, 0]);  arg28_1 = None
        addmm_6 = torch.ops.aten.addmm.default(arg29_1, view_34, permute_18);  arg29_1 = view_34 = permute_18 = None
        view_35 = torch.ops.aten.view.default(addmm_6, [4, 128, 1024]);  addmm_6 = None
        mul_5 = torch.ops.aten.mul.Tensor(view_35, 0.5)
        mul_6 = torch.ops.aten.mul.Tensor(view_35, 0.7071067811865476);  view_35 = None
        erf = torch.ops.aten.erf.default(mul_6);  mul_6 = None
        add_14 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_5, add_14);  mul_5 = add_14 = None
        view_36 = torch.ops.aten.view.default(mul_7, [512, 1024]);  mul_7 = None
        permute_19 = torch.ops.aten.permute.default(arg30_1, [1, 0]);  arg30_1 = None
        addmm_7 = torch.ops.aten.addmm.default(arg31_1, view_36, permute_19);  arg31_1 = view_36 = permute_19 = None
        view_37 = torch.ops.aten.view.default(addmm_7, [4, 128, 256]);  addmm_7 = None
        add_15 = torch.ops.aten.add.Tensor(view_37, add_13);  view_37 = add_13 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_15, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_16 = torch.ops.aten.add.Tensor(getitem_4, 1e-12);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_15, getitem_5);  add_15 = getitem_5 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg32_1);  mul_8 = arg32_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_9, arg33_1);  mul_9 = arg33_1 = None
        view_38 = torch.ops.aten.view.default(add_17, [512, 256])
        permute_20 = torch.ops.aten.permute.default(arg34_1, [1, 0]);  arg34_1 = None
        addmm_8 = torch.ops.aten.addmm.default(arg35_1, view_38, permute_20);  arg35_1 = view_38 = permute_20 = None
        view_39 = torch.ops.aten.view.default(addmm_8, [4, 128, 128]);  addmm_8 = None
        view_40 = torch.ops.aten.view.default(add_17, [512, 256])
        permute_21 = torch.ops.aten.permute.default(arg36_1, [1, 0]);  arg36_1 = None
        addmm_9 = torch.ops.aten.addmm.default(arg37_1, view_40, permute_21);  arg37_1 = view_40 = permute_21 = None
        view_41 = torch.ops.aten.view.default(addmm_9, [4, 128, 128]);  addmm_9 = None
        permute_22 = torch.ops.aten.permute.default(add_17, [0, 2, 1])
        convolution_2 = torch.ops.aten.convolution.default(permute_22, arg38_1, None, [1], [4], [1], False, [0], 256);  permute_22 = arg38_1 = None
        convolution_3 = torch.ops.aten.convolution.default(convolution_2, arg39_1, None, [1], [0], [1], False, [0], 1);  convolution_2 = arg39_1 = None
        add_18 = torch.ops.aten.add.Tensor(convolution_3, arg40_1);  convolution_3 = arg40_1 = None
        view_42 = torch.ops.aten.view.default(add_17, [512, 256])
        permute_24 = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        addmm_10 = torch.ops.aten.addmm.default(arg42_1, view_42, permute_24);  arg42_1 = view_42 = permute_24 = None
        view_43 = torch.ops.aten.view.default(addmm_10, [4, 128, 128]);  addmm_10 = None
        view_44 = torch.ops.aten.view.default(view_43, [4, 128, -1, 64])
        permute_25 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None
        view_45 = torch.ops.aten.view.default(view_39, [4, 128, -1, 64]);  view_39 = None
        permute_26 = torch.ops.aten.permute.default(view_45, [0, 2, 1, 3]);  view_45 = None
        view_46 = torch.ops.aten.view.default(view_41, [4, 128, -1, 64]);  view_41 = None
        permute_27 = torch.ops.aten.permute.default(view_46, [0, 2, 1, 3]);  view_46 = None
        permute_28 = torch.ops.aten.permute.default(add_18, [0, 2, 1]);  add_18 = None
        mul_10 = torch.ops.aten.mul.Tensor(permute_28, view_43);  permute_28 = view_43 = None
        permute_29 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        clone_7 = torch.ops.aten.clone.default(mul_10, memory_format = torch.contiguous_format);  mul_10 = None
        view_47 = torch.ops.aten.view.default(clone_7, [512, 128]);  clone_7 = None
        mm_1 = torch.ops.aten.mm.default(view_47, permute_29);  view_47 = permute_29 = None
        view_48 = torch.ops.aten.view.default(mm_1, [4, 128, 18]);  mm_1 = None
        add_19 = torch.ops.aten.add.Tensor(view_48, arg44_1);  view_48 = arg44_1 = None
        view_49 = torch.ops.aten.view.default(add_19, [-1, 9, 1]);  add_19 = None
        amax_2 = torch.ops.aten.amax.default(view_49, [1], True)
        sub_5 = torch.ops.aten.sub.Tensor(view_49, amax_2);  view_49 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_5);  sub_5 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_2, [1], True)
        div_3 = torch.ops.aten.div.Tensor(exp_2, sum_3);  exp_2 = sum_3 = None
        view_50 = torch.ops.aten.view.default(add_17, [512, 256])
        permute_30 = torch.ops.aten.permute.default(arg45_1, [1, 0]);  arg45_1 = None
        addmm_11 = torch.ops.aten.addmm.default(arg46_1, view_50, permute_30);  arg46_1 = view_50 = permute_30 = None
        view_51 = torch.ops.aten.view.default(addmm_11, [4, 128, 128]);  addmm_11 = None
        permute_31 = torch.ops.aten.permute.default(view_51, [0, 2, 1]);  view_51 = None
        clone_8 = torch.ops.aten.clone.default(permute_31, memory_format = torch.contiguous_format);  permute_31 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(clone_8, -1);  clone_8 = None
        iota_8 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(iota_8, 0);  iota_8 = None
        iota_9 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(iota_9, -1);  iota_9 = None
        add_20 = torch.ops.aten.add.Tensor(unsqueeze_17, unsqueeze_18);  unsqueeze_17 = unsqueeze_18 = None
        iota_10 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(iota_10, 0);  iota_10 = None
        iota_11 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(iota_11, -1);  iota_11 = None
        add_21 = torch.ops.aten.add.Tensor(unsqueeze_19, unsqueeze_20);  unsqueeze_19 = unsqueeze_20 = None
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(unsqueeze_16, [0, 0, 4, 4], 0.0);  unsqueeze_16 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(add_20, -1);  add_20 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(unsqueeze_21, -1);  unsqueeze_21 = None
        index_2 = torch.ops.aten.index.Tensor(constant_pad_nd_1, [None, None, unsqueeze_22, add_21]);  constant_pad_nd_1 = unsqueeze_22 = add_21 = None
        permute_32 = torch.ops.aten.permute.default(index_2, [0, 1, 2, 4, 3, 5]);  index_2 = None
        view_53 = torch.ops.aten.view.default(permute_32, [4, 1152, 128]);  permute_32 = None
        permute_33 = torch.ops.aten.permute.default(view_53, [0, 2, 1]);  view_53 = None
        view_54 = torch.ops.aten.view.default(permute_33, [4, 128, 128, 9]);  permute_33 = None
        clone_9 = torch.ops.aten.clone.default(view_54, memory_format = torch.contiguous_format);  view_54 = None
        view_55 = torch.ops.aten.view.default(clone_9, [1024, 64, 9]);  clone_9 = None
        expand_8 = torch.ops.aten.expand.default(view_55, [1024, 64, 9]);  view_55 = None
        expand_9 = torch.ops.aten.expand.default(div_3, [1024, 9, 1]);  div_3 = None
        bmm_3 = torch.ops.aten.bmm.default(expand_8, expand_9);  expand_8 = expand_9 = None
        view_59 = torch.ops.aten.view.default(bmm_3, [-1, 128]);  bmm_3 = None
        permute_34 = torch.ops.aten.permute.default(permute_26, [0, 1, 3, 2]);  permute_26 = None
        expand_10 = torch.ops.aten.expand.default(permute_25, [4, 2, 128, 64]);  permute_25 = None
        clone_10 = torch.ops.aten.clone.default(expand_10, memory_format = torch.contiguous_format);  expand_10 = None
        view_60 = torch.ops.aten.view.default(clone_10, [8, 128, 64]);  clone_10 = None
        expand_11 = torch.ops.aten.expand.default(permute_34, [4, 2, 64, 128]);  permute_34 = None
        clone_11 = torch.ops.aten.clone.default(expand_11, memory_format = torch.contiguous_format);  expand_11 = None
        view_61 = torch.ops.aten.view.default(clone_11, [8, 64, 128]);  clone_11 = None
        bmm_4 = torch.ops.aten.bmm.default(view_60, view_61);  view_60 = view_61 = None
        view_62 = torch.ops.aten.view.default(bmm_4, [4, 2, 128, 128]);  bmm_4 = None
        div_4 = torch.ops.aten.div.Tensor(view_62, 8.0);  view_62 = None
        add_22 = torch.ops.aten.add.Tensor(div_4, where);  div_4 = None
        amax_3 = torch.ops.aten.amax.default(add_22, [-1], True)
        sub_6 = torch.ops.aten.sub.Tensor(add_22, amax_3);  add_22 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_6);  sub_6 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_5 = torch.ops.aten.div.Tensor(exp_3, sum_4);  exp_3 = sum_4 = None
        expand_12 = torch.ops.aten.expand.default(div_5, [4, 2, 128, 128]);  div_5 = None
        view_63 = torch.ops.aten.view.default(expand_12, [8, 128, 128]);  expand_12 = None
        expand_13 = torch.ops.aten.expand.default(permute_27, [4, 2, 128, 64]);  permute_27 = None
        clone_12 = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_64 = torch.ops.aten.view.default(clone_12, [8, 128, 64]);  clone_12 = None
        bmm_5 = torch.ops.aten.bmm.default(view_63, view_64);  view_63 = view_64 = None
        view_65 = torch.ops.aten.view.default(bmm_5, [4, 2, 128, 64]);  bmm_5 = None
        permute_35 = torch.ops.aten.permute.default(view_65, [0, 2, 1, 3]);  view_65 = None
        clone_13 = torch.ops.aten.clone.default(permute_35, memory_format = torch.contiguous_format);  permute_35 = None
        view_66 = torch.ops.aten.view.default(view_59, [4, -1, 2, 64]);  view_59 = None
        cat_1 = torch.ops.aten.cat.default([clone_13, view_66], 2);  clone_13 = view_66 = None
        view_67 = torch.ops.aten.view.default(cat_1, [4, 128, 256]);  cat_1 = None
        view_68 = torch.ops.aten.view.default(view_67, [512, 256]);  view_67 = None
        permute_36 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        addmm_12 = torch.ops.aten.addmm.default(arg48_1, view_68, permute_36);  arg48_1 = view_68 = permute_36 = None
        view_69 = torch.ops.aten.view.default(addmm_12, [4, 128, 256]);  addmm_12 = None
        add_23 = torch.ops.aten.add.Tensor(view_69, add_17);  view_69 = add_17 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_23, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_24 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_23, getitem_7);  add_23 = getitem_7 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_3);  sub_7 = rsqrt_3 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, arg49_1);  mul_11 = arg49_1 = None
        add_25 = torch.ops.aten.add.Tensor(mul_12, arg50_1);  mul_12 = arg50_1 = None
        view_70 = torch.ops.aten.view.default(add_25, [512, 256])
        permute_37 = torch.ops.aten.permute.default(arg51_1, [1, 0]);  arg51_1 = None
        addmm_13 = torch.ops.aten.addmm.default(arg52_1, view_70, permute_37);  arg52_1 = view_70 = permute_37 = None
        view_71 = torch.ops.aten.view.default(addmm_13, [4, 128, 1024]);  addmm_13 = None
        mul_13 = torch.ops.aten.mul.Tensor(view_71, 0.5)
        mul_14 = torch.ops.aten.mul.Tensor(view_71, 0.7071067811865476);  view_71 = None
        erf_1 = torch.ops.aten.erf.default(mul_14);  mul_14 = None
        add_26 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_13, add_26);  mul_13 = add_26 = None
        view_72 = torch.ops.aten.view.default(mul_15, [512, 1024]);  mul_15 = None
        permute_38 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        addmm_14 = torch.ops.aten.addmm.default(arg54_1, view_72, permute_38);  arg54_1 = view_72 = permute_38 = None
        view_73 = torch.ops.aten.view.default(addmm_14, [4, 128, 256]);  addmm_14 = None
        add_27 = torch.ops.aten.add.Tensor(view_73, add_25);  view_73 = add_25 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_27, getitem_9);  add_27 = getitem_9 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_4);  sub_8 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg55_1);  mul_16 = arg55_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_17, arg56_1);  mul_17 = arg56_1 = None
        view_74 = torch.ops.aten.view.default(add_29, [512, 256])
        permute_39 = torch.ops.aten.permute.default(arg57_1, [1, 0]);  arg57_1 = None
        addmm_15 = torch.ops.aten.addmm.default(arg58_1, view_74, permute_39);  arg58_1 = view_74 = permute_39 = None
        view_75 = torch.ops.aten.view.default(addmm_15, [4, 128, 128]);  addmm_15 = None
        view_76 = torch.ops.aten.view.default(add_29, [512, 256])
        permute_40 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm_16 = torch.ops.aten.addmm.default(arg60_1, view_76, permute_40);  arg60_1 = view_76 = permute_40 = None
        view_77 = torch.ops.aten.view.default(addmm_16, [4, 128, 128]);  addmm_16 = None
        permute_41 = torch.ops.aten.permute.default(add_29, [0, 2, 1])
        convolution_4 = torch.ops.aten.convolution.default(permute_41, arg61_1, None, [1], [4], [1], False, [0], 256);  permute_41 = arg61_1 = None
        convolution_5 = torch.ops.aten.convolution.default(convolution_4, arg62_1, None, [1], [0], [1], False, [0], 1);  convolution_4 = arg62_1 = None
        add_30 = torch.ops.aten.add.Tensor(convolution_5, arg63_1);  convolution_5 = arg63_1 = None
        view_78 = torch.ops.aten.view.default(add_29, [512, 256])
        permute_43 = torch.ops.aten.permute.default(arg64_1, [1, 0]);  arg64_1 = None
        addmm_17 = torch.ops.aten.addmm.default(arg65_1, view_78, permute_43);  arg65_1 = view_78 = permute_43 = None
        view_79 = torch.ops.aten.view.default(addmm_17, [4, 128, 128]);  addmm_17 = None
        view_80 = torch.ops.aten.view.default(view_79, [4, 128, -1, 64])
        permute_44 = torch.ops.aten.permute.default(view_80, [0, 2, 1, 3]);  view_80 = None
        view_81 = torch.ops.aten.view.default(view_75, [4, 128, -1, 64]);  view_75 = None
        permute_45 = torch.ops.aten.permute.default(view_81, [0, 2, 1, 3]);  view_81 = None
        view_82 = torch.ops.aten.view.default(view_77, [4, 128, -1, 64]);  view_77 = None
        permute_46 = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None
        permute_47 = torch.ops.aten.permute.default(add_30, [0, 2, 1]);  add_30 = None
        mul_18 = torch.ops.aten.mul.Tensor(permute_47, view_79);  permute_47 = view_79 = None
        permute_48 = torch.ops.aten.permute.default(arg66_1, [1, 0]);  arg66_1 = None
        clone_14 = torch.ops.aten.clone.default(mul_18, memory_format = torch.contiguous_format);  mul_18 = None
        view_83 = torch.ops.aten.view.default(clone_14, [512, 128]);  clone_14 = None
        mm_2 = torch.ops.aten.mm.default(view_83, permute_48);  view_83 = permute_48 = None
        view_84 = torch.ops.aten.view.default(mm_2, [4, 128, 18]);  mm_2 = None
        add_31 = torch.ops.aten.add.Tensor(view_84, arg67_1);  view_84 = arg67_1 = None
        view_85 = torch.ops.aten.view.default(add_31, [-1, 9, 1]);  add_31 = None
        amax_4 = torch.ops.aten.amax.default(view_85, [1], True)
        sub_9 = torch.ops.aten.sub.Tensor(view_85, amax_4);  view_85 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_9);  sub_9 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_4, [1], True)
        div_6 = torch.ops.aten.div.Tensor(exp_4, sum_5);  exp_4 = sum_5 = None
        view_86 = torch.ops.aten.view.default(add_29, [512, 256])
        permute_49 = torch.ops.aten.permute.default(arg68_1, [1, 0]);  arg68_1 = None
        addmm_18 = torch.ops.aten.addmm.default(arg69_1, view_86, permute_49);  arg69_1 = view_86 = permute_49 = None
        view_87 = torch.ops.aten.view.default(addmm_18, [4, 128, 128]);  addmm_18 = None
        permute_50 = torch.ops.aten.permute.default(view_87, [0, 2, 1]);  view_87 = None
        clone_15 = torch.ops.aten.clone.default(permute_50, memory_format = torch.contiguous_format);  permute_50 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(clone_15, -1);  clone_15 = None
        iota_12 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(iota_12, 0);  iota_12 = None
        iota_13 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(iota_13, -1);  iota_13 = None
        add_32 = torch.ops.aten.add.Tensor(unsqueeze_24, unsqueeze_25);  unsqueeze_24 = unsqueeze_25 = None
        iota_14 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(iota_14, 0);  iota_14 = None
        iota_15 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(iota_15, -1);  iota_15 = None
        add_33 = torch.ops.aten.add.Tensor(unsqueeze_26, unsqueeze_27);  unsqueeze_26 = unsqueeze_27 = None
        constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(unsqueeze_23, [0, 0, 4, 4], 0.0);  unsqueeze_23 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(add_32, -1);  add_32 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        index_3 = torch.ops.aten.index.Tensor(constant_pad_nd_2, [None, None, unsqueeze_29, add_33]);  constant_pad_nd_2 = unsqueeze_29 = add_33 = None
        permute_51 = torch.ops.aten.permute.default(index_3, [0, 1, 2, 4, 3, 5]);  index_3 = None
        view_89 = torch.ops.aten.view.default(permute_51, [4, 1152, 128]);  permute_51 = None
        permute_52 = torch.ops.aten.permute.default(view_89, [0, 2, 1]);  view_89 = None
        view_90 = torch.ops.aten.view.default(permute_52, [4, 128, 128, 9]);  permute_52 = None
        clone_16 = torch.ops.aten.clone.default(view_90, memory_format = torch.contiguous_format);  view_90 = None
        view_91 = torch.ops.aten.view.default(clone_16, [1024, 64, 9]);  clone_16 = None
        expand_14 = torch.ops.aten.expand.default(view_91, [1024, 64, 9]);  view_91 = None
        expand_15 = torch.ops.aten.expand.default(div_6, [1024, 9, 1]);  div_6 = None
        bmm_6 = torch.ops.aten.bmm.default(expand_14, expand_15);  expand_14 = expand_15 = None
        view_95 = torch.ops.aten.view.default(bmm_6, [-1, 128]);  bmm_6 = None
        permute_53 = torch.ops.aten.permute.default(permute_45, [0, 1, 3, 2]);  permute_45 = None
        expand_16 = torch.ops.aten.expand.default(permute_44, [4, 2, 128, 64]);  permute_44 = None
        clone_17 = torch.ops.aten.clone.default(expand_16, memory_format = torch.contiguous_format);  expand_16 = None
        view_96 = torch.ops.aten.view.default(clone_17, [8, 128, 64]);  clone_17 = None
        expand_17 = torch.ops.aten.expand.default(permute_53, [4, 2, 64, 128]);  permute_53 = None
        clone_18 = torch.ops.aten.clone.default(expand_17, memory_format = torch.contiguous_format);  expand_17 = None
        view_97 = torch.ops.aten.view.default(clone_18, [8, 64, 128]);  clone_18 = None
        bmm_7 = torch.ops.aten.bmm.default(view_96, view_97);  view_96 = view_97 = None
        view_98 = torch.ops.aten.view.default(bmm_7, [4, 2, 128, 128]);  bmm_7 = None
        div_7 = torch.ops.aten.div.Tensor(view_98, 8.0);  view_98 = None
        add_34 = torch.ops.aten.add.Tensor(div_7, where);  div_7 = None
        amax_5 = torch.ops.aten.amax.default(add_34, [-1], True)
        sub_10 = torch.ops.aten.sub.Tensor(add_34, amax_5);  add_34 = amax_5 = None
        exp_5 = torch.ops.aten.exp.default(sub_10);  sub_10 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_5, [-1], True)
        div_8 = torch.ops.aten.div.Tensor(exp_5, sum_6);  exp_5 = sum_6 = None
        expand_18 = torch.ops.aten.expand.default(div_8, [4, 2, 128, 128]);  div_8 = None
        view_99 = torch.ops.aten.view.default(expand_18, [8, 128, 128]);  expand_18 = None
        expand_19 = torch.ops.aten.expand.default(permute_46, [4, 2, 128, 64]);  permute_46 = None
        clone_19 = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_100 = torch.ops.aten.view.default(clone_19, [8, 128, 64]);  clone_19 = None
        bmm_8 = torch.ops.aten.bmm.default(view_99, view_100);  view_99 = view_100 = None
        view_101 = torch.ops.aten.view.default(bmm_8, [4, 2, 128, 64]);  bmm_8 = None
        permute_54 = torch.ops.aten.permute.default(view_101, [0, 2, 1, 3]);  view_101 = None
        clone_20 = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format);  permute_54 = None
        view_102 = torch.ops.aten.view.default(view_95, [4, -1, 2, 64]);  view_95 = None
        cat_2 = torch.ops.aten.cat.default([clone_20, view_102], 2);  clone_20 = view_102 = None
        view_103 = torch.ops.aten.view.default(cat_2, [4, 128, 256]);  cat_2 = None
        view_104 = torch.ops.aten.view.default(view_103, [512, 256]);  view_103 = None
        permute_55 = torch.ops.aten.permute.default(arg70_1, [1, 0]);  arg70_1 = None
        addmm_19 = torch.ops.aten.addmm.default(arg71_1, view_104, permute_55);  arg71_1 = view_104 = permute_55 = None
        view_105 = torch.ops.aten.view.default(addmm_19, [4, 128, 256]);  addmm_19 = None
        add_35 = torch.ops.aten.add.Tensor(view_105, add_29);  view_105 = add_29 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_10, 1e-12);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_35, getitem_11);  add_35 = getitem_11 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_5);  sub_11 = rsqrt_5 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, arg72_1);  mul_19 = arg72_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_20, arg73_1);  mul_20 = arg73_1 = None
        view_106 = torch.ops.aten.view.default(add_37, [512, 256])
        permute_56 = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        addmm_20 = torch.ops.aten.addmm.default(arg75_1, view_106, permute_56);  arg75_1 = view_106 = permute_56 = None
        view_107 = torch.ops.aten.view.default(addmm_20, [4, 128, 1024]);  addmm_20 = None
        mul_21 = torch.ops.aten.mul.Tensor(view_107, 0.5)
        mul_22 = torch.ops.aten.mul.Tensor(view_107, 0.7071067811865476);  view_107 = None
        erf_2 = torch.ops.aten.erf.default(mul_22);  mul_22 = None
        add_38 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_21, add_38);  mul_21 = add_38 = None
        view_108 = torch.ops.aten.view.default(mul_23, [512, 1024]);  mul_23 = None
        permute_57 = torch.ops.aten.permute.default(arg76_1, [1, 0]);  arg76_1 = None
        addmm_21 = torch.ops.aten.addmm.default(arg77_1, view_108, permute_57);  arg77_1 = view_108 = permute_57 = None
        view_109 = torch.ops.aten.view.default(addmm_21, [4, 128, 256]);  addmm_21 = None
        add_39 = torch.ops.aten.add.Tensor(view_109, add_37);  view_109 = add_37 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_39, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_40 = torch.ops.aten.add.Tensor(getitem_12, 1e-12);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_39, getitem_13);  add_39 = getitem_13 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_6);  sub_12 = rsqrt_6 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg78_1);  mul_24 = arg78_1 = None
        add_41 = torch.ops.aten.add.Tensor(mul_25, arg79_1);  mul_25 = arg79_1 = None
        view_110 = torch.ops.aten.view.default(add_41, [512, 256])
        permute_58 = torch.ops.aten.permute.default(arg80_1, [1, 0]);  arg80_1 = None
        addmm_22 = torch.ops.aten.addmm.default(arg81_1, view_110, permute_58);  arg81_1 = view_110 = permute_58 = None
        view_111 = torch.ops.aten.view.default(addmm_22, [4, 128, 128]);  addmm_22 = None
        view_112 = torch.ops.aten.view.default(add_41, [512, 256])
        permute_59 = torch.ops.aten.permute.default(arg82_1, [1, 0]);  arg82_1 = None
        addmm_23 = torch.ops.aten.addmm.default(arg83_1, view_112, permute_59);  arg83_1 = view_112 = permute_59 = None
        view_113 = torch.ops.aten.view.default(addmm_23, [4, 128, 128]);  addmm_23 = None
        permute_60 = torch.ops.aten.permute.default(add_41, [0, 2, 1])
        convolution_6 = torch.ops.aten.convolution.default(permute_60, arg84_1, None, [1], [4], [1], False, [0], 256);  permute_60 = arg84_1 = None
        convolution_7 = torch.ops.aten.convolution.default(convolution_6, arg85_1, None, [1], [0], [1], False, [0], 1);  convolution_6 = arg85_1 = None
        add_42 = torch.ops.aten.add.Tensor(convolution_7, arg86_1);  convolution_7 = arg86_1 = None
        view_114 = torch.ops.aten.view.default(add_41, [512, 256])
        permute_62 = torch.ops.aten.permute.default(arg87_1, [1, 0]);  arg87_1 = None
        addmm_24 = torch.ops.aten.addmm.default(arg88_1, view_114, permute_62);  arg88_1 = view_114 = permute_62 = None
        view_115 = torch.ops.aten.view.default(addmm_24, [4, 128, 128]);  addmm_24 = None
        view_116 = torch.ops.aten.view.default(view_115, [4, 128, -1, 64])
        permute_63 = torch.ops.aten.permute.default(view_116, [0, 2, 1, 3]);  view_116 = None
        view_117 = torch.ops.aten.view.default(view_111, [4, 128, -1, 64]);  view_111 = None
        permute_64 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None
        view_118 = torch.ops.aten.view.default(view_113, [4, 128, -1, 64]);  view_113 = None
        permute_65 = torch.ops.aten.permute.default(view_118, [0, 2, 1, 3]);  view_118 = None
        permute_66 = torch.ops.aten.permute.default(add_42, [0, 2, 1]);  add_42 = None
        mul_26 = torch.ops.aten.mul.Tensor(permute_66, view_115);  permute_66 = view_115 = None
        permute_67 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        clone_21 = torch.ops.aten.clone.default(mul_26, memory_format = torch.contiguous_format);  mul_26 = None
        view_119 = torch.ops.aten.view.default(clone_21, [512, 128]);  clone_21 = None
        mm_3 = torch.ops.aten.mm.default(view_119, permute_67);  view_119 = permute_67 = None
        view_120 = torch.ops.aten.view.default(mm_3, [4, 128, 18]);  mm_3 = None
        add_43 = torch.ops.aten.add.Tensor(view_120, arg90_1);  view_120 = arg90_1 = None
        view_121 = torch.ops.aten.view.default(add_43, [-1, 9, 1]);  add_43 = None
        amax_6 = torch.ops.aten.amax.default(view_121, [1], True)
        sub_13 = torch.ops.aten.sub.Tensor(view_121, amax_6);  view_121 = amax_6 = None
        exp_6 = torch.ops.aten.exp.default(sub_13);  sub_13 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_6, [1], True)
        div_9 = torch.ops.aten.div.Tensor(exp_6, sum_7);  exp_6 = sum_7 = None
        view_122 = torch.ops.aten.view.default(add_41, [512, 256])
        permute_68 = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        addmm_25 = torch.ops.aten.addmm.default(arg92_1, view_122, permute_68);  arg92_1 = view_122 = permute_68 = None
        view_123 = torch.ops.aten.view.default(addmm_25, [4, 128, 128]);  addmm_25 = None
        permute_69 = torch.ops.aten.permute.default(view_123, [0, 2, 1]);  view_123 = None
        clone_22 = torch.ops.aten.clone.default(permute_69, memory_format = torch.contiguous_format);  permute_69 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(clone_22, -1);  clone_22 = None
        iota_16 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(iota_16, 0);  iota_16 = None
        iota_17 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(iota_17, -1);  iota_17 = None
        add_44 = torch.ops.aten.add.Tensor(unsqueeze_31, unsqueeze_32);  unsqueeze_31 = unsqueeze_32 = None
        iota_18 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(iota_18, 0);  iota_18 = None
        iota_19 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(iota_19, -1);  iota_19 = None
        add_45 = torch.ops.aten.add.Tensor(unsqueeze_33, unsqueeze_34);  unsqueeze_33 = unsqueeze_34 = None
        constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(unsqueeze_30, [0, 0, 4, 4], 0.0);  unsqueeze_30 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(add_44, -1);  add_44 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(unsqueeze_35, -1);  unsqueeze_35 = None
        index_4 = torch.ops.aten.index.Tensor(constant_pad_nd_3, [None, None, unsqueeze_36, add_45]);  constant_pad_nd_3 = unsqueeze_36 = add_45 = None
        permute_70 = torch.ops.aten.permute.default(index_4, [0, 1, 2, 4, 3, 5]);  index_4 = None
        view_125 = torch.ops.aten.view.default(permute_70, [4, 1152, 128]);  permute_70 = None
        permute_71 = torch.ops.aten.permute.default(view_125, [0, 2, 1]);  view_125 = None
        view_126 = torch.ops.aten.view.default(permute_71, [4, 128, 128, 9]);  permute_71 = None
        clone_23 = torch.ops.aten.clone.default(view_126, memory_format = torch.contiguous_format);  view_126 = None
        view_127 = torch.ops.aten.view.default(clone_23, [1024, 64, 9]);  clone_23 = None
        expand_20 = torch.ops.aten.expand.default(view_127, [1024, 64, 9]);  view_127 = None
        expand_21 = torch.ops.aten.expand.default(div_9, [1024, 9, 1]);  div_9 = None
        bmm_9 = torch.ops.aten.bmm.default(expand_20, expand_21);  expand_20 = expand_21 = None
        view_131 = torch.ops.aten.view.default(bmm_9, [-1, 128]);  bmm_9 = None
        permute_72 = torch.ops.aten.permute.default(permute_64, [0, 1, 3, 2]);  permute_64 = None
        expand_22 = torch.ops.aten.expand.default(permute_63, [4, 2, 128, 64]);  permute_63 = None
        clone_24 = torch.ops.aten.clone.default(expand_22, memory_format = torch.contiguous_format);  expand_22 = None
        view_132 = torch.ops.aten.view.default(clone_24, [8, 128, 64]);  clone_24 = None
        expand_23 = torch.ops.aten.expand.default(permute_72, [4, 2, 64, 128]);  permute_72 = None
        clone_25 = torch.ops.aten.clone.default(expand_23, memory_format = torch.contiguous_format);  expand_23 = None
        view_133 = torch.ops.aten.view.default(clone_25, [8, 64, 128]);  clone_25 = None
        bmm_10 = torch.ops.aten.bmm.default(view_132, view_133);  view_132 = view_133 = None
        view_134 = torch.ops.aten.view.default(bmm_10, [4, 2, 128, 128]);  bmm_10 = None
        div_10 = torch.ops.aten.div.Tensor(view_134, 8.0);  view_134 = None
        add_46 = torch.ops.aten.add.Tensor(div_10, where);  div_10 = None
        amax_7 = torch.ops.aten.amax.default(add_46, [-1], True)
        sub_14 = torch.ops.aten.sub.Tensor(add_46, amax_7);  add_46 = amax_7 = None
        exp_7 = torch.ops.aten.exp.default(sub_14);  sub_14 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(exp_7, [-1], True)
        div_11 = torch.ops.aten.div.Tensor(exp_7, sum_8);  exp_7 = sum_8 = None
        expand_24 = torch.ops.aten.expand.default(div_11, [4, 2, 128, 128]);  div_11 = None
        view_135 = torch.ops.aten.view.default(expand_24, [8, 128, 128]);  expand_24 = None
        expand_25 = torch.ops.aten.expand.default(permute_65, [4, 2, 128, 64]);  permute_65 = None
        clone_26 = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_136 = torch.ops.aten.view.default(clone_26, [8, 128, 64]);  clone_26 = None
        bmm_11 = torch.ops.aten.bmm.default(view_135, view_136);  view_135 = view_136 = None
        view_137 = torch.ops.aten.view.default(bmm_11, [4, 2, 128, 64]);  bmm_11 = None
        permute_73 = torch.ops.aten.permute.default(view_137, [0, 2, 1, 3]);  view_137 = None
        clone_27 = torch.ops.aten.clone.default(permute_73, memory_format = torch.contiguous_format);  permute_73 = None
        view_138 = torch.ops.aten.view.default(view_131, [4, -1, 2, 64]);  view_131 = None
        cat_3 = torch.ops.aten.cat.default([clone_27, view_138], 2);  clone_27 = view_138 = None
        view_139 = torch.ops.aten.view.default(cat_3, [4, 128, 256]);  cat_3 = None
        view_140 = torch.ops.aten.view.default(view_139, [512, 256]);  view_139 = None
        permute_74 = torch.ops.aten.permute.default(arg93_1, [1, 0]);  arg93_1 = None
        addmm_26 = torch.ops.aten.addmm.default(arg94_1, view_140, permute_74);  arg94_1 = view_140 = permute_74 = None
        view_141 = torch.ops.aten.view.default(addmm_26, [4, 128, 256]);  addmm_26 = None
        add_47 = torch.ops.aten.add.Tensor(view_141, add_41);  view_141 = add_41 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_47, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_47, getitem_15);  add_47 = getitem_15 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_7);  sub_15 = rsqrt_7 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, arg95_1);  mul_27 = arg95_1 = None
        add_49 = torch.ops.aten.add.Tensor(mul_28, arg96_1);  mul_28 = arg96_1 = None
        view_142 = torch.ops.aten.view.default(add_49, [512, 256])
        permute_75 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_27 = torch.ops.aten.addmm.default(arg98_1, view_142, permute_75);  arg98_1 = view_142 = permute_75 = None
        view_143 = torch.ops.aten.view.default(addmm_27, [4, 128, 1024]);  addmm_27 = None
        mul_29 = torch.ops.aten.mul.Tensor(view_143, 0.5)
        mul_30 = torch.ops.aten.mul.Tensor(view_143, 0.7071067811865476);  view_143 = None
        erf_3 = torch.ops.aten.erf.default(mul_30);  mul_30 = None
        add_50 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_29, add_50);  mul_29 = add_50 = None
        view_144 = torch.ops.aten.view.default(mul_31, [512, 1024]);  mul_31 = None
        permute_76 = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        addmm_28 = torch.ops.aten.addmm.default(arg100_1, view_144, permute_76);  arg100_1 = view_144 = permute_76 = None
        view_145 = torch.ops.aten.view.default(addmm_28, [4, 128, 256]);  addmm_28 = None
        add_51 = torch.ops.aten.add.Tensor(view_145, add_49);  view_145 = add_49 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_51, getitem_17);  add_51 = getitem_17 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_8);  sub_16 = rsqrt_8 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg101_1);  mul_32 = arg101_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_33, arg102_1);  mul_33 = arg102_1 = None
        view_146 = torch.ops.aten.view.default(add_53, [512, 256])
        permute_77 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        addmm_29 = torch.ops.aten.addmm.default(arg104_1, view_146, permute_77);  arg104_1 = view_146 = permute_77 = None
        view_147 = torch.ops.aten.view.default(addmm_29, [4, 128, 128]);  addmm_29 = None
        view_148 = torch.ops.aten.view.default(add_53, [512, 256])
        permute_78 = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        addmm_30 = torch.ops.aten.addmm.default(arg106_1, view_148, permute_78);  arg106_1 = view_148 = permute_78 = None
        view_149 = torch.ops.aten.view.default(addmm_30, [4, 128, 128]);  addmm_30 = None
        permute_79 = torch.ops.aten.permute.default(add_53, [0, 2, 1])
        convolution_8 = torch.ops.aten.convolution.default(permute_79, arg107_1, None, [1], [4], [1], False, [0], 256);  permute_79 = arg107_1 = None
        convolution_9 = torch.ops.aten.convolution.default(convolution_8, arg108_1, None, [1], [0], [1], False, [0], 1);  convolution_8 = arg108_1 = None
        add_54 = torch.ops.aten.add.Tensor(convolution_9, arg109_1);  convolution_9 = arg109_1 = None
        view_150 = torch.ops.aten.view.default(add_53, [512, 256])
        permute_81 = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        addmm_31 = torch.ops.aten.addmm.default(arg111_1, view_150, permute_81);  arg111_1 = view_150 = permute_81 = None
        view_151 = torch.ops.aten.view.default(addmm_31, [4, 128, 128]);  addmm_31 = None
        view_152 = torch.ops.aten.view.default(view_151, [4, 128, -1, 64])
        permute_82 = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        view_153 = torch.ops.aten.view.default(view_147, [4, 128, -1, 64]);  view_147 = None
        permute_83 = torch.ops.aten.permute.default(view_153, [0, 2, 1, 3]);  view_153 = None
        view_154 = torch.ops.aten.view.default(view_149, [4, 128, -1, 64]);  view_149 = None
        permute_84 = torch.ops.aten.permute.default(view_154, [0, 2, 1, 3]);  view_154 = None
        permute_85 = torch.ops.aten.permute.default(add_54, [0, 2, 1]);  add_54 = None
        mul_34 = torch.ops.aten.mul.Tensor(permute_85, view_151);  permute_85 = view_151 = None
        permute_86 = torch.ops.aten.permute.default(arg112_1, [1, 0]);  arg112_1 = None
        clone_28 = torch.ops.aten.clone.default(mul_34, memory_format = torch.contiguous_format);  mul_34 = None
        view_155 = torch.ops.aten.view.default(clone_28, [512, 128]);  clone_28 = None
        mm_4 = torch.ops.aten.mm.default(view_155, permute_86);  view_155 = permute_86 = None
        view_156 = torch.ops.aten.view.default(mm_4, [4, 128, 18]);  mm_4 = None
        add_55 = torch.ops.aten.add.Tensor(view_156, arg113_1);  view_156 = arg113_1 = None
        view_157 = torch.ops.aten.view.default(add_55, [-1, 9, 1]);  add_55 = None
        amax_8 = torch.ops.aten.amax.default(view_157, [1], True)
        sub_17 = torch.ops.aten.sub.Tensor(view_157, amax_8);  view_157 = amax_8 = None
        exp_8 = torch.ops.aten.exp.default(sub_17);  sub_17 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_8, [1], True)
        div_12 = torch.ops.aten.div.Tensor(exp_8, sum_9);  exp_8 = sum_9 = None
        view_158 = torch.ops.aten.view.default(add_53, [512, 256])
        permute_87 = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        addmm_32 = torch.ops.aten.addmm.default(arg115_1, view_158, permute_87);  arg115_1 = view_158 = permute_87 = None
        view_159 = torch.ops.aten.view.default(addmm_32, [4, 128, 128]);  addmm_32 = None
        permute_88 = torch.ops.aten.permute.default(view_159, [0, 2, 1]);  view_159 = None
        clone_29 = torch.ops.aten.clone.default(permute_88, memory_format = torch.contiguous_format);  permute_88 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(clone_29, -1);  clone_29 = None
        iota_20 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(iota_20, 0);  iota_20 = None
        iota_21 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(iota_21, -1);  iota_21 = None
        add_56 = torch.ops.aten.add.Tensor(unsqueeze_38, unsqueeze_39);  unsqueeze_38 = unsqueeze_39 = None
        iota_22 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(iota_22, 0);  iota_22 = None
        iota_23 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(iota_23, -1);  iota_23 = None
        add_57 = torch.ops.aten.add.Tensor(unsqueeze_40, unsqueeze_41);  unsqueeze_40 = unsqueeze_41 = None
        constant_pad_nd_4 = torch.ops.aten.constant_pad_nd.default(unsqueeze_37, [0, 0, 4, 4], 0.0);  unsqueeze_37 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(add_56, -1);  add_56 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        index_5 = torch.ops.aten.index.Tensor(constant_pad_nd_4, [None, None, unsqueeze_43, add_57]);  constant_pad_nd_4 = unsqueeze_43 = add_57 = None
        permute_89 = torch.ops.aten.permute.default(index_5, [0, 1, 2, 4, 3, 5]);  index_5 = None
        view_161 = torch.ops.aten.view.default(permute_89, [4, 1152, 128]);  permute_89 = None
        permute_90 = torch.ops.aten.permute.default(view_161, [0, 2, 1]);  view_161 = None
        view_162 = torch.ops.aten.view.default(permute_90, [4, 128, 128, 9]);  permute_90 = None
        clone_30 = torch.ops.aten.clone.default(view_162, memory_format = torch.contiguous_format);  view_162 = None
        view_163 = torch.ops.aten.view.default(clone_30, [1024, 64, 9]);  clone_30 = None
        expand_26 = torch.ops.aten.expand.default(view_163, [1024, 64, 9]);  view_163 = None
        expand_27 = torch.ops.aten.expand.default(div_12, [1024, 9, 1]);  div_12 = None
        bmm_12 = torch.ops.aten.bmm.default(expand_26, expand_27);  expand_26 = expand_27 = None
        view_167 = torch.ops.aten.view.default(bmm_12, [-1, 128]);  bmm_12 = None
        permute_91 = torch.ops.aten.permute.default(permute_83, [0, 1, 3, 2]);  permute_83 = None
        expand_28 = torch.ops.aten.expand.default(permute_82, [4, 2, 128, 64]);  permute_82 = None
        clone_31 = torch.ops.aten.clone.default(expand_28, memory_format = torch.contiguous_format);  expand_28 = None
        view_168 = torch.ops.aten.view.default(clone_31, [8, 128, 64]);  clone_31 = None
        expand_29 = torch.ops.aten.expand.default(permute_91, [4, 2, 64, 128]);  permute_91 = None
        clone_32 = torch.ops.aten.clone.default(expand_29, memory_format = torch.contiguous_format);  expand_29 = None
        view_169 = torch.ops.aten.view.default(clone_32, [8, 64, 128]);  clone_32 = None
        bmm_13 = torch.ops.aten.bmm.default(view_168, view_169);  view_168 = view_169 = None
        view_170 = torch.ops.aten.view.default(bmm_13, [4, 2, 128, 128]);  bmm_13 = None
        div_13 = torch.ops.aten.div.Tensor(view_170, 8.0);  view_170 = None
        add_58 = torch.ops.aten.add.Tensor(div_13, where);  div_13 = None
        amax_9 = torch.ops.aten.amax.default(add_58, [-1], True)
        sub_18 = torch.ops.aten.sub.Tensor(add_58, amax_9);  add_58 = amax_9 = None
        exp_9 = torch.ops.aten.exp.default(sub_18);  sub_18 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(exp_9, [-1], True)
        div_14 = torch.ops.aten.div.Tensor(exp_9, sum_10);  exp_9 = sum_10 = None
        expand_30 = torch.ops.aten.expand.default(div_14, [4, 2, 128, 128]);  div_14 = None
        view_171 = torch.ops.aten.view.default(expand_30, [8, 128, 128]);  expand_30 = None
        expand_31 = torch.ops.aten.expand.default(permute_84, [4, 2, 128, 64]);  permute_84 = None
        clone_33 = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_172 = torch.ops.aten.view.default(clone_33, [8, 128, 64]);  clone_33 = None
        bmm_14 = torch.ops.aten.bmm.default(view_171, view_172);  view_171 = view_172 = None
        view_173 = torch.ops.aten.view.default(bmm_14, [4, 2, 128, 64]);  bmm_14 = None
        permute_92 = torch.ops.aten.permute.default(view_173, [0, 2, 1, 3]);  view_173 = None
        clone_34 = torch.ops.aten.clone.default(permute_92, memory_format = torch.contiguous_format);  permute_92 = None
        view_174 = torch.ops.aten.view.default(view_167, [4, -1, 2, 64]);  view_167 = None
        cat_4 = torch.ops.aten.cat.default([clone_34, view_174], 2);  clone_34 = view_174 = None
        view_175 = torch.ops.aten.view.default(cat_4, [4, 128, 256]);  cat_4 = None
        view_176 = torch.ops.aten.view.default(view_175, [512, 256]);  view_175 = None
        permute_93 = torch.ops.aten.permute.default(arg116_1, [1, 0]);  arg116_1 = None
        addmm_33 = torch.ops.aten.addmm.default(arg117_1, view_176, permute_93);  arg117_1 = view_176 = permute_93 = None
        view_177 = torch.ops.aten.view.default(addmm_33, [4, 128, 256]);  addmm_33 = None
        add_59 = torch.ops.aten.add.Tensor(view_177, add_53);  view_177 = add_53 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_18, 1e-12);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_59, getitem_19);  add_59 = getitem_19 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_9);  sub_19 = rsqrt_9 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg118_1);  mul_35 = arg118_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_36, arg119_1);  mul_36 = arg119_1 = None
        view_178 = torch.ops.aten.view.default(add_61, [512, 256])
        permute_94 = torch.ops.aten.permute.default(arg120_1, [1, 0]);  arg120_1 = None
        addmm_34 = torch.ops.aten.addmm.default(arg121_1, view_178, permute_94);  arg121_1 = view_178 = permute_94 = None
        view_179 = torch.ops.aten.view.default(addmm_34, [4, 128, 1024]);  addmm_34 = None
        mul_37 = torch.ops.aten.mul.Tensor(view_179, 0.5)
        mul_38 = torch.ops.aten.mul.Tensor(view_179, 0.7071067811865476);  view_179 = None
        erf_4 = torch.ops.aten.erf.default(mul_38);  mul_38 = None
        add_62 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_37, add_62);  mul_37 = add_62 = None
        view_180 = torch.ops.aten.view.default(mul_39, [512, 1024]);  mul_39 = None
        permute_95 = torch.ops.aten.permute.default(arg122_1, [1, 0]);  arg122_1 = None
        addmm_35 = torch.ops.aten.addmm.default(arg123_1, view_180, permute_95);  arg123_1 = view_180 = permute_95 = None
        view_181 = torch.ops.aten.view.default(addmm_35, [4, 128, 256]);  addmm_35 = None
        add_63 = torch.ops.aten.add.Tensor(view_181, add_61);  view_181 = add_61 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_20, 1e-12);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_63, getitem_21);  add_63 = getitem_21 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_10);  sub_20 = rsqrt_10 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg124_1);  mul_40 = arg124_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_41, arg125_1);  mul_41 = arg125_1 = None
        view_182 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_96 = torch.ops.aten.permute.default(arg126_1, [1, 0]);  arg126_1 = None
        addmm_36 = torch.ops.aten.addmm.default(arg127_1, view_182, permute_96);  arg127_1 = view_182 = permute_96 = None
        view_183 = torch.ops.aten.view.default(addmm_36, [4, 128, 128]);  addmm_36 = None
        view_184 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_97 = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        addmm_37 = torch.ops.aten.addmm.default(arg129_1, view_184, permute_97);  arg129_1 = view_184 = permute_97 = None
        view_185 = torch.ops.aten.view.default(addmm_37, [4, 128, 128]);  addmm_37 = None
        permute_98 = torch.ops.aten.permute.default(add_65, [0, 2, 1])
        convolution_10 = torch.ops.aten.convolution.default(permute_98, arg130_1, None, [1], [4], [1], False, [0], 256);  permute_98 = arg130_1 = None
        convolution_11 = torch.ops.aten.convolution.default(convolution_10, arg131_1, None, [1], [0], [1], False, [0], 1);  convolution_10 = arg131_1 = None
        add_66 = torch.ops.aten.add.Tensor(convolution_11, arg132_1);  convolution_11 = arg132_1 = None
        view_186 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_100 = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        addmm_38 = torch.ops.aten.addmm.default(arg134_1, view_186, permute_100);  arg134_1 = view_186 = permute_100 = None
        view_187 = torch.ops.aten.view.default(addmm_38, [4, 128, 128]);  addmm_38 = None
        view_188 = torch.ops.aten.view.default(view_187, [4, 128, -1, 64])
        permute_101 = torch.ops.aten.permute.default(view_188, [0, 2, 1, 3]);  view_188 = None
        view_189 = torch.ops.aten.view.default(view_183, [4, 128, -1, 64]);  view_183 = None
        permute_102 = torch.ops.aten.permute.default(view_189, [0, 2, 1, 3]);  view_189 = None
        view_190 = torch.ops.aten.view.default(view_185, [4, 128, -1, 64]);  view_185 = None
        permute_103 = torch.ops.aten.permute.default(view_190, [0, 2, 1, 3]);  view_190 = None
        permute_104 = torch.ops.aten.permute.default(add_66, [0, 2, 1]);  add_66 = None
        mul_42 = torch.ops.aten.mul.Tensor(permute_104, view_187);  permute_104 = view_187 = None
        permute_105 = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        clone_35 = torch.ops.aten.clone.default(mul_42, memory_format = torch.contiguous_format);  mul_42 = None
        view_191 = torch.ops.aten.view.default(clone_35, [512, 128]);  clone_35 = None
        mm_5 = torch.ops.aten.mm.default(view_191, permute_105);  view_191 = permute_105 = None
        view_192 = torch.ops.aten.view.default(mm_5, [4, 128, 18]);  mm_5 = None
        add_67 = torch.ops.aten.add.Tensor(view_192, arg136_1);  view_192 = arg136_1 = None
        view_193 = torch.ops.aten.view.default(add_67, [-1, 9, 1]);  add_67 = None
        amax_10 = torch.ops.aten.amax.default(view_193, [1], True)
        sub_21 = torch.ops.aten.sub.Tensor(view_193, amax_10);  view_193 = amax_10 = None
        exp_10 = torch.ops.aten.exp.default(sub_21);  sub_21 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(exp_10, [1], True)
        div_15 = torch.ops.aten.div.Tensor(exp_10, sum_11);  exp_10 = sum_11 = None
        view_194 = torch.ops.aten.view.default(add_65, [512, 256])
        permute_106 = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        addmm_39 = torch.ops.aten.addmm.default(arg138_1, view_194, permute_106);  arg138_1 = view_194 = permute_106 = None
        view_195 = torch.ops.aten.view.default(addmm_39, [4, 128, 128]);  addmm_39 = None
        permute_107 = torch.ops.aten.permute.default(view_195, [0, 2, 1]);  view_195 = None
        clone_36 = torch.ops.aten.clone.default(permute_107, memory_format = torch.contiguous_format);  permute_107 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(clone_36, -1);  clone_36 = None
        iota_24 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(iota_24, 0);  iota_24 = None
        iota_25 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(iota_25, -1);  iota_25 = None
        add_68 = torch.ops.aten.add.Tensor(unsqueeze_45, unsqueeze_46);  unsqueeze_45 = unsqueeze_46 = None
        iota_26 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(iota_26, 0);  iota_26 = None
        iota_27 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(iota_27, -1);  iota_27 = None
        add_69 = torch.ops.aten.add.Tensor(unsqueeze_47, unsqueeze_48);  unsqueeze_47 = unsqueeze_48 = None
        constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(unsqueeze_44, [0, 0, 4, 4], 0.0);  unsqueeze_44 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(add_68, -1);  add_68 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(unsqueeze_49, -1);  unsqueeze_49 = None
        index_6 = torch.ops.aten.index.Tensor(constant_pad_nd_5, [None, None, unsqueeze_50, add_69]);  constant_pad_nd_5 = unsqueeze_50 = add_69 = None
        permute_108 = torch.ops.aten.permute.default(index_6, [0, 1, 2, 4, 3, 5]);  index_6 = None
        view_197 = torch.ops.aten.view.default(permute_108, [4, 1152, 128]);  permute_108 = None
        permute_109 = torch.ops.aten.permute.default(view_197, [0, 2, 1]);  view_197 = None
        view_198 = torch.ops.aten.view.default(permute_109, [4, 128, 128, 9]);  permute_109 = None
        clone_37 = torch.ops.aten.clone.default(view_198, memory_format = torch.contiguous_format);  view_198 = None
        view_199 = torch.ops.aten.view.default(clone_37, [1024, 64, 9]);  clone_37 = None
        expand_32 = torch.ops.aten.expand.default(view_199, [1024, 64, 9]);  view_199 = None
        expand_33 = torch.ops.aten.expand.default(div_15, [1024, 9, 1]);  div_15 = None
        bmm_15 = torch.ops.aten.bmm.default(expand_32, expand_33);  expand_32 = expand_33 = None
        view_203 = torch.ops.aten.view.default(bmm_15, [-1, 128]);  bmm_15 = None
        permute_110 = torch.ops.aten.permute.default(permute_102, [0, 1, 3, 2]);  permute_102 = None
        expand_34 = torch.ops.aten.expand.default(permute_101, [4, 2, 128, 64]);  permute_101 = None
        clone_38 = torch.ops.aten.clone.default(expand_34, memory_format = torch.contiguous_format);  expand_34 = None
        view_204 = torch.ops.aten.view.default(clone_38, [8, 128, 64]);  clone_38 = None
        expand_35 = torch.ops.aten.expand.default(permute_110, [4, 2, 64, 128]);  permute_110 = None
        clone_39 = torch.ops.aten.clone.default(expand_35, memory_format = torch.contiguous_format);  expand_35 = None
        view_205 = torch.ops.aten.view.default(clone_39, [8, 64, 128]);  clone_39 = None
        bmm_16 = torch.ops.aten.bmm.default(view_204, view_205);  view_204 = view_205 = None
        view_206 = torch.ops.aten.view.default(bmm_16, [4, 2, 128, 128]);  bmm_16 = None
        div_16 = torch.ops.aten.div.Tensor(view_206, 8.0);  view_206 = None
        add_70 = torch.ops.aten.add.Tensor(div_16, where);  div_16 = None
        amax_11 = torch.ops.aten.amax.default(add_70, [-1], True)
        sub_22 = torch.ops.aten.sub.Tensor(add_70, amax_11);  add_70 = amax_11 = None
        exp_11 = torch.ops.aten.exp.default(sub_22);  sub_22 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(exp_11, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_11, sum_12);  exp_11 = sum_12 = None
        expand_36 = torch.ops.aten.expand.default(div_17, [4, 2, 128, 128]);  div_17 = None
        view_207 = torch.ops.aten.view.default(expand_36, [8, 128, 128]);  expand_36 = None
        expand_37 = torch.ops.aten.expand.default(permute_103, [4, 2, 128, 64]);  permute_103 = None
        clone_40 = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_208 = torch.ops.aten.view.default(clone_40, [8, 128, 64]);  clone_40 = None
        bmm_17 = torch.ops.aten.bmm.default(view_207, view_208);  view_207 = view_208 = None
        view_209 = torch.ops.aten.view.default(bmm_17, [4, 2, 128, 64]);  bmm_17 = None
        permute_111 = torch.ops.aten.permute.default(view_209, [0, 2, 1, 3]);  view_209 = None
        clone_41 = torch.ops.aten.clone.default(permute_111, memory_format = torch.contiguous_format);  permute_111 = None
        view_210 = torch.ops.aten.view.default(view_203, [4, -1, 2, 64]);  view_203 = None
        cat_5 = torch.ops.aten.cat.default([clone_41, view_210], 2);  clone_41 = view_210 = None
        view_211 = torch.ops.aten.view.default(cat_5, [4, 128, 256]);  cat_5 = None
        view_212 = torch.ops.aten.view.default(view_211, [512, 256]);  view_211 = None
        permute_112 = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        addmm_40 = torch.ops.aten.addmm.default(arg140_1, view_212, permute_112);  arg140_1 = view_212 = permute_112 = None
        view_213 = torch.ops.aten.view.default(addmm_40, [4, 128, 256]);  addmm_40 = None
        add_71 = torch.ops.aten.add.Tensor(view_213, add_65);  view_213 = add_65 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_71, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_72 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_71, getitem_23);  add_71 = getitem_23 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_11);  sub_23 = rsqrt_11 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, arg141_1);  mul_43 = arg141_1 = None
        add_73 = torch.ops.aten.add.Tensor(mul_44, arg142_1);  mul_44 = arg142_1 = None
        view_214 = torch.ops.aten.view.default(add_73, [512, 256])
        permute_113 = torch.ops.aten.permute.default(arg143_1, [1, 0]);  arg143_1 = None
        addmm_41 = torch.ops.aten.addmm.default(arg144_1, view_214, permute_113);  arg144_1 = view_214 = permute_113 = None
        view_215 = torch.ops.aten.view.default(addmm_41, [4, 128, 1024]);  addmm_41 = None
        mul_45 = torch.ops.aten.mul.Tensor(view_215, 0.5)
        mul_46 = torch.ops.aten.mul.Tensor(view_215, 0.7071067811865476);  view_215 = None
        erf_5 = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_74 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_45, add_74);  mul_45 = add_74 = None
        view_216 = torch.ops.aten.view.default(mul_47, [512, 1024]);  mul_47 = None
        permute_114 = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_42 = torch.ops.aten.addmm.default(arg146_1, view_216, permute_114);  arg146_1 = view_216 = permute_114 = None
        view_217 = torch.ops.aten.view.default(addmm_42, [4, 128, 256]);  addmm_42 = None
        add_75 = torch.ops.aten.add.Tensor(view_217, add_73);  view_217 = add_73 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_75, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_76 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_75, getitem_25);  add_75 = getitem_25 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_12);  sub_24 = rsqrt_12 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg147_1);  mul_48 = arg147_1 = None
        add_77 = torch.ops.aten.add.Tensor(mul_49, arg148_1);  mul_49 = arg148_1 = None
        view_218 = torch.ops.aten.view.default(add_77, [512, 256])
        permute_115 = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        addmm_43 = torch.ops.aten.addmm.default(arg150_1, view_218, permute_115);  arg150_1 = view_218 = permute_115 = None
        view_219 = torch.ops.aten.view.default(addmm_43, [4, 128, 128]);  addmm_43 = None
        view_220 = torch.ops.aten.view.default(add_77, [512, 256])
        permute_116 = torch.ops.aten.permute.default(arg151_1, [1, 0]);  arg151_1 = None
        addmm_44 = torch.ops.aten.addmm.default(arg152_1, view_220, permute_116);  arg152_1 = view_220 = permute_116 = None
        view_221 = torch.ops.aten.view.default(addmm_44, [4, 128, 128]);  addmm_44 = None
        permute_117 = torch.ops.aten.permute.default(add_77, [0, 2, 1])
        convolution_12 = torch.ops.aten.convolution.default(permute_117, arg153_1, None, [1], [4], [1], False, [0], 256);  permute_117 = arg153_1 = None
        convolution_13 = torch.ops.aten.convolution.default(convolution_12, arg154_1, None, [1], [0], [1], False, [0], 1);  convolution_12 = arg154_1 = None
        add_78 = torch.ops.aten.add.Tensor(convolution_13, arg155_1);  convolution_13 = arg155_1 = None
        view_222 = torch.ops.aten.view.default(add_77, [512, 256])
        permute_119 = torch.ops.aten.permute.default(arg156_1, [1, 0]);  arg156_1 = None
        addmm_45 = torch.ops.aten.addmm.default(arg157_1, view_222, permute_119);  arg157_1 = view_222 = permute_119 = None
        view_223 = torch.ops.aten.view.default(addmm_45, [4, 128, 128]);  addmm_45 = None
        view_224 = torch.ops.aten.view.default(view_223, [4, 128, -1, 64])
        permute_120 = torch.ops.aten.permute.default(view_224, [0, 2, 1, 3]);  view_224 = None
        view_225 = torch.ops.aten.view.default(view_219, [4, 128, -1, 64]);  view_219 = None
        permute_121 = torch.ops.aten.permute.default(view_225, [0, 2, 1, 3]);  view_225 = None
        view_226 = torch.ops.aten.view.default(view_221, [4, 128, -1, 64]);  view_221 = None
        permute_122 = torch.ops.aten.permute.default(view_226, [0, 2, 1, 3]);  view_226 = None
        permute_123 = torch.ops.aten.permute.default(add_78, [0, 2, 1]);  add_78 = None
        mul_50 = torch.ops.aten.mul.Tensor(permute_123, view_223);  permute_123 = view_223 = None
        permute_124 = torch.ops.aten.permute.default(arg158_1, [1, 0]);  arg158_1 = None
        clone_42 = torch.ops.aten.clone.default(mul_50, memory_format = torch.contiguous_format);  mul_50 = None
        view_227 = torch.ops.aten.view.default(clone_42, [512, 128]);  clone_42 = None
        mm_6 = torch.ops.aten.mm.default(view_227, permute_124);  view_227 = permute_124 = None
        view_228 = torch.ops.aten.view.default(mm_6, [4, 128, 18]);  mm_6 = None
        add_79 = torch.ops.aten.add.Tensor(view_228, arg159_1);  view_228 = arg159_1 = None
        view_229 = torch.ops.aten.view.default(add_79, [-1, 9, 1]);  add_79 = None
        amax_12 = torch.ops.aten.amax.default(view_229, [1], True)
        sub_25 = torch.ops.aten.sub.Tensor(view_229, amax_12);  view_229 = amax_12 = None
        exp_12 = torch.ops.aten.exp.default(sub_25);  sub_25 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(exp_12, [1], True)
        div_18 = torch.ops.aten.div.Tensor(exp_12, sum_13);  exp_12 = sum_13 = None
        view_230 = torch.ops.aten.view.default(add_77, [512, 256])
        permute_125 = torch.ops.aten.permute.default(arg160_1, [1, 0]);  arg160_1 = None
        addmm_46 = torch.ops.aten.addmm.default(arg161_1, view_230, permute_125);  arg161_1 = view_230 = permute_125 = None
        view_231 = torch.ops.aten.view.default(addmm_46, [4, 128, 128]);  addmm_46 = None
        permute_126 = torch.ops.aten.permute.default(view_231, [0, 2, 1]);  view_231 = None
        clone_43 = torch.ops.aten.clone.default(permute_126, memory_format = torch.contiguous_format);  permute_126 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(clone_43, -1);  clone_43 = None
        iota_28 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(iota_28, 0);  iota_28 = None
        iota_29 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(iota_29, -1);  iota_29 = None
        add_80 = torch.ops.aten.add.Tensor(unsqueeze_52, unsqueeze_53);  unsqueeze_52 = unsqueeze_53 = None
        iota_30 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(iota_30, 0);  iota_30 = None
        iota_31 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(iota_31, -1);  iota_31 = None
        add_81 = torch.ops.aten.add.Tensor(unsqueeze_54, unsqueeze_55);  unsqueeze_54 = unsqueeze_55 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(unsqueeze_51, [0, 0, 4, 4], 0.0);  unsqueeze_51 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(add_80, -1);  add_80 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        index_7 = torch.ops.aten.index.Tensor(constant_pad_nd_6, [None, None, unsqueeze_57, add_81]);  constant_pad_nd_6 = unsqueeze_57 = add_81 = None
        permute_127 = torch.ops.aten.permute.default(index_7, [0, 1, 2, 4, 3, 5]);  index_7 = None
        view_233 = torch.ops.aten.view.default(permute_127, [4, 1152, 128]);  permute_127 = None
        permute_128 = torch.ops.aten.permute.default(view_233, [0, 2, 1]);  view_233 = None
        view_234 = torch.ops.aten.view.default(permute_128, [4, 128, 128, 9]);  permute_128 = None
        clone_44 = torch.ops.aten.clone.default(view_234, memory_format = torch.contiguous_format);  view_234 = None
        view_235 = torch.ops.aten.view.default(clone_44, [1024, 64, 9]);  clone_44 = None
        expand_38 = torch.ops.aten.expand.default(view_235, [1024, 64, 9]);  view_235 = None
        expand_39 = torch.ops.aten.expand.default(div_18, [1024, 9, 1]);  div_18 = None
        bmm_18 = torch.ops.aten.bmm.default(expand_38, expand_39);  expand_38 = expand_39 = None
        view_239 = torch.ops.aten.view.default(bmm_18, [-1, 128]);  bmm_18 = None
        permute_129 = torch.ops.aten.permute.default(permute_121, [0, 1, 3, 2]);  permute_121 = None
        expand_40 = torch.ops.aten.expand.default(permute_120, [4, 2, 128, 64]);  permute_120 = None
        clone_45 = torch.ops.aten.clone.default(expand_40, memory_format = torch.contiguous_format);  expand_40 = None
        view_240 = torch.ops.aten.view.default(clone_45, [8, 128, 64]);  clone_45 = None
        expand_41 = torch.ops.aten.expand.default(permute_129, [4, 2, 64, 128]);  permute_129 = None
        clone_46 = torch.ops.aten.clone.default(expand_41, memory_format = torch.contiguous_format);  expand_41 = None
        view_241 = torch.ops.aten.view.default(clone_46, [8, 64, 128]);  clone_46 = None
        bmm_19 = torch.ops.aten.bmm.default(view_240, view_241);  view_240 = view_241 = None
        view_242 = torch.ops.aten.view.default(bmm_19, [4, 2, 128, 128]);  bmm_19 = None
        div_19 = torch.ops.aten.div.Tensor(view_242, 8.0);  view_242 = None
        add_82 = torch.ops.aten.add.Tensor(div_19, where);  div_19 = None
        amax_13 = torch.ops.aten.amax.default(add_82, [-1], True)
        sub_26 = torch.ops.aten.sub.Tensor(add_82, amax_13);  add_82 = amax_13 = None
        exp_13 = torch.ops.aten.exp.default(sub_26);  sub_26 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(exp_13, [-1], True)
        div_20 = torch.ops.aten.div.Tensor(exp_13, sum_14);  exp_13 = sum_14 = None
        expand_42 = torch.ops.aten.expand.default(div_20, [4, 2, 128, 128]);  div_20 = None
        view_243 = torch.ops.aten.view.default(expand_42, [8, 128, 128]);  expand_42 = None
        expand_43 = torch.ops.aten.expand.default(permute_122, [4, 2, 128, 64]);  permute_122 = None
        clone_47 = torch.ops.aten.clone.default(expand_43, memory_format = torch.contiguous_format);  expand_43 = None
        view_244 = torch.ops.aten.view.default(clone_47, [8, 128, 64]);  clone_47 = None
        bmm_20 = torch.ops.aten.bmm.default(view_243, view_244);  view_243 = view_244 = None
        view_245 = torch.ops.aten.view.default(bmm_20, [4, 2, 128, 64]);  bmm_20 = None
        permute_130 = torch.ops.aten.permute.default(view_245, [0, 2, 1, 3]);  view_245 = None
        clone_48 = torch.ops.aten.clone.default(permute_130, memory_format = torch.contiguous_format);  permute_130 = None
        view_246 = torch.ops.aten.view.default(view_239, [4, -1, 2, 64]);  view_239 = None
        cat_6 = torch.ops.aten.cat.default([clone_48, view_246], 2);  clone_48 = view_246 = None
        view_247 = torch.ops.aten.view.default(cat_6, [4, 128, 256]);  cat_6 = None
        view_248 = torch.ops.aten.view.default(view_247, [512, 256]);  view_247 = None
        permute_131 = torch.ops.aten.permute.default(arg162_1, [1, 0]);  arg162_1 = None
        addmm_47 = torch.ops.aten.addmm.default(arg163_1, view_248, permute_131);  arg163_1 = view_248 = permute_131 = None
        view_249 = torch.ops.aten.view.default(addmm_47, [4, 128, 256]);  addmm_47 = None
        add_83 = torch.ops.aten.add.Tensor(view_249, add_77);  view_249 = add_77 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_26, 1e-12);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_83, getitem_27);  add_83 = getitem_27 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_13);  sub_27 = rsqrt_13 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg164_1);  mul_51 = arg164_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_52, arg165_1);  mul_52 = arg165_1 = None
        view_250 = torch.ops.aten.view.default(add_85, [512, 256])
        permute_132 = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        addmm_48 = torch.ops.aten.addmm.default(arg167_1, view_250, permute_132);  arg167_1 = view_250 = permute_132 = None
        view_251 = torch.ops.aten.view.default(addmm_48, [4, 128, 1024]);  addmm_48 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_251, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_251, 0.7071067811865476);  view_251 = None
        erf_6 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_86 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_86);  mul_53 = add_86 = None
        view_252 = torch.ops.aten.view.default(mul_55, [512, 1024]);  mul_55 = None
        permute_133 = torch.ops.aten.permute.default(arg168_1, [1, 0]);  arg168_1 = None
        addmm_49 = torch.ops.aten.addmm.default(arg169_1, view_252, permute_133);  arg169_1 = view_252 = permute_133 = None
        view_253 = torch.ops.aten.view.default(addmm_49, [4, 128, 256]);  addmm_49 = None
        add_87 = torch.ops.aten.add.Tensor(view_253, add_85);  view_253 = add_85 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_88 = torch.ops.aten.add.Tensor(getitem_28, 1e-12);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_87, getitem_29);  add_87 = getitem_29 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_14);  sub_28 = rsqrt_14 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg170_1);  mul_56 = arg170_1 = None
        add_89 = torch.ops.aten.add.Tensor(mul_57, arg171_1);  mul_57 = arg171_1 = None
        view_254 = torch.ops.aten.view.default(add_89, [512, 256])
        permute_134 = torch.ops.aten.permute.default(arg172_1, [1, 0]);  arg172_1 = None
        addmm_50 = torch.ops.aten.addmm.default(arg173_1, view_254, permute_134);  arg173_1 = view_254 = permute_134 = None
        view_255 = torch.ops.aten.view.default(addmm_50, [4, 128, 128]);  addmm_50 = None
        view_256 = torch.ops.aten.view.default(add_89, [512, 256])
        permute_135 = torch.ops.aten.permute.default(arg174_1, [1, 0]);  arg174_1 = None
        addmm_51 = torch.ops.aten.addmm.default(arg175_1, view_256, permute_135);  arg175_1 = view_256 = permute_135 = None
        view_257 = torch.ops.aten.view.default(addmm_51, [4, 128, 128]);  addmm_51 = None
        permute_136 = torch.ops.aten.permute.default(add_89, [0, 2, 1])
        convolution_14 = torch.ops.aten.convolution.default(permute_136, arg176_1, None, [1], [4], [1], False, [0], 256);  permute_136 = arg176_1 = None
        convolution_15 = torch.ops.aten.convolution.default(convolution_14, arg177_1, None, [1], [0], [1], False, [0], 1);  convolution_14 = arg177_1 = None
        add_90 = torch.ops.aten.add.Tensor(convolution_15, arg178_1);  convolution_15 = arg178_1 = None
        view_258 = torch.ops.aten.view.default(add_89, [512, 256])
        permute_138 = torch.ops.aten.permute.default(arg179_1, [1, 0]);  arg179_1 = None
        addmm_52 = torch.ops.aten.addmm.default(arg180_1, view_258, permute_138);  arg180_1 = view_258 = permute_138 = None
        view_259 = torch.ops.aten.view.default(addmm_52, [4, 128, 128]);  addmm_52 = None
        view_260 = torch.ops.aten.view.default(view_259, [4, 128, -1, 64])
        permute_139 = torch.ops.aten.permute.default(view_260, [0, 2, 1, 3]);  view_260 = None
        view_261 = torch.ops.aten.view.default(view_255, [4, 128, -1, 64]);  view_255 = None
        permute_140 = torch.ops.aten.permute.default(view_261, [0, 2, 1, 3]);  view_261 = None
        view_262 = torch.ops.aten.view.default(view_257, [4, 128, -1, 64]);  view_257 = None
        permute_141 = torch.ops.aten.permute.default(view_262, [0, 2, 1, 3]);  view_262 = None
        permute_142 = torch.ops.aten.permute.default(add_90, [0, 2, 1]);  add_90 = None
        mul_58 = torch.ops.aten.mul.Tensor(permute_142, view_259);  permute_142 = view_259 = None
        permute_143 = torch.ops.aten.permute.default(arg181_1, [1, 0]);  arg181_1 = None
        clone_49 = torch.ops.aten.clone.default(mul_58, memory_format = torch.contiguous_format);  mul_58 = None
        view_263 = torch.ops.aten.view.default(clone_49, [512, 128]);  clone_49 = None
        mm_7 = torch.ops.aten.mm.default(view_263, permute_143);  view_263 = permute_143 = None
        view_264 = torch.ops.aten.view.default(mm_7, [4, 128, 18]);  mm_7 = None
        add_91 = torch.ops.aten.add.Tensor(view_264, arg182_1);  view_264 = arg182_1 = None
        view_265 = torch.ops.aten.view.default(add_91, [-1, 9, 1]);  add_91 = None
        amax_14 = torch.ops.aten.amax.default(view_265, [1], True)
        sub_29 = torch.ops.aten.sub.Tensor(view_265, amax_14);  view_265 = amax_14 = None
        exp_14 = torch.ops.aten.exp.default(sub_29);  sub_29 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(exp_14, [1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_14, sum_15);  exp_14 = sum_15 = None
        view_266 = torch.ops.aten.view.default(add_89, [512, 256])
        permute_144 = torch.ops.aten.permute.default(arg183_1, [1, 0]);  arg183_1 = None
        addmm_53 = torch.ops.aten.addmm.default(arg184_1, view_266, permute_144);  arg184_1 = view_266 = permute_144 = None
        view_267 = torch.ops.aten.view.default(addmm_53, [4, 128, 128]);  addmm_53 = None
        permute_145 = torch.ops.aten.permute.default(view_267, [0, 2, 1]);  view_267 = None
        clone_50 = torch.ops.aten.clone.default(permute_145, memory_format = torch.contiguous_format);  permute_145 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(clone_50, -1);  clone_50 = None
        iota_32 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(iota_32, 0);  iota_32 = None
        iota_33 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(iota_33, -1);  iota_33 = None
        add_92 = torch.ops.aten.add.Tensor(unsqueeze_59, unsqueeze_60);  unsqueeze_59 = unsqueeze_60 = None
        iota_34 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(iota_34, 0);  iota_34 = None
        iota_35 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(iota_35, -1);  iota_35 = None
        add_93 = torch.ops.aten.add.Tensor(unsqueeze_61, unsqueeze_62);  unsqueeze_61 = unsqueeze_62 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(unsqueeze_58, [0, 0, 4, 4], 0.0);  unsqueeze_58 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(add_92, -1);  add_92 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(unsqueeze_63, -1);  unsqueeze_63 = None
        index_8 = torch.ops.aten.index.Tensor(constant_pad_nd_7, [None, None, unsqueeze_64, add_93]);  constant_pad_nd_7 = unsqueeze_64 = add_93 = None
        permute_146 = torch.ops.aten.permute.default(index_8, [0, 1, 2, 4, 3, 5]);  index_8 = None
        view_269 = torch.ops.aten.view.default(permute_146, [4, 1152, 128]);  permute_146 = None
        permute_147 = torch.ops.aten.permute.default(view_269, [0, 2, 1]);  view_269 = None
        view_270 = torch.ops.aten.view.default(permute_147, [4, 128, 128, 9]);  permute_147 = None
        clone_51 = torch.ops.aten.clone.default(view_270, memory_format = torch.contiguous_format);  view_270 = None
        view_271 = torch.ops.aten.view.default(clone_51, [1024, 64, 9]);  clone_51 = None
        expand_44 = torch.ops.aten.expand.default(view_271, [1024, 64, 9]);  view_271 = None
        expand_45 = torch.ops.aten.expand.default(div_21, [1024, 9, 1]);  div_21 = None
        bmm_21 = torch.ops.aten.bmm.default(expand_44, expand_45);  expand_44 = expand_45 = None
        view_275 = torch.ops.aten.view.default(bmm_21, [-1, 128]);  bmm_21 = None
        permute_148 = torch.ops.aten.permute.default(permute_140, [0, 1, 3, 2]);  permute_140 = None
        expand_46 = torch.ops.aten.expand.default(permute_139, [4, 2, 128, 64]);  permute_139 = None
        clone_52 = torch.ops.aten.clone.default(expand_46, memory_format = torch.contiguous_format);  expand_46 = None
        view_276 = torch.ops.aten.view.default(clone_52, [8, 128, 64]);  clone_52 = None
        expand_47 = torch.ops.aten.expand.default(permute_148, [4, 2, 64, 128]);  permute_148 = None
        clone_53 = torch.ops.aten.clone.default(expand_47, memory_format = torch.contiguous_format);  expand_47 = None
        view_277 = torch.ops.aten.view.default(clone_53, [8, 64, 128]);  clone_53 = None
        bmm_22 = torch.ops.aten.bmm.default(view_276, view_277);  view_276 = view_277 = None
        view_278 = torch.ops.aten.view.default(bmm_22, [4, 2, 128, 128]);  bmm_22 = None
        div_22 = torch.ops.aten.div.Tensor(view_278, 8.0);  view_278 = None
        add_94 = torch.ops.aten.add.Tensor(div_22, where);  div_22 = None
        amax_15 = torch.ops.aten.amax.default(add_94, [-1], True)
        sub_30 = torch.ops.aten.sub.Tensor(add_94, amax_15);  add_94 = amax_15 = None
        exp_15 = torch.ops.aten.exp.default(sub_30);  sub_30 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(exp_15, [-1], True)
        div_23 = torch.ops.aten.div.Tensor(exp_15, sum_16);  exp_15 = sum_16 = None
        expand_48 = torch.ops.aten.expand.default(div_23, [4, 2, 128, 128]);  div_23 = None
        view_279 = torch.ops.aten.view.default(expand_48, [8, 128, 128]);  expand_48 = None
        expand_49 = torch.ops.aten.expand.default(permute_141, [4, 2, 128, 64]);  permute_141 = None
        clone_54 = torch.ops.aten.clone.default(expand_49, memory_format = torch.contiguous_format);  expand_49 = None
        view_280 = torch.ops.aten.view.default(clone_54, [8, 128, 64]);  clone_54 = None
        bmm_23 = torch.ops.aten.bmm.default(view_279, view_280);  view_279 = view_280 = None
        view_281 = torch.ops.aten.view.default(bmm_23, [4, 2, 128, 64]);  bmm_23 = None
        permute_149 = torch.ops.aten.permute.default(view_281, [0, 2, 1, 3]);  view_281 = None
        clone_55 = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None
        view_282 = torch.ops.aten.view.default(view_275, [4, -1, 2, 64]);  view_275 = None
        cat_7 = torch.ops.aten.cat.default([clone_55, view_282], 2);  clone_55 = view_282 = None
        view_283 = torch.ops.aten.view.default(cat_7, [4, 128, 256]);  cat_7 = None
        view_284 = torch.ops.aten.view.default(view_283, [512, 256]);  view_283 = None
        permute_150 = torch.ops.aten.permute.default(arg185_1, [1, 0]);  arg185_1 = None
        addmm_54 = torch.ops.aten.addmm.default(arg186_1, view_284, permute_150);  arg186_1 = view_284 = permute_150 = None
        view_285 = torch.ops.aten.view.default(addmm_54, [4, 128, 256]);  addmm_54 = None
        add_95 = torch.ops.aten.add.Tensor(view_285, add_89);  view_285 = add_89 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_95, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_31 = torch.ops.aten.sub.Tensor(add_95, getitem_31);  add_95 = getitem_31 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_15);  sub_31 = rsqrt_15 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, arg187_1);  mul_59 = arg187_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_60, arg188_1);  mul_60 = arg188_1 = None
        view_286 = torch.ops.aten.view.default(add_97, [512, 256])
        permute_151 = torch.ops.aten.permute.default(arg189_1, [1, 0]);  arg189_1 = None
        addmm_55 = torch.ops.aten.addmm.default(arg190_1, view_286, permute_151);  arg190_1 = view_286 = permute_151 = None
        view_287 = torch.ops.aten.view.default(addmm_55, [4, 128, 1024]);  addmm_55 = None
        mul_61 = torch.ops.aten.mul.Tensor(view_287, 0.5)
        mul_62 = torch.ops.aten.mul.Tensor(view_287, 0.7071067811865476);  view_287 = None
        erf_7 = torch.ops.aten.erf.default(mul_62);  mul_62 = None
        add_98 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_61, add_98);  mul_61 = add_98 = None
        view_288 = torch.ops.aten.view.default(mul_63, [512, 1024]);  mul_63 = None
        permute_152 = torch.ops.aten.permute.default(arg191_1, [1, 0]);  arg191_1 = None
        addmm_56 = torch.ops.aten.addmm.default(arg192_1, view_288, permute_152);  arg192_1 = view_288 = permute_152 = None
        view_289 = torch.ops.aten.view.default(addmm_56, [4, 128, 256]);  addmm_56 = None
        add_99 = torch.ops.aten.add.Tensor(view_289, add_97);  view_289 = add_97 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_99, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_32 = torch.ops.aten.sub.Tensor(add_99, getitem_33);  add_99 = getitem_33 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_16);  sub_32 = rsqrt_16 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg193_1);  mul_64 = arg193_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_65, arg194_1);  mul_65 = arg194_1 = None
        view_290 = torch.ops.aten.view.default(add_101, [512, 256])
        permute_153 = torch.ops.aten.permute.default(arg195_1, [1, 0]);  arg195_1 = None
        addmm_57 = torch.ops.aten.addmm.default(arg196_1, view_290, permute_153);  arg196_1 = view_290 = permute_153 = None
        view_291 = torch.ops.aten.view.default(addmm_57, [4, 128, 128]);  addmm_57 = None
        view_292 = torch.ops.aten.view.default(add_101, [512, 256])
        permute_154 = torch.ops.aten.permute.default(arg197_1, [1, 0]);  arg197_1 = None
        addmm_58 = torch.ops.aten.addmm.default(arg198_1, view_292, permute_154);  arg198_1 = view_292 = permute_154 = None
        view_293 = torch.ops.aten.view.default(addmm_58, [4, 128, 128]);  addmm_58 = None
        permute_155 = torch.ops.aten.permute.default(add_101, [0, 2, 1])
        convolution_16 = torch.ops.aten.convolution.default(permute_155, arg199_1, None, [1], [4], [1], False, [0], 256);  permute_155 = arg199_1 = None
        convolution_17 = torch.ops.aten.convolution.default(convolution_16, arg200_1, None, [1], [0], [1], False, [0], 1);  convolution_16 = arg200_1 = None
        add_102 = torch.ops.aten.add.Tensor(convolution_17, arg201_1);  convolution_17 = arg201_1 = None
        view_294 = torch.ops.aten.view.default(add_101, [512, 256])
        permute_157 = torch.ops.aten.permute.default(arg202_1, [1, 0]);  arg202_1 = None
        addmm_59 = torch.ops.aten.addmm.default(arg203_1, view_294, permute_157);  arg203_1 = view_294 = permute_157 = None
        view_295 = torch.ops.aten.view.default(addmm_59, [4, 128, 128]);  addmm_59 = None
        view_296 = torch.ops.aten.view.default(view_295, [4, 128, -1, 64])
        permute_158 = torch.ops.aten.permute.default(view_296, [0, 2, 1, 3]);  view_296 = None
        view_297 = torch.ops.aten.view.default(view_291, [4, 128, -1, 64]);  view_291 = None
        permute_159 = torch.ops.aten.permute.default(view_297, [0, 2, 1, 3]);  view_297 = None
        view_298 = torch.ops.aten.view.default(view_293, [4, 128, -1, 64]);  view_293 = None
        permute_160 = torch.ops.aten.permute.default(view_298, [0, 2, 1, 3]);  view_298 = None
        permute_161 = torch.ops.aten.permute.default(add_102, [0, 2, 1]);  add_102 = None
        mul_66 = torch.ops.aten.mul.Tensor(permute_161, view_295);  permute_161 = view_295 = None
        permute_162 = torch.ops.aten.permute.default(arg204_1, [1, 0]);  arg204_1 = None
        clone_56 = torch.ops.aten.clone.default(mul_66, memory_format = torch.contiguous_format);  mul_66 = None
        view_299 = torch.ops.aten.view.default(clone_56, [512, 128]);  clone_56 = None
        mm_8 = torch.ops.aten.mm.default(view_299, permute_162);  view_299 = permute_162 = None
        view_300 = torch.ops.aten.view.default(mm_8, [4, 128, 18]);  mm_8 = None
        add_103 = torch.ops.aten.add.Tensor(view_300, arg205_1);  view_300 = arg205_1 = None
        view_301 = torch.ops.aten.view.default(add_103, [-1, 9, 1]);  add_103 = None
        amax_16 = torch.ops.aten.amax.default(view_301, [1], True)
        sub_33 = torch.ops.aten.sub.Tensor(view_301, amax_16);  view_301 = amax_16 = None
        exp_16 = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(exp_16, [1], True)
        div_24 = torch.ops.aten.div.Tensor(exp_16, sum_17);  exp_16 = sum_17 = None
        view_302 = torch.ops.aten.view.default(add_101, [512, 256])
        permute_163 = torch.ops.aten.permute.default(arg206_1, [1, 0]);  arg206_1 = None
        addmm_60 = torch.ops.aten.addmm.default(arg207_1, view_302, permute_163);  arg207_1 = view_302 = permute_163 = None
        view_303 = torch.ops.aten.view.default(addmm_60, [4, 128, 128]);  addmm_60 = None
        permute_164 = torch.ops.aten.permute.default(view_303, [0, 2, 1]);  view_303 = None
        clone_57 = torch.ops.aten.clone.default(permute_164, memory_format = torch.contiguous_format);  permute_164 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(clone_57, -1);  clone_57 = None
        iota_36 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(iota_36, 0);  iota_36 = None
        iota_37 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(iota_37, -1);  iota_37 = None
        add_104 = torch.ops.aten.add.Tensor(unsqueeze_66, unsqueeze_67);  unsqueeze_66 = unsqueeze_67 = None
        iota_38 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(iota_38, 0);  iota_38 = None
        iota_39 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(iota_39, -1);  iota_39 = None
        add_105 = torch.ops.aten.add.Tensor(unsqueeze_68, unsqueeze_69);  unsqueeze_68 = unsqueeze_69 = None
        constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(unsqueeze_65, [0, 0, 4, 4], 0.0);  unsqueeze_65 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(add_104, -1);  add_104 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        index_9 = torch.ops.aten.index.Tensor(constant_pad_nd_8, [None, None, unsqueeze_71, add_105]);  constant_pad_nd_8 = unsqueeze_71 = add_105 = None
        permute_165 = torch.ops.aten.permute.default(index_9, [0, 1, 2, 4, 3, 5]);  index_9 = None
        view_305 = torch.ops.aten.view.default(permute_165, [4, 1152, 128]);  permute_165 = None
        permute_166 = torch.ops.aten.permute.default(view_305, [0, 2, 1]);  view_305 = None
        view_306 = torch.ops.aten.view.default(permute_166, [4, 128, 128, 9]);  permute_166 = None
        clone_58 = torch.ops.aten.clone.default(view_306, memory_format = torch.contiguous_format);  view_306 = None
        view_307 = torch.ops.aten.view.default(clone_58, [1024, 64, 9]);  clone_58 = None
        expand_50 = torch.ops.aten.expand.default(view_307, [1024, 64, 9]);  view_307 = None
        expand_51 = torch.ops.aten.expand.default(div_24, [1024, 9, 1]);  div_24 = None
        bmm_24 = torch.ops.aten.bmm.default(expand_50, expand_51);  expand_50 = expand_51 = None
        view_311 = torch.ops.aten.view.default(bmm_24, [-1, 128]);  bmm_24 = None
        permute_167 = torch.ops.aten.permute.default(permute_159, [0, 1, 3, 2]);  permute_159 = None
        expand_52 = torch.ops.aten.expand.default(permute_158, [4, 2, 128, 64]);  permute_158 = None
        clone_59 = torch.ops.aten.clone.default(expand_52, memory_format = torch.contiguous_format);  expand_52 = None
        view_312 = torch.ops.aten.view.default(clone_59, [8, 128, 64]);  clone_59 = None
        expand_53 = torch.ops.aten.expand.default(permute_167, [4, 2, 64, 128]);  permute_167 = None
        clone_60 = torch.ops.aten.clone.default(expand_53, memory_format = torch.contiguous_format);  expand_53 = None
        view_313 = torch.ops.aten.view.default(clone_60, [8, 64, 128]);  clone_60 = None
        bmm_25 = torch.ops.aten.bmm.default(view_312, view_313);  view_312 = view_313 = None
        view_314 = torch.ops.aten.view.default(bmm_25, [4, 2, 128, 128]);  bmm_25 = None
        div_25 = torch.ops.aten.div.Tensor(view_314, 8.0);  view_314 = None
        add_106 = torch.ops.aten.add.Tensor(div_25, where);  div_25 = None
        amax_17 = torch.ops.aten.amax.default(add_106, [-1], True)
        sub_34 = torch.ops.aten.sub.Tensor(add_106, amax_17);  add_106 = amax_17 = None
        exp_17 = torch.ops.aten.exp.default(sub_34);  sub_34 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(exp_17, [-1], True)
        div_26 = torch.ops.aten.div.Tensor(exp_17, sum_18);  exp_17 = sum_18 = None
        expand_54 = torch.ops.aten.expand.default(div_26, [4, 2, 128, 128]);  div_26 = None
        view_315 = torch.ops.aten.view.default(expand_54, [8, 128, 128]);  expand_54 = None
        expand_55 = torch.ops.aten.expand.default(permute_160, [4, 2, 128, 64]);  permute_160 = None
        clone_61 = torch.ops.aten.clone.default(expand_55, memory_format = torch.contiguous_format);  expand_55 = None
        view_316 = torch.ops.aten.view.default(clone_61, [8, 128, 64]);  clone_61 = None
        bmm_26 = torch.ops.aten.bmm.default(view_315, view_316);  view_315 = view_316 = None
        view_317 = torch.ops.aten.view.default(bmm_26, [4, 2, 128, 64]);  bmm_26 = None
        permute_168 = torch.ops.aten.permute.default(view_317, [0, 2, 1, 3]);  view_317 = None
        clone_62 = torch.ops.aten.clone.default(permute_168, memory_format = torch.contiguous_format);  permute_168 = None
        view_318 = torch.ops.aten.view.default(view_311, [4, -1, 2, 64]);  view_311 = None
        cat_8 = torch.ops.aten.cat.default([clone_62, view_318], 2);  clone_62 = view_318 = None
        view_319 = torch.ops.aten.view.default(cat_8, [4, 128, 256]);  cat_8 = None
        view_320 = torch.ops.aten.view.default(view_319, [512, 256]);  view_319 = None
        permute_169 = torch.ops.aten.permute.default(arg208_1, [1, 0]);  arg208_1 = None
        addmm_61 = torch.ops.aten.addmm.default(arg209_1, view_320, permute_169);  arg209_1 = view_320 = permute_169 = None
        view_321 = torch.ops.aten.view.default(addmm_61, [4, 128, 256]);  addmm_61 = None
        add_107 = torch.ops.aten.add.Tensor(view_321, add_101);  view_321 = add_101 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_107, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_108 = torch.ops.aten.add.Tensor(getitem_34, 1e-12);  getitem_34 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        sub_35 = torch.ops.aten.sub.Tensor(add_107, getitem_35);  add_107 = getitem_35 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_17);  sub_35 = rsqrt_17 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, arg210_1);  mul_67 = arg210_1 = None
        add_109 = torch.ops.aten.add.Tensor(mul_68, arg211_1);  mul_68 = arg211_1 = None
        view_322 = torch.ops.aten.view.default(add_109, [512, 256])
        permute_170 = torch.ops.aten.permute.default(arg212_1, [1, 0]);  arg212_1 = None
        addmm_62 = torch.ops.aten.addmm.default(arg213_1, view_322, permute_170);  arg213_1 = view_322 = permute_170 = None
        view_323 = torch.ops.aten.view.default(addmm_62, [4, 128, 1024]);  addmm_62 = None
        mul_69 = torch.ops.aten.mul.Tensor(view_323, 0.5)
        mul_70 = torch.ops.aten.mul.Tensor(view_323, 0.7071067811865476);  view_323 = None
        erf_8 = torch.ops.aten.erf.default(mul_70);  mul_70 = None
        add_110 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_69, add_110);  mul_69 = add_110 = None
        view_324 = torch.ops.aten.view.default(mul_71, [512, 1024]);  mul_71 = None
        permute_171 = torch.ops.aten.permute.default(arg214_1, [1, 0]);  arg214_1 = None
        addmm_63 = torch.ops.aten.addmm.default(arg215_1, view_324, permute_171);  arg215_1 = view_324 = permute_171 = None
        view_325 = torch.ops.aten.view.default(addmm_63, [4, 128, 256]);  addmm_63 = None
        add_111 = torch.ops.aten.add.Tensor(view_325, add_109);  view_325 = add_109 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_111, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_112 = torch.ops.aten.add.Tensor(getitem_36, 1e-12);  getitem_36 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        sub_36 = torch.ops.aten.sub.Tensor(add_111, getitem_37);  add_111 = getitem_37 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_18);  sub_36 = rsqrt_18 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg216_1);  mul_72 = arg216_1 = None
        add_113 = torch.ops.aten.add.Tensor(mul_73, arg217_1);  mul_73 = arg217_1 = None
        view_326 = torch.ops.aten.view.default(add_113, [512, 256])
        permute_172 = torch.ops.aten.permute.default(arg218_1, [1, 0]);  arg218_1 = None
        addmm_64 = torch.ops.aten.addmm.default(arg219_1, view_326, permute_172);  arg219_1 = view_326 = permute_172 = None
        view_327 = torch.ops.aten.view.default(addmm_64, [4, 128, 128]);  addmm_64 = None
        view_328 = torch.ops.aten.view.default(add_113, [512, 256])
        permute_173 = torch.ops.aten.permute.default(arg220_1, [1, 0]);  arg220_1 = None
        addmm_65 = torch.ops.aten.addmm.default(arg221_1, view_328, permute_173);  arg221_1 = view_328 = permute_173 = None
        view_329 = torch.ops.aten.view.default(addmm_65, [4, 128, 128]);  addmm_65 = None
        permute_174 = torch.ops.aten.permute.default(add_113, [0, 2, 1])
        convolution_18 = torch.ops.aten.convolution.default(permute_174, arg222_1, None, [1], [4], [1], False, [0], 256);  permute_174 = arg222_1 = None
        convolution_19 = torch.ops.aten.convolution.default(convolution_18, arg223_1, None, [1], [0], [1], False, [0], 1);  convolution_18 = arg223_1 = None
        add_114 = torch.ops.aten.add.Tensor(convolution_19, arg224_1);  convolution_19 = arg224_1 = None
        view_330 = torch.ops.aten.view.default(add_113, [512, 256])
        permute_176 = torch.ops.aten.permute.default(arg225_1, [1, 0]);  arg225_1 = None
        addmm_66 = torch.ops.aten.addmm.default(arg226_1, view_330, permute_176);  arg226_1 = view_330 = permute_176 = None
        view_331 = torch.ops.aten.view.default(addmm_66, [4, 128, 128]);  addmm_66 = None
        view_332 = torch.ops.aten.view.default(view_331, [4, 128, -1, 64])
        permute_177 = torch.ops.aten.permute.default(view_332, [0, 2, 1, 3]);  view_332 = None
        view_333 = torch.ops.aten.view.default(view_327, [4, 128, -1, 64]);  view_327 = None
        permute_178 = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None
        view_334 = torch.ops.aten.view.default(view_329, [4, 128, -1, 64]);  view_329 = None
        permute_179 = torch.ops.aten.permute.default(view_334, [0, 2, 1, 3]);  view_334 = None
        permute_180 = torch.ops.aten.permute.default(add_114, [0, 2, 1]);  add_114 = None
        mul_74 = torch.ops.aten.mul.Tensor(permute_180, view_331);  permute_180 = view_331 = None
        permute_181 = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        clone_63 = torch.ops.aten.clone.default(mul_74, memory_format = torch.contiguous_format);  mul_74 = None
        view_335 = torch.ops.aten.view.default(clone_63, [512, 128]);  clone_63 = None
        mm_9 = torch.ops.aten.mm.default(view_335, permute_181);  view_335 = permute_181 = None
        view_336 = torch.ops.aten.view.default(mm_9, [4, 128, 18]);  mm_9 = None
        add_115 = torch.ops.aten.add.Tensor(view_336, arg228_1);  view_336 = arg228_1 = None
        view_337 = torch.ops.aten.view.default(add_115, [-1, 9, 1]);  add_115 = None
        amax_18 = torch.ops.aten.amax.default(view_337, [1], True)
        sub_37 = torch.ops.aten.sub.Tensor(view_337, amax_18);  view_337 = amax_18 = None
        exp_18 = torch.ops.aten.exp.default(sub_37);  sub_37 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(exp_18, [1], True)
        div_27 = torch.ops.aten.div.Tensor(exp_18, sum_19);  exp_18 = sum_19 = None
        view_338 = torch.ops.aten.view.default(add_113, [512, 256])
        permute_182 = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        addmm_67 = torch.ops.aten.addmm.default(arg230_1, view_338, permute_182);  arg230_1 = view_338 = permute_182 = None
        view_339 = torch.ops.aten.view.default(addmm_67, [4, 128, 128]);  addmm_67 = None
        permute_183 = torch.ops.aten.permute.default(view_339, [0, 2, 1]);  view_339 = None
        clone_64 = torch.ops.aten.clone.default(permute_183, memory_format = torch.contiguous_format);  permute_183 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(clone_64, -1);  clone_64 = None
        iota_40 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(iota_40, 0);  iota_40 = None
        iota_41 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(iota_41, -1);  iota_41 = None
        add_116 = torch.ops.aten.add.Tensor(unsqueeze_73, unsqueeze_74);  unsqueeze_73 = unsqueeze_74 = None
        iota_42 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(iota_42, 0);  iota_42 = None
        iota_43 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(iota_43, -1);  iota_43 = None
        add_117 = torch.ops.aten.add.Tensor(unsqueeze_75, unsqueeze_76);  unsqueeze_75 = unsqueeze_76 = None
        constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(unsqueeze_72, [0, 0, 4, 4], 0.0);  unsqueeze_72 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(add_116, -1);  add_116 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(unsqueeze_77, -1);  unsqueeze_77 = None
        index_10 = torch.ops.aten.index.Tensor(constant_pad_nd_9, [None, None, unsqueeze_78, add_117]);  constant_pad_nd_9 = unsqueeze_78 = add_117 = None
        permute_184 = torch.ops.aten.permute.default(index_10, [0, 1, 2, 4, 3, 5]);  index_10 = None
        view_341 = torch.ops.aten.view.default(permute_184, [4, 1152, 128]);  permute_184 = None
        permute_185 = torch.ops.aten.permute.default(view_341, [0, 2, 1]);  view_341 = None
        view_342 = torch.ops.aten.view.default(permute_185, [4, 128, 128, 9]);  permute_185 = None
        clone_65 = torch.ops.aten.clone.default(view_342, memory_format = torch.contiguous_format);  view_342 = None
        view_343 = torch.ops.aten.view.default(clone_65, [1024, 64, 9]);  clone_65 = None
        expand_56 = torch.ops.aten.expand.default(view_343, [1024, 64, 9]);  view_343 = None
        expand_57 = torch.ops.aten.expand.default(div_27, [1024, 9, 1]);  div_27 = None
        bmm_27 = torch.ops.aten.bmm.default(expand_56, expand_57);  expand_56 = expand_57 = None
        view_347 = torch.ops.aten.view.default(bmm_27, [-1, 128]);  bmm_27 = None
        permute_186 = torch.ops.aten.permute.default(permute_178, [0, 1, 3, 2]);  permute_178 = None
        expand_58 = torch.ops.aten.expand.default(permute_177, [4, 2, 128, 64]);  permute_177 = None
        clone_66 = torch.ops.aten.clone.default(expand_58, memory_format = torch.contiguous_format);  expand_58 = None
        view_348 = torch.ops.aten.view.default(clone_66, [8, 128, 64]);  clone_66 = None
        expand_59 = torch.ops.aten.expand.default(permute_186, [4, 2, 64, 128]);  permute_186 = None
        clone_67 = torch.ops.aten.clone.default(expand_59, memory_format = torch.contiguous_format);  expand_59 = None
        view_349 = torch.ops.aten.view.default(clone_67, [8, 64, 128]);  clone_67 = None
        bmm_28 = torch.ops.aten.bmm.default(view_348, view_349);  view_348 = view_349 = None
        view_350 = torch.ops.aten.view.default(bmm_28, [4, 2, 128, 128]);  bmm_28 = None
        div_28 = torch.ops.aten.div.Tensor(view_350, 8.0);  view_350 = None
        add_118 = torch.ops.aten.add.Tensor(div_28, where);  div_28 = None
        amax_19 = torch.ops.aten.amax.default(add_118, [-1], True)
        sub_38 = torch.ops.aten.sub.Tensor(add_118, amax_19);  add_118 = amax_19 = None
        exp_19 = torch.ops.aten.exp.default(sub_38);  sub_38 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(exp_19, [-1], True)
        div_29 = torch.ops.aten.div.Tensor(exp_19, sum_20);  exp_19 = sum_20 = None
        expand_60 = torch.ops.aten.expand.default(div_29, [4, 2, 128, 128]);  div_29 = None
        view_351 = torch.ops.aten.view.default(expand_60, [8, 128, 128]);  expand_60 = None
        expand_61 = torch.ops.aten.expand.default(permute_179, [4, 2, 128, 64]);  permute_179 = None
        clone_68 = torch.ops.aten.clone.default(expand_61, memory_format = torch.contiguous_format);  expand_61 = None
        view_352 = torch.ops.aten.view.default(clone_68, [8, 128, 64]);  clone_68 = None
        bmm_29 = torch.ops.aten.bmm.default(view_351, view_352);  view_351 = view_352 = None
        view_353 = torch.ops.aten.view.default(bmm_29, [4, 2, 128, 64]);  bmm_29 = None
        permute_187 = torch.ops.aten.permute.default(view_353, [0, 2, 1, 3]);  view_353 = None
        clone_69 = torch.ops.aten.clone.default(permute_187, memory_format = torch.contiguous_format);  permute_187 = None
        view_354 = torch.ops.aten.view.default(view_347, [4, -1, 2, 64]);  view_347 = None
        cat_9 = torch.ops.aten.cat.default([clone_69, view_354], 2);  clone_69 = view_354 = None
        view_355 = torch.ops.aten.view.default(cat_9, [4, 128, 256]);  cat_9 = None
        view_356 = torch.ops.aten.view.default(view_355, [512, 256]);  view_355 = None
        permute_188 = torch.ops.aten.permute.default(arg231_1, [1, 0]);  arg231_1 = None
        addmm_68 = torch.ops.aten.addmm.default(arg232_1, view_356, permute_188);  arg232_1 = view_356 = permute_188 = None
        view_357 = torch.ops.aten.view.default(addmm_68, [4, 128, 256]);  addmm_68 = None
        add_119 = torch.ops.aten.add.Tensor(view_357, add_113);  view_357 = add_113 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_119, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_120 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        sub_39 = torch.ops.aten.sub.Tensor(add_119, getitem_39);  add_119 = getitem_39 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_19);  sub_39 = rsqrt_19 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, arg233_1);  mul_75 = arg233_1 = None
        add_121 = torch.ops.aten.add.Tensor(mul_76, arg234_1);  mul_76 = arg234_1 = None
        view_358 = torch.ops.aten.view.default(add_121, [512, 256])
        permute_189 = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        addmm_69 = torch.ops.aten.addmm.default(arg236_1, view_358, permute_189);  arg236_1 = view_358 = permute_189 = None
        view_359 = torch.ops.aten.view.default(addmm_69, [4, 128, 1024]);  addmm_69 = None
        mul_77 = torch.ops.aten.mul.Tensor(view_359, 0.5)
        mul_78 = torch.ops.aten.mul.Tensor(view_359, 0.7071067811865476);  view_359 = None
        erf_9 = torch.ops.aten.erf.default(mul_78);  mul_78 = None
        add_122 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_77, add_122);  mul_77 = add_122 = None
        view_360 = torch.ops.aten.view.default(mul_79, [512, 1024]);  mul_79 = None
        permute_190 = torch.ops.aten.permute.default(arg237_1, [1, 0]);  arg237_1 = None
        addmm_70 = torch.ops.aten.addmm.default(arg238_1, view_360, permute_190);  arg238_1 = view_360 = permute_190 = None
        view_361 = torch.ops.aten.view.default(addmm_70, [4, 128, 256]);  addmm_70 = None
        add_123 = torch.ops.aten.add.Tensor(view_361, add_121);  view_361 = add_121 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_123, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_124 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        sub_40 = torch.ops.aten.sub.Tensor(add_123, getitem_41);  add_123 = getitem_41 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_20);  sub_40 = rsqrt_20 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, arg239_1);  mul_80 = arg239_1 = None
        add_125 = torch.ops.aten.add.Tensor(mul_81, arg240_1);  mul_81 = arg240_1 = None
        view_362 = torch.ops.aten.view.default(add_125, [512, 256])
        permute_191 = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        addmm_71 = torch.ops.aten.addmm.default(arg242_1, view_362, permute_191);  arg242_1 = view_362 = permute_191 = None
        view_363 = torch.ops.aten.view.default(addmm_71, [4, 128, 128]);  addmm_71 = None
        view_364 = torch.ops.aten.view.default(add_125, [512, 256])
        permute_192 = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        addmm_72 = torch.ops.aten.addmm.default(arg244_1, view_364, permute_192);  arg244_1 = view_364 = permute_192 = None
        view_365 = torch.ops.aten.view.default(addmm_72, [4, 128, 128]);  addmm_72 = None
        permute_193 = torch.ops.aten.permute.default(add_125, [0, 2, 1])
        convolution_20 = torch.ops.aten.convolution.default(permute_193, arg245_1, None, [1], [4], [1], False, [0], 256);  permute_193 = arg245_1 = None
        convolution_21 = torch.ops.aten.convolution.default(convolution_20, arg246_1, None, [1], [0], [1], False, [0], 1);  convolution_20 = arg246_1 = None
        add_126 = torch.ops.aten.add.Tensor(convolution_21, arg247_1);  convolution_21 = arg247_1 = None
        view_366 = torch.ops.aten.view.default(add_125, [512, 256])
        permute_195 = torch.ops.aten.permute.default(arg248_1, [1, 0]);  arg248_1 = None
        addmm_73 = torch.ops.aten.addmm.default(arg249_1, view_366, permute_195);  arg249_1 = view_366 = permute_195 = None
        view_367 = torch.ops.aten.view.default(addmm_73, [4, 128, 128]);  addmm_73 = None
        view_368 = torch.ops.aten.view.default(view_367, [4, 128, -1, 64])
        permute_196 = torch.ops.aten.permute.default(view_368, [0, 2, 1, 3]);  view_368 = None
        view_369 = torch.ops.aten.view.default(view_363, [4, 128, -1, 64]);  view_363 = None
        permute_197 = torch.ops.aten.permute.default(view_369, [0, 2, 1, 3]);  view_369 = None
        view_370 = torch.ops.aten.view.default(view_365, [4, 128, -1, 64]);  view_365 = None
        permute_198 = torch.ops.aten.permute.default(view_370, [0, 2, 1, 3]);  view_370 = None
        permute_199 = torch.ops.aten.permute.default(add_126, [0, 2, 1]);  add_126 = None
        mul_82 = torch.ops.aten.mul.Tensor(permute_199, view_367);  permute_199 = view_367 = None
        permute_200 = torch.ops.aten.permute.default(arg250_1, [1, 0]);  arg250_1 = None
        clone_70 = torch.ops.aten.clone.default(mul_82, memory_format = torch.contiguous_format);  mul_82 = None
        view_371 = torch.ops.aten.view.default(clone_70, [512, 128]);  clone_70 = None
        mm_10 = torch.ops.aten.mm.default(view_371, permute_200);  view_371 = permute_200 = None
        view_372 = torch.ops.aten.view.default(mm_10, [4, 128, 18]);  mm_10 = None
        add_127 = torch.ops.aten.add.Tensor(view_372, arg251_1);  view_372 = arg251_1 = None
        view_373 = torch.ops.aten.view.default(add_127, [-1, 9, 1]);  add_127 = None
        amax_20 = torch.ops.aten.amax.default(view_373, [1], True)
        sub_41 = torch.ops.aten.sub.Tensor(view_373, amax_20);  view_373 = amax_20 = None
        exp_20 = torch.ops.aten.exp.default(sub_41);  sub_41 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(exp_20, [1], True)
        div_30 = torch.ops.aten.div.Tensor(exp_20, sum_21);  exp_20 = sum_21 = None
        view_374 = torch.ops.aten.view.default(add_125, [512, 256])
        permute_201 = torch.ops.aten.permute.default(arg252_1, [1, 0]);  arg252_1 = None
        addmm_74 = torch.ops.aten.addmm.default(arg253_1, view_374, permute_201);  arg253_1 = view_374 = permute_201 = None
        view_375 = torch.ops.aten.view.default(addmm_74, [4, 128, 128]);  addmm_74 = None
        permute_202 = torch.ops.aten.permute.default(view_375, [0, 2, 1]);  view_375 = None
        clone_71 = torch.ops.aten.clone.default(permute_202, memory_format = torch.contiguous_format);  permute_202 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(clone_71, -1);  clone_71 = None
        iota_44 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(iota_44, 0);  iota_44 = None
        iota_45 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(iota_45, -1);  iota_45 = None
        add_128 = torch.ops.aten.add.Tensor(unsqueeze_80, unsqueeze_81);  unsqueeze_80 = unsqueeze_81 = None
        iota_46 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(iota_46, 0);  iota_46 = None
        iota_47 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(iota_47, -1);  iota_47 = None
        add_129 = torch.ops.aten.add.Tensor(unsqueeze_82, unsqueeze_83);  unsqueeze_82 = unsqueeze_83 = None
        constant_pad_nd_10 = torch.ops.aten.constant_pad_nd.default(unsqueeze_79, [0, 0, 4, 4], 0.0);  unsqueeze_79 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(add_128, -1);  add_128 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        index_11 = torch.ops.aten.index.Tensor(constant_pad_nd_10, [None, None, unsqueeze_85, add_129]);  constant_pad_nd_10 = unsqueeze_85 = add_129 = None
        permute_203 = torch.ops.aten.permute.default(index_11, [0, 1, 2, 4, 3, 5]);  index_11 = None
        view_377 = torch.ops.aten.view.default(permute_203, [4, 1152, 128]);  permute_203 = None
        permute_204 = torch.ops.aten.permute.default(view_377, [0, 2, 1]);  view_377 = None
        view_378 = torch.ops.aten.view.default(permute_204, [4, 128, 128, 9]);  permute_204 = None
        clone_72 = torch.ops.aten.clone.default(view_378, memory_format = torch.contiguous_format);  view_378 = None
        view_379 = torch.ops.aten.view.default(clone_72, [1024, 64, 9]);  clone_72 = None
        expand_62 = torch.ops.aten.expand.default(view_379, [1024, 64, 9]);  view_379 = None
        expand_63 = torch.ops.aten.expand.default(div_30, [1024, 9, 1]);  div_30 = None
        bmm_30 = torch.ops.aten.bmm.default(expand_62, expand_63);  expand_62 = expand_63 = None
        view_383 = torch.ops.aten.view.default(bmm_30, [-1, 128]);  bmm_30 = None
        permute_205 = torch.ops.aten.permute.default(permute_197, [0, 1, 3, 2]);  permute_197 = None
        expand_64 = torch.ops.aten.expand.default(permute_196, [4, 2, 128, 64]);  permute_196 = None
        clone_73 = torch.ops.aten.clone.default(expand_64, memory_format = torch.contiguous_format);  expand_64 = None
        view_384 = torch.ops.aten.view.default(clone_73, [8, 128, 64]);  clone_73 = None
        expand_65 = torch.ops.aten.expand.default(permute_205, [4, 2, 64, 128]);  permute_205 = None
        clone_74 = torch.ops.aten.clone.default(expand_65, memory_format = torch.contiguous_format);  expand_65 = None
        view_385 = torch.ops.aten.view.default(clone_74, [8, 64, 128]);  clone_74 = None
        bmm_31 = torch.ops.aten.bmm.default(view_384, view_385);  view_384 = view_385 = None
        view_386 = torch.ops.aten.view.default(bmm_31, [4, 2, 128, 128]);  bmm_31 = None
        div_31 = torch.ops.aten.div.Tensor(view_386, 8.0);  view_386 = None
        add_130 = torch.ops.aten.add.Tensor(div_31, where);  div_31 = None
        amax_21 = torch.ops.aten.amax.default(add_130, [-1], True)
        sub_42 = torch.ops.aten.sub.Tensor(add_130, amax_21);  add_130 = amax_21 = None
        exp_21 = torch.ops.aten.exp.default(sub_42);  sub_42 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(exp_21, [-1], True)
        div_32 = torch.ops.aten.div.Tensor(exp_21, sum_22);  exp_21 = sum_22 = None
        expand_66 = torch.ops.aten.expand.default(div_32, [4, 2, 128, 128]);  div_32 = None
        view_387 = torch.ops.aten.view.default(expand_66, [8, 128, 128]);  expand_66 = None
        expand_67 = torch.ops.aten.expand.default(permute_198, [4, 2, 128, 64]);  permute_198 = None
        clone_75 = torch.ops.aten.clone.default(expand_67, memory_format = torch.contiguous_format);  expand_67 = None
        view_388 = torch.ops.aten.view.default(clone_75, [8, 128, 64]);  clone_75 = None
        bmm_32 = torch.ops.aten.bmm.default(view_387, view_388);  view_387 = view_388 = None
        view_389 = torch.ops.aten.view.default(bmm_32, [4, 2, 128, 64]);  bmm_32 = None
        permute_206 = torch.ops.aten.permute.default(view_389, [0, 2, 1, 3]);  view_389 = None
        clone_76 = torch.ops.aten.clone.default(permute_206, memory_format = torch.contiguous_format);  permute_206 = None
        view_390 = torch.ops.aten.view.default(view_383, [4, -1, 2, 64]);  view_383 = None
        cat_10 = torch.ops.aten.cat.default([clone_76, view_390], 2);  clone_76 = view_390 = None
        view_391 = torch.ops.aten.view.default(cat_10, [4, 128, 256]);  cat_10 = None
        view_392 = torch.ops.aten.view.default(view_391, [512, 256]);  view_391 = None
        permute_207 = torch.ops.aten.permute.default(arg254_1, [1, 0]);  arg254_1 = None
        addmm_75 = torch.ops.aten.addmm.default(arg255_1, view_392, permute_207);  arg255_1 = view_392 = permute_207 = None
        view_393 = torch.ops.aten.view.default(addmm_75, [4, 128, 256]);  addmm_75 = None
        add_131 = torch.ops.aten.add.Tensor(view_393, add_125);  view_393 = add_125 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_131, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_132 = torch.ops.aten.add.Tensor(getitem_42, 1e-12);  getitem_42 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        sub_43 = torch.ops.aten.sub.Tensor(add_131, getitem_43);  add_131 = getitem_43 = None
        mul_83 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_21);  sub_43 = rsqrt_21 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_83, arg256_1);  mul_83 = arg256_1 = None
        add_133 = torch.ops.aten.add.Tensor(mul_84, arg257_1);  mul_84 = arg257_1 = None
        view_394 = torch.ops.aten.view.default(add_133, [512, 256])
        permute_208 = torch.ops.aten.permute.default(arg258_1, [1, 0]);  arg258_1 = None
        addmm_76 = torch.ops.aten.addmm.default(arg259_1, view_394, permute_208);  arg259_1 = view_394 = permute_208 = None
        view_395 = torch.ops.aten.view.default(addmm_76, [4, 128, 1024]);  addmm_76 = None
        mul_85 = torch.ops.aten.mul.Tensor(view_395, 0.5)
        mul_86 = torch.ops.aten.mul.Tensor(view_395, 0.7071067811865476);  view_395 = None
        erf_10 = torch.ops.aten.erf.default(mul_86);  mul_86 = None
        add_134 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_85, add_134);  mul_85 = add_134 = None
        view_396 = torch.ops.aten.view.default(mul_87, [512, 1024]);  mul_87 = None
        permute_209 = torch.ops.aten.permute.default(arg260_1, [1, 0]);  arg260_1 = None
        addmm_77 = torch.ops.aten.addmm.default(arg261_1, view_396, permute_209);  arg261_1 = view_396 = permute_209 = None
        view_397 = torch.ops.aten.view.default(addmm_77, [4, 128, 256]);  addmm_77 = None
        add_135 = torch.ops.aten.add.Tensor(view_397, add_133);  view_397 = add_133 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_135, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_136 = torch.ops.aten.add.Tensor(getitem_44, 1e-12);  getitem_44 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        sub_44 = torch.ops.aten.sub.Tensor(add_135, getitem_45);  add_135 = getitem_45 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_22);  sub_44 = rsqrt_22 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, arg262_1);  mul_88 = arg262_1 = None
        add_137 = torch.ops.aten.add.Tensor(mul_89, arg263_1);  mul_89 = arg263_1 = None
        view_398 = torch.ops.aten.view.default(add_137, [512, 256])
        permute_210 = torch.ops.aten.permute.default(arg264_1, [1, 0]);  arg264_1 = None
        addmm_78 = torch.ops.aten.addmm.default(arg265_1, view_398, permute_210);  arg265_1 = view_398 = permute_210 = None
        view_399 = torch.ops.aten.view.default(addmm_78, [4, 128, 128]);  addmm_78 = None
        view_400 = torch.ops.aten.view.default(add_137, [512, 256])
        permute_211 = torch.ops.aten.permute.default(arg266_1, [1, 0]);  arg266_1 = None
        addmm_79 = torch.ops.aten.addmm.default(arg267_1, view_400, permute_211);  arg267_1 = view_400 = permute_211 = None
        view_401 = torch.ops.aten.view.default(addmm_79, [4, 128, 128]);  addmm_79 = None
        permute_212 = torch.ops.aten.permute.default(add_137, [0, 2, 1])
        convolution_22 = torch.ops.aten.convolution.default(permute_212, arg268_1, None, [1], [4], [1], False, [0], 256);  permute_212 = arg268_1 = None
        convolution_23 = torch.ops.aten.convolution.default(convolution_22, arg269_1, None, [1], [0], [1], False, [0], 1);  convolution_22 = arg269_1 = None
        add_138 = torch.ops.aten.add.Tensor(convolution_23, arg270_1);  convolution_23 = arg270_1 = None
        view_402 = torch.ops.aten.view.default(add_137, [512, 256])
        permute_214 = torch.ops.aten.permute.default(arg271_1, [1, 0]);  arg271_1 = None
        addmm_80 = torch.ops.aten.addmm.default(arg272_1, view_402, permute_214);  arg272_1 = view_402 = permute_214 = None
        view_403 = torch.ops.aten.view.default(addmm_80, [4, 128, 128]);  addmm_80 = None
        view_404 = torch.ops.aten.view.default(view_403, [4, 128, -1, 64])
        permute_215 = torch.ops.aten.permute.default(view_404, [0, 2, 1, 3]);  view_404 = None
        view_405 = torch.ops.aten.view.default(view_399, [4, 128, -1, 64]);  view_399 = None
        permute_216 = torch.ops.aten.permute.default(view_405, [0, 2, 1, 3]);  view_405 = None
        view_406 = torch.ops.aten.view.default(view_401, [4, 128, -1, 64]);  view_401 = None
        permute_217 = torch.ops.aten.permute.default(view_406, [0, 2, 1, 3]);  view_406 = None
        permute_218 = torch.ops.aten.permute.default(add_138, [0, 2, 1]);  add_138 = None
        mul_90 = torch.ops.aten.mul.Tensor(permute_218, view_403);  permute_218 = view_403 = None
        permute_219 = torch.ops.aten.permute.default(arg273_1, [1, 0]);  arg273_1 = None
        clone_77 = torch.ops.aten.clone.default(mul_90, memory_format = torch.contiguous_format);  mul_90 = None
        view_407 = torch.ops.aten.view.default(clone_77, [512, 128]);  clone_77 = None
        mm_11 = torch.ops.aten.mm.default(view_407, permute_219);  view_407 = permute_219 = None
        view_408 = torch.ops.aten.view.default(mm_11, [4, 128, 18]);  mm_11 = None
        add_139 = torch.ops.aten.add.Tensor(view_408, arg274_1);  view_408 = arg274_1 = None
        view_409 = torch.ops.aten.view.default(add_139, [-1, 9, 1]);  add_139 = None
        amax_22 = torch.ops.aten.amax.default(view_409, [1], True)
        sub_45 = torch.ops.aten.sub.Tensor(view_409, amax_22);  view_409 = amax_22 = None
        exp_22 = torch.ops.aten.exp.default(sub_45);  sub_45 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(exp_22, [1], True)
        div_33 = torch.ops.aten.div.Tensor(exp_22, sum_23);  exp_22 = sum_23 = None
        view_410 = torch.ops.aten.view.default(add_137, [512, 256])
        permute_220 = torch.ops.aten.permute.default(arg275_1, [1, 0]);  arg275_1 = None
        addmm_81 = torch.ops.aten.addmm.default(arg276_1, view_410, permute_220);  arg276_1 = view_410 = permute_220 = None
        view_411 = torch.ops.aten.view.default(addmm_81, [4, 128, 128]);  addmm_81 = None
        permute_221 = torch.ops.aten.permute.default(view_411, [0, 2, 1]);  view_411 = None
        clone_78 = torch.ops.aten.clone.default(permute_221, memory_format = torch.contiguous_format);  permute_221 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(clone_78, -1);  clone_78 = None
        iota_48 = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(iota_48, 0);  iota_48 = None
        iota_49 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(iota_49, -1);  iota_49 = None
        add_140 = torch.ops.aten.add.Tensor(unsqueeze_87, unsqueeze_88);  unsqueeze_87 = unsqueeze_88 = None
        iota_50 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(iota_50, 0);  iota_50 = None
        iota_51 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(iota_51, -1);  iota_51 = None
        add_141 = torch.ops.aten.add.Tensor(unsqueeze_89, unsqueeze_90);  unsqueeze_89 = unsqueeze_90 = None
        constant_pad_nd_11 = torch.ops.aten.constant_pad_nd.default(unsqueeze_86, [0, 0, 4, 4], 0.0);  unsqueeze_86 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(add_140, -1);  add_140 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(unsqueeze_91, -1);  unsqueeze_91 = None
        index_12 = torch.ops.aten.index.Tensor(constant_pad_nd_11, [None, None, unsqueeze_92, add_141]);  constant_pad_nd_11 = unsqueeze_92 = add_141 = None
        permute_222 = torch.ops.aten.permute.default(index_12, [0, 1, 2, 4, 3, 5]);  index_12 = None
        view_413 = torch.ops.aten.view.default(permute_222, [4, 1152, 128]);  permute_222 = None
        permute_223 = torch.ops.aten.permute.default(view_413, [0, 2, 1]);  view_413 = None
        view_414 = torch.ops.aten.view.default(permute_223, [4, 128, 128, 9]);  permute_223 = None
        clone_79 = torch.ops.aten.clone.default(view_414, memory_format = torch.contiguous_format);  view_414 = None
        view_415 = torch.ops.aten.view.default(clone_79, [1024, 64, 9]);  clone_79 = None
        expand_68 = torch.ops.aten.expand.default(view_415, [1024, 64, 9]);  view_415 = None
        expand_69 = torch.ops.aten.expand.default(div_33, [1024, 9, 1]);  div_33 = None
        bmm_33 = torch.ops.aten.bmm.default(expand_68, expand_69);  expand_68 = expand_69 = None
        view_419 = torch.ops.aten.view.default(bmm_33, [-1, 128]);  bmm_33 = None
        permute_224 = torch.ops.aten.permute.default(permute_216, [0, 1, 3, 2]);  permute_216 = None
        expand_70 = torch.ops.aten.expand.default(permute_215, [4, 2, 128, 64]);  permute_215 = None
        clone_80 = torch.ops.aten.clone.default(expand_70, memory_format = torch.contiguous_format);  expand_70 = None
        view_420 = torch.ops.aten.view.default(clone_80, [8, 128, 64]);  clone_80 = None
        expand_71 = torch.ops.aten.expand.default(permute_224, [4, 2, 64, 128]);  permute_224 = None
        clone_81 = torch.ops.aten.clone.default(expand_71, memory_format = torch.contiguous_format);  expand_71 = None
        view_421 = torch.ops.aten.view.default(clone_81, [8, 64, 128]);  clone_81 = None
        bmm_34 = torch.ops.aten.bmm.default(view_420, view_421);  view_420 = view_421 = None
        view_422 = torch.ops.aten.view.default(bmm_34, [4, 2, 128, 128]);  bmm_34 = None
        div_34 = torch.ops.aten.div.Tensor(view_422, 8.0);  view_422 = None
        add_142 = torch.ops.aten.add.Tensor(div_34, where);  div_34 = where = None
        amax_23 = torch.ops.aten.amax.default(add_142, [-1], True)
        sub_46 = torch.ops.aten.sub.Tensor(add_142, amax_23);  add_142 = amax_23 = None
        exp_23 = torch.ops.aten.exp.default(sub_46);  sub_46 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(exp_23, [-1], True)
        div_35 = torch.ops.aten.div.Tensor(exp_23, sum_24);  exp_23 = sum_24 = None
        expand_72 = torch.ops.aten.expand.default(div_35, [4, 2, 128, 128]);  div_35 = None
        view_423 = torch.ops.aten.view.default(expand_72, [8, 128, 128]);  expand_72 = None
        expand_73 = torch.ops.aten.expand.default(permute_217, [4, 2, 128, 64]);  permute_217 = None
        clone_82 = torch.ops.aten.clone.default(expand_73, memory_format = torch.contiguous_format);  expand_73 = None
        view_424 = torch.ops.aten.view.default(clone_82, [8, 128, 64]);  clone_82 = None
        bmm_35 = torch.ops.aten.bmm.default(view_423, view_424);  view_423 = view_424 = None
        view_425 = torch.ops.aten.view.default(bmm_35, [4, 2, 128, 64]);  bmm_35 = None
        permute_225 = torch.ops.aten.permute.default(view_425, [0, 2, 1, 3]);  view_425 = None
        clone_83 = torch.ops.aten.clone.default(permute_225, memory_format = torch.contiguous_format);  permute_225 = None
        view_426 = torch.ops.aten.view.default(view_419, [4, -1, 2, 64]);  view_419 = None
        cat_11 = torch.ops.aten.cat.default([clone_83, view_426], 2);  clone_83 = view_426 = None
        view_427 = torch.ops.aten.view.default(cat_11, [4, 128, 256]);  cat_11 = None
        view_428 = torch.ops.aten.view.default(view_427, [512, 256]);  view_427 = None
        permute_226 = torch.ops.aten.permute.default(arg277_1, [1, 0]);  arg277_1 = None
        addmm_82 = torch.ops.aten.addmm.default(arg278_1, view_428, permute_226);  arg278_1 = view_428 = permute_226 = None
        view_429 = torch.ops.aten.view.default(addmm_82, [4, 128, 256]);  addmm_82 = None
        add_143 = torch.ops.aten.add.Tensor(view_429, add_137);  view_429 = add_137 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_143, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_144 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_144);  add_144 = None
        sub_47 = torch.ops.aten.sub.Tensor(add_143, getitem_47);  add_143 = getitem_47 = None
        mul_91 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_23);  sub_47 = rsqrt_23 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, arg279_1);  mul_91 = arg279_1 = None
        add_145 = torch.ops.aten.add.Tensor(mul_92, arg280_1);  mul_92 = arg280_1 = None
        view_430 = torch.ops.aten.view.default(add_145, [512, 256])
        permute_227 = torch.ops.aten.permute.default(arg281_1, [1, 0]);  arg281_1 = None
        addmm_83 = torch.ops.aten.addmm.default(arg282_1, view_430, permute_227);  arg282_1 = view_430 = permute_227 = None
        view_431 = torch.ops.aten.view.default(addmm_83, [4, 128, 1024]);  addmm_83 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_431, 0.5)
        mul_94 = torch.ops.aten.mul.Tensor(view_431, 0.7071067811865476);  view_431 = None
        erf_11 = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_146 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_93, add_146);  mul_93 = add_146 = None
        view_432 = torch.ops.aten.view.default(mul_95, [512, 1024]);  mul_95 = None
        permute_228 = torch.ops.aten.permute.default(arg283_1, [1, 0]);  arg283_1 = None
        addmm_84 = torch.ops.aten.addmm.default(arg284_1, view_432, permute_228);  arg284_1 = view_432 = permute_228 = None
        view_433 = torch.ops.aten.view.default(addmm_84, [4, 128, 256]);  addmm_84 = None
        add_147 = torch.ops.aten.add.Tensor(view_433, add_145);  view_433 = add_145 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_147, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_148 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_148);  add_148 = None
        sub_48 = torch.ops.aten.sub.Tensor(add_147, getitem_49);  add_147 = getitem_49 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_24);  sub_48 = rsqrt_24 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg285_1);  mul_96 = arg285_1 = None
        add_149 = torch.ops.aten.add.Tensor(mul_97, arg286_1);  mul_97 = arg286_1 = None
        return (add_149,)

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
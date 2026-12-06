
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/artifact/work/falcon/cache'
os.environ['TRITON_CACHE_DIR'] = '/artifact/work/falcon/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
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
torch._inductor.config.max_autotune_pointwise = False
torch._inductor.config.max_autotune_gemm = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/artifact/outputs/falcon/raw/full-trace-0-32/A-off'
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1):
        embedding = torch.ops.aten.embedding.default(arg1_1, arg0_1);  arg0_1 = None
        full_default = torch.ops.aten.full.default([2, 32], 1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_1 = torch.ops.aten.full.default([], 0.8408964152537145, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(32, start = 1, step = 1, dtype = torch.int32, device = device(type='cuda', index=0), requires_grad = False)
        pow_1 = torch.ops.aten.pow.Tensor_Tensor(full_default_1, iota);  full_default_1 = iota = None
        cumsum = torch.ops.aten.cumsum.default(full_default, -1);  full_default = None
        sub = torch.ops.aten.sub.Tensor(cumsum, 1);  cumsum = None
        unsqueeze = torch.ops.aten.unsqueeze.default(sub, 1);  sub = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(pow_1, 1);  pow_1 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_1, torch.bfloat16);  unsqueeze_1 = None
        mul_1 = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze);  convert_element_type = unsqueeze = None
        view = torch.ops.aten.view.default(mul_1, [64, 1, 32]);  mul_1 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        iota_1 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(iota_1, 0);  iota_1 = None
        expand = torch.ops.aten.expand.default(unsqueeze_2, [2, -1])
        slice_1 = torch.ops.aten.slice.Tensor(expand, 1, 0, 1)
        sub_1 = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None
        cat = torch.ops.aten.cat.default([sub_1, expand], -1);  sub_1 = expand = None
        slice_2 = torch.ops.aten.slice.Tensor(cat, -1, 0, 32)
        slice_3 = torch.ops.aten.slice.Tensor(cat, -1, 1, 33);  cat = None
        sub_2 = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None
        ne = torch.ops.aten.ne.Scalar(sub_2, 1);  sub_2 = None
        cumsum_1 = torch.ops.aten.cumsum.default(ne, -1);  ne = None
        expand_1 = torch.ops.aten.expand.default(unsqueeze_2, [2, -1]);  unsqueeze_2 = None
        iota_2 = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_4 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_5 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 1);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 2);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3);  unsqueeze_4 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(iota_4, 0);  iota_4 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_7, 3);  unsqueeze_7 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(iota_5, 0);  iota_5 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze_9, 1);  unsqueeze_9 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, 2);  unsqueeze_10 = None
        full_default_2 = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index = torch.ops.aten.index.Tensor(expand_1, [unsqueeze_5, unsqueeze_8])
        index_1 = torch.ops.aten.index.Tensor(expand_1, [unsqueeze_5, unsqueeze_11]);  expand_1 = None
        le = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default_2, le);  full_default_2 = le = None
        index_2 = torch.ops.aten.index.Tensor(cumsum_1, [unsqueeze_5, unsqueeze_8]);  unsqueeze_8 = None
        index_3 = torch.ops.aten.index.Tensor(cumsum_1, [unsqueeze_5, unsqueeze_11]);  cumsum_1 = unsqueeze_5 = unsqueeze_11 = None
        eq = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None
        expand_2 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_4 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_4);  expand_2 = full_default_3 = full_default_4 = None
        view_1 = torch.ops.aten.view.default(convert_element_type_1, [2, -1, 1, 32]);  convert_element_type_1 = None
        div = torch.ops.aten.div.Tensor(view_1, 8.0);  view_1 = None
        lt = torch.ops.aten.lt.Scalar(where, -1);  where = None
        full_default_5 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(lt, full_default_5, div);  lt = full_default_5 = div = None
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_3 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        sub_3 = torch.ops.aten.sub.Tensor(embedding, getitem_1);  getitem_1 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub_3, rsqrt);  sub_3 = rsqrt = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, arg3_1);  mul_5 = arg3_1 = None
        add_4 = torch.ops.aten.add.Tensor(mul_6, arg4_1);  mul_6 = arg4_1 = None
        permute = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        view_3 = torch.ops.aten.view.default(add_4, [64, 2048]);  add_4 = None
        mm = torch.ops.aten.mm.default(view_3, permute);  view_3 = permute = None
        view_4 = torch.ops.aten.view.default(mm, [2, 32, 6144]);  mm = None
        add_5 = torch.ops.aten.add.Tensor(view_4, arg6_1);  view_4 = arg6_1 = None
        view_5 = torch.ops.aten.view.default(add_5, [2, 32, -1, 64]);  add_5 = None
        view_6 = torch.ops.aten.view.default(view_5, [2, 32, 32, 3, 64]);  view_5 = None
        unbind = torch.ops.aten.unbind.int(view_6, -2);  view_6 = None
        getitem_2 = unbind[0]
        getitem_3 = unbind[1]
        getitem_4 = unbind[2];  unbind = None
        permute_1 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        permute_2 = torch.ops.aten.permute.default(getitem_3, [0, 2, 1, 3]);  getitem_3 = None
        permute_3 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        expand_4 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_2, permute_3, expand_4, False, scale = 0.125);  permute_1 = permute_2 = permute_3 = expand_4 = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_4 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_8 = torch.ops.aten.view.default(permute_4, [2, 32, -1]);  permute_4 = None
        permute_5 = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        view_9 = torch.ops.aten.view.default(view_8, [64, 2048]);  view_8 = None
        mm_1 = torch.ops.aten.mm.default(view_9, permute_5);  view_9 = permute_5 = None
        view_10 = torch.ops.aten.view.default(mm_1, [2, 32, 2048]);  mm_1 = None
        add_6 = torch.ops.aten.add.Tensor(view_10, arg8_1);  view_10 = arg8_1 = None
        add_7 = torch.ops.aten.add.Tensor(embedding, add_6);  embedding = add_6 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_7, [2], correction = 0, keepdim = True)
        getitem_9 = var_mean_1[0]
        getitem_10 = var_mean_1[1];  var_mean_1 = None
        add_8 = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_7, getitem_10);  getitem_10 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_1);  sub_4 = rsqrt_1 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, arg9_1);  mul_7 = arg9_1 = None
        add_9 = torch.ops.aten.add.Tensor(mul_8, arg10_1);  mul_8 = arg10_1 = None
        permute_6 = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        view_11 = torch.ops.aten.view.default(add_9, [64, 2048]);  add_9 = None
        mm_2 = torch.ops.aten.mm.default(view_11, permute_6);  view_11 = permute_6 = None
        view_12 = torch.ops.aten.view.default(mm_2, [2, 32, 8192]);  mm_2 = None
        add_10 = torch.ops.aten.add.Tensor(view_12, arg12_1);  view_12 = arg12_1 = None
        mul_9 = torch.ops.aten.mul.Tensor(add_10, 0.5)
        mul_10 = torch.ops.aten.mul.Tensor(add_10, 0.7071067811865476);  add_10 = None
        erf = torch.ops.aten.erf.default(mul_10);  mul_10 = None
        add_11 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_9, add_11);  mul_9 = add_11 = None
        permute_7 = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        view_13 = torch.ops.aten.view.default(mul_11, [64, 8192]);  mul_11 = None
        mm_3 = torch.ops.aten.mm.default(view_13, permute_7);  view_13 = permute_7 = None
        view_14 = torch.ops.aten.view.default(mm_3, [2, 32, 2048]);  mm_3 = None
        add_12 = torch.ops.aten.add.Tensor(view_14, arg14_1);  view_14 = arg14_1 = None
        add_13 = torch.ops.aten.add.Tensor(add_7, add_12);  add_7 = add_12 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_14 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_13, getitem_12);  getitem_12 = None
        mul_12 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_2);  sub_5 = rsqrt_2 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_12, arg15_1);  mul_12 = arg15_1 = None
        add_15 = torch.ops.aten.add.Tensor(mul_13, arg16_1);  mul_13 = arg16_1 = None
        permute_8 = torch.ops.aten.permute.default(arg17_1, [1, 0]);  arg17_1 = None
        view_15 = torch.ops.aten.view.default(add_15, [64, 2048]);  add_15 = None
        mm_4 = torch.ops.aten.mm.default(view_15, permute_8);  view_15 = permute_8 = None
        view_16 = torch.ops.aten.view.default(mm_4, [2, 32, 6144]);  mm_4 = None
        add_16 = torch.ops.aten.add.Tensor(view_16, arg18_1);  view_16 = arg18_1 = None
        view_17 = torch.ops.aten.view.default(add_16, [2, 32, -1, 64]);  add_16 = None
        view_18 = torch.ops.aten.view.default(view_17, [2, 32, 32, 3, 64]);  view_17 = None
        unbind_1 = torch.ops.aten.unbind.int(view_18, -2);  view_18 = None
        getitem_13 = unbind_1[0]
        getitem_14 = unbind_1[1]
        getitem_15 = unbind_1[2];  unbind_1 = None
        permute_9 = torch.ops.aten.permute.default(getitem_13, [0, 2, 1, 3]);  getitem_13 = None
        permute_10 = torch.ops.aten.permute.default(getitem_14, [0, 2, 1, 3]);  getitem_14 = None
        permute_11 = torch.ops.aten.permute.default(getitem_15, [0, 2, 1, 3]);  getitem_15 = None
        expand_5 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_9, permute_10, permute_11, expand_5, False, scale = 0.125);  permute_9 = permute_10 = permute_11 = expand_5 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_12 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_20 = torch.ops.aten.view.default(permute_12, [2, 32, -1]);  permute_12 = None
        permute_13 = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        view_21 = torch.ops.aten.view.default(view_20, [64, 2048]);  view_20 = None
        mm_5 = torch.ops.aten.mm.default(view_21, permute_13);  view_21 = permute_13 = None
        view_22 = torch.ops.aten.view.default(mm_5, [2, 32, 2048]);  mm_5 = None
        add_17 = torch.ops.aten.add.Tensor(view_22, arg20_1);  view_22 = arg20_1 = None
        add_18 = torch.ops.aten.add.Tensor(add_13, add_17);  add_13 = add_17 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_18, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_3[0]
        getitem_21 = var_mean_3[1];  var_mean_3 = None
        add_19 = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_18, getitem_21);  getitem_21 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_3);  sub_6 = rsqrt_3 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg21_1);  mul_14 = arg21_1 = None
        add_20 = torch.ops.aten.add.Tensor(mul_15, arg22_1);  mul_15 = arg22_1 = None
        permute_14 = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        view_23 = torch.ops.aten.view.default(add_20, [64, 2048]);  add_20 = None
        mm_6 = torch.ops.aten.mm.default(view_23, permute_14);  view_23 = permute_14 = None
        view_24 = torch.ops.aten.view.default(mm_6, [2, 32, 8192]);  mm_6 = None
        add_21 = torch.ops.aten.add.Tensor(view_24, arg24_1);  view_24 = arg24_1 = None
        mul_16 = torch.ops.aten.mul.Tensor(add_21, 0.5)
        mul_17 = torch.ops.aten.mul.Tensor(add_21, 0.7071067811865476);  add_21 = None
        erf_1 = torch.ops.aten.erf.default(mul_17);  mul_17 = None
        add_22 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_16, add_22);  mul_16 = add_22 = None
        permute_15 = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        view_25 = torch.ops.aten.view.default(mul_18, [64, 8192]);  mul_18 = None
        mm_7 = torch.ops.aten.mm.default(view_25, permute_15);  view_25 = permute_15 = None
        view_26 = torch.ops.aten.view.default(mm_7, [2, 32, 2048]);  mm_7 = None
        add_23 = torch.ops.aten.add.Tensor(view_26, arg26_1);  view_26 = arg26_1 = None
        add_24 = torch.ops.aten.add.Tensor(add_18, add_23);  add_18 = add_23 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_25 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_24, getitem_23);  getitem_23 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_4);  sub_7 = rsqrt_4 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, arg27_1);  mul_19 = arg27_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_20, arg28_1);  mul_20 = arg28_1 = None
        permute_16 = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        view_27 = torch.ops.aten.view.default(add_26, [64, 2048]);  add_26 = None
        mm_8 = torch.ops.aten.mm.default(view_27, permute_16);  view_27 = permute_16 = None
        view_28 = torch.ops.aten.view.default(mm_8, [2, 32, 6144]);  mm_8 = None
        add_27 = torch.ops.aten.add.Tensor(view_28, arg30_1);  view_28 = arg30_1 = None
        view_29 = torch.ops.aten.view.default(add_27, [2, 32, -1, 64]);  add_27 = None
        view_30 = torch.ops.aten.view.default(view_29, [2, 32, 32, 3, 64]);  view_29 = None
        unbind_2 = torch.ops.aten.unbind.int(view_30, -2);  view_30 = None
        getitem_24 = unbind_2[0]
        getitem_25 = unbind_2[1]
        getitem_26 = unbind_2[2];  unbind_2 = None
        permute_17 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        permute_18 = torch.ops.aten.permute.default(getitem_25, [0, 2, 1, 3]);  getitem_25 = None
        permute_19 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        expand_6 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_17, permute_18, permute_19, expand_6, False, scale = 0.125);  permute_17 = permute_18 = permute_19 = expand_6 = None
        getitem_27 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_20 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_32 = torch.ops.aten.view.default(permute_20, [2, 32, -1]);  permute_20 = None
        permute_21 = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        view_33 = torch.ops.aten.view.default(view_32, [64, 2048]);  view_32 = None
        mm_9 = torch.ops.aten.mm.default(view_33, permute_21);  view_33 = permute_21 = None
        view_34 = torch.ops.aten.view.default(mm_9, [2, 32, 2048]);  mm_9 = None
        add_28 = torch.ops.aten.add.Tensor(view_34, arg32_1);  view_34 = arg32_1 = None
        add_29 = torch.ops.aten.add.Tensor(add_24, add_28);  add_24 = add_28 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_31 = var_mean_5[0]
        getitem_32 = var_mean_5[1];  var_mean_5 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_31, 1e-05);  getitem_31 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_29, getitem_32);  getitem_32 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg33_1);  mul_21 = arg33_1 = None
        add_31 = torch.ops.aten.add.Tensor(mul_22, arg34_1);  mul_22 = arg34_1 = None
        permute_22 = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        view_35 = torch.ops.aten.view.default(add_31, [64, 2048]);  add_31 = None
        mm_10 = torch.ops.aten.mm.default(view_35, permute_22);  view_35 = permute_22 = None
        view_36 = torch.ops.aten.view.default(mm_10, [2, 32, 8192]);  mm_10 = None
        add_32 = torch.ops.aten.add.Tensor(view_36, arg36_1);  view_36 = arg36_1 = None
        mul_23 = torch.ops.aten.mul.Tensor(add_32, 0.5)
        mul_24 = torch.ops.aten.mul.Tensor(add_32, 0.7071067811865476);  add_32 = None
        erf_2 = torch.ops.aten.erf.default(mul_24);  mul_24 = None
        add_33 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_23, add_33);  mul_23 = add_33 = None
        permute_23 = torch.ops.aten.permute.default(arg37_1, [1, 0]);  arg37_1 = None
        view_37 = torch.ops.aten.view.default(mul_25, [64, 8192]);  mul_25 = None
        mm_11 = torch.ops.aten.mm.default(view_37, permute_23);  view_37 = permute_23 = None
        view_38 = torch.ops.aten.view.default(mm_11, [2, 32, 2048]);  mm_11 = None
        add_34 = torch.ops.aten.add.Tensor(view_38, arg38_1);  view_38 = arg38_1 = None
        add_35 = torch.ops.aten.add.Tensor(add_29, add_34);  add_29 = add_34 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_35, getitem_34);  getitem_34 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_6);  sub_9 = rsqrt_6 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg39_1);  mul_26 = arg39_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_27, arg40_1);  mul_27 = arg40_1 = None
        permute_24 = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        view_39 = torch.ops.aten.view.default(add_37, [64, 2048]);  add_37 = None
        mm_12 = torch.ops.aten.mm.default(view_39, permute_24);  view_39 = permute_24 = None
        view_40 = torch.ops.aten.view.default(mm_12, [2, 32, 6144]);  mm_12 = None
        add_38 = torch.ops.aten.add.Tensor(view_40, arg42_1);  view_40 = arg42_1 = None
        view_41 = torch.ops.aten.view.default(add_38, [2, 32, -1, 64]);  add_38 = None
        view_42 = torch.ops.aten.view.default(view_41, [2, 32, 32, 3, 64]);  view_41 = None
        unbind_3 = torch.ops.aten.unbind.int(view_42, -2);  view_42 = None
        getitem_35 = unbind_3[0]
        getitem_36 = unbind_3[1]
        getitem_37 = unbind_3[2];  unbind_3 = None
        permute_25 = torch.ops.aten.permute.default(getitem_35, [0, 2, 1, 3]);  getitem_35 = None
        permute_26 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        permute_27 = torch.ops.aten.permute.default(getitem_37, [0, 2, 1, 3]);  getitem_37 = None
        expand_7 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_25, permute_26, permute_27, expand_7, False, scale = 0.125);  permute_25 = permute_26 = permute_27 = expand_7 = None
        getitem_38 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_28 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_44 = torch.ops.aten.view.default(permute_28, [2, 32, -1]);  permute_28 = None
        permute_29 = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        view_45 = torch.ops.aten.view.default(view_44, [64, 2048]);  view_44 = None
        mm_13 = torch.ops.aten.mm.default(view_45, permute_29);  view_45 = permute_29 = None
        view_46 = torch.ops.aten.view.default(mm_13, [2, 32, 2048]);  mm_13 = None
        add_39 = torch.ops.aten.add.Tensor(view_46, arg44_1);  view_46 = arg44_1 = None
        add_40 = torch.ops.aten.add.Tensor(add_35, add_39);  add_35 = add_39 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_40, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_7[0]
        getitem_43 = var_mean_7[1];  var_mean_7 = None
        add_41 = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_40, getitem_43);  getitem_43 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_7);  sub_10 = rsqrt_7 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg45_1);  mul_28 = arg45_1 = None
        add_42 = torch.ops.aten.add.Tensor(mul_29, arg46_1);  mul_29 = arg46_1 = None
        permute_30 = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        view_47 = torch.ops.aten.view.default(add_42, [64, 2048]);  add_42 = None
        mm_14 = torch.ops.aten.mm.default(view_47, permute_30);  view_47 = permute_30 = None
        view_48 = torch.ops.aten.view.default(mm_14, [2, 32, 8192]);  mm_14 = None
        add_43 = torch.ops.aten.add.Tensor(view_48, arg48_1);  view_48 = arg48_1 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_43, 0.5)
        mul_31 = torch.ops.aten.mul.Tensor(add_43, 0.7071067811865476);  add_43 = None
        erf_3 = torch.ops.aten.erf.default(mul_31);  mul_31 = None
        add_44 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_30, add_44);  mul_30 = add_44 = None
        permute_31 = torch.ops.aten.permute.default(arg49_1, [1, 0]);  arg49_1 = None
        view_49 = torch.ops.aten.view.default(mul_32, [64, 8192]);  mul_32 = None
        mm_15 = torch.ops.aten.mm.default(view_49, permute_31);  view_49 = permute_31 = None
        view_50 = torch.ops.aten.view.default(mm_15, [2, 32, 2048]);  mm_15 = None
        add_45 = torch.ops.aten.add.Tensor(view_50, arg50_1);  view_50 = arg50_1 = None
        add_46 = torch.ops.aten.add.Tensor(add_40, add_45);  add_40 = add_45 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_47 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_46, getitem_45);  getitem_45 = None
        mul_33 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_8);  sub_11 = rsqrt_8 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_33, arg51_1);  mul_33 = arg51_1 = None
        add_48 = torch.ops.aten.add.Tensor(mul_34, arg52_1);  mul_34 = arg52_1 = None
        permute_32 = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        view_51 = torch.ops.aten.view.default(add_48, [64, 2048]);  add_48 = None
        mm_16 = torch.ops.aten.mm.default(view_51, permute_32);  view_51 = permute_32 = None
        view_52 = torch.ops.aten.view.default(mm_16, [2, 32, 6144]);  mm_16 = None
        add_49 = torch.ops.aten.add.Tensor(view_52, arg54_1);  view_52 = arg54_1 = None
        view_53 = torch.ops.aten.view.default(add_49, [2, 32, -1, 64]);  add_49 = None
        view_54 = torch.ops.aten.view.default(view_53, [2, 32, 32, 3, 64]);  view_53 = None
        unbind_4 = torch.ops.aten.unbind.int(view_54, -2);  view_54 = None
        getitem_46 = unbind_4[0]
        getitem_47 = unbind_4[1]
        getitem_48 = unbind_4[2];  unbind_4 = None
        permute_33 = torch.ops.aten.permute.default(getitem_46, [0, 2, 1, 3]);  getitem_46 = None
        permute_34 = torch.ops.aten.permute.default(getitem_47, [0, 2, 1, 3]);  getitem_47 = None
        permute_35 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        expand_8 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_33, permute_34, permute_35, expand_8, False, scale = 0.125);  permute_33 = permute_34 = permute_35 = expand_8 = None
        getitem_49 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_36 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_56 = torch.ops.aten.view.default(permute_36, [2, 32, -1]);  permute_36 = None
        permute_37 = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        view_57 = torch.ops.aten.view.default(view_56, [64, 2048]);  view_56 = None
        mm_17 = torch.ops.aten.mm.default(view_57, permute_37);  view_57 = permute_37 = None
        view_58 = torch.ops.aten.view.default(mm_17, [2, 32, 2048]);  mm_17 = None
        add_50 = torch.ops.aten.add.Tensor(view_58, arg56_1);  view_58 = arg56_1 = None
        add_51 = torch.ops.aten.add.Tensor(add_46, add_50);  add_46 = add_50 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_53 = var_mean_9[0]
        getitem_54 = var_mean_9[1];  var_mean_9 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_51, getitem_54);  getitem_54 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_9);  sub_12 = rsqrt_9 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg57_1);  mul_35 = arg57_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_36, arg58_1);  mul_36 = arg58_1 = None
        permute_38 = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        view_59 = torch.ops.aten.view.default(add_53, [64, 2048]);  add_53 = None
        mm_18 = torch.ops.aten.mm.default(view_59, permute_38);  view_59 = permute_38 = None
        view_60 = torch.ops.aten.view.default(mm_18, [2, 32, 8192]);  mm_18 = None
        add_54 = torch.ops.aten.add.Tensor(view_60, arg60_1);  view_60 = arg60_1 = None
        mul_37 = torch.ops.aten.mul.Tensor(add_54, 0.5)
        mul_38 = torch.ops.aten.mul.Tensor(add_54, 0.7071067811865476);  add_54 = None
        erf_4 = torch.ops.aten.erf.default(mul_38);  mul_38 = None
        add_55 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_37, add_55);  mul_37 = add_55 = None
        permute_39 = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        view_61 = torch.ops.aten.view.default(mul_39, [64, 8192]);  mul_39 = None
        mm_19 = torch.ops.aten.mm.default(view_61, permute_39);  view_61 = permute_39 = None
        view_62 = torch.ops.aten.view.default(mm_19, [2, 32, 2048]);  mm_19 = None
        add_56 = torch.ops.aten.add.Tensor(view_62, arg62_1);  view_62 = arg62_1 = None
        add_57 = torch.ops.aten.add.Tensor(add_51, add_56);  add_51 = add_56 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_57, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_58 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_57, getitem_56);  getitem_56 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_10);  sub_13 = rsqrt_10 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg63_1);  mul_40 = arg63_1 = None
        add_59 = torch.ops.aten.add.Tensor(mul_41, arg64_1);  mul_41 = arg64_1 = None
        permute_40 = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        view_63 = torch.ops.aten.view.default(add_59, [64, 2048]);  add_59 = None
        mm_20 = torch.ops.aten.mm.default(view_63, permute_40);  view_63 = permute_40 = None
        view_64 = torch.ops.aten.view.default(mm_20, [2, 32, 6144]);  mm_20 = None
        add_60 = torch.ops.aten.add.Tensor(view_64, arg66_1);  view_64 = arg66_1 = None
        view_65 = torch.ops.aten.view.default(add_60, [2, 32, -1, 64]);  add_60 = None
        view_66 = torch.ops.aten.view.default(view_65, [2, 32, 32, 3, 64]);  view_65 = None
        unbind_5 = torch.ops.aten.unbind.int(view_66, -2);  view_66 = None
        getitem_57 = unbind_5[0]
        getitem_58 = unbind_5[1]
        getitem_59 = unbind_5[2];  unbind_5 = None
        permute_41 = torch.ops.aten.permute.default(getitem_57, [0, 2, 1, 3]);  getitem_57 = None
        permute_42 = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None
        permute_43 = torch.ops.aten.permute.default(getitem_59, [0, 2, 1, 3]);  getitem_59 = None
        expand_9 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_41, permute_42, permute_43, expand_9, False, scale = 0.125);  permute_41 = permute_42 = permute_43 = expand_9 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_44 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_68 = torch.ops.aten.view.default(permute_44, [2, 32, -1]);  permute_44 = None
        permute_45 = torch.ops.aten.permute.default(arg67_1, [1, 0]);  arg67_1 = None
        view_69 = torch.ops.aten.view.default(view_68, [64, 2048]);  view_68 = None
        mm_21 = torch.ops.aten.mm.default(view_69, permute_45);  view_69 = permute_45 = None
        view_70 = torch.ops.aten.view.default(mm_21, [2, 32, 2048]);  mm_21 = None
        add_61 = torch.ops.aten.add.Tensor(view_70, arg68_1);  view_70 = arg68_1 = None
        add_62 = torch.ops.aten.add.Tensor(add_57, add_61);  add_57 = add_61 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_11[0]
        getitem_65 = var_mean_11[1];  var_mean_11 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_64, 1e-05);  getitem_64 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_62, getitem_65);  getitem_65 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_11);  sub_14 = rsqrt_11 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg69_1);  mul_42 = arg69_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_43, arg70_1);  mul_43 = arg70_1 = None
        permute_46 = torch.ops.aten.permute.default(arg71_1, [1, 0]);  arg71_1 = None
        view_71 = torch.ops.aten.view.default(add_64, [64, 2048]);  add_64 = None
        mm_22 = torch.ops.aten.mm.default(view_71, permute_46);  view_71 = permute_46 = None
        view_72 = torch.ops.aten.view.default(mm_22, [2, 32, 8192]);  mm_22 = None
        add_65 = torch.ops.aten.add.Tensor(view_72, arg72_1);  view_72 = arg72_1 = None
        mul_44 = torch.ops.aten.mul.Tensor(add_65, 0.5)
        mul_45 = torch.ops.aten.mul.Tensor(add_65, 0.7071067811865476);  add_65 = None
        erf_5 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_66 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_44, add_66);  mul_44 = add_66 = None
        permute_47 = torch.ops.aten.permute.default(arg73_1, [1, 0]);  arg73_1 = None
        view_73 = torch.ops.aten.view.default(mul_46, [64, 8192]);  mul_46 = None
        mm_23 = torch.ops.aten.mm.default(view_73, permute_47);  view_73 = permute_47 = None
        view_74 = torch.ops.aten.view.default(mm_23, [2, 32, 2048]);  mm_23 = None
        add_67 = torch.ops.aten.add.Tensor(view_74, arg74_1);  view_74 = arg74_1 = None
        add_68 = torch.ops.aten.add.Tensor(add_62, add_67);  add_62 = add_67 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_68, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_69 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_68, getitem_67);  getitem_67 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_12);  sub_15 = rsqrt_12 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, arg75_1);  mul_47 = arg75_1 = None
        add_70 = torch.ops.aten.add.Tensor(mul_48, arg76_1);  mul_48 = arg76_1 = None
        permute_48 = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        view_75 = torch.ops.aten.view.default(add_70, [64, 2048]);  add_70 = None
        mm_24 = torch.ops.aten.mm.default(view_75, permute_48);  view_75 = permute_48 = None
        view_76 = torch.ops.aten.view.default(mm_24, [2, 32, 6144]);  mm_24 = None
        add_71 = torch.ops.aten.add.Tensor(view_76, arg78_1);  view_76 = arg78_1 = None
        view_77 = torch.ops.aten.view.default(add_71, [2, 32, -1, 64]);  add_71 = None
        view_78 = torch.ops.aten.view.default(view_77, [2, 32, 32, 3, 64]);  view_77 = None
        unbind_6 = torch.ops.aten.unbind.int(view_78, -2);  view_78 = None
        getitem_68 = unbind_6[0]
        getitem_69 = unbind_6[1]
        getitem_70 = unbind_6[2];  unbind_6 = None
        permute_49 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        permute_50 = torch.ops.aten.permute.default(getitem_69, [0, 2, 1, 3]);  getitem_69 = None
        permute_51 = torch.ops.aten.permute.default(getitem_70, [0, 2, 1, 3]);  getitem_70 = None
        expand_10 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_49, permute_50, permute_51, expand_10, False, scale = 0.125);  permute_49 = permute_50 = permute_51 = expand_10 = None
        getitem_71 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_52 = torch.ops.aten.permute.default(getitem_71, [0, 2, 1, 3]);  getitem_71 = None
        view_80 = torch.ops.aten.view.default(permute_52, [2, 32, -1]);  permute_52 = None
        permute_53 = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        view_81 = torch.ops.aten.view.default(view_80, [64, 2048]);  view_80 = None
        mm_25 = torch.ops.aten.mm.default(view_81, permute_53);  view_81 = permute_53 = None
        view_82 = torch.ops.aten.view.default(mm_25, [2, 32, 2048]);  mm_25 = None
        add_72 = torch.ops.aten.add.Tensor(view_82, arg80_1);  view_82 = arg80_1 = None
        add_73 = torch.ops.aten.add.Tensor(add_68, add_72);  add_68 = add_72 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_75 = var_mean_13[0]
        getitem_76 = var_mean_13[1];  var_mean_13 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_75, 1e-05);  getitem_75 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_73, getitem_76);  getitem_76 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_13);  sub_16 = rsqrt_13 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg81_1);  mul_49 = arg81_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_50, arg82_1);  mul_50 = arg82_1 = None
        permute_54 = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        view_83 = torch.ops.aten.view.default(add_75, [64, 2048]);  add_75 = None
        mm_26 = torch.ops.aten.mm.default(view_83, permute_54);  view_83 = permute_54 = None
        view_84 = torch.ops.aten.view.default(mm_26, [2, 32, 8192]);  mm_26 = None
        add_76 = torch.ops.aten.add.Tensor(view_84, arg84_1);  view_84 = arg84_1 = None
        mul_51 = torch.ops.aten.mul.Tensor(add_76, 0.5)
        mul_52 = torch.ops.aten.mul.Tensor(add_76, 0.7071067811865476);  add_76 = None
        erf_6 = torch.ops.aten.erf.default(mul_52);  mul_52 = None
        add_77 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_51, add_77);  mul_51 = add_77 = None
        permute_55 = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        view_85 = torch.ops.aten.view.default(mul_53, [64, 8192]);  mul_53 = None
        mm_27 = torch.ops.aten.mm.default(view_85, permute_55);  view_85 = permute_55 = None
        view_86 = torch.ops.aten.view.default(mm_27, [2, 32, 2048]);  mm_27 = None
        add_78 = torch.ops.aten.add.Tensor(view_86, arg86_1);  view_86 = arg86_1 = None
        add_79 = torch.ops.aten.add.Tensor(add_73, add_78);  add_73 = add_78 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_79, [2], correction = 0, keepdim = True)
        getitem_77 = var_mean_14[0]
        getitem_78 = var_mean_14[1];  var_mean_14 = None
        add_80 = torch.ops.aten.add.Tensor(getitem_77, 1e-05);  getitem_77 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_79, getitem_78);  getitem_78 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_14);  sub_17 = rsqrt_14 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, arg87_1);  mul_54 = arg87_1 = None
        add_81 = torch.ops.aten.add.Tensor(mul_55, arg88_1);  mul_55 = arg88_1 = None
        permute_56 = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        view_87 = torch.ops.aten.view.default(add_81, [64, 2048]);  add_81 = None
        mm_28 = torch.ops.aten.mm.default(view_87, permute_56);  view_87 = permute_56 = None
        view_88 = torch.ops.aten.view.default(mm_28, [2, 32, 6144]);  mm_28 = None
        add_82 = torch.ops.aten.add.Tensor(view_88, arg90_1);  view_88 = arg90_1 = None
        view_89 = torch.ops.aten.view.default(add_82, [2, 32, -1, 64]);  add_82 = None
        view_90 = torch.ops.aten.view.default(view_89, [2, 32, 32, 3, 64]);  view_89 = None
        unbind_7 = torch.ops.aten.unbind.int(view_90, -2);  view_90 = None
        getitem_79 = unbind_7[0]
        getitem_80 = unbind_7[1]
        getitem_81 = unbind_7[2];  unbind_7 = None
        permute_57 = torch.ops.aten.permute.default(getitem_79, [0, 2, 1, 3]);  getitem_79 = None
        permute_58 = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None
        permute_59 = torch.ops.aten.permute.default(getitem_81, [0, 2, 1, 3]);  getitem_81 = None
        expand_11 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_57, permute_58, permute_59, expand_11, False, scale = 0.125);  permute_57 = permute_58 = permute_59 = expand_11 = None
        getitem_82 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_60 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_92 = torch.ops.aten.view.default(permute_60, [2, 32, -1]);  permute_60 = None
        permute_61 = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        view_93 = torch.ops.aten.view.default(view_92, [64, 2048]);  view_92 = None
        mm_29 = torch.ops.aten.mm.default(view_93, permute_61);  view_93 = permute_61 = None
        view_94 = torch.ops.aten.view.default(mm_29, [2, 32, 2048]);  mm_29 = None
        add_83 = torch.ops.aten.add.Tensor(view_94, arg92_1);  view_94 = arg92_1 = None
        add_84 = torch.ops.aten.add.Tensor(add_79, add_83);  add_79 = add_83 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_84, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_15[0]
        getitem_87 = var_mean_15[1];  var_mean_15 = None
        add_85 = torch.ops.aten.add.Tensor(getitem_86, 1e-05);  getitem_86 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_84, getitem_87);  getitem_87 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_15);  sub_18 = rsqrt_15 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg93_1);  mul_56 = arg93_1 = None
        add_86 = torch.ops.aten.add.Tensor(mul_57, arg94_1);  mul_57 = arg94_1 = None
        permute_62 = torch.ops.aten.permute.default(arg95_1, [1, 0]);  arg95_1 = None
        view_95 = torch.ops.aten.view.default(add_86, [64, 2048]);  add_86 = None
        mm_30 = torch.ops.aten.mm.default(view_95, permute_62);  view_95 = permute_62 = None
        view_96 = torch.ops.aten.view.default(mm_30, [2, 32, 8192]);  mm_30 = None
        add_87 = torch.ops.aten.add.Tensor(view_96, arg96_1);  view_96 = arg96_1 = None
        mul_58 = torch.ops.aten.mul.Tensor(add_87, 0.5)
        mul_59 = torch.ops.aten.mul.Tensor(add_87, 0.7071067811865476);  add_87 = None
        erf_7 = torch.ops.aten.erf.default(mul_59);  mul_59 = None
        add_88 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_58, add_88);  mul_58 = add_88 = None
        permute_63 = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        view_97 = torch.ops.aten.view.default(mul_60, [64, 8192]);  mul_60 = None
        mm_31 = torch.ops.aten.mm.default(view_97, permute_63);  view_97 = permute_63 = None
        view_98 = torch.ops.aten.view.default(mm_31, [2, 32, 2048]);  mm_31 = None
        add_89 = torch.ops.aten.add.Tensor(view_98, arg98_1);  view_98 = arg98_1 = None
        add_90 = torch.ops.aten.add.Tensor(add_84, add_89);  add_84 = add_89 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_90, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_16[0]
        getitem_89 = var_mean_16[1];  var_mean_16 = None
        add_91 = torch.ops.aten.add.Tensor(getitem_88, 1e-05);  getitem_88 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_90, getitem_89);  getitem_89 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_16);  sub_19 = rsqrt_16 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, arg99_1);  mul_61 = arg99_1 = None
        add_92 = torch.ops.aten.add.Tensor(mul_62, arg100_1);  mul_62 = arg100_1 = None
        permute_64 = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        view_99 = torch.ops.aten.view.default(add_92, [64, 2048]);  add_92 = None
        mm_32 = torch.ops.aten.mm.default(view_99, permute_64);  view_99 = permute_64 = None
        view_100 = torch.ops.aten.view.default(mm_32, [2, 32, 6144]);  mm_32 = None
        add_93 = torch.ops.aten.add.Tensor(view_100, arg102_1);  view_100 = arg102_1 = None
        view_101 = torch.ops.aten.view.default(add_93, [2, 32, -1, 64]);  add_93 = None
        view_102 = torch.ops.aten.view.default(view_101, [2, 32, 32, 3, 64]);  view_101 = None
        unbind_8 = torch.ops.aten.unbind.int(view_102, -2);  view_102 = None
        getitem_90 = unbind_8[0]
        getitem_91 = unbind_8[1]
        getitem_92 = unbind_8[2];  unbind_8 = None
        permute_65 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        permute_66 = torch.ops.aten.permute.default(getitem_91, [0, 2, 1, 3]);  getitem_91 = None
        permute_67 = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None
        expand_12 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_65, permute_66, permute_67, expand_12, False, scale = 0.125);  permute_65 = permute_66 = permute_67 = expand_12 = None
        getitem_93 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_68 = torch.ops.aten.permute.default(getitem_93, [0, 2, 1, 3]);  getitem_93 = None
        view_104 = torch.ops.aten.view.default(permute_68, [2, 32, -1]);  permute_68 = None
        permute_69 = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        view_105 = torch.ops.aten.view.default(view_104, [64, 2048]);  view_104 = None
        mm_33 = torch.ops.aten.mm.default(view_105, permute_69);  view_105 = permute_69 = None
        view_106 = torch.ops.aten.view.default(mm_33, [2, 32, 2048]);  mm_33 = None
        add_94 = torch.ops.aten.add.Tensor(view_106, arg104_1);  view_106 = arg104_1 = None
        add_95 = torch.ops.aten.add.Tensor(add_90, add_94);  add_90 = add_94 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_95, [2], correction = 0, keepdim = True)
        getitem_97 = var_mean_17[0]
        getitem_98 = var_mean_17[1];  var_mean_17 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_97, 1e-05);  getitem_97 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_95, getitem_98);  getitem_98 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_17);  sub_20 = rsqrt_17 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, arg105_1);  mul_63 = arg105_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_64, arg106_1);  mul_64 = arg106_1 = None
        permute_70 = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        view_107 = torch.ops.aten.view.default(add_97, [64, 2048]);  add_97 = None
        mm_34 = torch.ops.aten.mm.default(view_107, permute_70);  view_107 = permute_70 = None
        view_108 = torch.ops.aten.view.default(mm_34, [2, 32, 8192]);  mm_34 = None
        add_98 = torch.ops.aten.add.Tensor(view_108, arg108_1);  view_108 = arg108_1 = None
        mul_65 = torch.ops.aten.mul.Tensor(add_98, 0.5)
        mul_66 = torch.ops.aten.mul.Tensor(add_98, 0.7071067811865476);  add_98 = None
        erf_8 = torch.ops.aten.erf.default(mul_66);  mul_66 = None
        add_99 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_65, add_99);  mul_65 = add_99 = None
        permute_71 = torch.ops.aten.permute.default(arg109_1, [1, 0]);  arg109_1 = None
        view_109 = torch.ops.aten.view.default(mul_67, [64, 8192]);  mul_67 = None
        mm_35 = torch.ops.aten.mm.default(view_109, permute_71);  view_109 = permute_71 = None
        view_110 = torch.ops.aten.view.default(mm_35, [2, 32, 2048]);  mm_35 = None
        add_100 = torch.ops.aten.add.Tensor(view_110, arg110_1);  view_110 = arg110_1 = None
        add_101 = torch.ops.aten.add.Tensor(add_95, add_100);  add_95 = add_100 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_101, [2], correction = 0, keepdim = True)
        getitem_99 = var_mean_18[0]
        getitem_100 = var_mean_18[1];  var_mean_18 = None
        add_102 = torch.ops.aten.add.Tensor(getitem_99, 1e-05);  getitem_99 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_101, getitem_100);  getitem_100 = None
        mul_68 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_18);  sub_21 = rsqrt_18 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_68, arg111_1);  mul_68 = arg111_1 = None
        add_103 = torch.ops.aten.add.Tensor(mul_69, arg112_1);  mul_69 = arg112_1 = None
        permute_72 = torch.ops.aten.permute.default(arg113_1, [1, 0]);  arg113_1 = None
        view_111 = torch.ops.aten.view.default(add_103, [64, 2048]);  add_103 = None
        mm_36 = torch.ops.aten.mm.default(view_111, permute_72);  view_111 = permute_72 = None
        view_112 = torch.ops.aten.view.default(mm_36, [2, 32, 6144]);  mm_36 = None
        add_104 = torch.ops.aten.add.Tensor(view_112, arg114_1);  view_112 = arg114_1 = None
        view_113 = torch.ops.aten.view.default(add_104, [2, 32, -1, 64]);  add_104 = None
        view_114 = torch.ops.aten.view.default(view_113, [2, 32, 32, 3, 64]);  view_113 = None
        unbind_9 = torch.ops.aten.unbind.int(view_114, -2);  view_114 = None
        getitem_101 = unbind_9[0]
        getitem_102 = unbind_9[1]
        getitem_103 = unbind_9[2];  unbind_9 = None
        permute_73 = torch.ops.aten.permute.default(getitem_101, [0, 2, 1, 3]);  getitem_101 = None
        permute_74 = torch.ops.aten.permute.default(getitem_102, [0, 2, 1, 3]);  getitem_102 = None
        permute_75 = torch.ops.aten.permute.default(getitem_103, [0, 2, 1, 3]);  getitem_103 = None
        expand_13 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_73, permute_74, permute_75, expand_13, False, scale = 0.125);  permute_73 = permute_74 = permute_75 = expand_13 = None
        getitem_104 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_76 = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_116 = torch.ops.aten.view.default(permute_76, [2, 32, -1]);  permute_76 = None
        permute_77 = torch.ops.aten.permute.default(arg115_1, [1, 0]);  arg115_1 = None
        view_117 = torch.ops.aten.view.default(view_116, [64, 2048]);  view_116 = None
        mm_37 = torch.ops.aten.mm.default(view_117, permute_77);  view_117 = permute_77 = None
        view_118 = torch.ops.aten.view.default(mm_37, [2, 32, 2048]);  mm_37 = None
        add_105 = torch.ops.aten.add.Tensor(view_118, arg116_1);  view_118 = arg116_1 = None
        add_106 = torch.ops.aten.add.Tensor(add_101, add_105);  add_101 = add_105 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_106, [2], correction = 0, keepdim = True)
        getitem_108 = var_mean_19[0]
        getitem_109 = var_mean_19[1];  var_mean_19 = None
        add_107 = torch.ops.aten.add.Tensor(getitem_108, 1e-05);  getitem_108 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_106, getitem_109);  getitem_109 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_19);  sub_22 = rsqrt_19 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg117_1);  mul_70 = arg117_1 = None
        add_108 = torch.ops.aten.add.Tensor(mul_71, arg118_1);  mul_71 = arg118_1 = None
        permute_78 = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        view_119 = torch.ops.aten.view.default(add_108, [64, 2048]);  add_108 = None
        mm_38 = torch.ops.aten.mm.default(view_119, permute_78);  view_119 = permute_78 = None
        view_120 = torch.ops.aten.view.default(mm_38, [2, 32, 8192]);  mm_38 = None
        add_109 = torch.ops.aten.add.Tensor(view_120, arg120_1);  view_120 = arg120_1 = None
        mul_72 = torch.ops.aten.mul.Tensor(add_109, 0.5)
        mul_73 = torch.ops.aten.mul.Tensor(add_109, 0.7071067811865476);  add_109 = None
        erf_9 = torch.ops.aten.erf.default(mul_73);  mul_73 = None
        add_110 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_74 = torch.ops.aten.mul.Tensor(mul_72, add_110);  mul_72 = add_110 = None
        permute_79 = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        view_121 = torch.ops.aten.view.default(mul_74, [64, 8192]);  mul_74 = None
        mm_39 = torch.ops.aten.mm.default(view_121, permute_79);  view_121 = permute_79 = None
        view_122 = torch.ops.aten.view.default(mm_39, [2, 32, 2048]);  mm_39 = None
        add_111 = torch.ops.aten.add.Tensor(view_122, arg122_1);  view_122 = arg122_1 = None
        add_112 = torch.ops.aten.add.Tensor(add_106, add_111);  add_106 = add_111 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_112, [2], correction = 0, keepdim = True)
        getitem_110 = var_mean_20[0]
        getitem_111 = var_mean_20[1];  var_mean_20 = None
        add_113 = torch.ops.aten.add.Tensor(getitem_110, 1e-05);  getitem_110 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_112, getitem_111);  getitem_111 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_20);  sub_23 = rsqrt_20 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, arg123_1);  mul_75 = arg123_1 = None
        add_114 = torch.ops.aten.add.Tensor(mul_76, arg124_1);  mul_76 = arg124_1 = None
        permute_80 = torch.ops.aten.permute.default(arg125_1, [1, 0]);  arg125_1 = None
        view_123 = torch.ops.aten.view.default(add_114, [64, 2048]);  add_114 = None
        mm_40 = torch.ops.aten.mm.default(view_123, permute_80);  view_123 = permute_80 = None
        view_124 = torch.ops.aten.view.default(mm_40, [2, 32, 6144]);  mm_40 = None
        add_115 = torch.ops.aten.add.Tensor(view_124, arg126_1);  view_124 = arg126_1 = None
        view_125 = torch.ops.aten.view.default(add_115, [2, 32, -1, 64]);  add_115 = None
        view_126 = torch.ops.aten.view.default(view_125, [2, 32, 32, 3, 64]);  view_125 = None
        unbind_10 = torch.ops.aten.unbind.int(view_126, -2);  view_126 = None
        getitem_112 = unbind_10[0]
        getitem_113 = unbind_10[1]
        getitem_114 = unbind_10[2];  unbind_10 = None
        permute_81 = torch.ops.aten.permute.default(getitem_112, [0, 2, 1, 3]);  getitem_112 = None
        permute_82 = torch.ops.aten.permute.default(getitem_113, [0, 2, 1, 3]);  getitem_113 = None
        permute_83 = torch.ops.aten.permute.default(getitem_114, [0, 2, 1, 3]);  getitem_114 = None
        expand_14 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_81, permute_82, permute_83, expand_14, False, scale = 0.125);  permute_81 = permute_82 = permute_83 = expand_14 = None
        getitem_115 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_84 = torch.ops.aten.permute.default(getitem_115, [0, 2, 1, 3]);  getitem_115 = None
        view_128 = torch.ops.aten.view.default(permute_84, [2, 32, -1]);  permute_84 = None
        permute_85 = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        view_129 = torch.ops.aten.view.default(view_128, [64, 2048]);  view_128 = None
        mm_41 = torch.ops.aten.mm.default(view_129, permute_85);  view_129 = permute_85 = None
        view_130 = torch.ops.aten.view.default(mm_41, [2, 32, 2048]);  mm_41 = None
        add_116 = torch.ops.aten.add.Tensor(view_130, arg128_1);  view_130 = arg128_1 = None
        add_117 = torch.ops.aten.add.Tensor(add_112, add_116);  add_112 = add_116 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_117, [2], correction = 0, keepdim = True)
        getitem_119 = var_mean_21[0]
        getitem_120 = var_mean_21[1];  var_mean_21 = None
        add_118 = torch.ops.aten.add.Tensor(getitem_119, 1e-05);  getitem_119 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_117, getitem_120);  getitem_120 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_21);  sub_24 = rsqrt_21 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg129_1);  mul_77 = arg129_1 = None
        add_119 = torch.ops.aten.add.Tensor(mul_78, arg130_1);  mul_78 = arg130_1 = None
        permute_86 = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        view_131 = torch.ops.aten.view.default(add_119, [64, 2048]);  add_119 = None
        mm_42 = torch.ops.aten.mm.default(view_131, permute_86);  view_131 = permute_86 = None
        view_132 = torch.ops.aten.view.default(mm_42, [2, 32, 8192]);  mm_42 = None
        add_120 = torch.ops.aten.add.Tensor(view_132, arg132_1);  view_132 = arg132_1 = None
        mul_79 = torch.ops.aten.mul.Tensor(add_120, 0.5)
        mul_80 = torch.ops.aten.mul.Tensor(add_120, 0.7071067811865476);  add_120 = None
        erf_10 = torch.ops.aten.erf.default(mul_80);  mul_80 = None
        add_121 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_79, add_121);  mul_79 = add_121 = None
        permute_87 = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        view_133 = torch.ops.aten.view.default(mul_81, [64, 8192]);  mul_81 = None
        mm_43 = torch.ops.aten.mm.default(view_133, permute_87);  view_133 = permute_87 = None
        view_134 = torch.ops.aten.view.default(mm_43, [2, 32, 2048]);  mm_43 = None
        add_122 = torch.ops.aten.add.Tensor(view_134, arg134_1);  view_134 = arg134_1 = None
        add_123 = torch.ops.aten.add.Tensor(add_117, add_122);  add_117 = add_122 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_123, [2], correction = 0, keepdim = True)
        getitem_121 = var_mean_22[0]
        getitem_122 = var_mean_22[1];  var_mean_22 = None
        add_124 = torch.ops.aten.add.Tensor(getitem_121, 1e-05);  getitem_121 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        sub_25 = torch.ops.aten.sub.Tensor(add_123, getitem_122);  getitem_122 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_22);  sub_25 = rsqrt_22 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, arg135_1);  mul_82 = arg135_1 = None
        add_125 = torch.ops.aten.add.Tensor(mul_83, arg136_1);  mul_83 = arg136_1 = None
        permute_88 = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        view_135 = torch.ops.aten.view.default(add_125, [64, 2048]);  add_125 = None
        mm_44 = torch.ops.aten.mm.default(view_135, permute_88);  view_135 = permute_88 = None
        view_136 = torch.ops.aten.view.default(mm_44, [2, 32, 6144]);  mm_44 = None
        add_126 = torch.ops.aten.add.Tensor(view_136, arg138_1);  view_136 = arg138_1 = None
        view_137 = torch.ops.aten.view.default(add_126, [2, 32, -1, 64]);  add_126 = None
        view_138 = torch.ops.aten.view.default(view_137, [2, 32, 32, 3, 64]);  view_137 = None
        unbind_11 = torch.ops.aten.unbind.int(view_138, -2);  view_138 = None
        getitem_123 = unbind_11[0]
        getitem_124 = unbind_11[1]
        getitem_125 = unbind_11[2];  unbind_11 = None
        permute_89 = torch.ops.aten.permute.default(getitem_123, [0, 2, 1, 3]);  getitem_123 = None
        permute_90 = torch.ops.aten.permute.default(getitem_124, [0, 2, 1, 3]);  getitem_124 = None
        permute_91 = torch.ops.aten.permute.default(getitem_125, [0, 2, 1, 3]);  getitem_125 = None
        expand_15 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_89, permute_90, permute_91, expand_15, False, scale = 0.125);  permute_89 = permute_90 = permute_91 = expand_15 = None
        getitem_126 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_92 = torch.ops.aten.permute.default(getitem_126, [0, 2, 1, 3]);  getitem_126 = None
        view_140 = torch.ops.aten.view.default(permute_92, [2, 32, -1]);  permute_92 = None
        permute_93 = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        view_141 = torch.ops.aten.view.default(view_140, [64, 2048]);  view_140 = None
        mm_45 = torch.ops.aten.mm.default(view_141, permute_93);  view_141 = permute_93 = None
        view_142 = torch.ops.aten.view.default(mm_45, [2, 32, 2048]);  mm_45 = None
        add_127 = torch.ops.aten.add.Tensor(view_142, arg140_1);  view_142 = arg140_1 = None
        add_128 = torch.ops.aten.add.Tensor(add_123, add_127);  add_123 = add_127 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_128, [2], correction = 0, keepdim = True)
        getitem_130 = var_mean_23[0]
        getitem_131 = var_mean_23[1];  var_mean_23 = None
        add_129 = torch.ops.aten.add.Tensor(getitem_130, 1e-05);  getitem_130 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        sub_26 = torch.ops.aten.sub.Tensor(add_128, getitem_131);  getitem_131 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_23);  sub_26 = rsqrt_23 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, arg141_1);  mul_84 = arg141_1 = None
        add_130 = torch.ops.aten.add.Tensor(mul_85, arg142_1);  mul_85 = arg142_1 = None
        permute_94 = torch.ops.aten.permute.default(arg143_1, [1, 0]);  arg143_1 = None
        view_143 = torch.ops.aten.view.default(add_130, [64, 2048]);  add_130 = None
        mm_46 = torch.ops.aten.mm.default(view_143, permute_94);  view_143 = permute_94 = None
        view_144 = torch.ops.aten.view.default(mm_46, [2, 32, 8192]);  mm_46 = None
        add_131 = torch.ops.aten.add.Tensor(view_144, arg144_1);  view_144 = arg144_1 = None
        mul_86 = torch.ops.aten.mul.Tensor(add_131, 0.5)
        mul_87 = torch.ops.aten.mul.Tensor(add_131, 0.7071067811865476);  add_131 = None
        erf_11 = torch.ops.aten.erf.default(mul_87);  mul_87 = None
        add_132 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_88 = torch.ops.aten.mul.Tensor(mul_86, add_132);  mul_86 = add_132 = None
        permute_95 = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        view_145 = torch.ops.aten.view.default(mul_88, [64, 8192]);  mul_88 = None
        mm_47 = torch.ops.aten.mm.default(view_145, permute_95);  view_145 = permute_95 = None
        view_146 = torch.ops.aten.view.default(mm_47, [2, 32, 2048]);  mm_47 = None
        add_133 = torch.ops.aten.add.Tensor(view_146, arg146_1);  view_146 = arg146_1 = None
        add_134 = torch.ops.aten.add.Tensor(add_128, add_133);  add_128 = add_133 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_134, [2], correction = 0, keepdim = True)
        getitem_132 = var_mean_24[0]
        getitem_133 = var_mean_24[1];  var_mean_24 = None
        add_135 = torch.ops.aten.add.Tensor(getitem_132, 1e-05);  getitem_132 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_134, getitem_133);  getitem_133 = None
        mul_89 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_24);  sub_27 = rsqrt_24 = None
        mul_90 = torch.ops.aten.mul.Tensor(mul_89, arg147_1);  mul_89 = arg147_1 = None
        add_136 = torch.ops.aten.add.Tensor(mul_90, arg148_1);  mul_90 = arg148_1 = None
        permute_96 = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        view_147 = torch.ops.aten.view.default(add_136, [64, 2048]);  add_136 = None
        mm_48 = torch.ops.aten.mm.default(view_147, permute_96);  view_147 = permute_96 = None
        view_148 = torch.ops.aten.view.default(mm_48, [2, 32, 6144]);  mm_48 = None
        add_137 = torch.ops.aten.add.Tensor(view_148, arg150_1);  view_148 = arg150_1 = None
        view_149 = torch.ops.aten.view.default(add_137, [2, 32, -1, 64]);  add_137 = None
        view_150 = torch.ops.aten.view.default(view_149, [2, 32, 32, 3, 64]);  view_149 = None
        unbind_12 = torch.ops.aten.unbind.int(view_150, -2);  view_150 = None
        getitem_134 = unbind_12[0]
        getitem_135 = unbind_12[1]
        getitem_136 = unbind_12[2];  unbind_12 = None
        permute_97 = torch.ops.aten.permute.default(getitem_134, [0, 2, 1, 3]);  getitem_134 = None
        permute_98 = torch.ops.aten.permute.default(getitem_135, [0, 2, 1, 3]);  getitem_135 = None
        permute_99 = torch.ops.aten.permute.default(getitem_136, [0, 2, 1, 3]);  getitem_136 = None
        expand_16 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_97, permute_98, permute_99, expand_16, False, scale = 0.125);  permute_97 = permute_98 = permute_99 = expand_16 = None
        getitem_137 = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None
        permute_100 = torch.ops.aten.permute.default(getitem_137, [0, 2, 1, 3]);  getitem_137 = None
        view_152 = torch.ops.aten.view.default(permute_100, [2, 32, -1]);  permute_100 = None
        permute_101 = torch.ops.aten.permute.default(arg151_1, [1, 0]);  arg151_1 = None
        view_153 = torch.ops.aten.view.default(view_152, [64, 2048]);  view_152 = None
        mm_49 = torch.ops.aten.mm.default(view_153, permute_101);  view_153 = permute_101 = None
        view_154 = torch.ops.aten.view.default(mm_49, [2, 32, 2048]);  mm_49 = None
        add_138 = torch.ops.aten.add.Tensor(view_154, arg152_1);  view_154 = arg152_1 = None
        add_139 = torch.ops.aten.add.Tensor(add_134, add_138);  add_134 = add_138 = None
        var_mean_25 = torch.ops.aten.var_mean.correction(add_139, [2], correction = 0, keepdim = True)
        getitem_141 = var_mean_25[0]
        getitem_142 = var_mean_25[1];  var_mean_25 = None
        add_140 = torch.ops.aten.add.Tensor(getitem_141, 1e-05);  getitem_141 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_139, getitem_142);  getitem_142 = None
        mul_91 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_25);  sub_28 = rsqrt_25 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, arg153_1);  mul_91 = arg153_1 = None
        add_141 = torch.ops.aten.add.Tensor(mul_92, arg154_1);  mul_92 = arg154_1 = None
        permute_102 = torch.ops.aten.permute.default(arg155_1, [1, 0]);  arg155_1 = None
        view_155 = torch.ops.aten.view.default(add_141, [64, 2048]);  add_141 = None
        mm_50 = torch.ops.aten.mm.default(view_155, permute_102);  view_155 = permute_102 = None
        view_156 = torch.ops.aten.view.default(mm_50, [2, 32, 8192]);  mm_50 = None
        add_142 = torch.ops.aten.add.Tensor(view_156, arg156_1);  view_156 = arg156_1 = None
        mul_93 = torch.ops.aten.mul.Tensor(add_142, 0.5)
        mul_94 = torch.ops.aten.mul.Tensor(add_142, 0.7071067811865476);  add_142 = None
        erf_12 = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_143 = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_93, add_143);  mul_93 = add_143 = None
        permute_103 = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        view_157 = torch.ops.aten.view.default(mul_95, [64, 8192]);  mul_95 = None
        mm_51 = torch.ops.aten.mm.default(view_157, permute_103);  view_157 = permute_103 = None
        view_158 = torch.ops.aten.view.default(mm_51, [2, 32, 2048]);  mm_51 = None
        add_144 = torch.ops.aten.add.Tensor(view_158, arg158_1);  view_158 = arg158_1 = None
        add_145 = torch.ops.aten.add.Tensor(add_139, add_144);  add_139 = add_144 = None
        var_mean_26 = torch.ops.aten.var_mean.correction(add_145, [2], correction = 0, keepdim = True)
        getitem_143 = var_mean_26[0]
        getitem_144 = var_mean_26[1];  var_mean_26 = None
        add_146 = torch.ops.aten.add.Tensor(getitem_143, 1e-05);  getitem_143 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        sub_29 = torch.ops.aten.sub.Tensor(add_145, getitem_144);  getitem_144 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_26);  sub_29 = rsqrt_26 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg159_1);  mul_96 = arg159_1 = None
        add_147 = torch.ops.aten.add.Tensor(mul_97, arg160_1);  mul_97 = arg160_1 = None
        permute_104 = torch.ops.aten.permute.default(arg161_1, [1, 0]);  arg161_1 = None
        view_159 = torch.ops.aten.view.default(add_147, [64, 2048]);  add_147 = None
        mm_52 = torch.ops.aten.mm.default(view_159, permute_104);  view_159 = permute_104 = None
        view_160 = torch.ops.aten.view.default(mm_52, [2, 32, 6144]);  mm_52 = None
        add_148 = torch.ops.aten.add.Tensor(view_160, arg162_1);  view_160 = arg162_1 = None
        view_161 = torch.ops.aten.view.default(add_148, [2, 32, -1, 64]);  add_148 = None
        view_162 = torch.ops.aten.view.default(view_161, [2, 32, 32, 3, 64]);  view_161 = None
        unbind_13 = torch.ops.aten.unbind.int(view_162, -2);  view_162 = None
        getitem_145 = unbind_13[0]
        getitem_146 = unbind_13[1]
        getitem_147 = unbind_13[2];  unbind_13 = None
        permute_105 = torch.ops.aten.permute.default(getitem_145, [0, 2, 1, 3]);  getitem_145 = None
        permute_106 = torch.ops.aten.permute.default(getitem_146, [0, 2, 1, 3]);  getitem_146 = None
        permute_107 = torch.ops.aten.permute.default(getitem_147, [0, 2, 1, 3]);  getitem_147 = None
        expand_17 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_105, permute_106, permute_107, expand_17, False, scale = 0.125);  permute_105 = permute_106 = permute_107 = expand_17 = None
        getitem_148 = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None
        permute_108 = torch.ops.aten.permute.default(getitem_148, [0, 2, 1, 3]);  getitem_148 = None
        view_164 = torch.ops.aten.view.default(permute_108, [2, 32, -1]);  permute_108 = None
        permute_109 = torch.ops.aten.permute.default(arg163_1, [1, 0]);  arg163_1 = None
        view_165 = torch.ops.aten.view.default(view_164, [64, 2048]);  view_164 = None
        mm_53 = torch.ops.aten.mm.default(view_165, permute_109);  view_165 = permute_109 = None
        view_166 = torch.ops.aten.view.default(mm_53, [2, 32, 2048]);  mm_53 = None
        add_149 = torch.ops.aten.add.Tensor(view_166, arg164_1);  view_166 = arg164_1 = None
        add_150 = torch.ops.aten.add.Tensor(add_145, add_149);  add_145 = add_149 = None
        var_mean_27 = torch.ops.aten.var_mean.correction(add_150, [2], correction = 0, keepdim = True)
        getitem_152 = var_mean_27[0]
        getitem_153 = var_mean_27[1];  var_mean_27 = None
        add_151 = torch.ops.aten.add.Tensor(getitem_152, 1e-05);  getitem_152 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
        sub_30 = torch.ops.aten.sub.Tensor(add_150, getitem_153);  getitem_153 = None
        mul_98 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_27);  sub_30 = rsqrt_27 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_98, arg165_1);  mul_98 = arg165_1 = None
        add_152 = torch.ops.aten.add.Tensor(mul_99, arg166_1);  mul_99 = arg166_1 = None
        permute_110 = torch.ops.aten.permute.default(arg167_1, [1, 0]);  arg167_1 = None
        view_167 = torch.ops.aten.view.default(add_152, [64, 2048]);  add_152 = None
        mm_54 = torch.ops.aten.mm.default(view_167, permute_110);  view_167 = permute_110 = None
        view_168 = torch.ops.aten.view.default(mm_54, [2, 32, 8192]);  mm_54 = None
        add_153 = torch.ops.aten.add.Tensor(view_168, arg168_1);  view_168 = arg168_1 = None
        mul_100 = torch.ops.aten.mul.Tensor(add_153, 0.5)
        mul_101 = torch.ops.aten.mul.Tensor(add_153, 0.7071067811865476);  add_153 = None
        erf_13 = torch.ops.aten.erf.default(mul_101);  mul_101 = None
        add_154 = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_102 = torch.ops.aten.mul.Tensor(mul_100, add_154);  mul_100 = add_154 = None
        permute_111 = torch.ops.aten.permute.default(arg169_1, [1, 0]);  arg169_1 = None
        view_169 = torch.ops.aten.view.default(mul_102, [64, 8192]);  mul_102 = None
        mm_55 = torch.ops.aten.mm.default(view_169, permute_111);  view_169 = permute_111 = None
        view_170 = torch.ops.aten.view.default(mm_55, [2, 32, 2048]);  mm_55 = None
        add_155 = torch.ops.aten.add.Tensor(view_170, arg170_1);  view_170 = arg170_1 = None
        add_156 = torch.ops.aten.add.Tensor(add_150, add_155);  add_150 = add_155 = None
        var_mean_28 = torch.ops.aten.var_mean.correction(add_156, [2], correction = 0, keepdim = True)
        getitem_154 = var_mean_28[0]
        getitem_155 = var_mean_28[1];  var_mean_28 = None
        add_157 = torch.ops.aten.add.Tensor(getitem_154, 1e-05);  getitem_154 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        sub_31 = torch.ops.aten.sub.Tensor(add_156, getitem_155);  getitem_155 = None
        mul_103 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_28);  sub_31 = rsqrt_28 = None
        mul_104 = torch.ops.aten.mul.Tensor(mul_103, arg171_1);  mul_103 = arg171_1 = None
        add_158 = torch.ops.aten.add.Tensor(mul_104, arg172_1);  mul_104 = arg172_1 = None
        permute_112 = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        view_171 = torch.ops.aten.view.default(add_158, [64, 2048]);  add_158 = None
        mm_56 = torch.ops.aten.mm.default(view_171, permute_112);  view_171 = permute_112 = None
        view_172 = torch.ops.aten.view.default(mm_56, [2, 32, 6144]);  mm_56 = None
        add_159 = torch.ops.aten.add.Tensor(view_172, arg174_1);  view_172 = arg174_1 = None
        view_173 = torch.ops.aten.view.default(add_159, [2, 32, -1, 64]);  add_159 = None
        view_174 = torch.ops.aten.view.default(view_173, [2, 32, 32, 3, 64]);  view_173 = None
        unbind_14 = torch.ops.aten.unbind.int(view_174, -2);  view_174 = None
        getitem_156 = unbind_14[0]
        getitem_157 = unbind_14[1]
        getitem_158 = unbind_14[2];  unbind_14 = None
        permute_113 = torch.ops.aten.permute.default(getitem_156, [0, 2, 1, 3]);  getitem_156 = None
        permute_114 = torch.ops.aten.permute.default(getitem_157, [0, 2, 1, 3]);  getitem_157 = None
        permute_115 = torch.ops.aten.permute.default(getitem_158, [0, 2, 1, 3]);  getitem_158 = None
        expand_18 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_113, permute_114, permute_115, expand_18, False, scale = 0.125);  permute_113 = permute_114 = permute_115 = expand_18 = None
        getitem_159 = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None
        permute_116 = torch.ops.aten.permute.default(getitem_159, [0, 2, 1, 3]);  getitem_159 = None
        view_176 = torch.ops.aten.view.default(permute_116, [2, 32, -1]);  permute_116 = None
        permute_117 = torch.ops.aten.permute.default(arg175_1, [1, 0]);  arg175_1 = None
        view_177 = torch.ops.aten.view.default(view_176, [64, 2048]);  view_176 = None
        mm_57 = torch.ops.aten.mm.default(view_177, permute_117);  view_177 = permute_117 = None
        view_178 = torch.ops.aten.view.default(mm_57, [2, 32, 2048]);  mm_57 = None
        add_160 = torch.ops.aten.add.Tensor(view_178, arg176_1);  view_178 = arg176_1 = None
        add_161 = torch.ops.aten.add.Tensor(add_156, add_160);  add_156 = add_160 = None
        var_mean_29 = torch.ops.aten.var_mean.correction(add_161, [2], correction = 0, keepdim = True)
        getitem_163 = var_mean_29[0]
        getitem_164 = var_mean_29[1];  var_mean_29 = None
        add_162 = torch.ops.aten.add.Tensor(getitem_163, 1e-05);  getitem_163 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_162);  add_162 = None
        sub_32 = torch.ops.aten.sub.Tensor(add_161, getitem_164);  getitem_164 = None
        mul_105 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_29);  sub_32 = rsqrt_29 = None
        mul_106 = torch.ops.aten.mul.Tensor(mul_105, arg177_1);  mul_105 = arg177_1 = None
        add_163 = torch.ops.aten.add.Tensor(mul_106, arg178_1);  mul_106 = arg178_1 = None
        permute_118 = torch.ops.aten.permute.default(arg179_1, [1, 0]);  arg179_1 = None
        view_179 = torch.ops.aten.view.default(add_163, [64, 2048]);  add_163 = None
        mm_58 = torch.ops.aten.mm.default(view_179, permute_118);  view_179 = permute_118 = None
        view_180 = torch.ops.aten.view.default(mm_58, [2, 32, 8192]);  mm_58 = None
        add_164 = torch.ops.aten.add.Tensor(view_180, arg180_1);  view_180 = arg180_1 = None
        mul_107 = torch.ops.aten.mul.Tensor(add_164, 0.5)
        mul_108 = torch.ops.aten.mul.Tensor(add_164, 0.7071067811865476);  add_164 = None
        erf_14 = torch.ops.aten.erf.default(mul_108);  mul_108 = None
        add_165 = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_107, add_165);  mul_107 = add_165 = None
        permute_119 = torch.ops.aten.permute.default(arg181_1, [1, 0]);  arg181_1 = None
        view_181 = torch.ops.aten.view.default(mul_109, [64, 8192]);  mul_109 = None
        mm_59 = torch.ops.aten.mm.default(view_181, permute_119);  view_181 = permute_119 = None
        view_182 = torch.ops.aten.view.default(mm_59, [2, 32, 2048]);  mm_59 = None
        add_166 = torch.ops.aten.add.Tensor(view_182, arg182_1);  view_182 = arg182_1 = None
        add_167 = torch.ops.aten.add.Tensor(add_161, add_166);  add_161 = add_166 = None
        var_mean_30 = torch.ops.aten.var_mean.correction(add_167, [2], correction = 0, keepdim = True)
        getitem_165 = var_mean_30[0]
        getitem_166 = var_mean_30[1];  var_mean_30 = None
        add_168 = torch.ops.aten.add.Tensor(getitem_165, 1e-05);  getitem_165 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        sub_33 = torch.ops.aten.sub.Tensor(add_167, getitem_166);  getitem_166 = None
        mul_110 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_30);  sub_33 = rsqrt_30 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_110, arg183_1);  mul_110 = arg183_1 = None
        add_169 = torch.ops.aten.add.Tensor(mul_111, arg184_1);  mul_111 = arg184_1 = None
        permute_120 = torch.ops.aten.permute.default(arg185_1, [1, 0]);  arg185_1 = None
        view_183 = torch.ops.aten.view.default(add_169, [64, 2048]);  add_169 = None
        mm_60 = torch.ops.aten.mm.default(view_183, permute_120);  view_183 = permute_120 = None
        view_184 = torch.ops.aten.view.default(mm_60, [2, 32, 6144]);  mm_60 = None
        add_170 = torch.ops.aten.add.Tensor(view_184, arg186_1);  view_184 = arg186_1 = None
        view_185 = torch.ops.aten.view.default(add_170, [2, 32, -1, 64]);  add_170 = None
        view_186 = torch.ops.aten.view.default(view_185, [2, 32, 32, 3, 64]);  view_185 = None
        unbind_15 = torch.ops.aten.unbind.int(view_186, -2);  view_186 = None
        getitem_167 = unbind_15[0]
        getitem_168 = unbind_15[1]
        getitem_169 = unbind_15[2];  unbind_15 = None
        permute_121 = torch.ops.aten.permute.default(getitem_167, [0, 2, 1, 3]);  getitem_167 = None
        permute_122 = torch.ops.aten.permute.default(getitem_168, [0, 2, 1, 3]);  getitem_168 = None
        permute_123 = torch.ops.aten.permute.default(getitem_169, [0, 2, 1, 3]);  getitem_169 = None
        expand_19 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_121, permute_122, permute_123, expand_19, False, scale = 0.125);  permute_121 = permute_122 = permute_123 = expand_19 = None
        getitem_170 = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None
        permute_124 = torch.ops.aten.permute.default(getitem_170, [0, 2, 1, 3]);  getitem_170 = None
        view_188 = torch.ops.aten.view.default(permute_124, [2, 32, -1]);  permute_124 = None
        permute_125 = torch.ops.aten.permute.default(arg187_1, [1, 0]);  arg187_1 = None
        view_189 = torch.ops.aten.view.default(view_188, [64, 2048]);  view_188 = None
        mm_61 = torch.ops.aten.mm.default(view_189, permute_125);  view_189 = permute_125 = None
        view_190 = torch.ops.aten.view.default(mm_61, [2, 32, 2048]);  mm_61 = None
        add_171 = torch.ops.aten.add.Tensor(view_190, arg188_1);  view_190 = arg188_1 = None
        add_172 = torch.ops.aten.add.Tensor(add_167, add_171);  add_167 = add_171 = None
        var_mean_31 = torch.ops.aten.var_mean.correction(add_172, [2], correction = 0, keepdim = True)
        getitem_174 = var_mean_31[0]
        getitem_175 = var_mean_31[1];  var_mean_31 = None
        add_173 = torch.ops.aten.add.Tensor(getitem_174, 1e-05);  getitem_174 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_173);  add_173 = None
        sub_34 = torch.ops.aten.sub.Tensor(add_172, getitem_175);  getitem_175 = None
        mul_112 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_31);  sub_34 = rsqrt_31 = None
        mul_113 = torch.ops.aten.mul.Tensor(mul_112, arg189_1);  mul_112 = arg189_1 = None
        add_174 = torch.ops.aten.add.Tensor(mul_113, arg190_1);  mul_113 = arg190_1 = None
        permute_126 = torch.ops.aten.permute.default(arg191_1, [1, 0]);  arg191_1 = None
        view_191 = torch.ops.aten.view.default(add_174, [64, 2048]);  add_174 = None
        mm_62 = torch.ops.aten.mm.default(view_191, permute_126);  view_191 = permute_126 = None
        view_192 = torch.ops.aten.view.default(mm_62, [2, 32, 8192]);  mm_62 = None
        add_175 = torch.ops.aten.add.Tensor(view_192, arg192_1);  view_192 = arg192_1 = None
        mul_114 = torch.ops.aten.mul.Tensor(add_175, 0.5)
        mul_115 = torch.ops.aten.mul.Tensor(add_175, 0.7071067811865476);  add_175 = None
        erf_15 = torch.ops.aten.erf.default(mul_115);  mul_115 = None
        add_176 = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_114, add_176);  mul_114 = add_176 = None
        permute_127 = torch.ops.aten.permute.default(arg193_1, [1, 0]);  arg193_1 = None
        view_193 = torch.ops.aten.view.default(mul_116, [64, 8192]);  mul_116 = None
        mm_63 = torch.ops.aten.mm.default(view_193, permute_127);  view_193 = permute_127 = None
        view_194 = torch.ops.aten.view.default(mm_63, [2, 32, 2048]);  mm_63 = None
        add_177 = torch.ops.aten.add.Tensor(view_194, arg194_1);  view_194 = arg194_1 = None
        add_178 = torch.ops.aten.add.Tensor(add_172, add_177);  add_172 = add_177 = None
        var_mean_32 = torch.ops.aten.var_mean.correction(add_178, [2], correction = 0, keepdim = True)
        getitem_176 = var_mean_32[0]
        getitem_177 = var_mean_32[1];  var_mean_32 = None
        add_179 = torch.ops.aten.add.Tensor(getitem_176, 1e-05);  getitem_176 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_179);  add_179 = None
        sub_35 = torch.ops.aten.sub.Tensor(add_178, getitem_177);  getitem_177 = None
        mul_117 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_32);  sub_35 = rsqrt_32 = None
        mul_118 = torch.ops.aten.mul.Tensor(mul_117, arg195_1);  mul_117 = arg195_1 = None
        add_180 = torch.ops.aten.add.Tensor(mul_118, arg196_1);  mul_118 = arg196_1 = None
        permute_128 = torch.ops.aten.permute.default(arg197_1, [1, 0]);  arg197_1 = None
        view_195 = torch.ops.aten.view.default(add_180, [64, 2048]);  add_180 = None
        mm_64 = torch.ops.aten.mm.default(view_195, permute_128);  view_195 = permute_128 = None
        view_196 = torch.ops.aten.view.default(mm_64, [2, 32, 6144]);  mm_64 = None
        add_181 = torch.ops.aten.add.Tensor(view_196, arg198_1);  view_196 = arg198_1 = None
        view_197 = torch.ops.aten.view.default(add_181, [2, 32, -1, 64]);  add_181 = None
        view_198 = torch.ops.aten.view.default(view_197, [2, 32, 32, 3, 64]);  view_197 = None
        unbind_16 = torch.ops.aten.unbind.int(view_198, -2);  view_198 = None
        getitem_178 = unbind_16[0]
        getitem_179 = unbind_16[1]
        getitem_180 = unbind_16[2];  unbind_16 = None
        permute_129 = torch.ops.aten.permute.default(getitem_178, [0, 2, 1, 3]);  getitem_178 = None
        permute_130 = torch.ops.aten.permute.default(getitem_179, [0, 2, 1, 3]);  getitem_179 = None
        permute_131 = torch.ops.aten.permute.default(getitem_180, [0, 2, 1, 3]);  getitem_180 = None
        expand_20 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_129, permute_130, permute_131, expand_20, False, scale = 0.125);  permute_129 = permute_130 = permute_131 = expand_20 = None
        getitem_181 = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None
        permute_132 = torch.ops.aten.permute.default(getitem_181, [0, 2, 1, 3]);  getitem_181 = None
        view_200 = torch.ops.aten.view.default(permute_132, [2, 32, -1]);  permute_132 = None
        permute_133 = torch.ops.aten.permute.default(arg199_1, [1, 0]);  arg199_1 = None
        view_201 = torch.ops.aten.view.default(view_200, [64, 2048]);  view_200 = None
        mm_65 = torch.ops.aten.mm.default(view_201, permute_133);  view_201 = permute_133 = None
        view_202 = torch.ops.aten.view.default(mm_65, [2, 32, 2048]);  mm_65 = None
        add_182 = torch.ops.aten.add.Tensor(view_202, arg200_1);  view_202 = arg200_1 = None
        add_183 = torch.ops.aten.add.Tensor(add_178, add_182);  add_178 = add_182 = None
        var_mean_33 = torch.ops.aten.var_mean.correction(add_183, [2], correction = 0, keepdim = True)
        getitem_185 = var_mean_33[0]
        getitem_186 = var_mean_33[1];  var_mean_33 = None
        add_184 = torch.ops.aten.add.Tensor(getitem_185, 1e-05);  getitem_185 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_184);  add_184 = None
        sub_36 = torch.ops.aten.sub.Tensor(add_183, getitem_186);  getitem_186 = None
        mul_119 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_33);  sub_36 = rsqrt_33 = None
        mul_120 = torch.ops.aten.mul.Tensor(mul_119, arg201_1);  mul_119 = arg201_1 = None
        add_185 = torch.ops.aten.add.Tensor(mul_120, arg202_1);  mul_120 = arg202_1 = None
        permute_134 = torch.ops.aten.permute.default(arg203_1, [1, 0]);  arg203_1 = None
        view_203 = torch.ops.aten.view.default(add_185, [64, 2048]);  add_185 = None
        mm_66 = torch.ops.aten.mm.default(view_203, permute_134);  view_203 = permute_134 = None
        view_204 = torch.ops.aten.view.default(mm_66, [2, 32, 8192]);  mm_66 = None
        add_186 = torch.ops.aten.add.Tensor(view_204, arg204_1);  view_204 = arg204_1 = None
        mul_121 = torch.ops.aten.mul.Tensor(add_186, 0.5)
        mul_122 = torch.ops.aten.mul.Tensor(add_186, 0.7071067811865476);  add_186 = None
        erf_16 = torch.ops.aten.erf.default(mul_122);  mul_122 = None
        add_187 = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_121, add_187);  mul_121 = add_187 = None
        permute_135 = torch.ops.aten.permute.default(arg205_1, [1, 0]);  arg205_1 = None
        view_205 = torch.ops.aten.view.default(mul_123, [64, 8192]);  mul_123 = None
        mm_67 = torch.ops.aten.mm.default(view_205, permute_135);  view_205 = permute_135 = None
        view_206 = torch.ops.aten.view.default(mm_67, [2, 32, 2048]);  mm_67 = None
        add_188 = torch.ops.aten.add.Tensor(view_206, arg206_1);  view_206 = arg206_1 = None
        add_189 = torch.ops.aten.add.Tensor(add_183, add_188);  add_183 = add_188 = None
        var_mean_34 = torch.ops.aten.var_mean.correction(add_189, [2], correction = 0, keepdim = True)
        getitem_187 = var_mean_34[0]
        getitem_188 = var_mean_34[1];  var_mean_34 = None
        add_190 = torch.ops.aten.add.Tensor(getitem_187, 1e-05);  getitem_187 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_190);  add_190 = None
        sub_37 = torch.ops.aten.sub.Tensor(add_189, getitem_188);  getitem_188 = None
        mul_124 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_34);  sub_37 = rsqrt_34 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_124, arg207_1);  mul_124 = arg207_1 = None
        add_191 = torch.ops.aten.add.Tensor(mul_125, arg208_1);  mul_125 = arg208_1 = None
        permute_136 = torch.ops.aten.permute.default(arg209_1, [1, 0]);  arg209_1 = None
        view_207 = torch.ops.aten.view.default(add_191, [64, 2048]);  add_191 = None
        mm_68 = torch.ops.aten.mm.default(view_207, permute_136);  view_207 = permute_136 = None
        view_208 = torch.ops.aten.view.default(mm_68, [2, 32, 6144]);  mm_68 = None
        add_192 = torch.ops.aten.add.Tensor(view_208, arg210_1);  view_208 = arg210_1 = None
        view_209 = torch.ops.aten.view.default(add_192, [2, 32, -1, 64]);  add_192 = None
        view_210 = torch.ops.aten.view.default(view_209, [2, 32, 32, 3, 64]);  view_209 = None
        unbind_17 = torch.ops.aten.unbind.int(view_210, -2);  view_210 = None
        getitem_189 = unbind_17[0]
        getitem_190 = unbind_17[1]
        getitem_191 = unbind_17[2];  unbind_17 = None
        permute_137 = torch.ops.aten.permute.default(getitem_189, [0, 2, 1, 3]);  getitem_189 = None
        permute_138 = torch.ops.aten.permute.default(getitem_190, [0, 2, 1, 3]);  getitem_190 = None
        permute_139 = torch.ops.aten.permute.default(getitem_191, [0, 2, 1, 3]);  getitem_191 = None
        expand_21 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_137, permute_138, permute_139, expand_21, False, scale = 0.125);  permute_137 = permute_138 = permute_139 = expand_21 = None
        getitem_192 = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None
        permute_140 = torch.ops.aten.permute.default(getitem_192, [0, 2, 1, 3]);  getitem_192 = None
        view_212 = torch.ops.aten.view.default(permute_140, [2, 32, -1]);  permute_140 = None
        permute_141 = torch.ops.aten.permute.default(arg211_1, [1, 0]);  arg211_1 = None
        view_213 = torch.ops.aten.view.default(view_212, [64, 2048]);  view_212 = None
        mm_69 = torch.ops.aten.mm.default(view_213, permute_141);  view_213 = permute_141 = None
        view_214 = torch.ops.aten.view.default(mm_69, [2, 32, 2048]);  mm_69 = None
        add_193 = torch.ops.aten.add.Tensor(view_214, arg212_1);  view_214 = arg212_1 = None
        add_194 = torch.ops.aten.add.Tensor(add_189, add_193);  add_189 = add_193 = None
        var_mean_35 = torch.ops.aten.var_mean.correction(add_194, [2], correction = 0, keepdim = True)
        getitem_196 = var_mean_35[0]
        getitem_197 = var_mean_35[1];  var_mean_35 = None
        add_195 = torch.ops.aten.add.Tensor(getitem_196, 1e-05);  getitem_196 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        sub_38 = torch.ops.aten.sub.Tensor(add_194, getitem_197);  getitem_197 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_38, rsqrt_35);  sub_38 = rsqrt_35 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, arg213_1);  mul_126 = arg213_1 = None
        add_196 = torch.ops.aten.add.Tensor(mul_127, arg214_1);  mul_127 = arg214_1 = None
        permute_142 = torch.ops.aten.permute.default(arg215_1, [1, 0]);  arg215_1 = None
        view_215 = torch.ops.aten.view.default(add_196, [64, 2048]);  add_196 = None
        mm_70 = torch.ops.aten.mm.default(view_215, permute_142);  view_215 = permute_142 = None
        view_216 = torch.ops.aten.view.default(mm_70, [2, 32, 8192]);  mm_70 = None
        add_197 = torch.ops.aten.add.Tensor(view_216, arg216_1);  view_216 = arg216_1 = None
        mul_128 = torch.ops.aten.mul.Tensor(add_197, 0.5)
        mul_129 = torch.ops.aten.mul.Tensor(add_197, 0.7071067811865476);  add_197 = None
        erf_17 = torch.ops.aten.erf.default(mul_129);  mul_129 = None
        add_198 = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_130 = torch.ops.aten.mul.Tensor(mul_128, add_198);  mul_128 = add_198 = None
        permute_143 = torch.ops.aten.permute.default(arg217_1, [1, 0]);  arg217_1 = None
        view_217 = torch.ops.aten.view.default(mul_130, [64, 8192]);  mul_130 = None
        mm_71 = torch.ops.aten.mm.default(view_217, permute_143);  view_217 = permute_143 = None
        view_218 = torch.ops.aten.view.default(mm_71, [2, 32, 2048]);  mm_71 = None
        add_199 = torch.ops.aten.add.Tensor(view_218, arg218_1);  view_218 = arg218_1 = None
        add_200 = torch.ops.aten.add.Tensor(add_194, add_199);  add_194 = add_199 = None
        var_mean_36 = torch.ops.aten.var_mean.correction(add_200, [2], correction = 0, keepdim = True)
        getitem_198 = var_mean_36[0]
        getitem_199 = var_mean_36[1];  var_mean_36 = None
        add_201 = torch.ops.aten.add.Tensor(getitem_198, 1e-05);  getitem_198 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_201);  add_201 = None
        sub_39 = torch.ops.aten.sub.Tensor(add_200, getitem_199);  getitem_199 = None
        mul_131 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_36);  sub_39 = rsqrt_36 = None
        mul_132 = torch.ops.aten.mul.Tensor(mul_131, arg219_1);  mul_131 = arg219_1 = None
        add_202 = torch.ops.aten.add.Tensor(mul_132, arg220_1);  mul_132 = arg220_1 = None
        permute_144 = torch.ops.aten.permute.default(arg221_1, [1, 0]);  arg221_1 = None
        view_219 = torch.ops.aten.view.default(add_202, [64, 2048]);  add_202 = None
        mm_72 = torch.ops.aten.mm.default(view_219, permute_144);  view_219 = permute_144 = None
        view_220 = torch.ops.aten.view.default(mm_72, [2, 32, 6144]);  mm_72 = None
        add_203 = torch.ops.aten.add.Tensor(view_220, arg222_1);  view_220 = arg222_1 = None
        view_221 = torch.ops.aten.view.default(add_203, [2, 32, -1, 64]);  add_203 = None
        view_222 = torch.ops.aten.view.default(view_221, [2, 32, 32, 3, 64]);  view_221 = None
        unbind_18 = torch.ops.aten.unbind.int(view_222, -2);  view_222 = None
        getitem_200 = unbind_18[0]
        getitem_201 = unbind_18[1]
        getitem_202 = unbind_18[2];  unbind_18 = None
        permute_145 = torch.ops.aten.permute.default(getitem_200, [0, 2, 1, 3]);  getitem_200 = None
        permute_146 = torch.ops.aten.permute.default(getitem_201, [0, 2, 1, 3]);  getitem_201 = None
        permute_147 = torch.ops.aten.permute.default(getitem_202, [0, 2, 1, 3]);  getitem_202 = None
        expand_22 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_18 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_145, permute_146, permute_147, expand_22, False, scale = 0.125);  permute_145 = permute_146 = permute_147 = expand_22 = None
        getitem_203 = _scaled_dot_product_efficient_attention_18[0];  _scaled_dot_product_efficient_attention_18 = None
        permute_148 = torch.ops.aten.permute.default(getitem_203, [0, 2, 1, 3]);  getitem_203 = None
        view_224 = torch.ops.aten.view.default(permute_148, [2, 32, -1]);  permute_148 = None
        permute_149 = torch.ops.aten.permute.default(arg223_1, [1, 0]);  arg223_1 = None
        view_225 = torch.ops.aten.view.default(view_224, [64, 2048]);  view_224 = None
        mm_73 = torch.ops.aten.mm.default(view_225, permute_149);  view_225 = permute_149 = None
        view_226 = torch.ops.aten.view.default(mm_73, [2, 32, 2048]);  mm_73 = None
        add_204 = torch.ops.aten.add.Tensor(view_226, arg224_1);  view_226 = arg224_1 = None
        add_205 = torch.ops.aten.add.Tensor(add_200, add_204);  add_200 = add_204 = None
        var_mean_37 = torch.ops.aten.var_mean.correction(add_205, [2], correction = 0, keepdim = True)
        getitem_207 = var_mean_37[0]
        getitem_208 = var_mean_37[1];  var_mean_37 = None
        add_206 = torch.ops.aten.add.Tensor(getitem_207, 1e-05);  getitem_207 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_206);  add_206 = None
        sub_40 = torch.ops.aten.sub.Tensor(add_205, getitem_208);  getitem_208 = None
        mul_133 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_37);  sub_40 = rsqrt_37 = None
        mul_134 = torch.ops.aten.mul.Tensor(mul_133, arg225_1);  mul_133 = arg225_1 = None
        add_207 = torch.ops.aten.add.Tensor(mul_134, arg226_1);  mul_134 = arg226_1 = None
        permute_150 = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        view_227 = torch.ops.aten.view.default(add_207, [64, 2048]);  add_207 = None
        mm_74 = torch.ops.aten.mm.default(view_227, permute_150);  view_227 = permute_150 = None
        view_228 = torch.ops.aten.view.default(mm_74, [2, 32, 8192]);  mm_74 = None
        add_208 = torch.ops.aten.add.Tensor(view_228, arg228_1);  view_228 = arg228_1 = None
        mul_135 = torch.ops.aten.mul.Tensor(add_208, 0.5)
        mul_136 = torch.ops.aten.mul.Tensor(add_208, 0.7071067811865476);  add_208 = None
        erf_18 = torch.ops.aten.erf.default(mul_136);  mul_136 = None
        add_209 = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_137 = torch.ops.aten.mul.Tensor(mul_135, add_209);  mul_135 = add_209 = None
        permute_151 = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        view_229 = torch.ops.aten.view.default(mul_137, [64, 8192]);  mul_137 = None
        mm_75 = torch.ops.aten.mm.default(view_229, permute_151);  view_229 = permute_151 = None
        view_230 = torch.ops.aten.view.default(mm_75, [2, 32, 2048]);  mm_75 = None
        add_210 = torch.ops.aten.add.Tensor(view_230, arg230_1);  view_230 = arg230_1 = None
        add_211 = torch.ops.aten.add.Tensor(add_205, add_210);  add_205 = add_210 = None
        var_mean_38 = torch.ops.aten.var_mean.correction(add_211, [2], correction = 0, keepdim = True)
        getitem_209 = var_mean_38[0]
        getitem_210 = var_mean_38[1];  var_mean_38 = None
        add_212 = torch.ops.aten.add.Tensor(getitem_209, 1e-05);  getitem_209 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_212);  add_212 = None
        sub_41 = torch.ops.aten.sub.Tensor(add_211, getitem_210);  getitem_210 = None
        mul_138 = torch.ops.aten.mul.Tensor(sub_41, rsqrt_38);  sub_41 = rsqrt_38 = None
        mul_139 = torch.ops.aten.mul.Tensor(mul_138, arg231_1);  mul_138 = arg231_1 = None
        add_213 = torch.ops.aten.add.Tensor(mul_139, arg232_1);  mul_139 = arg232_1 = None
        permute_152 = torch.ops.aten.permute.default(arg233_1, [1, 0]);  arg233_1 = None
        view_231 = torch.ops.aten.view.default(add_213, [64, 2048]);  add_213 = None
        mm_76 = torch.ops.aten.mm.default(view_231, permute_152);  view_231 = permute_152 = None
        view_232 = torch.ops.aten.view.default(mm_76, [2, 32, 6144]);  mm_76 = None
        add_214 = torch.ops.aten.add.Tensor(view_232, arg234_1);  view_232 = arg234_1 = None
        view_233 = torch.ops.aten.view.default(add_214, [2, 32, -1, 64]);  add_214 = None
        view_234 = torch.ops.aten.view.default(view_233, [2, 32, 32, 3, 64]);  view_233 = None
        unbind_19 = torch.ops.aten.unbind.int(view_234, -2);  view_234 = None
        getitem_211 = unbind_19[0]
        getitem_212 = unbind_19[1]
        getitem_213 = unbind_19[2];  unbind_19 = None
        permute_153 = torch.ops.aten.permute.default(getitem_211, [0, 2, 1, 3]);  getitem_211 = None
        permute_154 = torch.ops.aten.permute.default(getitem_212, [0, 2, 1, 3]);  getitem_212 = None
        permute_155 = torch.ops.aten.permute.default(getitem_213, [0, 2, 1, 3]);  getitem_213 = None
        expand_23 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_153, permute_154, permute_155, expand_23, False, scale = 0.125);  permute_153 = permute_154 = permute_155 = expand_23 = None
        getitem_214 = _scaled_dot_product_efficient_attention_19[0];  _scaled_dot_product_efficient_attention_19 = None
        permute_156 = torch.ops.aten.permute.default(getitem_214, [0, 2, 1, 3]);  getitem_214 = None
        view_236 = torch.ops.aten.view.default(permute_156, [2, 32, -1]);  permute_156 = None
        permute_157 = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        view_237 = torch.ops.aten.view.default(view_236, [64, 2048]);  view_236 = None
        mm_77 = torch.ops.aten.mm.default(view_237, permute_157);  view_237 = permute_157 = None
        view_238 = torch.ops.aten.view.default(mm_77, [2, 32, 2048]);  mm_77 = None
        add_215 = torch.ops.aten.add.Tensor(view_238, arg236_1);  view_238 = arg236_1 = None
        add_216 = torch.ops.aten.add.Tensor(add_211, add_215);  add_211 = add_215 = None
        var_mean_39 = torch.ops.aten.var_mean.correction(add_216, [2], correction = 0, keepdim = True)
        getitem_218 = var_mean_39[0]
        getitem_219 = var_mean_39[1];  var_mean_39 = None
        add_217 = torch.ops.aten.add.Tensor(getitem_218, 1e-05);  getitem_218 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        sub_42 = torch.ops.aten.sub.Tensor(add_216, getitem_219);  getitem_219 = None
        mul_140 = torch.ops.aten.mul.Tensor(sub_42, rsqrt_39);  sub_42 = rsqrt_39 = None
        mul_141 = torch.ops.aten.mul.Tensor(mul_140, arg237_1);  mul_140 = arg237_1 = None
        add_218 = torch.ops.aten.add.Tensor(mul_141, arg238_1);  mul_141 = arg238_1 = None
        permute_158 = torch.ops.aten.permute.default(arg239_1, [1, 0]);  arg239_1 = None
        view_239 = torch.ops.aten.view.default(add_218, [64, 2048]);  add_218 = None
        mm_78 = torch.ops.aten.mm.default(view_239, permute_158);  view_239 = permute_158 = None
        view_240 = torch.ops.aten.view.default(mm_78, [2, 32, 8192]);  mm_78 = None
        add_219 = torch.ops.aten.add.Tensor(view_240, arg240_1);  view_240 = arg240_1 = None
        mul_142 = torch.ops.aten.mul.Tensor(add_219, 0.5)
        mul_143 = torch.ops.aten.mul.Tensor(add_219, 0.7071067811865476);  add_219 = None
        erf_19 = torch.ops.aten.erf.default(mul_143);  mul_143 = None
        add_220 = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_144 = torch.ops.aten.mul.Tensor(mul_142, add_220);  mul_142 = add_220 = None
        permute_159 = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        view_241 = torch.ops.aten.view.default(mul_144, [64, 8192]);  mul_144 = None
        mm_79 = torch.ops.aten.mm.default(view_241, permute_159);  view_241 = permute_159 = None
        view_242 = torch.ops.aten.view.default(mm_79, [2, 32, 2048]);  mm_79 = None
        add_221 = torch.ops.aten.add.Tensor(view_242, arg242_1);  view_242 = arg242_1 = None
        add_222 = torch.ops.aten.add.Tensor(add_216, add_221);  add_216 = add_221 = None
        var_mean_40 = torch.ops.aten.var_mean.correction(add_222, [2], correction = 0, keepdim = True)
        getitem_220 = var_mean_40[0]
        getitem_221 = var_mean_40[1];  var_mean_40 = None
        add_223 = torch.ops.aten.add.Tensor(getitem_220, 1e-05);  getitem_220 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_223);  add_223 = None
        sub_43 = torch.ops.aten.sub.Tensor(add_222, getitem_221);  getitem_221 = None
        mul_145 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_40);  sub_43 = rsqrt_40 = None
        mul_146 = torch.ops.aten.mul.Tensor(mul_145, arg243_1);  mul_145 = arg243_1 = None
        add_224 = torch.ops.aten.add.Tensor(mul_146, arg244_1);  mul_146 = arg244_1 = None
        permute_160 = torch.ops.aten.permute.default(arg245_1, [1, 0]);  arg245_1 = None
        view_243 = torch.ops.aten.view.default(add_224, [64, 2048]);  add_224 = None
        mm_80 = torch.ops.aten.mm.default(view_243, permute_160);  view_243 = permute_160 = None
        view_244 = torch.ops.aten.view.default(mm_80, [2, 32, 6144]);  mm_80 = None
        add_225 = torch.ops.aten.add.Tensor(view_244, arg246_1);  view_244 = arg246_1 = None
        view_245 = torch.ops.aten.view.default(add_225, [2, 32, -1, 64]);  add_225 = None
        view_246 = torch.ops.aten.view.default(view_245, [2, 32, 32, 3, 64]);  view_245 = None
        unbind_20 = torch.ops.aten.unbind.int(view_246, -2);  view_246 = None
        getitem_222 = unbind_20[0]
        getitem_223 = unbind_20[1]
        getitem_224 = unbind_20[2];  unbind_20 = None
        permute_161 = torch.ops.aten.permute.default(getitem_222, [0, 2, 1, 3]);  getitem_222 = None
        permute_162 = torch.ops.aten.permute.default(getitem_223, [0, 2, 1, 3]);  getitem_223 = None
        permute_163 = torch.ops.aten.permute.default(getitem_224, [0, 2, 1, 3]);  getitem_224 = None
        expand_24 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_161, permute_162, permute_163, expand_24, False, scale = 0.125);  permute_161 = permute_162 = permute_163 = expand_24 = None
        getitem_225 = _scaled_dot_product_efficient_attention_20[0];  _scaled_dot_product_efficient_attention_20 = None
        permute_164 = torch.ops.aten.permute.default(getitem_225, [0, 2, 1, 3]);  getitem_225 = None
        view_248 = torch.ops.aten.view.default(permute_164, [2, 32, -1]);  permute_164 = None
        permute_165 = torch.ops.aten.permute.default(arg247_1, [1, 0]);  arg247_1 = None
        view_249 = torch.ops.aten.view.default(view_248, [64, 2048]);  view_248 = None
        mm_81 = torch.ops.aten.mm.default(view_249, permute_165);  view_249 = permute_165 = None
        view_250 = torch.ops.aten.view.default(mm_81, [2, 32, 2048]);  mm_81 = None
        add_226 = torch.ops.aten.add.Tensor(view_250, arg248_1);  view_250 = arg248_1 = None
        add_227 = torch.ops.aten.add.Tensor(add_222, add_226);  add_222 = add_226 = None
        var_mean_41 = torch.ops.aten.var_mean.correction(add_227, [2], correction = 0, keepdim = True)
        getitem_229 = var_mean_41[0]
        getitem_230 = var_mean_41[1];  var_mean_41 = None
        add_228 = torch.ops.aten.add.Tensor(getitem_229, 1e-05);  getitem_229 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_228);  add_228 = None
        sub_44 = torch.ops.aten.sub.Tensor(add_227, getitem_230);  getitem_230 = None
        mul_147 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_41);  sub_44 = rsqrt_41 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_147, arg249_1);  mul_147 = arg249_1 = None
        add_229 = torch.ops.aten.add.Tensor(mul_148, arg250_1);  mul_148 = arg250_1 = None
        permute_166 = torch.ops.aten.permute.default(arg251_1, [1, 0]);  arg251_1 = None
        view_251 = torch.ops.aten.view.default(add_229, [64, 2048]);  add_229 = None
        mm_82 = torch.ops.aten.mm.default(view_251, permute_166);  view_251 = permute_166 = None
        view_252 = torch.ops.aten.view.default(mm_82, [2, 32, 8192]);  mm_82 = None
        add_230 = torch.ops.aten.add.Tensor(view_252, arg252_1);  view_252 = arg252_1 = None
        mul_149 = torch.ops.aten.mul.Tensor(add_230, 0.5)
        mul_150 = torch.ops.aten.mul.Tensor(add_230, 0.7071067811865476);  add_230 = None
        erf_20 = torch.ops.aten.erf.default(mul_150);  mul_150 = None
        add_231 = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_151 = torch.ops.aten.mul.Tensor(mul_149, add_231);  mul_149 = add_231 = None
        permute_167 = torch.ops.aten.permute.default(arg253_1, [1, 0]);  arg253_1 = None
        view_253 = torch.ops.aten.view.default(mul_151, [64, 8192]);  mul_151 = None
        mm_83 = torch.ops.aten.mm.default(view_253, permute_167);  view_253 = permute_167 = None
        view_254 = torch.ops.aten.view.default(mm_83, [2, 32, 2048]);  mm_83 = None
        add_232 = torch.ops.aten.add.Tensor(view_254, arg254_1);  view_254 = arg254_1 = None
        add_233 = torch.ops.aten.add.Tensor(add_227, add_232);  add_227 = add_232 = None
        var_mean_42 = torch.ops.aten.var_mean.correction(add_233, [2], correction = 0, keepdim = True)
        getitem_231 = var_mean_42[0]
        getitem_232 = var_mean_42[1];  var_mean_42 = None
        add_234 = torch.ops.aten.add.Tensor(getitem_231, 1e-05);  getitem_231 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_234);  add_234 = None
        sub_45 = torch.ops.aten.sub.Tensor(add_233, getitem_232);  getitem_232 = None
        mul_152 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_42);  sub_45 = rsqrt_42 = None
        mul_153 = torch.ops.aten.mul.Tensor(mul_152, arg255_1);  mul_152 = arg255_1 = None
        add_235 = torch.ops.aten.add.Tensor(mul_153, arg256_1);  mul_153 = arg256_1 = None
        permute_168 = torch.ops.aten.permute.default(arg257_1, [1, 0]);  arg257_1 = None
        view_255 = torch.ops.aten.view.default(add_235, [64, 2048]);  add_235 = None
        mm_84 = torch.ops.aten.mm.default(view_255, permute_168);  view_255 = permute_168 = None
        view_256 = torch.ops.aten.view.default(mm_84, [2, 32, 6144]);  mm_84 = None
        add_236 = torch.ops.aten.add.Tensor(view_256, arg258_1);  view_256 = arg258_1 = None
        view_257 = torch.ops.aten.view.default(add_236, [2, 32, -1, 64]);  add_236 = None
        view_258 = torch.ops.aten.view.default(view_257, [2, 32, 32, 3, 64]);  view_257 = None
        unbind_21 = torch.ops.aten.unbind.int(view_258, -2);  view_258 = None
        getitem_233 = unbind_21[0]
        getitem_234 = unbind_21[1]
        getitem_235 = unbind_21[2];  unbind_21 = None
        permute_169 = torch.ops.aten.permute.default(getitem_233, [0, 2, 1, 3]);  getitem_233 = None
        permute_170 = torch.ops.aten.permute.default(getitem_234, [0, 2, 1, 3]);  getitem_234 = None
        permute_171 = torch.ops.aten.permute.default(getitem_235, [0, 2, 1, 3]);  getitem_235 = None
        expand_25 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_21 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_169, permute_170, permute_171, expand_25, False, scale = 0.125);  permute_169 = permute_170 = permute_171 = expand_25 = None
        getitem_236 = _scaled_dot_product_efficient_attention_21[0];  _scaled_dot_product_efficient_attention_21 = None
        permute_172 = torch.ops.aten.permute.default(getitem_236, [0, 2, 1, 3]);  getitem_236 = None
        view_260 = torch.ops.aten.view.default(permute_172, [2, 32, -1]);  permute_172 = None
        permute_173 = torch.ops.aten.permute.default(arg259_1, [1, 0]);  arg259_1 = None
        view_261 = torch.ops.aten.view.default(view_260, [64, 2048]);  view_260 = None
        mm_85 = torch.ops.aten.mm.default(view_261, permute_173);  view_261 = permute_173 = None
        view_262 = torch.ops.aten.view.default(mm_85, [2, 32, 2048]);  mm_85 = None
        add_237 = torch.ops.aten.add.Tensor(view_262, arg260_1);  view_262 = arg260_1 = None
        add_238 = torch.ops.aten.add.Tensor(add_233, add_237);  add_233 = add_237 = None
        var_mean_43 = torch.ops.aten.var_mean.correction(add_238, [2], correction = 0, keepdim = True)
        getitem_240 = var_mean_43[0]
        getitem_241 = var_mean_43[1];  var_mean_43 = None
        add_239 = torch.ops.aten.add.Tensor(getitem_240, 1e-05);  getitem_240 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_239);  add_239 = None
        sub_46 = torch.ops.aten.sub.Tensor(add_238, getitem_241);  getitem_241 = None
        mul_154 = torch.ops.aten.mul.Tensor(sub_46, rsqrt_43);  sub_46 = rsqrt_43 = None
        mul_155 = torch.ops.aten.mul.Tensor(mul_154, arg261_1);  mul_154 = arg261_1 = None
        add_240 = torch.ops.aten.add.Tensor(mul_155, arg262_1);  mul_155 = arg262_1 = None
        permute_174 = torch.ops.aten.permute.default(arg263_1, [1, 0]);  arg263_1 = None
        view_263 = torch.ops.aten.view.default(add_240, [64, 2048]);  add_240 = None
        mm_86 = torch.ops.aten.mm.default(view_263, permute_174);  view_263 = permute_174 = None
        view_264 = torch.ops.aten.view.default(mm_86, [2, 32, 8192]);  mm_86 = None
        add_241 = torch.ops.aten.add.Tensor(view_264, arg264_1);  view_264 = arg264_1 = None
        mul_156 = torch.ops.aten.mul.Tensor(add_241, 0.5)
        mul_157 = torch.ops.aten.mul.Tensor(add_241, 0.7071067811865476);  add_241 = None
        erf_21 = torch.ops.aten.erf.default(mul_157);  mul_157 = None
        add_242 = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_158 = torch.ops.aten.mul.Tensor(mul_156, add_242);  mul_156 = add_242 = None
        permute_175 = torch.ops.aten.permute.default(arg265_1, [1, 0]);  arg265_1 = None
        view_265 = torch.ops.aten.view.default(mul_158, [64, 8192]);  mul_158 = None
        mm_87 = torch.ops.aten.mm.default(view_265, permute_175);  view_265 = permute_175 = None
        view_266 = torch.ops.aten.view.default(mm_87, [2, 32, 2048]);  mm_87 = None
        add_243 = torch.ops.aten.add.Tensor(view_266, arg266_1);  view_266 = arg266_1 = None
        add_244 = torch.ops.aten.add.Tensor(add_238, add_243);  add_238 = add_243 = None
        var_mean_44 = torch.ops.aten.var_mean.correction(add_244, [2], correction = 0, keepdim = True)
        getitem_242 = var_mean_44[0]
        getitem_243 = var_mean_44[1];  var_mean_44 = None
        add_245 = torch.ops.aten.add.Tensor(getitem_242, 1e-05);  getitem_242 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_245);  add_245 = None
        sub_47 = torch.ops.aten.sub.Tensor(add_244, getitem_243);  getitem_243 = None
        mul_159 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_44);  sub_47 = rsqrt_44 = None
        mul_160 = torch.ops.aten.mul.Tensor(mul_159, arg267_1);  mul_159 = arg267_1 = None
        add_246 = torch.ops.aten.add.Tensor(mul_160, arg268_1);  mul_160 = arg268_1 = None
        permute_176 = torch.ops.aten.permute.default(arg269_1, [1, 0]);  arg269_1 = None
        view_267 = torch.ops.aten.view.default(add_246, [64, 2048]);  add_246 = None
        mm_88 = torch.ops.aten.mm.default(view_267, permute_176);  view_267 = permute_176 = None
        view_268 = torch.ops.aten.view.default(mm_88, [2, 32, 6144]);  mm_88 = None
        add_247 = torch.ops.aten.add.Tensor(view_268, arg270_1);  view_268 = arg270_1 = None
        view_269 = torch.ops.aten.view.default(add_247, [2, 32, -1, 64]);  add_247 = None
        view_270 = torch.ops.aten.view.default(view_269, [2, 32, 32, 3, 64]);  view_269 = None
        unbind_22 = torch.ops.aten.unbind.int(view_270, -2);  view_270 = None
        getitem_244 = unbind_22[0]
        getitem_245 = unbind_22[1]
        getitem_246 = unbind_22[2];  unbind_22 = None
        permute_177 = torch.ops.aten.permute.default(getitem_244, [0, 2, 1, 3]);  getitem_244 = None
        permute_178 = torch.ops.aten.permute.default(getitem_245, [0, 2, 1, 3]);  getitem_245 = None
        permute_179 = torch.ops.aten.permute.default(getitem_246, [0, 2, 1, 3]);  getitem_246 = None
        expand_26 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32])
        _scaled_dot_product_efficient_attention_22 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_177, permute_178, permute_179, expand_26, False, scale = 0.125);  permute_177 = permute_178 = permute_179 = expand_26 = None
        getitem_247 = _scaled_dot_product_efficient_attention_22[0];  _scaled_dot_product_efficient_attention_22 = None
        permute_180 = torch.ops.aten.permute.default(getitem_247, [0, 2, 1, 3]);  getitem_247 = None
        view_272 = torch.ops.aten.view.default(permute_180, [2, 32, -1]);  permute_180 = None
        permute_181 = torch.ops.aten.permute.default(arg271_1, [1, 0]);  arg271_1 = None
        view_273 = torch.ops.aten.view.default(view_272, [64, 2048]);  view_272 = None
        mm_89 = torch.ops.aten.mm.default(view_273, permute_181);  view_273 = permute_181 = None
        view_274 = torch.ops.aten.view.default(mm_89, [2, 32, 2048]);  mm_89 = None
        add_248 = torch.ops.aten.add.Tensor(view_274, arg272_1);  view_274 = arg272_1 = None
        add_249 = torch.ops.aten.add.Tensor(add_244, add_248);  add_244 = add_248 = None
        var_mean_45 = torch.ops.aten.var_mean.correction(add_249, [2], correction = 0, keepdim = True)
        getitem_251 = var_mean_45[0]
        getitem_252 = var_mean_45[1];  var_mean_45 = None
        add_250 = torch.ops.aten.add.Tensor(getitem_251, 1e-05);  getitem_251 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_250);  add_250 = None
        sub_48 = torch.ops.aten.sub.Tensor(add_249, getitem_252);  getitem_252 = None
        mul_161 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_45);  sub_48 = rsqrt_45 = None
        mul_162 = torch.ops.aten.mul.Tensor(mul_161, arg273_1);  mul_161 = arg273_1 = None
        add_251 = torch.ops.aten.add.Tensor(mul_162, arg274_1);  mul_162 = arg274_1 = None
        permute_182 = torch.ops.aten.permute.default(arg275_1, [1, 0]);  arg275_1 = None
        view_275 = torch.ops.aten.view.default(add_251, [64, 2048]);  add_251 = None
        mm_90 = torch.ops.aten.mm.default(view_275, permute_182);  view_275 = permute_182 = None
        view_276 = torch.ops.aten.view.default(mm_90, [2, 32, 8192]);  mm_90 = None
        add_252 = torch.ops.aten.add.Tensor(view_276, arg276_1);  view_276 = arg276_1 = None
        mul_163 = torch.ops.aten.mul.Tensor(add_252, 0.5)
        mul_164 = torch.ops.aten.mul.Tensor(add_252, 0.7071067811865476);  add_252 = None
        erf_22 = torch.ops.aten.erf.default(mul_164);  mul_164 = None
        add_253 = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_163, add_253);  mul_163 = add_253 = None
        permute_183 = torch.ops.aten.permute.default(arg277_1, [1, 0]);  arg277_1 = None
        view_277 = torch.ops.aten.view.default(mul_165, [64, 8192]);  mul_165 = None
        mm_91 = torch.ops.aten.mm.default(view_277, permute_183);  view_277 = permute_183 = None
        view_278 = torch.ops.aten.view.default(mm_91, [2, 32, 2048]);  mm_91 = None
        add_254 = torch.ops.aten.add.Tensor(view_278, arg278_1);  view_278 = arg278_1 = None
        add_255 = torch.ops.aten.add.Tensor(add_249, add_254);  add_249 = add_254 = None
        var_mean_46 = torch.ops.aten.var_mean.correction(add_255, [2], correction = 0, keepdim = True)
        getitem_253 = var_mean_46[0]
        getitem_254 = var_mean_46[1];  var_mean_46 = None
        add_256 = torch.ops.aten.add.Tensor(getitem_253, 1e-05);  getitem_253 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_256);  add_256 = None
        sub_49 = torch.ops.aten.sub.Tensor(add_255, getitem_254);  getitem_254 = None
        mul_166 = torch.ops.aten.mul.Tensor(sub_49, rsqrt_46);  sub_49 = rsqrt_46 = None
        mul_167 = torch.ops.aten.mul.Tensor(mul_166, arg279_1);  mul_166 = arg279_1 = None
        add_257 = torch.ops.aten.add.Tensor(mul_167, arg280_1);  mul_167 = arg280_1 = None
        permute_184 = torch.ops.aten.permute.default(arg281_1, [1, 0]);  arg281_1 = None
        view_279 = torch.ops.aten.view.default(add_257, [64, 2048]);  add_257 = None
        mm_92 = torch.ops.aten.mm.default(view_279, permute_184);  view_279 = permute_184 = None
        view_280 = torch.ops.aten.view.default(mm_92, [2, 32, 6144]);  mm_92 = None
        add_258 = torch.ops.aten.add.Tensor(view_280, arg282_1);  view_280 = arg282_1 = None
        view_281 = torch.ops.aten.view.default(add_258, [2, 32, -1, 64]);  add_258 = None
        view_282 = torch.ops.aten.view.default(view_281, [2, 32, 32, 3, 64]);  view_281 = None
        unbind_23 = torch.ops.aten.unbind.int(view_282, -2);  view_282 = None
        getitem_255 = unbind_23[0]
        getitem_256 = unbind_23[1]
        getitem_257 = unbind_23[2];  unbind_23 = None
        permute_185 = torch.ops.aten.permute.default(getitem_255, [0, 2, 1, 3]);  getitem_255 = None
        permute_186 = torch.ops.aten.permute.default(getitem_256, [0, 2, 1, 3]);  getitem_256 = None
        permute_187 = torch.ops.aten.permute.default(getitem_257, [0, 2, 1, 3]);  getitem_257 = None
        expand_27 = torch.ops.aten.expand.default(where_1, [2, 32, 32, 32]);  where_1 = None
        _scaled_dot_product_efficient_attention_23 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_185, permute_186, permute_187, expand_27, False, scale = 0.125);  permute_185 = permute_186 = permute_187 = expand_27 = None
        getitem_258 = _scaled_dot_product_efficient_attention_23[0];  _scaled_dot_product_efficient_attention_23 = None
        permute_188 = torch.ops.aten.permute.default(getitem_258, [0, 2, 1, 3]);  getitem_258 = None
        view_284 = torch.ops.aten.view.default(permute_188, [2, 32, -1]);  permute_188 = None
        permute_189 = torch.ops.aten.permute.default(arg283_1, [1, 0]);  arg283_1 = None
        view_285 = torch.ops.aten.view.default(view_284, [64, 2048]);  view_284 = None
        mm_93 = torch.ops.aten.mm.default(view_285, permute_189);  view_285 = permute_189 = None
        view_286 = torch.ops.aten.view.default(mm_93, [2, 32, 2048]);  mm_93 = None
        add_259 = torch.ops.aten.add.Tensor(view_286, arg284_1);  view_286 = arg284_1 = None
        add_260 = torch.ops.aten.add.Tensor(add_255, add_259);  add_255 = add_259 = None
        var_mean_47 = torch.ops.aten.var_mean.correction(add_260, [2], correction = 0, keepdim = True)
        getitem_262 = var_mean_47[0]
        getitem_263 = var_mean_47[1];  var_mean_47 = None
        add_261 = torch.ops.aten.add.Tensor(getitem_262, 1e-05);  getitem_262 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_261);  add_261 = None
        sub_50 = torch.ops.aten.sub.Tensor(add_260, getitem_263);  getitem_263 = None
        mul_168 = torch.ops.aten.mul.Tensor(sub_50, rsqrt_47);  sub_50 = rsqrt_47 = None
        mul_169 = torch.ops.aten.mul.Tensor(mul_168, arg285_1);  mul_168 = arg285_1 = None
        add_262 = torch.ops.aten.add.Tensor(mul_169, arg286_1);  mul_169 = arg286_1 = None
        permute_190 = torch.ops.aten.permute.default(arg287_1, [1, 0]);  arg287_1 = None
        view_287 = torch.ops.aten.view.default(add_262, [64, 2048]);  add_262 = None
        mm_94 = torch.ops.aten.mm.default(view_287, permute_190);  view_287 = permute_190 = None
        view_288 = torch.ops.aten.view.default(mm_94, [2, 32, 8192]);  mm_94 = None
        add_263 = torch.ops.aten.add.Tensor(view_288, arg288_1);  view_288 = arg288_1 = None
        mul_170 = torch.ops.aten.mul.Tensor(add_263, 0.5)
        mul_171 = torch.ops.aten.mul.Tensor(add_263, 0.7071067811865476);  add_263 = None
        erf_23 = torch.ops.aten.erf.default(mul_171);  mul_171 = None
        add_264 = torch.ops.aten.add.Tensor(erf_23, 1);  erf_23 = None
        mul_172 = torch.ops.aten.mul.Tensor(mul_170, add_264);  mul_170 = add_264 = None
        permute_191 = torch.ops.aten.permute.default(arg289_1, [1, 0]);  arg289_1 = None
        view_289 = torch.ops.aten.view.default(mul_172, [64, 8192]);  mul_172 = None
        mm_95 = torch.ops.aten.mm.default(view_289, permute_191);  view_289 = permute_191 = None
        view_290 = torch.ops.aten.view.default(mm_95, [2, 32, 2048]);  mm_95 = None
        add_265 = torch.ops.aten.add.Tensor(view_290, arg290_1);  view_290 = arg290_1 = None
        add_266 = torch.ops.aten.add.Tensor(add_260, add_265);  add_260 = add_265 = None
        var_mean_48 = torch.ops.aten.var_mean.correction(add_266, [2], correction = 0, keepdim = True)
        getitem_264 = var_mean_48[0]
        getitem_265 = var_mean_48[1];  var_mean_48 = None
        add_267 = torch.ops.aten.add.Tensor(getitem_264, 1e-05);  getitem_264 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_267);  add_267 = None
        sub_51 = torch.ops.aten.sub.Tensor(add_266, getitem_265);  add_266 = getitem_265 = None
        mul_173 = torch.ops.aten.mul.Tensor(sub_51, rsqrt_48);  sub_51 = rsqrt_48 = None
        mul_174 = torch.ops.aten.mul.Tensor(mul_173, arg291_1);  mul_173 = arg291_1 = None
        add_268 = torch.ops.aten.add.Tensor(mul_174, arg292_1);  mul_174 = arg292_1 = None
        permute_192 = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        view_291 = torch.ops.aten.view.default(add_268, [64, 2048]);  add_268 = None
        mm_96 = torch.ops.aten.mm.default(view_291, permute_192);  view_291 = permute_192 = None
        view_292 = torch.ops.aten.view.default(mm_96, [2, 32, 50304]);  mm_96 = None
        return (view_292,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 412090368, device=device(type='cuda', index=0))
    reader.tensor(buf1, (50304, 2048), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf2, (32,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf3, (2048,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf4, (2048,), is_leaf=True)  # arg4_1
    buf5 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf5, (6144, 2048), is_leaf=True)  # arg5_1
    buf6 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf6, (6144,), is_leaf=True)  # arg6_1
    buf7 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf7, (2048, 2048), is_leaf=True)  # arg7_1
    buf8 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf8, (2048,), is_leaf=True)  # arg8_1
    buf9 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf9, (2048,), is_leaf=True)  # arg9_1
    buf10 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf10, (2048,), is_leaf=True)  # arg10_1
    buf11 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf11, (8192, 2048), is_leaf=True)  # arg11_1
    buf12 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf12, (8192,), is_leaf=True)  # arg12_1
    buf13 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf13, (2048, 8192), is_leaf=True)  # arg13_1
    buf14 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf14, (2048,), is_leaf=True)  # arg14_1
    buf15 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf15, (2048,), is_leaf=True)  # arg15_1
    buf16 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf16, (2048,), is_leaf=True)  # arg16_1
    buf17 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf17, (6144, 2048), is_leaf=True)  # arg17_1
    buf18 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf18, (6144,), is_leaf=True)  # arg18_1
    buf19 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf19, (2048, 2048), is_leaf=True)  # arg19_1
    buf20 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf20, (2048,), is_leaf=True)  # arg20_1
    buf21 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf21, (2048,), is_leaf=True)  # arg21_1
    buf22 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf22, (2048,), is_leaf=True)  # arg22_1
    buf23 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf23, (8192, 2048), is_leaf=True)  # arg23_1
    buf24 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf24, (8192,), is_leaf=True)  # arg24_1
    buf25 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf25, (2048, 8192), is_leaf=True)  # arg25_1
    buf26 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf26, (2048,), is_leaf=True)  # arg26_1
    buf27 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf27, (2048,), is_leaf=True)  # arg27_1
    buf28 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf28, (2048,), is_leaf=True)  # arg28_1
    buf29 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf29, (6144, 2048), is_leaf=True)  # arg29_1
    buf30 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf30, (6144,), is_leaf=True)  # arg30_1
    buf31 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf31, (2048, 2048), is_leaf=True)  # arg31_1
    buf32 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf32, (2048,), is_leaf=True)  # arg32_1
    buf33 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf33, (2048,), is_leaf=True)  # arg33_1
    buf34 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf34, (2048,), is_leaf=True)  # arg34_1
    buf35 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf35, (8192, 2048), is_leaf=True)  # arg35_1
    buf36 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf36, (8192,), is_leaf=True)  # arg36_1
    buf37 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf37, (2048, 8192), is_leaf=True)  # arg37_1
    buf38 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf38, (2048,), is_leaf=True)  # arg38_1
    buf39 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf39, (2048,), is_leaf=True)  # arg39_1
    buf40 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf40, (2048,), is_leaf=True)  # arg40_1
    buf41 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf41, (6144, 2048), is_leaf=True)  # arg41_1
    buf42 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf42, (6144,), is_leaf=True)  # arg42_1
    buf43 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf43, (2048, 2048), is_leaf=True)  # arg43_1
    buf44 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf44, (2048,), is_leaf=True)  # arg44_1
    buf45 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf45, (2048,), is_leaf=True)  # arg45_1
    buf46 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf46, (2048,), is_leaf=True)  # arg46_1
    buf47 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf47, (8192, 2048), is_leaf=True)  # arg47_1
    buf48 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf48, (8192,), is_leaf=True)  # arg48_1
    buf49 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf49, (2048, 8192), is_leaf=True)  # arg49_1
    buf50 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf50, (2048,), is_leaf=True)  # arg50_1
    buf51 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf51, (2048,), is_leaf=True)  # arg51_1
    buf52 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf52, (2048,), is_leaf=True)  # arg52_1
    buf53 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf53, (6144, 2048), is_leaf=True)  # arg53_1
    buf54 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf54, (6144,), is_leaf=True)  # arg54_1
    buf55 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf55, (2048, 2048), is_leaf=True)  # arg55_1
    buf56 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf56, (2048,), is_leaf=True)  # arg56_1
    buf57 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf57, (2048,), is_leaf=True)  # arg57_1
    buf58 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf58, (2048,), is_leaf=True)  # arg58_1
    buf59 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf59, (8192, 2048), is_leaf=True)  # arg59_1
    buf60 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf60, (8192,), is_leaf=True)  # arg60_1
    buf61 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf61, (2048, 8192), is_leaf=True)  # arg61_1
    buf62 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf62, (2048,), is_leaf=True)  # arg62_1
    buf63 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf63, (2048,), is_leaf=True)  # arg63_1
    buf64 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf64, (2048,), is_leaf=True)  # arg64_1
    buf65 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf65, (6144, 2048), is_leaf=True)  # arg65_1
    buf66 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf66, (6144,), is_leaf=True)  # arg66_1
    buf67 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf67, (2048, 2048), is_leaf=True)  # arg67_1
    buf68 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf68, (2048,), is_leaf=True)  # arg68_1
    buf69 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf69, (2048,), is_leaf=True)  # arg69_1
    buf70 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf70, (2048,), is_leaf=True)  # arg70_1
    buf71 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf71, (8192, 2048), is_leaf=True)  # arg71_1
    buf72 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf72, (8192,), is_leaf=True)  # arg72_1
    buf73 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf73, (2048, 8192), is_leaf=True)  # arg73_1
    buf74 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf74, (2048,), is_leaf=True)  # arg74_1
    buf75 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf75, (2048,), is_leaf=True)  # arg75_1
    buf76 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf76, (2048,), is_leaf=True)  # arg76_1
    buf77 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf77, (6144, 2048), is_leaf=True)  # arg77_1
    buf78 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf78, (6144,), is_leaf=True)  # arg78_1
    buf79 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf79, (2048, 2048), is_leaf=True)  # arg79_1
    buf80 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf80, (2048,), is_leaf=True)  # arg80_1
    buf81 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf81, (2048,), is_leaf=True)  # arg81_1
    buf82 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf82, (2048,), is_leaf=True)  # arg82_1
    buf83 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf83, (8192, 2048), is_leaf=True)  # arg83_1
    buf84 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf84, (8192,), is_leaf=True)  # arg84_1
    buf85 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf85, (2048, 8192), is_leaf=True)  # arg85_1
    buf86 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf86, (2048,), is_leaf=True)  # arg86_1
    buf87 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf87, (2048,), is_leaf=True)  # arg87_1
    buf88 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf88, (2048,), is_leaf=True)  # arg88_1
    buf89 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf89, (6144, 2048), is_leaf=True)  # arg89_1
    buf90 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf90, (6144,), is_leaf=True)  # arg90_1
    buf91 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf91, (2048, 2048), is_leaf=True)  # arg91_1
    buf92 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf92, (2048,), is_leaf=True)  # arg92_1
    buf93 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf93, (2048,), is_leaf=True)  # arg93_1
    buf94 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf94, (2048,), is_leaf=True)  # arg94_1
    buf95 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf95, (8192, 2048), is_leaf=True)  # arg95_1
    buf96 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf96, (8192,), is_leaf=True)  # arg96_1
    buf97 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf97, (2048, 8192), is_leaf=True)  # arg97_1
    buf98 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf98, (2048,), is_leaf=True)  # arg98_1
    buf99 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf99, (2048,), is_leaf=True)  # arg99_1
    buf100 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf100, (2048,), is_leaf=True)  # arg100_1
    buf101 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf101, (6144, 2048), is_leaf=True)  # arg101_1
    buf102 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf102, (6144,), is_leaf=True)  # arg102_1
    buf103 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf103, (2048, 2048), is_leaf=True)  # arg103_1
    buf104 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf104, (2048,), is_leaf=True)  # arg104_1
    buf105 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf105, (2048,), is_leaf=True)  # arg105_1
    buf106 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf106, (2048,), is_leaf=True)  # arg106_1
    buf107 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf107, (8192, 2048), is_leaf=True)  # arg107_1
    buf108 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf108, (8192,), is_leaf=True)  # arg108_1
    buf109 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf109, (2048, 8192), is_leaf=True)  # arg109_1
    buf110 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf110, (2048,), is_leaf=True)  # arg110_1
    buf111 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf111, (2048,), is_leaf=True)  # arg111_1
    buf112 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf112, (2048,), is_leaf=True)  # arg112_1
    buf113 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf113, (6144, 2048), is_leaf=True)  # arg113_1
    buf114 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf114, (6144,), is_leaf=True)  # arg114_1
    buf115 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf115, (2048, 2048), is_leaf=True)  # arg115_1
    buf116 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf116, (2048,), is_leaf=True)  # arg116_1
    buf117 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf117, (2048,), is_leaf=True)  # arg117_1
    buf118 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf118, (2048,), is_leaf=True)  # arg118_1
    buf119 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf119, (8192, 2048), is_leaf=True)  # arg119_1
    buf120 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf120, (8192,), is_leaf=True)  # arg120_1
    buf121 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf121, (2048, 8192), is_leaf=True)  # arg121_1
    buf122 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf122, (2048,), is_leaf=True)  # arg122_1
    buf123 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf123, (2048,), is_leaf=True)  # arg123_1
    buf124 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf124, (2048,), is_leaf=True)  # arg124_1
    buf125 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf125, (6144, 2048), is_leaf=True)  # arg125_1
    buf126 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf126, (6144,), is_leaf=True)  # arg126_1
    buf127 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf127, (2048, 2048), is_leaf=True)  # arg127_1
    buf128 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf128, (2048,), is_leaf=True)  # arg128_1
    buf129 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf129, (2048,), is_leaf=True)  # arg129_1
    buf130 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf130, (2048,), is_leaf=True)  # arg130_1
    buf131 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf131, (8192, 2048), is_leaf=True)  # arg131_1
    buf132 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf132, (8192,), is_leaf=True)  # arg132_1
    buf133 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf133, (2048, 8192), is_leaf=True)  # arg133_1
    buf134 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf134, (2048,), is_leaf=True)  # arg134_1
    buf135 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf135, (2048,), is_leaf=True)  # arg135_1
    buf136 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf136, (2048,), is_leaf=True)  # arg136_1
    buf137 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf137, (6144, 2048), is_leaf=True)  # arg137_1
    buf138 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf138, (6144,), is_leaf=True)  # arg138_1
    buf139 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf139, (2048, 2048), is_leaf=True)  # arg139_1
    buf140 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf140, (2048,), is_leaf=True)  # arg140_1
    buf141 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf141, (2048,), is_leaf=True)  # arg141_1
    buf142 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf142, (2048,), is_leaf=True)  # arg142_1
    buf143 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf143, (8192, 2048), is_leaf=True)  # arg143_1
    buf144 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf144, (8192,), is_leaf=True)  # arg144_1
    buf145 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf145, (2048, 8192), is_leaf=True)  # arg145_1
    buf146 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf146, (2048,), is_leaf=True)  # arg146_1
    buf147 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf147, (2048,), is_leaf=True)  # arg147_1
    buf148 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf148, (2048,), is_leaf=True)  # arg148_1
    buf149 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf149, (6144, 2048), is_leaf=True)  # arg149_1
    buf150 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf150, (6144,), is_leaf=True)  # arg150_1
    buf151 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf151, (2048, 2048), is_leaf=True)  # arg151_1
    buf152 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf152, (2048,), is_leaf=True)  # arg152_1
    buf153 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf153, (2048,), is_leaf=True)  # arg153_1
    buf154 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf154, (2048,), is_leaf=True)  # arg154_1
    buf155 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf155, (8192, 2048), is_leaf=True)  # arg155_1
    buf156 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf156, (8192,), is_leaf=True)  # arg156_1
    buf157 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf157, (2048, 8192), is_leaf=True)  # arg157_1
    buf158 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf158, (2048,), is_leaf=True)  # arg158_1
    buf159 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf159, (2048,), is_leaf=True)  # arg159_1
    buf160 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf160, (2048,), is_leaf=True)  # arg160_1
    buf161 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf161, (6144, 2048), is_leaf=True)  # arg161_1
    buf162 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf162, (6144,), is_leaf=True)  # arg162_1
    buf163 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf163, (2048, 2048), is_leaf=True)  # arg163_1
    buf164 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf164, (2048,), is_leaf=True)  # arg164_1
    buf165 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf165, (2048,), is_leaf=True)  # arg165_1
    buf166 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf166, (2048,), is_leaf=True)  # arg166_1
    buf167 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf167, (8192, 2048), is_leaf=True)  # arg167_1
    buf168 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf168, (8192,), is_leaf=True)  # arg168_1
    buf169 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf169, (2048, 8192), is_leaf=True)  # arg169_1
    buf170 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf170, (2048,), is_leaf=True)  # arg170_1
    buf171 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf171, (2048,), is_leaf=True)  # arg171_1
    buf172 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf172, (2048,), is_leaf=True)  # arg172_1
    buf173 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf173, (6144, 2048), is_leaf=True)  # arg173_1
    buf174 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf174, (6144,), is_leaf=True)  # arg174_1
    buf175 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf175, (2048, 2048), is_leaf=True)  # arg175_1
    buf176 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf176, (2048,), is_leaf=True)  # arg176_1
    buf177 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf177, (2048,), is_leaf=True)  # arg177_1
    buf178 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf178, (2048,), is_leaf=True)  # arg178_1
    buf179 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf179, (8192, 2048), is_leaf=True)  # arg179_1
    buf180 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf180, (8192,), is_leaf=True)  # arg180_1
    buf181 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf181, (2048, 8192), is_leaf=True)  # arg181_1
    buf182 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf182, (2048,), is_leaf=True)  # arg182_1
    buf183 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf183, (2048,), is_leaf=True)  # arg183_1
    buf184 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf184, (2048,), is_leaf=True)  # arg184_1
    buf185 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf185, (6144, 2048), is_leaf=True)  # arg185_1
    buf186 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf186, (6144,), is_leaf=True)  # arg186_1
    buf187 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf187, (2048, 2048), is_leaf=True)  # arg187_1
    buf188 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf188, (2048,), is_leaf=True)  # arg188_1
    buf189 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf189, (2048,), is_leaf=True)  # arg189_1
    buf190 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf190, (2048,), is_leaf=True)  # arg190_1
    buf191 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf191, (8192, 2048), is_leaf=True)  # arg191_1
    buf192 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf192, (8192,), is_leaf=True)  # arg192_1
    buf193 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf193, (2048, 8192), is_leaf=True)  # arg193_1
    buf194 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf194, (2048,), is_leaf=True)  # arg194_1
    buf195 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf195, (2048,), is_leaf=True)  # arg195_1
    buf196 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf196, (2048,), is_leaf=True)  # arg196_1
    buf197 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf197, (6144, 2048), is_leaf=True)  # arg197_1
    buf198 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf198, (6144,), is_leaf=True)  # arg198_1
    buf199 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf199, (2048, 2048), is_leaf=True)  # arg199_1
    buf200 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf200, (2048,), is_leaf=True)  # arg200_1
    buf201 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf201, (2048,), is_leaf=True)  # arg201_1
    buf202 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf202, (2048,), is_leaf=True)  # arg202_1
    buf203 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf203, (8192, 2048), is_leaf=True)  # arg203_1
    buf204 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf204, (8192,), is_leaf=True)  # arg204_1
    buf205 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf205, (2048, 8192), is_leaf=True)  # arg205_1
    buf206 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf206, (2048,), is_leaf=True)  # arg206_1
    buf207 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf207, (2048,), is_leaf=True)  # arg207_1
    buf208 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf208, (2048,), is_leaf=True)  # arg208_1
    buf209 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf209, (6144, 2048), is_leaf=True)  # arg209_1
    buf210 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf210, (6144,), is_leaf=True)  # arg210_1
    buf211 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf211, (2048, 2048), is_leaf=True)  # arg211_1
    buf212 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf212, (2048,), is_leaf=True)  # arg212_1
    buf213 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf213, (2048,), is_leaf=True)  # arg213_1
    buf214 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf214, (2048,), is_leaf=True)  # arg214_1
    buf215 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf215, (8192, 2048), is_leaf=True)  # arg215_1
    buf216 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf216, (8192,), is_leaf=True)  # arg216_1
    buf217 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf217, (2048, 8192), is_leaf=True)  # arg217_1
    buf218 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf218, (2048,), is_leaf=True)  # arg218_1
    buf219 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf219, (2048,), is_leaf=True)  # arg219_1
    buf220 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf220, (2048,), is_leaf=True)  # arg220_1
    buf221 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf221, (6144, 2048), is_leaf=True)  # arg221_1
    buf222 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf222, (6144,), is_leaf=True)  # arg222_1
    buf223 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf223, (2048, 2048), is_leaf=True)  # arg223_1
    buf224 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf224, (2048,), is_leaf=True)  # arg224_1
    buf225 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf225, (2048,), is_leaf=True)  # arg225_1
    buf226 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf226, (2048,), is_leaf=True)  # arg226_1
    buf227 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf227, (8192, 2048), is_leaf=True)  # arg227_1
    buf228 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf228, (8192,), is_leaf=True)  # arg228_1
    buf229 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf229, (2048, 8192), is_leaf=True)  # arg229_1
    buf230 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf230, (2048,), is_leaf=True)  # arg230_1
    buf231 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf231, (2048,), is_leaf=True)  # arg231_1
    buf232 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf232, (2048,), is_leaf=True)  # arg232_1
    buf233 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf233, (6144, 2048), is_leaf=True)  # arg233_1
    buf234 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf234, (6144,), is_leaf=True)  # arg234_1
    buf235 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf235, (2048, 2048), is_leaf=True)  # arg235_1
    buf236 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf236, (2048,), is_leaf=True)  # arg236_1
    buf237 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf237, (2048,), is_leaf=True)  # arg237_1
    buf238 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf238, (2048,), is_leaf=True)  # arg238_1
    buf239 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf239, (8192, 2048), is_leaf=True)  # arg239_1
    buf240 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf240, (8192,), is_leaf=True)  # arg240_1
    buf241 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf241, (2048, 8192), is_leaf=True)  # arg241_1
    buf242 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf242, (2048,), is_leaf=True)  # arg242_1
    buf243 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf243, (2048,), is_leaf=True)  # arg243_1
    buf244 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf244, (2048,), is_leaf=True)  # arg244_1
    buf245 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf245, (6144, 2048), is_leaf=True)  # arg245_1
    buf246 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf246, (6144,), is_leaf=True)  # arg246_1
    buf247 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf247, (2048, 2048), is_leaf=True)  # arg247_1
    buf248 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf248, (2048,), is_leaf=True)  # arg248_1
    buf249 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf249, (2048,), is_leaf=True)  # arg249_1
    buf250 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf250, (2048,), is_leaf=True)  # arg250_1
    buf251 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf251, (8192, 2048), is_leaf=True)  # arg251_1
    buf252 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf252, (8192,), is_leaf=True)  # arg252_1
    buf253 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf253, (2048, 8192), is_leaf=True)  # arg253_1
    buf254 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf254, (2048,), is_leaf=True)  # arg254_1
    buf255 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf255, (2048,), is_leaf=True)  # arg255_1
    buf256 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf256, (2048,), is_leaf=True)  # arg256_1
    buf257 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf257, (6144, 2048), is_leaf=True)  # arg257_1
    buf258 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf258, (6144,), is_leaf=True)  # arg258_1
    buf259 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf259, (2048, 2048), is_leaf=True)  # arg259_1
    buf260 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf260, (2048,), is_leaf=True)  # arg260_1
    buf261 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf261, (2048,), is_leaf=True)  # arg261_1
    buf262 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf262, (2048,), is_leaf=True)  # arg262_1
    buf263 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf263, (8192, 2048), is_leaf=True)  # arg263_1
    buf264 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf264, (8192,), is_leaf=True)  # arg264_1
    buf265 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf265, (2048, 8192), is_leaf=True)  # arg265_1
    buf266 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf266, (2048,), is_leaf=True)  # arg266_1
    buf267 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf267, (2048,), is_leaf=True)  # arg267_1
    buf268 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf268, (2048,), is_leaf=True)  # arg268_1
    buf269 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf269, (6144, 2048), is_leaf=True)  # arg269_1
    buf270 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf270, (6144,), is_leaf=True)  # arg270_1
    buf271 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf271, (2048, 2048), is_leaf=True)  # arg271_1
    buf272 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf272, (2048,), is_leaf=True)  # arg272_1
    buf273 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf273, (2048,), is_leaf=True)  # arg273_1
    buf274 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf274, (2048,), is_leaf=True)  # arg274_1
    buf275 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf275, (8192, 2048), is_leaf=True)  # arg275_1
    buf276 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf276, (8192,), is_leaf=True)  # arg276_1
    buf277 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf277, (2048, 8192), is_leaf=True)  # arg277_1
    buf278 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf278, (2048,), is_leaf=True)  # arg278_1
    buf279 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf279, (2048,), is_leaf=True)  # arg279_1
    buf280 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf280, (2048,), is_leaf=True)  # arg280_1
    buf281 = reader.storage(None, 50331648, device=device(type='cuda', index=0))
    reader.tensor(buf281, (6144, 2048), is_leaf=True)  # arg281_1
    buf282 = reader.storage(None, 24576, device=device(type='cuda', index=0))
    reader.tensor(buf282, (6144,), is_leaf=True)  # arg282_1
    buf283 = reader.storage(None, 16777216, device=device(type='cuda', index=0))
    reader.tensor(buf283, (2048, 2048), is_leaf=True)  # arg283_1
    buf284 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf284, (2048,), is_leaf=True)  # arg284_1
    buf285 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf285, (2048,), is_leaf=True)  # arg285_1
    buf286 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf286, (2048,), is_leaf=True)  # arg286_1
    buf287 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf287, (8192, 2048), is_leaf=True)  # arg287_1
    buf288 = reader.storage(None, 32768, device=device(type='cuda', index=0))
    reader.tensor(buf288, (8192,), is_leaf=True)  # arg288_1
    buf289 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf289, (2048, 8192), is_leaf=True)  # arg289_1
    buf290 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf290, (2048,), is_leaf=True)  # arg290_1
    buf291 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf291, (2048,), is_leaf=True)  # arg291_1
    buf292 = reader.storage(None, 8192, device=device(type='cuda', index=0))
    reader.tensor(buf292, (2048,), is_leaf=True)  # arg292_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
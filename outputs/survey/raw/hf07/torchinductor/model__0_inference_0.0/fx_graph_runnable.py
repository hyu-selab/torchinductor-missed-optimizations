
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
torch._inductor.config.freezing = True
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf07'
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
        self.register_buffer('_frozen_param76', torch.randn([768, 50257], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([50257, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([1024, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param2 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param5 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param7 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param8 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param9 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param11 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param17 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param21 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param23 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param24 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param25 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param26 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param27 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param33 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param37 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param38 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param39 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param40 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param41 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param43 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param49 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param53 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param54 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param55 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param56 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param57 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param58 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param59 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param63 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param65 = torch.nn.Parameter(torch.randn([768, 2304], dtype=torch.float32, device="cuda:0"))
        self._frozen_param66 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([768, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param70 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param71 = torch.nn.Parameter(torch.randn([768, 3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param72 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param73 = torch.nn.Parameter(torch.randn([3072, 768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param74 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param75 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg76_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg2_1 = self._frozen_param2
        arg3_1 = self._frozen_param3
        arg4_1 = self._frozen_param4
        arg5_1 = self._frozen_param5
        arg6_1 = self._frozen_param6
        arg7_1 = self._frozen_param7
        arg8_1 = self._frozen_param8
        arg9_1 = self._frozen_param9
        arg10_1 = self._frozen_param10
        arg11_1 = self._frozen_param11
        arg12_1 = self._frozen_param12
        arg13_1 = self._frozen_param13
        arg14_1 = self._frozen_param14
        arg15_1 = self._frozen_param15
        arg16_1 = self._frozen_param16
        arg17_1 = self._frozen_param17
        arg18_1 = self._frozen_param18
        arg19_1 = self._frozen_param19
        arg20_1 = self._frozen_param20
        arg21_1 = self._frozen_param21
        arg22_1 = self._frozen_param22
        arg23_1 = self._frozen_param23
        arg24_1 = self._frozen_param24
        arg25_1 = self._frozen_param25
        arg26_1 = self._frozen_param26
        arg27_1 = self._frozen_param27
        arg28_1 = self._frozen_param28
        arg29_1 = self._frozen_param29
        arg30_1 = self._frozen_param30
        arg31_1 = self._frozen_param31
        arg32_1 = self._frozen_param32
        arg33_1 = self._frozen_param33
        arg34_1 = self._frozen_param34
        arg35_1 = self._frozen_param35
        arg36_1 = self._frozen_param36
        arg37_1 = self._frozen_param37
        arg38_1 = self._frozen_param38
        arg39_1 = self._frozen_param39
        arg40_1 = self._frozen_param40
        arg41_1 = self._frozen_param41
        arg42_1 = self._frozen_param42
        arg43_1 = self._frozen_param43
        arg44_1 = self._frozen_param44
        arg45_1 = self._frozen_param45
        arg46_1 = self._frozen_param46
        arg47_1 = self._frozen_param47
        arg48_1 = self._frozen_param48
        arg49_1 = self._frozen_param49
        arg50_1 = self._frozen_param50
        arg51_1 = self._frozen_param51
        arg52_1 = self._frozen_param52
        arg53_1 = self._frozen_param53
        arg54_1 = self._frozen_param54
        arg55_1 = self._frozen_param55
        arg56_1 = self._frozen_param56
        arg57_1 = self._frozen_param57
        arg58_1 = self._frozen_param58
        arg59_1 = self._frozen_param59
        arg60_1 = self._frozen_param60
        arg61_1 = self._frozen_param61
        arg62_1 = self._frozen_param62
        arg63_1 = self._frozen_param63
        arg64_1 = self._frozen_param64
        arg65_1 = self._frozen_param65
        arg66_1 = self._frozen_param66
        arg67_1 = self._frozen_param67
        arg68_1 = self._frozen_param68
        arg69_1 = self._frozen_param69
        arg70_1 = self._frozen_param70
        arg71_1 = self._frozen_param71
        arg72_1 = self._frozen_param72
        arg73_1 = self._frozen_param73
        arg74_1 = self._frozen_param74
        arg75_1 = self._frozen_param75
        embedding = torch.ops.aten.embedding.default(arg0_1, arg76_1);  arg0_1 = arg76_1 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        embedding_1 = torch.ops.aten.embedding.default(arg1_1, unsqueeze);  arg1_1 = None
        add_1 = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        expand = torch.ops.aten.expand.default(unsqueeze, [2, -1])
        slice_1 = torch.ops.aten.slice.Tensor(expand, 1, 0, 1)
        sub = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None
        cat = torch.ops.aten.cat.default([sub, expand], -1);  sub = None
        slice_2 = torch.ops.aten.slice.Tensor(cat, -1, 0, 32)
        slice_3 = torch.ops.aten.slice.Tensor(cat, -1, 1, 33);  cat = None
        sub_1 = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None
        ne = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum = torch.ops.aten.cumsum.default(ne, -1);  ne = None
        iota_1 = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(iota_1, 1);  iota_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze, 1);  unsqueeze = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(unsqueeze_5, 3)
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_5, 2);  unsqueeze_5 = None
        full_default = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_6])
        index_1 = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_9]);  expand = None
        le = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default, le);  full_default = le = None
        index_2 = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_6]);  unsqueeze_6 = None
        index_3 = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_9]);  cumsum = unsqueeze_3 = unsqueeze_9 = None
        eq = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None
        expand_2 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_4 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_1, getitem_1);  getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg2_1);  mul = arg2_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_1, arg3_1);  mul_1 = arg3_1 = None
        view_1 = torch.ops.aten.reshape.default(add_5, [-1, 768]);  add_5 = None
        addmm = torch.ops.aten.addmm.default(arg4_1, view_1, arg5_1);  arg4_1 = view_1 = arg5_1 = None
        view_2 = torch.ops.aten.reshape.default(addmm, [2, 32, 2304]);  addmm = None
        split = torch.ops.aten.split.Tensor(view_2, 768, 2);  view_2 = None
        getitem_2 = split[0]
        getitem_3 = split[1]
        getitem_4 = split[2];  split = None
        view_3 = torch.ops.aten.reshape.default(getitem_3, [2, 32, -1, 64]);  getitem_3 = None
        permute = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        view_4 = torch.ops.aten.reshape.default(getitem_4, [2, 32, -1, 64]);  getitem_4 = None
        permute_1 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        view_5 = torch.ops.aten.reshape.default(getitem_2, [2, 32, -1, 64]);  getitem_2 = None
        permute_2 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        full_default_1 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_2, full_default_1);  expand_2 = full_default_2 = full_default_1 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 12, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, permute, permute_1, expand_3, False, scale = 0.125);  permute_2 = permute = permute_1 = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_3 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_7 = torch.ops.aten.reshape.default(permute_3, [2, 32, -1]);  permute_3 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [-1, 768]);  view_7 = None
        addmm_1 = torch.ops.aten.addmm.default(arg6_1, view_8, arg7_1);  arg6_1 = view_8 = arg7_1 = None
        view_9 = torch.ops.aten.reshape.default(addmm_1, [2, 32, 768]);  addmm_1 = None
        add_6 = torch.ops.aten.add.Tensor(view_9, add_1);  view_9 = add_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_9 = var_mean_1[0]
        getitem_10 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_6, getitem_10);  getitem_10 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_1);  sub_3 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg8_1);  mul_2 = arg8_1 = None
        add_8 = torch.ops.aten.add.Tensor(mul_3, arg9_1);  mul_3 = arg9_1 = None
        view_10 = torch.ops.aten.reshape.default(add_8, [-1, 768]);  add_8 = None
        addmm_2 = torch.ops.aten.addmm.default(arg10_1, view_10, arg11_1);  arg10_1 = view_10 = arg11_1 = None
        view_11 = torch.ops.aten.reshape.default(addmm_2, [2, 32, 3072]);  addmm_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_11, 0.5)
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(view_11, 3.0)
        mul_5 = torch.ops.aten.mul.Tensor(pow_1, 0.044715);  pow_1 = None
        add_9 = torch.ops.aten.add.Tensor(view_11, mul_5);  view_11 = mul_5 = None
        mul_6 = torch.ops.aten.mul.Tensor(add_9, 0.7978845608028654);  add_9 = None
        tanh = torch.ops.aten.tanh.default(mul_6);  mul_6 = None
        add_10 = torch.ops.aten.add.Tensor(tanh, 1.0);  tanh = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_4, add_10);  mul_4 = add_10 = None
        view_12 = torch.ops.aten.reshape.default(mul_7, [-1, 3072]);  mul_7 = None
        addmm_3 = torch.ops.aten.addmm.default(arg12_1, view_12, arg13_1);  arg12_1 = view_12 = arg13_1 = None
        view_13 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 768]);  addmm_3 = None
        add_11 = torch.ops.aten.add.Tensor(add_6, view_13);  add_6 = view_13 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_11, getitem_12);  getitem_12 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg14_1);  mul_8 = arg14_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_9, arg15_1);  mul_9 = arg15_1 = None
        view_14 = torch.ops.aten.reshape.default(add_13, [-1, 768]);  add_13 = None
        addmm_4 = torch.ops.aten.addmm.default(arg16_1, view_14, arg17_1);  arg16_1 = view_14 = arg17_1 = None
        view_15 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 2304]);  addmm_4 = None
        split_1 = torch.ops.aten.split.Tensor(view_15, 768, 2);  view_15 = None
        getitem_13 = split_1[0]
        getitem_14 = split_1[1]
        getitem_15 = split_1[2];  split_1 = None
        view_16 = torch.ops.aten.reshape.default(getitem_14, [2, 32, -1, 64]);  getitem_14 = None
        permute_4 = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3]);  view_16 = None
        view_17 = torch.ops.aten.reshape.default(getitem_15, [2, 32, -1, 64]);  getitem_15 = None
        permute_5 = torch.ops.aten.permute.default(view_17, [0, 2, 1, 3]);  view_17 = None
        view_18 = torch.ops.aten.reshape.default(getitem_13, [2, 32, -1, 64]);  getitem_13 = None
        permute_6 = torch.ops.aten.permute.default(view_18, [0, 2, 1, 3]);  view_18 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_6, permute_4, permute_5, expand_3, False, scale = 0.125);  permute_6 = permute_4 = permute_5 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_7 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_20 = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None
        view_21 = torch.ops.aten.reshape.default(view_20, [-1, 768]);  view_20 = None
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_21, arg19_1);  arg18_1 = view_21 = arg19_1 = None
        view_22 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 768]);  addmm_5 = None
        add_14 = torch.ops.aten.add.Tensor(view_22, add_11);  view_22 = add_11 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_14, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_3[0]
        getitem_21 = var_mean_3[1];  var_mean_3 = None
        add_15 = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_14, getitem_21);  getitem_21 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, arg20_1);  mul_10 = arg20_1 = None
        add_16 = torch.ops.aten.add.Tensor(mul_11, arg21_1);  mul_11 = arg21_1 = None
        view_23 = torch.ops.aten.reshape.default(add_16, [-1, 768]);  add_16 = None
        addmm_6 = torch.ops.aten.addmm.default(arg22_1, view_23, arg23_1);  arg22_1 = view_23 = arg23_1 = None
        view_24 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 3072]);  addmm_6 = None
        mul_12 = torch.ops.aten.mul.Tensor(view_24, 0.5)
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(view_24, 3.0)
        mul_13 = torch.ops.aten.mul.Tensor(pow_2, 0.044715);  pow_2 = None
        add_17 = torch.ops.aten.add.Tensor(view_24, mul_13);  view_24 = mul_13 = None
        mul_14 = torch.ops.aten.mul.Tensor(add_17, 0.7978845608028654);  add_17 = None
        tanh_1 = torch.ops.aten.tanh.default(mul_14);  mul_14 = None
        add_18 = torch.ops.aten.add.Tensor(tanh_1, 1.0);  tanh_1 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_12, add_18);  mul_12 = add_18 = None
        view_25 = torch.ops.aten.reshape.default(mul_15, [-1, 3072]);  mul_15 = None
        addmm_7 = torch.ops.aten.addmm.default(arg24_1, view_25, arg25_1);  arg24_1 = view_25 = arg25_1 = None
        view_26 = torch.ops.aten.reshape.default(addmm_7, [2, 32, 768]);  addmm_7 = None
        add_19 = torch.ops.aten.add.Tensor(add_14, view_26);  add_14 = view_26 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_19, getitem_23);  getitem_23 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg26_1);  mul_16 = arg26_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_17, arg27_1);  mul_17 = arg27_1 = None
        view_27 = torch.ops.aten.reshape.default(add_21, [-1, 768]);  add_21 = None
        addmm_8 = torch.ops.aten.addmm.default(arg28_1, view_27, arg29_1);  arg28_1 = view_27 = arg29_1 = None
        view_28 = torch.ops.aten.reshape.default(addmm_8, [2, 32, 2304]);  addmm_8 = None
        split_2 = torch.ops.aten.split.Tensor(view_28, 768, 2);  view_28 = None
        getitem_24 = split_2[0]
        getitem_25 = split_2[1]
        getitem_26 = split_2[2];  split_2 = None
        view_29 = torch.ops.aten.reshape.default(getitem_25, [2, 32, -1, 64]);  getitem_25 = None
        permute_8 = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3]);  view_29 = None
        view_30 = torch.ops.aten.reshape.default(getitem_26, [2, 32, -1, 64]);  getitem_26 = None
        permute_9 = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3]);  view_30 = None
        view_31 = torch.ops.aten.reshape.default(getitem_24, [2, 32, -1, 64]);  getitem_24 = None
        permute_10 = torch.ops.aten.permute.default(view_31, [0, 2, 1, 3]);  view_31 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_10, permute_8, permute_9, expand_3, False, scale = 0.125);  permute_10 = permute_8 = permute_9 = None
        getitem_27 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_11 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_33 = torch.ops.aten.reshape.default(permute_11, [2, 32, -1]);  permute_11 = None
        view_34 = torch.ops.aten.reshape.default(view_33, [-1, 768]);  view_33 = None
        addmm_9 = torch.ops.aten.addmm.default(arg30_1, view_34, arg31_1);  arg30_1 = view_34 = arg31_1 = None
        view_35 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 768]);  addmm_9 = None
        add_22 = torch.ops.aten.add.Tensor(view_35, add_19);  view_35 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_31 = var_mean_5[0]
        getitem_32 = var_mean_5[1];  var_mean_5 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_31, 1e-05);  getitem_31 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_22, getitem_32);  getitem_32 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_5);  sub_7 = rsqrt_5 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, arg32_1);  mul_18 = arg32_1 = None
        add_24 = torch.ops.aten.add.Tensor(mul_19, arg33_1);  mul_19 = arg33_1 = None
        view_36 = torch.ops.aten.reshape.default(add_24, [-1, 768]);  add_24 = None
        addmm_10 = torch.ops.aten.addmm.default(arg34_1, view_36, arg35_1);  arg34_1 = view_36 = arg35_1 = None
        view_37 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 3072]);  addmm_10 = None
        mul_20 = torch.ops.aten.mul.Tensor(view_37, 0.5)
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(view_37, 3.0)
        mul_21 = torch.ops.aten.mul.Tensor(pow_3, 0.044715);  pow_3 = None
        add_25 = torch.ops.aten.add.Tensor(view_37, mul_21);  view_37 = mul_21 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_25, 0.7978845608028654);  add_25 = None
        tanh_2 = torch.ops.aten.tanh.default(mul_22);  mul_22 = None
        add_26 = torch.ops.aten.add.Tensor(tanh_2, 1.0);  tanh_2 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_20, add_26);  mul_20 = add_26 = None
        view_38 = torch.ops.aten.reshape.default(mul_23, [-1, 3072]);  mul_23 = None
        addmm_11 = torch.ops.aten.addmm.default(arg36_1, view_38, arg37_1);  arg36_1 = view_38 = arg37_1 = None
        view_39 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 768]);  addmm_11 = None
        add_27 = torch.ops.aten.add.Tensor(add_22, view_39);  add_22 = view_39 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_27, getitem_34);  getitem_34 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_6);  sub_8 = rsqrt_6 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg38_1);  mul_24 = arg38_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_25, arg39_1);  mul_25 = arg39_1 = None
        view_40 = torch.ops.aten.reshape.default(add_29, [-1, 768]);  add_29 = None
        addmm_12 = torch.ops.aten.addmm.default(arg40_1, view_40, arg41_1);  arg40_1 = view_40 = arg41_1 = None
        view_41 = torch.ops.aten.reshape.default(addmm_12, [2, 32, 2304]);  addmm_12 = None
        split_3 = torch.ops.aten.split.Tensor(view_41, 768, 2);  view_41 = None
        getitem_35 = split_3[0]
        getitem_36 = split_3[1]
        getitem_37 = split_3[2];  split_3 = None
        view_42 = torch.ops.aten.reshape.default(getitem_36, [2, 32, -1, 64]);  getitem_36 = None
        permute_12 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None
        view_43 = torch.ops.aten.reshape.default(getitem_37, [2, 32, -1, 64]);  getitem_37 = None
        permute_13 = torch.ops.aten.permute.default(view_43, [0, 2, 1, 3]);  view_43 = None
        view_44 = torch.ops.aten.reshape.default(getitem_35, [2, 32, -1, 64]);  getitem_35 = None
        permute_14 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, permute_12, permute_13, expand_3, False, scale = 0.125);  permute_14 = permute_12 = permute_13 = None
        getitem_38 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_15 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_46 = torch.ops.aten.reshape.default(permute_15, [2, 32, -1]);  permute_15 = None
        view_47 = torch.ops.aten.reshape.default(view_46, [-1, 768]);  view_46 = None
        addmm_13 = torch.ops.aten.addmm.default(arg42_1, view_47, arg43_1);  arg42_1 = view_47 = arg43_1 = None
        view_48 = torch.ops.aten.reshape.default(addmm_13, [2, 32, 768]);  addmm_13 = None
        add_30 = torch.ops.aten.add.Tensor(view_48, add_27);  view_48 = add_27 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_30, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_7[0]
        getitem_43 = var_mean_7[1];  var_mean_7 = None
        add_31 = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_30, getitem_43);  getitem_43 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_7);  sub_9 = rsqrt_7 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg44_1);  mul_26 = arg44_1 = None
        add_32 = torch.ops.aten.add.Tensor(mul_27, arg45_1);  mul_27 = arg45_1 = None
        view_49 = torch.ops.aten.reshape.default(add_32, [-1, 768]);  add_32 = None
        addmm_14 = torch.ops.aten.addmm.default(arg46_1, view_49, arg47_1);  arg46_1 = view_49 = arg47_1 = None
        view_50 = torch.ops.aten.reshape.default(addmm_14, [2, 32, 3072]);  addmm_14 = None
        mul_28 = torch.ops.aten.mul.Tensor(view_50, 0.5)
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(view_50, 3.0)
        mul_29 = torch.ops.aten.mul.Tensor(pow_4, 0.044715);  pow_4 = None
        add_33 = torch.ops.aten.add.Tensor(view_50, mul_29);  view_50 = mul_29 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_33, 0.7978845608028654);  add_33 = None
        tanh_3 = torch.ops.aten.tanh.default(mul_30);  mul_30 = None
        add_34 = torch.ops.aten.add.Tensor(tanh_3, 1.0);  tanh_3 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_28, add_34);  mul_28 = add_34 = None
        view_51 = torch.ops.aten.reshape.default(mul_31, [-1, 3072]);  mul_31 = None
        addmm_15 = torch.ops.aten.addmm.default(arg48_1, view_51, arg49_1);  arg48_1 = view_51 = arg49_1 = None
        view_52 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 768]);  addmm_15 = None
        add_35 = torch.ops.aten.add.Tensor(add_30, view_52);  add_30 = view_52 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_35, getitem_45);  getitem_45 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_8);  sub_10 = rsqrt_8 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg50_1);  mul_32 = arg50_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_33, arg51_1);  mul_33 = arg51_1 = None
        view_53 = torch.ops.aten.reshape.default(add_37, [-1, 768]);  add_37 = None
        addmm_16 = torch.ops.aten.addmm.default(arg52_1, view_53, arg53_1);  arg52_1 = view_53 = arg53_1 = None
        view_54 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 2304]);  addmm_16 = None
        split_4 = torch.ops.aten.split.Tensor(view_54, 768, 2);  view_54 = None
        getitem_46 = split_4[0]
        getitem_47 = split_4[1]
        getitem_48 = split_4[2];  split_4 = None
        view_55 = torch.ops.aten.reshape.default(getitem_47, [2, 32, -1, 64]);  getitem_47 = None
        permute_16 = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None
        view_56 = torch.ops.aten.reshape.default(getitem_48, [2, 32, -1, 64]);  getitem_48 = None
        permute_17 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None
        view_57 = torch.ops.aten.reshape.default(getitem_46, [2, 32, -1, 64]);  getitem_46 = None
        permute_18 = torch.ops.aten.permute.default(view_57, [0, 2, 1, 3]);  view_57 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_18, permute_16, permute_17, expand_3, False, scale = 0.125);  permute_18 = permute_16 = permute_17 = None
        getitem_49 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_19 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_59 = torch.ops.aten.reshape.default(permute_19, [2, 32, -1]);  permute_19 = None
        view_60 = torch.ops.aten.reshape.default(view_59, [-1, 768]);  view_59 = None
        addmm_17 = torch.ops.aten.addmm.default(arg54_1, view_60, arg55_1);  arg54_1 = view_60 = arg55_1 = None
        view_61 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 768]);  addmm_17 = None
        add_38 = torch.ops.aten.add.Tensor(view_61, add_35);  view_61 = add_35 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_53 = var_mean_9[0]
        getitem_54 = var_mean_9[1];  var_mean_9 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_38, getitem_54);  getitem_54 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_9);  sub_11 = rsqrt_9 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, arg56_1);  mul_34 = arg56_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_35, arg57_1);  mul_35 = arg57_1 = None
        view_62 = torch.ops.aten.reshape.default(add_40, [-1, 768]);  add_40 = None
        addmm_18 = torch.ops.aten.addmm.default(arg58_1, view_62, arg59_1);  arg58_1 = view_62 = arg59_1 = None
        view_63 = torch.ops.aten.reshape.default(addmm_18, [2, 32, 3072]);  addmm_18 = None
        mul_36 = torch.ops.aten.mul.Tensor(view_63, 0.5)
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(view_63, 3.0)
        mul_37 = torch.ops.aten.mul.Tensor(pow_5, 0.044715);  pow_5 = None
        add_41 = torch.ops.aten.add.Tensor(view_63, mul_37);  view_63 = mul_37 = None
        mul_38 = torch.ops.aten.mul.Tensor(add_41, 0.7978845608028654);  add_41 = None
        tanh_4 = torch.ops.aten.tanh.default(mul_38);  mul_38 = None
        add_42 = torch.ops.aten.add.Tensor(tanh_4, 1.0);  tanh_4 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_36, add_42);  mul_36 = add_42 = None
        view_64 = torch.ops.aten.reshape.default(mul_39, [-1, 3072]);  mul_39 = None
        addmm_19 = torch.ops.aten.addmm.default(arg60_1, view_64, arg61_1);  arg60_1 = view_64 = arg61_1 = None
        view_65 = torch.ops.aten.reshape.default(addmm_19, [2, 32, 768]);  addmm_19 = None
        add_43 = torch.ops.aten.add.Tensor(add_38, view_65);  add_38 = view_65 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_43, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_44 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_43, getitem_56);  getitem_56 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_10);  sub_12 = rsqrt_10 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg62_1);  mul_40 = arg62_1 = None
        add_45 = torch.ops.aten.add.Tensor(mul_41, arg63_1);  mul_41 = arg63_1 = None
        view_66 = torch.ops.aten.reshape.default(add_45, [-1, 768]);  add_45 = None
        addmm_20 = torch.ops.aten.addmm.default(arg64_1, view_66, arg65_1);  arg64_1 = view_66 = arg65_1 = None
        view_67 = torch.ops.aten.reshape.default(addmm_20, [2, 32, 2304]);  addmm_20 = None
        split_5 = torch.ops.aten.split.Tensor(view_67, 768, 2);  view_67 = None
        getitem_57 = split_5[0]
        getitem_58 = split_5[1]
        getitem_59 = split_5[2];  split_5 = None
        view_68 = torch.ops.aten.reshape.default(getitem_58, [2, 32, -1, 64]);  getitem_58 = None
        permute_20 = torch.ops.aten.permute.default(view_68, [0, 2, 1, 3]);  view_68 = None
        view_69 = torch.ops.aten.reshape.default(getitem_59, [2, 32, -1, 64]);  getitem_59 = None
        permute_21 = torch.ops.aten.permute.default(view_69, [0, 2, 1, 3]);  view_69 = None
        view_70 = torch.ops.aten.reshape.default(getitem_57, [2, 32, -1, 64]);  getitem_57 = None
        permute_22 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_20, permute_21, expand_3, False, scale = 0.125);  permute_22 = permute_20 = permute_21 = expand_3 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_23 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_72 = torch.ops.aten.reshape.default(permute_23, [2, 32, -1]);  permute_23 = None
        view_73 = torch.ops.aten.reshape.default(view_72, [-1, 768]);  view_72 = None
        addmm_21 = torch.ops.aten.addmm.default(arg66_1, view_73, arg67_1);  arg66_1 = view_73 = arg67_1 = None
        view_74 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 768]);  addmm_21 = None
        add_46 = torch.ops.aten.add.Tensor(view_74, add_43);  view_74 = add_43 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_11[0]
        getitem_65 = var_mean_11[1];  var_mean_11 = None
        add_47 = torch.ops.aten.add.Tensor(getitem_64, 1e-05);  getitem_64 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_46, getitem_65);  getitem_65 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_11);  sub_13 = rsqrt_11 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg68_1);  mul_42 = arg68_1 = None
        add_48 = torch.ops.aten.add.Tensor(mul_43, arg69_1);  mul_43 = arg69_1 = None
        view_75 = torch.ops.aten.reshape.default(add_48, [-1, 768]);  add_48 = None
        addmm_22 = torch.ops.aten.addmm.default(arg70_1, view_75, arg71_1);  arg70_1 = view_75 = arg71_1 = None
        view_76 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 3072]);  addmm_22 = None
        mul_44 = torch.ops.aten.mul.Tensor(view_76, 0.5)
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(view_76, 3.0)
        mul_45 = torch.ops.aten.mul.Tensor(pow_6, 0.044715);  pow_6 = None
        add_49 = torch.ops.aten.add.Tensor(view_76, mul_45);  view_76 = mul_45 = None
        mul_46 = torch.ops.aten.mul.Tensor(add_49, 0.7978845608028654);  add_49 = None
        tanh_5 = torch.ops.aten.tanh.default(mul_46);  mul_46 = None
        add_50 = torch.ops.aten.add.Tensor(tanh_5, 1.0);  tanh_5 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_44, add_50);  mul_44 = add_50 = None
        view_77 = torch.ops.aten.reshape.default(mul_47, [-1, 3072]);  mul_47 = None
        addmm_23 = torch.ops.aten.addmm.default(arg72_1, view_77, arg73_1);  arg72_1 = view_77 = arg73_1 = None
        view_78 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 768]);  addmm_23 = None
        add_51 = torch.ops.aten.add.Tensor(add_46, view_78);  add_46 = view_78 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_51, getitem_67);  add_51 = getitem_67 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_12);  sub_14 = rsqrt_12 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg74_1);  mul_48 = arg74_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_49, arg75_1);  mul_49 = arg75_1 = None
        permute_24 = self._frozen_param76
        view_80 = torch.ops.aten.reshape.default(add_53, [64, 768]);  add_53 = None
        mm = torch.ops.aten.mm.default(view_80, permute_24);  view_80 = permute_24 = None
        view_81 = torch.ops.aten.reshape.default(mm, [2, 32, 50257]);  mm = None
        return (view_81,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg76_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
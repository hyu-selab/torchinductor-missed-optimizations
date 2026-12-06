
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf11'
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
        self.register_buffer('_frozen_param76', torch.randn([8], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param77', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param78', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param79', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param80', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param81', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param82', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param83', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param84', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param85', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param86', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param87', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param88', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param89', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param90', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param91', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param92', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param93', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param94', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param95', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param96', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param97', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param98', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param99', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param100', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param101', torch.randn([512, 50304], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([50304, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param2 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param7 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param8 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param24 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param25 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param26 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param37 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param38 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param40 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param43 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param49 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param54 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param55 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param56 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param58 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param66 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param70 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param72 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param73 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param74 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg77_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg2_1 = self._frozen_param2
        arg4_1 = self._frozen_param4
        arg6_1 = self._frozen_param6
        arg7_1 = self._frozen_param7
        arg8_1 = self._frozen_param8
        arg10_1 = self._frozen_param10
        arg12_1 = self._frozen_param12
        arg13_1 = self._frozen_param13
        arg14_1 = self._frozen_param14
        arg16_1 = self._frozen_param16
        arg18_1 = self._frozen_param18
        arg19_1 = self._frozen_param19
        arg20_1 = self._frozen_param20
        arg22_1 = self._frozen_param22
        arg24_1 = self._frozen_param24
        arg25_1 = self._frozen_param25
        arg26_1 = self._frozen_param26
        arg28_1 = self._frozen_param28
        arg30_1 = self._frozen_param30
        arg31_1 = self._frozen_param31
        arg32_1 = self._frozen_param32
        arg34_1 = self._frozen_param34
        arg36_1 = self._frozen_param36
        arg37_1 = self._frozen_param37
        arg38_1 = self._frozen_param38
        arg40_1 = self._frozen_param40
        arg42_1 = self._frozen_param42
        arg43_1 = self._frozen_param43
        arg44_1 = self._frozen_param44
        arg46_1 = self._frozen_param46
        arg48_1 = self._frozen_param48
        arg49_1 = self._frozen_param49
        arg50_1 = self._frozen_param50
        arg52_1 = self._frozen_param52
        arg54_1 = self._frozen_param54
        arg55_1 = self._frozen_param55
        arg56_1 = self._frozen_param56
        arg58_1 = self._frozen_param58
        arg60_1 = self._frozen_param60
        arg61_1 = self._frozen_param61
        arg62_1 = self._frozen_param62
        arg64_1 = self._frozen_param64
        arg66_1 = self._frozen_param66
        arg67_1 = self._frozen_param67
        arg68_1 = self._frozen_param68
        arg70_1 = self._frozen_param70
        arg72_1 = self._frozen_param72
        arg73_1 = self._frozen_param73
        arg74_1 = self._frozen_param74
        arg76_1 = self._frozen_param76
        embedding = torch.ops.aten.embedding.default(arg0_1, arg77_1);  arg0_1 = arg77_1 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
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
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze, 1)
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
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul = torch.ops.aten.mul.Tensor(convert_element_type, arg76_1);  convert_element_type = arg76_1 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_3 = torch.ops.aten.expand.default(unsqueeze_11, [1, 32, 2, 8]);  unsqueeze_11 = None
        clone = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view = torch.ops.aten.reshape.default(clone, [1, 32, 16]);  clone = None
        cos = torch.ops.aten.cos.default(view)
        sin = torch.ops.aten.sin.default(view);  view = None
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_3 = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        sub_2 = torch.ops.aten.sub.Tensor(embedding, getitem_1);  getitem_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = rsqrt = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, arg1_1);  arg1_1 = None
        add_4 = torch.ops.aten.add.Tensor(mul_4, arg2_1);  mul_4 = arg2_1 = None
        view_1 = torch.ops.aten.reshape.default(add_4, [64, 512]);  add_4 = None
        permute = self._frozen_param77
        addmm = torch.ops.aten.addmm.default(arg4_1, view_1, permute);  arg4_1 = view_1 = permute = None
        view_2 = torch.ops.aten.reshape.default(addmm, [2, 32, 1536]);  addmm = None
        view_3 = torch.ops.aten.reshape.default(view_2, [2, 32, -1, 192]);  view_2 = None
        permute_1 = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        split = torch.ops.aten.split.Tensor(permute_1, 64, -1);  permute_1 = None
        getitem_2 = split[0]
        getitem_3 = split[1]
        getitem_4 = split[2];  split = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None
        slice_4 = torch.ops.aten.slice.Tensor(getitem_2, 3, 0, 16)
        slice_5 = torch.ops.aten.slice.Tensor(getitem_2, 3, 16, 9223372036854775807);  getitem_2 = None
        slice_6 = torch.ops.aten.slice.Tensor(getitem_3, 3, 0, 16)
        slice_7 = torch.ops.aten.slice.Tensor(getitem_3, 3, 16, 9223372036854775807);  getitem_3 = None
        mul_5 = torch.ops.aten.mul.Tensor(slice_4, unsqueeze_12)
        slice_8 = torch.ops.aten.slice.Tensor(slice_4, 3, 0, 8)
        slice_9 = torch.ops.aten.slice.Tensor(slice_4, 3, 8, 9223372036854775807);  slice_4 = None
        neg = torch.ops.aten.neg.default(slice_9);  slice_9 = None
        cat_1 = torch.ops.aten.cat.default([neg, slice_8], -1);  neg = slice_8 = None
        mul_6 = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_13);  cat_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        mul_7 = torch.ops.aten.mul.Tensor(slice_6, unsqueeze_12)
        slice_10 = torch.ops.aten.slice.Tensor(slice_6, 3, 0, 8)
        slice_11 = torch.ops.aten.slice.Tensor(slice_6, 3, 8, 9223372036854775807);  slice_6 = None
        neg_1 = torch.ops.aten.neg.default(slice_11);  slice_11 = None
        cat_2 = torch.ops.aten.cat.default([neg_1, slice_10], -1);  neg_1 = slice_10 = None
        mul_8 = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_13);  cat_2 = None
        add_6 = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        cat_3 = torch.ops.aten.cat.default([add_5, slice_5], -1);  add_5 = slice_5 = None
        cat_4 = torch.ops.aten.cat.default([add_6, slice_7], -1);  add_6 = slice_7 = None
        full_default_1 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_2, full_default_1);  expand_2 = full_default_2 = full_default_1 = None
        expand_4 = torch.ops.aten.expand.default(where, [2, 8, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_3, cat_4, getitem_4, expand_4, False, scale = 0.125);  cat_3 = cat_4 = getitem_4 = None
        getitem_5 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_2 = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_5 = torch.ops.aten.reshape.default(permute_2, [2, 32, -1]);  permute_2 = None
        view_6 = torch.ops.aten.reshape.default(view_5, [64, 512]);  view_5 = None
        permute_3 = self._frozen_param78
        addmm_1 = torch.ops.aten.addmm.default(arg6_1, view_6, permute_3);  arg6_1 = view_6 = permute_3 = None
        view_7 = torch.ops.aten.reshape.default(addmm_1, [2, 32, 512]);  addmm_1 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_3, arg7_1);  mul_3 = arg7_1 = None
        add_8 = torch.ops.aten.add.Tensor(mul_10, arg8_1);  mul_10 = arg8_1 = None
        view_8 = torch.ops.aten.reshape.default(add_8, [64, 512]);  add_8 = None
        permute_4 = self._frozen_param79
        addmm_2 = torch.ops.aten.addmm.default(arg10_1, view_8, permute_4);  arg10_1 = view_8 = permute_4 = None
        view_9 = torch.ops.aten.reshape.default(addmm_2, [2, 32, 2048]);  addmm_2 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_9, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476);  view_9 = None
        erf = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_9);  mul_11 = add_9 = None
        view_10 = torch.ops.aten.reshape.default(mul_13, [64, 2048]);  mul_13 = None
        permute_5 = self._frozen_param80
        addmm_3 = torch.ops.aten.addmm.default(arg12_1, view_10, permute_5);  arg12_1 = view_10 = permute_5 = None
        view_11 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 512]);  addmm_3 = None
        add_10 = torch.ops.aten.add.Tensor(view_11, view_7);  view_11 = view_7 = None
        add_11 = torch.ops.aten.add.Tensor(add_10, embedding);  add_10 = embedding = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_11 = var_mean_2[0]
        getitem_12 = var_mean_2[1];  var_mean_2 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_11, getitem_12);  getitem_12 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg13_1);  arg13_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_15, arg14_1);  mul_15 = arg14_1 = None
        view_12 = torch.ops.aten.reshape.default(add_13, [64, 512]);  add_13 = None
        permute_6 = self._frozen_param81
        addmm_4 = torch.ops.aten.addmm.default(arg16_1, view_12, permute_6);  arg16_1 = view_12 = permute_6 = None
        view_13 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 1536]);  addmm_4 = None
        view_14 = torch.ops.aten.reshape.default(view_13, [2, 32, -1, 192]);  view_13 = None
        permute_7 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None
        split_1 = torch.ops.aten.split.Tensor(permute_7, 64, -1);  permute_7 = None
        getitem_13 = split_1[0]
        getitem_14 = split_1[1]
        getitem_15 = split_1[2];  split_1 = None
        slice_12 = torch.ops.aten.slice.Tensor(getitem_13, 3, 0, 16)
        slice_13 = torch.ops.aten.slice.Tensor(getitem_13, 3, 16, 9223372036854775807);  getitem_13 = None
        slice_14 = torch.ops.aten.slice.Tensor(getitem_14, 3, 0, 16)
        slice_15 = torch.ops.aten.slice.Tensor(getitem_14, 3, 16, 9223372036854775807);  getitem_14 = None
        mul_16 = torch.ops.aten.mul.Tensor(slice_12, unsqueeze_12)
        slice_16 = torch.ops.aten.slice.Tensor(slice_12, 3, 0, 8)
        slice_17 = torch.ops.aten.slice.Tensor(slice_12, 3, 8, 9223372036854775807);  slice_12 = None
        neg_2 = torch.ops.aten.neg.default(slice_17);  slice_17 = None
        cat_5 = torch.ops.aten.cat.default([neg_2, slice_16], -1);  neg_2 = slice_16 = None
        mul_17 = torch.ops.aten.mul.Tensor(cat_5, unsqueeze_13);  cat_5 = None
        add_14 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        mul_18 = torch.ops.aten.mul.Tensor(slice_14, unsqueeze_12)
        slice_18 = torch.ops.aten.slice.Tensor(slice_14, 3, 0, 8)
        slice_19 = torch.ops.aten.slice.Tensor(slice_14, 3, 8, 9223372036854775807);  slice_14 = None
        neg_3 = torch.ops.aten.neg.default(slice_19);  slice_19 = None
        cat_6 = torch.ops.aten.cat.default([neg_3, slice_18], -1);  neg_3 = slice_18 = None
        mul_19 = torch.ops.aten.mul.Tensor(cat_6, unsqueeze_13);  cat_6 = None
        add_15 = torch.ops.aten.add.Tensor(mul_18, mul_19);  mul_18 = mul_19 = None
        cat_7 = torch.ops.aten.cat.default([add_14, slice_13], -1);  add_14 = slice_13 = None
        cat_8 = torch.ops.aten.cat.default([add_15, slice_15], -1);  add_15 = slice_15 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_7, cat_8, getitem_15, expand_4, False, scale = 0.125);  cat_7 = cat_8 = getitem_15 = None
        getitem_16 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_8 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_16 = torch.ops.aten.reshape.default(permute_8, [2, 32, -1]);  permute_8 = None
        view_17 = torch.ops.aten.reshape.default(view_16, [64, 512]);  view_16 = None
        permute_9 = self._frozen_param82
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_17, permute_9);  arg18_1 = view_17 = permute_9 = None
        view_18 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 512]);  addmm_5 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_14, arg19_1);  mul_14 = arg19_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_21, arg20_1);  mul_21 = arg20_1 = None
        view_19 = torch.ops.aten.reshape.default(add_17, [64, 512]);  add_17 = None
        permute_10 = self._frozen_param83
        addmm_6 = torch.ops.aten.addmm.default(arg22_1, view_19, permute_10);  arg22_1 = view_19 = permute_10 = None
        view_20 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 2048]);  addmm_6 = None
        mul_22 = torch.ops.aten.mul.Tensor(view_20, 0.5)
        mul_23 = torch.ops.aten.mul.Tensor(view_20, 0.7071067811865476);  view_20 = None
        erf_1 = torch.ops.aten.erf.default(mul_23);  mul_23 = None
        add_18 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_22, add_18);  mul_22 = add_18 = None
        view_21 = torch.ops.aten.reshape.default(mul_24, [64, 2048]);  mul_24 = None
        permute_11 = self._frozen_param84
        addmm_7 = torch.ops.aten.addmm.default(arg24_1, view_21, permute_11);  arg24_1 = view_21 = permute_11 = None
        view_22 = torch.ops.aten.reshape.default(addmm_7, [2, 32, 512]);  addmm_7 = None
        add_19 = torch.ops.aten.add.Tensor(view_22, view_18);  view_22 = view_18 = None
        add_20 = torch.ops.aten.add.Tensor(add_19, add_11);  add_19 = add_11 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_4[0]
        getitem_23 = var_mean_4[1];  var_mean_4 = None
        add_21 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_20, getitem_23);  getitem_23 = None
        mul_25 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, arg25_1);  arg25_1 = None
        add_22 = torch.ops.aten.add.Tensor(mul_26, arg26_1);  mul_26 = arg26_1 = None
        view_23 = torch.ops.aten.reshape.default(add_22, [64, 512]);  add_22 = None
        permute_12 = self._frozen_param85
        addmm_8 = torch.ops.aten.addmm.default(arg28_1, view_23, permute_12);  arg28_1 = view_23 = permute_12 = None
        view_24 = torch.ops.aten.reshape.default(addmm_8, [2, 32, 1536]);  addmm_8 = None
        view_25 = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 192]);  view_24 = None
        permute_13 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        split_2 = torch.ops.aten.split.Tensor(permute_13, 64, -1);  permute_13 = None
        getitem_24 = split_2[0]
        getitem_25 = split_2[1]
        getitem_26 = split_2[2];  split_2 = None
        slice_20 = torch.ops.aten.slice.Tensor(getitem_24, 3, 0, 16)
        slice_21 = torch.ops.aten.slice.Tensor(getitem_24, 3, 16, 9223372036854775807);  getitem_24 = None
        slice_22 = torch.ops.aten.slice.Tensor(getitem_25, 3, 0, 16)
        slice_23 = torch.ops.aten.slice.Tensor(getitem_25, 3, 16, 9223372036854775807);  getitem_25 = None
        mul_27 = torch.ops.aten.mul.Tensor(slice_20, unsqueeze_12)
        slice_24 = torch.ops.aten.slice.Tensor(slice_20, 3, 0, 8)
        slice_25 = torch.ops.aten.slice.Tensor(slice_20, 3, 8, 9223372036854775807);  slice_20 = None
        neg_4 = torch.ops.aten.neg.default(slice_25);  slice_25 = None
        cat_9 = torch.ops.aten.cat.default([neg_4, slice_24], -1);  neg_4 = slice_24 = None
        mul_28 = torch.ops.aten.mul.Tensor(cat_9, unsqueeze_13);  cat_9 = None
        add_23 = torch.ops.aten.add.Tensor(mul_27, mul_28);  mul_27 = mul_28 = None
        mul_29 = torch.ops.aten.mul.Tensor(slice_22, unsqueeze_12)
        slice_26 = torch.ops.aten.slice.Tensor(slice_22, 3, 0, 8)
        slice_27 = torch.ops.aten.slice.Tensor(slice_22, 3, 8, 9223372036854775807);  slice_22 = None
        neg_5 = torch.ops.aten.neg.default(slice_27);  slice_27 = None
        cat_10 = torch.ops.aten.cat.default([neg_5, slice_26], -1);  neg_5 = slice_26 = None
        mul_30 = torch.ops.aten.mul.Tensor(cat_10, unsqueeze_13);  cat_10 = None
        add_24 = torch.ops.aten.add.Tensor(mul_29, mul_30);  mul_29 = mul_30 = None
        cat_11 = torch.ops.aten.cat.default([add_23, slice_21], -1);  add_23 = slice_21 = None
        cat_12 = torch.ops.aten.cat.default([add_24, slice_23], -1);  add_24 = slice_23 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_11, cat_12, getitem_26, expand_4, False, scale = 0.125);  cat_11 = cat_12 = getitem_26 = None
        getitem_27 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_14 = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_27 = torch.ops.aten.reshape.default(permute_14, [2, 32, -1]);  permute_14 = None
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 512]);  view_27 = None
        permute_15 = self._frozen_param86
        addmm_9 = torch.ops.aten.addmm.default(arg30_1, view_28, permute_15);  arg30_1 = view_28 = permute_15 = None
        view_29 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 512]);  addmm_9 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_25, arg31_1);  mul_25 = arg31_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_32, arg32_1);  mul_32 = arg32_1 = None
        view_30 = torch.ops.aten.reshape.default(add_26, [64, 512]);  add_26 = None
        permute_16 = self._frozen_param87
        addmm_10 = torch.ops.aten.addmm.default(arg34_1, view_30, permute_16);  arg34_1 = view_30 = permute_16 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 2048]);  addmm_10 = None
        mul_33 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_34 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_2 = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_27 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_33, add_27);  mul_33 = add_27 = None
        view_32 = torch.ops.aten.reshape.default(mul_35, [64, 2048]);  mul_35 = None
        permute_17 = self._frozen_param88
        addmm_11 = torch.ops.aten.addmm.default(arg36_1, view_32, permute_17);  arg36_1 = view_32 = permute_17 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 512]);  addmm_11 = None
        add_28 = torch.ops.aten.add.Tensor(view_33, view_29);  view_33 = view_29 = None
        add_29 = torch.ops.aten.add.Tensor(add_28, add_20);  add_28 = add_20 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_33 = var_mean_6[0]
        getitem_34 = var_mean_6[1];  var_mean_6 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_29, getitem_34);  getitem_34 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_6);  sub_8 = rsqrt_6 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg37_1);  arg37_1 = None
        add_31 = torch.ops.aten.add.Tensor(mul_37, arg38_1);  mul_37 = arg38_1 = None
        view_34 = torch.ops.aten.reshape.default(add_31, [64, 512]);  add_31 = None
        permute_18 = self._frozen_param89
        addmm_12 = torch.ops.aten.addmm.default(arg40_1, view_34, permute_18);  arg40_1 = view_34 = permute_18 = None
        view_35 = torch.ops.aten.reshape.default(addmm_12, [2, 32, 1536]);  addmm_12 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 192]);  view_35 = None
        permute_19 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        split_3 = torch.ops.aten.split.Tensor(permute_19, 64, -1);  permute_19 = None
        getitem_35 = split_3[0]
        getitem_36 = split_3[1]
        getitem_37 = split_3[2];  split_3 = None
        slice_28 = torch.ops.aten.slice.Tensor(getitem_35, 3, 0, 16)
        slice_29 = torch.ops.aten.slice.Tensor(getitem_35, 3, 16, 9223372036854775807);  getitem_35 = None
        slice_30 = torch.ops.aten.slice.Tensor(getitem_36, 3, 0, 16)
        slice_31 = torch.ops.aten.slice.Tensor(getitem_36, 3, 16, 9223372036854775807);  getitem_36 = None
        mul_38 = torch.ops.aten.mul.Tensor(slice_28, unsqueeze_12)
        slice_32 = torch.ops.aten.slice.Tensor(slice_28, 3, 0, 8)
        slice_33 = torch.ops.aten.slice.Tensor(slice_28, 3, 8, 9223372036854775807);  slice_28 = None
        neg_6 = torch.ops.aten.neg.default(slice_33);  slice_33 = None
        cat_13 = torch.ops.aten.cat.default([neg_6, slice_32], -1);  neg_6 = slice_32 = None
        mul_39 = torch.ops.aten.mul.Tensor(cat_13, unsqueeze_13);  cat_13 = None
        add_32 = torch.ops.aten.add.Tensor(mul_38, mul_39);  mul_38 = mul_39 = None
        mul_40 = torch.ops.aten.mul.Tensor(slice_30, unsqueeze_12)
        slice_34 = torch.ops.aten.slice.Tensor(slice_30, 3, 0, 8)
        slice_35 = torch.ops.aten.slice.Tensor(slice_30, 3, 8, 9223372036854775807);  slice_30 = None
        neg_7 = torch.ops.aten.neg.default(slice_35);  slice_35 = None
        cat_14 = torch.ops.aten.cat.default([neg_7, slice_34], -1);  neg_7 = slice_34 = None
        mul_41 = torch.ops.aten.mul.Tensor(cat_14, unsqueeze_13);  cat_14 = None
        add_33 = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None
        cat_15 = torch.ops.aten.cat.default([add_32, slice_29], -1);  add_32 = slice_29 = None
        cat_16 = torch.ops.aten.cat.default([add_33, slice_31], -1);  add_33 = slice_31 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_15, cat_16, getitem_37, expand_4, False, scale = 0.125);  cat_15 = cat_16 = getitem_37 = None
        getitem_38 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_20 = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_38 = torch.ops.aten.reshape.default(permute_20, [2, 32, -1]);  permute_20 = None
        view_39 = torch.ops.aten.reshape.default(view_38, [64, 512]);  view_38 = None
        permute_21 = self._frozen_param90
        addmm_13 = torch.ops.aten.addmm.default(arg42_1, view_39, permute_21);  arg42_1 = view_39 = permute_21 = None
        view_40 = torch.ops.aten.reshape.default(addmm_13, [2, 32, 512]);  addmm_13 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_36, arg43_1);  mul_36 = arg43_1 = None
        add_35 = torch.ops.aten.add.Tensor(mul_43, arg44_1);  mul_43 = arg44_1 = None
        view_41 = torch.ops.aten.reshape.default(add_35, [64, 512]);  add_35 = None
        permute_22 = self._frozen_param91
        addmm_14 = torch.ops.aten.addmm.default(arg46_1, view_41, permute_22);  arg46_1 = view_41 = permute_22 = None
        view_42 = torch.ops.aten.reshape.default(addmm_14, [2, 32, 2048]);  addmm_14 = None
        mul_44 = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_45 = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_3 = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_36 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_46 = torch.ops.aten.mul.Tensor(mul_44, add_36);  mul_44 = add_36 = None
        view_43 = torch.ops.aten.reshape.default(mul_46, [64, 2048]);  mul_46 = None
        permute_23 = self._frozen_param92
        addmm_15 = torch.ops.aten.addmm.default(arg48_1, view_43, permute_23);  arg48_1 = view_43 = permute_23 = None
        view_44 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 512]);  addmm_15 = None
        add_37 = torch.ops.aten.add.Tensor(view_44, view_40);  view_44 = view_40 = None
        add_38 = torch.ops.aten.add.Tensor(add_37, add_29);  add_37 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_8[0]
        getitem_45 = var_mean_8[1];  var_mean_8 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_38, getitem_45);  getitem_45 = None
        mul_47 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_8);  sub_10 = rsqrt_8 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_47, arg49_1);  arg49_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_48, arg50_1);  mul_48 = arg50_1 = None
        view_45 = torch.ops.aten.reshape.default(add_40, [64, 512]);  add_40 = None
        permute_24 = self._frozen_param93
        addmm_16 = torch.ops.aten.addmm.default(arg52_1, view_45, permute_24);  arg52_1 = view_45 = permute_24 = None
        view_46 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 1536]);  addmm_16 = None
        view_47 = torch.ops.aten.reshape.default(view_46, [2, 32, -1, 192]);  view_46 = None
        permute_25 = torch.ops.aten.permute.default(view_47, [0, 2, 1, 3]);  view_47 = None
        split_4 = torch.ops.aten.split.Tensor(permute_25, 64, -1);  permute_25 = None
        getitem_46 = split_4[0]
        getitem_47 = split_4[1]
        getitem_48 = split_4[2];  split_4 = None
        slice_36 = torch.ops.aten.slice.Tensor(getitem_46, 3, 0, 16)
        slice_37 = torch.ops.aten.slice.Tensor(getitem_46, 3, 16, 9223372036854775807);  getitem_46 = None
        slice_38 = torch.ops.aten.slice.Tensor(getitem_47, 3, 0, 16)
        slice_39 = torch.ops.aten.slice.Tensor(getitem_47, 3, 16, 9223372036854775807);  getitem_47 = None
        mul_49 = torch.ops.aten.mul.Tensor(slice_36, unsqueeze_12)
        slice_40 = torch.ops.aten.slice.Tensor(slice_36, 3, 0, 8)
        slice_41 = torch.ops.aten.slice.Tensor(slice_36, 3, 8, 9223372036854775807);  slice_36 = None
        neg_8 = torch.ops.aten.neg.default(slice_41);  slice_41 = None
        cat_17 = torch.ops.aten.cat.default([neg_8, slice_40], -1);  neg_8 = slice_40 = None
        mul_50 = torch.ops.aten.mul.Tensor(cat_17, unsqueeze_13);  cat_17 = None
        add_41 = torch.ops.aten.add.Tensor(mul_49, mul_50);  mul_49 = mul_50 = None
        mul_51 = torch.ops.aten.mul.Tensor(slice_38, unsqueeze_12)
        slice_42 = torch.ops.aten.slice.Tensor(slice_38, 3, 0, 8)
        slice_43 = torch.ops.aten.slice.Tensor(slice_38, 3, 8, 9223372036854775807);  slice_38 = None
        neg_9 = torch.ops.aten.neg.default(slice_43);  slice_43 = None
        cat_18 = torch.ops.aten.cat.default([neg_9, slice_42], -1);  neg_9 = slice_42 = None
        mul_52 = torch.ops.aten.mul.Tensor(cat_18, unsqueeze_13);  cat_18 = None
        add_42 = torch.ops.aten.add.Tensor(mul_51, mul_52);  mul_51 = mul_52 = None
        cat_19 = torch.ops.aten.cat.default([add_41, slice_37], -1);  add_41 = slice_37 = None
        cat_20 = torch.ops.aten.cat.default([add_42, slice_39], -1);  add_42 = slice_39 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_19, cat_20, getitem_48, expand_4, False, scale = 0.125);  cat_19 = cat_20 = getitem_48 = None
        getitem_49 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_26 = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_49 = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_50 = torch.ops.aten.reshape.default(view_49, [64, 512]);  view_49 = None
        permute_27 = self._frozen_param94
        addmm_17 = torch.ops.aten.addmm.default(arg54_1, view_50, permute_27);  arg54_1 = view_50 = permute_27 = None
        view_51 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 512]);  addmm_17 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_47, arg55_1);  mul_47 = arg55_1 = None
        add_44 = torch.ops.aten.add.Tensor(mul_54, arg56_1);  mul_54 = arg56_1 = None
        view_52 = torch.ops.aten.reshape.default(add_44, [64, 512]);  add_44 = None
        permute_28 = self._frozen_param95
        addmm_18 = torch.ops.aten.addmm.default(arg58_1, view_52, permute_28);  arg58_1 = view_52 = permute_28 = None
        view_53 = torch.ops.aten.reshape.default(addmm_18, [2, 32, 2048]);  addmm_18 = None
        mul_55 = torch.ops.aten.mul.Tensor(view_53, 0.5)
        mul_56 = torch.ops.aten.mul.Tensor(view_53, 0.7071067811865476);  view_53 = None
        erf_4 = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_45 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_55, add_45);  mul_55 = add_45 = None
        view_54 = torch.ops.aten.reshape.default(mul_57, [64, 2048]);  mul_57 = None
        permute_29 = self._frozen_param96
        addmm_19 = torch.ops.aten.addmm.default(arg60_1, view_54, permute_29);  arg60_1 = view_54 = permute_29 = None
        view_55 = torch.ops.aten.reshape.default(addmm_19, [2, 32, 512]);  addmm_19 = None
        add_46 = torch.ops.aten.add.Tensor(view_55, view_51);  view_55 = view_51 = None
        add_47 = torch.ops.aten.add.Tensor(add_46, add_38);  add_46 = add_38 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_47, [2], correction = 0, keepdim = True)
        getitem_55 = var_mean_10[0]
        getitem_56 = var_mean_10[1];  var_mean_10 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_47, getitem_56);  getitem_56 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_10);  sub_12 = rsqrt_10 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg61_1);  arg61_1 = None
        add_49 = torch.ops.aten.add.Tensor(mul_59, arg62_1);  mul_59 = arg62_1 = None
        view_56 = torch.ops.aten.reshape.default(add_49, [64, 512]);  add_49 = None
        permute_30 = self._frozen_param97
        addmm_20 = torch.ops.aten.addmm.default(arg64_1, view_56, permute_30);  arg64_1 = view_56 = permute_30 = None
        view_57 = torch.ops.aten.reshape.default(addmm_20, [2, 32, 1536]);  addmm_20 = None
        view_58 = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 192]);  view_57 = None
        permute_31 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        split_5 = torch.ops.aten.split.Tensor(permute_31, 64, -1);  permute_31 = None
        getitem_57 = split_5[0]
        getitem_58 = split_5[1]
        getitem_59 = split_5[2];  split_5 = None
        slice_44 = torch.ops.aten.slice.Tensor(getitem_57, 3, 0, 16)
        slice_45 = torch.ops.aten.slice.Tensor(getitem_57, 3, 16, 9223372036854775807);  getitem_57 = None
        slice_46 = torch.ops.aten.slice.Tensor(getitem_58, 3, 0, 16)
        slice_47 = torch.ops.aten.slice.Tensor(getitem_58, 3, 16, 9223372036854775807);  getitem_58 = None
        mul_60 = torch.ops.aten.mul.Tensor(slice_44, unsqueeze_12)
        slice_48 = torch.ops.aten.slice.Tensor(slice_44, 3, 0, 8)
        slice_49 = torch.ops.aten.slice.Tensor(slice_44, 3, 8, 9223372036854775807);  slice_44 = None
        neg_10 = torch.ops.aten.neg.default(slice_49);  slice_49 = None
        cat_21 = torch.ops.aten.cat.default([neg_10, slice_48], -1);  neg_10 = slice_48 = None
        mul_61 = torch.ops.aten.mul.Tensor(cat_21, unsqueeze_13);  cat_21 = None
        add_50 = torch.ops.aten.add.Tensor(mul_60, mul_61);  mul_60 = mul_61 = None
        mul_62 = torch.ops.aten.mul.Tensor(slice_46, unsqueeze_12);  unsqueeze_12 = None
        slice_50 = torch.ops.aten.slice.Tensor(slice_46, 3, 0, 8)
        slice_51 = torch.ops.aten.slice.Tensor(slice_46, 3, 8, 9223372036854775807);  slice_46 = None
        neg_11 = torch.ops.aten.neg.default(slice_51);  slice_51 = None
        cat_22 = torch.ops.aten.cat.default([neg_11, slice_50], -1);  neg_11 = slice_50 = None
        mul_63 = torch.ops.aten.mul.Tensor(cat_22, unsqueeze_13);  cat_22 = unsqueeze_13 = None
        add_51 = torch.ops.aten.add.Tensor(mul_62, mul_63);  mul_62 = mul_63 = None
        cat_23 = torch.ops.aten.cat.default([add_50, slice_45], -1);  add_50 = slice_45 = None
        cat_24 = torch.ops.aten.cat.default([add_51, slice_47], -1);  add_51 = slice_47 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_23, cat_24, getitem_59, expand_4, False, scale = 0.125);  cat_23 = cat_24 = getitem_59 = expand_4 = None
        getitem_60 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_32 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_60 = torch.ops.aten.reshape.default(permute_32, [2, 32, -1]);  permute_32 = None
        view_61 = torch.ops.aten.reshape.default(view_60, [64, 512]);  view_60 = None
        permute_33 = self._frozen_param98
        addmm_21 = torch.ops.aten.addmm.default(arg66_1, view_61, permute_33);  arg66_1 = view_61 = permute_33 = None
        view_62 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 512]);  addmm_21 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_58, arg67_1);  mul_58 = arg67_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_65, arg68_1);  mul_65 = arg68_1 = None
        view_63 = torch.ops.aten.reshape.default(add_53, [64, 512]);  add_53 = None
        permute_34 = self._frozen_param99
        addmm_22 = torch.ops.aten.addmm.default(arg70_1, view_63, permute_34);  arg70_1 = view_63 = permute_34 = None
        view_64 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 2048]);  addmm_22 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_64, 0.5)
        mul_67 = torch.ops.aten.mul.Tensor(view_64, 0.7071067811865476);  view_64 = None
        erf_5 = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_54 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_66, add_54);  mul_66 = add_54 = None
        view_65 = torch.ops.aten.reshape.default(mul_68, [64, 2048]);  mul_68 = None
        permute_35 = self._frozen_param100
        addmm_23 = torch.ops.aten.addmm.default(arg72_1, view_65, permute_35);  arg72_1 = view_65 = permute_35 = None
        view_66 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 512]);  addmm_23 = None
        add_55 = torch.ops.aten.add.Tensor(view_66, view_62);  view_66 = view_62 = None
        add_56 = torch.ops.aten.add.Tensor(add_55, add_47);  add_55 = add_47 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_56, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_12[0]
        getitem_67 = var_mean_12[1];  var_mean_12 = None
        add_57 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_56, getitem_67);  add_56 = getitem_67 = None
        mul_69 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_12);  sub_14 = rsqrt_12 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_69, arg73_1);  mul_69 = arg73_1 = None
        add_58 = torch.ops.aten.add.Tensor(mul_70, arg74_1);  mul_70 = arg74_1 = None
        permute_36 = self._frozen_param101
        view_67 = torch.ops.aten.reshape.default(add_58, [64, 512]);  add_58 = None
        mm = torch.ops.aten.mm.default(view_67, permute_36);  view_67 = permute_36 = None
        view_68 = torch.ops.aten.reshape.default(mm, [2, 32, 50304]);  mm = None
        return (view_68,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg77_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
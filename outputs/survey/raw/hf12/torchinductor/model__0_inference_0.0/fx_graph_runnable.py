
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf12'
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
        self.register_buffer('_frozen_param71', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param72', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param73', torch.randn([2, 32, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param74', torch.randn([1, 32, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param78', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param79', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param80', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param84', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param85', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param86', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param90', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param91', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param92', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param96', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param97', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param98', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param99', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param100', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param101', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param102', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param103', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param104', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param105', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param106', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30522, 256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param66 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg73_1):
        arg0_1 = self._frozen_param0
        arg3_1 = self._frozen_param3
        arg4_1 = self._frozen_param4
        arg12_1 = self._frozen_param12
        arg13_1 = self._frozen_param13
        arg14_1 = self._frozen_param14
        arg16_1 = self._frozen_param16
        arg18_1 = self._frozen_param18
        arg19_1 = self._frozen_param19
        arg20_1 = self._frozen_param20
        arg28_1 = self._frozen_param28
        arg29_1 = self._frozen_param29
        arg30_1 = self._frozen_param30
        arg32_1 = self._frozen_param32
        arg34_1 = self._frozen_param34
        arg35_1 = self._frozen_param35
        arg36_1 = self._frozen_param36
        arg44_1 = self._frozen_param44
        arg45_1 = self._frozen_param45
        arg46_1 = self._frozen_param46
        arg48_1 = self._frozen_param48
        arg50_1 = self._frozen_param50
        arg51_1 = self._frozen_param51
        arg52_1 = self._frozen_param52
        arg60_1 = self._frozen_param60
        arg61_1 = self._frozen_param61
        arg62_1 = self._frozen_param62
        arg64_1 = self._frozen_param64
        arg66_1 = self._frozen_param66
        arg67_1 = self._frozen_param67
        arg68_1 = self._frozen_param68
        embedding = torch.ops.aten.embedding.default(arg0_1, arg73_1, 0);  arg0_1 = arg73_1 = None
        embedding_1 = self._frozen_param73
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        embedding_2 = self._frozen_param74
        add_1 = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_2 = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_3 = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None
        full_default = torch.ops.aten.full.default([2, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        full_default_1 = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default_1, ge);  full_default_1 = ge = None
        index = torch.ops.aten.index.Tensor(full_default, [unsqueeze_2, unsqueeze_8]);  full_default = unsqueeze_2 = unsqueeze_8 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None
        expand_2 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        view = torch.ops.aten.reshape.default(add_3, [64, 256])
        cat_default_7 = self._frozen_param99
        cat_default_6 = self._frozen_param100
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view, cat_default_6);  cat_default_7 = view = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [256, 256, 256], 1);  addmm_default_3 = None
        getitem_43 = split_with_sizes_default_3[0]
        getitem_44 = split_with_sizes_default_3[1]
        view_1 = torch.ops.aten.reshape.default(getitem_44, [2, 32, 256]);  getitem_44 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        getitem_45 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_4 = torch.ops.aten.reshape.default(getitem_45, [2, 32, 256]);  getitem_45 = None
        view_5 = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        view_7 = torch.ops.aten.reshape.default(getitem_43, [2, 32, 256]);  getitem_43 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 4, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.125);  permute_1 = permute_3 = permute_5 = None
        getitem_2 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        view_10 = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.reshape.default(view_10, [64, 256]);  view_10 = None
        permute_7 = self._frozen_param78
        addmm_3 = torch.ops.aten.addmm.default(arg12_1, view_11, permute_7);  arg12_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 256]);  addmm_3 = None
        add_6 = torch.ops.aten.add.Tensor(view_12, add_3);  view_12 = add_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_1[0]
        getitem_7 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg13_1);  mul_2 = arg13_1 = None
        add_8 = torch.ops.aten.add.Tensor(mul_3, arg14_1);  mul_3 = arg14_1 = None
        view_13 = torch.ops.aten.reshape.default(add_8, [64, 256])
        permute_8 = self._frozen_param79
        addmm_4 = torch.ops.aten.addmm.default(arg16_1, view_13, permute_8);  arg16_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 1024]);  addmm_4 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None
        view_15 = torch.ops.aten.reshape.default(mul_6, [64, 1024]);  mul_6 = None
        permute_9 = self._frozen_param80
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_15, permute_9);  arg18_1 = view_15 = permute_9 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 256]);  addmm_5 = None
        add_10 = torch.ops.aten.add.Tensor(view_16, add_8);  view_16 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_2[0]
        getitem_9 = var_mean_2[1];  var_mean_2 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, arg19_1);  mul_7 = arg19_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_8, arg20_1);  mul_8 = arg20_1 = None
        view_17 = torch.ops.aten.reshape.default(add_12, [64, 256])
        cat_default_5 = self._frozen_param101
        cat_default_4 = self._frozen_param102
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_17, cat_default_4);  cat_default_5 = view_17 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [256, 256, 256], 1);  addmm_default_2 = None
        getitem_40 = split_with_sizes_default_2[0]
        getitem_41 = split_with_sizes_default_2[1]
        view_18 = torch.ops.aten.reshape.default(getitem_41, [2, 32, 256]);  getitem_41 = None
        view_19 = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        getitem_42 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_21 = torch.ops.aten.reshape.default(getitem_42, [2, 32, 256]);  getitem_42 = None
        view_22 = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        view_24 = torch.ops.aten.reshape.default(getitem_40, [2, 32, 256]);  getitem_40 = None
        view_25 = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.125);  permute_11 = permute_13 = permute_15 = None
        getitem_10 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_16 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_27 = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 256]);  view_27 = None
        permute_17 = self._frozen_param84
        addmm_9 = torch.ops.aten.addmm.default(arg28_1, view_28, permute_17);  arg28_1 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 256]);  addmm_9 = None
        add_13 = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_3[0]
        getitem_15 = var_mean_3[1];  var_mean_3 = None
        add_14 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg29_1);  mul_9 = arg29_1 = None
        add_15 = torch.ops.aten.add.Tensor(mul_10, arg30_1);  mul_10 = arg30_1 = None
        view_30 = torch.ops.aten.reshape.default(add_15, [64, 256])
        permute_18 = self._frozen_param85
        addmm_10 = torch.ops.aten.addmm.default(arg32_1, view_30, permute_18);  arg32_1 = view_30 = permute_18 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 1024]);  addmm_10 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1 = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None
        view_32 = torch.ops.aten.reshape.default(mul_13, [64, 1024]);  mul_13 = None
        permute_19 = self._frozen_param86
        addmm_11 = torch.ops.aten.addmm.default(arg34_1, view_32, permute_19);  arg34_1 = view_32 = permute_19 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 256]);  addmm_11 = None
        add_17 = torch.ops.aten.add.Tensor(view_33, add_15);  view_33 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_4[0]
        getitem_17 = var_mean_4[1];  var_mean_4 = None
        add_18 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg35_1);  mul_14 = arg35_1 = None
        add_19 = torch.ops.aten.add.Tensor(mul_15, arg36_1);  mul_15 = arg36_1 = None
        view_34 = torch.ops.aten.reshape.default(add_19, [64, 256])
        cat_default_3 = self._frozen_param103
        cat_default_2 = self._frozen_param104
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_34, cat_default_2);  cat_default_3 = view_34 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [256, 256, 256], 1);  addmm_default_1 = None
        getitem_37 = split_with_sizes_default_1[0]
        getitem_38 = split_with_sizes_default_1[1]
        view_35 = torch.ops.aten.reshape.default(getitem_38, [2, 32, 256]);  getitem_38 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 64]);  view_35 = None
        permute_21 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        getitem_39 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_38 = torch.ops.aten.reshape.default(getitem_39, [2, 32, 256]);  getitem_39 = None
        view_39 = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 64]);  view_38 = None
        permute_23 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        view_41 = torch.ops.aten.reshape.default(getitem_37, [2, 32, 256]);  getitem_37 = None
        view_42 = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 64]);  view_41 = None
        permute_25 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_21, permute_23, permute_25, expand_3, False, scale = 0.125);  permute_21 = permute_23 = permute_25 = None
        getitem_18 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_26 = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_44 = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_45 = torch.ops.aten.reshape.default(view_44, [64, 256]);  view_44 = None
        permute_27 = self._frozen_param90
        addmm_15 = torch.ops.aten.addmm.default(arg44_1, view_45, permute_27);  arg44_1 = view_45 = permute_27 = None
        view_46 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 256]);  addmm_15 = None
        add_20 = torch.ops.aten.add.Tensor(view_46, add_19);  view_46 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_5[0]
        getitem_23 = var_mean_5[1];  var_mean_5 = None
        add_21 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_20, getitem_23);  add_20 = getitem_23 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg45_1);  mul_16 = arg45_1 = None
        add_22 = torch.ops.aten.add.Tensor(mul_17, arg46_1);  mul_17 = arg46_1 = None
        view_47 = torch.ops.aten.reshape.default(add_22, [64, 256])
        permute_28 = self._frozen_param91
        addmm_16 = torch.ops.aten.addmm.default(arg48_1, view_47, permute_28);  arg48_1 = view_47 = permute_28 = None
        view_48 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 1024]);  addmm_16 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_48, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(view_48, 0.7071067811865476);  view_48 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None
        view_49 = torch.ops.aten.reshape.default(mul_20, [64, 1024]);  mul_20 = None
        permute_29 = self._frozen_param92
        addmm_17 = torch.ops.aten.addmm.default(arg50_1, view_49, permute_29);  arg50_1 = view_49 = permute_29 = None
        view_50 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 256]);  addmm_17 = None
        add_24 = torch.ops.aten.add.Tensor(view_50, add_22);  view_50 = add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_6[0]
        getitem_25 = var_mean_6[1];  var_mean_6 = None
        add_25 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_24, getitem_25);  add_24 = getitem_25 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg51_1);  mul_21 = arg51_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_22, arg52_1);  mul_22 = arg52_1 = None
        view_51 = torch.ops.aten.reshape.default(add_26, [64, 256])
        cat_default_1 = self._frozen_param105
        cat_default = self._frozen_param106
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_51, cat_default);  cat_default_1 = view_51 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [256, 256, 256], 1);  addmm_default = None
        getitem_34 = split_with_sizes_default[0]
        getitem_35 = split_with_sizes_default[1]
        view_52 = torch.ops.aten.reshape.default(getitem_35, [2, 32, 256]);  getitem_35 = None
        view_53 = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 64]);  view_52 = None
        permute_31 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        getitem_36 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_55 = torch.ops.aten.reshape.default(getitem_36, [2, 32, 256]);  getitem_36 = None
        view_56 = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 64]);  view_55 = None
        permute_33 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None
        view_58 = torch.ops.aten.reshape.default(getitem_34, [2, 32, 256]);  getitem_34 = None
        view_59 = torch.ops.aten.reshape.default(view_58, [2, 32, -1, 64]);  view_58 = None
        permute_35 = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_31, permute_33, permute_35, expand_3, False, scale = 0.125);  permute_31 = permute_33 = permute_35 = expand_3 = None
        getitem_26 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_36 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        view_61 = torch.ops.aten.reshape.default(permute_36, [2, 32, -1]);  permute_36 = None
        view_62 = torch.ops.aten.reshape.default(view_61, [64, 256]);  view_61 = None
        permute_37 = self._frozen_param96
        addmm_21 = torch.ops.aten.addmm.default(arg60_1, view_62, permute_37);  arg60_1 = view_62 = permute_37 = None
        view_63 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 256]);  addmm_21 = None
        add_27 = torch.ops.aten.add.Tensor(view_63, add_26);  view_63 = add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_7[0]
        getitem_31 = var_mean_7[1];  var_mean_7 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_27, getitem_31);  add_27 = getitem_31 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, arg61_1);  mul_23 = arg61_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_24, arg62_1);  mul_24 = arg62_1 = None
        view_64 = torch.ops.aten.reshape.default(add_29, [64, 256])
        permute_38 = self._frozen_param97
        addmm_22 = torch.ops.aten.addmm.default(arg64_1, view_64, permute_38);  arg64_1 = view_64 = permute_38 = None
        view_65 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 1024]);  addmm_22 = None
        mul_25 = torch.ops.aten.mul.Tensor(view_65, 0.5)
        mul_26 = torch.ops.aten.mul.Tensor(view_65, 0.7071067811865476);  view_65 = None
        erf_3 = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None
        view_66 = torch.ops.aten.reshape.default(mul_27, [64, 1024]);  mul_27 = None
        permute_39 = self._frozen_param98
        addmm_23 = torch.ops.aten.addmm.default(arg66_1, view_66, permute_39);  arg66_1 = view_66 = permute_39 = None
        view_67 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 256]);  addmm_23 = None
        add_31 = torch.ops.aten.add.Tensor(view_67, add_29);  view_67 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_8[0]
        getitem_33 = var_mean_8[1];  var_mean_8 = None
        add_32 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_31, getitem_33);  add_31 = getitem_33 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg67_1);  mul_28 = arg67_1 = None
        add_33 = torch.ops.aten.add.Tensor(mul_29, arg68_1);  mul_29 = arg68_1 = None
        return (add_33,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg73_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
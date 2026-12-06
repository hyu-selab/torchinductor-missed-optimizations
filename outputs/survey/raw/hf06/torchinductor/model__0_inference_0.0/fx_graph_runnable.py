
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf06'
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
        self.register_buffer('_frozen_param25', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param26', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param27', torch.randn([2, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param28', torch.randn([1, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param29', torch.randn([128, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param33', torch.randn([768, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param34', torch.randn([768, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param35', torch.randn([3072, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param36', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param37', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param38', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param39', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param40', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param41', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param42', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param43', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param44', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param45', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param46', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param47', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param48', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param49', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param50', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param51', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param52', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param53', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param54', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param55', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param56', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param57', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param58', torch.randn([768, 2304], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param59', torch.randn([2304], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30000, 128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([3072], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param21 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([768], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg27_1):
        arg0_1 = self._frozen_param0
        arg3_1 = self._frozen_param3
        arg4_1 = self._frozen_param4
        arg6_1 = self._frozen_param6
        arg14_1 = self._frozen_param14
        arg15_1 = self._frozen_param15
        arg16_1 = self._frozen_param16
        arg18_1 = self._frozen_param18
        arg20_1 = self._frozen_param20
        arg21_1 = self._frozen_param21
        arg22_1 = self._frozen_param22
        embedding = torch.ops.aten.embedding.default(arg0_1, arg27_1, 0);  arg0_1 = arg27_1 = None
        embedding_1 = self._frozen_param27
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        embedding_2 = self._frozen_param28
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
        view = torch.ops.aten.reshape.default(add_3, [64, 128]);  add_3 = None
        permute = self._frozen_param29
        addmm = torch.ops.aten.addmm.default(arg6_1, view, permute);  arg6_1 = view = permute = None
        view_1 = torch.ops.aten.reshape.default(addmm, [2, 32, 768]);  addmm = None
        view_2 = torch.ops.aten.reshape.default(view_1, [64, 768])
        cat_default_23 = self._frozen_param36
        cat_default_22 = self._frozen_param37
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view_2, cat_default_22);  cat_default_23 = view_2 = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [768, 768, 768], 1);  addmm_default_11 = None
        getitem_131 = split_with_sizes_default_11[0]
        getitem_132 = split_with_sizes_default_11[1]
        view_3 = torch.ops.aten.reshape.default(getitem_132, [2, 32, 768]);  getitem_132 = None
        view_4 = torch.ops.aten.reshape.default(view_3, [2, 32, -1, 64]);  view_3 = None
        permute_2 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        getitem_133 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_6 = torch.ops.aten.reshape.default(getitem_133, [2, 32, 768]);  getitem_133 = None
        view_7 = torch.ops.aten.reshape.default(view_6, [2, 32, -1, 64]);  view_6 = None
        permute_4 = torch.ops.aten.permute.default(view_7, [0, 2, 1, 3]);  view_7 = None
        view_9 = torch.ops.aten.reshape.default(getitem_131, [2, 32, 768]);  getitem_131 = None
        view_10 = torch.ops.aten.reshape.default(view_9, [2, 32, -1, 64]);  view_9 = None
        permute_6 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 12, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, permute_4, permute_6, expand_3, False, scale = 0.125);  permute_2 = permute_4 = permute_6 = None
        getitem_2 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_7 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        view_12 = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None
        view_13 = torch.ops.aten.reshape.default(view_12, [64, 768]);  view_12 = None
        permute_8 = self._frozen_param33
        addmm_4 = torch.ops.aten.addmm.default(arg14_1, view_13, permute_8);  view_13 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 768]);  addmm_4 = None
        add_6 = torch.ops.aten.add.Tensor(view_1, view_14);  view_1 = view_14 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_1[0]
        getitem_7 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg15_1);  mul_2 = None
        add_8 = torch.ops.aten.add.Tensor(mul_3, arg16_1);  mul_3 = None
        view_15 = torch.ops.aten.reshape.default(add_8, [64, 768])
        permute_9 = self._frozen_param34
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_15, permute_9);  view_15 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 3072]);  addmm_5 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_16, 0.5)
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(view_16, 3.0)
        mul_5 = torch.ops.aten.mul.Tensor(pow_1, 0.044715);  pow_1 = None
        add_9 = torch.ops.aten.add.Tensor(view_16, mul_5);  view_16 = mul_5 = None
        mul_6 = torch.ops.aten.mul.Tensor(add_9, 0.7978845608028654);  add_9 = None
        tanh = torch.ops.aten.tanh.default(mul_6);  mul_6 = None
        add_10 = torch.ops.aten.add.Tensor(tanh, 1.0);  tanh = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_4, add_10);  mul_4 = add_10 = None
        view_17 = torch.ops.aten.reshape.default(mul_7, [64, 3072]);  mul_7 = None
        permute_10 = self._frozen_param35
        addmm_6 = torch.ops.aten.addmm.default(arg20_1, view_17, permute_10);  view_17 = None
        view_18 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 768]);  addmm_6 = None
        add_11 = torch.ops.aten.add.Tensor(view_18, add_8);  view_18 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_2[0]
        getitem_9 = var_mean_2[1];  var_mean_2 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_11, getitem_9);  add_11 = getitem_9 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg21_1);  mul_8 = None
        add_13 = torch.ops.aten.add.Tensor(mul_9, arg22_1);  mul_9 = None
        view_19 = torch.ops.aten.reshape.default(add_13, [64, 768])
        cat_default_20 = self._frozen_param38
        cat_default_21 = self._frozen_param39
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_19, cat_default_20);  cat_default_21 = view_19 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [768, 768, 768], 1);  addmm_default_10 = None
        getitem_128 = split_with_sizes_default_10[0]
        getitem_129 = split_with_sizes_default_10[1]
        getitem_130 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_20 = torch.ops.aten.reshape.default(getitem_129, [2, 32, 768]);  getitem_129 = None
        view_21 = torch.ops.aten.reshape.default(view_20, [2, 32, -1, 64]);  view_20 = None
        permute_12 = torch.ops.aten.permute.default(view_21, [0, 2, 1, 3]);  view_21 = None
        view_23 = torch.ops.aten.reshape.default(getitem_130, [2, 32, 768]);  getitem_130 = None
        view_24 = torch.ops.aten.reshape.default(view_23, [2, 32, -1, 64]);  view_23 = None
        permute_14 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        view_26 = torch.ops.aten.reshape.default(getitem_128, [2, 32, 768]);  getitem_128 = None
        view_27 = torch.ops.aten.reshape.default(view_26, [2, 32, -1, 64]);  view_26 = None
        permute_16 = torch.ops.aten.permute.default(view_27, [0, 2, 1, 3]);  view_27 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_12, permute_14, permute_16, expand_3, False, scale = 0.125);  permute_12 = permute_14 = permute_16 = None
        getitem_10 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_17 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_29 = torch.ops.aten.reshape.default(permute_17, [2, 32, -1]);  permute_17 = None
        view_30 = torch.ops.aten.reshape.default(view_29, [64, 768]);  view_29 = None
        addmm_10 = torch.ops.aten.addmm.default(arg14_1, view_30, permute_8);  view_30 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 768]);  addmm_10 = None
        add_14 = torch.ops.aten.add.Tensor(add_13, view_31);  add_13 = view_31 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_14, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_3[0]
        getitem_15 = var_mean_3[1];  var_mean_3 = None
        add_15 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_14, getitem_15);  add_14 = getitem_15 = None
        mul_10 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_11 = torch.ops.aten.mul.Tensor(mul_10, arg15_1);  mul_10 = None
        add_16 = torch.ops.aten.add.Tensor(mul_11, arg16_1);  mul_11 = None
        view_32 = torch.ops.aten.reshape.default(add_16, [64, 768])
        addmm_11 = torch.ops.aten.addmm.default(arg18_1, view_32, permute_9);  view_32 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 3072]);  addmm_11 = None
        mul_12 = torch.ops.aten.mul.Tensor(view_33, 0.5)
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(view_33, 3.0)
        mul_13 = torch.ops.aten.mul.Tensor(pow_2, 0.044715);  pow_2 = None
        add_17 = torch.ops.aten.add.Tensor(view_33, mul_13);  view_33 = mul_13 = None
        mul_14 = torch.ops.aten.mul.Tensor(add_17, 0.7978845608028654);  add_17 = None
        tanh_1 = torch.ops.aten.tanh.default(mul_14);  mul_14 = None
        add_18 = torch.ops.aten.add.Tensor(tanh_1, 1.0);  tanh_1 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_12, add_18);  mul_12 = add_18 = None
        view_34 = torch.ops.aten.reshape.default(mul_15, [64, 3072]);  mul_15 = None
        addmm_12 = torch.ops.aten.addmm.default(arg20_1, view_34, permute_10);  view_34 = None
        view_35 = torch.ops.aten.reshape.default(addmm_12, [2, 32, 768]);  addmm_12 = None
        add_19 = torch.ops.aten.add.Tensor(view_35, add_16);  view_35 = add_16 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_4[0]
        getitem_17 = var_mean_4[1];  var_mean_4 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_19, getitem_17);  add_19 = getitem_17 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg21_1);  mul_16 = None
        add_21 = torch.ops.aten.add.Tensor(mul_17, arg22_1);  mul_17 = None
        view_36 = torch.ops.aten.reshape.default(add_21, [64, 768])
        cat_default_18 = self._frozen_param40
        cat_default_19 = self._frozen_param41
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_36, cat_default_18);  cat_default_19 = view_36 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [768, 768, 768], 1);  addmm_default_9 = None
        getitem_125 = split_with_sizes_default_9[0]
        getitem_126 = split_with_sizes_default_9[1]
        getitem_127 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_37 = torch.ops.aten.reshape.default(getitem_126, [2, 32, 768]);  getitem_126 = None
        view_38 = torch.ops.aten.reshape.default(view_37, [2, 32, -1, 64]);  view_37 = None
        permute_22 = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3]);  view_38 = None
        view_40 = torch.ops.aten.reshape.default(getitem_127, [2, 32, 768]);  getitem_127 = None
        view_41 = torch.ops.aten.reshape.default(view_40, [2, 32, -1, 64]);  view_40 = None
        permute_24 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3]);  view_41 = None
        view_43 = torch.ops.aten.reshape.default(getitem_125, [2, 32, 768]);  getitem_125 = None
        view_44 = torch.ops.aten.reshape.default(view_43, [2, 32, -1, 64]);  view_43 = None
        permute_26 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_24, permute_26, expand_3, False, scale = 0.125);  permute_22 = permute_24 = permute_26 = None
        getitem_18 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_27 = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_46 = torch.ops.aten.reshape.default(permute_27, [2, 32, -1]);  permute_27 = None
        view_47 = torch.ops.aten.reshape.default(view_46, [64, 768]);  view_46 = None
        addmm_16 = torch.ops.aten.addmm.default(arg14_1, view_47, permute_8);  view_47 = None
        view_48 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 768]);  addmm_16 = None
        add_22 = torch.ops.aten.add.Tensor(add_21, view_48);  add_21 = view_48 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_5[0]
        getitem_23 = var_mean_5[1];  var_mean_5 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_22, getitem_23);  add_22 = getitem_23 = None
        mul_18 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, arg15_1);  mul_18 = None
        add_24 = torch.ops.aten.add.Tensor(mul_19, arg16_1);  mul_19 = None
        view_49 = torch.ops.aten.reshape.default(add_24, [64, 768])
        addmm_17 = torch.ops.aten.addmm.default(arg18_1, view_49, permute_9);  view_49 = None
        view_50 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 3072]);  addmm_17 = None
        mul_20 = torch.ops.aten.mul.Tensor(view_50, 0.5)
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(view_50, 3.0)
        mul_21 = torch.ops.aten.mul.Tensor(pow_3, 0.044715);  pow_3 = None
        add_25 = torch.ops.aten.add.Tensor(view_50, mul_21);  view_50 = mul_21 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_25, 0.7978845608028654);  add_25 = None
        tanh_2 = torch.ops.aten.tanh.default(mul_22);  mul_22 = None
        add_26 = torch.ops.aten.add.Tensor(tanh_2, 1.0);  tanh_2 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_20, add_26);  mul_20 = add_26 = None
        view_51 = torch.ops.aten.reshape.default(mul_23, [64, 3072]);  mul_23 = None
        addmm_18 = torch.ops.aten.addmm.default(arg20_1, view_51, permute_10);  view_51 = None
        view_52 = torch.ops.aten.reshape.default(addmm_18, [2, 32, 768]);  addmm_18 = None
        add_27 = torch.ops.aten.add.Tensor(view_52, add_24);  view_52 = add_24 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_6[0]
        getitem_25 = var_mean_6[1];  var_mean_6 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_27, getitem_25);  add_27 = getitem_25 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg21_1);  mul_24 = None
        add_29 = torch.ops.aten.add.Tensor(mul_25, arg22_1);  mul_25 = None
        view_53 = torch.ops.aten.reshape.default(add_29, [64, 768])
        cat_default_16 = self._frozen_param42
        cat_default_17 = self._frozen_param43
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_53, cat_default_16);  cat_default_17 = view_53 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [768, 768, 768], 1);  addmm_default_8 = None
        getitem_122 = split_with_sizes_default_8[0]
        getitem_123 = split_with_sizes_default_8[1]
        getitem_124 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_54 = torch.ops.aten.reshape.default(getitem_123, [2, 32, 768]);  getitem_123 = None
        view_55 = torch.ops.aten.reshape.default(view_54, [2, 32, -1, 64]);  view_54 = None
        permute_32 = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None
        view_57 = torch.ops.aten.reshape.default(getitem_124, [2, 32, 768]);  getitem_124 = None
        view_58 = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 64]);  view_57 = None
        permute_34 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        view_60 = torch.ops.aten.reshape.default(getitem_122, [2, 32, 768]);  getitem_122 = None
        view_61 = torch.ops.aten.reshape.default(view_60, [2, 32, -1, 64]);  view_60 = None
        permute_36 = torch.ops.aten.permute.default(view_61, [0, 2, 1, 3]);  view_61 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_32, permute_34, permute_36, expand_3, False, scale = 0.125);  permute_32 = permute_34 = permute_36 = None
        getitem_26 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_37 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        view_63 = torch.ops.aten.reshape.default(permute_37, [2, 32, -1]);  permute_37 = None
        view_64 = torch.ops.aten.reshape.default(view_63, [64, 768]);  view_63 = None
        addmm_22 = torch.ops.aten.addmm.default(arg14_1, view_64, permute_8);  view_64 = None
        view_65 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 768]);  addmm_22 = None
        add_30 = torch.ops.aten.add.Tensor(add_29, view_65);  add_29 = view_65 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_30, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_7[0]
        getitem_31 = var_mean_7[1];  var_mean_7 = None
        add_31 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_30, getitem_31);  add_30 = getitem_31 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg15_1);  mul_26 = None
        add_32 = torch.ops.aten.add.Tensor(mul_27, arg16_1);  mul_27 = None
        view_66 = torch.ops.aten.reshape.default(add_32, [64, 768])
        addmm_23 = torch.ops.aten.addmm.default(arg18_1, view_66, permute_9);  view_66 = None
        view_67 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 3072]);  addmm_23 = None
        mul_28 = torch.ops.aten.mul.Tensor(view_67, 0.5)
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(view_67, 3.0)
        mul_29 = torch.ops.aten.mul.Tensor(pow_4, 0.044715);  pow_4 = None
        add_33 = torch.ops.aten.add.Tensor(view_67, mul_29);  view_67 = mul_29 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_33, 0.7978845608028654);  add_33 = None
        tanh_3 = torch.ops.aten.tanh.default(mul_30);  mul_30 = None
        add_34 = torch.ops.aten.add.Tensor(tanh_3, 1.0);  tanh_3 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_28, add_34);  mul_28 = add_34 = None
        view_68 = torch.ops.aten.reshape.default(mul_31, [64, 3072]);  mul_31 = None
        addmm_24 = torch.ops.aten.addmm.default(arg20_1, view_68, permute_10);  view_68 = None
        view_69 = torch.ops.aten.reshape.default(addmm_24, [2, 32, 768]);  addmm_24 = None
        add_35 = torch.ops.aten.add.Tensor(view_69, add_32);  view_69 = add_32 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_8[0]
        getitem_33 = var_mean_8[1];  var_mean_8 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_35, getitem_33);  add_35 = getitem_33 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg21_1);  mul_32 = None
        add_37 = torch.ops.aten.add.Tensor(mul_33, arg22_1);  mul_33 = None
        view_70 = torch.ops.aten.reshape.default(add_37, [64, 768])
        cat_default_14 = self._frozen_param44
        cat_default_15 = self._frozen_param45
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_70, cat_default_14);  cat_default_15 = view_70 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [768, 768, 768], 1);  addmm_default_7 = None
        getitem_119 = split_with_sizes_default_7[0]
        getitem_120 = split_with_sizes_default_7[1]
        getitem_121 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_71 = torch.ops.aten.reshape.default(getitem_120, [2, 32, 768]);  getitem_120 = None
        view_72 = torch.ops.aten.reshape.default(view_71, [2, 32, -1, 64]);  view_71 = None
        permute_42 = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None
        view_74 = torch.ops.aten.reshape.default(getitem_121, [2, 32, 768]);  getitem_121 = None
        view_75 = torch.ops.aten.reshape.default(view_74, [2, 32, -1, 64]);  view_74 = None
        permute_44 = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None
        view_77 = torch.ops.aten.reshape.default(getitem_119, [2, 32, 768]);  getitem_119 = None
        view_78 = torch.ops.aten.reshape.default(view_77, [2, 32, -1, 64]);  view_77 = None
        permute_46 = torch.ops.aten.permute.default(view_78, [0, 2, 1, 3]);  view_78 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_42, permute_44, permute_46, expand_3, False, scale = 0.125);  permute_42 = permute_44 = permute_46 = None
        getitem_34 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_47 = torch.ops.aten.permute.default(getitem_34, [0, 2, 1, 3]);  getitem_34 = None
        view_80 = torch.ops.aten.reshape.default(permute_47, [2, 32, -1]);  permute_47 = None
        view_81 = torch.ops.aten.reshape.default(view_80, [64, 768]);  view_80 = None
        addmm_28 = torch.ops.aten.addmm.default(arg14_1, view_81, permute_8);  view_81 = None
        view_82 = torch.ops.aten.reshape.default(addmm_28, [2, 32, 768]);  addmm_28 = None
        add_38 = torch.ops.aten.add.Tensor(add_37, view_82);  add_37 = view_82 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_9[0]
        getitem_39 = var_mean_9[1];  var_mean_9 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_38, getitem_39);  add_38 = getitem_39 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, arg15_1);  mul_34 = None
        add_40 = torch.ops.aten.add.Tensor(mul_35, arg16_1);  mul_35 = None
        view_83 = torch.ops.aten.reshape.default(add_40, [64, 768])
        addmm_29 = torch.ops.aten.addmm.default(arg18_1, view_83, permute_9);  view_83 = None
        view_84 = torch.ops.aten.reshape.default(addmm_29, [2, 32, 3072]);  addmm_29 = None
        mul_36 = torch.ops.aten.mul.Tensor(view_84, 0.5)
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(view_84, 3.0)
        mul_37 = torch.ops.aten.mul.Tensor(pow_5, 0.044715);  pow_5 = None
        add_41 = torch.ops.aten.add.Tensor(view_84, mul_37);  view_84 = mul_37 = None
        mul_38 = torch.ops.aten.mul.Tensor(add_41, 0.7978845608028654);  add_41 = None
        tanh_4 = torch.ops.aten.tanh.default(mul_38);  mul_38 = None
        add_42 = torch.ops.aten.add.Tensor(tanh_4, 1.0);  tanh_4 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_36, add_42);  mul_36 = add_42 = None
        view_85 = torch.ops.aten.reshape.default(mul_39, [64, 3072]);  mul_39 = None
        addmm_30 = torch.ops.aten.addmm.default(arg20_1, view_85, permute_10);  view_85 = None
        view_86 = torch.ops.aten.reshape.default(addmm_30, [2, 32, 768]);  addmm_30 = None
        add_43 = torch.ops.aten.add.Tensor(view_86, add_40);  view_86 = add_40 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_43, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_10[0]
        getitem_41 = var_mean_10[1];  var_mean_10 = None
        add_44 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_43, getitem_41);  add_43 = getitem_41 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg21_1);  mul_40 = None
        add_45 = torch.ops.aten.add.Tensor(mul_41, arg22_1);  mul_41 = None
        view_87 = torch.ops.aten.reshape.default(add_45, [64, 768])
        cat_default_12 = self._frozen_param46
        cat_default_13 = self._frozen_param47
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_87, cat_default_12);  cat_default_13 = view_87 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [768, 768, 768], 1);  addmm_default_6 = None
        getitem_116 = split_with_sizes_default_6[0]
        getitem_117 = split_with_sizes_default_6[1]
        getitem_118 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_88 = torch.ops.aten.reshape.default(getitem_117, [2, 32, 768]);  getitem_117 = None
        view_89 = torch.ops.aten.reshape.default(view_88, [2, 32, -1, 64]);  view_88 = None
        permute_52 = torch.ops.aten.permute.default(view_89, [0, 2, 1, 3]);  view_89 = None
        view_91 = torch.ops.aten.reshape.default(getitem_118, [2, 32, 768]);  getitem_118 = None
        view_92 = torch.ops.aten.reshape.default(view_91, [2, 32, -1, 64]);  view_91 = None
        permute_54 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        view_94 = torch.ops.aten.reshape.default(getitem_116, [2, 32, 768]);  getitem_116 = None
        view_95 = torch.ops.aten.reshape.default(view_94, [2, 32, -1, 64]);  view_94 = None
        permute_56 = torch.ops.aten.permute.default(view_95, [0, 2, 1, 3]);  view_95 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_52, permute_54, permute_56, expand_3, False, scale = 0.125);  permute_52 = permute_54 = permute_56 = None
        getitem_42 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_57 = torch.ops.aten.permute.default(getitem_42, [0, 2, 1, 3]);  getitem_42 = None
        view_97 = torch.ops.aten.reshape.default(permute_57, [2, 32, -1]);  permute_57 = None
        view_98 = torch.ops.aten.reshape.default(view_97, [64, 768]);  view_97 = None
        addmm_34 = torch.ops.aten.addmm.default(arg14_1, view_98, permute_8);  view_98 = None
        view_99 = torch.ops.aten.reshape.default(addmm_34, [2, 32, 768]);  addmm_34 = None
        add_46 = torch.ops.aten.add.Tensor(add_45, view_99);  add_45 = view_99 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_11[0]
        getitem_47 = var_mean_11[1];  var_mean_11 = None
        add_47 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_46, getitem_47);  add_46 = getitem_47 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg15_1);  mul_42 = None
        add_48 = torch.ops.aten.add.Tensor(mul_43, arg16_1);  mul_43 = None
        view_100 = torch.ops.aten.reshape.default(add_48, [64, 768])
        addmm_35 = torch.ops.aten.addmm.default(arg18_1, view_100, permute_9);  view_100 = None
        view_101 = torch.ops.aten.reshape.default(addmm_35, [2, 32, 3072]);  addmm_35 = None
        mul_44 = torch.ops.aten.mul.Tensor(view_101, 0.5)
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(view_101, 3.0)
        mul_45 = torch.ops.aten.mul.Tensor(pow_6, 0.044715);  pow_6 = None
        add_49 = torch.ops.aten.add.Tensor(view_101, mul_45);  view_101 = mul_45 = None
        mul_46 = torch.ops.aten.mul.Tensor(add_49, 0.7978845608028654);  add_49 = None
        tanh_5 = torch.ops.aten.tanh.default(mul_46);  mul_46 = None
        add_50 = torch.ops.aten.add.Tensor(tanh_5, 1.0);  tanh_5 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_44, add_50);  mul_44 = add_50 = None
        view_102 = torch.ops.aten.reshape.default(mul_47, [64, 3072]);  mul_47 = None
        addmm_36 = torch.ops.aten.addmm.default(arg20_1, view_102, permute_10);  view_102 = None
        view_103 = torch.ops.aten.reshape.default(addmm_36, [2, 32, 768]);  addmm_36 = None
        add_51 = torch.ops.aten.add.Tensor(view_103, add_48);  view_103 = add_48 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_12[0]
        getitem_49 = var_mean_12[1];  var_mean_12 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_51, getitem_49);  add_51 = getitem_49 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg21_1);  mul_48 = None
        add_53 = torch.ops.aten.add.Tensor(mul_49, arg22_1);  mul_49 = None
        view_104 = torch.ops.aten.reshape.default(add_53, [64, 768])
        cat_default_10 = self._frozen_param48
        cat_default_11 = self._frozen_param49
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_104, cat_default_10);  cat_default_11 = view_104 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [768, 768, 768], 1);  addmm_default_5 = None
        getitem_113 = split_with_sizes_default_5[0]
        getitem_114 = split_with_sizes_default_5[1]
        getitem_115 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_105 = torch.ops.aten.reshape.default(getitem_114, [2, 32, 768]);  getitem_114 = None
        view_106 = torch.ops.aten.reshape.default(view_105, [2, 32, -1, 64]);  view_105 = None
        permute_62 = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None
        view_108 = torch.ops.aten.reshape.default(getitem_115, [2, 32, 768]);  getitem_115 = None
        view_109 = torch.ops.aten.reshape.default(view_108, [2, 32, -1, 64]);  view_108 = None
        permute_64 = torch.ops.aten.permute.default(view_109, [0, 2, 1, 3]);  view_109 = None
        view_111 = torch.ops.aten.reshape.default(getitem_113, [2, 32, 768]);  getitem_113 = None
        view_112 = torch.ops.aten.reshape.default(view_111, [2, 32, -1, 64]);  view_111 = None
        permute_66 = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_62, permute_64, permute_66, expand_3, False, scale = 0.125);  permute_62 = permute_64 = permute_66 = None
        getitem_50 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_67 = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None
        view_114 = torch.ops.aten.reshape.default(permute_67, [2, 32, -1]);  permute_67 = None
        view_115 = torch.ops.aten.reshape.default(view_114, [64, 768]);  view_114 = None
        addmm_40 = torch.ops.aten.addmm.default(arg14_1, view_115, permute_8);  view_115 = None
        view_116 = torch.ops.aten.reshape.default(addmm_40, [2, 32, 768]);  addmm_40 = None
        add_54 = torch.ops.aten.add.Tensor(add_53, view_116);  add_53 = view_116 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_54, [2], correction = 0, keepdim = True)
        getitem_54 = var_mean_13[0]
        getitem_55 = var_mean_13[1];  var_mean_13 = None
        add_55 = torch.ops.aten.add.Tensor(getitem_54, 1e-12);  getitem_54 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_54, getitem_55);  add_54 = getitem_55 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, arg15_1);  mul_50 = None
        add_56 = torch.ops.aten.add.Tensor(mul_51, arg16_1);  mul_51 = None
        view_117 = torch.ops.aten.reshape.default(add_56, [64, 768])
        addmm_41 = torch.ops.aten.addmm.default(arg18_1, view_117, permute_9);  view_117 = None
        view_118 = torch.ops.aten.reshape.default(addmm_41, [2, 32, 3072]);  addmm_41 = None
        mul_52 = torch.ops.aten.mul.Tensor(view_118, 0.5)
        pow_7 = torch.ops.aten.pow.Tensor_Scalar(view_118, 3.0)
        mul_53 = torch.ops.aten.mul.Tensor(pow_7, 0.044715);  pow_7 = None
        add_57 = torch.ops.aten.add.Tensor(view_118, mul_53);  view_118 = mul_53 = None
        mul_54 = torch.ops.aten.mul.Tensor(add_57, 0.7978845608028654);  add_57 = None
        tanh_6 = torch.ops.aten.tanh.default(mul_54);  mul_54 = None
        add_58 = torch.ops.aten.add.Tensor(tanh_6, 1.0);  tanh_6 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_52, add_58);  mul_52 = add_58 = None
        view_119 = torch.ops.aten.reshape.default(mul_55, [64, 3072]);  mul_55 = None
        addmm_42 = torch.ops.aten.addmm.default(arg20_1, view_119, permute_10);  view_119 = None
        view_120 = torch.ops.aten.reshape.default(addmm_42, [2, 32, 768]);  addmm_42 = None
        add_59 = torch.ops.aten.add.Tensor(view_120, add_56);  view_120 = add_56 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_56 = var_mean_14[0]
        getitem_57 = var_mean_14[1];  var_mean_14 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_56, 1e-12);  getitem_56 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_59, getitem_57);  add_59 = getitem_57 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg21_1);  mul_56 = None
        add_61 = torch.ops.aten.add.Tensor(mul_57, arg22_1);  mul_57 = None
        view_121 = torch.ops.aten.reshape.default(add_61, [64, 768])
        cat_default_8 = self._frozen_param50
        cat_default_9 = self._frozen_param51
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_121, cat_default_8);  cat_default_9 = view_121 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [768, 768, 768], 1);  addmm_default_4 = None
        getitem_110 = split_with_sizes_default_4[0]
        getitem_111 = split_with_sizes_default_4[1]
        getitem_112 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_122 = torch.ops.aten.reshape.default(getitem_111, [2, 32, 768]);  getitem_111 = None
        view_123 = torch.ops.aten.reshape.default(view_122, [2, 32, -1, 64]);  view_122 = None
        permute_72 = torch.ops.aten.permute.default(view_123, [0, 2, 1, 3]);  view_123 = None
        view_125 = torch.ops.aten.reshape.default(getitem_112, [2, 32, 768]);  getitem_112 = None
        view_126 = torch.ops.aten.reshape.default(view_125, [2, 32, -1, 64]);  view_125 = None
        permute_74 = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None
        view_128 = torch.ops.aten.reshape.default(getitem_110, [2, 32, 768]);  getitem_110 = None
        view_129 = torch.ops.aten.reshape.default(view_128, [2, 32, -1, 64]);  view_128 = None
        permute_76 = torch.ops.aten.permute.default(view_129, [0, 2, 1, 3]);  view_129 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_72, permute_74, permute_76, expand_3, False, scale = 0.125);  permute_72 = permute_74 = permute_76 = None
        getitem_58 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_77 = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None
        view_131 = torch.ops.aten.reshape.default(permute_77, [2, 32, -1]);  permute_77 = None
        view_132 = torch.ops.aten.reshape.default(view_131, [64, 768]);  view_131 = None
        addmm_46 = torch.ops.aten.addmm.default(arg14_1, view_132, permute_8);  view_132 = None
        view_133 = torch.ops.aten.reshape.default(addmm_46, [2, 32, 768]);  addmm_46 = None
        add_62 = torch.ops.aten.add.Tensor(add_61, view_133);  add_61 = view_133 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_62 = var_mean_15[0]
        getitem_63 = var_mean_15[1];  var_mean_15 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_62, 1e-12);  getitem_62 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_62, getitem_63);  add_62 = getitem_63 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg15_1);  mul_58 = None
        add_64 = torch.ops.aten.add.Tensor(mul_59, arg16_1);  mul_59 = None
        view_134 = torch.ops.aten.reshape.default(add_64, [64, 768])
        addmm_47 = torch.ops.aten.addmm.default(arg18_1, view_134, permute_9);  view_134 = None
        view_135 = torch.ops.aten.reshape.default(addmm_47, [2, 32, 3072]);  addmm_47 = None
        mul_60 = torch.ops.aten.mul.Tensor(view_135, 0.5)
        pow_8 = torch.ops.aten.pow.Tensor_Scalar(view_135, 3.0)
        mul_61 = torch.ops.aten.mul.Tensor(pow_8, 0.044715);  pow_8 = None
        add_65 = torch.ops.aten.add.Tensor(view_135, mul_61);  view_135 = mul_61 = None
        mul_62 = torch.ops.aten.mul.Tensor(add_65, 0.7978845608028654);  add_65 = None
        tanh_7 = torch.ops.aten.tanh.default(mul_62);  mul_62 = None
        add_66 = torch.ops.aten.add.Tensor(tanh_7, 1.0);  tanh_7 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_60, add_66);  mul_60 = add_66 = None
        view_136 = torch.ops.aten.reshape.default(mul_63, [64, 3072]);  mul_63 = None
        addmm_48 = torch.ops.aten.addmm.default(arg20_1, view_136, permute_10);  view_136 = None
        view_137 = torch.ops.aten.reshape.default(addmm_48, [2, 32, 768]);  addmm_48 = None
        add_67 = torch.ops.aten.add.Tensor(view_137, add_64);  view_137 = add_64 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_67, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_16[0]
        getitem_65 = var_mean_16[1];  var_mean_16 = None
        add_68 = torch.ops.aten.add.Tensor(getitem_64, 1e-12);  getitem_64 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_67, getitem_65);  add_67 = getitem_65 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg21_1);  mul_64 = None
        add_69 = torch.ops.aten.add.Tensor(mul_65, arg22_1);  mul_65 = None
        view_138 = torch.ops.aten.reshape.default(add_69, [64, 768])
        cat_default_6 = self._frozen_param52
        cat_default_7 = self._frozen_param53
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_138, cat_default_6);  cat_default_7 = view_138 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [768, 768, 768], 1);  addmm_default_3 = None
        getitem_107 = split_with_sizes_default_3[0]
        getitem_108 = split_with_sizes_default_3[1]
        getitem_109 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_139 = torch.ops.aten.reshape.default(getitem_108, [2, 32, 768]);  getitem_108 = None
        view_140 = torch.ops.aten.reshape.default(view_139, [2, 32, -1, 64]);  view_139 = None
        permute_82 = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None
        view_142 = torch.ops.aten.reshape.default(getitem_109, [2, 32, 768]);  getitem_109 = None
        view_143 = torch.ops.aten.reshape.default(view_142, [2, 32, -1, 64]);  view_142 = None
        permute_84 = torch.ops.aten.permute.default(view_143, [0, 2, 1, 3]);  view_143 = None
        view_145 = torch.ops.aten.reshape.default(getitem_107, [2, 32, 768]);  getitem_107 = None
        view_146 = torch.ops.aten.reshape.default(view_145, [2, 32, -1, 64]);  view_145 = None
        permute_86 = torch.ops.aten.permute.default(view_146, [0, 2, 1, 3]);  view_146 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_82, permute_84, permute_86, expand_3, False, scale = 0.125);  permute_82 = permute_84 = permute_86 = None
        getitem_66 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_87 = torch.ops.aten.permute.default(getitem_66, [0, 2, 1, 3]);  getitem_66 = None
        view_148 = torch.ops.aten.reshape.default(permute_87, [2, 32, -1]);  permute_87 = None
        view_149 = torch.ops.aten.reshape.default(view_148, [64, 768]);  view_148 = None
        addmm_52 = torch.ops.aten.addmm.default(arg14_1, view_149, permute_8);  view_149 = None
        view_150 = torch.ops.aten.reshape.default(addmm_52, [2, 32, 768]);  addmm_52 = None
        add_70 = torch.ops.aten.add.Tensor(add_69, view_150);  add_69 = view_150 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_17[0]
        getitem_71 = var_mean_17[1];  var_mean_17 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_70, 1e-12);  getitem_70 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_70, getitem_71);  add_70 = getitem_71 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, arg15_1);  mul_66 = None
        add_72 = torch.ops.aten.add.Tensor(mul_67, arg16_1);  mul_67 = None
        view_151 = torch.ops.aten.reshape.default(add_72, [64, 768])
        addmm_53 = torch.ops.aten.addmm.default(arg18_1, view_151, permute_9);  view_151 = None
        view_152 = torch.ops.aten.reshape.default(addmm_53, [2, 32, 3072]);  addmm_53 = None
        mul_68 = torch.ops.aten.mul.Tensor(view_152, 0.5)
        pow_9 = torch.ops.aten.pow.Tensor_Scalar(view_152, 3.0)
        mul_69 = torch.ops.aten.mul.Tensor(pow_9, 0.044715);  pow_9 = None
        add_73 = torch.ops.aten.add.Tensor(view_152, mul_69);  view_152 = mul_69 = None
        mul_70 = torch.ops.aten.mul.Tensor(add_73, 0.7978845608028654);  add_73 = None
        tanh_8 = torch.ops.aten.tanh.default(mul_70);  mul_70 = None
        add_74 = torch.ops.aten.add.Tensor(tanh_8, 1.0);  tanh_8 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_68, add_74);  mul_68 = add_74 = None
        view_153 = torch.ops.aten.reshape.default(mul_71, [64, 3072]);  mul_71 = None
        addmm_54 = torch.ops.aten.addmm.default(arg20_1, view_153, permute_10);  view_153 = None
        view_154 = torch.ops.aten.reshape.default(addmm_54, [2, 32, 768]);  addmm_54 = None
        add_75 = torch.ops.aten.add.Tensor(view_154, add_72);  view_154 = add_72 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_75, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_18[0]
        getitem_73 = var_mean_18[1];  var_mean_18 = None
        add_76 = torch.ops.aten.add.Tensor(getitem_72, 1e-12);  getitem_72 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_75, getitem_73);  add_75 = getitem_73 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg21_1);  mul_72 = None
        add_77 = torch.ops.aten.add.Tensor(mul_73, arg22_1);  mul_73 = None
        view_155 = torch.ops.aten.reshape.default(add_77, [64, 768])
        cat_default_4 = self._frozen_param54
        cat_default_5 = self._frozen_param55
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_155, cat_default_4);  cat_default_5 = view_155 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [768, 768, 768], 1);  addmm_default_2 = None
        getitem_104 = split_with_sizes_default_2[0]
        getitem_105 = split_with_sizes_default_2[1]
        getitem_106 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_156 = torch.ops.aten.reshape.default(getitem_105, [2, 32, 768]);  getitem_105 = None
        view_157 = torch.ops.aten.reshape.default(view_156, [2, 32, -1, 64]);  view_156 = None
        permute_92 = torch.ops.aten.permute.default(view_157, [0, 2, 1, 3]);  view_157 = None
        view_159 = torch.ops.aten.reshape.default(getitem_106, [2, 32, 768]);  getitem_106 = None
        view_160 = torch.ops.aten.reshape.default(view_159, [2, 32, -1, 64]);  view_159 = None
        permute_94 = torch.ops.aten.permute.default(view_160, [0, 2, 1, 3]);  view_160 = None
        view_162 = torch.ops.aten.reshape.default(getitem_104, [2, 32, 768]);  getitem_104 = None
        view_163 = torch.ops.aten.reshape.default(view_162, [2, 32, -1, 64]);  view_162 = None
        permute_96 = torch.ops.aten.permute.default(view_163, [0, 2, 1, 3]);  view_163 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_92, permute_94, permute_96, expand_3, False, scale = 0.125);  permute_92 = permute_94 = permute_96 = None
        getitem_74 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_97 = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None
        view_165 = torch.ops.aten.reshape.default(permute_97, [2, 32, -1]);  permute_97 = None
        view_166 = torch.ops.aten.reshape.default(view_165, [64, 768]);  view_165 = None
        addmm_58 = torch.ops.aten.addmm.default(arg14_1, view_166, permute_8);  view_166 = None
        view_167 = torch.ops.aten.reshape.default(addmm_58, [2, 32, 768]);  addmm_58 = None
        add_78 = torch.ops.aten.add.Tensor(add_77, view_167);  add_77 = view_167 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_78, [2], correction = 0, keepdim = True)
        getitem_78 = var_mean_19[0]
        getitem_79 = var_mean_19[1];  var_mean_19 = None
        add_79 = torch.ops.aten.add.Tensor(getitem_78, 1e-12);  getitem_78 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_78, getitem_79);  add_78 = getitem_79 = None
        mul_74 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, arg15_1);  mul_74 = None
        add_80 = torch.ops.aten.add.Tensor(mul_75, arg16_1);  mul_75 = None
        view_168 = torch.ops.aten.reshape.default(add_80, [64, 768])
        addmm_59 = torch.ops.aten.addmm.default(arg18_1, view_168, permute_9);  view_168 = None
        view_169 = torch.ops.aten.reshape.default(addmm_59, [2, 32, 3072]);  addmm_59 = None
        mul_76 = torch.ops.aten.mul.Tensor(view_169, 0.5)
        pow_10 = torch.ops.aten.pow.Tensor_Scalar(view_169, 3.0)
        mul_77 = torch.ops.aten.mul.Tensor(pow_10, 0.044715);  pow_10 = None
        add_81 = torch.ops.aten.add.Tensor(view_169, mul_77);  view_169 = mul_77 = None
        mul_78 = torch.ops.aten.mul.Tensor(add_81, 0.7978845608028654);  add_81 = None
        tanh_9 = torch.ops.aten.tanh.default(mul_78);  mul_78 = None
        add_82 = torch.ops.aten.add.Tensor(tanh_9, 1.0);  tanh_9 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_76, add_82);  mul_76 = add_82 = None
        view_170 = torch.ops.aten.reshape.default(mul_79, [64, 3072]);  mul_79 = None
        addmm_60 = torch.ops.aten.addmm.default(arg20_1, view_170, permute_10);  view_170 = None
        view_171 = torch.ops.aten.reshape.default(addmm_60, [2, 32, 768]);  addmm_60 = None
        add_83 = torch.ops.aten.add.Tensor(view_171, add_80);  view_171 = add_80 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_20[0]
        getitem_81 = var_mean_20[1];  var_mean_20 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_80, 1e-12);  getitem_80 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_83, getitem_81);  add_83 = getitem_81 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, arg21_1);  mul_80 = None
        add_85 = torch.ops.aten.add.Tensor(mul_81, arg22_1);  mul_81 = None
        view_172 = torch.ops.aten.reshape.default(add_85, [64, 768])
        cat_default_2 = self._frozen_param56
        cat_default_3 = self._frozen_param57
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_172, cat_default_2);  cat_default_3 = view_172 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [768, 768, 768], 1);  addmm_default_1 = None
        getitem_101 = split_with_sizes_default_1[0]
        getitem_102 = split_with_sizes_default_1[1]
        getitem_103 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_173 = torch.ops.aten.reshape.default(getitem_102, [2, 32, 768]);  getitem_102 = None
        view_174 = torch.ops.aten.reshape.default(view_173, [2, 32, -1, 64]);  view_173 = None
        permute_102 = torch.ops.aten.permute.default(view_174, [0, 2, 1, 3]);  view_174 = None
        view_176 = torch.ops.aten.reshape.default(getitem_103, [2, 32, 768]);  getitem_103 = None
        view_177 = torch.ops.aten.reshape.default(view_176, [2, 32, -1, 64]);  view_176 = None
        permute_104 = torch.ops.aten.permute.default(view_177, [0, 2, 1, 3]);  view_177 = None
        view_179 = torch.ops.aten.reshape.default(getitem_101, [2, 32, 768]);  getitem_101 = None
        view_180 = torch.ops.aten.reshape.default(view_179, [2, 32, -1, 64]);  view_179 = None
        permute_106 = torch.ops.aten.permute.default(view_180, [0, 2, 1, 3]);  view_180 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_102, permute_104, permute_106, expand_3, False, scale = 0.125);  permute_102 = permute_104 = permute_106 = None
        getitem_82 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_107 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_182 = torch.ops.aten.reshape.default(permute_107, [2, 32, -1]);  permute_107 = None
        view_183 = torch.ops.aten.reshape.default(view_182, [64, 768]);  view_182 = None
        addmm_64 = torch.ops.aten.addmm.default(arg14_1, view_183, permute_8);  view_183 = None
        view_184 = torch.ops.aten.reshape.default(addmm_64, [2, 32, 768]);  addmm_64 = None
        add_86 = torch.ops.aten.add.Tensor(add_85, view_184);  add_85 = view_184 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_86, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_21[0]
        getitem_87 = var_mean_21[1];  var_mean_21 = None
        add_87 = torch.ops.aten.add.Tensor(getitem_86, 1e-12);  getitem_86 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_86, getitem_87);  add_86 = getitem_87 = None
        mul_82 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_82, arg15_1);  mul_82 = None
        add_88 = torch.ops.aten.add.Tensor(mul_83, arg16_1);  mul_83 = None
        view_185 = torch.ops.aten.reshape.default(add_88, [64, 768])
        addmm_65 = torch.ops.aten.addmm.default(arg18_1, view_185, permute_9);  view_185 = None
        view_186 = torch.ops.aten.reshape.default(addmm_65, [2, 32, 3072]);  addmm_65 = None
        mul_84 = torch.ops.aten.mul.Tensor(view_186, 0.5)
        pow_11 = torch.ops.aten.pow.Tensor_Scalar(view_186, 3.0)
        mul_85 = torch.ops.aten.mul.Tensor(pow_11, 0.044715);  pow_11 = None
        add_89 = torch.ops.aten.add.Tensor(view_186, mul_85);  view_186 = mul_85 = None
        mul_86 = torch.ops.aten.mul.Tensor(add_89, 0.7978845608028654);  add_89 = None
        tanh_10 = torch.ops.aten.tanh.default(mul_86);  mul_86 = None
        add_90 = torch.ops.aten.add.Tensor(tanh_10, 1.0);  tanh_10 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_84, add_90);  mul_84 = add_90 = None
        view_187 = torch.ops.aten.reshape.default(mul_87, [64, 3072]);  mul_87 = None
        addmm_66 = torch.ops.aten.addmm.default(arg20_1, view_187, permute_10);  view_187 = None
        view_188 = torch.ops.aten.reshape.default(addmm_66, [2, 32, 768]);  addmm_66 = None
        add_91 = torch.ops.aten.add.Tensor(view_188, add_88);  view_188 = add_88 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_91, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_22[0]
        getitem_89 = var_mean_22[1];  var_mean_22 = None
        add_92 = torch.ops.aten.add.Tensor(getitem_88, 1e-12);  getitem_88 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_91, getitem_89);  add_91 = getitem_89 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, arg21_1);  mul_88 = None
        add_93 = torch.ops.aten.add.Tensor(mul_89, arg22_1);  mul_89 = None
        view_189 = torch.ops.aten.reshape.default(add_93, [64, 768])
        cat_default = self._frozen_param58
        cat_default_1 = self._frozen_param59
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_189, cat_default);  cat_default_1 = view_189 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [768, 768, 768], 1);  addmm_default = None
        getitem_98 = split_with_sizes_default[0]
        getitem_99 = split_with_sizes_default[1]
        getitem_100 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_190 = torch.ops.aten.reshape.default(getitem_99, [2, 32, 768]);  getitem_99 = None
        view_191 = torch.ops.aten.reshape.default(view_190, [2, 32, -1, 64]);  view_190 = None
        permute_112 = torch.ops.aten.permute.default(view_191, [0, 2, 1, 3]);  view_191 = None
        view_193 = torch.ops.aten.reshape.default(getitem_100, [2, 32, 768]);  getitem_100 = None
        view_194 = torch.ops.aten.reshape.default(view_193, [2, 32, -1, 64]);  view_193 = None
        permute_114 = torch.ops.aten.permute.default(view_194, [0, 2, 1, 3]);  view_194 = None
        view_196 = torch.ops.aten.reshape.default(getitem_98, [2, 32, 768]);  getitem_98 = None
        view_197 = torch.ops.aten.reshape.default(view_196, [2, 32, -1, 64]);  view_196 = None
        permute_116 = torch.ops.aten.permute.default(view_197, [0, 2, 1, 3]);  view_197 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_112, permute_114, permute_116, expand_3, False, scale = 0.125);  permute_112 = permute_114 = permute_116 = expand_3 = None
        getitem_90 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_117 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_199 = torch.ops.aten.reshape.default(permute_117, [2, 32, -1]);  permute_117 = None
        view_200 = torch.ops.aten.reshape.default(view_199, [64, 768]);  view_199 = None
        addmm_70 = torch.ops.aten.addmm.default(arg14_1, view_200, permute_8);  arg14_1 = view_200 = permute_8 = None
        view_201 = torch.ops.aten.reshape.default(addmm_70, [2, 32, 768]);  addmm_70 = None
        add_94 = torch.ops.aten.add.Tensor(add_93, view_201);  add_93 = view_201 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_94, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_23[0]
        getitem_95 = var_mean_23[1];  var_mean_23 = None
        add_95 = torch.ops.aten.add.Tensor(getitem_94, 1e-12);  getitem_94 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_94, getitem_95);  add_94 = getitem_95 = None
        mul_90 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_91 = torch.ops.aten.mul.Tensor(mul_90, arg15_1);  mul_90 = arg15_1 = None
        add_96 = torch.ops.aten.add.Tensor(mul_91, arg16_1);  mul_91 = arg16_1 = None
        view_202 = torch.ops.aten.reshape.default(add_96, [64, 768])
        addmm_71 = torch.ops.aten.addmm.default(arg18_1, view_202, permute_9);  arg18_1 = view_202 = permute_9 = None
        view_203 = torch.ops.aten.reshape.default(addmm_71, [2, 32, 3072]);  addmm_71 = None
        mul_92 = torch.ops.aten.mul.Tensor(view_203, 0.5)
        pow_12 = torch.ops.aten.pow.Tensor_Scalar(view_203, 3.0)
        mul_93 = torch.ops.aten.mul.Tensor(pow_12, 0.044715);  pow_12 = None
        add_97 = torch.ops.aten.add.Tensor(view_203, mul_93);  view_203 = mul_93 = None
        mul_94 = torch.ops.aten.mul.Tensor(add_97, 0.7978845608028654);  add_97 = None
        tanh_11 = torch.ops.aten.tanh.default(mul_94);  mul_94 = None
        add_98 = torch.ops.aten.add.Tensor(tanh_11, 1.0);  tanh_11 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_92, add_98);  mul_92 = add_98 = None
        view_204 = torch.ops.aten.reshape.default(mul_95, [64, 3072]);  mul_95 = None
        addmm_72 = torch.ops.aten.addmm.default(arg20_1, view_204, permute_10);  arg20_1 = view_204 = permute_10 = None
        view_205 = torch.ops.aten.reshape.default(addmm_72, [2, 32, 768]);  addmm_72 = None
        add_99 = torch.ops.aten.add.Tensor(view_205, add_96);  view_205 = add_96 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_99, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean_24[0]
        getitem_97 = var_mean_24[1];  var_mean_24 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_99, getitem_97);  add_99 = getitem_97 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg21_1);  mul_96 = arg21_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_97, arg22_1);  mul_97 = arg22_1 = None
        return (add_101,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg27_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
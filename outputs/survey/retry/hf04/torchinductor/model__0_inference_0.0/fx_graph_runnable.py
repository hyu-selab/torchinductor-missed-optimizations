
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/retry/hf04'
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
        self.register_buffer('_frozen_param39', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param40', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param41', torch.randn([2, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param42', torch.randn([1, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param46', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param47', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param48', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param52', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param53', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param54', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param55', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param56', torch.randn([128, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param57', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param58', torch.randn([128, 384], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30522, 128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg41_1):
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
        embedding = torch.ops.aten.embedding.default(arg0_1, arg41_1, 0);  arg0_1 = arg41_1 = None
        embedding_1 = self._frozen_param41
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        embedding_2 = self._frozen_param42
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
        view = torch.ops.aten.reshape.default(add_3, [64, 128])
        cat_default_3 = self._frozen_param55
        cat_default_2 = self._frozen_param56
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view, cat_default_2);  cat_default_3 = view = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [128, 128, 128], 1);  addmm_default_1 = None
        getitem_21 = split_with_sizes_default_1[0]
        getitem_22 = split_with_sizes_default_1[1]
        view_1 = torch.ops.aten.reshape.default(getitem_22, [2, 32, 128]);  getitem_22 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        getitem_23 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_4 = torch.ops.aten.reshape.default(getitem_23, [2, 32, 128]);  getitem_23 = None
        view_5 = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        view_7 = torch.ops.aten.reshape.default(getitem_21, [2, 32, 128]);  getitem_21 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 2, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.125);  permute_1 = permute_3 = permute_5 = None
        getitem_2 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        view_10 = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.reshape.default(view_10, [64, 128]);  view_10 = None
        permute_7 = self._frozen_param46
        addmm_3 = torch.ops.aten.addmm.default(arg12_1, view_11, permute_7);  arg12_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 128]);  addmm_3 = None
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
        view_13 = torch.ops.aten.reshape.default(add_8, [64, 128])
        permute_8 = self._frozen_param47
        addmm_4 = torch.ops.aten.addmm.default(arg16_1, view_13, permute_8);  arg16_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 512]);  addmm_4 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None
        view_15 = torch.ops.aten.reshape.default(mul_6, [64, 512]);  mul_6 = None
        permute_9 = self._frozen_param48
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_15, permute_9);  arg18_1 = view_15 = permute_9 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 128]);  addmm_5 = None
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
        view_17 = torch.ops.aten.reshape.default(add_12, [64, 128])
        cat_default_1 = self._frozen_param57
        cat_default = self._frozen_param58
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_17, cat_default);  cat_default_1 = view_17 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [128, 128, 128], 1);  addmm_default = None
        getitem_18 = split_with_sizes_default[0]
        getitem_19 = split_with_sizes_default[1]
        view_18 = torch.ops.aten.reshape.default(getitem_19, [2, 32, 128]);  getitem_19 = None
        view_19 = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        getitem_20 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_21 = torch.ops.aten.reshape.default(getitem_20, [2, 32, 128]);  getitem_20 = None
        view_22 = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        view_24 = torch.ops.aten.reshape.default(getitem_18, [2, 32, 128]);  getitem_18 = None
        view_25 = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.125);  permute_11 = permute_13 = permute_15 = expand_3 = None
        getitem_10 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_16 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_27 = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 128]);  view_27 = None
        permute_17 = self._frozen_param52
        addmm_9 = torch.ops.aten.addmm.default(arg28_1, view_28, permute_17);  arg28_1 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 128]);  addmm_9 = None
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
        view_30 = torch.ops.aten.reshape.default(add_15, [64, 128])
        permute_18 = self._frozen_param53
        addmm_10 = torch.ops.aten.addmm.default(arg32_1, view_30, permute_18);  arg32_1 = view_30 = permute_18 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 512]);  addmm_10 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1 = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None
        view_32 = torch.ops.aten.reshape.default(mul_13, [64, 512]);  mul_13 = None
        permute_19 = self._frozen_param54
        addmm_11 = torch.ops.aten.addmm.default(arg34_1, view_32, permute_19);  arg34_1 = view_32 = permute_19 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 128]);  addmm_11 = None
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
        return (add_19,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg41_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
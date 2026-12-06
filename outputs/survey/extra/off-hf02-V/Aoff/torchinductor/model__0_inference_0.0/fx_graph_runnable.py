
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/extra/off-hf02-V/Aoff'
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
        self.register_buffer('_frozen_param134', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param135', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param136', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param140', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param141', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param142', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param146', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param147', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param148', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param152', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param153', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param154', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param158', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param159', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param160', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param164', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param165', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param166', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param170', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param171', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param174', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param175', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param176', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param180', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param181', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param184', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param185', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param186', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param190', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param191', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param194', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param195', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param196', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param200', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param201', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param204', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param205', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param206', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param210', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param211', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param214', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param215', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param216', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param220', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param221', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param224', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param225', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param226', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param227', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param228', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param229', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param230', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param231', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param232', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param233', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param234', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param235', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param236', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param237', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param238', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param239', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param240', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param241', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param242', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([32128, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param5 = torch.nn.Parameter(torch.randn([32, 8], dtype=torch.float32, device="cuda:0"))
        self._frozen_param7 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param23 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param26 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param39 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param55 = torch.nn.Parameter(torch.randn([32, 8], dtype=torch.float32, device="cuda:0"))
        self._frozen_param57 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param65 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param70 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param75 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param83 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param88 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param91 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param101 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param104 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param109 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param117 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param122 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param130 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg131_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg5_1 = self._frozen_param5
        arg7_1 = self._frozen_param7
        arg10_1 = self._frozen_param10
        arg15_1 = self._frozen_param15
        arg18_1 = self._frozen_param18
        arg23_1 = self._frozen_param23
        arg26_1 = self._frozen_param26
        arg31_1 = self._frozen_param31
        arg34_1 = self._frozen_param34
        arg39_1 = self._frozen_param39
        arg42_1 = self._frozen_param42
        arg47_1 = self._frozen_param47
        arg50_1 = self._frozen_param50
        arg51_1 = self._frozen_param51
        arg55_1 = self._frozen_param55
        arg57_1 = self._frozen_param57
        arg62_1 = self._frozen_param62
        arg65_1 = self._frozen_param65
        arg70_1 = self._frozen_param70
        arg75_1 = self._frozen_param75
        arg78_1 = self._frozen_param78
        arg83_1 = self._frozen_param83
        arg88_1 = self._frozen_param88
        arg91_1 = self._frozen_param91
        arg96_1 = self._frozen_param96
        arg101_1 = self._frozen_param101
        arg104_1 = self._frozen_param104
        arg109_1 = self._frozen_param109
        arg114_1 = self._frozen_param114
        arg117_1 = self._frozen_param117
        arg122_1 = self._frozen_param122
        arg127_1 = self._frozen_param127
        arg130_1 = self._frozen_param130
        slice_1 = torch.ops.aten.slice.Tensor(arg131_1, 1, 0, 16)
        embedding = torch.ops.aten.embedding.default(arg0_1, arg131_1);  arg131_1 = None
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(embedding, 2)
        mean = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        mul = torch.ops.aten.mul.Tensor(embedding, rsqrt);  rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(arg1_1, mul);  arg1_1 = mul = None
        view = torch.ops.aten.reshape.default(mul_1, [64, 512]);  mul_1 = None
        cat_default_15 = self._frozen_param227
        mm_default_15 = torch.ops.aten.mm.default(view, cat_default_15);  view = cat_default_15 = None
        split_with_sizes_default_15 = torch.ops.aten.split_with_sizes.default(mm_default_15, [512, 512, 512], 1);  mm_default_15 = None
        getitem_114 = split_with_sizes_default_15[0]
        getitem_115 = split_with_sizes_default_15[1]
        view_1 = torch.ops.aten.reshape.default(getitem_115, [2, 32, 512]);  getitem_115 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        getitem_116 = split_with_sizes_default_15[2];  split_with_sizes_default_15 = None
        view_4 = torch.ops.aten.reshape.default(getitem_116, [2, 32, 512]);  getitem_116 = None
        view_5 = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        view_7 = torch.ops.aten.reshape.default(getitem_114, [2, 32, 512]);  getitem_114 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        sub = torch.ops.aten.sub.Tensor(unsqueeze_1, unsqueeze);  unsqueeze_1 = unsqueeze = None
        gt = torch.ops.aten.gt.Scalar(sub, 0)
        convert_element_type = torch.ops.prims.convert_element_type.default(gt, torch.int64);  gt = None
        mul_2 = torch.ops.aten.mul.Tensor(convert_element_type, 16);  convert_element_type = None
        abs_1 = torch.ops.aten.abs.default(sub);  sub = None
        lt = torch.ops.aten.lt.Scalar(abs_1, 8)
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(abs_1, torch.float32)
        div = torch.ops.aten.div.Tensor(convert_element_type_1, 8);  convert_element_type_1 = None
        log = torch.ops.aten.log.default(div);  div = None
        div_1 = torch.ops.aten.div.Tensor(log, 2.772588722239781);  log = None
        mul_3 = torch.ops.aten.mul.Tensor(div_1, 8);  div_1 = None
        convert_element_type_2 = torch.ops.prims.convert_element_type.default(mul_3, torch.int64);  mul_3 = None
        add_3 = torch.ops.aten.add.Tensor(convert_element_type_2, 8);  convert_element_type_2 = None
        full_default = torch.ops.aten.full.default([32, 32], 15, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        minimum = torch.ops.aten.minimum.default(add_3, full_default);  add_3 = full_default = None
        where = torch.ops.aten.where.self(lt, abs_1, minimum);  lt = abs_1 = minimum = None
        add_4 = torch.ops.aten.add.Tensor(mul_2, where);  mul_2 = where = None
        embedding_1 = torch.ops.aten.embedding.default(arg5_1, add_4);  arg5_1 = add_4 = None
        permute_6 = torch.ops.aten.permute.default(embedding_1, [2, 0, 1]);  embedding_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(permute_6, 0);  permute_6 = None
        clone = torch.ops.aten.clone.default(unsqueeze_2, memory_format = torch.contiguous_format);  unsqueeze_2 = None
        expand = torch.ops.aten.expand.default(clone, [2, 8, 32, 32]);  clone = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand, False, scale = 1.0);  permute_1 = permute_3 = permute_5 = None
        getitem = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_7 = torch.ops.aten.permute.default(getitem, [0, 2, 1, 3]);  getitem = None
        view_10 = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None
        permute_8 = self._frozen_param134
        view_11 = torch.ops.aten.reshape.default(view_10, [64, 512]);  view_10 = None
        mm_3 = torch.ops.aten.mm.default(view_11, permute_8);  view_11 = permute_8 = None
        view_12 = torch.ops.aten.reshape.default(mm_3, [2, 32, 512]);  mm_3 = None
        add_5 = torch.ops.aten.add.Tensor(embedding, view_12);  embedding = view_12 = None
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(add_5, 2)
        mean_1 = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None
        add_6 = torch.ops.aten.add.Tensor(mean_1, 1e-06);  mean_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        mul_4 = torch.ops.aten.mul.Tensor(add_5, rsqrt_1);  rsqrt_1 = None
        mul_5 = torch.ops.aten.mul.Tensor(arg7_1, mul_4);  arg7_1 = mul_4 = None
        permute_9 = self._frozen_param135
        view_13 = torch.ops.aten.reshape.default(mul_5, [64, 512]);  mul_5 = None
        mm_4 = torch.ops.aten.mm.default(view_13, permute_9);  view_13 = permute_9 = None
        view_14 = torch.ops.aten.reshape.default(mm_4, [2, 32, 2048]);  mm_4 = None
        relu = torch.ops.aten.relu.default(view_14);  view_14 = None
        permute_10 = self._frozen_param136
        view_15 = torch.ops.aten.reshape.default(relu, [64, 2048]);  relu = None
        mm_5 = torch.ops.aten.mm.default(view_15, permute_10);  view_15 = permute_10 = None
        view_16 = torch.ops.aten.reshape.default(mm_5, [2, 32, 512]);  mm_5 = None
        add_7 = torch.ops.aten.add.Tensor(add_5, view_16);  add_5 = view_16 = None
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(add_7, 2)
        mean_2 = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None
        add_8 = torch.ops.aten.add.Tensor(mean_2, 1e-06);  mean_2 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        mul_6 = torch.ops.aten.mul.Tensor(add_7, rsqrt_2);  rsqrt_2 = None
        mul_7 = torch.ops.aten.mul.Tensor(arg10_1, mul_6);  arg10_1 = mul_6 = None
        view_17 = torch.ops.aten.reshape.default(mul_7, [64, 512]);  mul_7 = None
        cat_default_14 = self._frozen_param228
        mm_default_14 = torch.ops.aten.mm.default(view_17, cat_default_14);  view_17 = cat_default_14 = None
        split_with_sizes_default_14 = torch.ops.aten.split_with_sizes.default(mm_default_14, [512, 512, 512], 1);  mm_default_14 = None
        getitem_111 = split_with_sizes_default_14[0]
        getitem_112 = split_with_sizes_default_14[1]
        view_18 = torch.ops.aten.reshape.default(getitem_112, [2, 32, 512]);  getitem_112 = None
        view_19 = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_12 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        getitem_113 = split_with_sizes_default_14[2];  split_with_sizes_default_14 = None
        view_21 = torch.ops.aten.reshape.default(getitem_113, [2, 32, 512]);  getitem_113 = None
        view_22 = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_14 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        view_24 = torch.ops.aten.reshape.default(getitem_111, [2, 32, 512]);  getitem_111 = None
        view_25 = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_16 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_12, permute_14, permute_16, expand, False, scale = 1.0);  permute_12 = permute_14 = permute_16 = None
        getitem_4 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_17 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        view_27 = torch.ops.aten.reshape.default(permute_17, [2, 32, -1]);  permute_17 = None
        permute_18 = self._frozen_param140
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 512]);  view_27 = None
        mm_9 = torch.ops.aten.mm.default(view_28, permute_18);  view_28 = permute_18 = None
        view_29 = torch.ops.aten.reshape.default(mm_9, [2, 32, 512]);  mm_9 = None
        add_9 = torch.ops.aten.add.Tensor(add_7, view_29);  add_7 = view_29 = None
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(add_9, 2)
        mean_3 = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None
        add_10 = torch.ops.aten.add.Tensor(mean_3, 1e-06);  mean_3 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_8 = torch.ops.aten.mul.Tensor(add_9, rsqrt_3);  rsqrt_3 = None
        mul_9 = torch.ops.aten.mul.Tensor(arg15_1, mul_8);  arg15_1 = mul_8 = None
        permute_19 = self._frozen_param141
        view_30 = torch.ops.aten.reshape.default(mul_9, [64, 512]);  mul_9 = None
        mm_10 = torch.ops.aten.mm.default(view_30, permute_19);  view_30 = permute_19 = None
        view_31 = torch.ops.aten.reshape.default(mm_10, [2, 32, 2048]);  mm_10 = None
        relu_1 = torch.ops.aten.relu.default(view_31);  view_31 = None
        permute_20 = self._frozen_param142
        view_32 = torch.ops.aten.reshape.default(relu_1, [64, 2048]);  relu_1 = None
        mm_11 = torch.ops.aten.mm.default(view_32, permute_20);  view_32 = permute_20 = None
        view_33 = torch.ops.aten.reshape.default(mm_11, [2, 32, 512]);  mm_11 = None
        add_11 = torch.ops.aten.add.Tensor(add_9, view_33);  add_9 = view_33 = None
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(add_11, 2)
        mean_4 = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None
        add_12 = torch.ops.aten.add.Tensor(mean_4, 1e-06);  mean_4 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        mul_10 = torch.ops.aten.mul.Tensor(add_11, rsqrt_4);  rsqrt_4 = None
        mul_11 = torch.ops.aten.mul.Tensor(arg18_1, mul_10);  arg18_1 = mul_10 = None
        view_34 = torch.ops.aten.reshape.default(mul_11, [64, 512]);  mul_11 = None
        cat_default_13 = self._frozen_param229
        mm_default_13 = torch.ops.aten.mm.default(view_34, cat_default_13);  view_34 = cat_default_13 = None
        split_with_sizes_default_13 = torch.ops.aten.split_with_sizes.default(mm_default_13, [512, 512, 512], 1);  mm_default_13 = None
        getitem_108 = split_with_sizes_default_13[0]
        getitem_109 = split_with_sizes_default_13[1]
        view_35 = torch.ops.aten.reshape.default(getitem_109, [2, 32, 512]);  getitem_109 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 64]);  view_35 = None
        permute_22 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        getitem_110 = split_with_sizes_default_13[2];  split_with_sizes_default_13 = None
        view_38 = torch.ops.aten.reshape.default(getitem_110, [2, 32, 512]);  getitem_110 = None
        view_39 = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 64]);  view_38 = None
        permute_24 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        view_41 = torch.ops.aten.reshape.default(getitem_108, [2, 32, 512]);  getitem_108 = None
        view_42 = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 64]);  view_41 = None
        permute_26 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_24, permute_26, expand, False, scale = 1.0);  permute_22 = permute_24 = permute_26 = None
        getitem_8 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_27 = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_44 = torch.ops.aten.reshape.default(permute_27, [2, 32, -1]);  permute_27 = None
        permute_28 = self._frozen_param146
        view_45 = torch.ops.aten.reshape.default(view_44, [64, 512]);  view_44 = None
        mm_15 = torch.ops.aten.mm.default(view_45, permute_28);  view_45 = permute_28 = None
        view_46 = torch.ops.aten.reshape.default(mm_15, [2, 32, 512]);  mm_15 = None
        add_13 = torch.ops.aten.add.Tensor(add_11, view_46);  add_11 = view_46 = None
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(add_13, 2)
        mean_5 = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None
        add_14 = torch.ops.aten.add.Tensor(mean_5, 1e-06);  mean_5 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_12 = torch.ops.aten.mul.Tensor(add_13, rsqrt_5);  rsqrt_5 = None
        mul_13 = torch.ops.aten.mul.Tensor(arg23_1, mul_12);  arg23_1 = mul_12 = None
        permute_29 = self._frozen_param147
        view_47 = torch.ops.aten.reshape.default(mul_13, [64, 512]);  mul_13 = None
        mm_16 = torch.ops.aten.mm.default(view_47, permute_29);  view_47 = permute_29 = None
        view_48 = torch.ops.aten.reshape.default(mm_16, [2, 32, 2048]);  mm_16 = None
        relu_2 = torch.ops.aten.relu.default(view_48);  view_48 = None
        permute_30 = self._frozen_param148
        view_49 = torch.ops.aten.reshape.default(relu_2, [64, 2048]);  relu_2 = None
        mm_17 = torch.ops.aten.mm.default(view_49, permute_30);  view_49 = permute_30 = None
        view_50 = torch.ops.aten.reshape.default(mm_17, [2, 32, 512]);  mm_17 = None
        add_15 = torch.ops.aten.add.Tensor(add_13, view_50);  add_13 = view_50 = None
        pow_7 = torch.ops.aten.pow.Tensor_Scalar(add_15, 2)
        mean_6 = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None
        add_16 = torch.ops.aten.add.Tensor(mean_6, 1e-06);  mean_6 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        mul_14 = torch.ops.aten.mul.Tensor(add_15, rsqrt_6);  rsqrt_6 = None
        mul_15 = torch.ops.aten.mul.Tensor(arg26_1, mul_14);  arg26_1 = mul_14 = None
        view_51 = torch.ops.aten.reshape.default(mul_15, [64, 512]);  mul_15 = None
        cat_default_12 = self._frozen_param230
        mm_default_12 = torch.ops.aten.mm.default(view_51, cat_default_12);  view_51 = cat_default_12 = None
        split_with_sizes_default_12 = torch.ops.aten.split_with_sizes.default(mm_default_12, [512, 512, 512], 1);  mm_default_12 = None
        getitem_105 = split_with_sizes_default_12[0]
        getitem_106 = split_with_sizes_default_12[1]
        view_52 = torch.ops.aten.reshape.default(getitem_106, [2, 32, 512]);  getitem_106 = None
        view_53 = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 64]);  view_52 = None
        permute_32 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        getitem_107 = split_with_sizes_default_12[2];  split_with_sizes_default_12 = None
        view_55 = torch.ops.aten.reshape.default(getitem_107, [2, 32, 512]);  getitem_107 = None
        view_56 = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 64]);  view_55 = None
        permute_34 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None
        view_58 = torch.ops.aten.reshape.default(getitem_105, [2, 32, 512]);  getitem_105 = None
        view_59 = torch.ops.aten.reshape.default(view_58, [2, 32, -1, 64]);  view_58 = None
        permute_36 = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_32, permute_34, permute_36, expand, False, scale = 1.0);  permute_32 = permute_34 = permute_36 = None
        getitem_12 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_37 = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None
        view_61 = torch.ops.aten.reshape.default(permute_37, [2, 32, -1]);  permute_37 = None
        permute_38 = self._frozen_param152
        view_62 = torch.ops.aten.reshape.default(view_61, [64, 512]);  view_61 = None
        mm_21 = torch.ops.aten.mm.default(view_62, permute_38);  view_62 = permute_38 = None
        view_63 = torch.ops.aten.reshape.default(mm_21, [2, 32, 512]);  mm_21 = None
        add_17 = torch.ops.aten.add.Tensor(add_15, view_63);  add_15 = view_63 = None
        pow_8 = torch.ops.aten.pow.Tensor_Scalar(add_17, 2)
        mean_7 = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None
        add_18 = torch.ops.aten.add.Tensor(mean_7, 1e-06);  mean_7 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_16 = torch.ops.aten.mul.Tensor(add_17, rsqrt_7);  rsqrt_7 = None
        mul_17 = torch.ops.aten.mul.Tensor(arg31_1, mul_16);  arg31_1 = mul_16 = None
        permute_39 = self._frozen_param153
        view_64 = torch.ops.aten.reshape.default(mul_17, [64, 512]);  mul_17 = None
        mm_22 = torch.ops.aten.mm.default(view_64, permute_39);  view_64 = permute_39 = None
        view_65 = torch.ops.aten.reshape.default(mm_22, [2, 32, 2048]);  mm_22 = None
        relu_3 = torch.ops.aten.relu.default(view_65);  view_65 = None
        permute_40 = self._frozen_param154
        view_66 = torch.ops.aten.reshape.default(relu_3, [64, 2048]);  relu_3 = None
        mm_23 = torch.ops.aten.mm.default(view_66, permute_40);  view_66 = permute_40 = None
        view_67 = torch.ops.aten.reshape.default(mm_23, [2, 32, 512]);  mm_23 = None
        add_19 = torch.ops.aten.add.Tensor(add_17, view_67);  add_17 = view_67 = None
        pow_9 = torch.ops.aten.pow.Tensor_Scalar(add_19, 2)
        mean_8 = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None
        add_20 = torch.ops.aten.add.Tensor(mean_8, 1e-06);  mean_8 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        mul_18 = torch.ops.aten.mul.Tensor(add_19, rsqrt_8);  rsqrt_8 = None
        mul_19 = torch.ops.aten.mul.Tensor(arg34_1, mul_18);  arg34_1 = mul_18 = None
        view_68 = torch.ops.aten.reshape.default(mul_19, [64, 512]);  mul_19 = None
        cat_default_11 = self._frozen_param231
        mm_default_11 = torch.ops.aten.mm.default(view_68, cat_default_11);  view_68 = cat_default_11 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(mm_default_11, [512, 512, 512], 1);  mm_default_11 = None
        getitem_102 = split_with_sizes_default_11[0]
        getitem_103 = split_with_sizes_default_11[1]
        view_69 = torch.ops.aten.reshape.default(getitem_103, [2, 32, 512]);  getitem_103 = None
        view_70 = torch.ops.aten.reshape.default(view_69, [2, 32, -1, 64]);  view_69 = None
        permute_42 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        getitem_104 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_72 = torch.ops.aten.reshape.default(getitem_104, [2, 32, 512]);  getitem_104 = None
        view_73 = torch.ops.aten.reshape.default(view_72, [2, 32, -1, 64]);  view_72 = None
        permute_44 = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3]);  view_73 = None
        view_75 = torch.ops.aten.reshape.default(getitem_102, [2, 32, 512]);  getitem_102 = None
        view_76 = torch.ops.aten.reshape.default(view_75, [2, 32, -1, 64]);  view_75 = None
        permute_46 = torch.ops.aten.permute.default(view_76, [0, 2, 1, 3]);  view_76 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_42, permute_44, permute_46, expand, False, scale = 1.0);  permute_42 = permute_44 = permute_46 = None
        getitem_16 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_47 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_78 = torch.ops.aten.reshape.default(permute_47, [2, 32, -1]);  permute_47 = None
        permute_48 = self._frozen_param158
        view_79 = torch.ops.aten.reshape.default(view_78, [64, 512]);  view_78 = None
        mm_27 = torch.ops.aten.mm.default(view_79, permute_48);  view_79 = permute_48 = None
        view_80 = torch.ops.aten.reshape.default(mm_27, [2, 32, 512]);  mm_27 = None
        add_21 = torch.ops.aten.add.Tensor(add_19, view_80);  add_19 = view_80 = None
        pow_10 = torch.ops.aten.pow.Tensor_Scalar(add_21, 2)
        mean_9 = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None
        add_22 = torch.ops.aten.add.Tensor(mean_9, 1e-06);  mean_9 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        mul_20 = torch.ops.aten.mul.Tensor(add_21, rsqrt_9);  rsqrt_9 = None
        mul_21 = torch.ops.aten.mul.Tensor(arg39_1, mul_20);  arg39_1 = mul_20 = None
        permute_49 = self._frozen_param159
        view_81 = torch.ops.aten.reshape.default(mul_21, [64, 512]);  mul_21 = None
        mm_28 = torch.ops.aten.mm.default(view_81, permute_49);  view_81 = permute_49 = None
        view_82 = torch.ops.aten.reshape.default(mm_28, [2, 32, 2048]);  mm_28 = None
        relu_4 = torch.ops.aten.relu.default(view_82);  view_82 = None
        permute_50 = self._frozen_param160
        view_83 = torch.ops.aten.reshape.default(relu_4, [64, 2048]);  relu_4 = None
        mm_29 = torch.ops.aten.mm.default(view_83, permute_50);  view_83 = permute_50 = None
        view_84 = torch.ops.aten.reshape.default(mm_29, [2, 32, 512]);  mm_29 = None
        add_23 = torch.ops.aten.add.Tensor(add_21, view_84);  add_21 = view_84 = None
        pow_11 = torch.ops.aten.pow.Tensor_Scalar(add_23, 2)
        mean_10 = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None
        add_24 = torch.ops.aten.add.Tensor(mean_10, 1e-06);  mean_10 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_23, rsqrt_10);  rsqrt_10 = None
        mul_23 = torch.ops.aten.mul.Tensor(arg42_1, mul_22);  arg42_1 = mul_22 = None
        view_85 = torch.ops.aten.reshape.default(mul_23, [64, 512]);  mul_23 = None
        cat_default_10 = self._frozen_param232
        mm_default_10 = torch.ops.aten.mm.default(view_85, cat_default_10);  view_85 = cat_default_10 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(mm_default_10, [512, 512, 512], 1);  mm_default_10 = None
        getitem_99 = split_with_sizes_default_10[0]
        getitem_100 = split_with_sizes_default_10[1]
        view_86 = torch.ops.aten.reshape.default(getitem_100, [2, 32, 512]);  getitem_100 = None
        view_87 = torch.ops.aten.reshape.default(view_86, [2, 32, -1, 64]);  view_86 = None
        permute_52 = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None
        getitem_101 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_89 = torch.ops.aten.reshape.default(getitem_101, [2, 32, 512]);  getitem_101 = None
        view_90 = torch.ops.aten.reshape.default(view_89, [2, 32, -1, 64]);  view_89 = None
        permute_54 = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3]);  view_90 = None
        view_92 = torch.ops.aten.reshape.default(getitem_99, [2, 32, 512]);  getitem_99 = None
        view_93 = torch.ops.aten.reshape.default(view_92, [2, 32, -1, 64]);  view_92 = None
        permute_56 = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_52, permute_54, permute_56, expand, False, scale = 1.0);  permute_52 = permute_54 = permute_56 = expand = None
        getitem_20 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_57 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_95 = torch.ops.aten.reshape.default(permute_57, [2, 32, -1]);  permute_57 = None
        permute_58 = self._frozen_param164
        view_96 = torch.ops.aten.reshape.default(view_95, [64, 512]);  view_95 = None
        mm_33 = torch.ops.aten.mm.default(view_96, permute_58);  view_96 = permute_58 = None
        view_97 = torch.ops.aten.reshape.default(mm_33, [2, 32, 512]);  mm_33 = None
        add_25 = torch.ops.aten.add.Tensor(add_23, view_97);  add_23 = view_97 = None
        pow_12 = torch.ops.aten.pow.Tensor_Scalar(add_25, 2)
        mean_11 = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None
        add_26 = torch.ops.aten.add.Tensor(mean_11, 1e-06);  mean_11 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        mul_24 = torch.ops.aten.mul.Tensor(add_25, rsqrt_11);  rsqrt_11 = None
        mul_25 = torch.ops.aten.mul.Tensor(arg47_1, mul_24);  arg47_1 = mul_24 = None
        permute_59 = self._frozen_param165
        view_98 = torch.ops.aten.reshape.default(mul_25, [64, 512]);  mul_25 = None
        mm_34 = torch.ops.aten.mm.default(view_98, permute_59);  view_98 = permute_59 = None
        view_99 = torch.ops.aten.reshape.default(mm_34, [2, 32, 2048]);  mm_34 = None
        relu_5 = torch.ops.aten.relu.default(view_99);  view_99 = None
        permute_60 = self._frozen_param166
        view_100 = torch.ops.aten.reshape.default(relu_5, [64, 2048]);  relu_5 = None
        mm_35 = torch.ops.aten.mm.default(view_100, permute_60);  view_100 = permute_60 = None
        view_101 = torch.ops.aten.reshape.default(mm_35, [2, 32, 512]);  mm_35 = None
        add_27 = torch.ops.aten.add.Tensor(add_25, view_101);  add_25 = view_101 = None
        pow_13 = torch.ops.aten.pow.Tensor_Scalar(add_27, 2)
        mean_12 = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None
        add_28 = torch.ops.aten.add.Tensor(mean_12, 1e-06);  mean_12 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_26 = torch.ops.aten.mul.Tensor(add_27, rsqrt_12);  add_27 = rsqrt_12 = None
        mul_27 = torch.ops.aten.mul.Tensor(arg50_1, mul_26);  arg50_1 = mul_26 = None
        embedding_2 = torch.ops.aten.embedding.default(arg0_1, slice_1);  arg0_1 = slice_1 = None
        pow_14 = torch.ops.aten.pow.Tensor_Scalar(embedding_2, 2)
        mean_13 = torch.ops.aten.mean.dim(pow_14, [-1], True);  pow_14 = None
        add_29 = torch.ops.aten.add.Tensor(mean_13, 1e-06);  mean_13 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        mul_28 = torch.ops.aten.mul.Tensor(embedding_2, rsqrt_13);  rsqrt_13 = None
        mul_29 = torch.ops.aten.mul.Tensor(arg51_1, mul_28);  arg51_1 = mul_28 = None
        view_102 = torch.ops.aten.reshape.default(mul_29, [32, 512]);  mul_29 = None
        cat_default_9 = self._frozen_param233
        mm_default_9 = torch.ops.aten.mm.default(view_102, cat_default_9);  view_102 = cat_default_9 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(mm_default_9, [512, 512, 512], 1);  mm_default_9 = None
        getitem_96 = split_with_sizes_default_9[0]
        getitem_97 = split_with_sizes_default_9[1]
        view_103 = torch.ops.aten.reshape.default(getitem_97, [2, 16, 512]);  getitem_97 = None
        view_104 = torch.ops.aten.reshape.default(view_103, [2, 16, -1, 64]);  view_103 = None
        permute_62 = torch.ops.aten.permute.default(view_104, [0, 2, 1, 3]);  view_104 = None
        getitem_98 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_106 = torch.ops.aten.reshape.default(getitem_98, [2, 16, 512]);  getitem_98 = None
        view_107 = torch.ops.aten.reshape.default(view_106, [2, 16, -1, 64]);  view_106 = None
        permute_64 = torch.ops.aten.permute.default(view_107, [0, 2, 1, 3]);  view_107 = None
        view_109 = torch.ops.aten.reshape.default(getitem_96, [2, 16, 512]);  getitem_96 = None
        view_110 = torch.ops.aten.reshape.default(view_109, [2, 16, -1, 64]);  view_109 = None
        permute_66 = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None
        iota_2 = torch.ops.prims.iota.default(16, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 1)
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        sub_1 = torch.ops.aten.sub.Tensor(unsqueeze_4, unsqueeze_3)
        full_default_1 = torch.ops.aten.full.default([16, 16], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        minimum_1 = torch.ops.aten.minimum.default(sub_1, full_default_1);  sub_1 = full_default_1 = None
        neg = torch.ops.aten.neg.default(minimum_1);  minimum_1 = None
        lt_1 = torch.ops.aten.lt.Scalar(neg, 16)
        convert_element_type_3 = torch.ops.prims.convert_element_type.default(neg, torch.float32)
        div_2 = torch.ops.aten.div.Tensor(convert_element_type_3, 16);  convert_element_type_3 = None
        log_1 = torch.ops.aten.log.default(div_2);  div_2 = None
        div_3 = torch.ops.aten.div.Tensor(log_1, 2.0794415416798357);  log_1 = None
        mul_30 = torch.ops.aten.mul.Tensor(div_3, 16);  div_3 = None
        convert_element_type_4 = torch.ops.prims.convert_element_type.default(mul_30, torch.int64);  mul_30 = None
        add_31 = torch.ops.aten.add.Tensor(convert_element_type_4, 16);  convert_element_type_4 = None
        full_default_2 = torch.ops.aten.full.default([16, 16], 31, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        minimum_2 = torch.ops.aten.minimum.default(add_31, full_default_2);  add_31 = full_default_2 = None
        where_1 = torch.ops.aten.where.self(lt_1, neg, minimum_2);  lt_1 = neg = minimum_2 = None
        embedding_3 = torch.ops.aten.embedding.default(arg55_1, where_1);  arg55_1 = where_1 = None
        permute_67 = torch.ops.aten.permute.default(embedding_3, [2, 0, 1]);  embedding_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(permute_67, 0);  permute_67 = None
        ge = torch.ops.aten.ge.Tensor(unsqueeze_3, unsqueeze_4);  unsqueeze_3 = unsqueeze_4 = None
        view_111 = torch.ops.aten.reshape.default(ge, [1, 1, 16, 16]);  ge = None
        full_default_3 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2 = torch.ops.aten.where.self(view_111, unsqueeze_5, full_default_3);  view_111 = unsqueeze_5 = full_default_3 = None
        clone_6 = torch.ops.aten.clone.default(where_2, memory_format = torch.contiguous_format);  where_2 = None
        expand_6 = torch.ops.aten.expand.default(clone_6, [2, 8, 16, 16]);  clone_6 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_62, permute_64, permute_66, expand_6, False, scale = 1.0);  permute_62 = permute_64 = permute_66 = None
        getitem_24 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_68 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_113 = torch.ops.aten.reshape.default(permute_68, [2, 16, -1]);  permute_68 = None
        permute_69 = self._frozen_param170
        view_114 = torch.ops.aten.reshape.default(view_113, [32, 512]);  view_113 = None
        mm_39 = torch.ops.aten.mm.default(view_114, permute_69);  view_114 = permute_69 = None
        view_115 = torch.ops.aten.reshape.default(mm_39, [2, 16, 512]);  mm_39 = None
        add_33 = torch.ops.aten.add.Tensor(embedding_2, view_115);  embedding_2 = view_115 = None
        pow_15 = torch.ops.aten.pow.Tensor_Scalar(add_33, 2)
        mean_14 = torch.ops.aten.mean.dim(pow_15, [-1], True);  pow_15 = None
        add_34 = torch.ops.aten.add.Tensor(mean_14, 1e-06);  mean_14 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        mul_31 = torch.ops.aten.mul.Tensor(add_33, rsqrt_14);  rsqrt_14 = None
        mul_32 = torch.ops.aten.mul.Tensor(arg57_1, mul_31);  arg57_1 = mul_31 = None
        permute_70 = self._frozen_param171
        view_116 = torch.ops.aten.reshape.default(mul_32, [32, 512]);  mul_32 = None
        mm_40 = torch.ops.aten.mm.default(view_116, permute_70);  view_116 = permute_70 = None
        view_117 = torch.ops.aten.reshape.default(mm_40, [2, 16, 512]);  mm_40 = None
        view_118 = torch.ops.aten.reshape.default(view_117, [2, 16, -1, 64]);  view_117 = None
        permute_71 = torch.ops.aten.permute.default(view_118, [0, 2, 1, 3]);  view_118 = None
        view_119 = torch.ops.aten.reshape.default(mul_27, [64, 512]);  mul_27 = None
        permute_77 = self._frozen_param174
        permute_78 = self._frozen_param175
        permute_79 = self._frozen_param176
        cat_default_8 = self._frozen_param234
        permute_87 = self._frozen_param180
        permute_88 = self._frozen_param181
        permute_95 = self._frozen_param184
        permute_96 = self._frozen_param185
        permute_97 = self._frozen_param186
        cat_default_7 = self._frozen_param235
        permute_105 = self._frozen_param190
        permute_106 = self._frozen_param191
        permute_113 = self._frozen_param194
        permute_114 = self._frozen_param195
        permute_115 = self._frozen_param196
        cat_default_6 = self._frozen_param236
        permute_123 = self._frozen_param200
        permute_124 = self._frozen_param201
        permute_131 = self._frozen_param204
        permute_132 = self._frozen_param205
        permute_133 = self._frozen_param206
        cat_default_5 = self._frozen_param237
        permute_141 = self._frozen_param210
        permute_142 = self._frozen_param211
        cat_default_4 = self._frozen_param238
        mm_default_4 = torch.ops.aten.mm.default(view_119, cat_default_4);  cat_default_4 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(mm_default_4, [512, 512, 512], 1);  mm_default_4 = None
        getitem_81 = split_with_sizes_default_4[0]
        getitem_82 = split_with_sizes_default_4[1]
        view_213 = torch.ops.aten.reshape.default(getitem_82, [2, 32, 512]);  getitem_82 = None
        view_214 = torch.ops.aten.reshape.default(view_213, [2, 32, -1, 64]);  view_213 = None
        permute_127 = torch.ops.aten.permute.default(view_214, [0, 2, 1, 3]);  view_214 = None
        getitem_83 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_216 = torch.ops.aten.reshape.default(getitem_83, [2, 32, 512]);  getitem_83 = None
        view_217 = torch.ops.aten.reshape.default(view_216, [2, 32, -1, 64]);  view_216 = None
        permute_129 = torch.ops.aten.permute.default(view_217, [0, 2, 1, 3]);  view_217 = None
        view_244 = torch.ops.aten.reshape.default(getitem_81, [2, 32, 512]);  getitem_81 = None
        view_245 = torch.ops.aten.reshape.default(view_244, [2, 32, -1, 64]);  view_244 = None
        permute_145 = torch.ops.aten.permute.default(view_245, [0, 2, 1, 3]);  view_245 = None
        cat_default_3 = self._frozen_param239
        mm_default_3 = torch.ops.aten.mm.default(view_119, cat_default_3);  cat_default_3 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(mm_default_3, [512, 512, 512], 1);  mm_default_3 = None
        getitem_78 = split_with_sizes_default_3[0]
        getitem_79 = split_with_sizes_default_3[1]
        view_182 = torch.ops.aten.reshape.default(getitem_79, [2, 32, 512]);  getitem_79 = None
        view_183 = torch.ops.aten.reshape.default(view_182, [2, 32, -1, 64]);  view_182 = None
        permute_109 = torch.ops.aten.permute.default(view_183, [0, 2, 1, 3]);  view_183 = None
        getitem_80 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_185 = torch.ops.aten.reshape.default(getitem_80, [2, 32, 512]);  getitem_80 = None
        view_186 = torch.ops.aten.reshape.default(view_185, [2, 32, -1, 64]);  view_185 = None
        permute_111 = torch.ops.aten.permute.default(view_186, [0, 2, 1, 3]);  view_186 = None
        view_247 = torch.ops.aten.reshape.default(getitem_78, [2, 32, 512]);  getitem_78 = None
        view_248 = torch.ops.aten.reshape.default(view_247, [2, 32, -1, 64]);  view_247 = None
        permute_147 = torch.ops.aten.permute.default(view_248, [0, 2, 1, 3]);  view_248 = None
        permute_149 = self._frozen_param214
        permute_150 = self._frozen_param215
        permute_151 = self._frozen_param216
        cat_default_2 = self._frozen_param240
        permute_159 = self._frozen_param220
        permute_160 = self._frozen_param221
        cat_default_1 = self._frozen_param241
        mm_default_1 = torch.ops.aten.mm.default(view_119, cat_default_1);  cat_default_1 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(mm_default_1, [512, 512, 512], 1);  mm_default_1 = None
        getitem_72 = split_with_sizes_default_1[0]
        getitem_73 = split_with_sizes_default_1[1]
        view_151 = torch.ops.aten.reshape.default(getitem_73, [2, 32, 512]);  getitem_73 = None
        view_152 = torch.ops.aten.reshape.default(view_151, [2, 32, -1, 64]);  view_151 = None
        permute_91 = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        getitem_74 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_154 = torch.ops.aten.reshape.default(getitem_74, [2, 32, 512]);  getitem_74 = None
        view_155 = torch.ops.aten.reshape.default(view_154, [2, 32, -1, 64]);  view_154 = None
        permute_93 = torch.ops.aten.permute.default(view_155, [0, 2, 1, 3]);  view_155 = None
        view_275 = torch.ops.aten.reshape.default(getitem_72, [2, 32, 512]);  getitem_72 = None
        view_276 = torch.ops.aten.reshape.default(view_275, [2, 32, -1, 64]);  view_275 = None
        permute_163 = torch.ops.aten.permute.default(view_276, [0, 2, 1, 3]);  view_276 = None
        cat_default = self._frozen_param242
        mm_default = torch.ops.aten.mm.default(view_119, cat_default);  view_119 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(mm_default, [512, 512, 512], 1);  mm_default = None
        getitem_69 = split_with_sizes_default[0]
        getitem_70 = split_with_sizes_default[1]
        view_120 = torch.ops.aten.reshape.default(getitem_70, [2, 32, 512]);  getitem_70 = None
        view_121 = torch.ops.aten.reshape.default(view_120, [2, 32, -1, 64]);  view_120 = None
        permute_73 = torch.ops.aten.permute.default(view_121, [0, 2, 1, 3]);  view_121 = None
        getitem_71 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_123 = torch.ops.aten.reshape.default(getitem_71, [2, 32, 512]);  getitem_71 = None
        view_124 = torch.ops.aten.reshape.default(view_123, [2, 32, -1, 64]);  view_123 = None
        permute_75 = torch.ops.aten.permute.default(view_124, [0, 2, 1, 3]);  view_124 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_71, permute_73, permute_75, None, False, scale = 1.0);  permute_71 = permute_73 = permute_75 = None
        getitem_28 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_76 = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None
        view_126 = torch.ops.aten.reshape.default(permute_76, [2, 16, -1]);  permute_76 = None
        view_127 = torch.ops.aten.reshape.default(view_126, [32, 512]);  view_126 = None
        mm_43 = torch.ops.aten.mm.default(view_127, permute_77);  view_127 = permute_77 = None
        view_128 = torch.ops.aten.reshape.default(mm_43, [2, 16, 512]);  mm_43 = None
        add_35 = torch.ops.aten.add.Tensor(add_33, view_128);  add_33 = view_128 = None
        pow_16 = torch.ops.aten.pow.Tensor_Scalar(add_35, 2)
        mean_15 = torch.ops.aten.mean.dim(pow_16, [-1], True);  pow_16 = None
        add_36 = torch.ops.aten.add.Tensor(mean_15, 1e-06);  mean_15 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        mul_33 = torch.ops.aten.mul.Tensor(add_35, rsqrt_15);  rsqrt_15 = None
        mul_34 = torch.ops.aten.mul.Tensor(arg62_1, mul_33);  arg62_1 = mul_33 = None
        view_129 = torch.ops.aten.reshape.default(mul_34, [32, 512]);  mul_34 = None
        mm_44 = torch.ops.aten.mm.default(view_129, permute_78);  view_129 = permute_78 = None
        view_130 = torch.ops.aten.reshape.default(mm_44, [2, 16, 2048]);  mm_44 = None
        relu_6 = torch.ops.aten.relu.default(view_130);  view_130 = None
        view_131 = torch.ops.aten.reshape.default(relu_6, [32, 2048]);  relu_6 = None
        mm_45 = torch.ops.aten.mm.default(view_131, permute_79);  view_131 = permute_79 = None
        view_132 = torch.ops.aten.reshape.default(mm_45, [2, 16, 512]);  mm_45 = None
        add_37 = torch.ops.aten.add.Tensor(add_35, view_132);  add_35 = view_132 = None
        pow_17 = torch.ops.aten.pow.Tensor_Scalar(add_37, 2)
        mean_16 = torch.ops.aten.mean.dim(pow_17, [-1], True);  pow_17 = None
        add_38 = torch.ops.aten.add.Tensor(mean_16, 1e-06);  mean_16 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_35 = torch.ops.aten.mul.Tensor(add_37, rsqrt_16);  rsqrt_16 = None
        mul_36 = torch.ops.aten.mul.Tensor(arg65_1, mul_35);  arg65_1 = mul_35 = None
        view_133 = torch.ops.aten.reshape.default(mul_36, [32, 512]);  mul_36 = None
        mm_default_8 = torch.ops.aten.mm.default(view_133, cat_default_8);  view_133 = cat_default_8 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(mm_default_8, [512, 512, 512], 1);  mm_default_8 = None
        getitem_93 = split_with_sizes_default_8[0]
        view_140 = torch.ops.aten.reshape.default(getitem_93, [2, 16, 512]);  getitem_93 = None
        view_141 = torch.ops.aten.reshape.default(view_140, [2, 16, -1, 64]);  view_140 = None
        permute_85 = torch.ops.aten.permute.default(view_141, [0, 2, 1, 3]);  view_141 = None
        getitem_94 = split_with_sizes_default_8[1]
        view_134 = torch.ops.aten.reshape.default(getitem_94, [2, 16, 512]);  getitem_94 = None
        view_135 = torch.ops.aten.reshape.default(view_134, [2, 16, -1, 64]);  view_134 = None
        permute_81 = torch.ops.aten.permute.default(view_135, [0, 2, 1, 3]);  view_135 = None
        getitem_95 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_137 = torch.ops.aten.reshape.default(getitem_95, [2, 16, 512]);  getitem_95 = None
        view_138 = torch.ops.aten.reshape.default(view_137, [2, 16, -1, 64]);  view_137 = None
        permute_83 = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_81, permute_83, permute_85, expand_6, False, scale = 1.0);  permute_81 = permute_83 = permute_85 = None
        getitem_32 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_86 = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None
        view_144 = torch.ops.aten.reshape.default(permute_86, [2, 16, -1]);  permute_86 = None
        view_145 = torch.ops.aten.reshape.default(view_144, [32, 512]);  view_144 = None
        mm_49 = torch.ops.aten.mm.default(view_145, permute_87);  view_145 = permute_87 = None
        view_146 = torch.ops.aten.reshape.default(mm_49, [2, 16, 512]);  mm_49 = None
        add_39 = torch.ops.aten.add.Tensor(add_37, view_146);  add_37 = view_146 = None
        pow_18 = torch.ops.aten.pow.Tensor_Scalar(add_39, 2)
        mean_17 = torch.ops.aten.mean.dim(pow_18, [-1], True);  pow_18 = None
        add_40 = torch.ops.aten.add.Tensor(mean_17, 1e-06);  mean_17 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        mul_37 = torch.ops.aten.mul.Tensor(add_39, rsqrt_17);  rsqrt_17 = None
        mul_38 = torch.ops.aten.mul.Tensor(arg70_1, mul_37);  arg70_1 = mul_37 = None
        view_147 = torch.ops.aten.reshape.default(mul_38, [32, 512]);  mul_38 = None
        mm_50 = torch.ops.aten.mm.default(view_147, permute_88);  view_147 = permute_88 = None
        view_148 = torch.ops.aten.reshape.default(mm_50, [2, 16, 512]);  mm_50 = None
        view_149 = torch.ops.aten.reshape.default(view_148, [2, 16, -1, 64]);  view_148 = None
        permute_89 = torch.ops.aten.permute.default(view_149, [0, 2, 1, 3]);  view_149 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_89, permute_91, permute_93, None, False, scale = 1.0);  permute_89 = permute_91 = permute_93 = None
        getitem_36 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_94 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_157 = torch.ops.aten.reshape.default(permute_94, [2, 16, -1]);  permute_94 = None
        view_158 = torch.ops.aten.reshape.default(view_157, [32, 512]);  view_157 = None
        mm_53 = torch.ops.aten.mm.default(view_158, permute_95);  view_158 = permute_95 = None
        view_159 = torch.ops.aten.reshape.default(mm_53, [2, 16, 512]);  mm_53 = None
        add_41 = torch.ops.aten.add.Tensor(add_39, view_159);  add_39 = view_159 = None
        pow_19 = torch.ops.aten.pow.Tensor_Scalar(add_41, 2)
        mean_18 = torch.ops.aten.mean.dim(pow_19, [-1], True);  pow_19 = None
        add_42 = torch.ops.aten.add.Tensor(mean_18, 1e-06);  mean_18 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_39 = torch.ops.aten.mul.Tensor(add_41, rsqrt_18);  rsqrt_18 = None
        mul_40 = torch.ops.aten.mul.Tensor(arg75_1, mul_39);  arg75_1 = mul_39 = None
        view_160 = torch.ops.aten.reshape.default(mul_40, [32, 512]);  mul_40 = None
        mm_54 = torch.ops.aten.mm.default(view_160, permute_96);  view_160 = permute_96 = None
        view_161 = torch.ops.aten.reshape.default(mm_54, [2, 16, 2048]);  mm_54 = None
        relu_7 = torch.ops.aten.relu.default(view_161);  view_161 = None
        view_162 = torch.ops.aten.reshape.default(relu_7, [32, 2048]);  relu_7 = None
        mm_55 = torch.ops.aten.mm.default(view_162, permute_97);  view_162 = permute_97 = None
        view_163 = torch.ops.aten.reshape.default(mm_55, [2, 16, 512]);  mm_55 = None
        add_43 = torch.ops.aten.add.Tensor(add_41, view_163);  add_41 = view_163 = None
        pow_20 = torch.ops.aten.pow.Tensor_Scalar(add_43, 2)
        mean_19 = torch.ops.aten.mean.dim(pow_20, [-1], True);  pow_20 = None
        add_44 = torch.ops.aten.add.Tensor(mean_19, 1e-06);  mean_19 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        mul_41 = torch.ops.aten.mul.Tensor(add_43, rsqrt_19);  rsqrt_19 = None
        mul_42 = torch.ops.aten.mul.Tensor(arg78_1, mul_41);  arg78_1 = mul_41 = None
        view_164 = torch.ops.aten.reshape.default(mul_42, [32, 512]);  mul_42 = None
        mm_default_7 = torch.ops.aten.mm.default(view_164, cat_default_7);  view_164 = cat_default_7 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(mm_default_7, [512, 512, 512], 1);  mm_default_7 = None
        getitem_90 = split_with_sizes_default_7[0]
        view_171 = torch.ops.aten.reshape.default(getitem_90, [2, 16, 512]);  getitem_90 = None
        view_172 = torch.ops.aten.reshape.default(view_171, [2, 16, -1, 64]);  view_171 = None
        permute_103 = torch.ops.aten.permute.default(view_172, [0, 2, 1, 3]);  view_172 = None
        getitem_91 = split_with_sizes_default_7[1]
        view_165 = torch.ops.aten.reshape.default(getitem_91, [2, 16, 512]);  getitem_91 = None
        view_166 = torch.ops.aten.reshape.default(view_165, [2, 16, -1, 64]);  view_165 = None
        permute_99 = torch.ops.aten.permute.default(view_166, [0, 2, 1, 3]);  view_166 = None
        getitem_92 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_168 = torch.ops.aten.reshape.default(getitem_92, [2, 16, 512]);  getitem_92 = None
        view_169 = torch.ops.aten.reshape.default(view_168, [2, 16, -1, 64]);  view_168 = None
        permute_101 = torch.ops.aten.permute.default(view_169, [0, 2, 1, 3]);  view_169 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_99, permute_101, permute_103, expand_6, False, scale = 1.0);  permute_99 = permute_101 = permute_103 = None
        getitem_40 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_104 = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_175 = torch.ops.aten.reshape.default(permute_104, [2, 16, -1]);  permute_104 = None
        view_176 = torch.ops.aten.reshape.default(view_175, [32, 512]);  view_175 = None
        mm_59 = torch.ops.aten.mm.default(view_176, permute_105);  view_176 = permute_105 = None
        view_177 = torch.ops.aten.reshape.default(mm_59, [2, 16, 512]);  mm_59 = None
        add_45 = torch.ops.aten.add.Tensor(add_43, view_177);  add_43 = view_177 = None
        pow_21 = torch.ops.aten.pow.Tensor_Scalar(add_45, 2)
        mean_20 = torch.ops.aten.mean.dim(pow_21, [-1], True);  pow_21 = None
        add_46 = torch.ops.aten.add.Tensor(mean_20, 1e-06);  mean_20 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_43 = torch.ops.aten.mul.Tensor(add_45, rsqrt_20);  rsqrt_20 = None
        mul_44 = torch.ops.aten.mul.Tensor(arg83_1, mul_43);  arg83_1 = mul_43 = None
        view_178 = torch.ops.aten.reshape.default(mul_44, [32, 512]);  mul_44 = None
        mm_60 = torch.ops.aten.mm.default(view_178, permute_106);  view_178 = permute_106 = None
        view_179 = torch.ops.aten.reshape.default(mm_60, [2, 16, 512]);  mm_60 = None
        view_180 = torch.ops.aten.reshape.default(view_179, [2, 16, -1, 64]);  view_179 = None
        permute_107 = torch.ops.aten.permute.default(view_180, [0, 2, 1, 3]);  view_180 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_107, permute_109, permute_111, None, False, scale = 1.0);  permute_107 = permute_109 = permute_111 = None
        getitem_44 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_112 = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None
        view_188 = torch.ops.aten.reshape.default(permute_112, [2, 16, -1]);  permute_112 = None
        view_189 = torch.ops.aten.reshape.default(view_188, [32, 512]);  view_188 = None
        mm_63 = torch.ops.aten.mm.default(view_189, permute_113);  view_189 = permute_113 = None
        view_190 = torch.ops.aten.reshape.default(mm_63, [2, 16, 512]);  mm_63 = None
        add_47 = torch.ops.aten.add.Tensor(add_45, view_190);  add_45 = view_190 = None
        pow_22 = torch.ops.aten.pow.Tensor_Scalar(add_47, 2)
        mean_21 = torch.ops.aten.mean.dim(pow_22, [-1], True);  pow_22 = None
        add_48 = torch.ops.aten.add.Tensor(mean_21, 1e-06);  mean_21 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_45 = torch.ops.aten.mul.Tensor(add_47, rsqrt_21);  rsqrt_21 = None
        mul_46 = torch.ops.aten.mul.Tensor(arg88_1, mul_45);  arg88_1 = mul_45 = None
        view_191 = torch.ops.aten.reshape.default(mul_46, [32, 512]);  mul_46 = None
        mm_64 = torch.ops.aten.mm.default(view_191, permute_114);  view_191 = permute_114 = None
        view_192 = torch.ops.aten.reshape.default(mm_64, [2, 16, 2048]);  mm_64 = None
        relu_8 = torch.ops.aten.relu.default(view_192);  view_192 = None
        view_193 = torch.ops.aten.reshape.default(relu_8, [32, 2048]);  relu_8 = None
        mm_65 = torch.ops.aten.mm.default(view_193, permute_115);  view_193 = permute_115 = None
        view_194 = torch.ops.aten.reshape.default(mm_65, [2, 16, 512]);  mm_65 = None
        add_49 = torch.ops.aten.add.Tensor(add_47, view_194);  add_47 = view_194 = None
        pow_23 = torch.ops.aten.pow.Tensor_Scalar(add_49, 2)
        mean_22 = torch.ops.aten.mean.dim(pow_23, [-1], True);  pow_23 = None
        add_50 = torch.ops.aten.add.Tensor(mean_22, 1e-06);  mean_22 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        mul_47 = torch.ops.aten.mul.Tensor(add_49, rsqrt_22);  rsqrt_22 = None
        mul_48 = torch.ops.aten.mul.Tensor(arg91_1, mul_47);  arg91_1 = mul_47 = None
        view_195 = torch.ops.aten.reshape.default(mul_48, [32, 512]);  mul_48 = None
        mm_default_6 = torch.ops.aten.mm.default(view_195, cat_default_6);  view_195 = cat_default_6 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(mm_default_6, [512, 512, 512], 1);  mm_default_6 = None
        getitem_87 = split_with_sizes_default_6[0]
        view_202 = torch.ops.aten.reshape.default(getitem_87, [2, 16, 512]);  getitem_87 = None
        view_203 = torch.ops.aten.reshape.default(view_202, [2, 16, -1, 64]);  view_202 = None
        permute_121 = torch.ops.aten.permute.default(view_203, [0, 2, 1, 3]);  view_203 = None
        getitem_88 = split_with_sizes_default_6[1]
        view_196 = torch.ops.aten.reshape.default(getitem_88, [2, 16, 512]);  getitem_88 = None
        view_197 = torch.ops.aten.reshape.default(view_196, [2, 16, -1, 64]);  view_196 = None
        permute_117 = torch.ops.aten.permute.default(view_197, [0, 2, 1, 3]);  view_197 = None
        getitem_89 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_199 = torch.ops.aten.reshape.default(getitem_89, [2, 16, 512]);  getitem_89 = None
        view_200 = torch.ops.aten.reshape.default(view_199, [2, 16, -1, 64]);  view_199 = None
        permute_119 = torch.ops.aten.permute.default(view_200, [0, 2, 1, 3]);  view_200 = None
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_117, permute_119, permute_121, expand_6, False, scale = 1.0);  permute_117 = permute_119 = permute_121 = None
        getitem_48 = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None
        permute_122 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_206 = torch.ops.aten.reshape.default(permute_122, [2, 16, -1]);  permute_122 = None
        view_207 = torch.ops.aten.reshape.default(view_206, [32, 512]);  view_206 = None
        mm_69 = torch.ops.aten.mm.default(view_207, permute_123);  view_207 = permute_123 = None
        view_208 = torch.ops.aten.reshape.default(mm_69, [2, 16, 512]);  mm_69 = None
        add_51 = torch.ops.aten.add.Tensor(add_49, view_208);  add_49 = view_208 = None
        pow_24 = torch.ops.aten.pow.Tensor_Scalar(add_51, 2)
        mean_23 = torch.ops.aten.mean.dim(pow_24, [-1], True);  pow_24 = None
        add_52 = torch.ops.aten.add.Tensor(mean_23, 1e-06);  mean_23 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_49 = torch.ops.aten.mul.Tensor(add_51, rsqrt_23);  rsqrt_23 = None
        mul_50 = torch.ops.aten.mul.Tensor(arg96_1, mul_49);  arg96_1 = mul_49 = None
        view_209 = torch.ops.aten.reshape.default(mul_50, [32, 512]);  mul_50 = None
        mm_70 = torch.ops.aten.mm.default(view_209, permute_124);  view_209 = permute_124 = None
        view_210 = torch.ops.aten.reshape.default(mm_70, [2, 16, 512]);  mm_70 = None
        view_211 = torch.ops.aten.reshape.default(view_210, [2, 16, -1, 64]);  view_210 = None
        permute_125 = torch.ops.aten.permute.default(view_211, [0, 2, 1, 3]);  view_211 = None
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_125, permute_127, permute_129, None, False, scale = 1.0);  permute_125 = permute_127 = permute_129 = None
        getitem_52 = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None
        permute_130 = torch.ops.aten.permute.default(getitem_52, [0, 2, 1, 3]);  getitem_52 = None
        view_219 = torch.ops.aten.reshape.default(permute_130, [2, 16, -1]);  permute_130 = None
        view_220 = torch.ops.aten.reshape.default(view_219, [32, 512]);  view_219 = None
        mm_73 = torch.ops.aten.mm.default(view_220, permute_131);  view_220 = permute_131 = None
        view_221 = torch.ops.aten.reshape.default(mm_73, [2, 16, 512]);  mm_73 = None
        add_53 = torch.ops.aten.add.Tensor(add_51, view_221);  add_51 = view_221 = None
        pow_25 = torch.ops.aten.pow.Tensor_Scalar(add_53, 2)
        mean_24 = torch.ops.aten.mean.dim(pow_25, [-1], True);  pow_25 = None
        add_54 = torch.ops.aten.add.Tensor(mean_24, 1e-06);  mean_24 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        mul_51 = torch.ops.aten.mul.Tensor(add_53, rsqrt_24);  rsqrt_24 = None
        mul_52 = torch.ops.aten.mul.Tensor(arg101_1, mul_51);  arg101_1 = mul_51 = None
        view_222 = torch.ops.aten.reshape.default(mul_52, [32, 512]);  mul_52 = None
        mm_74 = torch.ops.aten.mm.default(view_222, permute_132);  view_222 = permute_132 = None
        view_223 = torch.ops.aten.reshape.default(mm_74, [2, 16, 2048]);  mm_74 = None
        relu_9 = torch.ops.aten.relu.default(view_223);  view_223 = None
        view_224 = torch.ops.aten.reshape.default(relu_9, [32, 2048]);  relu_9 = None
        mm_75 = torch.ops.aten.mm.default(view_224, permute_133);  view_224 = permute_133 = None
        view_225 = torch.ops.aten.reshape.default(mm_75, [2, 16, 512]);  mm_75 = None
        add_55 = torch.ops.aten.add.Tensor(add_53, view_225);  add_53 = view_225 = None
        pow_26 = torch.ops.aten.pow.Tensor_Scalar(add_55, 2)
        mean_25 = torch.ops.aten.mean.dim(pow_26, [-1], True);  pow_26 = None
        add_56 = torch.ops.aten.add.Tensor(mean_25, 1e-06);  mean_25 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_53 = torch.ops.aten.mul.Tensor(add_55, rsqrt_25);  rsqrt_25 = None
        mul_54 = torch.ops.aten.mul.Tensor(arg104_1, mul_53);  arg104_1 = mul_53 = None
        view_226 = torch.ops.aten.reshape.default(mul_54, [32, 512]);  mul_54 = None
        mm_default_5 = torch.ops.aten.mm.default(view_226, cat_default_5);  view_226 = cat_default_5 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(mm_default_5, [512, 512, 512], 1);  mm_default_5 = None
        getitem_84 = split_with_sizes_default_5[0]
        view_233 = torch.ops.aten.reshape.default(getitem_84, [2, 16, 512]);  getitem_84 = None
        view_234 = torch.ops.aten.reshape.default(view_233, [2, 16, -1, 64]);  view_233 = None
        permute_139 = torch.ops.aten.permute.default(view_234, [0, 2, 1, 3]);  view_234 = None
        getitem_85 = split_with_sizes_default_5[1]
        view_227 = torch.ops.aten.reshape.default(getitem_85, [2, 16, 512]);  getitem_85 = None
        view_228 = torch.ops.aten.reshape.default(view_227, [2, 16, -1, 64]);  view_227 = None
        permute_135 = torch.ops.aten.permute.default(view_228, [0, 2, 1, 3]);  view_228 = None
        getitem_86 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_230 = torch.ops.aten.reshape.default(getitem_86, [2, 16, 512]);  getitem_86 = None
        view_231 = torch.ops.aten.reshape.default(view_230, [2, 16, -1, 64]);  view_230 = None
        permute_137 = torch.ops.aten.permute.default(view_231, [0, 2, 1, 3]);  view_231 = None
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_135, permute_137, permute_139, expand_6, False, scale = 1.0);  permute_135 = permute_137 = permute_139 = None
        getitem_56 = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None
        permute_140 = torch.ops.aten.permute.default(getitem_56, [0, 2, 1, 3]);  getitem_56 = None
        view_237 = torch.ops.aten.reshape.default(permute_140, [2, 16, -1]);  permute_140 = None
        view_238 = torch.ops.aten.reshape.default(view_237, [32, 512]);  view_237 = None
        mm_79 = torch.ops.aten.mm.default(view_238, permute_141);  view_238 = permute_141 = None
        view_239 = torch.ops.aten.reshape.default(mm_79, [2, 16, 512]);  mm_79 = None
        add_57 = torch.ops.aten.add.Tensor(add_55, view_239);  add_55 = view_239 = None
        pow_27 = torch.ops.aten.pow.Tensor_Scalar(add_57, 2)
        mean_26 = torch.ops.aten.mean.dim(pow_27, [-1], True);  pow_27 = None
        add_58 = torch.ops.aten.add.Tensor(mean_26, 1e-06);  mean_26 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        mul_55 = torch.ops.aten.mul.Tensor(add_57, rsqrt_26);  rsqrt_26 = None
        mul_56 = torch.ops.aten.mul.Tensor(arg109_1, mul_55);  arg109_1 = mul_55 = None
        view_240 = torch.ops.aten.reshape.default(mul_56, [32, 512]);  mul_56 = None
        mm_80 = torch.ops.aten.mm.default(view_240, permute_142);  view_240 = permute_142 = None
        view_241 = torch.ops.aten.reshape.default(mm_80, [2, 16, 512]);  mm_80 = None
        view_242 = torch.ops.aten.reshape.default(view_241, [2, 16, -1, 64]);  view_241 = None
        permute_143 = torch.ops.aten.permute.default(view_242, [0, 2, 1, 3]);  view_242 = None
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_143, permute_145, permute_147, None, False, scale = 1.0);  permute_143 = permute_145 = permute_147 = None
        getitem_60 = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None
        permute_148 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_250 = torch.ops.aten.reshape.default(permute_148, [2, 16, -1]);  permute_148 = None
        view_251 = torch.ops.aten.reshape.default(view_250, [32, 512]);  view_250 = None
        mm_83 = torch.ops.aten.mm.default(view_251, permute_149);  view_251 = permute_149 = None
        view_252 = torch.ops.aten.reshape.default(mm_83, [2, 16, 512]);  mm_83 = None
        add_59 = torch.ops.aten.add.Tensor(add_57, view_252);  add_57 = view_252 = None
        pow_28 = torch.ops.aten.pow.Tensor_Scalar(add_59, 2)
        mean_27 = torch.ops.aten.mean.dim(pow_28, [-1], True);  pow_28 = None
        add_60 = torch.ops.aten.add.Tensor(mean_27, 1e-06);  mean_27 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_57 = torch.ops.aten.mul.Tensor(add_59, rsqrt_27);  rsqrt_27 = None
        mul_58 = torch.ops.aten.mul.Tensor(arg114_1, mul_57);  arg114_1 = mul_57 = None
        view_253 = torch.ops.aten.reshape.default(mul_58, [32, 512]);  mul_58 = None
        mm_84 = torch.ops.aten.mm.default(view_253, permute_150);  view_253 = permute_150 = None
        view_254 = torch.ops.aten.reshape.default(mm_84, [2, 16, 2048]);  mm_84 = None
        relu_10 = torch.ops.aten.relu.default(view_254);  view_254 = None
        view_255 = torch.ops.aten.reshape.default(relu_10, [32, 2048]);  relu_10 = None
        mm_85 = torch.ops.aten.mm.default(view_255, permute_151);  view_255 = permute_151 = None
        view_256 = torch.ops.aten.reshape.default(mm_85, [2, 16, 512]);  mm_85 = None
        add_61 = torch.ops.aten.add.Tensor(add_59, view_256);  add_59 = view_256 = None
        pow_29 = torch.ops.aten.pow.Tensor_Scalar(add_61, 2)
        mean_28 = torch.ops.aten.mean.dim(pow_29, [-1], True);  pow_29 = None
        add_62 = torch.ops.aten.add.Tensor(mean_28, 1e-06);  mean_28 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        mul_59 = torch.ops.aten.mul.Tensor(add_61, rsqrt_28);  rsqrt_28 = None
        mul_60 = torch.ops.aten.mul.Tensor(arg117_1, mul_59);  arg117_1 = mul_59 = None
        view_257 = torch.ops.aten.reshape.default(mul_60, [32, 512]);  mul_60 = None
        mm_default_2 = torch.ops.aten.mm.default(view_257, cat_default_2);  view_257 = cat_default_2 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(mm_default_2, [512, 512, 512], 1);  mm_default_2 = None
        getitem_75 = split_with_sizes_default_2[0]
        view_264 = torch.ops.aten.reshape.default(getitem_75, [2, 16, 512]);  getitem_75 = None
        view_265 = torch.ops.aten.reshape.default(view_264, [2, 16, -1, 64]);  view_264 = None
        permute_157 = torch.ops.aten.permute.default(view_265, [0, 2, 1, 3]);  view_265 = None
        getitem_76 = split_with_sizes_default_2[1]
        view_258 = torch.ops.aten.reshape.default(getitem_76, [2, 16, 512]);  getitem_76 = None
        view_259 = torch.ops.aten.reshape.default(view_258, [2, 16, -1, 64]);  view_258 = None
        permute_153 = torch.ops.aten.permute.default(view_259, [0, 2, 1, 3]);  view_259 = None
        getitem_77 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_261 = torch.ops.aten.reshape.default(getitem_77, [2, 16, 512]);  getitem_77 = None
        view_262 = torch.ops.aten.reshape.default(view_261, [2, 16, -1, 64]);  view_261 = None
        permute_155 = torch.ops.aten.permute.default(view_262, [0, 2, 1, 3]);  view_262 = None
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_153, permute_155, permute_157, expand_6, False, scale = 1.0);  permute_153 = permute_155 = permute_157 = expand_6 = None
        getitem_64 = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None
        permute_158 = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None
        view_268 = torch.ops.aten.reshape.default(permute_158, [2, 16, -1]);  permute_158 = None
        view_269 = torch.ops.aten.reshape.default(view_268, [32, 512]);  view_268 = None
        mm_89 = torch.ops.aten.mm.default(view_269, permute_159);  view_269 = permute_159 = None
        view_270 = torch.ops.aten.reshape.default(mm_89, [2, 16, 512]);  mm_89 = None
        add_63 = torch.ops.aten.add.Tensor(add_61, view_270);  add_61 = view_270 = None
        pow_30 = torch.ops.aten.pow.Tensor_Scalar(add_63, 2)
        mean_29 = torch.ops.aten.mean.dim(pow_30, [-1], True);  pow_30 = None
        add_64 = torch.ops.aten.add.Tensor(mean_29, 1e-06);  mean_29 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        mul_61 = torch.ops.aten.mul.Tensor(add_63, rsqrt_29);  rsqrt_29 = None
        mul_62 = torch.ops.aten.mul.Tensor(arg122_1, mul_61);  arg122_1 = mul_61 = None
        view_271 = torch.ops.aten.reshape.default(mul_62, [32, 512]);  mul_62 = None
        mm_90 = torch.ops.aten.mm.default(view_271, permute_160);  view_271 = permute_160 = None
        view_272 = torch.ops.aten.reshape.default(mm_90, [2, 16, 512]);  mm_90 = None
        view_273 = torch.ops.aten.reshape.default(view_272, [2, 16, -1, 64]);  view_272 = None
        permute_161 = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None
        view_278 = torch.ops.aten.reshape.default(getitem_69, [2, 32, 512]);  getitem_69 = None
        view_279 = torch.ops.aten.reshape.default(view_278, [2, 32, -1, 64]);  view_278 = None
        permute_165 = torch.ops.aten.permute.default(view_279, [0, 2, 1, 3]);  view_279 = None
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_161, permute_163, permute_165, None, False, scale = 1.0);  permute_161 = permute_163 = permute_165 = None
        getitem_68 = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None
        permute_166 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        view_281 = torch.ops.aten.reshape.default(permute_166, [2, 16, -1]);  permute_166 = None
        permute_167 = self._frozen_param224
        view_282 = torch.ops.aten.reshape.default(view_281, [32, 512]);  view_281 = None
        mm_93 = torch.ops.aten.mm.default(view_282, permute_167);  view_282 = permute_167 = None
        view_283 = torch.ops.aten.reshape.default(mm_93, [2, 16, 512]);  mm_93 = None
        add_65 = torch.ops.aten.add.Tensor(add_63, view_283);  add_63 = view_283 = None
        pow_31 = torch.ops.aten.pow.Tensor_Scalar(add_65, 2)
        mean_30 = torch.ops.aten.mean.dim(pow_31, [-1], True);  pow_31 = None
        add_66 = torch.ops.aten.add.Tensor(mean_30, 1e-06);  mean_30 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        mul_63 = torch.ops.aten.mul.Tensor(add_65, rsqrt_30);  rsqrt_30 = None
        mul_64 = torch.ops.aten.mul.Tensor(arg127_1, mul_63);  arg127_1 = mul_63 = None
        permute_168 = self._frozen_param225
        view_284 = torch.ops.aten.reshape.default(mul_64, [32, 512]);  mul_64 = None
        mm_94 = torch.ops.aten.mm.default(view_284, permute_168);  view_284 = permute_168 = None
        view_285 = torch.ops.aten.reshape.default(mm_94, [2, 16, 2048]);  mm_94 = None
        relu_11 = torch.ops.aten.relu.default(view_285);  view_285 = None
        permute_169 = self._frozen_param226
        view_286 = torch.ops.aten.reshape.default(relu_11, [32, 2048]);  relu_11 = None
        mm_95 = torch.ops.aten.mm.default(view_286, permute_169);  view_286 = permute_169 = None
        view_287 = torch.ops.aten.reshape.default(mm_95, [2, 16, 512]);  mm_95 = None
        add_67 = torch.ops.aten.add.Tensor(add_65, view_287);  add_65 = view_287 = None
        pow_32 = torch.ops.aten.pow.Tensor_Scalar(add_67, 2)
        mean_31 = torch.ops.aten.mean.dim(pow_32, [-1], True);  pow_32 = None
        add_68 = torch.ops.aten.add.Tensor(mean_31, 1e-06);  mean_31 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        mul_65 = torch.ops.aten.mul.Tensor(add_67, rsqrt_31);  add_67 = rsqrt_31 = None
        mul_66 = torch.ops.aten.mul.Tensor(arg130_1, mul_65);  arg130_1 = mul_65 = None
        return (mul_66,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg131_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)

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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf13'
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
        self.register_buffer('_frozen_param199', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param200', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param201', torch.randn([2, 32, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param202', torch.randn([1, 32, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param206', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param207', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param208', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param212', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param213', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param214', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param218', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param219', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param220', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param224', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param225', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param226', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param230', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param231', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param232', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param236', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param237', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param238', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param242', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param243', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param244', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param248', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param249', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param250', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param254', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param255', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param256', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param260', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param261', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param262', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param266', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param267', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param268', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param272', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param273', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param274', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param275', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param276', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param277', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param278', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param279', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param280', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param281', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param282', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param283', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param284', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param285', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param286', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param287', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param288', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param289', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param290', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param291', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param292', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param293', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param294', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param295', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param296', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param297', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param298', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([250037, 384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param66 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param76 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param77 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param80 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param82 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param83 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param84 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param92 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param93 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param94 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param98 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param99 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param100 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param108 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param109 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param110 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param112 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param115 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param116 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param124 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param125 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param126 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param128 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param130 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param131 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param140 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param141 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param144 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param146 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param147 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param148 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param156 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param157 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param158 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param160 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param162 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param163 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param164 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param172 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param173 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param176 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param178 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param179 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param180 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param188 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param189 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param192 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param194 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param195 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param196 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg201_1):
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
        arg76_1 = self._frozen_param76
        arg77_1 = self._frozen_param77
        arg78_1 = self._frozen_param78
        arg80_1 = self._frozen_param80
        arg82_1 = self._frozen_param82
        arg83_1 = self._frozen_param83
        arg84_1 = self._frozen_param84
        arg92_1 = self._frozen_param92
        arg93_1 = self._frozen_param93
        arg94_1 = self._frozen_param94
        arg96_1 = self._frozen_param96
        arg98_1 = self._frozen_param98
        arg99_1 = self._frozen_param99
        arg100_1 = self._frozen_param100
        arg108_1 = self._frozen_param108
        arg109_1 = self._frozen_param109
        arg110_1 = self._frozen_param110
        arg112_1 = self._frozen_param112
        arg114_1 = self._frozen_param114
        arg115_1 = self._frozen_param115
        arg116_1 = self._frozen_param116
        arg124_1 = self._frozen_param124
        arg125_1 = self._frozen_param125
        arg126_1 = self._frozen_param126
        arg128_1 = self._frozen_param128
        arg130_1 = self._frozen_param130
        arg131_1 = self._frozen_param131
        arg132_1 = self._frozen_param132
        arg140_1 = self._frozen_param140
        arg141_1 = self._frozen_param141
        arg142_1 = self._frozen_param142
        arg144_1 = self._frozen_param144
        arg146_1 = self._frozen_param146
        arg147_1 = self._frozen_param147
        arg148_1 = self._frozen_param148
        arg156_1 = self._frozen_param156
        arg157_1 = self._frozen_param157
        arg158_1 = self._frozen_param158
        arg160_1 = self._frozen_param160
        arg162_1 = self._frozen_param162
        arg163_1 = self._frozen_param163
        arg164_1 = self._frozen_param164
        arg172_1 = self._frozen_param172
        arg173_1 = self._frozen_param173
        arg174_1 = self._frozen_param174
        arg176_1 = self._frozen_param176
        arg178_1 = self._frozen_param178
        arg179_1 = self._frozen_param179
        arg180_1 = self._frozen_param180
        arg188_1 = self._frozen_param188
        arg189_1 = self._frozen_param189
        arg190_1 = self._frozen_param190
        arg192_1 = self._frozen_param192
        arg194_1 = self._frozen_param194
        arg195_1 = self._frozen_param195
        arg196_1 = self._frozen_param196
        embedding = torch.ops.aten.embedding.default(arg0_1, arg201_1, 0);  arg0_1 = arg201_1 = None
        embedding_1 = self._frozen_param201
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
        embedding_2 = self._frozen_param202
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
        view = torch.ops.aten.reshape.default(add_3, [64, 384])
        cat_default_23 = self._frozen_param275
        cat_default_22 = self._frozen_param276
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view, cat_default_22);  cat_default_23 = view = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [384, 384, 384], 1);  addmm_default_11 = None
        getitem_131 = split_with_sizes_default_11[0]
        getitem_132 = split_with_sizes_default_11[1]
        view_1 = torch.ops.aten.reshape.default(getitem_132, [2, 32, 384]);  getitem_132 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 32]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        getitem_133 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_4 = torch.ops.aten.reshape.default(getitem_133, [2, 32, 384]);  getitem_133 = None
        view_5 = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 32]);  view_4 = None
        permute_3 = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        view_7 = torch.ops.aten.reshape.default(getitem_131, [2, 32, 384]);  getitem_131 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 32]);  view_7 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 12, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.1767766952966369);  permute_1 = permute_3 = permute_5 = None
        getitem_2 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        view_10 = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.reshape.default(view_10, [64, 384]);  view_10 = None
        permute_7 = self._frozen_param206
        addmm_3 = torch.ops.aten.addmm.default(arg12_1, view_11, permute_7);  arg12_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 384]);  addmm_3 = None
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
        view_13 = torch.ops.aten.reshape.default(add_8, [64, 384])
        permute_8 = self._frozen_param207
        addmm_4 = torch.ops.aten.addmm.default(arg16_1, view_13, permute_8);  arg16_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 1536]);  addmm_4 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None
        view_15 = torch.ops.aten.reshape.default(mul_6, [64, 1536]);  mul_6 = None
        permute_9 = self._frozen_param208
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_15, permute_9);  arg18_1 = view_15 = permute_9 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 384]);  addmm_5 = None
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
        view_17 = torch.ops.aten.reshape.default(add_12, [64, 384])
        cat_default_21 = self._frozen_param277
        cat_default_20 = self._frozen_param278
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_17, cat_default_20);  cat_default_21 = view_17 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [384, 384, 384], 1);  addmm_default_10 = None
        getitem_128 = split_with_sizes_default_10[0]
        getitem_129 = split_with_sizes_default_10[1]
        view_18 = torch.ops.aten.reshape.default(getitem_129, [2, 32, 384]);  getitem_129 = None
        view_19 = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 32]);  view_18 = None
        permute_11 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        getitem_130 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_21 = torch.ops.aten.reshape.default(getitem_130, [2, 32, 384]);  getitem_130 = None
        view_22 = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 32]);  view_21 = None
        permute_13 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        view_24 = torch.ops.aten.reshape.default(getitem_128, [2, 32, 384]);  getitem_128 = None
        view_25 = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 32]);  view_24 = None
        permute_15 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.1767766952966369);  permute_11 = permute_13 = permute_15 = None
        getitem_10 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_16 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_27 = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 384]);  view_27 = None
        permute_17 = self._frozen_param212
        addmm_9 = torch.ops.aten.addmm.default(arg28_1, view_28, permute_17);  arg28_1 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 384]);  addmm_9 = None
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
        view_30 = torch.ops.aten.reshape.default(add_15, [64, 384])
        permute_18 = self._frozen_param213
        addmm_10 = torch.ops.aten.addmm.default(arg32_1, view_30, permute_18);  arg32_1 = view_30 = permute_18 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 1536]);  addmm_10 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1 = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None
        view_32 = torch.ops.aten.reshape.default(mul_13, [64, 1536]);  mul_13 = None
        permute_19 = self._frozen_param214
        addmm_11 = torch.ops.aten.addmm.default(arg34_1, view_32, permute_19);  arg34_1 = view_32 = permute_19 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 384]);  addmm_11 = None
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
        view_34 = torch.ops.aten.reshape.default(add_19, [64, 384])
        cat_default_19 = self._frozen_param279
        cat_default_18 = self._frozen_param280
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_34, cat_default_18);  cat_default_19 = view_34 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [384, 384, 384], 1);  addmm_default_9 = None
        getitem_125 = split_with_sizes_default_9[0]
        getitem_126 = split_with_sizes_default_9[1]
        view_35 = torch.ops.aten.reshape.default(getitem_126, [2, 32, 384]);  getitem_126 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 32]);  view_35 = None
        permute_21 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        getitem_127 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_38 = torch.ops.aten.reshape.default(getitem_127, [2, 32, 384]);  getitem_127 = None
        view_39 = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 32]);  view_38 = None
        permute_23 = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None
        view_41 = torch.ops.aten.reshape.default(getitem_125, [2, 32, 384]);  getitem_125 = None
        view_42 = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 32]);  view_41 = None
        permute_25 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_21, permute_23, permute_25, expand_3, False, scale = 0.1767766952966369);  permute_21 = permute_23 = permute_25 = None
        getitem_18 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_26 = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_44 = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_45 = torch.ops.aten.reshape.default(view_44, [64, 384]);  view_44 = None
        permute_27 = self._frozen_param218
        addmm_15 = torch.ops.aten.addmm.default(arg44_1, view_45, permute_27);  arg44_1 = view_45 = permute_27 = None
        view_46 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 384]);  addmm_15 = None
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
        view_47 = torch.ops.aten.reshape.default(add_22, [64, 384])
        permute_28 = self._frozen_param219
        addmm_16 = torch.ops.aten.addmm.default(arg48_1, view_47, permute_28);  arg48_1 = view_47 = permute_28 = None
        view_48 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 1536]);  addmm_16 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_48, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(view_48, 0.7071067811865476);  view_48 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None
        view_49 = torch.ops.aten.reshape.default(mul_20, [64, 1536]);  mul_20 = None
        permute_29 = self._frozen_param220
        addmm_17 = torch.ops.aten.addmm.default(arg50_1, view_49, permute_29);  arg50_1 = view_49 = permute_29 = None
        view_50 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 384]);  addmm_17 = None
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
        view_51 = torch.ops.aten.reshape.default(add_26, [64, 384])
        cat_default_17 = self._frozen_param281
        cat_default_16 = self._frozen_param282
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_51, cat_default_16);  cat_default_17 = view_51 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [384, 384, 384], 1);  addmm_default_8 = None
        getitem_122 = split_with_sizes_default_8[0]
        getitem_123 = split_with_sizes_default_8[1]
        view_52 = torch.ops.aten.reshape.default(getitem_123, [2, 32, 384]);  getitem_123 = None
        view_53 = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 32]);  view_52 = None
        permute_31 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        getitem_124 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_55 = torch.ops.aten.reshape.default(getitem_124, [2, 32, 384]);  getitem_124 = None
        view_56 = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 32]);  view_55 = None
        permute_33 = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None
        view_58 = torch.ops.aten.reshape.default(getitem_122, [2, 32, 384]);  getitem_122 = None
        view_59 = torch.ops.aten.reshape.default(view_58, [2, 32, -1, 32]);  view_58 = None
        permute_35 = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_31, permute_33, permute_35, expand_3, False, scale = 0.1767766952966369);  permute_31 = permute_33 = permute_35 = None
        getitem_26 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_36 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        view_61 = torch.ops.aten.reshape.default(permute_36, [2, 32, -1]);  permute_36 = None
        view_62 = torch.ops.aten.reshape.default(view_61, [64, 384]);  view_61 = None
        permute_37 = self._frozen_param224
        addmm_21 = torch.ops.aten.addmm.default(arg60_1, view_62, permute_37);  arg60_1 = view_62 = permute_37 = None
        view_63 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 384]);  addmm_21 = None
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
        view_64 = torch.ops.aten.reshape.default(add_29, [64, 384])
        permute_38 = self._frozen_param225
        addmm_22 = torch.ops.aten.addmm.default(arg64_1, view_64, permute_38);  arg64_1 = view_64 = permute_38 = None
        view_65 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 1536]);  addmm_22 = None
        mul_25 = torch.ops.aten.mul.Tensor(view_65, 0.5)
        mul_26 = torch.ops.aten.mul.Tensor(view_65, 0.7071067811865476);  view_65 = None
        erf_3 = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None
        view_66 = torch.ops.aten.reshape.default(mul_27, [64, 1536]);  mul_27 = None
        permute_39 = self._frozen_param226
        addmm_23 = torch.ops.aten.addmm.default(arg66_1, view_66, permute_39);  arg66_1 = view_66 = permute_39 = None
        view_67 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 384]);  addmm_23 = None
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
        view_68 = torch.ops.aten.reshape.default(add_33, [64, 384])
        cat_default_15 = self._frozen_param283
        cat_default_14 = self._frozen_param284
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_68, cat_default_14);  cat_default_15 = view_68 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [384, 384, 384], 1);  addmm_default_7 = None
        getitem_119 = split_with_sizes_default_7[0]
        getitem_120 = split_with_sizes_default_7[1]
        view_69 = torch.ops.aten.reshape.default(getitem_120, [2, 32, 384]);  getitem_120 = None
        view_70 = torch.ops.aten.reshape.default(view_69, [2, 32, -1, 32]);  view_69 = None
        permute_41 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        getitem_121 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_72 = torch.ops.aten.reshape.default(getitem_121, [2, 32, 384]);  getitem_121 = None
        view_73 = torch.ops.aten.reshape.default(view_72, [2, 32, -1, 32]);  view_72 = None
        permute_43 = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3]);  view_73 = None
        view_75 = torch.ops.aten.reshape.default(getitem_119, [2, 32, 384]);  getitem_119 = None
        view_76 = torch.ops.aten.reshape.default(view_75, [2, 32, -1, 32]);  view_75 = None
        permute_45 = torch.ops.aten.permute.default(view_76, [0, 2, 1, 3]);  view_76 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_41, permute_43, permute_45, expand_3, False, scale = 0.1767766952966369);  permute_41 = permute_43 = permute_45 = None
        getitem_34 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_46 = torch.ops.aten.permute.default(getitem_34, [0, 2, 1, 3]);  getitem_34 = None
        view_78 = torch.ops.aten.reshape.default(permute_46, [2, 32, -1]);  permute_46 = None
        view_79 = torch.ops.aten.reshape.default(view_78, [64, 384]);  view_78 = None
        permute_47 = self._frozen_param230
        addmm_27 = torch.ops.aten.addmm.default(arg76_1, view_79, permute_47);  arg76_1 = view_79 = permute_47 = None
        view_80 = torch.ops.aten.reshape.default(addmm_27, [2, 32, 384]);  addmm_27 = None
        add_34 = torch.ops.aten.add.Tensor(view_80, add_33);  view_80 = add_33 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_9[0]
        getitem_39 = var_mean_9[1];  var_mean_9 = None
        add_35 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_34, getitem_39);  add_34 = getitem_39 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg77_1);  mul_30 = arg77_1 = None
        add_36 = torch.ops.aten.add.Tensor(mul_31, arg78_1);  mul_31 = arg78_1 = None
        view_81 = torch.ops.aten.reshape.default(add_36, [64, 384])
        permute_48 = self._frozen_param231
        addmm_28 = torch.ops.aten.addmm.default(arg80_1, view_81, permute_48);  arg80_1 = view_81 = permute_48 = None
        view_82 = torch.ops.aten.reshape.default(addmm_28, [2, 32, 1536]);  addmm_28 = None
        mul_32 = torch.ops.aten.mul.Tensor(view_82, 0.5)
        mul_33 = torch.ops.aten.mul.Tensor(view_82, 0.7071067811865476);  view_82 = None
        erf_4 = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_37 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_32, add_37);  mul_32 = add_37 = None
        view_83 = torch.ops.aten.reshape.default(mul_34, [64, 1536]);  mul_34 = None
        permute_49 = self._frozen_param232
        addmm_29 = torch.ops.aten.addmm.default(arg82_1, view_83, permute_49);  arg82_1 = view_83 = permute_49 = None
        view_84 = torch.ops.aten.reshape.default(addmm_29, [2, 32, 384]);  addmm_29 = None
        add_38 = torch.ops.aten.add.Tensor(view_84, add_36);  view_84 = add_36 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_10[0]
        getitem_41 = var_mean_10[1];  var_mean_10 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_38, getitem_41);  add_38 = getitem_41 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg83_1);  mul_35 = arg83_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_36, arg84_1);  mul_36 = arg84_1 = None
        view_85 = torch.ops.aten.reshape.default(add_40, [64, 384])
        cat_default_13 = self._frozen_param285
        cat_default_12 = self._frozen_param286
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_85, cat_default_12);  cat_default_13 = view_85 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [384, 384, 384], 1);  addmm_default_6 = None
        getitem_116 = split_with_sizes_default_6[0]
        getitem_117 = split_with_sizes_default_6[1]
        view_86 = torch.ops.aten.reshape.default(getitem_117, [2, 32, 384]);  getitem_117 = None
        view_87 = torch.ops.aten.reshape.default(view_86, [2, 32, -1, 32]);  view_86 = None
        permute_51 = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None
        getitem_118 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_89 = torch.ops.aten.reshape.default(getitem_118, [2, 32, 384]);  getitem_118 = None
        view_90 = torch.ops.aten.reshape.default(view_89, [2, 32, -1, 32]);  view_89 = None
        permute_53 = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3]);  view_90 = None
        view_92 = torch.ops.aten.reshape.default(getitem_116, [2, 32, 384]);  getitem_116 = None
        view_93 = torch.ops.aten.reshape.default(view_92, [2, 32, -1, 32]);  view_92 = None
        permute_55 = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_51, permute_53, permute_55, expand_3, False, scale = 0.1767766952966369);  permute_51 = permute_53 = permute_55 = None
        getitem_42 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_56 = torch.ops.aten.permute.default(getitem_42, [0, 2, 1, 3]);  getitem_42 = None
        view_95 = torch.ops.aten.reshape.default(permute_56, [2, 32, -1]);  permute_56 = None
        view_96 = torch.ops.aten.reshape.default(view_95, [64, 384]);  view_95 = None
        permute_57 = self._frozen_param236
        addmm_33 = torch.ops.aten.addmm.default(arg92_1, view_96, permute_57);  arg92_1 = view_96 = permute_57 = None
        view_97 = torch.ops.aten.reshape.default(addmm_33, [2, 32, 384]);  addmm_33 = None
        add_41 = torch.ops.aten.add.Tensor(view_97, add_40);  view_97 = add_40 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_11[0]
        getitem_47 = var_mean_11[1];  var_mean_11 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_41, getitem_47);  add_41 = getitem_47 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, arg93_1);  mul_37 = arg93_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_38, arg94_1);  mul_38 = arg94_1 = None
        view_98 = torch.ops.aten.reshape.default(add_43, [64, 384])
        permute_58 = self._frozen_param237
        addmm_34 = torch.ops.aten.addmm.default(arg96_1, view_98, permute_58);  arg96_1 = view_98 = permute_58 = None
        view_99 = torch.ops.aten.reshape.default(addmm_34, [2, 32, 1536]);  addmm_34 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_99, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(view_99, 0.7071067811865476);  view_99 = None
        erf_5 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_44 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_44);  mul_39 = add_44 = None
        view_100 = torch.ops.aten.reshape.default(mul_41, [64, 1536]);  mul_41 = None
        permute_59 = self._frozen_param238
        addmm_35 = torch.ops.aten.addmm.default(arg98_1, view_100, permute_59);  arg98_1 = view_100 = permute_59 = None
        view_101 = torch.ops.aten.reshape.default(addmm_35, [2, 32, 384]);  addmm_35 = None
        add_45 = torch.ops.aten.add.Tensor(view_101, add_43);  view_101 = add_43 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_12[0]
        getitem_49 = var_mean_12[1];  var_mean_12 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_45, getitem_49);  add_45 = getitem_49 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg99_1);  mul_42 = arg99_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_43, arg100_1);  mul_43 = arg100_1 = None
        view_102 = torch.ops.aten.reshape.default(add_47, [64, 384])
        cat_default_11 = self._frozen_param287
        cat_default_10 = self._frozen_param288
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_102, cat_default_10);  cat_default_11 = view_102 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [384, 384, 384], 1);  addmm_default_5 = None
        getitem_113 = split_with_sizes_default_5[0]
        getitem_114 = split_with_sizes_default_5[1]
        view_103 = torch.ops.aten.reshape.default(getitem_114, [2, 32, 384]);  getitem_114 = None
        view_104 = torch.ops.aten.reshape.default(view_103, [2, 32, -1, 32]);  view_103 = None
        permute_61 = torch.ops.aten.permute.default(view_104, [0, 2, 1, 3]);  view_104 = None
        getitem_115 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_106 = torch.ops.aten.reshape.default(getitem_115, [2, 32, 384]);  getitem_115 = None
        view_107 = torch.ops.aten.reshape.default(view_106, [2, 32, -1, 32]);  view_106 = None
        permute_63 = torch.ops.aten.permute.default(view_107, [0, 2, 1, 3]);  view_107 = None
        view_109 = torch.ops.aten.reshape.default(getitem_113, [2, 32, 384]);  getitem_113 = None
        view_110 = torch.ops.aten.reshape.default(view_109, [2, 32, -1, 32]);  view_109 = None
        permute_65 = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_61, permute_63, permute_65, expand_3, False, scale = 0.1767766952966369);  permute_61 = permute_63 = permute_65 = None
        getitem_50 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_66 = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None
        view_112 = torch.ops.aten.reshape.default(permute_66, [2, 32, -1]);  permute_66 = None
        view_113 = torch.ops.aten.reshape.default(view_112, [64, 384]);  view_112 = None
        permute_67 = self._frozen_param242
        addmm_39 = torch.ops.aten.addmm.default(arg108_1, view_113, permute_67);  arg108_1 = view_113 = permute_67 = None
        view_114 = torch.ops.aten.reshape.default(addmm_39, [2, 32, 384]);  addmm_39 = None
        add_48 = torch.ops.aten.add.Tensor(view_114, add_47);  view_114 = add_47 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_48, [2], correction = 0, keepdim = True)
        getitem_54 = var_mean_13[0]
        getitem_55 = var_mean_13[1];  var_mean_13 = None
        add_49 = torch.ops.aten.add.Tensor(getitem_54, 1e-12);  getitem_54 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_48, getitem_55);  add_48 = getitem_55 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg109_1);  mul_44 = arg109_1 = None
        add_50 = torch.ops.aten.add.Tensor(mul_45, arg110_1);  mul_45 = arg110_1 = None
        view_115 = torch.ops.aten.reshape.default(add_50, [64, 384])
        permute_68 = self._frozen_param243
        addmm_40 = torch.ops.aten.addmm.default(arg112_1, view_115, permute_68);  arg112_1 = view_115 = permute_68 = None
        view_116 = torch.ops.aten.reshape.default(addmm_40, [2, 32, 1536]);  addmm_40 = None
        mul_46 = torch.ops.aten.mul.Tensor(view_116, 0.5)
        mul_47 = torch.ops.aten.mul.Tensor(view_116, 0.7071067811865476);  view_116 = None
        erf_6 = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_51 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_46, add_51);  mul_46 = add_51 = None
        view_117 = torch.ops.aten.reshape.default(mul_48, [64, 1536]);  mul_48 = None
        permute_69 = self._frozen_param244
        addmm_41 = torch.ops.aten.addmm.default(arg114_1, view_117, permute_69);  arg114_1 = view_117 = permute_69 = None
        view_118 = torch.ops.aten.reshape.default(addmm_41, [2, 32, 384]);  addmm_41 = None
        add_52 = torch.ops.aten.add.Tensor(view_118, add_50);  view_118 = add_50 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_56 = var_mean_14[0]
        getitem_57 = var_mean_14[1];  var_mean_14 = None
        add_53 = torch.ops.aten.add.Tensor(getitem_56, 1e-12);  getitem_56 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_52, getitem_57);  add_52 = getitem_57 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg115_1);  mul_49 = arg115_1 = None
        add_54 = torch.ops.aten.add.Tensor(mul_50, arg116_1);  mul_50 = arg116_1 = None
        view_119 = torch.ops.aten.reshape.default(add_54, [64, 384])
        cat_default_9 = self._frozen_param289
        cat_default_8 = self._frozen_param290
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_119, cat_default_8);  cat_default_9 = view_119 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [384, 384, 384], 1);  addmm_default_4 = None
        getitem_110 = split_with_sizes_default_4[0]
        getitem_111 = split_with_sizes_default_4[1]
        view_120 = torch.ops.aten.reshape.default(getitem_111, [2, 32, 384]);  getitem_111 = None
        view_121 = torch.ops.aten.reshape.default(view_120, [2, 32, -1, 32]);  view_120 = None
        permute_71 = torch.ops.aten.permute.default(view_121, [0, 2, 1, 3]);  view_121 = None
        getitem_112 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_123 = torch.ops.aten.reshape.default(getitem_112, [2, 32, 384]);  getitem_112 = None
        view_124 = torch.ops.aten.reshape.default(view_123, [2, 32, -1, 32]);  view_123 = None
        permute_73 = torch.ops.aten.permute.default(view_124, [0, 2, 1, 3]);  view_124 = None
        view_126 = torch.ops.aten.reshape.default(getitem_110, [2, 32, 384]);  getitem_110 = None
        view_127 = torch.ops.aten.reshape.default(view_126, [2, 32, -1, 32]);  view_126 = None
        permute_75 = torch.ops.aten.permute.default(view_127, [0, 2, 1, 3]);  view_127 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_71, permute_73, permute_75, expand_3, False, scale = 0.1767766952966369);  permute_71 = permute_73 = permute_75 = None
        getitem_58 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_76 = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None
        view_129 = torch.ops.aten.reshape.default(permute_76, [2, 32, -1]);  permute_76 = None
        view_130 = torch.ops.aten.reshape.default(view_129, [64, 384]);  view_129 = None
        permute_77 = self._frozen_param248
        addmm_45 = torch.ops.aten.addmm.default(arg124_1, view_130, permute_77);  arg124_1 = view_130 = permute_77 = None
        view_131 = torch.ops.aten.reshape.default(addmm_45, [2, 32, 384]);  addmm_45 = None
        add_55 = torch.ops.aten.add.Tensor(view_131, add_54);  view_131 = add_54 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_55, [2], correction = 0, keepdim = True)
        getitem_62 = var_mean_15[0]
        getitem_63 = var_mean_15[1];  var_mean_15 = None
        add_56 = torch.ops.aten.add.Tensor(getitem_62, 1e-12);  getitem_62 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_55, getitem_63);  add_55 = getitem_63 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg125_1);  mul_51 = arg125_1 = None
        add_57 = torch.ops.aten.add.Tensor(mul_52, arg126_1);  mul_52 = arg126_1 = None
        view_132 = torch.ops.aten.reshape.default(add_57, [64, 384])
        permute_78 = self._frozen_param249
        addmm_46 = torch.ops.aten.addmm.default(arg128_1, view_132, permute_78);  arg128_1 = view_132 = permute_78 = None
        view_133 = torch.ops.aten.reshape.default(addmm_46, [2, 32, 1536]);  addmm_46 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_133, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_133, 0.7071067811865476);  view_133 = None
        erf_7 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_58 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_58);  mul_53 = add_58 = None
        view_134 = torch.ops.aten.reshape.default(mul_55, [64, 1536]);  mul_55 = None
        permute_79 = self._frozen_param250
        addmm_47 = torch.ops.aten.addmm.default(arg130_1, view_134, permute_79);  arg130_1 = view_134 = permute_79 = None
        view_135 = torch.ops.aten.reshape.default(addmm_47, [2, 32, 384]);  addmm_47 = None
        add_59 = torch.ops.aten.add.Tensor(view_135, add_57);  view_135 = add_57 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_16[0]
        getitem_65 = var_mean_16[1];  var_mean_16 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_64, 1e-12);  getitem_64 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_59, getitem_65);  add_59 = getitem_65 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg131_1);  mul_56 = arg131_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_57, arg132_1);  mul_57 = arg132_1 = None
        view_136 = torch.ops.aten.reshape.default(add_61, [64, 384])
        cat_default_7 = self._frozen_param291
        cat_default_6 = self._frozen_param292
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_136, cat_default_6);  cat_default_7 = view_136 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [384, 384, 384], 1);  addmm_default_3 = None
        getitem_107 = split_with_sizes_default_3[0]
        getitem_108 = split_with_sizes_default_3[1]
        view_137 = torch.ops.aten.reshape.default(getitem_108, [2, 32, 384]);  getitem_108 = None
        view_138 = torch.ops.aten.reshape.default(view_137, [2, 32, -1, 32]);  view_137 = None
        permute_81 = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None
        getitem_109 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_140 = torch.ops.aten.reshape.default(getitem_109, [2, 32, 384]);  getitem_109 = None
        view_141 = torch.ops.aten.reshape.default(view_140, [2, 32, -1, 32]);  view_140 = None
        permute_83 = torch.ops.aten.permute.default(view_141, [0, 2, 1, 3]);  view_141 = None
        view_143 = torch.ops.aten.reshape.default(getitem_107, [2, 32, 384]);  getitem_107 = None
        view_144 = torch.ops.aten.reshape.default(view_143, [2, 32, -1, 32]);  view_143 = None
        permute_85 = torch.ops.aten.permute.default(view_144, [0, 2, 1, 3]);  view_144 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_81, permute_83, permute_85, expand_3, False, scale = 0.1767766952966369);  permute_81 = permute_83 = permute_85 = None
        getitem_66 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_86 = torch.ops.aten.permute.default(getitem_66, [0, 2, 1, 3]);  getitem_66 = None
        view_146 = torch.ops.aten.reshape.default(permute_86, [2, 32, -1]);  permute_86 = None
        view_147 = torch.ops.aten.reshape.default(view_146, [64, 384]);  view_146 = None
        permute_87 = self._frozen_param254
        addmm_51 = torch.ops.aten.addmm.default(arg140_1, view_147, permute_87);  arg140_1 = view_147 = permute_87 = None
        view_148 = torch.ops.aten.reshape.default(addmm_51, [2, 32, 384]);  addmm_51 = None
        add_62 = torch.ops.aten.add.Tensor(view_148, add_61);  view_148 = add_61 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_17[0]
        getitem_71 = var_mean_17[1];  var_mean_17 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_70, 1e-12);  getitem_70 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_62, getitem_71);  add_62 = getitem_71 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg141_1);  mul_58 = arg141_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_59, arg142_1);  mul_59 = arg142_1 = None
        view_149 = torch.ops.aten.reshape.default(add_64, [64, 384])
        permute_88 = self._frozen_param255
        addmm_52 = torch.ops.aten.addmm.default(arg144_1, view_149, permute_88);  arg144_1 = view_149 = permute_88 = None
        view_150 = torch.ops.aten.reshape.default(addmm_52, [2, 32, 1536]);  addmm_52 = None
        mul_60 = torch.ops.aten.mul.Tensor(view_150, 0.5)
        mul_61 = torch.ops.aten.mul.Tensor(view_150, 0.7071067811865476);  view_150 = None
        erf_8 = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_65 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_60, add_65);  mul_60 = add_65 = None
        view_151 = torch.ops.aten.reshape.default(mul_62, [64, 1536]);  mul_62 = None
        permute_89 = self._frozen_param256
        addmm_53 = torch.ops.aten.addmm.default(arg146_1, view_151, permute_89);  arg146_1 = view_151 = permute_89 = None
        view_152 = torch.ops.aten.reshape.default(addmm_53, [2, 32, 384]);  addmm_53 = None
        add_66 = torch.ops.aten.add.Tensor(view_152, add_64);  view_152 = add_64 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_66, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_18[0]
        getitem_73 = var_mean_18[1];  var_mean_18 = None
        add_67 = torch.ops.aten.add.Tensor(getitem_72, 1e-12);  getitem_72 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_66, getitem_73);  add_66 = getitem_73 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, arg147_1);  mul_63 = arg147_1 = None
        add_68 = torch.ops.aten.add.Tensor(mul_64, arg148_1);  mul_64 = arg148_1 = None
        view_153 = torch.ops.aten.reshape.default(add_68, [64, 384])
        cat_default_5 = self._frozen_param293
        cat_default_4 = self._frozen_param294
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_153, cat_default_4);  cat_default_5 = view_153 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [384, 384, 384], 1);  addmm_default_2 = None
        getitem_104 = split_with_sizes_default_2[0]
        getitem_105 = split_with_sizes_default_2[1]
        view_154 = torch.ops.aten.reshape.default(getitem_105, [2, 32, 384]);  getitem_105 = None
        view_155 = torch.ops.aten.reshape.default(view_154, [2, 32, -1, 32]);  view_154 = None
        permute_91 = torch.ops.aten.permute.default(view_155, [0, 2, 1, 3]);  view_155 = None
        getitem_106 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_157 = torch.ops.aten.reshape.default(getitem_106, [2, 32, 384]);  getitem_106 = None
        view_158 = torch.ops.aten.reshape.default(view_157, [2, 32, -1, 32]);  view_157 = None
        permute_93 = torch.ops.aten.permute.default(view_158, [0, 2, 1, 3]);  view_158 = None
        view_160 = torch.ops.aten.reshape.default(getitem_104, [2, 32, 384]);  getitem_104 = None
        view_161 = torch.ops.aten.reshape.default(view_160, [2, 32, -1, 32]);  view_160 = None
        permute_95 = torch.ops.aten.permute.default(view_161, [0, 2, 1, 3]);  view_161 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_91, permute_93, permute_95, expand_3, False, scale = 0.1767766952966369);  permute_91 = permute_93 = permute_95 = None
        getitem_74 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_96 = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None
        view_163 = torch.ops.aten.reshape.default(permute_96, [2, 32, -1]);  permute_96 = None
        view_164 = torch.ops.aten.reshape.default(view_163, [64, 384]);  view_163 = None
        permute_97 = self._frozen_param260
        addmm_57 = torch.ops.aten.addmm.default(arg156_1, view_164, permute_97);  arg156_1 = view_164 = permute_97 = None
        view_165 = torch.ops.aten.reshape.default(addmm_57, [2, 32, 384]);  addmm_57 = None
        add_69 = torch.ops.aten.add.Tensor(view_165, add_68);  view_165 = add_68 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_69, [2], correction = 0, keepdim = True)
        getitem_78 = var_mean_19[0]
        getitem_79 = var_mean_19[1];  var_mean_19 = None
        add_70 = torch.ops.aten.add.Tensor(getitem_78, 1e-12);  getitem_78 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_69, getitem_79);  add_69 = getitem_79 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, arg157_1);  mul_65 = arg157_1 = None
        add_71 = torch.ops.aten.add.Tensor(mul_66, arg158_1);  mul_66 = arg158_1 = None
        view_166 = torch.ops.aten.reshape.default(add_71, [64, 384])
        permute_98 = self._frozen_param261
        addmm_58 = torch.ops.aten.addmm.default(arg160_1, view_166, permute_98);  arg160_1 = view_166 = permute_98 = None
        view_167 = torch.ops.aten.reshape.default(addmm_58, [2, 32, 1536]);  addmm_58 = None
        mul_67 = torch.ops.aten.mul.Tensor(view_167, 0.5)
        mul_68 = torch.ops.aten.mul.Tensor(view_167, 0.7071067811865476);  view_167 = None
        erf_9 = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_72 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_67, add_72);  mul_67 = add_72 = None
        view_168 = torch.ops.aten.reshape.default(mul_69, [64, 1536]);  mul_69 = None
        permute_99 = self._frozen_param262
        addmm_59 = torch.ops.aten.addmm.default(arg162_1, view_168, permute_99);  arg162_1 = view_168 = permute_99 = None
        view_169 = torch.ops.aten.reshape.default(addmm_59, [2, 32, 384]);  addmm_59 = None
        add_73 = torch.ops.aten.add.Tensor(view_169, add_71);  view_169 = add_71 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_20[0]
        getitem_81 = var_mean_20[1];  var_mean_20 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_80, 1e-12);  getitem_80 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_73, getitem_81);  add_73 = getitem_81 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg163_1);  mul_70 = arg163_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_71, arg164_1);  mul_71 = arg164_1 = None
        view_170 = torch.ops.aten.reshape.default(add_75, [64, 384])
        cat_default_3 = self._frozen_param295
        cat_default_2 = self._frozen_param296
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_170, cat_default_2);  cat_default_3 = view_170 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [384, 384, 384], 1);  addmm_default_1 = None
        getitem_101 = split_with_sizes_default_1[0]
        getitem_102 = split_with_sizes_default_1[1]
        view_171 = torch.ops.aten.reshape.default(getitem_102, [2, 32, 384]);  getitem_102 = None
        view_172 = torch.ops.aten.reshape.default(view_171, [2, 32, -1, 32]);  view_171 = None
        permute_101 = torch.ops.aten.permute.default(view_172, [0, 2, 1, 3]);  view_172 = None
        getitem_103 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_174 = torch.ops.aten.reshape.default(getitem_103, [2, 32, 384]);  getitem_103 = None
        view_175 = torch.ops.aten.reshape.default(view_174, [2, 32, -1, 32]);  view_174 = None
        permute_103 = torch.ops.aten.permute.default(view_175, [0, 2, 1, 3]);  view_175 = None
        view_177 = torch.ops.aten.reshape.default(getitem_101, [2, 32, 384]);  getitem_101 = None
        view_178 = torch.ops.aten.reshape.default(view_177, [2, 32, -1, 32]);  view_177 = None
        permute_105 = torch.ops.aten.permute.default(view_178, [0, 2, 1, 3]);  view_178 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_101, permute_103, permute_105, expand_3, False, scale = 0.1767766952966369);  permute_101 = permute_103 = permute_105 = None
        getitem_82 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_106 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_180 = torch.ops.aten.reshape.default(permute_106, [2, 32, -1]);  permute_106 = None
        view_181 = torch.ops.aten.reshape.default(view_180, [64, 384]);  view_180 = None
        permute_107 = self._frozen_param266
        addmm_63 = torch.ops.aten.addmm.default(arg172_1, view_181, permute_107);  arg172_1 = view_181 = permute_107 = None
        view_182 = torch.ops.aten.reshape.default(addmm_63, [2, 32, 384]);  addmm_63 = None
        add_76 = torch.ops.aten.add.Tensor(view_182, add_75);  view_182 = add_75 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_76, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_21[0]
        getitem_87 = var_mean_21[1];  var_mean_21 = None
        add_77 = torch.ops.aten.add.Tensor(getitem_86, 1e-12);  getitem_86 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_76, getitem_87);  add_76 = getitem_87 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg173_1);  mul_72 = arg173_1 = None
        add_78 = torch.ops.aten.add.Tensor(mul_73, arg174_1);  mul_73 = arg174_1 = None
        view_183 = torch.ops.aten.reshape.default(add_78, [64, 384])
        permute_108 = self._frozen_param267
        addmm_64 = torch.ops.aten.addmm.default(arg176_1, view_183, permute_108);  arg176_1 = view_183 = permute_108 = None
        view_184 = torch.ops.aten.reshape.default(addmm_64, [2, 32, 1536]);  addmm_64 = None
        mul_74 = torch.ops.aten.mul.Tensor(view_184, 0.5)
        mul_75 = torch.ops.aten.mul.Tensor(view_184, 0.7071067811865476);  view_184 = None
        erf_10 = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_79 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_74, add_79);  mul_74 = add_79 = None
        view_185 = torch.ops.aten.reshape.default(mul_76, [64, 1536]);  mul_76 = None
        permute_109 = self._frozen_param268
        addmm_65 = torch.ops.aten.addmm.default(arg178_1, view_185, permute_109);  arg178_1 = view_185 = permute_109 = None
        view_186 = torch.ops.aten.reshape.default(addmm_65, [2, 32, 384]);  addmm_65 = None
        add_80 = torch.ops.aten.add.Tensor(view_186, add_78);  view_186 = add_78 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_80, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_22[0]
        getitem_89 = var_mean_22[1];  var_mean_22 = None
        add_81 = torch.ops.aten.add.Tensor(getitem_88, 1e-12);  getitem_88 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_80, getitem_89);  add_80 = getitem_89 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg179_1);  mul_77 = arg179_1 = None
        add_82 = torch.ops.aten.add.Tensor(mul_78, arg180_1);  mul_78 = arg180_1 = None
        view_187 = torch.ops.aten.reshape.default(add_82, [64, 384])
        cat_default_1 = self._frozen_param297
        cat_default = self._frozen_param298
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_187, cat_default);  cat_default_1 = view_187 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [384, 384, 384], 1);  addmm_default = None
        getitem_98 = split_with_sizes_default[0]
        getitem_99 = split_with_sizes_default[1]
        view_188 = torch.ops.aten.reshape.default(getitem_99, [2, 32, 384]);  getitem_99 = None
        view_189 = torch.ops.aten.reshape.default(view_188, [2, 32, -1, 32]);  view_188 = None
        permute_111 = torch.ops.aten.permute.default(view_189, [0, 2, 1, 3]);  view_189 = None
        getitem_100 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_191 = torch.ops.aten.reshape.default(getitem_100, [2, 32, 384]);  getitem_100 = None
        view_192 = torch.ops.aten.reshape.default(view_191, [2, 32, -1, 32]);  view_191 = None
        permute_113 = torch.ops.aten.permute.default(view_192, [0, 2, 1, 3]);  view_192 = None
        view_194 = torch.ops.aten.reshape.default(getitem_98, [2, 32, 384]);  getitem_98 = None
        view_195 = torch.ops.aten.reshape.default(view_194, [2, 32, -1, 32]);  view_194 = None
        permute_115 = torch.ops.aten.permute.default(view_195, [0, 2, 1, 3]);  view_195 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_111, permute_113, permute_115, expand_3, False, scale = 0.1767766952966369);  permute_111 = permute_113 = permute_115 = expand_3 = None
        getitem_90 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_116 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_197 = torch.ops.aten.reshape.default(permute_116, [2, 32, -1]);  permute_116 = None
        view_198 = torch.ops.aten.reshape.default(view_197, [64, 384]);  view_197 = None
        permute_117 = self._frozen_param272
        addmm_69 = torch.ops.aten.addmm.default(arg188_1, view_198, permute_117);  arg188_1 = view_198 = permute_117 = None
        view_199 = torch.ops.aten.reshape.default(addmm_69, [2, 32, 384]);  addmm_69 = None
        add_83 = torch.ops.aten.add.Tensor(view_199, add_82);  view_199 = add_82 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_23[0]
        getitem_95 = var_mean_23[1];  var_mean_23 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_94, 1e-12);  getitem_94 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_83, getitem_95);  add_83 = getitem_95 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, arg189_1);  mul_79 = arg189_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_80, arg190_1);  mul_80 = arg190_1 = None
        view_200 = torch.ops.aten.reshape.default(add_85, [64, 384])
        permute_118 = self._frozen_param273
        addmm_70 = torch.ops.aten.addmm.default(arg192_1, view_200, permute_118);  arg192_1 = view_200 = permute_118 = None
        view_201 = torch.ops.aten.reshape.default(addmm_70, [2, 32, 1536]);  addmm_70 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_201, 0.5)
        mul_82 = torch.ops.aten.mul.Tensor(view_201, 0.7071067811865476);  view_201 = None
        erf_11 = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_86 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_81, add_86);  mul_81 = add_86 = None
        view_202 = torch.ops.aten.reshape.default(mul_83, [64, 1536]);  mul_83 = None
        permute_119 = self._frozen_param274
        addmm_71 = torch.ops.aten.addmm.default(arg194_1, view_202, permute_119);  arg194_1 = view_202 = permute_119 = None
        view_203 = torch.ops.aten.reshape.default(addmm_71, [2, 32, 384]);  addmm_71 = None
        add_87 = torch.ops.aten.add.Tensor(view_203, add_85);  view_203 = add_85 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean_24[0]
        getitem_97 = var_mean_24[1];  var_mean_24 = None
        add_88 = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_87, getitem_97);  add_87 = getitem_97 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, arg195_1);  mul_84 = arg195_1 = None
        add_89 = torch.ops.aten.add.Tensor(mul_85, arg196_1);  mul_85 = arg196_1 = None
        return (add_89,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg201_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
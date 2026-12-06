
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf05'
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
        self.register_buffer('_frozen_param201', torch.randn([2, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param202', torch.randn([1, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param203', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param207', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param208', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param209', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param213', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param214', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param215', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param219', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param220', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param221', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param225', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param226', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param227', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param231', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param232', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param233', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param237', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param238', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param239', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param243', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param244', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param245', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param249', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param250', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param251', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param255', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param256', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param257', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param261', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param262', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param263', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param267', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param268', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param269', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param273', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param274', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param275', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param276', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param277', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param278', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param279', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param280', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param281', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param282', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param283', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param284', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param285', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param286', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param287', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param288', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param289', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param290', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param291', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param292', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param293', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param294', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param295', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param296', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param297', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param298', torch.randn([768], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param299', torch.randn([256, 768], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30522, 128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param21 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param37 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param38 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param53 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param54 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param63 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param66 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param70 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param79 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param80 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param82 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param84 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param85 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param86 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param94 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param95 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param98 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param100 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param101 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param102 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param110 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param111 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param112 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param116 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param117 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param118 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param126 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param128 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param130 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param133 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param134 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param143 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param144 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param146 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param148 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param149 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param150 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param158 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param159 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param160 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param162 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param164 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param165 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param166 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param175 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param176 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param178 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param180 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param181 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param182 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param191 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param192 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param194 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param196 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param197 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param198 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg201_1):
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
        arg30_1 = self._frozen_param30
        arg31_1 = self._frozen_param31
        arg32_1 = self._frozen_param32
        arg34_1 = self._frozen_param34
        arg36_1 = self._frozen_param36
        arg37_1 = self._frozen_param37
        arg38_1 = self._frozen_param38
        arg46_1 = self._frozen_param46
        arg47_1 = self._frozen_param47
        arg48_1 = self._frozen_param48
        arg50_1 = self._frozen_param50
        arg52_1 = self._frozen_param52
        arg53_1 = self._frozen_param53
        arg54_1 = self._frozen_param54
        arg62_1 = self._frozen_param62
        arg63_1 = self._frozen_param63
        arg64_1 = self._frozen_param64
        arg66_1 = self._frozen_param66
        arg68_1 = self._frozen_param68
        arg69_1 = self._frozen_param69
        arg70_1 = self._frozen_param70
        arg78_1 = self._frozen_param78
        arg79_1 = self._frozen_param79
        arg80_1 = self._frozen_param80
        arg82_1 = self._frozen_param82
        arg84_1 = self._frozen_param84
        arg85_1 = self._frozen_param85
        arg86_1 = self._frozen_param86
        arg94_1 = self._frozen_param94
        arg95_1 = self._frozen_param95
        arg96_1 = self._frozen_param96
        arg98_1 = self._frozen_param98
        arg100_1 = self._frozen_param100
        arg101_1 = self._frozen_param101
        arg102_1 = self._frozen_param102
        arg110_1 = self._frozen_param110
        arg111_1 = self._frozen_param111
        arg112_1 = self._frozen_param112
        arg114_1 = self._frozen_param114
        arg116_1 = self._frozen_param116
        arg117_1 = self._frozen_param117
        arg118_1 = self._frozen_param118
        arg126_1 = self._frozen_param126
        arg127_1 = self._frozen_param127
        arg128_1 = self._frozen_param128
        arg130_1 = self._frozen_param130
        arg132_1 = self._frozen_param132
        arg133_1 = self._frozen_param133
        arg134_1 = self._frozen_param134
        arg142_1 = self._frozen_param142
        arg143_1 = self._frozen_param143
        arg144_1 = self._frozen_param144
        arg146_1 = self._frozen_param146
        arg148_1 = self._frozen_param148
        arg149_1 = self._frozen_param149
        arg150_1 = self._frozen_param150
        arg158_1 = self._frozen_param158
        arg159_1 = self._frozen_param159
        arg160_1 = self._frozen_param160
        arg162_1 = self._frozen_param162
        arg164_1 = self._frozen_param164
        arg165_1 = self._frozen_param165
        arg166_1 = self._frozen_param166
        arg174_1 = self._frozen_param174
        arg175_1 = self._frozen_param175
        arg176_1 = self._frozen_param176
        arg178_1 = self._frozen_param178
        arg180_1 = self._frozen_param180
        arg181_1 = self._frozen_param181
        arg182_1 = self._frozen_param182
        arg190_1 = self._frozen_param190
        arg191_1 = self._frozen_param191
        arg192_1 = self._frozen_param192
        arg194_1 = self._frozen_param194
        arg196_1 = self._frozen_param196
        arg197_1 = self._frozen_param197
        arg198_1 = self._frozen_param198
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
        view = torch.ops.aten.reshape.default(add_3, [64, 128]);  add_3 = None
        permute = self._frozen_param203
        addmm = torch.ops.aten.addmm.default(arg6_1, view, permute);  arg6_1 = view = permute = None
        view_1 = torch.ops.aten.reshape.default(addmm, [2, 32, 256]);  addmm = None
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
        view_2 = torch.ops.aten.reshape.default(view_1, [64, 256])
        cat_default_23 = self._frozen_param276
        cat_default_22 = self._frozen_param277
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view_2, cat_default_22);  cat_default_23 = view_2 = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [256, 256, 256], 1);  addmm_default_11 = None
        getitem_131 = split_with_sizes_default_11[0]
        getitem_132 = split_with_sizes_default_11[1]
        view_3 = torch.ops.aten.reshape.default(getitem_132, [2, 32, 256]);  getitem_132 = None
        view_4 = torch.ops.aten.reshape.default(view_3, [2, 32, -1, 64]);  view_3 = None
        permute_2 = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        getitem_133 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_6 = torch.ops.aten.reshape.default(getitem_133, [2, 32, 256]);  getitem_133 = None
        view_7 = torch.ops.aten.reshape.default(view_6, [2, 32, -1, 64]);  view_6 = None
        permute_4 = torch.ops.aten.permute.default(view_7, [0, 2, 1, 3]);  view_7 = None
        view_9 = torch.ops.aten.reshape.default(getitem_131, [2, 32, 256]);  getitem_131 = None
        view_10 = torch.ops.aten.reshape.default(view_9, [2, 32, -1, 64]);  view_9 = None
        permute_6 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        full_default_2 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3 = torch.ops.aten.expand.default(where, [2, 4, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, permute_4, permute_6, expand_3, False, scale = 0.125);  permute_2 = permute_4 = permute_6 = None
        getitem_2 = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_7 = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None
        view_12 = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None
        view_13 = torch.ops.aten.reshape.default(view_12, [64, 256]);  view_12 = None
        permute_8 = self._frozen_param207
        addmm_4 = torch.ops.aten.addmm.default(arg14_1, view_13, permute_8);  arg14_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 256]);  addmm_4 = None
        add_6 = torch.ops.aten.add.Tensor(view_14, view_1);  view_14 = view_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_1[0]
        getitem_7 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        mul_2 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3 = torch.ops.aten.mul.Tensor(mul_2, arg15_1);  mul_2 = arg15_1 = None
        add_8 = torch.ops.aten.add.Tensor(mul_3, arg16_1);  mul_3 = arg16_1 = None
        view_15 = torch.ops.aten.reshape.default(add_8, [64, 256])
        permute_9 = self._frozen_param208
        addmm_5 = torch.ops.aten.addmm.default(arg18_1, view_15, permute_9);  arg18_1 = view_15 = permute_9 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 1024]);  addmm_5 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_16, 0.5)
        mul_5 = torch.ops.aten.mul.Tensor(view_16, 0.7071067811865476);  view_16 = None
        erf = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None
        view_17 = torch.ops.aten.reshape.default(mul_6, [64, 1024]);  mul_6 = None
        permute_10 = self._frozen_param209
        addmm_6 = torch.ops.aten.addmm.default(arg20_1, view_17, permute_10);  arg20_1 = view_17 = permute_10 = None
        view_18 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 256]);  addmm_6 = None
        add_10 = torch.ops.aten.add.Tensor(view_18, add_8);  view_18 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_2[0]
        getitem_9 = var_mean_2[1];  var_mean_2 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, arg21_1);  mul_7 = arg21_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_8, arg22_1);  mul_8 = arg22_1 = None
        view_19 = torch.ops.aten.reshape.default(add_12, [64, 256])
        cat_default_21 = self._frozen_param278
        cat_default_20 = self._frozen_param279
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_19, cat_default_20);  cat_default_21 = view_19 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [256, 256, 256], 1);  addmm_default_10 = None
        getitem_128 = split_with_sizes_default_10[0]
        getitem_129 = split_with_sizes_default_10[1]
        view_20 = torch.ops.aten.reshape.default(getitem_129, [2, 32, 256]);  getitem_129 = None
        view_21 = torch.ops.aten.reshape.default(view_20, [2, 32, -1, 64]);  view_20 = None
        permute_12 = torch.ops.aten.permute.default(view_21, [0, 2, 1, 3]);  view_21 = None
        getitem_130 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_23 = torch.ops.aten.reshape.default(getitem_130, [2, 32, 256]);  getitem_130 = None
        view_24 = torch.ops.aten.reshape.default(view_23, [2, 32, -1, 64]);  view_23 = None
        permute_14 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        view_26 = torch.ops.aten.reshape.default(getitem_128, [2, 32, 256]);  getitem_128 = None
        view_27 = torch.ops.aten.reshape.default(view_26, [2, 32, -1, 64]);  view_26 = None
        permute_16 = torch.ops.aten.permute.default(view_27, [0, 2, 1, 3]);  view_27 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_12, permute_14, permute_16, expand_3, False, scale = 0.125);  permute_12 = permute_14 = permute_16 = None
        getitem_10 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_17 = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None
        view_29 = torch.ops.aten.reshape.default(permute_17, [2, 32, -1]);  permute_17 = None
        view_30 = torch.ops.aten.reshape.default(view_29, [64, 256]);  view_29 = None
        permute_18 = self._frozen_param213
        addmm_10 = torch.ops.aten.addmm.default(arg30_1, view_30, permute_18);  arg30_1 = view_30 = permute_18 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 256]);  addmm_10 = None
        add_13 = torch.ops.aten.add.Tensor(view_31, add_12);  view_31 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_3[0]
        getitem_15 = var_mean_3[1];  var_mean_3 = None
        add_14 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg31_1);  mul_9 = arg31_1 = None
        add_15 = torch.ops.aten.add.Tensor(mul_10, arg32_1);  mul_10 = arg32_1 = None
        view_32 = torch.ops.aten.reshape.default(add_15, [64, 256])
        permute_19 = self._frozen_param214
        addmm_11 = torch.ops.aten.addmm.default(arg34_1, view_32, permute_19);  arg34_1 = view_32 = permute_19 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 1024]);  addmm_11 = None
        mul_11 = torch.ops.aten.mul.Tensor(view_33, 0.5)
        mul_12 = torch.ops.aten.mul.Tensor(view_33, 0.7071067811865476);  view_33 = None
        erf_1 = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13 = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None
        view_34 = torch.ops.aten.reshape.default(mul_13, [64, 1024]);  mul_13 = None
        permute_20 = self._frozen_param215
        addmm_12 = torch.ops.aten.addmm.default(arg36_1, view_34, permute_20);  arg36_1 = view_34 = permute_20 = None
        view_35 = torch.ops.aten.reshape.default(addmm_12, [2, 32, 256]);  addmm_12 = None
        add_17 = torch.ops.aten.add.Tensor(view_35, add_15);  view_35 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_4[0]
        getitem_17 = var_mean_4[1];  var_mean_4 = None
        add_18 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        mul_14 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_14, arg37_1);  mul_14 = arg37_1 = None
        add_19 = torch.ops.aten.add.Tensor(mul_15, arg38_1);  mul_15 = arg38_1 = None
        view_36 = torch.ops.aten.reshape.default(add_19, [64, 256])
        cat_default_19 = self._frozen_param280
        cat_default_18 = self._frozen_param281
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_36, cat_default_18);  cat_default_19 = view_36 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [256, 256, 256], 1);  addmm_default_9 = None
        getitem_125 = split_with_sizes_default_9[0]
        getitem_126 = split_with_sizes_default_9[1]
        view_37 = torch.ops.aten.reshape.default(getitem_126, [2, 32, 256]);  getitem_126 = None
        view_38 = torch.ops.aten.reshape.default(view_37, [2, 32, -1, 64]);  view_37 = None
        permute_22 = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3]);  view_38 = None
        getitem_127 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_40 = torch.ops.aten.reshape.default(getitem_127, [2, 32, 256]);  getitem_127 = None
        view_41 = torch.ops.aten.reshape.default(view_40, [2, 32, -1, 64]);  view_40 = None
        permute_24 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3]);  view_41 = None
        view_43 = torch.ops.aten.reshape.default(getitem_125, [2, 32, 256]);  getitem_125 = None
        view_44 = torch.ops.aten.reshape.default(view_43, [2, 32, -1, 64]);  view_43 = None
        permute_26 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_24, permute_26, expand_3, False, scale = 0.125);  permute_22 = permute_24 = permute_26 = None
        getitem_18 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_27 = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_46 = torch.ops.aten.reshape.default(permute_27, [2, 32, -1]);  permute_27 = None
        view_47 = torch.ops.aten.reshape.default(view_46, [64, 256]);  view_46 = None
        permute_28 = self._frozen_param219
        addmm_16 = torch.ops.aten.addmm.default(arg46_1, view_47, permute_28);  arg46_1 = view_47 = permute_28 = None
        view_48 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 256]);  addmm_16 = None
        add_20 = torch.ops.aten.add.Tensor(view_48, add_19);  view_48 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_5[0]
        getitem_23 = var_mean_5[1];  var_mean_5 = None
        add_21 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_20, getitem_23);  add_20 = getitem_23 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg47_1);  mul_16 = arg47_1 = None
        add_22 = torch.ops.aten.add.Tensor(mul_17, arg48_1);  mul_17 = arg48_1 = None
        view_49 = torch.ops.aten.reshape.default(add_22, [64, 256])
        permute_29 = self._frozen_param220
        addmm_17 = torch.ops.aten.addmm.default(arg50_1, view_49, permute_29);  arg50_1 = view_49 = permute_29 = None
        view_50 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 1024]);  addmm_17 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_50, 0.5)
        mul_19 = torch.ops.aten.mul.Tensor(view_50, 0.7071067811865476);  view_50 = None
        erf_2 = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None
        view_51 = torch.ops.aten.reshape.default(mul_20, [64, 1024]);  mul_20 = None
        permute_30 = self._frozen_param221
        addmm_18 = torch.ops.aten.addmm.default(arg52_1, view_51, permute_30);  arg52_1 = view_51 = permute_30 = None
        view_52 = torch.ops.aten.reshape.default(addmm_18, [2, 32, 256]);  addmm_18 = None
        add_24 = torch.ops.aten.add.Tensor(view_52, add_22);  view_52 = add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_6[0]
        getitem_25 = var_mean_6[1];  var_mean_6 = None
        add_25 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_24, getitem_25);  add_24 = getitem_25 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg53_1);  mul_21 = arg53_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_22, arg54_1);  mul_22 = arg54_1 = None
        view_53 = torch.ops.aten.reshape.default(add_26, [64, 256])
        cat_default_17 = self._frozen_param282
        cat_default_16 = self._frozen_param283
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_53, cat_default_16);  cat_default_17 = view_53 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [256, 256, 256], 1);  addmm_default_8 = None
        getitem_122 = split_with_sizes_default_8[0]
        getitem_123 = split_with_sizes_default_8[1]
        view_54 = torch.ops.aten.reshape.default(getitem_123, [2, 32, 256]);  getitem_123 = None
        view_55 = torch.ops.aten.reshape.default(view_54, [2, 32, -1, 64]);  view_54 = None
        permute_32 = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None
        getitem_124 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_57 = torch.ops.aten.reshape.default(getitem_124, [2, 32, 256]);  getitem_124 = None
        view_58 = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 64]);  view_57 = None
        permute_34 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        view_60 = torch.ops.aten.reshape.default(getitem_122, [2, 32, 256]);  getitem_122 = None
        view_61 = torch.ops.aten.reshape.default(view_60, [2, 32, -1, 64]);  view_60 = None
        permute_36 = torch.ops.aten.permute.default(view_61, [0, 2, 1, 3]);  view_61 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_32, permute_34, permute_36, expand_3, False, scale = 0.125);  permute_32 = permute_34 = permute_36 = None
        getitem_26 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_37 = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None
        view_63 = torch.ops.aten.reshape.default(permute_37, [2, 32, -1]);  permute_37 = None
        view_64 = torch.ops.aten.reshape.default(view_63, [64, 256]);  view_63 = None
        permute_38 = self._frozen_param225
        addmm_22 = torch.ops.aten.addmm.default(arg62_1, view_64, permute_38);  arg62_1 = view_64 = permute_38 = None
        view_65 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 256]);  addmm_22 = None
        add_27 = torch.ops.aten.add.Tensor(view_65, add_26);  view_65 = add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_7[0]
        getitem_31 = var_mean_7[1];  var_mean_7 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_27, getitem_31);  add_27 = getitem_31 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, arg63_1);  mul_23 = arg63_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_24, arg64_1);  mul_24 = arg64_1 = None
        view_66 = torch.ops.aten.reshape.default(add_29, [64, 256])
        permute_39 = self._frozen_param226
        addmm_23 = torch.ops.aten.addmm.default(arg66_1, view_66, permute_39);  arg66_1 = view_66 = permute_39 = None
        view_67 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 1024]);  addmm_23 = None
        mul_25 = torch.ops.aten.mul.Tensor(view_67, 0.5)
        mul_26 = torch.ops.aten.mul.Tensor(view_67, 0.7071067811865476);  view_67 = None
        erf_3 = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None
        view_68 = torch.ops.aten.reshape.default(mul_27, [64, 1024]);  mul_27 = None
        permute_40 = self._frozen_param227
        addmm_24 = torch.ops.aten.addmm.default(arg68_1, view_68, permute_40);  arg68_1 = view_68 = permute_40 = None
        view_69 = torch.ops.aten.reshape.default(addmm_24, [2, 32, 256]);  addmm_24 = None
        add_31 = torch.ops.aten.add.Tensor(view_69, add_29);  view_69 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_8[0]
        getitem_33 = var_mean_8[1];  var_mean_8 = None
        add_32 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_31, getitem_33);  add_31 = getitem_33 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg69_1);  mul_28 = arg69_1 = None
        add_33 = torch.ops.aten.add.Tensor(mul_29, arg70_1);  mul_29 = arg70_1 = None
        view_70 = torch.ops.aten.reshape.default(add_33, [64, 256])
        cat_default_15 = self._frozen_param284
        cat_default_14 = self._frozen_param285
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_70, cat_default_14);  cat_default_15 = view_70 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [256, 256, 256], 1);  addmm_default_7 = None
        getitem_119 = split_with_sizes_default_7[0]
        getitem_120 = split_with_sizes_default_7[1]
        view_71 = torch.ops.aten.reshape.default(getitem_120, [2, 32, 256]);  getitem_120 = None
        view_72 = torch.ops.aten.reshape.default(view_71, [2, 32, -1, 64]);  view_71 = None
        permute_42 = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None
        getitem_121 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_74 = torch.ops.aten.reshape.default(getitem_121, [2, 32, 256]);  getitem_121 = None
        view_75 = torch.ops.aten.reshape.default(view_74, [2, 32, -1, 64]);  view_74 = None
        permute_44 = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None
        view_77 = torch.ops.aten.reshape.default(getitem_119, [2, 32, 256]);  getitem_119 = None
        view_78 = torch.ops.aten.reshape.default(view_77, [2, 32, -1, 64]);  view_77 = None
        permute_46 = torch.ops.aten.permute.default(view_78, [0, 2, 1, 3]);  view_78 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_42, permute_44, permute_46, expand_3, False, scale = 0.125);  permute_42 = permute_44 = permute_46 = None
        getitem_34 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_47 = torch.ops.aten.permute.default(getitem_34, [0, 2, 1, 3]);  getitem_34 = None
        view_80 = torch.ops.aten.reshape.default(permute_47, [2, 32, -1]);  permute_47 = None
        view_81 = torch.ops.aten.reshape.default(view_80, [64, 256]);  view_80 = None
        permute_48 = self._frozen_param231
        addmm_28 = torch.ops.aten.addmm.default(arg78_1, view_81, permute_48);  arg78_1 = view_81 = permute_48 = None
        view_82 = torch.ops.aten.reshape.default(addmm_28, [2, 32, 256]);  addmm_28 = None
        add_34 = torch.ops.aten.add.Tensor(view_82, add_33);  view_82 = add_33 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_9[0]
        getitem_39 = var_mean_9[1];  var_mean_9 = None
        add_35 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_34, getitem_39);  add_34 = getitem_39 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg79_1);  mul_30 = arg79_1 = None
        add_36 = torch.ops.aten.add.Tensor(mul_31, arg80_1);  mul_31 = arg80_1 = None
        view_83 = torch.ops.aten.reshape.default(add_36, [64, 256])
        permute_49 = self._frozen_param232
        addmm_29 = torch.ops.aten.addmm.default(arg82_1, view_83, permute_49);  arg82_1 = view_83 = permute_49 = None
        view_84 = torch.ops.aten.reshape.default(addmm_29, [2, 32, 1024]);  addmm_29 = None
        mul_32 = torch.ops.aten.mul.Tensor(view_84, 0.5)
        mul_33 = torch.ops.aten.mul.Tensor(view_84, 0.7071067811865476);  view_84 = None
        erf_4 = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_37 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34 = torch.ops.aten.mul.Tensor(mul_32, add_37);  mul_32 = add_37 = None
        view_85 = torch.ops.aten.reshape.default(mul_34, [64, 1024]);  mul_34 = None
        permute_50 = self._frozen_param233
        addmm_30 = torch.ops.aten.addmm.default(arg84_1, view_85, permute_50);  arg84_1 = view_85 = permute_50 = None
        view_86 = torch.ops.aten.reshape.default(addmm_30, [2, 32, 256]);  addmm_30 = None
        add_38 = torch.ops.aten.add.Tensor(view_86, add_36);  view_86 = add_36 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_10[0]
        getitem_41 = var_mean_10[1];  var_mean_10 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_38, getitem_41);  add_38 = getitem_41 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg85_1);  mul_35 = arg85_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_36, arg86_1);  mul_36 = arg86_1 = None
        view_87 = torch.ops.aten.reshape.default(add_40, [64, 256])
        cat_default_13 = self._frozen_param286
        cat_default_12 = self._frozen_param287
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_87, cat_default_12);  cat_default_13 = view_87 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [256, 256, 256], 1);  addmm_default_6 = None
        getitem_116 = split_with_sizes_default_6[0]
        getitem_117 = split_with_sizes_default_6[1]
        view_88 = torch.ops.aten.reshape.default(getitem_117, [2, 32, 256]);  getitem_117 = None
        view_89 = torch.ops.aten.reshape.default(view_88, [2, 32, -1, 64]);  view_88 = None
        permute_52 = torch.ops.aten.permute.default(view_89, [0, 2, 1, 3]);  view_89 = None
        getitem_118 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_91 = torch.ops.aten.reshape.default(getitem_118, [2, 32, 256]);  getitem_118 = None
        view_92 = torch.ops.aten.reshape.default(view_91, [2, 32, -1, 64]);  view_91 = None
        permute_54 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        view_94 = torch.ops.aten.reshape.default(getitem_116, [2, 32, 256]);  getitem_116 = None
        view_95 = torch.ops.aten.reshape.default(view_94, [2, 32, -1, 64]);  view_94 = None
        permute_56 = torch.ops.aten.permute.default(view_95, [0, 2, 1, 3]);  view_95 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_52, permute_54, permute_56, expand_3, False, scale = 0.125);  permute_52 = permute_54 = permute_56 = None
        getitem_42 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_57 = torch.ops.aten.permute.default(getitem_42, [0, 2, 1, 3]);  getitem_42 = None
        view_97 = torch.ops.aten.reshape.default(permute_57, [2, 32, -1]);  permute_57 = None
        view_98 = torch.ops.aten.reshape.default(view_97, [64, 256]);  view_97 = None
        permute_58 = self._frozen_param237
        addmm_34 = torch.ops.aten.addmm.default(arg94_1, view_98, permute_58);  arg94_1 = view_98 = permute_58 = None
        view_99 = torch.ops.aten.reshape.default(addmm_34, [2, 32, 256]);  addmm_34 = None
        add_41 = torch.ops.aten.add.Tensor(view_99, add_40);  view_99 = add_40 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_11[0]
        getitem_47 = var_mean_11[1];  var_mean_11 = None
        add_42 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_41, getitem_47);  add_41 = getitem_47 = None
        mul_37 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_38 = torch.ops.aten.mul.Tensor(mul_37, arg95_1);  mul_37 = arg95_1 = None
        add_43 = torch.ops.aten.add.Tensor(mul_38, arg96_1);  mul_38 = arg96_1 = None
        view_100 = torch.ops.aten.reshape.default(add_43, [64, 256])
        permute_59 = self._frozen_param238
        addmm_35 = torch.ops.aten.addmm.default(arg98_1, view_100, permute_59);  arg98_1 = view_100 = permute_59 = None
        view_101 = torch.ops.aten.reshape.default(addmm_35, [2, 32, 1024]);  addmm_35 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_101, 0.5)
        mul_40 = torch.ops.aten.mul.Tensor(view_101, 0.7071067811865476);  view_101 = None
        erf_5 = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_44 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_39, add_44);  mul_39 = add_44 = None
        view_102 = torch.ops.aten.reshape.default(mul_41, [64, 1024]);  mul_41 = None
        permute_60 = self._frozen_param239
        addmm_36 = torch.ops.aten.addmm.default(arg100_1, view_102, permute_60);  arg100_1 = view_102 = permute_60 = None
        view_103 = torch.ops.aten.reshape.default(addmm_36, [2, 32, 256]);  addmm_36 = None
        add_45 = torch.ops.aten.add.Tensor(view_103, add_43);  view_103 = add_43 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_12[0]
        getitem_49 = var_mean_12[1];  var_mean_12 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_45, getitem_49);  add_45 = getitem_49 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg101_1);  mul_42 = arg101_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_43, arg102_1);  mul_43 = arg102_1 = None
        view_104 = torch.ops.aten.reshape.default(add_47, [64, 256])
        cat_default_11 = self._frozen_param288
        cat_default_10 = self._frozen_param289
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_104, cat_default_10);  cat_default_11 = view_104 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [256, 256, 256], 1);  addmm_default_5 = None
        getitem_113 = split_with_sizes_default_5[0]
        getitem_114 = split_with_sizes_default_5[1]
        view_105 = torch.ops.aten.reshape.default(getitem_114, [2, 32, 256]);  getitem_114 = None
        view_106 = torch.ops.aten.reshape.default(view_105, [2, 32, -1, 64]);  view_105 = None
        permute_62 = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None
        getitem_115 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_108 = torch.ops.aten.reshape.default(getitem_115, [2, 32, 256]);  getitem_115 = None
        view_109 = torch.ops.aten.reshape.default(view_108, [2, 32, -1, 64]);  view_108 = None
        permute_64 = torch.ops.aten.permute.default(view_109, [0, 2, 1, 3]);  view_109 = None
        view_111 = torch.ops.aten.reshape.default(getitem_113, [2, 32, 256]);  getitem_113 = None
        view_112 = torch.ops.aten.reshape.default(view_111, [2, 32, -1, 64]);  view_111 = None
        permute_66 = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_62, permute_64, permute_66, expand_3, False, scale = 0.125);  permute_62 = permute_64 = permute_66 = None
        getitem_50 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_67 = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None
        view_114 = torch.ops.aten.reshape.default(permute_67, [2, 32, -1]);  permute_67 = None
        view_115 = torch.ops.aten.reshape.default(view_114, [64, 256]);  view_114 = None
        permute_68 = self._frozen_param243
        addmm_40 = torch.ops.aten.addmm.default(arg110_1, view_115, permute_68);  arg110_1 = view_115 = permute_68 = None
        view_116 = torch.ops.aten.reshape.default(addmm_40, [2, 32, 256]);  addmm_40 = None
        add_48 = torch.ops.aten.add.Tensor(view_116, add_47);  view_116 = add_47 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_48, [2], correction = 0, keepdim = True)
        getitem_54 = var_mean_13[0]
        getitem_55 = var_mean_13[1];  var_mean_13 = None
        add_49 = torch.ops.aten.add.Tensor(getitem_54, 1e-12);  getitem_54 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_48, getitem_55);  add_48 = getitem_55 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg111_1);  mul_44 = arg111_1 = None
        add_50 = torch.ops.aten.add.Tensor(mul_45, arg112_1);  mul_45 = arg112_1 = None
        view_117 = torch.ops.aten.reshape.default(add_50, [64, 256])
        permute_69 = self._frozen_param244
        addmm_41 = torch.ops.aten.addmm.default(arg114_1, view_117, permute_69);  arg114_1 = view_117 = permute_69 = None
        view_118 = torch.ops.aten.reshape.default(addmm_41, [2, 32, 1024]);  addmm_41 = None
        mul_46 = torch.ops.aten.mul.Tensor(view_118, 0.5)
        mul_47 = torch.ops.aten.mul.Tensor(view_118, 0.7071067811865476);  view_118 = None
        erf_6 = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_51 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_48 = torch.ops.aten.mul.Tensor(mul_46, add_51);  mul_46 = add_51 = None
        view_119 = torch.ops.aten.reshape.default(mul_48, [64, 1024]);  mul_48 = None
        permute_70 = self._frozen_param245
        addmm_42 = torch.ops.aten.addmm.default(arg116_1, view_119, permute_70);  arg116_1 = view_119 = permute_70 = None
        view_120 = torch.ops.aten.reshape.default(addmm_42, [2, 32, 256]);  addmm_42 = None
        add_52 = torch.ops.aten.add.Tensor(view_120, add_50);  view_120 = add_50 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_56 = var_mean_14[0]
        getitem_57 = var_mean_14[1];  var_mean_14 = None
        add_53 = torch.ops.aten.add.Tensor(getitem_56, 1e-12);  getitem_56 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_52, getitem_57);  add_52 = getitem_57 = None
        mul_49 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_50 = torch.ops.aten.mul.Tensor(mul_49, arg117_1);  mul_49 = arg117_1 = None
        add_54 = torch.ops.aten.add.Tensor(mul_50, arg118_1);  mul_50 = arg118_1 = None
        view_121 = torch.ops.aten.reshape.default(add_54, [64, 256])
        cat_default_9 = self._frozen_param290
        cat_default_8 = self._frozen_param291
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_121, cat_default_8);  cat_default_9 = view_121 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [256, 256, 256], 1);  addmm_default_4 = None
        getitem_110 = split_with_sizes_default_4[0]
        getitem_111 = split_with_sizes_default_4[1]
        view_122 = torch.ops.aten.reshape.default(getitem_111, [2, 32, 256]);  getitem_111 = None
        view_123 = torch.ops.aten.reshape.default(view_122, [2, 32, -1, 64]);  view_122 = None
        permute_72 = torch.ops.aten.permute.default(view_123, [0, 2, 1, 3]);  view_123 = None
        getitem_112 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_125 = torch.ops.aten.reshape.default(getitem_112, [2, 32, 256]);  getitem_112 = None
        view_126 = torch.ops.aten.reshape.default(view_125, [2, 32, -1, 64]);  view_125 = None
        permute_74 = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None
        view_128 = torch.ops.aten.reshape.default(getitem_110, [2, 32, 256]);  getitem_110 = None
        view_129 = torch.ops.aten.reshape.default(view_128, [2, 32, -1, 64]);  view_128 = None
        permute_76 = torch.ops.aten.permute.default(view_129, [0, 2, 1, 3]);  view_129 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_72, permute_74, permute_76, expand_3, False, scale = 0.125);  permute_72 = permute_74 = permute_76 = None
        getitem_58 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_77 = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None
        view_131 = torch.ops.aten.reshape.default(permute_77, [2, 32, -1]);  permute_77 = None
        view_132 = torch.ops.aten.reshape.default(view_131, [64, 256]);  view_131 = None
        permute_78 = self._frozen_param249
        addmm_46 = torch.ops.aten.addmm.default(arg126_1, view_132, permute_78);  arg126_1 = view_132 = permute_78 = None
        view_133 = torch.ops.aten.reshape.default(addmm_46, [2, 32, 256]);  addmm_46 = None
        add_55 = torch.ops.aten.add.Tensor(view_133, add_54);  view_133 = add_54 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_55, [2], correction = 0, keepdim = True)
        getitem_62 = var_mean_15[0]
        getitem_63 = var_mean_15[1];  var_mean_15 = None
        add_56 = torch.ops.aten.add.Tensor(getitem_62, 1e-12);  getitem_62 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_55, getitem_63);  add_55 = getitem_63 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg127_1);  mul_51 = arg127_1 = None
        add_57 = torch.ops.aten.add.Tensor(mul_52, arg128_1);  mul_52 = arg128_1 = None
        view_134 = torch.ops.aten.reshape.default(add_57, [64, 256])
        permute_79 = self._frozen_param250
        addmm_47 = torch.ops.aten.addmm.default(arg130_1, view_134, permute_79);  arg130_1 = view_134 = permute_79 = None
        view_135 = torch.ops.aten.reshape.default(addmm_47, [2, 32, 1024]);  addmm_47 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_135, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_135, 0.7071067811865476);  view_135 = None
        erf_7 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_58 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_58);  mul_53 = add_58 = None
        view_136 = torch.ops.aten.reshape.default(mul_55, [64, 1024]);  mul_55 = None
        permute_80 = self._frozen_param251
        addmm_48 = torch.ops.aten.addmm.default(arg132_1, view_136, permute_80);  arg132_1 = view_136 = permute_80 = None
        view_137 = torch.ops.aten.reshape.default(addmm_48, [2, 32, 256]);  addmm_48 = None
        add_59 = torch.ops.aten.add.Tensor(view_137, add_57);  view_137 = add_57 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_64 = var_mean_16[0]
        getitem_65 = var_mean_16[1];  var_mean_16 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_64, 1e-12);  getitem_64 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_59, getitem_65);  add_59 = getitem_65 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg133_1);  mul_56 = arg133_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_57, arg134_1);  mul_57 = arg134_1 = None
        view_138 = torch.ops.aten.reshape.default(add_61, [64, 256])
        cat_default_7 = self._frozen_param292
        cat_default_6 = self._frozen_param293
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_138, cat_default_6);  cat_default_7 = view_138 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [256, 256, 256], 1);  addmm_default_3 = None
        getitem_107 = split_with_sizes_default_3[0]
        getitem_108 = split_with_sizes_default_3[1]
        view_139 = torch.ops.aten.reshape.default(getitem_108, [2, 32, 256]);  getitem_108 = None
        view_140 = torch.ops.aten.reshape.default(view_139, [2, 32, -1, 64]);  view_139 = None
        permute_82 = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None
        getitem_109 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_142 = torch.ops.aten.reshape.default(getitem_109, [2, 32, 256]);  getitem_109 = None
        view_143 = torch.ops.aten.reshape.default(view_142, [2, 32, -1, 64]);  view_142 = None
        permute_84 = torch.ops.aten.permute.default(view_143, [0, 2, 1, 3]);  view_143 = None
        view_145 = torch.ops.aten.reshape.default(getitem_107, [2, 32, 256]);  getitem_107 = None
        view_146 = torch.ops.aten.reshape.default(view_145, [2, 32, -1, 64]);  view_145 = None
        permute_86 = torch.ops.aten.permute.default(view_146, [0, 2, 1, 3]);  view_146 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_82, permute_84, permute_86, expand_3, False, scale = 0.125);  permute_82 = permute_84 = permute_86 = None
        getitem_66 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_87 = torch.ops.aten.permute.default(getitem_66, [0, 2, 1, 3]);  getitem_66 = None
        view_148 = torch.ops.aten.reshape.default(permute_87, [2, 32, -1]);  permute_87 = None
        view_149 = torch.ops.aten.reshape.default(view_148, [64, 256]);  view_148 = None
        permute_88 = self._frozen_param255
        addmm_52 = torch.ops.aten.addmm.default(arg142_1, view_149, permute_88);  arg142_1 = view_149 = permute_88 = None
        view_150 = torch.ops.aten.reshape.default(addmm_52, [2, 32, 256]);  addmm_52 = None
        add_62 = torch.ops.aten.add.Tensor(view_150, add_61);  view_150 = add_61 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_70 = var_mean_17[0]
        getitem_71 = var_mean_17[1];  var_mean_17 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_70, 1e-12);  getitem_70 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_62, getitem_71);  add_62 = getitem_71 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg143_1);  mul_58 = arg143_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_59, arg144_1);  mul_59 = arg144_1 = None
        view_151 = torch.ops.aten.reshape.default(add_64, [64, 256])
        permute_89 = self._frozen_param256
        addmm_53 = torch.ops.aten.addmm.default(arg146_1, view_151, permute_89);  arg146_1 = view_151 = permute_89 = None
        view_152 = torch.ops.aten.reshape.default(addmm_53, [2, 32, 1024]);  addmm_53 = None
        mul_60 = torch.ops.aten.mul.Tensor(view_152, 0.5)
        mul_61 = torch.ops.aten.mul.Tensor(view_152, 0.7071067811865476);  view_152 = None
        erf_8 = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_65 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_60, add_65);  mul_60 = add_65 = None
        view_153 = torch.ops.aten.reshape.default(mul_62, [64, 1024]);  mul_62 = None
        permute_90 = self._frozen_param257
        addmm_54 = torch.ops.aten.addmm.default(arg148_1, view_153, permute_90);  arg148_1 = view_153 = permute_90 = None
        view_154 = torch.ops.aten.reshape.default(addmm_54, [2, 32, 256]);  addmm_54 = None
        add_66 = torch.ops.aten.add.Tensor(view_154, add_64);  view_154 = add_64 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_66, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_18[0]
        getitem_73 = var_mean_18[1];  var_mean_18 = None
        add_67 = torch.ops.aten.add.Tensor(getitem_72, 1e-12);  getitem_72 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_66, getitem_73);  add_66 = getitem_73 = None
        mul_63 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_64 = torch.ops.aten.mul.Tensor(mul_63, arg149_1);  mul_63 = arg149_1 = None
        add_68 = torch.ops.aten.add.Tensor(mul_64, arg150_1);  mul_64 = arg150_1 = None
        view_155 = torch.ops.aten.reshape.default(add_68, [64, 256])
        cat_default_5 = self._frozen_param294
        cat_default_4 = self._frozen_param295
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_155, cat_default_4);  cat_default_5 = view_155 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [256, 256, 256], 1);  addmm_default_2 = None
        getitem_104 = split_with_sizes_default_2[0]
        getitem_105 = split_with_sizes_default_2[1]
        view_156 = torch.ops.aten.reshape.default(getitem_105, [2, 32, 256]);  getitem_105 = None
        view_157 = torch.ops.aten.reshape.default(view_156, [2, 32, -1, 64]);  view_156 = None
        permute_92 = torch.ops.aten.permute.default(view_157, [0, 2, 1, 3]);  view_157 = None
        getitem_106 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_159 = torch.ops.aten.reshape.default(getitem_106, [2, 32, 256]);  getitem_106 = None
        view_160 = torch.ops.aten.reshape.default(view_159, [2, 32, -1, 64]);  view_159 = None
        permute_94 = torch.ops.aten.permute.default(view_160, [0, 2, 1, 3]);  view_160 = None
        view_162 = torch.ops.aten.reshape.default(getitem_104, [2, 32, 256]);  getitem_104 = None
        view_163 = torch.ops.aten.reshape.default(view_162, [2, 32, -1, 64]);  view_162 = None
        permute_96 = torch.ops.aten.permute.default(view_163, [0, 2, 1, 3]);  view_163 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_92, permute_94, permute_96, expand_3, False, scale = 0.125);  permute_92 = permute_94 = permute_96 = None
        getitem_74 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_97 = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None
        view_165 = torch.ops.aten.reshape.default(permute_97, [2, 32, -1]);  permute_97 = None
        view_166 = torch.ops.aten.reshape.default(view_165, [64, 256]);  view_165 = None
        permute_98 = self._frozen_param261
        addmm_58 = torch.ops.aten.addmm.default(arg158_1, view_166, permute_98);  arg158_1 = view_166 = permute_98 = None
        view_167 = torch.ops.aten.reshape.default(addmm_58, [2, 32, 256]);  addmm_58 = None
        add_69 = torch.ops.aten.add.Tensor(view_167, add_68);  view_167 = add_68 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_69, [2], correction = 0, keepdim = True)
        getitem_78 = var_mean_19[0]
        getitem_79 = var_mean_19[1];  var_mean_19 = None
        add_70 = torch.ops.aten.add.Tensor(getitem_78, 1e-12);  getitem_78 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_69, getitem_79);  add_69 = getitem_79 = None
        mul_65 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_66 = torch.ops.aten.mul.Tensor(mul_65, arg159_1);  mul_65 = arg159_1 = None
        add_71 = torch.ops.aten.add.Tensor(mul_66, arg160_1);  mul_66 = arg160_1 = None
        view_168 = torch.ops.aten.reshape.default(add_71, [64, 256])
        permute_99 = self._frozen_param262
        addmm_59 = torch.ops.aten.addmm.default(arg162_1, view_168, permute_99);  arg162_1 = view_168 = permute_99 = None
        view_169 = torch.ops.aten.reshape.default(addmm_59, [2, 32, 1024]);  addmm_59 = None
        mul_67 = torch.ops.aten.mul.Tensor(view_169, 0.5)
        mul_68 = torch.ops.aten.mul.Tensor(view_169, 0.7071067811865476);  view_169 = None
        erf_9 = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_72 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_69 = torch.ops.aten.mul.Tensor(mul_67, add_72);  mul_67 = add_72 = None
        view_170 = torch.ops.aten.reshape.default(mul_69, [64, 1024]);  mul_69 = None
        permute_100 = self._frozen_param263
        addmm_60 = torch.ops.aten.addmm.default(arg164_1, view_170, permute_100);  arg164_1 = view_170 = permute_100 = None
        view_171 = torch.ops.aten.reshape.default(addmm_60, [2, 32, 256]);  addmm_60 = None
        add_73 = torch.ops.aten.add.Tensor(view_171, add_71);  view_171 = add_71 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_20[0]
        getitem_81 = var_mean_20[1];  var_mean_20 = None
        add_74 = torch.ops.aten.add.Tensor(getitem_80, 1e-12);  getitem_80 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_73, getitem_81);  add_73 = getitem_81 = None
        mul_70 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_70, arg165_1);  mul_70 = arg165_1 = None
        add_75 = torch.ops.aten.add.Tensor(mul_71, arg166_1);  mul_71 = arg166_1 = None
        view_172 = torch.ops.aten.reshape.default(add_75, [64, 256])
        cat_default_3 = self._frozen_param296
        cat_default_2 = self._frozen_param297
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_172, cat_default_2);  cat_default_3 = view_172 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [256, 256, 256], 1);  addmm_default_1 = None
        getitem_101 = split_with_sizes_default_1[0]
        getitem_102 = split_with_sizes_default_1[1]
        view_173 = torch.ops.aten.reshape.default(getitem_102, [2, 32, 256]);  getitem_102 = None
        view_174 = torch.ops.aten.reshape.default(view_173, [2, 32, -1, 64]);  view_173 = None
        permute_102 = torch.ops.aten.permute.default(view_174, [0, 2, 1, 3]);  view_174 = None
        getitem_103 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_176 = torch.ops.aten.reshape.default(getitem_103, [2, 32, 256]);  getitem_103 = None
        view_177 = torch.ops.aten.reshape.default(view_176, [2, 32, -1, 64]);  view_176 = None
        permute_104 = torch.ops.aten.permute.default(view_177, [0, 2, 1, 3]);  view_177 = None
        view_179 = torch.ops.aten.reshape.default(getitem_101, [2, 32, 256]);  getitem_101 = None
        view_180 = torch.ops.aten.reshape.default(view_179, [2, 32, -1, 64]);  view_179 = None
        permute_106 = torch.ops.aten.permute.default(view_180, [0, 2, 1, 3]);  view_180 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_102, permute_104, permute_106, expand_3, False, scale = 0.125);  permute_102 = permute_104 = permute_106 = None
        getitem_82 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_107 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_182 = torch.ops.aten.reshape.default(permute_107, [2, 32, -1]);  permute_107 = None
        view_183 = torch.ops.aten.reshape.default(view_182, [64, 256]);  view_182 = None
        permute_108 = self._frozen_param267
        addmm_64 = torch.ops.aten.addmm.default(arg174_1, view_183, permute_108);  arg174_1 = view_183 = permute_108 = None
        view_184 = torch.ops.aten.reshape.default(addmm_64, [2, 32, 256]);  addmm_64 = None
        add_76 = torch.ops.aten.add.Tensor(view_184, add_75);  view_184 = add_75 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_76, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_21[0]
        getitem_87 = var_mean_21[1];  var_mean_21 = None
        add_77 = torch.ops.aten.add.Tensor(getitem_86, 1e-12);  getitem_86 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_76, getitem_87);  add_76 = getitem_87 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg175_1);  mul_72 = arg175_1 = None
        add_78 = torch.ops.aten.add.Tensor(mul_73, arg176_1);  mul_73 = arg176_1 = None
        view_185 = torch.ops.aten.reshape.default(add_78, [64, 256])
        permute_109 = self._frozen_param268
        addmm_65 = torch.ops.aten.addmm.default(arg178_1, view_185, permute_109);  arg178_1 = view_185 = permute_109 = None
        view_186 = torch.ops.aten.reshape.default(addmm_65, [2, 32, 1024]);  addmm_65 = None
        mul_74 = torch.ops.aten.mul.Tensor(view_186, 0.5)
        mul_75 = torch.ops.aten.mul.Tensor(view_186, 0.7071067811865476);  view_186 = None
        erf_10 = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_79 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_74, add_79);  mul_74 = add_79 = None
        view_187 = torch.ops.aten.reshape.default(mul_76, [64, 1024]);  mul_76 = None
        permute_110 = self._frozen_param269
        addmm_66 = torch.ops.aten.addmm.default(arg180_1, view_187, permute_110);  arg180_1 = view_187 = permute_110 = None
        view_188 = torch.ops.aten.reshape.default(addmm_66, [2, 32, 256]);  addmm_66 = None
        add_80 = torch.ops.aten.add.Tensor(view_188, add_78);  view_188 = add_78 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_80, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_22[0]
        getitem_89 = var_mean_22[1];  var_mean_22 = None
        add_81 = torch.ops.aten.add.Tensor(getitem_88, 1e-12);  getitem_88 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_80, getitem_89);  add_80 = getitem_89 = None
        mul_77 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_78 = torch.ops.aten.mul.Tensor(mul_77, arg181_1);  mul_77 = arg181_1 = None
        add_82 = torch.ops.aten.add.Tensor(mul_78, arg182_1);  mul_78 = arg182_1 = None
        view_189 = torch.ops.aten.reshape.default(add_82, [64, 256])
        cat_default_1 = self._frozen_param298
        cat_default = self._frozen_param299
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_189, cat_default);  cat_default_1 = view_189 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [256, 256, 256], 1);  addmm_default = None
        getitem_98 = split_with_sizes_default[0]
        getitem_99 = split_with_sizes_default[1]
        view_190 = torch.ops.aten.reshape.default(getitem_99, [2, 32, 256]);  getitem_99 = None
        view_191 = torch.ops.aten.reshape.default(view_190, [2, 32, -1, 64]);  view_190 = None
        permute_112 = torch.ops.aten.permute.default(view_191, [0, 2, 1, 3]);  view_191 = None
        getitem_100 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_193 = torch.ops.aten.reshape.default(getitem_100, [2, 32, 256]);  getitem_100 = None
        view_194 = torch.ops.aten.reshape.default(view_193, [2, 32, -1, 64]);  view_193 = None
        permute_114 = torch.ops.aten.permute.default(view_194, [0, 2, 1, 3]);  view_194 = None
        view_196 = torch.ops.aten.reshape.default(getitem_98, [2, 32, 256]);  getitem_98 = None
        view_197 = torch.ops.aten.reshape.default(view_196, [2, 32, -1, 64]);  view_196 = None
        permute_116 = torch.ops.aten.permute.default(view_197, [0, 2, 1, 3]);  view_197 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_112, permute_114, permute_116, expand_3, False, scale = 0.125);  permute_112 = permute_114 = permute_116 = expand_3 = None
        getitem_90 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_117 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_199 = torch.ops.aten.reshape.default(permute_117, [2, 32, -1]);  permute_117 = None
        view_200 = torch.ops.aten.reshape.default(view_199, [64, 256]);  view_199 = None
        permute_118 = self._frozen_param273
        addmm_70 = torch.ops.aten.addmm.default(arg190_1, view_200, permute_118);  arg190_1 = view_200 = permute_118 = None
        view_201 = torch.ops.aten.reshape.default(addmm_70, [2, 32, 256]);  addmm_70 = None
        add_83 = torch.ops.aten.add.Tensor(view_201, add_82);  view_201 = add_82 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_23[0]
        getitem_95 = var_mean_23[1];  var_mean_23 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_94, 1e-12);  getitem_94 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_83, getitem_95);  add_83 = getitem_95 = None
        mul_79 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_80 = torch.ops.aten.mul.Tensor(mul_79, arg191_1);  mul_79 = arg191_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_80, arg192_1);  mul_80 = arg192_1 = None
        view_202 = torch.ops.aten.reshape.default(add_85, [64, 256])
        permute_119 = self._frozen_param274
        addmm_71 = torch.ops.aten.addmm.default(arg194_1, view_202, permute_119);  arg194_1 = view_202 = permute_119 = None
        view_203 = torch.ops.aten.reshape.default(addmm_71, [2, 32, 1024]);  addmm_71 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_203, 0.5)
        mul_82 = torch.ops.aten.mul.Tensor(view_203, 0.7071067811865476);  view_203 = None
        erf_11 = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_86 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_83 = torch.ops.aten.mul.Tensor(mul_81, add_86);  mul_81 = add_86 = None
        view_204 = torch.ops.aten.reshape.default(mul_83, [64, 1024]);  mul_83 = None
        permute_120 = self._frozen_param275
        addmm_72 = torch.ops.aten.addmm.default(arg196_1, view_204, permute_120);  arg196_1 = view_204 = permute_120 = None
        view_205 = torch.ops.aten.reshape.default(addmm_72, [2, 32, 256]);  addmm_72 = None
        add_87 = torch.ops.aten.add.Tensor(view_205, add_85);  view_205 = add_85 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean_24[0]
        getitem_97 = var_mean_24[1];  var_mean_24 = None
        add_88 = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_87, getitem_97);  add_87 = getitem_97 = None
        mul_84 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, arg197_1);  mul_84 = arg197_1 = None
        add_89 = torch.ops.aten.add.Tensor(mul_85, arg198_1);  mul_85 = arg198_1 = None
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
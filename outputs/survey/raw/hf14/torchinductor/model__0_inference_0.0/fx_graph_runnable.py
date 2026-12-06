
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf14'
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
        self.register_buffer('_tensor_constant2', tensor(64.))
        self.register_buffer('_tensor_constant3', tensor(64.))
        self.register_buffer('_tensor_constant4', tensor(64.))
        self.register_buffer('_tensor_constant5', tensor(64.))
        self.register_buffer('_tensor_constant6', tensor(64.))
        self.register_buffer('_tensor_constant7', tensor(64.))
        self.register_buffer('_tensor_constant8', tensor(64.))
        self.register_buffer('_tensor_constant9', tensor(64.))
        self.register_buffer('_tensor_constant10', tensor(64.))
        self.register_buffer('_tensor_constant11', tensor(64.))
        self.register_buffer('_tensor_constant12', tensor(64.))
        self.register_buffer('_tensor_constant13', tensor(64.))
        self.register_buffer('_tensor_constant14', tensor(64.))
        self.register_buffer('_tensor_constant15', tensor(64.))
        self.register_buffer('_tensor_constant16', tensor(64.))
        self.register_buffer('_tensor_constant17', tensor(64.))
        self.register_buffer('_tensor_constant18', tensor(64.))
        self.register_buffer('_tensor_constant19', tensor(64.))
        self.register_buffer('_tensor_constant20', tensor(64.))
        self.register_buffer('_tensor_constant21', tensor(64.))
        self.register_buffer('_tensor_constant22', tensor(64.))
        self.register_buffer('_tensor_constant23', tensor(64.))
        self.register_buffer('_tensor_constant24', tensor(64.))
        self.register_buffer('_tensor_constant25', tensor(64.))
        self.register_buffer('_tensor_constant26', tensor(64.))
        self.register_buffer('_tensor_constant27', tensor(64.))
        self.register_buffer('_tensor_constant28', tensor(64.))
        self.register_buffer('_tensor_constant29', tensor(64.))
        self.register_buffer('_tensor_constant30', tensor(64.))
        self.register_buffer('_tensor_constant31', tensor(64.))
        self.register_buffer('_tensor_constant32', tensor(64.))
        self.register_buffer('_tensor_constant33', tensor(64.))
        self.register_buffer('_tensor_constant34', tensor(64.))
        self.register_buffer('_tensor_constant35', tensor(64.))
        self.register_buffer('_tensor_constant36', tensor(64.))
        self.register_buffer('_tensor_constant37', tensor(64.))
        self.register_buffer('_frozen_param205', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param207', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param208', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param209', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param210', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param216', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param218', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param219', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param220', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param221', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param227', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param229', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param230', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param231', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param232', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param238', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param240', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param241', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param242', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param243', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param249', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param251', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param252', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param253', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param254', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param260', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param262', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param263', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param264', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param265', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param271', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param273', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param274', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param275', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param276', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param282', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param284', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param285', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param286', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param287', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param293', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param295', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param296', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param297', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param298', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param304', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param306', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param307', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param308', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param309', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param315', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param317', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param318', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param319', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param320', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param326', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param328', torch.randn([12, 64, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param329', torch.randn([384, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param330', torch.randn([384, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param331', torch.randn([1536, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param332', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param333', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param334', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param335', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param336', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param337', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param338', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param339', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param340', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param341', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param342', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param343', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param344', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param345', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param346', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param347', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param348', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param349', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param350', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param351', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param352', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param353', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param354', torch.randn([1152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param355', torch.randn([384, 1152], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([128100, 384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param2 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([512, 384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param5 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param17 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param20 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param21 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param33 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param37 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param49 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param53 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param63 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param65 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param77 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param79 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param81 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param83 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param84 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param85 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param93 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param94 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param95 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param97 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param99 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param100 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param101 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param109 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param110 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param111 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param113 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param115 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param116 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param117 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param125 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param126 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param129 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param131 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param133 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param141 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param143 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param145 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param147 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param148 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param149 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param157 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param158 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param159 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param161 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param163 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param164 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param165 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param173 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param175 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param177 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param179 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param180 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param181 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param189 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param191 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param193 = torch.nn.Parameter(torch.randn([1536], dtype=torch.float32, device="cuda:0"))
        self._frozen_param195 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param196 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))
        self._frozen_param197 = torch.nn.Parameter(torch.randn([384], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg198_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg2_1 = self._frozen_param2
        arg13_1 = self._frozen_param13
        arg14_1 = self._frozen_param14
        arg15_1 = self._frozen_param15
        arg17_1 = self._frozen_param17
        arg19_1 = self._frozen_param19
        arg20_1 = self._frozen_param20
        arg21_1 = self._frozen_param21
        arg29_1 = self._frozen_param29
        arg30_1 = self._frozen_param30
        arg31_1 = self._frozen_param31
        arg33_1 = self._frozen_param33
        arg35_1 = self._frozen_param35
        arg36_1 = self._frozen_param36
        arg37_1 = self._frozen_param37
        arg45_1 = self._frozen_param45
        arg46_1 = self._frozen_param46
        arg47_1 = self._frozen_param47
        arg49_1 = self._frozen_param49
        arg51_1 = self._frozen_param51
        arg52_1 = self._frozen_param52
        arg53_1 = self._frozen_param53
        arg61_1 = self._frozen_param61
        arg62_1 = self._frozen_param62
        arg63_1 = self._frozen_param63
        arg65_1 = self._frozen_param65
        arg67_1 = self._frozen_param67
        arg68_1 = self._frozen_param68
        arg69_1 = self._frozen_param69
        arg77_1 = self._frozen_param77
        arg78_1 = self._frozen_param78
        arg79_1 = self._frozen_param79
        arg81_1 = self._frozen_param81
        arg83_1 = self._frozen_param83
        arg84_1 = self._frozen_param84
        arg85_1 = self._frozen_param85
        arg93_1 = self._frozen_param93
        arg94_1 = self._frozen_param94
        arg95_1 = self._frozen_param95
        arg97_1 = self._frozen_param97
        arg99_1 = self._frozen_param99
        arg100_1 = self._frozen_param100
        arg101_1 = self._frozen_param101
        arg109_1 = self._frozen_param109
        arg110_1 = self._frozen_param110
        arg111_1 = self._frozen_param111
        arg113_1 = self._frozen_param113
        arg115_1 = self._frozen_param115
        arg116_1 = self._frozen_param116
        arg117_1 = self._frozen_param117
        arg125_1 = self._frozen_param125
        arg126_1 = self._frozen_param126
        arg127_1 = self._frozen_param127
        arg129_1 = self._frozen_param129
        arg131_1 = self._frozen_param131
        arg132_1 = self._frozen_param132
        arg133_1 = self._frozen_param133
        arg141_1 = self._frozen_param141
        arg142_1 = self._frozen_param142
        arg143_1 = self._frozen_param143
        arg145_1 = self._frozen_param145
        arg147_1 = self._frozen_param147
        arg148_1 = self._frozen_param148
        arg149_1 = self._frozen_param149
        arg157_1 = self._frozen_param157
        arg158_1 = self._frozen_param158
        arg159_1 = self._frozen_param159
        arg161_1 = self._frozen_param161
        arg163_1 = self._frozen_param163
        arg164_1 = self._frozen_param164
        arg165_1 = self._frozen_param165
        arg173_1 = self._frozen_param173
        arg174_1 = self._frozen_param174
        arg175_1 = self._frozen_param175
        arg177_1 = self._frozen_param177
        arg179_1 = self._frozen_param179
        arg180_1 = self._frozen_param180
        arg181_1 = self._frozen_param181
        arg189_1 = self._frozen_param189
        arg190_1 = self._frozen_param190
        arg191_1 = self._frozen_param191
        arg193_1 = self._frozen_param193
        arg195_1 = self._frozen_param195
        arg196_1 = self._frozen_param196
        arg197_1 = self._frozen_param197
        embedding = torch.ops.aten.embedding.default(arg0_1, arg198_1, 0);  arg0_1 = arg198_1 = None
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add = torch.ops.aten.add.Tensor(getitem, 1e-07);  getitem = None
        rsqrt = torch.ops.aten.rsqrt.default(add);  add = None
        sub = torch.ops.aten.sub.Tensor(embedding, getitem_1);  embedding = getitem_1 = None
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1 = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, arg2_1);  mul_1 = arg2_1 = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(iota, 1)
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        sub_1 = torch.ops.aten.sub.Tensor(unsqueeze_4, unsqueeze_5);  unsqueeze_4 = unsqueeze_5 = None
        sign = torch.ops.aten.sign.default(sub_1)
        lt = torch.ops.aten.lt.Scalar(sub_1, 128)
        gt = torch.ops.aten.gt.Scalar(sub_1, -128)
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(lt, gt);  lt = gt = None
        full_default_1 = torch.ops.aten.full.default([], 127, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        abs_1 = torch.ops.aten.abs.default(sub_1)
        where = torch.ops.aten.where.self(bitwise_and, full_default_1, abs_1);  bitwise_and = full_default_1 = abs_1 = None
        div = torch.ops.aten.div.Tensor(where, 128)
        log = torch.ops.aten.log.default(div);  div = None
        full_default_2 = torch.ops.aten.full.default([], 1.3843393325805664, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        div_1 = torch.ops.aten.div.Tensor(log, full_default_2);  log = full_default_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(div_1, 127);  div_1 = None
        ceil = torch.ops.aten.ceil.default(mul_4);  mul_4 = None
        add_2 = torch.ops.aten.add.Tensor(ceil, 128);  ceil = None
        le = torch.ops.aten.le.Scalar(where, 128);  where = None
        convert_element_type_2 = torch.ops.prims.convert_element_type.default(sub_1, torch.float32);  sub_1 = None
        mul_5 = torch.ops.aten.mul.Tensor(add_2, sign);  add_2 = sign = None
        where_1 = torch.ops.aten.where.self(le, convert_element_type_2, mul_5);  le = convert_element_type_2 = mul_5 = None
        convert_element_type_3 = torch.ops.prims.convert_element_type.default(where_1, torch.int64);  where_1 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(convert_element_type_3, 0);  convert_element_type_3 = None
        view = torch.ops.aten.reshape.default(add_1, [64, 384])
        cat_default_23 = self._frozen_param332
        cat_default_22 = self._frozen_param333
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view, cat_default_22);  cat_default_23 = view = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [384, 384, 384], 1);  addmm_default_11 = None
        getitem_85 = split_with_sizes_default_11[0]
        getitem_86 = split_with_sizes_default_11[1]
        view_1 = torch.ops.aten.reshape.default(getitem_86, [2, 32, 384]);  getitem_86 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, 6, -1]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        clone = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_3 = torch.ops.aten.reshape.default(clone, [-1, 32, 64]);  clone = None
        getitem_87 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_5 = torch.ops.aten.reshape.default(getitem_87, [2, 32, 384]);  getitem_87 = None
        view_6 = torch.ops.aten.reshape.default(view_5, [2, 32, 6, -1]);  view_5 = None
        permute_3 = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None
        clone_1 = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_7 = torch.ops.aten.reshape.default(clone_1, [-1, 32, 64]);  clone_1 = None
        view_9 = torch.ops.aten.reshape.default(getitem_85, [2, 32, 384]);  getitem_85 = None
        view_10 = torch.ops.aten.reshape.default(view_9, [2, 32, 6, -1]);  view_9 = None
        permute_5 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        clone_2 = torch.ops.aten.clone.default(permute_5, memory_format = torch.contiguous_format);  permute_5 = None
        view_11 = torch.ops.aten.reshape.default(clone_2, [-1, 32, 64]);  clone_2 = None
        full_default_3 = torch.ops.aten.full.default([], 13.856406211853027, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        permute_6 = torch.ops.aten.permute.default(view_7, [0, 2, 1])
        div_2 = torch.ops.aten.div.Tensor(permute_6, full_default_3);  permute_6 = None
        bmm = torch.ops.aten.bmm.default(view_3, div_2);  div_2 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None
        permute_11 = self._frozen_param205
        bmm_1 = torch.ops.aten.bmm.default(view_3, permute_11);  view_3 = permute_11 = None
        add_5 = torch.ops.aten.add.Tensor(unsqueeze_7, 256)
        clamp_min = torch.ops.aten.clamp_min.default(add_5, 0);  add_5 = None
        clamp_max = torch.ops.aten.clamp_max.default(clamp_min, 511);  clamp_min = None
        squeeze_1 = torch.ops.aten.squeeze.dim(clamp_max, 0);  clamp_max = None
        expand = torch.ops.aten.expand.default(squeeze_1, [12, 32, 32]);  squeeze_1 = None
        gather = torch.ops.aten.gather.default(bmm_1, -1, expand);  bmm_1 = None
        div_3 = torch.ops.aten.div.Tensor(gather, full_default_3);  gather = None
        neg = torch.ops.aten.neg.default(unsqueeze_7);  unsqueeze_7 = None
        add_7 = torch.ops.aten.add.Tensor(neg, 256);  neg = None
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_7, 0);  add_7 = None
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_1, 511);  clamp_min_1 = None
        permute_12 = self._frozen_param207
        bmm_2 = torch.ops.aten.bmm.default(view_7, permute_12);  view_7 = permute_12 = None
        squeeze_2 = torch.ops.aten.squeeze.dim(clamp_max_1, 0);  clamp_max_1 = None
        expand_1 = torch.ops.aten.expand.default(squeeze_2, [12, 32, 32]);  squeeze_2 = None
        gather_1 = torch.ops.aten.gather.default(bmm_2, -1, expand_1);  bmm_2 = None
        permute_13 = torch.ops.aten.permute.default(gather_1, [0, 2, 1]);  gather_1 = None
        div_4 = torch.ops.aten.div.Tensor(permute_13, full_default_3);  permute_13 = None
        add_8 = torch.ops.aten.add.Tensor(div_3, div_4);  div_3 = div_4 = None
        add_9 = torch.ops.aten.add.Tensor(bmm, add_8);  bmm = add_8 = None
        view_20 = torch.ops.aten.reshape.default(add_9, [-1, 6, 32, 32]);  add_9 = None
        full_default_6 = torch.ops.aten.full.default([2, 1, 32, 32], False, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_7 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2 = torch.ops.aten.where.self(full_default_6, full_default_7, view_20);  view_20 = None
        amax = torch.ops.aten.amax.default(where_2, [-1], True)
        sub_3 = torch.ops.aten.sub.Tensor(where_2, amax);  where_2 = amax = None
        exp = torch.ops.aten.exp.default(sub_3);  sub_3 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div_5 = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        view_21 = torch.ops.aten.reshape.default(div_5, [-1, 32, 32]);  div_5 = None
        bmm_3 = torch.ops.aten.bmm.default(view_21, view_11);  view_21 = view_11 = None
        view_22 = torch.ops.aten.reshape.default(bmm_3, [-1, 6, 32, 64]);  bmm_3 = None
        permute_14 = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None
        clone_5 = torch.ops.aten.clone.default(permute_14, memory_format = torch.contiguous_format);  permute_14 = None
        view_23 = torch.ops.aten.reshape.default(clone_5, [2, 32, -1]);  clone_5 = None
        view_24 = torch.ops.aten.reshape.default(view_23, [64, 384]);  view_23 = None
        permute_15 = self._frozen_param208
        addmm_5 = torch.ops.aten.addmm.default(arg13_1, view_24, permute_15);  arg13_1 = view_24 = permute_15 = None
        view_25 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 384]);  addmm_5 = None
        add_10 = torch.ops.aten.add.Tensor(view_25, add_1);  view_25 = add_1 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_11 = torch.ops.aten.add.Tensor(getitem_4, 1e-07);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_10, getitem_5);  add_10 = getitem_5 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, arg14_1);  mul_11 = arg14_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_12, arg15_1);  mul_12 = arg15_1 = None
        view_26 = torch.ops.aten.reshape.default(add_12, [64, 384])
        permute_16 = self._frozen_param209
        addmm_6 = torch.ops.aten.addmm.default(arg17_1, view_26, permute_16);  arg17_1 = view_26 = permute_16 = None
        view_27 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 1536]);  addmm_6 = None
        mul_13 = torch.ops.aten.mul.Tensor(view_27, 0.5)
        mul_14 = torch.ops.aten.mul.Tensor(view_27, 0.7071067811865476);  view_27 = None
        erf = torch.ops.aten.erf.default(mul_14);  mul_14 = None
        add_13 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_13, add_13);  mul_13 = add_13 = None
        view_28 = torch.ops.aten.reshape.default(mul_15, [64, 1536]);  mul_15 = None
        permute_17 = self._frozen_param210
        addmm_7 = torch.ops.aten.addmm.default(arg19_1, view_28, permute_17);  arg19_1 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.reshape.default(addmm_7, [2, 32, 384]);  addmm_7 = None
        add_14 = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_14, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_15 = torch.ops.aten.add.Tensor(getitem_6, 1e-07);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_14, getitem_7);  add_14 = getitem_7 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg20_1);  mul_16 = arg20_1 = None
        add_16 = torch.ops.aten.add.Tensor(mul_17, arg21_1);  mul_17 = arg21_1 = None
        view_30 = torch.ops.aten.reshape.default(add_16, [64, 384])
        cat_default_21 = self._frozen_param334
        cat_default_20 = self._frozen_param335
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_30, cat_default_20);  cat_default_21 = view_30 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [384, 384, 384], 1);  addmm_default_10 = None
        getitem_82 = split_with_sizes_default_10[0]
        getitem_83 = split_with_sizes_default_10[1]
        view_31 = torch.ops.aten.reshape.default(getitem_83, [2, 32, 384]);  getitem_83 = None
        view_32 = torch.ops.aten.reshape.default(view_31, [2, 32, 6, -1]);  view_31 = None
        permute_19 = torch.ops.aten.permute.default(view_32, [0, 2, 1, 3]);  view_32 = None
        clone_6 = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None
        view_33 = torch.ops.aten.reshape.default(clone_6, [-1, 32, 64]);  clone_6 = None
        getitem_84 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_35 = torch.ops.aten.reshape.default(getitem_84, [2, 32, 384]);  getitem_84 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, 6, -1]);  view_35 = None
        permute_21 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        clone_7 = torch.ops.aten.clone.default(permute_21, memory_format = torch.contiguous_format);  permute_21 = None
        view_37 = torch.ops.aten.reshape.default(clone_7, [-1, 32, 64]);  clone_7 = None
        view_39 = torch.ops.aten.reshape.default(getitem_82, [2, 32, 384]);  getitem_82 = None
        view_40 = torch.ops.aten.reshape.default(view_39, [2, 32, 6, -1]);  view_39 = None
        permute_23 = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None
        clone_8 = torch.ops.aten.clone.default(permute_23, memory_format = torch.contiguous_format);  permute_23 = None
        view_41 = torch.ops.aten.reshape.default(clone_8, [-1, 32, 64]);  clone_8 = None
        permute_24 = torch.ops.aten.permute.default(view_37, [0, 2, 1])
        div_6 = torch.ops.aten.div.Tensor(permute_24, full_default_3);  permute_24 = None
        bmm_4 = torch.ops.aten.bmm.default(view_33, div_6);  div_6 = None
        permute_29 = self._frozen_param216
        bmm_5 = torch.ops.aten.bmm.default(view_33, permute_29);  view_33 = permute_29 = None
        gather_2 = torch.ops.aten.gather.default(bmm_5, -1, expand);  bmm_5 = None
        div_7 = torch.ops.aten.div.Tensor(gather_2, full_default_3);  gather_2 = None
        permute_30 = self._frozen_param218
        bmm_6 = torch.ops.aten.bmm.default(view_37, permute_30);  view_37 = permute_30 = None
        gather_3 = torch.ops.aten.gather.default(bmm_6, -1, expand_1);  bmm_6 = None
        permute_31 = torch.ops.aten.permute.default(gather_3, [0, 2, 1]);  gather_3 = None
        div_8 = torch.ops.aten.div.Tensor(permute_31, full_default_3);  permute_31 = None
        add_20 = torch.ops.aten.add.Tensor(div_7, div_8);  div_7 = div_8 = None
        add_21 = torch.ops.aten.add.Tensor(bmm_4, add_20);  bmm_4 = add_20 = None
        view_50 = torch.ops.aten.reshape.default(add_21, [-1, 6, 32, 32]);  add_21 = None
        where_3 = torch.ops.aten.where.self(full_default_6, full_default_7, view_50);  view_50 = None
        amax_1 = torch.ops.aten.amax.default(where_3, [-1], True)
        sub_6 = torch.ops.aten.sub.Tensor(where_3, amax_1);  where_3 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_6);  sub_6 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_9 = torch.ops.aten.div.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
        view_51 = torch.ops.aten.reshape.default(div_9, [-1, 32, 32]);  div_9 = None
        bmm_7 = torch.ops.aten.bmm.default(view_51, view_41);  view_51 = view_41 = None
        view_52 = torch.ops.aten.reshape.default(bmm_7, [-1, 6, 32, 64]);  bmm_7 = None
        permute_32 = torch.ops.aten.permute.default(view_52, [0, 2, 1, 3]);  view_52 = None
        clone_11 = torch.ops.aten.clone.default(permute_32, memory_format = torch.contiguous_format);  permute_32 = None
        view_53 = torch.ops.aten.reshape.default(clone_11, [2, 32, -1]);  clone_11 = None
        view_54 = torch.ops.aten.reshape.default(view_53, [64, 384]);  view_53 = None
        permute_33 = self._frozen_param219
        addmm_13 = torch.ops.aten.addmm.default(arg29_1, view_54, permute_33);  arg29_1 = view_54 = permute_33 = None
        view_55 = torch.ops.aten.reshape.default(addmm_13, [2, 32, 384]);  addmm_13 = None
        add_22 = torch.ops.aten.add.Tensor(view_55, add_16);  view_55 = add_16 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_8, 1e-07);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_22, getitem_9);  add_22 = getitem_9 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_4);  sub_7 = rsqrt_4 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg30_1);  mul_21 = arg30_1 = None
        add_24 = torch.ops.aten.add.Tensor(mul_22, arg31_1);  mul_22 = arg31_1 = None
        view_56 = torch.ops.aten.reshape.default(add_24, [64, 384])
        permute_34 = self._frozen_param220
        addmm_14 = torch.ops.aten.addmm.default(arg33_1, view_56, permute_34);  arg33_1 = view_56 = permute_34 = None
        view_57 = torch.ops.aten.reshape.default(addmm_14, [2, 32, 1536]);  addmm_14 = None
        mul_23 = torch.ops.aten.mul.Tensor(view_57, 0.5)
        mul_24 = torch.ops.aten.mul.Tensor(view_57, 0.7071067811865476);  view_57 = None
        erf_1 = torch.ops.aten.erf.default(mul_24);  mul_24 = None
        add_25 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_23, add_25);  mul_23 = add_25 = None
        view_58 = torch.ops.aten.reshape.default(mul_25, [64, 1536]);  mul_25 = None
        permute_35 = self._frozen_param221
        addmm_15 = torch.ops.aten.addmm.default(arg35_1, view_58, permute_35);  arg35_1 = view_58 = permute_35 = None
        view_59 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 384]);  addmm_15 = None
        add_26 = torch.ops.aten.add.Tensor(view_59, add_24);  view_59 = add_24 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_26, [2], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_27 = torch.ops.aten.add.Tensor(getitem_10, 1e-07);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_26, getitem_11);  add_26 = getitem_11 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg36_1);  mul_26 = arg36_1 = None
        add_28 = torch.ops.aten.add.Tensor(mul_27, arg37_1);  mul_27 = arg37_1 = None
        view_60 = torch.ops.aten.reshape.default(add_28, [64, 384])
        cat_default_19 = self._frozen_param336
        cat_default_18 = self._frozen_param337
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_60, cat_default_18);  cat_default_19 = view_60 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [384, 384, 384], 1);  addmm_default_9 = None
        getitem_79 = split_with_sizes_default_9[0]
        getitem_80 = split_with_sizes_default_9[1]
        view_61 = torch.ops.aten.reshape.default(getitem_80, [2, 32, 384]);  getitem_80 = None
        view_62 = torch.ops.aten.reshape.default(view_61, [2, 32, 6, -1]);  view_61 = None
        permute_37 = torch.ops.aten.permute.default(view_62, [0, 2, 1, 3]);  view_62 = None
        clone_12 = torch.ops.aten.clone.default(permute_37, memory_format = torch.contiguous_format);  permute_37 = None
        view_63 = torch.ops.aten.reshape.default(clone_12, [-1, 32, 64]);  clone_12 = None
        getitem_81 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_65 = torch.ops.aten.reshape.default(getitem_81, [2, 32, 384]);  getitem_81 = None
        view_66 = torch.ops.aten.reshape.default(view_65, [2, 32, 6, -1]);  view_65 = None
        permute_39 = torch.ops.aten.permute.default(view_66, [0, 2, 1, 3]);  view_66 = None
        clone_13 = torch.ops.aten.clone.default(permute_39, memory_format = torch.contiguous_format);  permute_39 = None
        view_67 = torch.ops.aten.reshape.default(clone_13, [-1, 32, 64]);  clone_13 = None
        view_69 = torch.ops.aten.reshape.default(getitem_79, [2, 32, 384]);  getitem_79 = None
        view_70 = torch.ops.aten.reshape.default(view_69, [2, 32, 6, -1]);  view_69 = None
        permute_41 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        clone_14 = torch.ops.aten.clone.default(permute_41, memory_format = torch.contiguous_format);  permute_41 = None
        view_71 = torch.ops.aten.reshape.default(clone_14, [-1, 32, 64]);  clone_14 = None
        permute_42 = torch.ops.aten.permute.default(view_67, [0, 2, 1])
        div_10 = torch.ops.aten.div.Tensor(permute_42, full_default_3);  permute_42 = None
        bmm_8 = torch.ops.aten.bmm.default(view_63, div_10);  div_10 = None
        permute_47 = self._frozen_param227
        bmm_9 = torch.ops.aten.bmm.default(view_63, permute_47);  view_63 = permute_47 = None
        gather_4 = torch.ops.aten.gather.default(bmm_9, -1, expand);  bmm_9 = None
        div_11 = torch.ops.aten.div.Tensor(gather_4, full_default_3);  gather_4 = None
        permute_48 = self._frozen_param229
        bmm_10 = torch.ops.aten.bmm.default(view_67, permute_48);  view_67 = permute_48 = None
        gather_5 = torch.ops.aten.gather.default(bmm_10, -1, expand_1);  bmm_10 = None
        permute_49 = torch.ops.aten.permute.default(gather_5, [0, 2, 1]);  gather_5 = None
        div_12 = torch.ops.aten.div.Tensor(permute_49, full_default_3);  permute_49 = None
        add_32 = torch.ops.aten.add.Tensor(div_11, div_12);  div_11 = div_12 = None
        add_33 = torch.ops.aten.add.Tensor(bmm_8, add_32);  bmm_8 = add_32 = None
        view_80 = torch.ops.aten.reshape.default(add_33, [-1, 6, 32, 32]);  add_33 = None
        where_4 = torch.ops.aten.where.self(full_default_6, full_default_7, view_80);  view_80 = None
        amax_2 = torch.ops.aten.amax.default(where_4, [-1], True)
        sub_9 = torch.ops.aten.sub.Tensor(where_4, amax_2);  where_4 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_9);  sub_9 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_2, [-1], True)
        div_13 = torch.ops.aten.div.Tensor(exp_2, sum_3);  exp_2 = sum_3 = None
        view_81 = torch.ops.aten.reshape.default(div_13, [-1, 32, 32]);  div_13 = None
        bmm_11 = torch.ops.aten.bmm.default(view_81, view_71);  view_81 = view_71 = None
        view_82 = torch.ops.aten.reshape.default(bmm_11, [-1, 6, 32, 64]);  bmm_11 = None
        permute_50 = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None
        clone_17 = torch.ops.aten.clone.default(permute_50, memory_format = torch.contiguous_format);  permute_50 = None
        view_83 = torch.ops.aten.reshape.default(clone_17, [2, 32, -1]);  clone_17 = None
        view_84 = torch.ops.aten.reshape.default(view_83, [64, 384]);  view_83 = None
        permute_51 = self._frozen_param230
        addmm_21 = torch.ops.aten.addmm.default(arg45_1, view_84, permute_51);  arg45_1 = view_84 = permute_51 = None
        view_85 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 384]);  addmm_21 = None
        add_34 = torch.ops.aten.add.Tensor(view_85, add_28);  view_85 = add_28 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_35 = torch.ops.aten.add.Tensor(getitem_12, 1e-07);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_34, getitem_13);  add_34 = getitem_13 = None
        mul_31 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_6);  sub_10 = rsqrt_6 = None
        mul_32 = torch.ops.aten.mul.Tensor(mul_31, arg46_1);  mul_31 = arg46_1 = None
        add_36 = torch.ops.aten.add.Tensor(mul_32, arg47_1);  mul_32 = arg47_1 = None
        view_86 = torch.ops.aten.reshape.default(add_36, [64, 384])
        permute_52 = self._frozen_param231
        addmm_22 = torch.ops.aten.addmm.default(arg49_1, view_86, permute_52);  arg49_1 = view_86 = permute_52 = None
        view_87 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 1536]);  addmm_22 = None
        mul_33 = torch.ops.aten.mul.Tensor(view_87, 0.5)
        mul_34 = torch.ops.aten.mul.Tensor(view_87, 0.7071067811865476);  view_87 = None
        erf_2 = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_37 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_33, add_37);  mul_33 = add_37 = None
        view_88 = torch.ops.aten.reshape.default(mul_35, [64, 1536]);  mul_35 = None
        permute_53 = self._frozen_param232
        addmm_23 = torch.ops.aten.addmm.default(arg51_1, view_88, permute_53);  arg51_1 = view_88 = permute_53 = None
        view_89 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 384]);  addmm_23 = None
        add_38 = torch.ops.aten.add.Tensor(view_89, add_36);  view_89 = add_36 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_14, 1e-07);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_38, getitem_15);  add_38 = getitem_15 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_7);  sub_11 = rsqrt_7 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg52_1);  mul_36 = arg52_1 = None
        add_40 = torch.ops.aten.add.Tensor(mul_37, arg53_1);  mul_37 = arg53_1 = None
        view_90 = torch.ops.aten.reshape.default(add_40, [64, 384])
        cat_default_17 = self._frozen_param338
        cat_default_16 = self._frozen_param339
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_90, cat_default_16);  cat_default_17 = view_90 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [384, 384, 384], 1);  addmm_default_8 = None
        getitem_76 = split_with_sizes_default_8[0]
        getitem_77 = split_with_sizes_default_8[1]
        view_91 = torch.ops.aten.reshape.default(getitem_77, [2, 32, 384]);  getitem_77 = None
        view_92 = torch.ops.aten.reshape.default(view_91, [2, 32, 6, -1]);  view_91 = None
        permute_55 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        clone_18 = torch.ops.aten.clone.default(permute_55, memory_format = torch.contiguous_format);  permute_55 = None
        view_93 = torch.ops.aten.reshape.default(clone_18, [-1, 32, 64]);  clone_18 = None
        getitem_78 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_95 = torch.ops.aten.reshape.default(getitem_78, [2, 32, 384]);  getitem_78 = None
        view_96 = torch.ops.aten.reshape.default(view_95, [2, 32, 6, -1]);  view_95 = None
        permute_57 = torch.ops.aten.permute.default(view_96, [0, 2, 1, 3]);  view_96 = None
        clone_19 = torch.ops.aten.clone.default(permute_57, memory_format = torch.contiguous_format);  permute_57 = None
        view_97 = torch.ops.aten.reshape.default(clone_19, [-1, 32, 64]);  clone_19 = None
        view_99 = torch.ops.aten.reshape.default(getitem_76, [2, 32, 384]);  getitem_76 = None
        view_100 = torch.ops.aten.reshape.default(view_99, [2, 32, 6, -1]);  view_99 = None
        permute_59 = torch.ops.aten.permute.default(view_100, [0, 2, 1, 3]);  view_100 = None
        clone_20 = torch.ops.aten.clone.default(permute_59, memory_format = torch.contiguous_format);  permute_59 = None
        view_101 = torch.ops.aten.reshape.default(clone_20, [-1, 32, 64]);  clone_20 = None
        permute_60 = torch.ops.aten.permute.default(view_97, [0, 2, 1])
        div_14 = torch.ops.aten.div.Tensor(permute_60, full_default_3);  permute_60 = None
        bmm_12 = torch.ops.aten.bmm.default(view_93, div_14);  div_14 = None
        permute_65 = self._frozen_param238
        bmm_13 = torch.ops.aten.bmm.default(view_93, permute_65);  view_93 = permute_65 = None
        gather_6 = torch.ops.aten.gather.default(bmm_13, -1, expand);  bmm_13 = None
        div_15 = torch.ops.aten.div.Tensor(gather_6, full_default_3);  gather_6 = None
        permute_66 = self._frozen_param240
        bmm_14 = torch.ops.aten.bmm.default(view_97, permute_66);  view_97 = permute_66 = None
        gather_7 = torch.ops.aten.gather.default(bmm_14, -1, expand_1);  bmm_14 = None
        permute_67 = torch.ops.aten.permute.default(gather_7, [0, 2, 1]);  gather_7 = None
        div_16 = torch.ops.aten.div.Tensor(permute_67, full_default_3);  permute_67 = None
        add_44 = torch.ops.aten.add.Tensor(div_15, div_16);  div_15 = div_16 = None
        add_45 = torch.ops.aten.add.Tensor(bmm_12, add_44);  bmm_12 = add_44 = None
        view_110 = torch.ops.aten.reshape.default(add_45, [-1, 6, 32, 32]);  add_45 = None
        where_5 = torch.ops.aten.where.self(full_default_6, full_default_7, view_110);  view_110 = None
        amax_3 = torch.ops.aten.amax.default(where_5, [-1], True)
        sub_12 = torch.ops.aten.sub.Tensor(where_5, amax_3);  where_5 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_12);  sub_12 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_3, sum_4);  exp_3 = sum_4 = None
        view_111 = torch.ops.aten.reshape.default(div_17, [-1, 32, 32]);  div_17 = None
        bmm_15 = torch.ops.aten.bmm.default(view_111, view_101);  view_111 = view_101 = None
        view_112 = torch.ops.aten.reshape.default(bmm_15, [-1, 6, 32, 64]);  bmm_15 = None
        permute_68 = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None
        clone_23 = torch.ops.aten.clone.default(permute_68, memory_format = torch.contiguous_format);  permute_68 = None
        view_113 = torch.ops.aten.reshape.default(clone_23, [2, 32, -1]);  clone_23 = None
        view_114 = torch.ops.aten.reshape.default(view_113, [64, 384]);  view_113 = None
        permute_69 = self._frozen_param241
        addmm_29 = torch.ops.aten.addmm.default(arg61_1, view_114, permute_69);  arg61_1 = view_114 = permute_69 = None
        view_115 = torch.ops.aten.reshape.default(addmm_29, [2, 32, 384]);  addmm_29 = None
        add_46 = torch.ops.aten.add.Tensor(view_115, add_40);  view_115 = add_40 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_47 = torch.ops.aten.add.Tensor(getitem_16, 1e-07);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_46, getitem_17);  add_46 = getitem_17 = None
        mul_41 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_8);  sub_13 = rsqrt_8 = None
        mul_42 = torch.ops.aten.mul.Tensor(mul_41, arg62_1);  mul_41 = arg62_1 = None
        add_48 = torch.ops.aten.add.Tensor(mul_42, arg63_1);  mul_42 = arg63_1 = None
        view_116 = torch.ops.aten.reshape.default(add_48, [64, 384])
        permute_70 = self._frozen_param242
        addmm_30 = torch.ops.aten.addmm.default(arg65_1, view_116, permute_70);  arg65_1 = view_116 = permute_70 = None
        view_117 = torch.ops.aten.reshape.default(addmm_30, [2, 32, 1536]);  addmm_30 = None
        mul_43 = torch.ops.aten.mul.Tensor(view_117, 0.5)
        mul_44 = torch.ops.aten.mul.Tensor(view_117, 0.7071067811865476);  view_117 = None
        erf_3 = torch.ops.aten.erf.default(mul_44);  mul_44 = None
        add_49 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_43, add_49);  mul_43 = add_49 = None
        view_118 = torch.ops.aten.reshape.default(mul_45, [64, 1536]);  mul_45 = None
        permute_71 = self._frozen_param243
        addmm_31 = torch.ops.aten.addmm.default(arg67_1, view_118, permute_71);  arg67_1 = view_118 = permute_71 = None
        view_119 = torch.ops.aten.reshape.default(addmm_31, [2, 32, 384]);  addmm_31 = None
        add_50 = torch.ops.aten.add.Tensor(view_119, add_48);  view_119 = add_48 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_50, [2], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_51 = torch.ops.aten.add.Tensor(getitem_18, 1e-07);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_50, getitem_19);  add_50 = getitem_19 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_9);  sub_14 = rsqrt_9 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, arg68_1);  mul_46 = arg68_1 = None
        add_52 = torch.ops.aten.add.Tensor(mul_47, arg69_1);  mul_47 = arg69_1 = None
        view_120 = torch.ops.aten.reshape.default(add_52, [64, 384])
        cat_default_15 = self._frozen_param340
        cat_default_14 = self._frozen_param341
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_120, cat_default_14);  cat_default_15 = view_120 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [384, 384, 384], 1);  addmm_default_7 = None
        getitem_73 = split_with_sizes_default_7[0]
        getitem_74 = split_with_sizes_default_7[1]
        view_121 = torch.ops.aten.reshape.default(getitem_74, [2, 32, 384]);  getitem_74 = None
        view_122 = torch.ops.aten.reshape.default(view_121, [2, 32, 6, -1]);  view_121 = None
        permute_73 = torch.ops.aten.permute.default(view_122, [0, 2, 1, 3]);  view_122 = None
        clone_24 = torch.ops.aten.clone.default(permute_73, memory_format = torch.contiguous_format);  permute_73 = None
        view_123 = torch.ops.aten.reshape.default(clone_24, [-1, 32, 64]);  clone_24 = None
        getitem_75 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_125 = torch.ops.aten.reshape.default(getitem_75, [2, 32, 384]);  getitem_75 = None
        view_126 = torch.ops.aten.reshape.default(view_125, [2, 32, 6, -1]);  view_125 = None
        permute_75 = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None
        clone_25 = torch.ops.aten.clone.default(permute_75, memory_format = torch.contiguous_format);  permute_75 = None
        view_127 = torch.ops.aten.reshape.default(clone_25, [-1, 32, 64]);  clone_25 = None
        view_129 = torch.ops.aten.reshape.default(getitem_73, [2, 32, 384]);  getitem_73 = None
        view_130 = torch.ops.aten.reshape.default(view_129, [2, 32, 6, -1]);  view_129 = None
        permute_77 = torch.ops.aten.permute.default(view_130, [0, 2, 1, 3]);  view_130 = None
        clone_26 = torch.ops.aten.clone.default(permute_77, memory_format = torch.contiguous_format);  permute_77 = None
        view_131 = torch.ops.aten.reshape.default(clone_26, [-1, 32, 64]);  clone_26 = None
        permute_78 = torch.ops.aten.permute.default(view_127, [0, 2, 1])
        div_18 = torch.ops.aten.div.Tensor(permute_78, full_default_3);  permute_78 = None
        bmm_16 = torch.ops.aten.bmm.default(view_123, div_18);  div_18 = None
        permute_83 = self._frozen_param249
        bmm_17 = torch.ops.aten.bmm.default(view_123, permute_83);  view_123 = permute_83 = None
        gather_8 = torch.ops.aten.gather.default(bmm_17, -1, expand);  bmm_17 = None
        div_19 = torch.ops.aten.div.Tensor(gather_8, full_default_3);  gather_8 = None
        permute_84 = self._frozen_param251
        bmm_18 = torch.ops.aten.bmm.default(view_127, permute_84);  view_127 = permute_84 = None
        gather_9 = torch.ops.aten.gather.default(bmm_18, -1, expand_1);  bmm_18 = None
        permute_85 = torch.ops.aten.permute.default(gather_9, [0, 2, 1]);  gather_9 = None
        div_20 = torch.ops.aten.div.Tensor(permute_85, full_default_3);  permute_85 = None
        add_56 = torch.ops.aten.add.Tensor(div_19, div_20);  div_19 = div_20 = None
        add_57 = torch.ops.aten.add.Tensor(bmm_16, add_56);  bmm_16 = add_56 = None
        view_140 = torch.ops.aten.reshape.default(add_57, [-1, 6, 32, 32]);  add_57 = None
        where_6 = torch.ops.aten.where.self(full_default_6, full_default_7, view_140);  view_140 = None
        amax_4 = torch.ops.aten.amax.default(where_6, [-1], True)
        sub_15 = torch.ops.aten.sub.Tensor(where_6, amax_4);  where_6 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_15);  sub_15 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_4, [-1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_4, sum_5);  exp_4 = sum_5 = None
        view_141 = torch.ops.aten.reshape.default(div_21, [-1, 32, 32]);  div_21 = None
        bmm_19 = torch.ops.aten.bmm.default(view_141, view_131);  view_141 = view_131 = None
        view_142 = torch.ops.aten.reshape.default(bmm_19, [-1, 6, 32, 64]);  bmm_19 = None
        permute_86 = torch.ops.aten.permute.default(view_142, [0, 2, 1, 3]);  view_142 = None
        clone_29 = torch.ops.aten.clone.default(permute_86, memory_format = torch.contiguous_format);  permute_86 = None
        view_143 = torch.ops.aten.reshape.default(clone_29, [2, 32, -1]);  clone_29 = None
        view_144 = torch.ops.aten.reshape.default(view_143, [64, 384]);  view_143 = None
        permute_87 = self._frozen_param252
        addmm_37 = torch.ops.aten.addmm.default(arg77_1, view_144, permute_87);  arg77_1 = view_144 = permute_87 = None
        view_145 = torch.ops.aten.reshape.default(addmm_37, [2, 32, 384]);  addmm_37 = None
        add_58 = torch.ops.aten.add.Tensor(view_145, add_52);  view_145 = add_52 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_58, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_59 = torch.ops.aten.add.Tensor(getitem_20, 1e-07);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_58, getitem_21);  add_58 = getitem_21 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_10);  sub_16 = rsqrt_10 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg78_1);  mul_51 = arg78_1 = None
        add_60 = torch.ops.aten.add.Tensor(mul_52, arg79_1);  mul_52 = arg79_1 = None
        view_146 = torch.ops.aten.reshape.default(add_60, [64, 384])
        permute_88 = self._frozen_param253
        addmm_38 = torch.ops.aten.addmm.default(arg81_1, view_146, permute_88);  arg81_1 = view_146 = permute_88 = None
        view_147 = torch.ops.aten.reshape.default(addmm_38, [2, 32, 1536]);  addmm_38 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_147, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_147, 0.7071067811865476);  view_147 = None
        erf_4 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_61 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_61);  mul_53 = add_61 = None
        view_148 = torch.ops.aten.reshape.default(mul_55, [64, 1536]);  mul_55 = None
        permute_89 = self._frozen_param254
        addmm_39 = torch.ops.aten.addmm.default(arg83_1, view_148, permute_89);  arg83_1 = view_148 = permute_89 = None
        view_149 = torch.ops.aten.reshape.default(addmm_39, [2, 32, 384]);  addmm_39 = None
        add_62 = torch.ops.aten.add.Tensor(view_149, add_60);  view_149 = add_60 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_63 = torch.ops.aten.add.Tensor(getitem_22, 1e-07);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_62, getitem_23);  add_62 = getitem_23 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_11);  sub_17 = rsqrt_11 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg84_1);  mul_56 = arg84_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_57, arg85_1);  mul_57 = arg85_1 = None
        view_150 = torch.ops.aten.reshape.default(add_64, [64, 384])
        cat_default_13 = self._frozen_param342
        cat_default_12 = self._frozen_param343
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_150, cat_default_12);  cat_default_13 = view_150 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [384, 384, 384], 1);  addmm_default_6 = None
        getitem_70 = split_with_sizes_default_6[0]
        getitem_71 = split_with_sizes_default_6[1]
        view_151 = torch.ops.aten.reshape.default(getitem_71, [2, 32, 384]);  getitem_71 = None
        view_152 = torch.ops.aten.reshape.default(view_151, [2, 32, 6, -1]);  view_151 = None
        permute_91 = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        clone_30 = torch.ops.aten.clone.default(permute_91, memory_format = torch.contiguous_format);  permute_91 = None
        view_153 = torch.ops.aten.reshape.default(clone_30, [-1, 32, 64]);  clone_30 = None
        getitem_72 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_155 = torch.ops.aten.reshape.default(getitem_72, [2, 32, 384]);  getitem_72 = None
        view_156 = torch.ops.aten.reshape.default(view_155, [2, 32, 6, -1]);  view_155 = None
        permute_93 = torch.ops.aten.permute.default(view_156, [0, 2, 1, 3]);  view_156 = None
        clone_31 = torch.ops.aten.clone.default(permute_93, memory_format = torch.contiguous_format);  permute_93 = None
        view_157 = torch.ops.aten.reshape.default(clone_31, [-1, 32, 64]);  clone_31 = None
        view_159 = torch.ops.aten.reshape.default(getitem_70, [2, 32, 384]);  getitem_70 = None
        view_160 = torch.ops.aten.reshape.default(view_159, [2, 32, 6, -1]);  view_159 = None
        permute_95 = torch.ops.aten.permute.default(view_160, [0, 2, 1, 3]);  view_160 = None
        clone_32 = torch.ops.aten.clone.default(permute_95, memory_format = torch.contiguous_format);  permute_95 = None
        view_161 = torch.ops.aten.reshape.default(clone_32, [-1, 32, 64]);  clone_32 = None
        permute_96 = torch.ops.aten.permute.default(view_157, [0, 2, 1])
        div_22 = torch.ops.aten.div.Tensor(permute_96, full_default_3);  permute_96 = None
        bmm_20 = torch.ops.aten.bmm.default(view_153, div_22);  div_22 = None
        permute_101 = self._frozen_param260
        bmm_21 = torch.ops.aten.bmm.default(view_153, permute_101);  view_153 = permute_101 = None
        gather_10 = torch.ops.aten.gather.default(bmm_21, -1, expand);  bmm_21 = None
        div_23 = torch.ops.aten.div.Tensor(gather_10, full_default_3);  gather_10 = None
        permute_102 = self._frozen_param262
        bmm_22 = torch.ops.aten.bmm.default(view_157, permute_102);  view_157 = permute_102 = None
        gather_11 = torch.ops.aten.gather.default(bmm_22, -1, expand_1);  bmm_22 = None
        permute_103 = torch.ops.aten.permute.default(gather_11, [0, 2, 1]);  gather_11 = None
        div_24 = torch.ops.aten.div.Tensor(permute_103, full_default_3);  permute_103 = None
        add_68 = torch.ops.aten.add.Tensor(div_23, div_24);  div_23 = div_24 = None
        add_69 = torch.ops.aten.add.Tensor(bmm_20, add_68);  bmm_20 = add_68 = None
        view_170 = torch.ops.aten.reshape.default(add_69, [-1, 6, 32, 32]);  add_69 = None
        where_7 = torch.ops.aten.where.self(full_default_6, full_default_7, view_170);  view_170 = None
        amax_5 = torch.ops.aten.amax.default(where_7, [-1], True)
        sub_18 = torch.ops.aten.sub.Tensor(where_7, amax_5);  where_7 = amax_5 = None
        exp_5 = torch.ops.aten.exp.default(sub_18);  sub_18 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_5, [-1], True)
        div_25 = torch.ops.aten.div.Tensor(exp_5, sum_6);  exp_5 = sum_6 = None
        view_171 = torch.ops.aten.reshape.default(div_25, [-1, 32, 32]);  div_25 = None
        bmm_23 = torch.ops.aten.bmm.default(view_171, view_161);  view_171 = view_161 = None
        view_172 = torch.ops.aten.reshape.default(bmm_23, [-1, 6, 32, 64]);  bmm_23 = None
        permute_104 = torch.ops.aten.permute.default(view_172, [0, 2, 1, 3]);  view_172 = None
        clone_35 = torch.ops.aten.clone.default(permute_104, memory_format = torch.contiguous_format);  permute_104 = None
        view_173 = torch.ops.aten.reshape.default(clone_35, [2, 32, -1]);  clone_35 = None
        view_174 = torch.ops.aten.reshape.default(view_173, [64, 384]);  view_173 = None
        permute_105 = self._frozen_param263
        addmm_45 = torch.ops.aten.addmm.default(arg93_1, view_174, permute_105);  arg93_1 = view_174 = permute_105 = None
        view_175 = torch.ops.aten.reshape.default(addmm_45, [2, 32, 384]);  addmm_45 = None
        add_70 = torch.ops.aten.add.Tensor(view_175, add_64);  view_175 = add_64 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_24, 1e-07);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_70, getitem_25);  add_70 = getitem_25 = None
        mul_61 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_12);  sub_19 = rsqrt_12 = None
        mul_62 = torch.ops.aten.mul.Tensor(mul_61, arg94_1);  mul_61 = arg94_1 = None
        add_72 = torch.ops.aten.add.Tensor(mul_62, arg95_1);  mul_62 = arg95_1 = None
        view_176 = torch.ops.aten.reshape.default(add_72, [64, 384])
        permute_106 = self._frozen_param264
        addmm_46 = torch.ops.aten.addmm.default(arg97_1, view_176, permute_106);  arg97_1 = view_176 = permute_106 = None
        view_177 = torch.ops.aten.reshape.default(addmm_46, [2, 32, 1536]);  addmm_46 = None
        mul_63 = torch.ops.aten.mul.Tensor(view_177, 0.5)
        mul_64 = torch.ops.aten.mul.Tensor(view_177, 0.7071067811865476);  view_177 = None
        erf_5 = torch.ops.aten.erf.default(mul_64);  mul_64 = None
        add_73 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_63, add_73);  mul_63 = add_73 = None
        view_178 = torch.ops.aten.reshape.default(mul_65, [64, 1536]);  mul_65 = None
        permute_107 = self._frozen_param265
        addmm_47 = torch.ops.aten.addmm.default(arg99_1, view_178, permute_107);  arg99_1 = view_178 = permute_107 = None
        view_179 = torch.ops.aten.reshape.default(addmm_47, [2, 32, 384]);  addmm_47 = None
        add_74 = torch.ops.aten.add.Tensor(view_179, add_72);  view_179 = add_72 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_74, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_75 = torch.ops.aten.add.Tensor(getitem_26, 1e-07);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_74, getitem_27);  add_74 = getitem_27 = None
        mul_66 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_13);  sub_20 = rsqrt_13 = None
        mul_67 = torch.ops.aten.mul.Tensor(mul_66, arg100_1);  mul_66 = arg100_1 = None
        add_76 = torch.ops.aten.add.Tensor(mul_67, arg101_1);  mul_67 = arg101_1 = None
        view_180 = torch.ops.aten.reshape.default(add_76, [64, 384])
        cat_default_11 = self._frozen_param344
        cat_default_10 = self._frozen_param345
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_180, cat_default_10);  cat_default_11 = view_180 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [384, 384, 384], 1);  addmm_default_5 = None
        getitem_67 = split_with_sizes_default_5[0]
        getitem_68 = split_with_sizes_default_5[1]
        view_181 = torch.ops.aten.reshape.default(getitem_68, [2, 32, 384]);  getitem_68 = None
        view_182 = torch.ops.aten.reshape.default(view_181, [2, 32, 6, -1]);  view_181 = None
        permute_109 = torch.ops.aten.permute.default(view_182, [0, 2, 1, 3]);  view_182 = None
        clone_36 = torch.ops.aten.clone.default(permute_109, memory_format = torch.contiguous_format);  permute_109 = None
        view_183 = torch.ops.aten.reshape.default(clone_36, [-1, 32, 64]);  clone_36 = None
        getitem_69 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_185 = torch.ops.aten.reshape.default(getitem_69, [2, 32, 384]);  getitem_69 = None
        view_186 = torch.ops.aten.reshape.default(view_185, [2, 32, 6, -1]);  view_185 = None
        permute_111 = torch.ops.aten.permute.default(view_186, [0, 2, 1, 3]);  view_186 = None
        clone_37 = torch.ops.aten.clone.default(permute_111, memory_format = torch.contiguous_format);  permute_111 = None
        view_187 = torch.ops.aten.reshape.default(clone_37, [-1, 32, 64]);  clone_37 = None
        view_189 = torch.ops.aten.reshape.default(getitem_67, [2, 32, 384]);  getitem_67 = None
        view_190 = torch.ops.aten.reshape.default(view_189, [2, 32, 6, -1]);  view_189 = None
        permute_113 = torch.ops.aten.permute.default(view_190, [0, 2, 1, 3]);  view_190 = None
        clone_38 = torch.ops.aten.clone.default(permute_113, memory_format = torch.contiguous_format);  permute_113 = None
        view_191 = torch.ops.aten.reshape.default(clone_38, [-1, 32, 64]);  clone_38 = None
        permute_114 = torch.ops.aten.permute.default(view_187, [0, 2, 1])
        div_26 = torch.ops.aten.div.Tensor(permute_114, full_default_3);  permute_114 = None
        bmm_24 = torch.ops.aten.bmm.default(view_183, div_26);  div_26 = None
        permute_119 = self._frozen_param271
        bmm_25 = torch.ops.aten.bmm.default(view_183, permute_119);  view_183 = permute_119 = None
        gather_12 = torch.ops.aten.gather.default(bmm_25, -1, expand);  bmm_25 = None
        div_27 = torch.ops.aten.div.Tensor(gather_12, full_default_3);  gather_12 = None
        permute_120 = self._frozen_param273
        bmm_26 = torch.ops.aten.bmm.default(view_187, permute_120);  view_187 = permute_120 = None
        gather_13 = torch.ops.aten.gather.default(bmm_26, -1, expand_1);  bmm_26 = None
        permute_121 = torch.ops.aten.permute.default(gather_13, [0, 2, 1]);  gather_13 = None
        div_28 = torch.ops.aten.div.Tensor(permute_121, full_default_3);  permute_121 = None
        add_80 = torch.ops.aten.add.Tensor(div_27, div_28);  div_27 = div_28 = None
        add_81 = torch.ops.aten.add.Tensor(bmm_24, add_80);  bmm_24 = add_80 = None
        view_200 = torch.ops.aten.reshape.default(add_81, [-1, 6, 32, 32]);  add_81 = None
        where_8 = torch.ops.aten.where.self(full_default_6, full_default_7, view_200);  view_200 = None
        amax_6 = torch.ops.aten.amax.default(where_8, [-1], True)
        sub_21 = torch.ops.aten.sub.Tensor(where_8, amax_6);  where_8 = amax_6 = None
        exp_6 = torch.ops.aten.exp.default(sub_21);  sub_21 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_6, [-1], True)
        div_29 = torch.ops.aten.div.Tensor(exp_6, sum_7);  exp_6 = sum_7 = None
        view_201 = torch.ops.aten.reshape.default(div_29, [-1, 32, 32]);  div_29 = None
        bmm_27 = torch.ops.aten.bmm.default(view_201, view_191);  view_201 = view_191 = None
        view_202 = torch.ops.aten.reshape.default(bmm_27, [-1, 6, 32, 64]);  bmm_27 = None
        permute_122 = torch.ops.aten.permute.default(view_202, [0, 2, 1, 3]);  view_202 = None
        clone_41 = torch.ops.aten.clone.default(permute_122, memory_format = torch.contiguous_format);  permute_122 = None
        view_203 = torch.ops.aten.reshape.default(clone_41, [2, 32, -1]);  clone_41 = None
        view_204 = torch.ops.aten.reshape.default(view_203, [64, 384]);  view_203 = None
        permute_123 = self._frozen_param274
        addmm_53 = torch.ops.aten.addmm.default(arg109_1, view_204, permute_123);  arg109_1 = view_204 = permute_123 = None
        view_205 = torch.ops.aten.reshape.default(addmm_53, [2, 32, 384]);  addmm_53 = None
        add_82 = torch.ops.aten.add.Tensor(view_205, add_76);  view_205 = add_76 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_82, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_83 = torch.ops.aten.add.Tensor(getitem_28, 1e-07);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_82, getitem_29);  add_82 = getitem_29 = None
        mul_71 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_14);  sub_22 = rsqrt_14 = None
        mul_72 = torch.ops.aten.mul.Tensor(mul_71, arg110_1);  mul_71 = arg110_1 = None
        add_84 = torch.ops.aten.add.Tensor(mul_72, arg111_1);  mul_72 = arg111_1 = None
        view_206 = torch.ops.aten.reshape.default(add_84, [64, 384])
        permute_124 = self._frozen_param275
        addmm_54 = torch.ops.aten.addmm.default(arg113_1, view_206, permute_124);  arg113_1 = view_206 = permute_124 = None
        view_207 = torch.ops.aten.reshape.default(addmm_54, [2, 32, 1536]);  addmm_54 = None
        mul_73 = torch.ops.aten.mul.Tensor(view_207, 0.5)
        mul_74 = torch.ops.aten.mul.Tensor(view_207, 0.7071067811865476);  view_207 = None
        erf_6 = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_85 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_73, add_85);  mul_73 = add_85 = None
        view_208 = torch.ops.aten.reshape.default(mul_75, [64, 1536]);  mul_75 = None
        permute_125 = self._frozen_param276
        addmm_55 = torch.ops.aten.addmm.default(arg115_1, view_208, permute_125);  arg115_1 = view_208 = permute_125 = None
        view_209 = torch.ops.aten.reshape.default(addmm_55, [2, 32, 384]);  addmm_55 = None
        add_86 = torch.ops.aten.add.Tensor(view_209, add_84);  view_209 = add_84 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_86, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_87 = torch.ops.aten.add.Tensor(getitem_30, 1e-07);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_86, getitem_31);  add_86 = getitem_31 = None
        mul_76 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_15);  sub_23 = rsqrt_15 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_76, arg116_1);  mul_76 = arg116_1 = None
        add_88 = torch.ops.aten.add.Tensor(mul_77, arg117_1);  mul_77 = arg117_1 = None
        view_210 = torch.ops.aten.reshape.default(add_88, [64, 384])
        cat_default_9 = self._frozen_param346
        cat_default_8 = self._frozen_param347
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_210, cat_default_8);  cat_default_9 = view_210 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [384, 384, 384], 1);  addmm_default_4 = None
        getitem_64 = split_with_sizes_default_4[0]
        getitem_65 = split_with_sizes_default_4[1]
        view_211 = torch.ops.aten.reshape.default(getitem_65, [2, 32, 384]);  getitem_65 = None
        view_212 = torch.ops.aten.reshape.default(view_211, [2, 32, 6, -1]);  view_211 = None
        permute_127 = torch.ops.aten.permute.default(view_212, [0, 2, 1, 3]);  view_212 = None
        clone_42 = torch.ops.aten.clone.default(permute_127, memory_format = torch.contiguous_format);  permute_127 = None
        view_213 = torch.ops.aten.reshape.default(clone_42, [-1, 32, 64]);  clone_42 = None
        getitem_66 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_215 = torch.ops.aten.reshape.default(getitem_66, [2, 32, 384]);  getitem_66 = None
        view_216 = torch.ops.aten.reshape.default(view_215, [2, 32, 6, -1]);  view_215 = None
        permute_129 = torch.ops.aten.permute.default(view_216, [0, 2, 1, 3]);  view_216 = None
        clone_43 = torch.ops.aten.clone.default(permute_129, memory_format = torch.contiguous_format);  permute_129 = None
        view_217 = torch.ops.aten.reshape.default(clone_43, [-1, 32, 64]);  clone_43 = None
        view_219 = torch.ops.aten.reshape.default(getitem_64, [2, 32, 384]);  getitem_64 = None
        view_220 = torch.ops.aten.reshape.default(view_219, [2, 32, 6, -1]);  view_219 = None
        permute_131 = torch.ops.aten.permute.default(view_220, [0, 2, 1, 3]);  view_220 = None
        clone_44 = torch.ops.aten.clone.default(permute_131, memory_format = torch.contiguous_format);  permute_131 = None
        view_221 = torch.ops.aten.reshape.default(clone_44, [-1, 32, 64]);  clone_44 = None
        permute_132 = torch.ops.aten.permute.default(view_217, [0, 2, 1])
        div_30 = torch.ops.aten.div.Tensor(permute_132, full_default_3);  permute_132 = None
        bmm_28 = torch.ops.aten.bmm.default(view_213, div_30);  div_30 = None
        permute_137 = self._frozen_param282
        bmm_29 = torch.ops.aten.bmm.default(view_213, permute_137);  view_213 = permute_137 = None
        gather_14 = torch.ops.aten.gather.default(bmm_29, -1, expand);  bmm_29 = None
        div_31 = torch.ops.aten.div.Tensor(gather_14, full_default_3);  gather_14 = None
        permute_138 = self._frozen_param284
        bmm_30 = torch.ops.aten.bmm.default(view_217, permute_138);  view_217 = permute_138 = None
        gather_15 = torch.ops.aten.gather.default(bmm_30, -1, expand_1);  bmm_30 = None
        permute_139 = torch.ops.aten.permute.default(gather_15, [0, 2, 1]);  gather_15 = None
        div_32 = torch.ops.aten.div.Tensor(permute_139, full_default_3);  permute_139 = None
        add_92 = torch.ops.aten.add.Tensor(div_31, div_32);  div_31 = div_32 = None
        add_93 = torch.ops.aten.add.Tensor(bmm_28, add_92);  bmm_28 = add_92 = None
        view_230 = torch.ops.aten.reshape.default(add_93, [-1, 6, 32, 32]);  add_93 = None
        where_9 = torch.ops.aten.where.self(full_default_6, full_default_7, view_230);  view_230 = None
        amax_7 = torch.ops.aten.amax.default(where_9, [-1], True)
        sub_24 = torch.ops.aten.sub.Tensor(where_9, amax_7);  where_9 = amax_7 = None
        exp_7 = torch.ops.aten.exp.default(sub_24);  sub_24 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(exp_7, [-1], True)
        div_33 = torch.ops.aten.div.Tensor(exp_7, sum_8);  exp_7 = sum_8 = None
        view_231 = torch.ops.aten.reshape.default(div_33, [-1, 32, 32]);  div_33 = None
        bmm_31 = torch.ops.aten.bmm.default(view_231, view_221);  view_231 = view_221 = None
        view_232 = torch.ops.aten.reshape.default(bmm_31, [-1, 6, 32, 64]);  bmm_31 = None
        permute_140 = torch.ops.aten.permute.default(view_232, [0, 2, 1, 3]);  view_232 = None
        clone_47 = torch.ops.aten.clone.default(permute_140, memory_format = torch.contiguous_format);  permute_140 = None
        view_233 = torch.ops.aten.reshape.default(clone_47, [2, 32, -1]);  clone_47 = None
        view_234 = torch.ops.aten.reshape.default(view_233, [64, 384]);  view_233 = None
        permute_141 = self._frozen_param285
        addmm_61 = torch.ops.aten.addmm.default(arg125_1, view_234, permute_141);  arg125_1 = view_234 = permute_141 = None
        view_235 = torch.ops.aten.reshape.default(addmm_61, [2, 32, 384]);  addmm_61 = None
        add_94 = torch.ops.aten.add.Tensor(view_235, add_88);  view_235 = add_88 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_94, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_95 = torch.ops.aten.add.Tensor(getitem_32, 1e-07);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        sub_25 = torch.ops.aten.sub.Tensor(add_94, getitem_33);  add_94 = getitem_33 = None
        mul_81 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_16);  sub_25 = rsqrt_16 = None
        mul_82 = torch.ops.aten.mul.Tensor(mul_81, arg126_1);  mul_81 = arg126_1 = None
        add_96 = torch.ops.aten.add.Tensor(mul_82, arg127_1);  mul_82 = arg127_1 = None
        view_236 = torch.ops.aten.reshape.default(add_96, [64, 384])
        permute_142 = self._frozen_param286
        addmm_62 = torch.ops.aten.addmm.default(arg129_1, view_236, permute_142);  arg129_1 = view_236 = permute_142 = None
        view_237 = torch.ops.aten.reshape.default(addmm_62, [2, 32, 1536]);  addmm_62 = None
        mul_83 = torch.ops.aten.mul.Tensor(view_237, 0.5)
        mul_84 = torch.ops.aten.mul.Tensor(view_237, 0.7071067811865476);  view_237 = None
        erf_7 = torch.ops.aten.erf.default(mul_84);  mul_84 = None
        add_97 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_83, add_97);  mul_83 = add_97 = None
        view_238 = torch.ops.aten.reshape.default(mul_85, [64, 1536]);  mul_85 = None
        permute_143 = self._frozen_param287
        addmm_63 = torch.ops.aten.addmm.default(arg131_1, view_238, permute_143);  arg131_1 = view_238 = permute_143 = None
        view_239 = torch.ops.aten.reshape.default(addmm_63, [2, 32, 384]);  addmm_63 = None
        add_98 = torch.ops.aten.add.Tensor(view_239, add_96);  view_239 = add_96 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_98, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_99 = torch.ops.aten.add.Tensor(getitem_34, 1e-07);  getitem_34 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        sub_26 = torch.ops.aten.sub.Tensor(add_98, getitem_35);  add_98 = getitem_35 = None
        mul_86 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_17);  sub_26 = rsqrt_17 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_86, arg132_1);  mul_86 = arg132_1 = None
        add_100 = torch.ops.aten.add.Tensor(mul_87, arg133_1);  mul_87 = arg133_1 = None
        view_240 = torch.ops.aten.reshape.default(add_100, [64, 384])
        cat_default_7 = self._frozen_param348
        cat_default_6 = self._frozen_param349
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_240, cat_default_6);  cat_default_7 = view_240 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [384, 384, 384], 1);  addmm_default_3 = None
        getitem_61 = split_with_sizes_default_3[0]
        getitem_62 = split_with_sizes_default_3[1]
        view_241 = torch.ops.aten.reshape.default(getitem_62, [2, 32, 384]);  getitem_62 = None
        view_242 = torch.ops.aten.reshape.default(view_241, [2, 32, 6, -1]);  view_241 = None
        permute_145 = torch.ops.aten.permute.default(view_242, [0, 2, 1, 3]);  view_242 = None
        clone_48 = torch.ops.aten.clone.default(permute_145, memory_format = torch.contiguous_format);  permute_145 = None
        view_243 = torch.ops.aten.reshape.default(clone_48, [-1, 32, 64]);  clone_48 = None
        getitem_63 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_245 = torch.ops.aten.reshape.default(getitem_63, [2, 32, 384]);  getitem_63 = None
        view_246 = torch.ops.aten.reshape.default(view_245, [2, 32, 6, -1]);  view_245 = None
        permute_147 = torch.ops.aten.permute.default(view_246, [0, 2, 1, 3]);  view_246 = None
        clone_49 = torch.ops.aten.clone.default(permute_147, memory_format = torch.contiguous_format);  permute_147 = None
        view_247 = torch.ops.aten.reshape.default(clone_49, [-1, 32, 64]);  clone_49 = None
        view_249 = torch.ops.aten.reshape.default(getitem_61, [2, 32, 384]);  getitem_61 = None
        view_250 = torch.ops.aten.reshape.default(view_249, [2, 32, 6, -1]);  view_249 = None
        permute_149 = torch.ops.aten.permute.default(view_250, [0, 2, 1, 3]);  view_250 = None
        clone_50 = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None
        view_251 = torch.ops.aten.reshape.default(clone_50, [-1, 32, 64]);  clone_50 = None
        permute_150 = torch.ops.aten.permute.default(view_247, [0, 2, 1])
        div_34 = torch.ops.aten.div.Tensor(permute_150, full_default_3);  permute_150 = None
        bmm_32 = torch.ops.aten.bmm.default(view_243, div_34);  div_34 = None
        permute_155 = self._frozen_param293
        bmm_33 = torch.ops.aten.bmm.default(view_243, permute_155);  view_243 = permute_155 = None
        gather_16 = torch.ops.aten.gather.default(bmm_33, -1, expand);  bmm_33 = None
        div_35 = torch.ops.aten.div.Tensor(gather_16, full_default_3);  gather_16 = None
        permute_156 = self._frozen_param295
        bmm_34 = torch.ops.aten.bmm.default(view_247, permute_156);  view_247 = permute_156 = None
        gather_17 = torch.ops.aten.gather.default(bmm_34, -1, expand_1);  bmm_34 = None
        permute_157 = torch.ops.aten.permute.default(gather_17, [0, 2, 1]);  gather_17 = None
        div_36 = torch.ops.aten.div.Tensor(permute_157, full_default_3);  permute_157 = None
        add_104 = torch.ops.aten.add.Tensor(div_35, div_36);  div_35 = div_36 = None
        add_105 = torch.ops.aten.add.Tensor(bmm_32, add_104);  bmm_32 = add_104 = None
        view_260 = torch.ops.aten.reshape.default(add_105, [-1, 6, 32, 32]);  add_105 = None
        where_10 = torch.ops.aten.where.self(full_default_6, full_default_7, view_260);  view_260 = None
        amax_8 = torch.ops.aten.amax.default(where_10, [-1], True)
        sub_27 = torch.ops.aten.sub.Tensor(where_10, amax_8);  where_10 = amax_8 = None
        exp_8 = torch.ops.aten.exp.default(sub_27);  sub_27 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_8, [-1], True)
        div_37 = torch.ops.aten.div.Tensor(exp_8, sum_9);  exp_8 = sum_9 = None
        view_261 = torch.ops.aten.reshape.default(div_37, [-1, 32, 32]);  div_37 = None
        bmm_35 = torch.ops.aten.bmm.default(view_261, view_251);  view_261 = view_251 = None
        view_262 = torch.ops.aten.reshape.default(bmm_35, [-1, 6, 32, 64]);  bmm_35 = None
        permute_158 = torch.ops.aten.permute.default(view_262, [0, 2, 1, 3]);  view_262 = None
        clone_53 = torch.ops.aten.clone.default(permute_158, memory_format = torch.contiguous_format);  permute_158 = None
        view_263 = torch.ops.aten.reshape.default(clone_53, [2, 32, -1]);  clone_53 = None
        view_264 = torch.ops.aten.reshape.default(view_263, [64, 384]);  view_263 = None
        permute_159 = self._frozen_param296
        addmm_69 = torch.ops.aten.addmm.default(arg141_1, view_264, permute_159);  arg141_1 = view_264 = permute_159 = None
        view_265 = torch.ops.aten.reshape.default(addmm_69, [2, 32, 384]);  addmm_69 = None
        add_106 = torch.ops.aten.add.Tensor(view_265, add_100);  view_265 = add_100 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_106, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_107 = torch.ops.aten.add.Tensor(getitem_36, 1e-07);  getitem_36 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_106, getitem_37);  add_106 = getitem_37 = None
        mul_91 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_18);  sub_28 = rsqrt_18 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, arg142_1);  mul_91 = arg142_1 = None
        add_108 = torch.ops.aten.add.Tensor(mul_92, arg143_1);  mul_92 = arg143_1 = None
        view_266 = torch.ops.aten.reshape.default(add_108, [64, 384])
        permute_160 = self._frozen_param297
        addmm_70 = torch.ops.aten.addmm.default(arg145_1, view_266, permute_160);  arg145_1 = view_266 = permute_160 = None
        view_267 = torch.ops.aten.reshape.default(addmm_70, [2, 32, 1536]);  addmm_70 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_267, 0.5)
        mul_94 = torch.ops.aten.mul.Tensor(view_267, 0.7071067811865476);  view_267 = None
        erf_8 = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_109 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_93, add_109);  mul_93 = add_109 = None
        view_268 = torch.ops.aten.reshape.default(mul_95, [64, 1536]);  mul_95 = None
        permute_161 = self._frozen_param298
        addmm_71 = torch.ops.aten.addmm.default(arg147_1, view_268, permute_161);  arg147_1 = view_268 = permute_161 = None
        view_269 = torch.ops.aten.reshape.default(addmm_71, [2, 32, 384]);  addmm_71 = None
        add_110 = torch.ops.aten.add.Tensor(view_269, add_108);  view_269 = add_108 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_110, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_111 = torch.ops.aten.add.Tensor(getitem_38, 1e-07);  getitem_38 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        sub_29 = torch.ops.aten.sub.Tensor(add_110, getitem_39);  add_110 = getitem_39 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_19);  sub_29 = rsqrt_19 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg148_1);  mul_96 = arg148_1 = None
        add_112 = torch.ops.aten.add.Tensor(mul_97, arg149_1);  mul_97 = arg149_1 = None
        view_270 = torch.ops.aten.reshape.default(add_112, [64, 384])
        cat_default_5 = self._frozen_param350
        cat_default_4 = self._frozen_param351
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_270, cat_default_4);  cat_default_5 = view_270 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [384, 384, 384], 1);  addmm_default_2 = None
        getitem_58 = split_with_sizes_default_2[0]
        getitem_59 = split_with_sizes_default_2[1]
        view_271 = torch.ops.aten.reshape.default(getitem_59, [2, 32, 384]);  getitem_59 = None
        view_272 = torch.ops.aten.reshape.default(view_271, [2, 32, 6, -1]);  view_271 = None
        permute_163 = torch.ops.aten.permute.default(view_272, [0, 2, 1, 3]);  view_272 = None
        clone_54 = torch.ops.aten.clone.default(permute_163, memory_format = torch.contiguous_format);  permute_163 = None
        view_273 = torch.ops.aten.reshape.default(clone_54, [-1, 32, 64]);  clone_54 = None
        getitem_60 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_275 = torch.ops.aten.reshape.default(getitem_60, [2, 32, 384]);  getitem_60 = None
        view_276 = torch.ops.aten.reshape.default(view_275, [2, 32, 6, -1]);  view_275 = None
        permute_165 = torch.ops.aten.permute.default(view_276, [0, 2, 1, 3]);  view_276 = None
        clone_55 = torch.ops.aten.clone.default(permute_165, memory_format = torch.contiguous_format);  permute_165 = None
        view_277 = torch.ops.aten.reshape.default(clone_55, [-1, 32, 64]);  clone_55 = None
        view_279 = torch.ops.aten.reshape.default(getitem_58, [2, 32, 384]);  getitem_58 = None
        view_280 = torch.ops.aten.reshape.default(view_279, [2, 32, 6, -1]);  view_279 = None
        permute_167 = torch.ops.aten.permute.default(view_280, [0, 2, 1, 3]);  view_280 = None
        clone_56 = torch.ops.aten.clone.default(permute_167, memory_format = torch.contiguous_format);  permute_167 = None
        view_281 = torch.ops.aten.reshape.default(clone_56, [-1, 32, 64]);  clone_56 = None
        permute_168 = torch.ops.aten.permute.default(view_277, [0, 2, 1])
        div_38 = torch.ops.aten.div.Tensor(permute_168, full_default_3);  permute_168 = None
        bmm_36 = torch.ops.aten.bmm.default(view_273, div_38);  div_38 = None
        permute_173 = self._frozen_param304
        bmm_37 = torch.ops.aten.bmm.default(view_273, permute_173);  view_273 = permute_173 = None
        gather_18 = torch.ops.aten.gather.default(bmm_37, -1, expand);  bmm_37 = None
        div_39 = torch.ops.aten.div.Tensor(gather_18, full_default_3);  gather_18 = None
        permute_174 = self._frozen_param306
        bmm_38 = torch.ops.aten.bmm.default(view_277, permute_174);  view_277 = permute_174 = None
        gather_19 = torch.ops.aten.gather.default(bmm_38, -1, expand_1);  bmm_38 = None
        permute_175 = torch.ops.aten.permute.default(gather_19, [0, 2, 1]);  gather_19 = None
        div_40 = torch.ops.aten.div.Tensor(permute_175, full_default_3);  permute_175 = None
        add_116 = torch.ops.aten.add.Tensor(div_39, div_40);  div_39 = div_40 = None
        add_117 = torch.ops.aten.add.Tensor(bmm_36, add_116);  bmm_36 = add_116 = None
        view_290 = torch.ops.aten.reshape.default(add_117, [-1, 6, 32, 32]);  add_117 = None
        where_11 = torch.ops.aten.where.self(full_default_6, full_default_7, view_290);  view_290 = None
        amax_9 = torch.ops.aten.amax.default(where_11, [-1], True)
        sub_30 = torch.ops.aten.sub.Tensor(where_11, amax_9);  where_11 = amax_9 = None
        exp_9 = torch.ops.aten.exp.default(sub_30);  sub_30 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(exp_9, [-1], True)
        div_41 = torch.ops.aten.div.Tensor(exp_9, sum_10);  exp_9 = sum_10 = None
        view_291 = torch.ops.aten.reshape.default(div_41, [-1, 32, 32]);  div_41 = None
        bmm_39 = torch.ops.aten.bmm.default(view_291, view_281);  view_291 = view_281 = None
        view_292 = torch.ops.aten.reshape.default(bmm_39, [-1, 6, 32, 64]);  bmm_39 = None
        permute_176 = torch.ops.aten.permute.default(view_292, [0, 2, 1, 3]);  view_292 = None
        clone_59 = torch.ops.aten.clone.default(permute_176, memory_format = torch.contiguous_format);  permute_176 = None
        view_293 = torch.ops.aten.reshape.default(clone_59, [2, 32, -1]);  clone_59 = None
        view_294 = torch.ops.aten.reshape.default(view_293, [64, 384]);  view_293 = None
        permute_177 = self._frozen_param307
        addmm_77 = torch.ops.aten.addmm.default(arg157_1, view_294, permute_177);  arg157_1 = view_294 = permute_177 = None
        view_295 = torch.ops.aten.reshape.default(addmm_77, [2, 32, 384]);  addmm_77 = None
        add_118 = torch.ops.aten.add.Tensor(view_295, add_112);  view_295 = add_112 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_118, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_119 = torch.ops.aten.add.Tensor(getitem_40, 1e-07);  getitem_40 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        sub_31 = torch.ops.aten.sub.Tensor(add_118, getitem_41);  add_118 = getitem_41 = None
        mul_101 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_20);  sub_31 = rsqrt_20 = None
        mul_102 = torch.ops.aten.mul.Tensor(mul_101, arg158_1);  mul_101 = arg158_1 = None
        add_120 = torch.ops.aten.add.Tensor(mul_102, arg159_1);  mul_102 = arg159_1 = None
        view_296 = torch.ops.aten.reshape.default(add_120, [64, 384])
        permute_178 = self._frozen_param308
        addmm_78 = torch.ops.aten.addmm.default(arg161_1, view_296, permute_178);  arg161_1 = view_296 = permute_178 = None
        view_297 = torch.ops.aten.reshape.default(addmm_78, [2, 32, 1536]);  addmm_78 = None
        mul_103 = torch.ops.aten.mul.Tensor(view_297, 0.5)
        mul_104 = torch.ops.aten.mul.Tensor(view_297, 0.7071067811865476);  view_297 = None
        erf_9 = torch.ops.aten.erf.default(mul_104);  mul_104 = None
        add_121 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_105 = torch.ops.aten.mul.Tensor(mul_103, add_121);  mul_103 = add_121 = None
        view_298 = torch.ops.aten.reshape.default(mul_105, [64, 1536]);  mul_105 = None
        permute_179 = self._frozen_param309
        addmm_79 = torch.ops.aten.addmm.default(arg163_1, view_298, permute_179);  arg163_1 = view_298 = permute_179 = None
        view_299 = torch.ops.aten.reshape.default(addmm_79, [2, 32, 384]);  addmm_79 = None
        add_122 = torch.ops.aten.add.Tensor(view_299, add_120);  view_299 = add_120 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_122, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_123 = torch.ops.aten.add.Tensor(getitem_42, 1e-07);  getitem_42 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        sub_32 = torch.ops.aten.sub.Tensor(add_122, getitem_43);  add_122 = getitem_43 = None
        mul_106 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_21);  sub_32 = rsqrt_21 = None
        mul_107 = torch.ops.aten.mul.Tensor(mul_106, arg164_1);  mul_106 = arg164_1 = None
        add_124 = torch.ops.aten.add.Tensor(mul_107, arg165_1);  mul_107 = arg165_1 = None
        view_300 = torch.ops.aten.reshape.default(add_124, [64, 384])
        cat_default_3 = self._frozen_param352
        cat_default_2 = self._frozen_param353
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_300, cat_default_2);  cat_default_3 = view_300 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [384, 384, 384], 1);  addmm_default_1 = None
        getitem_55 = split_with_sizes_default_1[0]
        getitem_56 = split_with_sizes_default_1[1]
        view_301 = torch.ops.aten.reshape.default(getitem_56, [2, 32, 384]);  getitem_56 = None
        view_302 = torch.ops.aten.reshape.default(view_301, [2, 32, 6, -1]);  view_301 = None
        permute_181 = torch.ops.aten.permute.default(view_302, [0, 2, 1, 3]);  view_302 = None
        clone_60 = torch.ops.aten.clone.default(permute_181, memory_format = torch.contiguous_format);  permute_181 = None
        view_303 = torch.ops.aten.reshape.default(clone_60, [-1, 32, 64]);  clone_60 = None
        getitem_57 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_305 = torch.ops.aten.reshape.default(getitem_57, [2, 32, 384]);  getitem_57 = None
        view_306 = torch.ops.aten.reshape.default(view_305, [2, 32, 6, -1]);  view_305 = None
        permute_183 = torch.ops.aten.permute.default(view_306, [0, 2, 1, 3]);  view_306 = None
        clone_61 = torch.ops.aten.clone.default(permute_183, memory_format = torch.contiguous_format);  permute_183 = None
        view_307 = torch.ops.aten.reshape.default(clone_61, [-1, 32, 64]);  clone_61 = None
        view_309 = torch.ops.aten.reshape.default(getitem_55, [2, 32, 384]);  getitem_55 = None
        view_310 = torch.ops.aten.reshape.default(view_309, [2, 32, 6, -1]);  view_309 = None
        permute_185 = torch.ops.aten.permute.default(view_310, [0, 2, 1, 3]);  view_310 = None
        clone_62 = torch.ops.aten.clone.default(permute_185, memory_format = torch.contiguous_format);  permute_185 = None
        view_311 = torch.ops.aten.reshape.default(clone_62, [-1, 32, 64]);  clone_62 = None
        permute_186 = torch.ops.aten.permute.default(view_307, [0, 2, 1])
        div_42 = torch.ops.aten.div.Tensor(permute_186, full_default_3);  permute_186 = None
        bmm_40 = torch.ops.aten.bmm.default(view_303, div_42);  div_42 = None
        permute_191 = self._frozen_param315
        bmm_41 = torch.ops.aten.bmm.default(view_303, permute_191);  view_303 = permute_191 = None
        gather_20 = torch.ops.aten.gather.default(bmm_41, -1, expand);  bmm_41 = None
        div_43 = torch.ops.aten.div.Tensor(gather_20, full_default_3);  gather_20 = None
        permute_192 = self._frozen_param317
        bmm_42 = torch.ops.aten.bmm.default(view_307, permute_192);  view_307 = permute_192 = None
        gather_21 = torch.ops.aten.gather.default(bmm_42, -1, expand_1);  bmm_42 = None
        permute_193 = torch.ops.aten.permute.default(gather_21, [0, 2, 1]);  gather_21 = None
        div_44 = torch.ops.aten.div.Tensor(permute_193, full_default_3);  permute_193 = None
        add_128 = torch.ops.aten.add.Tensor(div_43, div_44);  div_43 = div_44 = None
        add_129 = torch.ops.aten.add.Tensor(bmm_40, add_128);  bmm_40 = add_128 = None
        view_320 = torch.ops.aten.reshape.default(add_129, [-1, 6, 32, 32]);  add_129 = None
        where_12 = torch.ops.aten.where.self(full_default_6, full_default_7, view_320);  view_320 = None
        amax_10 = torch.ops.aten.amax.default(where_12, [-1], True)
        sub_33 = torch.ops.aten.sub.Tensor(where_12, amax_10);  where_12 = amax_10 = None
        exp_10 = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(exp_10, [-1], True)
        div_45 = torch.ops.aten.div.Tensor(exp_10, sum_11);  exp_10 = sum_11 = None
        view_321 = torch.ops.aten.reshape.default(div_45, [-1, 32, 32]);  div_45 = None
        bmm_43 = torch.ops.aten.bmm.default(view_321, view_311);  view_321 = view_311 = None
        view_322 = torch.ops.aten.reshape.default(bmm_43, [-1, 6, 32, 64]);  bmm_43 = None
        permute_194 = torch.ops.aten.permute.default(view_322, [0, 2, 1, 3]);  view_322 = None
        clone_65 = torch.ops.aten.clone.default(permute_194, memory_format = torch.contiguous_format);  permute_194 = None
        view_323 = torch.ops.aten.reshape.default(clone_65, [2, 32, -1]);  clone_65 = None
        view_324 = torch.ops.aten.reshape.default(view_323, [64, 384]);  view_323 = None
        permute_195 = self._frozen_param318
        addmm_85 = torch.ops.aten.addmm.default(arg173_1, view_324, permute_195);  arg173_1 = view_324 = permute_195 = None
        view_325 = torch.ops.aten.reshape.default(addmm_85, [2, 32, 384]);  addmm_85 = None
        add_130 = torch.ops.aten.add.Tensor(view_325, add_124);  view_325 = add_124 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_130, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_131 = torch.ops.aten.add.Tensor(getitem_44, 1e-07);  getitem_44 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_131);  add_131 = None
        sub_34 = torch.ops.aten.sub.Tensor(add_130, getitem_45);  add_130 = getitem_45 = None
        mul_111 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_22);  sub_34 = rsqrt_22 = None
        mul_112 = torch.ops.aten.mul.Tensor(mul_111, arg174_1);  mul_111 = arg174_1 = None
        add_132 = torch.ops.aten.add.Tensor(mul_112, arg175_1);  mul_112 = arg175_1 = None
        view_326 = torch.ops.aten.reshape.default(add_132, [64, 384])
        permute_196 = self._frozen_param319
        addmm_86 = torch.ops.aten.addmm.default(arg177_1, view_326, permute_196);  arg177_1 = view_326 = permute_196 = None
        view_327 = torch.ops.aten.reshape.default(addmm_86, [2, 32, 1536]);  addmm_86 = None
        mul_113 = torch.ops.aten.mul.Tensor(view_327, 0.5)
        mul_114 = torch.ops.aten.mul.Tensor(view_327, 0.7071067811865476);  view_327 = None
        erf_10 = torch.ops.aten.erf.default(mul_114);  mul_114 = None
        add_133 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_115 = torch.ops.aten.mul.Tensor(mul_113, add_133);  mul_113 = add_133 = None
        view_328 = torch.ops.aten.reshape.default(mul_115, [64, 1536]);  mul_115 = None
        permute_197 = self._frozen_param320
        addmm_87 = torch.ops.aten.addmm.default(arg179_1, view_328, permute_197);  arg179_1 = view_328 = permute_197 = None
        view_329 = torch.ops.aten.reshape.default(addmm_87, [2, 32, 384]);  addmm_87 = None
        add_134 = torch.ops.aten.add.Tensor(view_329, add_132);  view_329 = add_132 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_134, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_135 = torch.ops.aten.add.Tensor(getitem_46, 1e-07);  getitem_46 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        sub_35 = torch.ops.aten.sub.Tensor(add_134, getitem_47);  add_134 = getitem_47 = None
        mul_116 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_23);  sub_35 = rsqrt_23 = None
        mul_117 = torch.ops.aten.mul.Tensor(mul_116, arg180_1);  mul_116 = arg180_1 = None
        add_136 = torch.ops.aten.add.Tensor(mul_117, arg181_1);  mul_117 = arg181_1 = None
        view_330 = torch.ops.aten.reshape.default(add_136, [64, 384])
        cat_default_1 = self._frozen_param354
        cat_default = self._frozen_param355
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_330, cat_default);  cat_default_1 = view_330 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [384, 384, 384], 1);  addmm_default = None
        getitem_52 = split_with_sizes_default[0]
        getitem_53 = split_with_sizes_default[1]
        view_331 = torch.ops.aten.reshape.default(getitem_53, [2, 32, 384]);  getitem_53 = None
        view_332 = torch.ops.aten.reshape.default(view_331, [2, 32, 6, -1]);  view_331 = None
        permute_199 = torch.ops.aten.permute.default(view_332, [0, 2, 1, 3]);  view_332 = None
        clone_66 = torch.ops.aten.clone.default(permute_199, memory_format = torch.contiguous_format);  permute_199 = None
        view_333 = torch.ops.aten.reshape.default(clone_66, [-1, 32, 64]);  clone_66 = None
        getitem_54 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_335 = torch.ops.aten.reshape.default(getitem_54, [2, 32, 384]);  getitem_54 = None
        view_336 = torch.ops.aten.reshape.default(view_335, [2, 32, 6, -1]);  view_335 = None
        permute_201 = torch.ops.aten.permute.default(view_336, [0, 2, 1, 3]);  view_336 = None
        clone_67 = torch.ops.aten.clone.default(permute_201, memory_format = torch.contiguous_format);  permute_201 = None
        view_337 = torch.ops.aten.reshape.default(clone_67, [-1, 32, 64]);  clone_67 = None
        view_339 = torch.ops.aten.reshape.default(getitem_52, [2, 32, 384]);  getitem_52 = None
        view_340 = torch.ops.aten.reshape.default(view_339, [2, 32, 6, -1]);  view_339 = None
        permute_203 = torch.ops.aten.permute.default(view_340, [0, 2, 1, 3]);  view_340 = None
        clone_68 = torch.ops.aten.clone.default(permute_203, memory_format = torch.contiguous_format);  permute_203 = None
        view_341 = torch.ops.aten.reshape.default(clone_68, [-1, 32, 64]);  clone_68 = None
        permute_204 = torch.ops.aten.permute.default(view_337, [0, 2, 1])
        div_46 = torch.ops.aten.div.Tensor(permute_204, full_default_3);  permute_204 = None
        bmm_44 = torch.ops.aten.bmm.default(view_333, div_46);  div_46 = None
        permute_209 = self._frozen_param326
        bmm_45 = torch.ops.aten.bmm.default(view_333, permute_209);  view_333 = permute_209 = None
        gather_22 = torch.ops.aten.gather.default(bmm_45, -1, expand);  bmm_45 = expand = None
        div_47 = torch.ops.aten.div.Tensor(gather_22, full_default_3);  gather_22 = None
        permute_210 = self._frozen_param328
        bmm_46 = torch.ops.aten.bmm.default(view_337, permute_210);  view_337 = permute_210 = None
        gather_23 = torch.ops.aten.gather.default(bmm_46, -1, expand_1);  bmm_46 = expand_1 = None
        permute_211 = torch.ops.aten.permute.default(gather_23, [0, 2, 1]);  gather_23 = None
        div_48 = torch.ops.aten.div.Tensor(permute_211, full_default_3);  permute_211 = full_default_3 = None
        add_140 = torch.ops.aten.add.Tensor(div_47, div_48);  div_47 = div_48 = None
        add_141 = torch.ops.aten.add.Tensor(bmm_44, add_140);  bmm_44 = add_140 = None
        view_350 = torch.ops.aten.reshape.default(add_141, [-1, 6, 32, 32]);  add_141 = None
        where_13 = torch.ops.aten.where.self(full_default_6, full_default_7, view_350);  full_default_6 = full_default_7 = view_350 = None
        amax_11 = torch.ops.aten.amax.default(where_13, [-1], True)
        sub_36 = torch.ops.aten.sub.Tensor(where_13, amax_11);  where_13 = amax_11 = None
        exp_11 = torch.ops.aten.exp.default(sub_36);  sub_36 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(exp_11, [-1], True)
        div_49 = torch.ops.aten.div.Tensor(exp_11, sum_12);  exp_11 = sum_12 = None
        view_351 = torch.ops.aten.reshape.default(div_49, [-1, 32, 32]);  div_49 = None
        bmm_47 = torch.ops.aten.bmm.default(view_351, view_341);  view_351 = view_341 = None
        view_352 = torch.ops.aten.reshape.default(bmm_47, [-1, 6, 32, 64]);  bmm_47 = None
        permute_212 = torch.ops.aten.permute.default(view_352, [0, 2, 1, 3]);  view_352 = None
        clone_71 = torch.ops.aten.clone.default(permute_212, memory_format = torch.contiguous_format);  permute_212 = None
        view_353 = torch.ops.aten.reshape.default(clone_71, [2, 32, -1]);  clone_71 = None
        view_354 = torch.ops.aten.reshape.default(view_353, [64, 384]);  view_353 = None
        permute_213 = self._frozen_param329
        addmm_93 = torch.ops.aten.addmm.default(arg189_1, view_354, permute_213);  arg189_1 = view_354 = permute_213 = None
        view_355 = torch.ops.aten.reshape.default(addmm_93, [2, 32, 384]);  addmm_93 = None
        add_142 = torch.ops.aten.add.Tensor(view_355, add_136);  view_355 = add_136 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_142, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_143 = torch.ops.aten.add.Tensor(getitem_48, 1e-07);  getitem_48 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        sub_37 = torch.ops.aten.sub.Tensor(add_142, getitem_49);  add_142 = getitem_49 = None
        mul_121 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_24);  sub_37 = rsqrt_24 = None
        mul_122 = torch.ops.aten.mul.Tensor(mul_121, arg190_1);  mul_121 = arg190_1 = None
        add_144 = torch.ops.aten.add.Tensor(mul_122, arg191_1);  mul_122 = arg191_1 = None
        view_356 = torch.ops.aten.reshape.default(add_144, [64, 384])
        permute_214 = self._frozen_param330
        addmm_94 = torch.ops.aten.addmm.default(arg193_1, view_356, permute_214);  arg193_1 = view_356 = permute_214 = None
        view_357 = torch.ops.aten.reshape.default(addmm_94, [2, 32, 1536]);  addmm_94 = None
        mul_123 = torch.ops.aten.mul.Tensor(view_357, 0.5)
        mul_124 = torch.ops.aten.mul.Tensor(view_357, 0.7071067811865476);  view_357 = None
        erf_11 = torch.ops.aten.erf.default(mul_124);  mul_124 = None
        add_145 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_123, add_145);  mul_123 = add_145 = None
        view_358 = torch.ops.aten.reshape.default(mul_125, [64, 1536]);  mul_125 = None
        permute_215 = self._frozen_param331
        addmm_95 = torch.ops.aten.addmm.default(arg195_1, view_358, permute_215);  arg195_1 = view_358 = permute_215 = None
        view_359 = torch.ops.aten.reshape.default(addmm_95, [2, 32, 384]);  addmm_95 = None
        add_146 = torch.ops.aten.add.Tensor(view_359, add_144);  view_359 = add_144 = None
        var_mean_25 = torch.ops.aten.var_mean.correction(add_146, [2], correction = 0, keepdim = True)
        getitem_50 = var_mean_25[0]
        getitem_51 = var_mean_25[1];  var_mean_25 = None
        add_147 = torch.ops.aten.add.Tensor(getitem_50, 1e-07);  getitem_50 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        sub_38 = torch.ops.aten.sub.Tensor(add_146, getitem_51);  add_146 = getitem_51 = None
        mul_126 = torch.ops.aten.mul.Tensor(sub_38, rsqrt_25);  sub_38 = rsqrt_25 = None
        mul_127 = torch.ops.aten.mul.Tensor(mul_126, arg196_1);  mul_126 = arg196_1 = None
        add_148 = torch.ops.aten.add.Tensor(mul_127, arg197_1);  mul_127 = arg197_1 = None
        return (add_148,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg198_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
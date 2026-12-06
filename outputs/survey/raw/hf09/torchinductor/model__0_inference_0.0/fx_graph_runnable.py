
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/raw/hf09'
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
        self.register_buffer('_frozen_param258', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param259', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param260', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param264', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param265', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param266', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param270', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param271', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param272', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param276', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param277', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param278', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param282', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param283', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param284', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param288', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param289', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param290', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param294', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param295', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param298', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param299', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param300', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param304', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param305', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param308', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param309', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param310', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param314', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param315', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param318', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param319', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param320', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param324', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param325', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param328', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param329', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param330', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param334', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param335', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param338', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param339', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param340', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param344', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param345', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param348', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param349', torch.randn([512, 2048], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param350', torch.randn([2048, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param351', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param352', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param353', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param354', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param355', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param356', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param357', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param358', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param359', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param360', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param361', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param362', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param363', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param364', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param365', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param366', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param367', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param368', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param369', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param370', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param371', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param372', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param373', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param374', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param375', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param376', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param377', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param378', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param379', torch.randn([1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param380', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param381', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param382', torch.randn([512, 1536], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([58101, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([512, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param9 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param11 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param17 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param25 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param26 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param27 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param31 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param33 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param41 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param43 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param49 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param57 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param58 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param59 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param63 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param65 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param73 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param74 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param75 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param77 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param79 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param80 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param81 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param89 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param90 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param91 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param93 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param95 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param97 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param98 = torch.nn.Parameter(torch.randn([512, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param106 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param107 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param108 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param110 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param116 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param117 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param118 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param120 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param122 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param123 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param124 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param133 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param134 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param136 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param143 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param144 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param146 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param148 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param149 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param150 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param158 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param159 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param160 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param162 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param168 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param169 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param170 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param172 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param175 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param176 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param184 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param185 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param186 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param188 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param194 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param195 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param196 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param198 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param200 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param201 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param202 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param210 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param211 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param212 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param214 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param220 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param221 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param222 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param224 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param226 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param227 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param228 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param236 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param237 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param238 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param240 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param246 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param247 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param248 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param250 = torch.nn.Parameter(torch.randn([2048], dtype=torch.float32, device="cuda:0"))
        self._frozen_param252 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param253 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param254 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg255_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg9_1 = self._frozen_param9
        arg10_1 = self._frozen_param10
        arg11_1 = self._frozen_param11
        arg13_1 = self._frozen_param13
        arg15_1 = self._frozen_param15
        arg16_1 = self._frozen_param16
        arg17_1 = self._frozen_param17
        arg25_1 = self._frozen_param25
        arg26_1 = self._frozen_param26
        arg27_1 = self._frozen_param27
        arg29_1 = self._frozen_param29
        arg31_1 = self._frozen_param31
        arg32_1 = self._frozen_param32
        arg33_1 = self._frozen_param33
        arg41_1 = self._frozen_param41
        arg42_1 = self._frozen_param42
        arg43_1 = self._frozen_param43
        arg45_1 = self._frozen_param45
        arg47_1 = self._frozen_param47
        arg48_1 = self._frozen_param48
        arg49_1 = self._frozen_param49
        arg57_1 = self._frozen_param57
        arg58_1 = self._frozen_param58
        arg59_1 = self._frozen_param59
        arg61_1 = self._frozen_param61
        arg63_1 = self._frozen_param63
        arg64_1 = self._frozen_param64
        arg65_1 = self._frozen_param65
        arg73_1 = self._frozen_param73
        arg74_1 = self._frozen_param74
        arg75_1 = self._frozen_param75
        arg77_1 = self._frozen_param77
        arg79_1 = self._frozen_param79
        arg80_1 = self._frozen_param80
        arg81_1 = self._frozen_param81
        arg89_1 = self._frozen_param89
        arg90_1 = self._frozen_param90
        arg91_1 = self._frozen_param91
        arg93_1 = self._frozen_param93
        arg95_1 = self._frozen_param95
        arg96_1 = self._frozen_param96
        arg97_1 = self._frozen_param97
        arg98_1 = self._frozen_param98
        arg106_1 = self._frozen_param106
        arg107_1 = self._frozen_param107
        arg108_1 = self._frozen_param108
        arg110_1 = self._frozen_param110
        arg116_1 = self._frozen_param116
        arg117_1 = self._frozen_param117
        arg118_1 = self._frozen_param118
        arg120_1 = self._frozen_param120
        arg122_1 = self._frozen_param122
        arg123_1 = self._frozen_param123
        arg124_1 = self._frozen_param124
        arg132_1 = self._frozen_param132
        arg133_1 = self._frozen_param133
        arg134_1 = self._frozen_param134
        arg136_1 = self._frozen_param136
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
        arg168_1 = self._frozen_param168
        arg169_1 = self._frozen_param169
        arg170_1 = self._frozen_param170
        arg172_1 = self._frozen_param172
        arg174_1 = self._frozen_param174
        arg175_1 = self._frozen_param175
        arg176_1 = self._frozen_param176
        arg184_1 = self._frozen_param184
        arg185_1 = self._frozen_param185
        arg186_1 = self._frozen_param186
        arg188_1 = self._frozen_param188
        arg194_1 = self._frozen_param194
        arg195_1 = self._frozen_param195
        arg196_1 = self._frozen_param196
        arg198_1 = self._frozen_param198
        arg200_1 = self._frozen_param200
        arg201_1 = self._frozen_param201
        arg202_1 = self._frozen_param202
        arg210_1 = self._frozen_param210
        arg211_1 = self._frozen_param211
        arg212_1 = self._frozen_param212
        arg214_1 = self._frozen_param214
        arg220_1 = self._frozen_param220
        arg221_1 = self._frozen_param221
        arg222_1 = self._frozen_param222
        arg224_1 = self._frozen_param224
        arg226_1 = self._frozen_param226
        arg227_1 = self._frozen_param227
        arg228_1 = self._frozen_param228
        arg236_1 = self._frozen_param236
        arg237_1 = self._frozen_param237
        arg238_1 = self._frozen_param238
        arg240_1 = self._frozen_param240
        arg246_1 = self._frozen_param246
        arg247_1 = self._frozen_param247
        arg248_1 = self._frozen_param248
        arg250_1 = self._frozen_param250
        arg252_1 = self._frozen_param252
        arg253_1 = self._frozen_param253
        arg254_1 = self._frozen_param254
        slice_1 = torch.ops.aten.slice.Tensor(arg255_1, 1, 0, 16)
        embedding = torch.ops.aten.embedding.default(arg0_1, arg255_1, 58100);  arg255_1 = None
        mul = torch.ops.aten.mul.Tensor(embedding, 22.627416997969522);  embedding = None
        iota = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        embedding_1 = torch.ops.aten.embedding.default(arg1_1, iota);  arg1_1 = iota = None
        add = torch.ops.aten.add.Tensor(mul, embedding_1);  mul = embedding_1 = None
        view = torch.ops.aten.reshape.default(add, [64, 512])
        cat_default_31 = self._frozen_param351
        cat_default_30 = self._frozen_param352
        addmm_default_15 = torch.ops.aten.addmm.default(cat_default_31, view, cat_default_30);  cat_default_31 = view = cat_default_30 = None
        split_with_sizes_default_15 = torch.ops.aten.split_with_sizes.default(addmm_default_15, [512, 512, 512], 1);  addmm_default_15 = None
        getitem_177 = split_with_sizes_default_15[0]
        getitem_178 = split_with_sizes_default_15[1]
        view_1 = torch.ops.aten.reshape.default(getitem_178, [2, 32, 512]);  getitem_178 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1 = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        getitem_179 = split_with_sizes_default_15[2];  split_with_sizes_default_15 = None
        view_4 = torch.ops.aten.reshape.default(getitem_179, [2, 32, 512]);  getitem_179 = None
        view_6 = torch.ops.aten.reshape.default(getitem_177, [2, 32, 512]);  getitem_177 = None
        view_7 = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_4 = torch.ops.aten.permute.default(view_7, [0, 2, 1, 3]);  view_7 = None
        view_8 = torch.ops.aten.reshape.default(view_6, [2, 32, -1, 64]);  view_6 = None
        permute_5 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_4, permute_5, None, False, scale = 0.125);  permute_1 = permute_4 = permute_5 = None
        getitem = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem, [0, 2, 1, 3]);  getitem = None
        view_10 = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None
        view_11 = torch.ops.aten.reshape.default(view_10, [64, 512]);  view_10 = None
        permute_7 = self._frozen_param258
        addmm_3 = torch.ops.aten.addmm.default(arg9_1, view_11, permute_7);  arg9_1 = view_11 = permute_7 = None
        view_12 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 512]);  addmm_3 = None
        add_1 = torch.ops.aten.add.Tensor(add, view_12);  add = view_12 = None
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean[0]
        getitem_5 = var_mean[1];  var_mean = None
        add_2 = torch.ops.aten.add.Tensor(getitem_4, 1e-05);  getitem_4 = None
        rsqrt = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub = torch.ops.aten.sub.Tensor(add_1, getitem_5);  add_1 = getitem_5 = None
        mul_1 = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_2 = torch.ops.aten.mul.Tensor(mul_1, arg10_1);  mul_1 = arg10_1 = None
        add_3 = torch.ops.aten.add.Tensor(mul_2, arg11_1);  mul_2 = arg11_1 = None
        view_13 = torch.ops.aten.reshape.default(add_3, [64, 512])
        permute_8 = self._frozen_param259
        addmm_4 = torch.ops.aten.addmm.default(arg13_1, view_13, permute_8);  arg13_1 = view_13 = permute_8 = None
        view_14 = torch.ops.aten.reshape.default(addmm_4, [2, 32, 2048]);  addmm_4 = None
        neg = torch.ops.aten.neg.default(view_14)
        exp = torch.ops.aten.exp.default(neg);  neg = None
        add_4 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div = torch.ops.aten.div.Tensor(view_14, add_4);  view_14 = add_4 = None
        view_15 = torch.ops.aten.reshape.default(div, [64, 2048]);  div = None
        permute_9 = self._frozen_param260
        addmm_5 = torch.ops.aten.addmm.default(arg15_1, view_15, permute_9);  arg15_1 = view_15 = permute_9 = None
        view_16 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 512]);  addmm_5 = None
        add_5 = torch.ops.aten.add.Tensor(add_3, view_16);  add_3 = view_16 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_5, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_1[0]
        getitem_7 = var_mean_1[1];  var_mean_1 = None
        add_6 = torch.ops.aten.add.Tensor(getitem_6, 1e-05);  getitem_6 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        sub_1 = torch.ops.aten.sub.Tensor(add_5, getitem_7);  add_5 = getitem_7 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, arg16_1);  mul_3 = arg16_1 = None
        add_7 = torch.ops.aten.add.Tensor(mul_4, arg17_1);  mul_4 = arg17_1 = None
        view_17 = torch.ops.aten.reshape.default(add_7, [64, 512])
        cat_default_29 = self._frozen_param353
        cat_default_28 = self._frozen_param354
        addmm_default_14 = torch.ops.aten.addmm.default(cat_default_29, view_17, cat_default_28);  cat_default_29 = view_17 = cat_default_28 = None
        split_with_sizes_default_14 = torch.ops.aten.split_with_sizes.default(addmm_default_14, [512, 512, 512], 1);  addmm_default_14 = None
        getitem_174 = split_with_sizes_default_14[0]
        getitem_175 = split_with_sizes_default_14[1]
        view_18 = torch.ops.aten.reshape.default(getitem_175, [2, 32, 512]);  getitem_175 = None
        view_19 = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11 = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None
        getitem_176 = split_with_sizes_default_14[2];  split_with_sizes_default_14 = None
        view_21 = torch.ops.aten.reshape.default(getitem_176, [2, 32, 512]);  getitem_176 = None
        view_23 = torch.ops.aten.reshape.default(getitem_174, [2, 32, 512]);  getitem_174 = None
        view_24 = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_14 = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        view_25 = torch.ops.aten.reshape.default(view_23, [2, 32, -1, 64]);  view_23 = None
        permute_15 = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_14, permute_15, None, False, scale = 0.125);  permute_11 = permute_14 = permute_15 = None
        getitem_8 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_16 = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_27 = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None
        view_28 = torch.ops.aten.reshape.default(view_27, [64, 512]);  view_27 = None
        permute_17 = self._frozen_param264
        addmm_9 = torch.ops.aten.addmm.default(arg25_1, view_28, permute_17);  arg25_1 = view_28 = permute_17 = None
        view_29 = torch.ops.aten.reshape.default(addmm_9, [2, 32, 512]);  addmm_9 = None
        add_8 = torch.ops.aten.add.Tensor(add_7, view_29);  add_7 = view_29 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_8, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_2[0]
        getitem_13 = var_mean_2[1];  var_mean_2 = None
        add_9 = torch.ops.aten.add.Tensor(getitem_12, 1e-05);  getitem_12 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        sub_2 = torch.ops.aten.sub.Tensor(add_8, getitem_13);  add_8 = getitem_13 = None
        mul_5 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_5, arg26_1);  mul_5 = arg26_1 = None
        add_10 = torch.ops.aten.add.Tensor(mul_6, arg27_1);  mul_6 = arg27_1 = None
        view_30 = torch.ops.aten.reshape.default(add_10, [64, 512])
        permute_18 = self._frozen_param265
        addmm_10 = torch.ops.aten.addmm.default(arg29_1, view_30, permute_18);  arg29_1 = view_30 = permute_18 = None
        view_31 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 2048]);  addmm_10 = None
        neg_1 = torch.ops.aten.neg.default(view_31)
        exp_1 = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_11 = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1 = torch.ops.aten.div.Tensor(view_31, add_11);  view_31 = add_11 = None
        view_32 = torch.ops.aten.reshape.default(div_1, [64, 2048]);  div_1 = None
        permute_19 = self._frozen_param266
        addmm_11 = torch.ops.aten.addmm.default(arg31_1, view_32, permute_19);  arg31_1 = view_32 = permute_19 = None
        view_33 = torch.ops.aten.reshape.default(addmm_11, [2, 32, 512]);  addmm_11 = None
        add_12 = torch.ops.aten.add.Tensor(add_10, view_33);  add_10 = view_33 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_12, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_3[0]
        getitem_15 = var_mean_3[1];  var_mean_3 = None
        add_13 = torch.ops.aten.add.Tensor(getitem_14, 1e-05);  getitem_14 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_12, getitem_15);  add_12 = getitem_15 = None
        mul_7 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_8 = torch.ops.aten.mul.Tensor(mul_7, arg32_1);  mul_7 = arg32_1 = None
        add_14 = torch.ops.aten.add.Tensor(mul_8, arg33_1);  mul_8 = arg33_1 = None
        view_34 = torch.ops.aten.reshape.default(add_14, [64, 512])
        cat_default_27 = self._frozen_param355
        cat_default_26 = self._frozen_param356
        addmm_default_13 = torch.ops.aten.addmm.default(cat_default_27, view_34, cat_default_26);  cat_default_27 = view_34 = cat_default_26 = None
        split_with_sizes_default_13 = torch.ops.aten.split_with_sizes.default(addmm_default_13, [512, 512, 512], 1);  addmm_default_13 = None
        getitem_171 = split_with_sizes_default_13[0]
        getitem_172 = split_with_sizes_default_13[1]
        view_35 = torch.ops.aten.reshape.default(getitem_172, [2, 32, 512]);  getitem_172 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 64]);  view_35 = None
        permute_21 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        getitem_173 = split_with_sizes_default_13[2];  split_with_sizes_default_13 = None
        view_38 = torch.ops.aten.reshape.default(getitem_173, [2, 32, 512]);  getitem_173 = None
        view_40 = torch.ops.aten.reshape.default(getitem_171, [2, 32, 512]);  getitem_171 = None
        view_41 = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 64]);  view_38 = None
        permute_24 = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3]);  view_41 = None
        view_42 = torch.ops.aten.reshape.default(view_40, [2, 32, -1, 64]);  view_40 = None
        permute_25 = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_21, permute_24, permute_25, None, False, scale = 0.125);  permute_21 = permute_24 = permute_25 = None
        getitem_16 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_26 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_44 = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None
        view_45 = torch.ops.aten.reshape.default(view_44, [64, 512]);  view_44 = None
        permute_27 = self._frozen_param270
        addmm_15 = torch.ops.aten.addmm.default(arg41_1, view_45, permute_27);  arg41_1 = view_45 = permute_27 = None
        view_46 = torch.ops.aten.reshape.default(addmm_15, [2, 32, 512]);  addmm_15 = None
        add_15 = torch.ops.aten.add.Tensor(add_14, view_46);  add_14 = view_46 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_15, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_4[0]
        getitem_21 = var_mean_4[1];  var_mean_4 = None
        add_16 = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_15, getitem_21);  add_15 = getitem_21 = None
        mul_9 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_10 = torch.ops.aten.mul.Tensor(mul_9, arg42_1);  mul_9 = arg42_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_10, arg43_1);  mul_10 = arg43_1 = None
        view_47 = torch.ops.aten.reshape.default(add_17, [64, 512])
        permute_28 = self._frozen_param271
        addmm_16 = torch.ops.aten.addmm.default(arg45_1, view_47, permute_28);  arg45_1 = view_47 = permute_28 = None
        view_48 = torch.ops.aten.reshape.default(addmm_16, [2, 32, 2048]);  addmm_16 = None
        neg_2 = torch.ops.aten.neg.default(view_48)
        exp_2 = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_18 = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2 = torch.ops.aten.div.Tensor(view_48, add_18);  view_48 = add_18 = None
        view_49 = torch.ops.aten.reshape.default(div_2, [64, 2048]);  div_2 = None
        permute_29 = self._frozen_param272
        addmm_17 = torch.ops.aten.addmm.default(arg47_1, view_49, permute_29);  arg47_1 = view_49 = permute_29 = None
        view_50 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 512]);  addmm_17 = None
        add_19 = torch.ops.aten.add.Tensor(add_17, view_50);  add_17 = view_50 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_5[0]
        getitem_23 = var_mean_5[1];  var_mean_5 = None
        add_20 = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        sub_5 = torch.ops.aten.sub.Tensor(add_19, getitem_23);  add_19 = getitem_23 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, arg48_1);  mul_11 = arg48_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_12, arg49_1);  mul_12 = arg49_1 = None
        view_51 = torch.ops.aten.reshape.default(add_21, [64, 512])
        cat_default_25 = self._frozen_param357
        cat_default_24 = self._frozen_param358
        addmm_default_12 = torch.ops.aten.addmm.default(cat_default_25, view_51, cat_default_24);  cat_default_25 = view_51 = cat_default_24 = None
        split_with_sizes_default_12 = torch.ops.aten.split_with_sizes.default(addmm_default_12, [512, 512, 512], 1);  addmm_default_12 = None
        getitem_168 = split_with_sizes_default_12[0]
        getitem_169 = split_with_sizes_default_12[1]
        view_52 = torch.ops.aten.reshape.default(getitem_169, [2, 32, 512]);  getitem_169 = None
        view_53 = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 64]);  view_52 = None
        permute_31 = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        getitem_170 = split_with_sizes_default_12[2];  split_with_sizes_default_12 = None
        view_55 = torch.ops.aten.reshape.default(getitem_170, [2, 32, 512]);  getitem_170 = None
        view_57 = torch.ops.aten.reshape.default(getitem_168, [2, 32, 512]);  getitem_168 = None
        view_58 = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 64]);  view_55 = None
        permute_34 = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None
        view_59 = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 64]);  view_57 = None
        permute_35 = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_31, permute_34, permute_35, None, False, scale = 0.125);  permute_31 = permute_34 = permute_35 = None
        getitem_24 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_36 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_61 = torch.ops.aten.reshape.default(permute_36, [2, 32, -1]);  permute_36 = None
        view_62 = torch.ops.aten.reshape.default(view_61, [64, 512]);  view_61 = None
        permute_37 = self._frozen_param276
        addmm_21 = torch.ops.aten.addmm.default(arg57_1, view_62, permute_37);  arg57_1 = view_62 = permute_37 = None
        view_63 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 512]);  addmm_21 = None
        add_22 = torch.ops.aten.add.Tensor(add_21, view_63);  add_21 = view_63 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_6[0]
        getitem_29 = var_mean_6[1];  var_mean_6 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_6 = torch.ops.aten.sub.Tensor(add_22, getitem_29);  add_22 = getitem_29 = None
        mul_13 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_13, arg58_1);  mul_13 = arg58_1 = None
        add_24 = torch.ops.aten.add.Tensor(mul_14, arg59_1);  mul_14 = arg59_1 = None
        view_64 = torch.ops.aten.reshape.default(add_24, [64, 512])
        permute_38 = self._frozen_param277
        addmm_22 = torch.ops.aten.addmm.default(arg61_1, view_64, permute_38);  arg61_1 = view_64 = permute_38 = None
        view_65 = torch.ops.aten.reshape.default(addmm_22, [2, 32, 2048]);  addmm_22 = None
        neg_3 = torch.ops.aten.neg.default(view_65)
        exp_3 = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_25 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(view_65, add_25);  view_65 = add_25 = None
        view_66 = torch.ops.aten.reshape.default(div_3, [64, 2048]);  div_3 = None
        permute_39 = self._frozen_param278
        addmm_23 = torch.ops.aten.addmm.default(arg63_1, view_66, permute_39);  arg63_1 = view_66 = permute_39 = None
        view_67 = torch.ops.aten.reshape.default(addmm_23, [2, 32, 512]);  addmm_23 = None
        add_26 = torch.ops.aten.add.Tensor(add_24, view_67);  add_24 = view_67 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_26, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_7[0]
        getitem_31 = var_mean_7[1];  var_mean_7 = None
        add_27 = torch.ops.aten.add.Tensor(getitem_30, 1e-05);  getitem_30 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_26, getitem_31);  add_26 = getitem_31 = None
        mul_15 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_16 = torch.ops.aten.mul.Tensor(mul_15, arg64_1);  mul_15 = arg64_1 = None
        add_28 = torch.ops.aten.add.Tensor(mul_16, arg65_1);  mul_16 = arg65_1 = None
        view_68 = torch.ops.aten.reshape.default(add_28, [64, 512])
        cat_default_23 = self._frozen_param359
        cat_default_22 = self._frozen_param360
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view_68, cat_default_22);  cat_default_23 = view_68 = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [512, 512, 512], 1);  addmm_default_11 = None
        getitem_165 = split_with_sizes_default_11[0]
        getitem_166 = split_with_sizes_default_11[1]
        view_69 = torch.ops.aten.reshape.default(getitem_166, [2, 32, 512]);  getitem_166 = None
        view_70 = torch.ops.aten.reshape.default(view_69, [2, 32, -1, 64]);  view_69 = None
        permute_41 = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        getitem_167 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_72 = torch.ops.aten.reshape.default(getitem_167, [2, 32, 512]);  getitem_167 = None
        view_74 = torch.ops.aten.reshape.default(getitem_165, [2, 32, 512]);  getitem_165 = None
        view_75 = torch.ops.aten.reshape.default(view_72, [2, 32, -1, 64]);  view_72 = None
        permute_44 = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None
        view_76 = torch.ops.aten.reshape.default(view_74, [2, 32, -1, 64]);  view_74 = None
        permute_45 = torch.ops.aten.permute.default(view_76, [0, 2, 1, 3]);  view_76 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_41, permute_44, permute_45, None, False, scale = 0.125);  permute_41 = permute_44 = permute_45 = None
        getitem_32 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_46 = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None
        view_78 = torch.ops.aten.reshape.default(permute_46, [2, 32, -1]);  permute_46 = None
        view_79 = torch.ops.aten.reshape.default(view_78, [64, 512]);  view_78 = None
        permute_47 = self._frozen_param282
        addmm_27 = torch.ops.aten.addmm.default(arg73_1, view_79, permute_47);  arg73_1 = view_79 = permute_47 = None
        view_80 = torch.ops.aten.reshape.default(addmm_27, [2, 32, 512]);  addmm_27 = None
        add_29 = torch.ops.aten.add.Tensor(add_28, view_80);  add_28 = view_80 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_8[0]
        getitem_37 = var_mean_8[1];  var_mean_8 = None
        add_30 = torch.ops.aten.add.Tensor(getitem_36, 1e-05);  getitem_36 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_29, getitem_37);  add_29 = getitem_37 = None
        mul_17 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_18 = torch.ops.aten.mul.Tensor(mul_17, arg74_1);  mul_17 = arg74_1 = None
        add_31 = torch.ops.aten.add.Tensor(mul_18, arg75_1);  mul_18 = arg75_1 = None
        view_81 = torch.ops.aten.reshape.default(add_31, [64, 512])
        permute_48 = self._frozen_param283
        addmm_28 = torch.ops.aten.addmm.default(arg77_1, view_81, permute_48);  arg77_1 = view_81 = permute_48 = None
        view_82 = torch.ops.aten.reshape.default(addmm_28, [2, 32, 2048]);  addmm_28 = None
        neg_4 = torch.ops.aten.neg.default(view_82)
        exp_4 = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_32 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(view_82, add_32);  view_82 = add_32 = None
        view_83 = torch.ops.aten.reshape.default(div_4, [64, 2048]);  div_4 = None
        permute_49 = self._frozen_param284
        addmm_29 = torch.ops.aten.addmm.default(arg79_1, view_83, permute_49);  arg79_1 = view_83 = permute_49 = None
        view_84 = torch.ops.aten.reshape.default(addmm_29, [2, 32, 512]);  addmm_29 = None
        add_33 = torch.ops.aten.add.Tensor(add_31, view_84);  add_31 = view_84 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_33, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_9[0]
        getitem_39 = var_mean_9[1];  var_mean_9 = None
        add_34 = torch.ops.aten.add.Tensor(getitem_38, 1e-05);  getitem_38 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        sub_9 = torch.ops.aten.sub.Tensor(add_33, getitem_39);  add_33 = getitem_39 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, arg80_1);  mul_19 = arg80_1 = None
        add_35 = torch.ops.aten.add.Tensor(mul_20, arg81_1);  mul_20 = arg81_1 = None
        view_85 = torch.ops.aten.reshape.default(add_35, [64, 512])
        cat_default_21 = self._frozen_param361
        cat_default_20 = self._frozen_param362
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_85, cat_default_20);  cat_default_21 = view_85 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [512, 512, 512], 1);  addmm_default_10 = None
        getitem_162 = split_with_sizes_default_10[0]
        getitem_163 = split_with_sizes_default_10[1]
        view_86 = torch.ops.aten.reshape.default(getitem_163, [2, 32, 512]);  getitem_163 = None
        view_87 = torch.ops.aten.reshape.default(view_86, [2, 32, -1, 64]);  view_86 = None
        permute_51 = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None
        getitem_164 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_89 = torch.ops.aten.reshape.default(getitem_164, [2, 32, 512]);  getitem_164 = None
        view_91 = torch.ops.aten.reshape.default(getitem_162, [2, 32, 512]);  getitem_162 = None
        view_92 = torch.ops.aten.reshape.default(view_89, [2, 32, -1, 64]);  view_89 = None
        permute_54 = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        view_93 = torch.ops.aten.reshape.default(view_91, [2, 32, -1, 64]);  view_91 = None
        permute_55 = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_51, permute_54, permute_55, None, False, scale = 0.125);  permute_51 = permute_54 = permute_55 = None
        getitem_40 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_56 = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_95 = torch.ops.aten.reshape.default(permute_56, [2, 32, -1]);  permute_56 = None
        view_96 = torch.ops.aten.reshape.default(view_95, [64, 512]);  view_95 = None
        permute_57 = self._frozen_param288
        addmm_33 = torch.ops.aten.addmm.default(arg89_1, view_96, permute_57);  arg89_1 = view_96 = permute_57 = None
        view_97 = torch.ops.aten.reshape.default(addmm_33, [2, 32, 512]);  addmm_33 = None
        add_36 = torch.ops.aten.add.Tensor(add_35, view_97);  add_35 = view_97 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_36, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_10[0]
        getitem_45 = var_mean_10[1];  var_mean_10 = None
        add_37 = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        sub_10 = torch.ops.aten.sub.Tensor(add_36, getitem_45);  add_36 = getitem_45 = None
        mul_21 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_22 = torch.ops.aten.mul.Tensor(mul_21, arg90_1);  mul_21 = arg90_1 = None
        add_38 = torch.ops.aten.add.Tensor(mul_22, arg91_1);  mul_22 = arg91_1 = None
        view_98 = torch.ops.aten.reshape.default(add_38, [64, 512])
        permute_58 = self._frozen_param289
        addmm_34 = torch.ops.aten.addmm.default(arg93_1, view_98, permute_58);  arg93_1 = view_98 = permute_58 = None
        view_99 = torch.ops.aten.reshape.default(addmm_34, [2, 32, 2048]);  addmm_34 = None
        neg_5 = torch.ops.aten.neg.default(view_99)
        exp_5 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_39 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(view_99, add_39);  view_99 = add_39 = None
        view_100 = torch.ops.aten.reshape.default(div_5, [64, 2048]);  div_5 = None
        permute_59 = self._frozen_param290
        addmm_35 = torch.ops.aten.addmm.default(arg95_1, view_100, permute_59);  arg95_1 = view_100 = permute_59 = None
        view_101 = torch.ops.aten.reshape.default(addmm_35, [2, 32, 512]);  addmm_35 = None
        add_40 = torch.ops.aten.add.Tensor(add_38, view_101);  add_38 = view_101 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_40, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_11[0]
        getitem_47 = var_mean_11[1];  var_mean_11 = None
        add_41 = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_40, getitem_47);  add_40 = getitem_47 = None
        mul_23 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_24 = torch.ops.aten.mul.Tensor(mul_23, arg96_1);  mul_23 = arg96_1 = None
        add_42 = torch.ops.aten.add.Tensor(mul_24, arg97_1);  mul_24 = arg97_1 = None
        embedding_2 = torch.ops.aten.embedding.default(arg0_1, slice_1, 58100);  arg0_1 = slice_1 = None
        mul_25 = torch.ops.aten.mul.Tensor(embedding_2, 22.627416997969522);  embedding_2 = None
        iota_1 = torch.ops.prims.iota.default(16, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        embedding_3 = torch.ops.aten.embedding.default(arg98_1, iota_1);  arg98_1 = iota_1 = None
        add_44 = torch.ops.aten.add.Tensor(mul_25, embedding_3);  mul_25 = embedding_3 = None
        view_102 = torch.ops.aten.reshape.default(add_44, [32, 512])
        cat_default_19 = self._frozen_param363
        cat_default_18 = self._frozen_param364
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_102, cat_default_18);  cat_default_19 = view_102 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [512, 512, 512], 1);  addmm_default_9 = None
        getitem_159 = split_with_sizes_default_9[0]
        getitem_160 = split_with_sizes_default_9[1]
        view_103 = torch.ops.aten.reshape.default(getitem_160, [2, 16, 512]);  getitem_160 = None
        view_104 = torch.ops.aten.reshape.default(view_103, [2, 16, -1, 64]);  view_103 = None
        permute_61 = torch.ops.aten.permute.default(view_104, [0, 2, 1, 3]);  view_104 = None
        getitem_161 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_106 = torch.ops.aten.reshape.default(getitem_161, [2, 16, 512]);  getitem_161 = None
        view_108 = torch.ops.aten.reshape.default(getitem_159, [2, 16, 512]);  getitem_159 = None
        view_109 = torch.ops.aten.reshape.default(view_106, [2, 16, -1, 64]);  view_106 = None
        permute_64 = torch.ops.aten.permute.default(view_109, [0, 2, 1, 3]);  view_109 = None
        view_110 = torch.ops.aten.reshape.default(view_108, [2, 16, -1, 64]);  view_108 = None
        permute_65 = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_61, permute_64, permute_65, None, False, 0.0, True, scale = 0.125);  permute_61 = permute_64 = permute_65 = None
        getitem_48 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_66 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_112 = torch.ops.aten.reshape.default(permute_66, [2, 16, -1]);  permute_66 = None
        view_113 = torch.ops.aten.reshape.default(view_112, [32, 512]);  view_112 = None
        permute_67 = self._frozen_param294
        addmm_39 = torch.ops.aten.addmm.default(arg106_1, view_113, permute_67);  arg106_1 = view_113 = permute_67 = None
        view_114 = torch.ops.aten.reshape.default(addmm_39, [2, 16, 512]);  addmm_39 = None
        add_45 = torch.ops.aten.add.Tensor(add_44, view_114);  add_44 = view_114 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_52 = var_mean_12[0]
        getitem_53 = var_mean_12[1];  var_mean_12 = None
        add_46 = torch.ops.aten.add.Tensor(getitem_52, 1e-05);  getitem_52 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_45, getitem_53);  add_45 = getitem_53 = None
        mul_26 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_27 = torch.ops.aten.mul.Tensor(mul_26, arg107_1);  mul_26 = arg107_1 = None
        add_47 = torch.ops.aten.add.Tensor(mul_27, arg108_1);  mul_27 = arg108_1 = None
        view_115 = torch.ops.aten.reshape.default(add_47, [32, 512])
        permute_68 = self._frozen_param295
        addmm_40 = torch.ops.aten.addmm.default(arg110_1, view_115, permute_68);  arg110_1 = view_115 = permute_68 = None
        view_116 = torch.ops.aten.reshape.default(addmm_40, [2, 16, 512]);  addmm_40 = None
        view_117 = torch.ops.aten.reshape.default(view_116, [2, 16, -1, 64]);  view_116 = None
        permute_69 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None
        view_118 = torch.ops.aten.reshape.default(add_42, [64, 512]);  add_42 = None
        cat_default_1 = self._frozen_param365
        permute_75 = self._frozen_param298
        permute_76 = self._frozen_param299
        permute_77 = self._frozen_param300
        cat_default_17 = self._frozen_param366
        cat_default_16 = self._frozen_param367
        permute_85 = self._frozen_param304
        permute_86 = self._frozen_param305
        cat_default_3 = self._frozen_param368
        permute_93 = self._frozen_param308
        permute_94 = self._frozen_param309
        permute_95 = self._frozen_param310
        cat_default_15 = self._frozen_param369
        cat_default_14 = self._frozen_param370
        permute_103 = self._frozen_param314
        permute_104 = self._frozen_param315
        cat_default_7 = self._frozen_param371
        permute_111 = self._frozen_param318
        permute_112 = self._frozen_param319
        permute_113 = self._frozen_param320
        cat_default_13 = self._frozen_param372
        cat_default_12 = self._frozen_param373
        permute_121 = self._frozen_param324
        permute_122 = self._frozen_param325
        cat_default_9 = self._frozen_param374
        permute_129 = self._frozen_param328
        permute_130 = self._frozen_param329
        permute_131 = self._frozen_param330
        cat_default_11 = self._frozen_param375
        cat_default_10 = self._frozen_param376
        permute_139 = self._frozen_param334
        permute_140 = self._frozen_param335
        cat_default_8 = self._frozen_param377
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_118, cat_default_8);  cat_default_9 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [512, 512, 512], 1);  addmm_default_4 = None
        getitem_144 = split_with_sizes_default_4[0]
        getitem_145 = split_with_sizes_default_4[1]
        view_209 = torch.ops.aten.reshape.default(getitem_145, [2, 32, 512]);  getitem_145 = None
        view_212 = torch.ops.aten.reshape.default(view_209, [2, 32, -1, 64]);  view_209 = None
        permute_126 = torch.ops.aten.permute.default(view_212, [0, 2, 1, 3]);  view_212 = None
        getitem_146 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_211 = torch.ops.aten.reshape.default(getitem_146, [2, 32, 512]);  getitem_146 = None
        view_213 = torch.ops.aten.reshape.default(view_211, [2, 32, -1, 64]);  view_211 = None
        permute_127 = torch.ops.aten.permute.default(view_213, [0, 2, 1, 3]);  view_213 = None
        view_239 = torch.ops.aten.reshape.default(getitem_144, [2, 32, 512]);  getitem_144 = None
        cat_default_6 = self._frozen_param378
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_118, cat_default_6);  cat_default_7 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [512, 512, 512], 1);  addmm_default_3 = None
        getitem_141 = split_with_sizes_default_3[0]
        getitem_142 = split_with_sizes_default_3[1]
        view_179 = torch.ops.aten.reshape.default(getitem_142, [2, 32, 512]);  getitem_142 = None
        view_182 = torch.ops.aten.reshape.default(view_179, [2, 32, -1, 64]);  view_179 = None
        permute_108 = torch.ops.aten.permute.default(view_182, [0, 2, 1, 3]);  view_182 = None
        getitem_143 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_181 = torch.ops.aten.reshape.default(getitem_143, [2, 32, 512]);  getitem_143 = None
        view_183 = torch.ops.aten.reshape.default(view_181, [2, 32, -1, 64]);  view_181 = None
        permute_109 = torch.ops.aten.permute.default(view_183, [0, 2, 1, 3]);  view_183 = None
        view_241 = torch.ops.aten.reshape.default(getitem_141, [2, 32, 512]);  getitem_141 = None
        view_242 = torch.ops.aten.reshape.default(view_239, [2, 32, -1, 64]);  view_239 = None
        permute_144 = torch.ops.aten.permute.default(view_242, [0, 2, 1, 3]);  view_242 = None
        view_243 = torch.ops.aten.reshape.default(view_241, [2, 32, -1, 64]);  view_241 = None
        permute_145 = torch.ops.aten.permute.default(view_243, [0, 2, 1, 3]);  view_243 = None
        permute_147 = self._frozen_param338
        permute_148 = self._frozen_param339
        permute_149 = self._frozen_param340
        cat_default_5 = self._frozen_param379
        cat_default_4 = self._frozen_param380
        permute_157 = self._frozen_param344
        permute_158 = self._frozen_param345
        cat_default_2 = self._frozen_param381
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_118, cat_default_2);  cat_default_3 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [512, 512, 512], 1);  addmm_default_1 = None
        getitem_135 = split_with_sizes_default_1[0]
        getitem_136 = split_with_sizes_default_1[1]
        view_149 = torch.ops.aten.reshape.default(getitem_136, [2, 32, 512]);  getitem_136 = None
        view_152 = torch.ops.aten.reshape.default(view_149, [2, 32, -1, 64]);  view_149 = None
        permute_90 = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        getitem_137 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_151 = torch.ops.aten.reshape.default(getitem_137, [2, 32, 512]);  getitem_137 = None
        view_153 = torch.ops.aten.reshape.default(view_151, [2, 32, -1, 64]);  view_151 = None
        permute_91 = torch.ops.aten.permute.default(view_153, [0, 2, 1, 3]);  view_153 = None
        view_269 = torch.ops.aten.reshape.default(getitem_135, [2, 32, 512]);  getitem_135 = None
        cat_default = self._frozen_param382
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_118, cat_default);  cat_default_1 = view_118 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [512, 512, 512], 1);  addmm_default = None
        getitem_132 = split_with_sizes_default[0]
        getitem_133 = split_with_sizes_default[1]
        view_119 = torch.ops.aten.reshape.default(getitem_133, [2, 32, 512]);  getitem_133 = None
        view_122 = torch.ops.aten.reshape.default(view_119, [2, 32, -1, 64]);  view_119 = None
        permute_72 = torch.ops.aten.permute.default(view_122, [0, 2, 1, 3]);  view_122 = None
        getitem_134 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_121 = torch.ops.aten.reshape.default(getitem_134, [2, 32, 512]);  getitem_134 = None
        view_123 = torch.ops.aten.reshape.default(view_121, [2, 32, -1, 64]);  view_121 = None
        permute_73 = torch.ops.aten.permute.default(view_123, [0, 2, 1, 3]);  view_123 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_69, permute_72, permute_73, None, False, scale = 0.125);  permute_69 = permute_72 = permute_73 = None
        getitem_54 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_74 = torch.ops.aten.permute.default(getitem_54, [0, 2, 1, 3]);  getitem_54 = None
        view_125 = torch.ops.aten.reshape.default(permute_74, [2, 16, -1]);  permute_74 = None
        view_126 = torch.ops.aten.reshape.default(view_125, [32, 512]);  view_125 = None
        addmm_43 = torch.ops.aten.addmm.default(arg116_1, view_126, permute_75);  arg116_1 = view_126 = permute_75 = None
        view_127 = torch.ops.aten.reshape.default(addmm_43, [2, 16, 512]);  addmm_43 = None
        add_48 = torch.ops.aten.add.Tensor(add_47, view_127);  add_47 = view_127 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_48, [2], correction = 0, keepdim = True)
        getitem_58 = var_mean_13[0]
        add_49 = torch.ops.aten.add.Tensor(getitem_58, 1e-05);  getitem_58 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        getitem_59 = var_mean_13[1];  var_mean_13 = None
        sub_13 = torch.ops.aten.sub.Tensor(add_48, getitem_59);  add_48 = getitem_59 = None
        mul_28 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_29 = torch.ops.aten.mul.Tensor(mul_28, arg117_1);  mul_28 = arg117_1 = None
        add_50 = torch.ops.aten.add.Tensor(mul_29, arg118_1);  mul_29 = arg118_1 = None
        view_128 = torch.ops.aten.reshape.default(add_50, [32, 512])
        addmm_44 = torch.ops.aten.addmm.default(arg120_1, view_128, permute_76);  arg120_1 = view_128 = permute_76 = None
        view_129 = torch.ops.aten.reshape.default(addmm_44, [2, 16, 2048]);  addmm_44 = None
        neg_6 = torch.ops.aten.neg.default(view_129)
        exp_6 = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_51 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(view_129, add_51);  view_129 = add_51 = None
        view_130 = torch.ops.aten.reshape.default(div_6, [32, 2048]);  div_6 = None
        addmm_45 = torch.ops.aten.addmm.default(arg122_1, view_130, permute_77);  arg122_1 = view_130 = permute_77 = None
        view_131 = torch.ops.aten.reshape.default(addmm_45, [2, 16, 512]);  addmm_45 = None
        add_52 = torch.ops.aten.add.Tensor(add_50, view_131);  add_50 = view_131 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_60 = var_mean_14[0]
        add_53 = torch.ops.aten.add.Tensor(getitem_60, 1e-05);  getitem_60 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        getitem_61 = var_mean_14[1];  var_mean_14 = None
        sub_14 = torch.ops.aten.sub.Tensor(add_52, getitem_61);  add_52 = getitem_61 = None
        mul_30 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_30, arg123_1);  mul_30 = arg123_1 = None
        add_54 = torch.ops.aten.add.Tensor(mul_31, arg124_1);  mul_31 = arg124_1 = None
        view_132 = torch.ops.aten.reshape.default(add_54, [32, 512])
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_132, cat_default_16);  cat_default_17 = view_132 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [512, 512, 512], 1);  addmm_default_8 = None
        getitem_156 = split_with_sizes_default_8[0]
        view_138 = torch.ops.aten.reshape.default(getitem_156, [2, 16, 512]);  getitem_156 = None
        view_140 = torch.ops.aten.reshape.default(view_138, [2, 16, -1, 64]);  view_138 = None
        permute_83 = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None
        getitem_157 = split_with_sizes_default_8[1]
        view_133 = torch.ops.aten.reshape.default(getitem_157, [2, 16, 512]);  getitem_157 = None
        view_134 = torch.ops.aten.reshape.default(view_133, [2, 16, -1, 64]);  view_133 = None
        permute_79 = torch.ops.aten.permute.default(view_134, [0, 2, 1, 3]);  view_134 = None
        getitem_158 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_136 = torch.ops.aten.reshape.default(getitem_158, [2, 16, 512]);  getitem_158 = None
        view_139 = torch.ops.aten.reshape.default(view_136, [2, 16, -1, 64]);  view_136 = None
        permute_82 = torch.ops.aten.permute.default(view_139, [0, 2, 1, 3]);  view_139 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_79, permute_82, permute_83, None, False, 0.0, True, scale = 0.125);  permute_79 = permute_82 = permute_83 = None
        getitem_62 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_84 = torch.ops.aten.permute.default(getitem_62, [0, 2, 1, 3]);  getitem_62 = None
        view_142 = torch.ops.aten.reshape.default(permute_84, [2, 16, -1]);  permute_84 = None
        view_143 = torch.ops.aten.reshape.default(view_142, [32, 512]);  view_142 = None
        addmm_49 = torch.ops.aten.addmm.default(arg132_1, view_143, permute_85);  arg132_1 = view_143 = permute_85 = None
        view_144 = torch.ops.aten.reshape.default(addmm_49, [2, 16, 512]);  addmm_49 = None
        add_55 = torch.ops.aten.add.Tensor(add_54, view_144);  add_54 = view_144 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_55, [2], correction = 0, keepdim = True)
        getitem_66 = var_mean_15[0]
        add_56 = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        getitem_67 = var_mean_15[1];  var_mean_15 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_55, getitem_67);  add_55 = getitem_67 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg133_1);  mul_32 = arg133_1 = None
        add_57 = torch.ops.aten.add.Tensor(mul_33, arg134_1);  mul_33 = arg134_1 = None
        view_145 = torch.ops.aten.reshape.default(add_57, [32, 512])
        addmm_50 = torch.ops.aten.addmm.default(arg136_1, view_145, permute_86);  arg136_1 = view_145 = permute_86 = None
        view_146 = torch.ops.aten.reshape.default(addmm_50, [2, 16, 512]);  addmm_50 = None
        view_147 = torch.ops.aten.reshape.default(view_146, [2, 16, -1, 64]);  view_146 = None
        permute_87 = torch.ops.aten.permute.default(view_147, [0, 2, 1, 3]);  view_147 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_87, permute_90, permute_91, None, False, scale = 0.125);  permute_87 = permute_90 = permute_91 = None
        getitem_68 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_92 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        view_155 = torch.ops.aten.reshape.default(permute_92, [2, 16, -1]);  permute_92 = None
        view_156 = torch.ops.aten.reshape.default(view_155, [32, 512]);  view_155 = None
        addmm_53 = torch.ops.aten.addmm.default(arg142_1, view_156, permute_93);  arg142_1 = view_156 = permute_93 = None
        view_157 = torch.ops.aten.reshape.default(addmm_53, [2, 16, 512]);  addmm_53 = None
        add_58 = torch.ops.aten.add.Tensor(add_57, view_157);  add_57 = view_157 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_58, [2], correction = 0, keepdim = True)
        getitem_72 = var_mean_16[0]
        add_59 = torch.ops.aten.add.Tensor(getitem_72, 1e-05);  getitem_72 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        getitem_73 = var_mean_16[1];  var_mean_16 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_58, getitem_73);  add_58 = getitem_73 = None
        mul_34 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_34, arg143_1);  mul_34 = arg143_1 = None
        add_60 = torch.ops.aten.add.Tensor(mul_35, arg144_1);  mul_35 = arg144_1 = None
        view_158 = torch.ops.aten.reshape.default(add_60, [32, 512])
        addmm_54 = torch.ops.aten.addmm.default(arg146_1, view_158, permute_94);  arg146_1 = view_158 = permute_94 = None
        view_159 = torch.ops.aten.reshape.default(addmm_54, [2, 16, 2048]);  addmm_54 = None
        neg_7 = torch.ops.aten.neg.default(view_159)
        exp_7 = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_61 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(view_159, add_61);  view_159 = add_61 = None
        view_160 = torch.ops.aten.reshape.default(div_7, [32, 2048]);  div_7 = None
        addmm_55 = torch.ops.aten.addmm.default(arg148_1, view_160, permute_95);  arg148_1 = view_160 = permute_95 = None
        view_161 = torch.ops.aten.reshape.default(addmm_55, [2, 16, 512]);  addmm_55 = None
        add_62 = torch.ops.aten.add.Tensor(add_60, view_161);  add_60 = view_161 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_74 = var_mean_17[0]
        add_63 = torch.ops.aten.add.Tensor(getitem_74, 1e-05);  getitem_74 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        getitem_75 = var_mean_17[1];  var_mean_17 = None
        sub_17 = torch.ops.aten.sub.Tensor(add_62, getitem_75);  add_62 = getitem_75 = None
        mul_36 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_37 = torch.ops.aten.mul.Tensor(mul_36, arg149_1);  mul_36 = arg149_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_37, arg150_1);  mul_37 = arg150_1 = None
        view_162 = torch.ops.aten.reshape.default(add_64, [32, 512])
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_162, cat_default_14);  cat_default_15 = view_162 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [512, 512, 512], 1);  addmm_default_7 = None
        getitem_153 = split_with_sizes_default_7[0]
        view_168 = torch.ops.aten.reshape.default(getitem_153, [2, 16, 512]);  getitem_153 = None
        view_170 = torch.ops.aten.reshape.default(view_168, [2, 16, -1, 64]);  view_168 = None
        permute_101 = torch.ops.aten.permute.default(view_170, [0, 2, 1, 3]);  view_170 = None
        getitem_154 = split_with_sizes_default_7[1]
        view_163 = torch.ops.aten.reshape.default(getitem_154, [2, 16, 512]);  getitem_154 = None
        view_164 = torch.ops.aten.reshape.default(view_163, [2, 16, -1, 64]);  view_163 = None
        permute_97 = torch.ops.aten.permute.default(view_164, [0, 2, 1, 3]);  view_164 = None
        getitem_155 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_166 = torch.ops.aten.reshape.default(getitem_155, [2, 16, 512]);  getitem_155 = None
        view_169 = torch.ops.aten.reshape.default(view_166, [2, 16, -1, 64]);  view_166 = None
        permute_100 = torch.ops.aten.permute.default(view_169, [0, 2, 1, 3]);  view_169 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_97, permute_100, permute_101, None, False, 0.0, True, scale = 0.125);  permute_97 = permute_100 = permute_101 = None
        getitem_76 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_102 = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None
        view_172 = torch.ops.aten.reshape.default(permute_102, [2, 16, -1]);  permute_102 = None
        view_173 = torch.ops.aten.reshape.default(view_172, [32, 512]);  view_172 = None
        addmm_59 = torch.ops.aten.addmm.default(arg158_1, view_173, permute_103);  arg158_1 = view_173 = permute_103 = None
        view_174 = torch.ops.aten.reshape.default(addmm_59, [2, 16, 512]);  addmm_59 = None
        add_65 = torch.ops.aten.add.Tensor(add_64, view_174);  add_64 = view_174 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_65, [2], correction = 0, keepdim = True)
        getitem_80 = var_mean_18[0]
        add_66 = torch.ops.aten.add.Tensor(getitem_80, 1e-05);  getitem_80 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        getitem_81 = var_mean_18[1];  var_mean_18 = None
        sub_18 = torch.ops.aten.sub.Tensor(add_65, getitem_81);  add_65 = getitem_81 = None
        mul_38 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_38, arg159_1);  mul_38 = arg159_1 = None
        add_67 = torch.ops.aten.add.Tensor(mul_39, arg160_1);  mul_39 = arg160_1 = None
        view_175 = torch.ops.aten.reshape.default(add_67, [32, 512])
        addmm_60 = torch.ops.aten.addmm.default(arg162_1, view_175, permute_104);  arg162_1 = view_175 = permute_104 = None
        view_176 = torch.ops.aten.reshape.default(addmm_60, [2, 16, 512]);  addmm_60 = None
        view_177 = torch.ops.aten.reshape.default(view_176, [2, 16, -1, 64]);  view_176 = None
        permute_105 = torch.ops.aten.permute.default(view_177, [0, 2, 1, 3]);  view_177 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_105, permute_108, permute_109, None, False, scale = 0.125);  permute_105 = permute_108 = permute_109 = None
        getitem_82 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_110 = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_185 = torch.ops.aten.reshape.default(permute_110, [2, 16, -1]);  permute_110 = None
        view_186 = torch.ops.aten.reshape.default(view_185, [32, 512]);  view_185 = None
        addmm_63 = torch.ops.aten.addmm.default(arg168_1, view_186, permute_111);  arg168_1 = view_186 = permute_111 = None
        view_187 = torch.ops.aten.reshape.default(addmm_63, [2, 16, 512]);  addmm_63 = None
        add_68 = torch.ops.aten.add.Tensor(add_67, view_187);  add_67 = view_187 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_68, [2], correction = 0, keepdim = True)
        getitem_86 = var_mean_19[0]
        add_69 = torch.ops.aten.add.Tensor(getitem_86, 1e-05);  getitem_86 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        getitem_87 = var_mean_19[1];  var_mean_19 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_68, getitem_87);  add_68 = getitem_87 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg169_1);  mul_40 = arg169_1 = None
        add_70 = torch.ops.aten.add.Tensor(mul_41, arg170_1);  mul_41 = arg170_1 = None
        view_188 = torch.ops.aten.reshape.default(add_70, [32, 512])
        addmm_64 = torch.ops.aten.addmm.default(arg172_1, view_188, permute_112);  arg172_1 = view_188 = permute_112 = None
        view_189 = torch.ops.aten.reshape.default(addmm_64, [2, 16, 2048]);  addmm_64 = None
        neg_8 = torch.ops.aten.neg.default(view_189)
        exp_8 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_71 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(view_189, add_71);  view_189 = add_71 = None
        view_190 = torch.ops.aten.reshape.default(div_8, [32, 2048]);  div_8 = None
        addmm_65 = torch.ops.aten.addmm.default(arg174_1, view_190, permute_113);  arg174_1 = view_190 = permute_113 = None
        view_191 = torch.ops.aten.reshape.default(addmm_65, [2, 16, 512]);  addmm_65 = None
        add_72 = torch.ops.aten.add.Tensor(add_70, view_191);  add_70 = view_191 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_72, [2], correction = 0, keepdim = True)
        getitem_88 = var_mean_20[0]
        add_73 = torch.ops.aten.add.Tensor(getitem_88, 1e-05);  getitem_88 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        getitem_89 = var_mean_20[1];  var_mean_20 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_72, getitem_89);  add_72 = getitem_89 = None
        mul_42 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_43 = torch.ops.aten.mul.Tensor(mul_42, arg175_1);  mul_42 = arg175_1 = None
        add_74 = torch.ops.aten.add.Tensor(mul_43, arg176_1);  mul_43 = arg176_1 = None
        view_192 = torch.ops.aten.reshape.default(add_74, [32, 512])
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_192, cat_default_12);  cat_default_13 = view_192 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [512, 512, 512], 1);  addmm_default_6 = None
        getitem_150 = split_with_sizes_default_6[0]
        view_198 = torch.ops.aten.reshape.default(getitem_150, [2, 16, 512]);  getitem_150 = None
        view_200 = torch.ops.aten.reshape.default(view_198, [2, 16, -1, 64]);  view_198 = None
        permute_119 = torch.ops.aten.permute.default(view_200, [0, 2, 1, 3]);  view_200 = None
        getitem_151 = split_with_sizes_default_6[1]
        view_193 = torch.ops.aten.reshape.default(getitem_151, [2, 16, 512]);  getitem_151 = None
        view_194 = torch.ops.aten.reshape.default(view_193, [2, 16, -1, 64]);  view_193 = None
        permute_115 = torch.ops.aten.permute.default(view_194, [0, 2, 1, 3]);  view_194 = None
        getitem_152 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_196 = torch.ops.aten.reshape.default(getitem_152, [2, 16, 512]);  getitem_152 = None
        view_199 = torch.ops.aten.reshape.default(view_196, [2, 16, -1, 64]);  view_196 = None
        permute_118 = torch.ops.aten.permute.default(view_199, [0, 2, 1, 3]);  view_199 = None
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_115, permute_118, permute_119, None, False, 0.0, True, scale = 0.125);  permute_115 = permute_118 = permute_119 = None
        getitem_90 = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None
        permute_120 = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_202 = torch.ops.aten.reshape.default(permute_120, [2, 16, -1]);  permute_120 = None
        view_203 = torch.ops.aten.reshape.default(view_202, [32, 512]);  view_202 = None
        addmm_69 = torch.ops.aten.addmm.default(arg184_1, view_203, permute_121);  arg184_1 = view_203 = permute_121 = None
        view_204 = torch.ops.aten.reshape.default(addmm_69, [2, 16, 512]);  addmm_69 = None
        add_75 = torch.ops.aten.add.Tensor(add_74, view_204);  add_74 = view_204 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_75, [2], correction = 0, keepdim = True)
        getitem_94 = var_mean_21[0]
        add_76 = torch.ops.aten.add.Tensor(getitem_94, 1e-05);  getitem_94 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        getitem_95 = var_mean_21[1];  var_mean_21 = None
        sub_21 = torch.ops.aten.sub.Tensor(add_75, getitem_95);  add_75 = getitem_95 = None
        mul_44 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_45 = torch.ops.aten.mul.Tensor(mul_44, arg185_1);  mul_44 = arg185_1 = None
        add_77 = torch.ops.aten.add.Tensor(mul_45, arg186_1);  mul_45 = arg186_1 = None
        view_205 = torch.ops.aten.reshape.default(add_77, [32, 512])
        addmm_70 = torch.ops.aten.addmm.default(arg188_1, view_205, permute_122);  arg188_1 = view_205 = permute_122 = None
        view_206 = torch.ops.aten.reshape.default(addmm_70, [2, 16, 512]);  addmm_70 = None
        view_207 = torch.ops.aten.reshape.default(view_206, [2, 16, -1, 64]);  view_206 = None
        permute_123 = torch.ops.aten.permute.default(view_207, [0, 2, 1, 3]);  view_207 = None
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_123, permute_126, permute_127, None, False, scale = 0.125);  permute_123 = permute_126 = permute_127 = None
        getitem_96 = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None
        permute_128 = torch.ops.aten.permute.default(getitem_96, [0, 2, 1, 3]);  getitem_96 = None
        view_215 = torch.ops.aten.reshape.default(permute_128, [2, 16, -1]);  permute_128 = None
        view_216 = torch.ops.aten.reshape.default(view_215, [32, 512]);  view_215 = None
        addmm_73 = torch.ops.aten.addmm.default(arg194_1, view_216, permute_129);  arg194_1 = view_216 = permute_129 = None
        view_217 = torch.ops.aten.reshape.default(addmm_73, [2, 16, 512]);  addmm_73 = None
        add_78 = torch.ops.aten.add.Tensor(add_77, view_217);  add_77 = view_217 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_78, [2], correction = 0, keepdim = True)
        getitem_100 = var_mean_22[0]
        add_79 = torch.ops.aten.add.Tensor(getitem_100, 1e-05);  getitem_100 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        getitem_101 = var_mean_22[1];  var_mean_22 = None
        sub_22 = torch.ops.aten.sub.Tensor(add_78, getitem_101);  add_78 = getitem_101 = None
        mul_46 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, arg195_1);  mul_46 = arg195_1 = None
        add_80 = torch.ops.aten.add.Tensor(mul_47, arg196_1);  mul_47 = arg196_1 = None
        view_218 = torch.ops.aten.reshape.default(add_80, [32, 512])
        addmm_74 = torch.ops.aten.addmm.default(arg198_1, view_218, permute_130);  arg198_1 = view_218 = permute_130 = None
        view_219 = torch.ops.aten.reshape.default(addmm_74, [2, 16, 2048]);  addmm_74 = None
        neg_9 = torch.ops.aten.neg.default(view_219)
        exp_9 = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_81 = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9 = torch.ops.aten.div.Tensor(view_219, add_81);  view_219 = add_81 = None
        view_220 = torch.ops.aten.reshape.default(div_9, [32, 2048]);  div_9 = None
        addmm_75 = torch.ops.aten.addmm.default(arg200_1, view_220, permute_131);  arg200_1 = view_220 = permute_131 = None
        view_221 = torch.ops.aten.reshape.default(addmm_75, [2, 16, 512]);  addmm_75 = None
        add_82 = torch.ops.aten.add.Tensor(add_80, view_221);  add_80 = view_221 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_82, [2], correction = 0, keepdim = True)
        getitem_102 = var_mean_23[0]
        add_83 = torch.ops.aten.add.Tensor(getitem_102, 1e-05);  getitem_102 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        getitem_103 = var_mean_23[1];  var_mean_23 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_82, getitem_103);  add_82 = getitem_103 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg201_1);  mul_48 = arg201_1 = None
        add_84 = torch.ops.aten.add.Tensor(mul_49, arg202_1);  mul_49 = arg202_1 = None
        view_222 = torch.ops.aten.reshape.default(add_84, [32, 512])
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_222, cat_default_10);  cat_default_11 = view_222 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [512, 512, 512], 1);  addmm_default_5 = None
        getitem_147 = split_with_sizes_default_5[0]
        view_228 = torch.ops.aten.reshape.default(getitem_147, [2, 16, 512]);  getitem_147 = None
        view_230 = torch.ops.aten.reshape.default(view_228, [2, 16, -1, 64]);  view_228 = None
        permute_137 = torch.ops.aten.permute.default(view_230, [0, 2, 1, 3]);  view_230 = None
        getitem_148 = split_with_sizes_default_5[1]
        view_223 = torch.ops.aten.reshape.default(getitem_148, [2, 16, 512]);  getitem_148 = None
        view_224 = torch.ops.aten.reshape.default(view_223, [2, 16, -1, 64]);  view_223 = None
        permute_133 = torch.ops.aten.permute.default(view_224, [0, 2, 1, 3]);  view_224 = None
        getitem_149 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_226 = torch.ops.aten.reshape.default(getitem_149, [2, 16, 512]);  getitem_149 = None
        view_229 = torch.ops.aten.reshape.default(view_226, [2, 16, -1, 64]);  view_226 = None
        permute_136 = torch.ops.aten.permute.default(view_229, [0, 2, 1, 3]);  view_229 = None
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_133, permute_136, permute_137, None, False, 0.0, True, scale = 0.125);  permute_133 = permute_136 = permute_137 = None
        getitem_104 = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None
        permute_138 = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_232 = torch.ops.aten.reshape.default(permute_138, [2, 16, -1]);  permute_138 = None
        view_233 = torch.ops.aten.reshape.default(view_232, [32, 512]);  view_232 = None
        addmm_79 = torch.ops.aten.addmm.default(arg210_1, view_233, permute_139);  arg210_1 = view_233 = permute_139 = None
        view_234 = torch.ops.aten.reshape.default(addmm_79, [2, 16, 512]);  addmm_79 = None
        add_85 = torch.ops.aten.add.Tensor(add_84, view_234);  add_84 = view_234 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_85, [2], correction = 0, keepdim = True)
        getitem_108 = var_mean_24[0]
        add_86 = torch.ops.aten.add.Tensor(getitem_108, 1e-05);  getitem_108 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        getitem_109 = var_mean_24[1];  var_mean_24 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_85, getitem_109);  add_85 = getitem_109 = None
        mul_50 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_51 = torch.ops.aten.mul.Tensor(mul_50, arg211_1);  mul_50 = arg211_1 = None
        add_87 = torch.ops.aten.add.Tensor(mul_51, arg212_1);  mul_51 = arg212_1 = None
        view_235 = torch.ops.aten.reshape.default(add_87, [32, 512])
        addmm_80 = torch.ops.aten.addmm.default(arg214_1, view_235, permute_140);  arg214_1 = view_235 = permute_140 = None
        view_236 = torch.ops.aten.reshape.default(addmm_80, [2, 16, 512]);  addmm_80 = None
        view_237 = torch.ops.aten.reshape.default(view_236, [2, 16, -1, 64]);  view_236 = None
        permute_141 = torch.ops.aten.permute.default(view_237, [0, 2, 1, 3]);  view_237 = None
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_141, permute_144, permute_145, None, False, scale = 0.125);  permute_141 = permute_144 = permute_145 = None
        getitem_110 = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None
        permute_146 = torch.ops.aten.permute.default(getitem_110, [0, 2, 1, 3]);  getitem_110 = None
        view_245 = torch.ops.aten.reshape.default(permute_146, [2, 16, -1]);  permute_146 = None
        view_246 = torch.ops.aten.reshape.default(view_245, [32, 512]);  view_245 = None
        addmm_83 = torch.ops.aten.addmm.default(arg220_1, view_246, permute_147);  arg220_1 = view_246 = permute_147 = None
        view_247 = torch.ops.aten.reshape.default(addmm_83, [2, 16, 512]);  addmm_83 = None
        add_88 = torch.ops.aten.add.Tensor(add_87, view_247);  add_87 = view_247 = None
        var_mean_25 = torch.ops.aten.var_mean.correction(add_88, [2], correction = 0, keepdim = True)
        getitem_114 = var_mean_25[0]
        add_89 = torch.ops.aten.add.Tensor(getitem_114, 1e-05);  getitem_114 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        getitem_115 = var_mean_25[1];  var_mean_25 = None
        sub_25 = torch.ops.aten.sub.Tensor(add_88, getitem_115);  add_88 = getitem_115 = None
        mul_52 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = rsqrt_25 = None
        mul_53 = torch.ops.aten.mul.Tensor(mul_52, arg221_1);  mul_52 = arg221_1 = None
        add_90 = torch.ops.aten.add.Tensor(mul_53, arg222_1);  mul_53 = arg222_1 = None
        view_248 = torch.ops.aten.reshape.default(add_90, [32, 512])
        addmm_84 = torch.ops.aten.addmm.default(arg224_1, view_248, permute_148);  arg224_1 = view_248 = permute_148 = None
        view_249 = torch.ops.aten.reshape.default(addmm_84, [2, 16, 2048]);  addmm_84 = None
        neg_10 = torch.ops.aten.neg.default(view_249)
        exp_10 = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_91 = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10 = torch.ops.aten.div.Tensor(view_249, add_91);  view_249 = add_91 = None
        view_250 = torch.ops.aten.reshape.default(div_10, [32, 2048]);  div_10 = None
        addmm_85 = torch.ops.aten.addmm.default(arg226_1, view_250, permute_149);  arg226_1 = view_250 = permute_149 = None
        view_251 = torch.ops.aten.reshape.default(addmm_85, [2, 16, 512]);  addmm_85 = None
        add_92 = torch.ops.aten.add.Tensor(add_90, view_251);  add_90 = view_251 = None
        var_mean_26 = torch.ops.aten.var_mean.correction(add_92, [2], correction = 0, keepdim = True)
        getitem_116 = var_mean_26[0]
        add_93 = torch.ops.aten.add.Tensor(getitem_116, 1e-05);  getitem_116 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        getitem_117 = var_mean_26[1];  var_mean_26 = None
        sub_26 = torch.ops.aten.sub.Tensor(add_92, getitem_117);  add_92 = getitem_117 = None
        mul_54 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = rsqrt_26 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_54, arg227_1);  mul_54 = arg227_1 = None
        add_94 = torch.ops.aten.add.Tensor(mul_55, arg228_1);  mul_55 = arg228_1 = None
        view_252 = torch.ops.aten.reshape.default(add_94, [32, 512])
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_252, cat_default_4);  cat_default_5 = view_252 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [512, 512, 512], 1);  addmm_default_2 = None
        getitem_138 = split_with_sizes_default_2[0]
        view_258 = torch.ops.aten.reshape.default(getitem_138, [2, 16, 512]);  getitem_138 = None
        view_260 = torch.ops.aten.reshape.default(view_258, [2, 16, -1, 64]);  view_258 = None
        permute_155 = torch.ops.aten.permute.default(view_260, [0, 2, 1, 3]);  view_260 = None
        getitem_139 = split_with_sizes_default_2[1]
        view_253 = torch.ops.aten.reshape.default(getitem_139, [2, 16, 512]);  getitem_139 = None
        view_254 = torch.ops.aten.reshape.default(view_253, [2, 16, -1, 64]);  view_253 = None
        permute_151 = torch.ops.aten.permute.default(view_254, [0, 2, 1, 3]);  view_254 = None
        getitem_140 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_256 = torch.ops.aten.reshape.default(getitem_140, [2, 16, 512]);  getitem_140 = None
        view_259 = torch.ops.aten.reshape.default(view_256, [2, 16, -1, 64]);  view_256 = None
        permute_154 = torch.ops.aten.permute.default(view_259, [0, 2, 1, 3]);  view_259 = None
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_151, permute_154, permute_155, None, False, 0.0, True, scale = 0.125);  permute_151 = permute_154 = permute_155 = None
        getitem_118 = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None
        permute_156 = torch.ops.aten.permute.default(getitem_118, [0, 2, 1, 3]);  getitem_118 = None
        view_262 = torch.ops.aten.reshape.default(permute_156, [2, 16, -1]);  permute_156 = None
        view_263 = torch.ops.aten.reshape.default(view_262, [32, 512]);  view_262 = None
        addmm_89 = torch.ops.aten.addmm.default(arg236_1, view_263, permute_157);  arg236_1 = view_263 = permute_157 = None
        view_264 = torch.ops.aten.reshape.default(addmm_89, [2, 16, 512]);  addmm_89 = None
        add_95 = torch.ops.aten.add.Tensor(add_94, view_264);  add_94 = view_264 = None
        var_mean_27 = torch.ops.aten.var_mean.correction(add_95, [2], correction = 0, keepdim = True)
        getitem_122 = var_mean_27[0]
        add_96 = torch.ops.aten.add.Tensor(getitem_122, 1e-05);  getitem_122 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        getitem_123 = var_mean_27[1];  var_mean_27 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_95, getitem_123);  add_95 = getitem_123 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = rsqrt_27 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg237_1);  mul_56 = arg237_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_57, arg238_1);  mul_57 = arg238_1 = None
        view_265 = torch.ops.aten.reshape.default(add_97, [32, 512])
        addmm_90 = torch.ops.aten.addmm.default(arg240_1, view_265, permute_158);  arg240_1 = view_265 = permute_158 = None
        view_266 = torch.ops.aten.reshape.default(addmm_90, [2, 16, 512]);  addmm_90 = None
        view_267 = torch.ops.aten.reshape.default(view_266, [2, 16, -1, 64]);  view_266 = None
        permute_159 = torch.ops.aten.permute.default(view_267, [0, 2, 1, 3]);  view_267 = None
        view_271 = torch.ops.aten.reshape.default(getitem_132, [2, 32, 512]);  getitem_132 = None
        view_272 = torch.ops.aten.reshape.default(view_269, [2, 32, -1, 64]);  view_269 = None
        permute_162 = torch.ops.aten.permute.default(view_272, [0, 2, 1, 3]);  view_272 = None
        view_273 = torch.ops.aten.reshape.default(view_271, [2, 32, -1, 64]);  view_271 = None
        permute_163 = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_159, permute_162, permute_163, None, False, scale = 0.125);  permute_159 = permute_162 = permute_163 = None
        getitem_124 = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None
        permute_164 = torch.ops.aten.permute.default(getitem_124, [0, 2, 1, 3]);  getitem_124 = None
        view_275 = torch.ops.aten.reshape.default(permute_164, [2, 16, -1]);  permute_164 = None
        view_276 = torch.ops.aten.reshape.default(view_275, [32, 512]);  view_275 = None
        permute_165 = self._frozen_param348
        addmm_93 = torch.ops.aten.addmm.default(arg246_1, view_276, permute_165);  arg246_1 = view_276 = permute_165 = None
        view_277 = torch.ops.aten.reshape.default(addmm_93, [2, 16, 512]);  addmm_93 = None
        add_98 = torch.ops.aten.add.Tensor(add_97, view_277);  add_97 = view_277 = None
        var_mean_28 = torch.ops.aten.var_mean.correction(add_98, [2], correction = 0, keepdim = True)
        getitem_128 = var_mean_28[0]
        getitem_129 = var_mean_28[1];  var_mean_28 = None
        add_99 = torch.ops.aten.add.Tensor(getitem_128, 1e-05);  getitem_128 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_98, getitem_129);  add_98 = getitem_129 = None
        mul_58 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_59 = torch.ops.aten.mul.Tensor(mul_58, arg247_1);  mul_58 = arg247_1 = None
        add_100 = torch.ops.aten.add.Tensor(mul_59, arg248_1);  mul_59 = arg248_1 = None
        view_278 = torch.ops.aten.reshape.default(add_100, [32, 512])
        permute_166 = self._frozen_param349
        addmm_94 = torch.ops.aten.addmm.default(arg250_1, view_278, permute_166);  arg250_1 = view_278 = permute_166 = None
        view_279 = torch.ops.aten.reshape.default(addmm_94, [2, 16, 2048]);  addmm_94 = None
        neg_11 = torch.ops.aten.neg.default(view_279)
        exp_11 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_101 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(view_279, add_101);  view_279 = add_101 = None
        view_280 = torch.ops.aten.reshape.default(div_11, [32, 2048]);  div_11 = None
        permute_167 = self._frozen_param350
        addmm_95 = torch.ops.aten.addmm.default(arg252_1, view_280, permute_167);  arg252_1 = view_280 = permute_167 = None
        view_281 = torch.ops.aten.reshape.default(addmm_95, [2, 16, 512]);  addmm_95 = None
        add_102 = torch.ops.aten.add.Tensor(add_100, view_281);  add_100 = view_281 = None
        var_mean_29 = torch.ops.aten.var_mean.correction(add_102, [2], correction = 0, keepdim = True)
        getitem_130 = var_mean_29[0]
        getitem_131 = var_mean_29[1];  var_mean_29 = None
        add_103 = torch.ops.aten.add.Tensor(getitem_130, 1e-05);  getitem_130 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        sub_29 = torch.ops.aten.sub.Tensor(add_102, getitem_131);  add_102 = getitem_131 = None
        mul_60 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, arg253_1);  mul_60 = arg253_1 = None
        add_104 = torch.ops.aten.add.Tensor(mul_61, arg254_1);  mul_61 = arg254_1 = None
        return (add_104,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg255_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
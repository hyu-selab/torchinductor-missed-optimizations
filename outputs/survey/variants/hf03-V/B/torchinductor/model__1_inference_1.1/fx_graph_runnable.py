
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/variants/hf03-V/B'
torch._inductor.config.deterministic = False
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
        self.register_buffer('_frozen_param283', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param284', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param285', torch.randn([1, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param286', torch.randn([2, 32, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param287', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param290', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param291', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param293', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param294', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param295', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param298', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param299', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param301', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param302', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param303', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param306', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param307', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param309', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param310', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param311', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param314', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param315', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param317', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param318', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param319', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param322', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param323', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param325', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param326', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param327', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param330', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param331', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param333', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param334', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param335', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param338', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param339', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param341', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param342', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param343', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param346', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param347', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param349', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param350', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param351', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param354', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param355', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param357', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param358', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param359', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param362', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param363', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param365', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param366', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param367', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param370', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param371', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param373', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param374', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param375', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param378', torch.randn([256, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param379', torch.randn([128, 18], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param381', torch.randn([256, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param382', torch.randn([256, 1024], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param383', torch.randn([1024, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param384', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param385', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param386', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param387', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param388', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param389', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param390', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param391', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param392', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param393', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param394', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param395', torch.randn([128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param396', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param397', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param398', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param399', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param400', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param401', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param402', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param403', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param404', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param405', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param406', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param407', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param408', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param409', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param410', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param411', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param412', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param413', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param414', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param415', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param416', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param417', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param418', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param419', torch.randn([256, 384], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30522, 128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param3 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param11 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param12 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param17 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param21 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param23 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param25 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param27 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param38 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param40 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param45 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param57 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param58 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param59 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param61 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param63 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param67 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param71 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param73 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param74 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param75 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param80 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param81 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param82 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param84 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param86 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param90 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param91 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param92 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param94 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param97 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param98 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param103 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param104 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param105 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param107 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param109 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param113 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param115 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param117 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param119 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param120 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param121 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param126 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param128 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param130 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param136 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param137 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param138 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param140 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param143 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param144 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param149 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param150 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param151 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param153 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param155 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param159 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param160 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param161 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param163 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param165 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param166 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param167 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param172 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param173 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param176 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param178 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param182 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param183 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param184 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param186 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param188 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param189 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param195 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param196 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param197 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param199 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param201 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param205 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param206 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param207 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param209 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param211 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param212 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param213 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param218 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param219 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param220 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param222 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param224 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param228 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param229 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param230 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param232 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param234 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param235 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param236 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param241 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param242 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param243 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param245 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param247 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param251 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param252 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param253 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param255 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param257 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param258 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param259 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param264 = torch.nn.Parameter(torch.randn([256, 1, 9], dtype=torch.float32, device="cuda:0"))
        self._frozen_param265 = torch.nn.Parameter(torch.randn([128, 256, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param266 = torch.nn.Parameter(torch.randn([128, 1], dtype=torch.float32, device="cuda:0"))
        self._frozen_param268 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param270 = torch.nn.Parameter(torch.randn([18], dtype=torch.float32, device="cuda:0"))
        self._frozen_param274 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param275 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param276 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param278 = torch.nn.Parameter(torch.randn([1024], dtype=torch.float32, device="cuda:0"))
        self._frozen_param280 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param281 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))
        self._frozen_param282 = torch.nn.Parameter(torch.randn([256], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg285_1):
        arg0_1 = self._frozen_param0
        arg3_1 = self._frozen_param3
        arg4_1 = self._frozen_param4
        arg6_1 = self._frozen_param6
        arg11_1 = self._frozen_param11
        arg12_1 = self._frozen_param12
        arg15_1 = self._frozen_param15
        arg17_1 = self._frozen_param17
        arg21_1 = self._frozen_param21
        arg22_1 = self._frozen_param22
        arg23_1 = self._frozen_param23
        arg25_1 = self._frozen_param25
        arg27_1 = self._frozen_param27
        arg28_1 = self._frozen_param28
        arg29_1 = self._frozen_param29
        arg34_1 = self._frozen_param34
        arg35_1 = self._frozen_param35
        arg38_1 = self._frozen_param38
        arg40_1 = self._frozen_param40
        arg44_1 = self._frozen_param44
        arg45_1 = self._frozen_param45
        arg46_1 = self._frozen_param46
        arg48_1 = self._frozen_param48
        arg50_1 = self._frozen_param50
        arg51_1 = self._frozen_param51
        arg52_1 = self._frozen_param52
        arg57_1 = self._frozen_param57
        arg58_1 = self._frozen_param58
        arg61_1 = self._frozen_param61
        arg63_1 = self._frozen_param63
        arg67_1 = self._frozen_param67
        arg68_1 = self._frozen_param68
        arg69_1 = self._frozen_param69
        arg71_1 = self._frozen_param71
        arg73_1 = self._frozen_param73
        arg74_1 = self._frozen_param74
        arg75_1 = self._frozen_param75
        arg80_1 = self._frozen_param80
        arg81_1 = self._frozen_param81
        arg84_1 = self._frozen_param84
        arg86_1 = self._frozen_param86
        arg90_1 = self._frozen_param90
        arg91_1 = self._frozen_param91
        arg92_1 = self._frozen_param92
        arg94_1 = self._frozen_param94
        arg96_1 = self._frozen_param96
        arg97_1 = self._frozen_param97
        arg98_1 = self._frozen_param98
        arg103_1 = self._frozen_param103
        arg104_1 = self._frozen_param104
        arg107_1 = self._frozen_param107
        arg109_1 = self._frozen_param109
        arg113_1 = self._frozen_param113
        arg114_1 = self._frozen_param114
        arg115_1 = self._frozen_param115
        arg117_1 = self._frozen_param117
        arg119_1 = self._frozen_param119
        arg120_1 = self._frozen_param120
        arg121_1 = self._frozen_param121
        arg126_1 = self._frozen_param126
        arg127_1 = self._frozen_param127
        arg130_1 = self._frozen_param130
        arg132_1 = self._frozen_param132
        arg136_1 = self._frozen_param136
        arg137_1 = self._frozen_param137
        arg138_1 = self._frozen_param138
        arg140_1 = self._frozen_param140
        arg142_1 = self._frozen_param142
        arg143_1 = self._frozen_param143
        arg144_1 = self._frozen_param144
        arg149_1 = self._frozen_param149
        arg150_1 = self._frozen_param150
        arg153_1 = self._frozen_param153
        arg155_1 = self._frozen_param155
        arg159_1 = self._frozen_param159
        arg160_1 = self._frozen_param160
        arg161_1 = self._frozen_param161
        arg163_1 = self._frozen_param163
        arg165_1 = self._frozen_param165
        arg166_1 = self._frozen_param166
        arg167_1 = self._frozen_param167
        arg172_1 = self._frozen_param172
        arg173_1 = self._frozen_param173
        arg176_1 = self._frozen_param176
        arg178_1 = self._frozen_param178
        arg182_1 = self._frozen_param182
        arg183_1 = self._frozen_param183
        arg184_1 = self._frozen_param184
        arg186_1 = self._frozen_param186
        arg188_1 = self._frozen_param188
        arg189_1 = self._frozen_param189
        arg190_1 = self._frozen_param190
        arg195_1 = self._frozen_param195
        arg196_1 = self._frozen_param196
        arg199_1 = self._frozen_param199
        arg201_1 = self._frozen_param201
        arg205_1 = self._frozen_param205
        arg206_1 = self._frozen_param206
        arg207_1 = self._frozen_param207
        arg209_1 = self._frozen_param209
        arg211_1 = self._frozen_param211
        arg212_1 = self._frozen_param212
        arg213_1 = self._frozen_param213
        arg218_1 = self._frozen_param218
        arg219_1 = self._frozen_param219
        arg222_1 = self._frozen_param222
        arg224_1 = self._frozen_param224
        arg228_1 = self._frozen_param228
        arg229_1 = self._frozen_param229
        arg230_1 = self._frozen_param230
        arg232_1 = self._frozen_param232
        arg234_1 = self._frozen_param234
        arg235_1 = self._frozen_param235
        arg236_1 = self._frozen_param236
        arg241_1 = self._frozen_param241
        arg242_1 = self._frozen_param242
        arg245_1 = self._frozen_param245
        arg247_1 = self._frozen_param247
        arg251_1 = self._frozen_param251
        arg252_1 = self._frozen_param252
        arg253_1 = self._frozen_param253
        arg255_1 = self._frozen_param255
        arg257_1 = self._frozen_param257
        arg258_1 = self._frozen_param258
        arg259_1 = self._frozen_param259
        arg264_1 = self._frozen_param264
        arg265_1 = self._frozen_param265
        arg268_1 = self._frozen_param268
        arg270_1 = self._frozen_param270
        arg274_1 = self._frozen_param274
        arg275_1 = self._frozen_param275
        arg276_1 = self._frozen_param276
        arg278_1 = self._frozen_param278
        arg280_1 = self._frozen_param280
        arg281_1 = self._frozen_param281
        arg282_1 = self._frozen_param282
        embedding = torch.ops.aten.embedding.default(arg0_1, arg285_1, 0);  arg0_1 = arg285_1 = None
        embedding_1 = self._frozen_param285
        embedding_2 = self._frozen_param286
        add = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None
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
        permute = self._frozen_param287
        addmm = torch.ops.aten.addmm.default(arg6_1, view, permute);  arg6_1 = view = permute = None
        view_1 = torch.ops.aten.reshape.default(addmm, [2, 32, 256]);  addmm = None
        full_default = torch.ops.aten.full.default([2, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1)
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        full_default_1 = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default_1, ge);  full_default_1 = ge = None
        index = torch.ops.aten.index.Tensor(full_default, [unsqueeze_2, unsqueeze_8]);  full_default = unsqueeze_2 = unsqueeze_8 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None
        expand_1 = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None
        full_default_2 = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_1, full_default_2, full_default_3);  expand_1 = full_default_2 = full_default_3 = None
        view_2 = torch.ops.aten.reshape.default(view_1, [64, 256])
        cat_default_23 = self._frozen_param396
        permute_3 = torch.ops.aten.permute.default(view_1, [0, 2, 1])
        convolution = torch.ops.aten.convolution.default(permute_3, arg11_1, None, [1], [4], [1], False, [0], 256);  permute_3 = arg11_1 = None
        add_tensor_11 = self._frozen_param384
        convolution_default_11 = torch.ops.aten.convolution.default(convolution, arg12_1, add_tensor_11, [1], [0], [1], False, [0], 1);  convolution = arg12_1 = add_tensor_11 = None
        permute_5 = self._frozen_param290
        addmm_3 = torch.ops.aten.addmm.default(arg15_1, view_2, permute_5);  arg15_1 = permute_5 = None
        view_7 = torch.ops.aten.reshape.default(addmm_3, [2, 32, 128]);  addmm_3 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64])
        permute_6 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        permute_9 = torch.ops.aten.permute.default(convolution_default_11, [0, 2, 1]);  convolution_default_11 = None
        mul_2 = torch.ops.aten.mul.Tensor(permute_9, view_7);  permute_9 = view_7 = None
        clone = torch.ops.aten.clone.default(mul_2, memory_format = torch.contiguous_format);  mul_2 = None
        view_11 = torch.ops.aten.reshape.default(clone, [64, 128]);  clone = None
        permute_10 = self._frozen_param291
        mm = torch.ops.aten.mm.default(view_11, permute_10);  view_11 = permute_10 = None
        add_7 = torch.ops.aten.add.Tensor(mm, arg17_1);  mm = arg17_1 = None
        view_12 = torch.ops.aten.reshape.default(add_7, [2, 32, 18]);  add_7 = None
        view_13 = torch.ops.aten.reshape.default(view_12, [-1, 9, 1]);  view_12 = None
        amax = torch.ops.aten.amax.default(view_13, [1], True)
        sub_1 = torch.ops.aten.sub.Tensor(view_13, amax);  view_13 = amax = None
        exp = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        cat_default_22 = self._frozen_param397
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_23, view_2, cat_default_22);  cat_default_23 = view_2 = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [128, 128, 128], 1);  addmm_default_11 = None
        getitem_83 = split_with_sizes_default_11[0]
        getitem_84 = split_with_sizes_default_11[1]
        view_3 = torch.ops.aten.reshape.default(getitem_84, [2, 32, 128]);  getitem_84 = None
        view_9 = torch.ops.aten.reshape.default(view_3, [2, 32, -1, 64]);  view_3 = None
        permute_7 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None
        getitem_85 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_5 = torch.ops.aten.reshape.default(getitem_85, [2, 32, 128]);  getitem_85 = None
        view_10 = torch.ops.aten.reshape.default(view_5, [2, 32, -1, 64]);  view_5 = None
        permute_8 = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        view_15 = torch.ops.aten.reshape.default(getitem_83, [2, 32, 128]);  getitem_83 = None
        permute_12 = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None
        clone_1 = torch.ops.aten.clone.default(permute_12, memory_format = torch.contiguous_format);  permute_12 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(clone_1, -1);  clone_1 = None
        iota_5 = torch.ops.prims.iota.default(9, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(iota_5, -1);  iota_5 = None
        add_8 = torch.ops.aten.add.Tensor(unsqueeze_3, unsqueeze_11);  unsqueeze_3 = unsqueeze_11 = None
        iota_6 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(iota_6, 0)
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(iota_6, -1);  iota_6 = None
        add_9 = torch.ops.aten.add.Tensor(unsqueeze_12, unsqueeze_13);  unsqueeze_12 = unsqueeze_13 = None
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(unsqueeze_9, [0, 0, 4, 4], 0.0);  unsqueeze_9 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(add_8, -1);  add_8 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        index_1 = torch.ops.aten.index.Tensor(constant_pad_nd, [None, None, unsqueeze_15, add_9]);  constant_pad_nd = None
        permute_13 = torch.ops.aten.permute.default(index_1, [0, 1, 2, 4, 3, 5]);  index_1 = None
        view_17 = torch.ops.aten.reshape.default(permute_13, [2, 1152, 32]);  permute_13 = None
        permute_14 = torch.ops.aten.permute.default(view_17, [0, 2, 1]);  view_17 = None
        view_18 = torch.ops.aten.reshape.default(permute_14, [2, 32, 128, 9]);  permute_14 = None
        clone_2 = torch.ops.aten.clone.default(view_18, memory_format = torch.contiguous_format);  view_18 = None
        view_19 = torch.ops.aten.reshape.default(clone_2, [128, 64, 9]);  clone_2 = None
        expand_2 = torch.ops.aten.expand.default(view_19, [128, 64, 9]);  view_19 = None
        expand_3 = torch.ops.aten.expand.default(div, [128, 9, 1]);  div = None
        bmm = torch.ops.aten.bmm.default(expand_2, expand_3);  expand_2 = expand_3 = None
        view_23 = torch.ops.aten.reshape.default(bmm, [-1, 128]);  bmm = None
        permute_15 = torch.ops.aten.permute.default(permute_7, [0, 1, 3, 2]);  permute_7 = None
        expand_4 = torch.ops.aten.expand.default(permute_6, [2, 2, 32, 64]);  permute_6 = None
        clone_3 = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_24 = torch.ops.aten.reshape.default(clone_3, [4, 32, 64]);  clone_3 = None
        expand_5 = torch.ops.aten.expand.default(permute_15, [2, 2, 64, 32]);  permute_15 = None
        clone_4 = torch.ops.aten.clone.default(expand_5, memory_format = torch.contiguous_format);  expand_5 = None
        view_25 = torch.ops.aten.reshape.default(clone_4, [4, 64, 32]);  clone_4 = None
        bmm_1 = torch.ops.aten.bmm.default(view_24, view_25);  view_24 = view_25 = None
        view_26 = torch.ops.aten.reshape.default(bmm_1, [2, 2, 32, 32]);  bmm_1 = None
        div_1 = torch.ops.aten.div.Tensor(view_26, 8.0);  view_26 = None
        add_10 = torch.ops.aten.add.Tensor(div_1, where);  div_1 = None
        amax_1 = torch.ops.aten.amax.default(add_10, [-1], True)
        sub_2 = torch.ops.aten.sub.Tensor(add_10, amax_1);  add_10 = amax_1 = None
        exp_1 = torch.ops.aten.exp.default(sub_2);  sub_2 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_2 = torch.ops.aten.div.Tensor(exp_1, sum_2);  exp_1 = sum_2 = None
        expand_6 = torch.ops.aten.expand.default(div_2, [2, 2, 32, 32]);  div_2 = None
        view_27 = torch.ops.aten.reshape.default(expand_6, [4, 32, 32]);  expand_6 = None
        expand_7 = torch.ops.aten.expand.default(permute_8, [2, 2, 32, 64]);  permute_8 = None
        clone_5 = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_28 = torch.ops.aten.reshape.default(clone_5, [4, 32, 64]);  clone_5 = None
        bmm_2 = torch.ops.aten.bmm.default(view_27, view_28);  view_27 = view_28 = None
        view_29 = torch.ops.aten.reshape.default(bmm_2, [2, 2, 32, 64]);  bmm_2 = None
        permute_16 = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3]);  view_29 = None
        clone_6 = torch.ops.aten.clone.default(permute_16, memory_format = torch.contiguous_format);  permute_16 = None
        view_30 = torch.ops.aten.reshape.default(view_23, [2, -1, 2, 64]);  view_23 = None
        cat = torch.ops.aten.cat.default([clone_6, view_30], 2);  clone_6 = view_30 = None
        view_31 = torch.ops.aten.reshape.default(cat, [2, 32, 256]);  cat = None
        view_32 = torch.ops.aten.reshape.default(view_31, [64, 256]);  view_31 = None
        permute_17 = self._frozen_param293
        addmm_5 = torch.ops.aten.addmm.default(arg21_1, view_32, permute_17);  arg21_1 = view_32 = permute_17 = None
        view_33 = torch.ops.aten.reshape.default(addmm_5, [2, 32, 256]);  addmm_5 = None
        add_11 = torch.ops.aten.add.Tensor(view_33, view_1);  view_33 = view_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_2, 1e-12);  getitem_2 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_3 = torch.ops.aten.sub.Tensor(add_11, getitem_3);  add_11 = getitem_3 = None
        mul_3 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_1);  sub_3 = rsqrt_1 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, arg22_1);  mul_3 = arg22_1 = None
        add_13 = torch.ops.aten.add.Tensor(mul_4, arg23_1);  mul_4 = arg23_1 = None
        view_34 = torch.ops.aten.reshape.default(add_13, [64, 256])
        permute_18 = self._frozen_param294
        addmm_6 = torch.ops.aten.addmm.default(arg25_1, view_34, permute_18);  arg25_1 = view_34 = permute_18 = None
        view_35 = torch.ops.aten.reshape.default(addmm_6, [2, 32, 1024]);  addmm_6 = None
        mul_5 = torch.ops.aten.mul.Tensor(view_35, 0.5)
        mul_6 = torch.ops.aten.mul.Tensor(view_35, 0.7071067811865476);  view_35 = None
        erf = torch.ops.aten.erf.default(mul_6);  mul_6 = None
        add_14 = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_5, add_14);  mul_5 = add_14 = None
        view_36 = torch.ops.aten.reshape.default(mul_7, [64, 1024]);  mul_7 = None
        permute_19 = self._frozen_param295
        addmm_7 = torch.ops.aten.addmm.default(arg27_1, view_36, permute_19);  arg27_1 = view_36 = permute_19 = None
        view_37 = torch.ops.aten.reshape.default(addmm_7, [2, 32, 256]);  addmm_7 = None
        add_15 = torch.ops.aten.add.Tensor(view_37, add_13);  view_37 = add_13 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_15, [2], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_16 = torch.ops.aten.add.Tensor(getitem_4, 1e-12);  getitem_4 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        sub_4 = torch.ops.aten.sub.Tensor(add_15, getitem_5);  add_15 = getitem_5 = None
        mul_8 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_9 = torch.ops.aten.mul.Tensor(mul_8, arg28_1);  mul_8 = arg28_1 = None
        add_17 = torch.ops.aten.add.Tensor(mul_9, arg29_1);  mul_9 = arg29_1 = None
        view_38 = torch.ops.aten.reshape.default(add_17, [64, 256])
        cat_default_21 = self._frozen_param398
        permute_22 = torch.ops.aten.permute.default(add_17, [0, 2, 1])
        convolution_2 = torch.ops.aten.convolution.default(permute_22, arg34_1, None, [1], [4], [1], False, [0], 256);  permute_22 = arg34_1 = None
        add_tensor_10 = self._frozen_param385
        convolution_default_10 = torch.ops.aten.convolution.default(convolution_2, arg35_1, add_tensor_10, [1], [0], [1], False, [0], 1);  convolution_2 = arg35_1 = add_tensor_10 = None
        permute_24 = self._frozen_param298
        addmm_10 = torch.ops.aten.addmm.default(arg38_1, view_38, permute_24);  arg38_1 = permute_24 = None
        view_43 = torch.ops.aten.reshape.default(addmm_10, [2, 32, 128]);  addmm_10 = None
        view_44 = torch.ops.aten.reshape.default(view_43, [2, 32, -1, 64])
        permute_25 = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None
        permute_28 = torch.ops.aten.permute.default(convolution_default_10, [0, 2, 1]);  convolution_default_10 = None
        mul_10 = torch.ops.aten.mul.Tensor(permute_28, view_43);  permute_28 = view_43 = None
        clone_7 = torch.ops.aten.clone.default(mul_10, memory_format = torch.contiguous_format);  mul_10 = None
        view_47 = torch.ops.aten.reshape.default(clone_7, [64, 128]);  clone_7 = None
        permute_29 = self._frozen_param299
        mm_1 = torch.ops.aten.mm.default(view_47, permute_29);  view_47 = permute_29 = None
        add_19 = torch.ops.aten.add.Tensor(mm_1, arg40_1);  mm_1 = arg40_1 = None
        view_48 = torch.ops.aten.reshape.default(add_19, [2, 32, 18]);  add_19 = None
        view_49 = torch.ops.aten.reshape.default(view_48, [-1, 9, 1]);  view_48 = None
        amax_2 = torch.ops.aten.amax.default(view_49, [1], True)
        sub_5 = torch.ops.aten.sub.Tensor(view_49, amax_2);  view_49 = amax_2 = None
        exp_2 = torch.ops.aten.exp.default(sub_5);  sub_5 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(exp_2, [1], True)
        div_3 = torch.ops.aten.div.Tensor(exp_2, sum_3);  exp_2 = sum_3 = None
        cat_default_20 = self._frozen_param399
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_21, view_38, cat_default_20);  cat_default_21 = view_38 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [128, 128, 128], 1);  addmm_default_10 = None
        getitem_80 = split_with_sizes_default_10[0]
        getitem_81 = split_with_sizes_default_10[1]
        view_39 = torch.ops.aten.reshape.default(getitem_81, [2, 32, 128]);  getitem_81 = None
        view_45 = torch.ops.aten.reshape.default(view_39, [2, 32, -1, 64]);  view_39 = None
        permute_26 = torch.ops.aten.permute.default(view_45, [0, 2, 1, 3]);  view_45 = None
        getitem_82 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_41 = torch.ops.aten.reshape.default(getitem_82, [2, 32, 128]);  getitem_82 = None
        view_46 = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 64]);  view_41 = None
        permute_27 = torch.ops.aten.permute.default(view_46, [0, 2, 1, 3]);  view_46 = None
        view_51 = torch.ops.aten.reshape.default(getitem_80, [2, 32, 128]);  getitem_80 = None
        permute_31 = torch.ops.aten.permute.default(view_51, [0, 2, 1]);  view_51 = None
        clone_8 = torch.ops.aten.clone.default(permute_31, memory_format = torch.contiguous_format);  permute_31 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(clone_8, -1);  clone_8 = None
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(unsqueeze_16, [0, 0, 4, 4], 0.0);  unsqueeze_16 = None
        index_2 = torch.ops.aten.index.Tensor(constant_pad_nd_1, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_1 = None
        permute_32 = torch.ops.aten.permute.default(index_2, [0, 1, 2, 4, 3, 5]);  index_2 = None
        view_53 = torch.ops.aten.reshape.default(permute_32, [2, 1152, 32]);  permute_32 = None
        permute_33 = torch.ops.aten.permute.default(view_53, [0, 2, 1]);  view_53 = None
        view_54 = torch.ops.aten.reshape.default(permute_33, [2, 32, 128, 9]);  permute_33 = None
        clone_9 = torch.ops.aten.clone.default(view_54, memory_format = torch.contiguous_format);  view_54 = None
        view_55 = torch.ops.aten.reshape.default(clone_9, [128, 64, 9]);  clone_9 = None
        expand_8 = torch.ops.aten.expand.default(view_55, [128, 64, 9]);  view_55 = None
        expand_9 = torch.ops.aten.expand.default(div_3, [128, 9, 1]);  div_3 = None
        bmm_3 = torch.ops.aten.bmm.default(expand_8, expand_9);  expand_8 = expand_9 = None
        view_59 = torch.ops.aten.reshape.default(bmm_3, [-1, 128]);  bmm_3 = None
        permute_34 = torch.ops.aten.permute.default(permute_26, [0, 1, 3, 2]);  permute_26 = None
        expand_10 = torch.ops.aten.expand.default(permute_25, [2, 2, 32, 64]);  permute_25 = None
        clone_10 = torch.ops.aten.clone.default(expand_10, memory_format = torch.contiguous_format);  expand_10 = None
        view_60 = torch.ops.aten.reshape.default(clone_10, [4, 32, 64]);  clone_10 = None
        expand_11 = torch.ops.aten.expand.default(permute_34, [2, 2, 64, 32]);  permute_34 = None
        clone_11 = torch.ops.aten.clone.default(expand_11, memory_format = torch.contiguous_format);  expand_11 = None
        view_61 = torch.ops.aten.reshape.default(clone_11, [4, 64, 32]);  clone_11 = None
        bmm_4 = torch.ops.aten.bmm.default(view_60, view_61);  view_60 = view_61 = None
        view_62 = torch.ops.aten.reshape.default(bmm_4, [2, 2, 32, 32]);  bmm_4 = None
        div_4 = torch.ops.aten.div.Tensor(view_62, 8.0);  view_62 = None
        add_22 = torch.ops.aten.add.Tensor(div_4, where);  div_4 = None
        amax_3 = torch.ops.aten.amax.default(add_22, [-1], True)
        sub_6 = torch.ops.aten.sub.Tensor(add_22, amax_3);  add_22 = amax_3 = None
        exp_3 = torch.ops.aten.exp.default(sub_6);  sub_6 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(exp_3, [-1], True)
        div_5 = torch.ops.aten.div.Tensor(exp_3, sum_4);  exp_3 = sum_4 = None
        expand_12 = torch.ops.aten.expand.default(div_5, [2, 2, 32, 32]);  div_5 = None
        view_63 = torch.ops.aten.reshape.default(expand_12, [4, 32, 32]);  expand_12 = None
        expand_13 = torch.ops.aten.expand.default(permute_27, [2, 2, 32, 64]);  permute_27 = None
        clone_12 = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_64 = torch.ops.aten.reshape.default(clone_12, [4, 32, 64]);  clone_12 = None
        bmm_5 = torch.ops.aten.bmm.default(view_63, view_64);  view_63 = view_64 = None
        view_65 = torch.ops.aten.reshape.default(bmm_5, [2, 2, 32, 64]);  bmm_5 = None
        permute_35 = torch.ops.aten.permute.default(view_65, [0, 2, 1, 3]);  view_65 = None
        clone_13 = torch.ops.aten.clone.default(permute_35, memory_format = torch.contiguous_format);  permute_35 = None
        view_66 = torch.ops.aten.reshape.default(view_59, [2, -1, 2, 64]);  view_59 = None
        cat_1 = torch.ops.aten.cat.default([clone_13, view_66], 2);  clone_13 = view_66 = None
        view_67 = torch.ops.aten.reshape.default(cat_1, [2, 32, 256]);  cat_1 = None
        view_68 = torch.ops.aten.reshape.default(view_67, [64, 256]);  view_67 = None
        permute_36 = self._frozen_param301
        addmm_12 = torch.ops.aten.addmm.default(arg44_1, view_68, permute_36);  arg44_1 = view_68 = permute_36 = None
        view_69 = torch.ops.aten.reshape.default(addmm_12, [2, 32, 256]);  addmm_12 = None
        add_23 = torch.ops.aten.add.Tensor(view_69, add_17);  view_69 = add_17 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_23, [2], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_24 = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        sub_7 = torch.ops.aten.sub.Tensor(add_23, getitem_7);  add_23 = getitem_7 = None
        mul_11 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_3);  sub_7 = rsqrt_3 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, arg45_1);  mul_11 = arg45_1 = None
        add_25 = torch.ops.aten.add.Tensor(mul_12, arg46_1);  mul_12 = arg46_1 = None
        view_70 = torch.ops.aten.reshape.default(add_25, [64, 256])
        permute_37 = self._frozen_param302
        addmm_13 = torch.ops.aten.addmm.default(arg48_1, view_70, permute_37);  arg48_1 = view_70 = permute_37 = None
        view_71 = torch.ops.aten.reshape.default(addmm_13, [2, 32, 1024]);  addmm_13 = None
        mul_13 = torch.ops.aten.mul.Tensor(view_71, 0.5)
        mul_14 = torch.ops.aten.mul.Tensor(view_71, 0.7071067811865476);  view_71 = None
        erf_1 = torch.ops.aten.erf.default(mul_14);  mul_14 = None
        add_26 = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_15 = torch.ops.aten.mul.Tensor(mul_13, add_26);  mul_13 = add_26 = None
        view_72 = torch.ops.aten.reshape.default(mul_15, [64, 1024]);  mul_15 = None
        permute_38 = self._frozen_param303
        addmm_14 = torch.ops.aten.addmm.default(arg50_1, view_72, permute_38);  arg50_1 = view_72 = permute_38 = None
        view_73 = torch.ops.aten.reshape.default(addmm_14, [2, 32, 256]);  addmm_14 = None
        add_27 = torch.ops.aten.add.Tensor(view_73, add_25);  view_73 = add_25 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_8 = torch.ops.aten.sub.Tensor(add_27, getitem_9);  add_27 = getitem_9 = None
        mul_16 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_4);  sub_8 = rsqrt_4 = None
        mul_17 = torch.ops.aten.mul.Tensor(mul_16, arg51_1);  mul_16 = arg51_1 = None
        add_29 = torch.ops.aten.add.Tensor(mul_17, arg52_1);  mul_17 = arg52_1 = None
        view_74 = torch.ops.aten.reshape.default(add_29, [64, 256])
        cat_default_19 = self._frozen_param400
        permute_41 = torch.ops.aten.permute.default(add_29, [0, 2, 1])
        convolution_4 = torch.ops.aten.convolution.default(permute_41, arg57_1, None, [1], [4], [1], False, [0], 256);  permute_41 = arg57_1 = None
        add_tensor_9 = self._frozen_param386
        convolution_default_9 = torch.ops.aten.convolution.default(convolution_4, arg58_1, add_tensor_9, [1], [0], [1], False, [0], 1);  convolution_4 = arg58_1 = add_tensor_9 = None
        permute_43 = self._frozen_param306
        addmm_17 = torch.ops.aten.addmm.default(arg61_1, view_74, permute_43);  arg61_1 = permute_43 = None
        view_79 = torch.ops.aten.reshape.default(addmm_17, [2, 32, 128]);  addmm_17 = None
        view_80 = torch.ops.aten.reshape.default(view_79, [2, 32, -1, 64])
        permute_44 = torch.ops.aten.permute.default(view_80, [0, 2, 1, 3]);  view_80 = None
        permute_47 = torch.ops.aten.permute.default(convolution_default_9, [0, 2, 1]);  convolution_default_9 = None
        mul_18 = torch.ops.aten.mul.Tensor(permute_47, view_79);  permute_47 = view_79 = None
        clone_14 = torch.ops.aten.clone.default(mul_18, memory_format = torch.contiguous_format);  mul_18 = None
        view_83 = torch.ops.aten.reshape.default(clone_14, [64, 128]);  clone_14 = None
        permute_48 = self._frozen_param307
        mm_2 = torch.ops.aten.mm.default(view_83, permute_48);  view_83 = permute_48 = None
        add_31 = torch.ops.aten.add.Tensor(mm_2, arg63_1);  mm_2 = arg63_1 = None
        view_84 = torch.ops.aten.reshape.default(add_31, [2, 32, 18]);  add_31 = None
        view_85 = torch.ops.aten.reshape.default(view_84, [-1, 9, 1]);  view_84 = None
        amax_4 = torch.ops.aten.amax.default(view_85, [1], True)
        sub_9 = torch.ops.aten.sub.Tensor(view_85, amax_4);  view_85 = amax_4 = None
        exp_4 = torch.ops.aten.exp.default(sub_9);  sub_9 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(exp_4, [1], True)
        div_6 = torch.ops.aten.div.Tensor(exp_4, sum_5);  exp_4 = sum_5 = None
        cat_default_18 = self._frozen_param401
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_19, view_74, cat_default_18);  cat_default_19 = view_74 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [128, 128, 128], 1);  addmm_default_9 = None
        getitem_77 = split_with_sizes_default_9[0]
        getitem_78 = split_with_sizes_default_9[1]
        view_75 = torch.ops.aten.reshape.default(getitem_78, [2, 32, 128]);  getitem_78 = None
        view_81 = torch.ops.aten.reshape.default(view_75, [2, 32, -1, 64]);  view_75 = None
        permute_45 = torch.ops.aten.permute.default(view_81, [0, 2, 1, 3]);  view_81 = None
        getitem_79 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_77 = torch.ops.aten.reshape.default(getitem_79, [2, 32, 128]);  getitem_79 = None
        view_82 = torch.ops.aten.reshape.default(view_77, [2, 32, -1, 64]);  view_77 = None
        permute_46 = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None
        view_87 = torch.ops.aten.reshape.default(getitem_77, [2, 32, 128]);  getitem_77 = None
        permute_50 = torch.ops.aten.permute.default(view_87, [0, 2, 1]);  view_87 = None
        clone_15 = torch.ops.aten.clone.default(permute_50, memory_format = torch.contiguous_format);  permute_50 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(clone_15, -1);  clone_15 = None
        constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(unsqueeze_23, [0, 0, 4, 4], 0.0);  unsqueeze_23 = None
        index_3 = torch.ops.aten.index.Tensor(constant_pad_nd_2, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_2 = None
        permute_51 = torch.ops.aten.permute.default(index_3, [0, 1, 2, 4, 3, 5]);  index_3 = None
        view_89 = torch.ops.aten.reshape.default(permute_51, [2, 1152, 32]);  permute_51 = None
        permute_52 = torch.ops.aten.permute.default(view_89, [0, 2, 1]);  view_89 = None
        view_90 = torch.ops.aten.reshape.default(permute_52, [2, 32, 128, 9]);  permute_52 = None
        clone_16 = torch.ops.aten.clone.default(view_90, memory_format = torch.contiguous_format);  view_90 = None
        view_91 = torch.ops.aten.reshape.default(clone_16, [128, 64, 9]);  clone_16 = None
        expand_14 = torch.ops.aten.expand.default(view_91, [128, 64, 9]);  view_91 = None
        expand_15 = torch.ops.aten.expand.default(div_6, [128, 9, 1]);  div_6 = None
        bmm_6 = torch.ops.aten.bmm.default(expand_14, expand_15);  expand_14 = expand_15 = None
        view_95 = torch.ops.aten.reshape.default(bmm_6, [-1, 128]);  bmm_6 = None
        permute_53 = torch.ops.aten.permute.default(permute_45, [0, 1, 3, 2]);  permute_45 = None
        expand_16 = torch.ops.aten.expand.default(permute_44, [2, 2, 32, 64]);  permute_44 = None
        clone_17 = torch.ops.aten.clone.default(expand_16, memory_format = torch.contiguous_format);  expand_16 = None
        view_96 = torch.ops.aten.reshape.default(clone_17, [4, 32, 64]);  clone_17 = None
        expand_17 = torch.ops.aten.expand.default(permute_53, [2, 2, 64, 32]);  permute_53 = None
        clone_18 = torch.ops.aten.clone.default(expand_17, memory_format = torch.contiguous_format);  expand_17 = None
        view_97 = torch.ops.aten.reshape.default(clone_18, [4, 64, 32]);  clone_18 = None
        bmm_7 = torch.ops.aten.bmm.default(view_96, view_97);  view_96 = view_97 = None
        view_98 = torch.ops.aten.reshape.default(bmm_7, [2, 2, 32, 32]);  bmm_7 = None
        div_7 = torch.ops.aten.div.Tensor(view_98, 8.0);  view_98 = None
        add_34 = torch.ops.aten.add.Tensor(div_7, where);  div_7 = None
        amax_5 = torch.ops.aten.amax.default(add_34, [-1], True)
        sub_10 = torch.ops.aten.sub.Tensor(add_34, amax_5);  add_34 = amax_5 = None
        exp_5 = torch.ops.aten.exp.default(sub_10);  sub_10 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(exp_5, [-1], True)
        div_8 = torch.ops.aten.div.Tensor(exp_5, sum_6);  exp_5 = sum_6 = None
        expand_18 = torch.ops.aten.expand.default(div_8, [2, 2, 32, 32]);  div_8 = None
        view_99 = torch.ops.aten.reshape.default(expand_18, [4, 32, 32]);  expand_18 = None
        expand_19 = torch.ops.aten.expand.default(permute_46, [2, 2, 32, 64]);  permute_46 = None
        clone_19 = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_100 = torch.ops.aten.reshape.default(clone_19, [4, 32, 64]);  clone_19 = None
        bmm_8 = torch.ops.aten.bmm.default(view_99, view_100);  view_99 = view_100 = None
        view_101 = torch.ops.aten.reshape.default(bmm_8, [2, 2, 32, 64]);  bmm_8 = None
        permute_54 = torch.ops.aten.permute.default(view_101, [0, 2, 1, 3]);  view_101 = None
        clone_20 = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format);  permute_54 = None
        view_102 = torch.ops.aten.reshape.default(view_95, [2, -1, 2, 64]);  view_95 = None
        cat_2 = torch.ops.aten.cat.default([clone_20, view_102], 2);  clone_20 = view_102 = None
        view_103 = torch.ops.aten.reshape.default(cat_2, [2, 32, 256]);  cat_2 = None
        view_104 = torch.ops.aten.reshape.default(view_103, [64, 256]);  view_103 = None
        permute_55 = self._frozen_param309
        addmm_19 = torch.ops.aten.addmm.default(arg67_1, view_104, permute_55);  arg67_1 = view_104 = permute_55 = None
        view_105 = torch.ops.aten.reshape.default(addmm_19, [2, 32, 256]);  addmm_19 = None
        add_35 = torch.ops.aten.add.Tensor(view_105, add_29);  view_105 = add_29 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_36 = torch.ops.aten.add.Tensor(getitem_10, 1e-12);  getitem_10 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        sub_11 = torch.ops.aten.sub.Tensor(add_35, getitem_11);  add_35 = getitem_11 = None
        mul_19 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_5);  sub_11 = rsqrt_5 = None
        mul_20 = torch.ops.aten.mul.Tensor(mul_19, arg68_1);  mul_19 = arg68_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_20, arg69_1);  mul_20 = arg69_1 = None
        view_106 = torch.ops.aten.reshape.default(add_37, [64, 256])
        permute_56 = self._frozen_param310
        addmm_20 = torch.ops.aten.addmm.default(arg71_1, view_106, permute_56);  arg71_1 = view_106 = permute_56 = None
        view_107 = torch.ops.aten.reshape.default(addmm_20, [2, 32, 1024]);  addmm_20 = None
        mul_21 = torch.ops.aten.mul.Tensor(view_107, 0.5)
        mul_22 = torch.ops.aten.mul.Tensor(view_107, 0.7071067811865476);  view_107 = None
        erf_2 = torch.ops.aten.erf.default(mul_22);  mul_22 = None
        add_38 = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_23 = torch.ops.aten.mul.Tensor(mul_21, add_38);  mul_21 = add_38 = None
        view_108 = torch.ops.aten.reshape.default(mul_23, [64, 1024]);  mul_23 = None
        permute_57 = self._frozen_param311
        addmm_21 = torch.ops.aten.addmm.default(arg73_1, view_108, permute_57);  arg73_1 = view_108 = permute_57 = None
        view_109 = torch.ops.aten.reshape.default(addmm_21, [2, 32, 256]);  addmm_21 = None
        add_39 = torch.ops.aten.add.Tensor(view_109, add_37);  view_109 = add_37 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_39, [2], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_40 = torch.ops.aten.add.Tensor(getitem_12, 1e-12);  getitem_12 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        sub_12 = torch.ops.aten.sub.Tensor(add_39, getitem_13);  add_39 = getitem_13 = None
        mul_24 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_6);  sub_12 = rsqrt_6 = None
        mul_25 = torch.ops.aten.mul.Tensor(mul_24, arg74_1);  mul_24 = arg74_1 = None
        add_41 = torch.ops.aten.add.Tensor(mul_25, arg75_1);  mul_25 = arg75_1 = None
        view_110 = torch.ops.aten.reshape.default(add_41, [64, 256])
        cat_default_17 = self._frozen_param402
        permute_60 = torch.ops.aten.permute.default(add_41, [0, 2, 1])
        convolution_6 = torch.ops.aten.convolution.default(permute_60, arg80_1, None, [1], [4], [1], False, [0], 256);  permute_60 = arg80_1 = None
        add_tensor_8 = self._frozen_param387
        convolution_default_8 = torch.ops.aten.convolution.default(convolution_6, arg81_1, add_tensor_8, [1], [0], [1], False, [0], 1);  convolution_6 = arg81_1 = add_tensor_8 = None
        permute_62 = self._frozen_param314
        addmm_24 = torch.ops.aten.addmm.default(arg84_1, view_110, permute_62);  arg84_1 = permute_62 = None
        view_115 = torch.ops.aten.reshape.default(addmm_24, [2, 32, 128]);  addmm_24 = None
        view_116 = torch.ops.aten.reshape.default(view_115, [2, 32, -1, 64])
        permute_63 = torch.ops.aten.permute.default(view_116, [0, 2, 1, 3]);  view_116 = None
        permute_66 = torch.ops.aten.permute.default(convolution_default_8, [0, 2, 1]);  convolution_default_8 = None
        mul_26 = torch.ops.aten.mul.Tensor(permute_66, view_115);  permute_66 = view_115 = None
        clone_21 = torch.ops.aten.clone.default(mul_26, memory_format = torch.contiguous_format);  mul_26 = None
        view_119 = torch.ops.aten.reshape.default(clone_21, [64, 128]);  clone_21 = None
        permute_67 = self._frozen_param315
        mm_3 = torch.ops.aten.mm.default(view_119, permute_67);  view_119 = permute_67 = None
        add_43 = torch.ops.aten.add.Tensor(mm_3, arg86_1);  mm_3 = arg86_1 = None
        view_120 = torch.ops.aten.reshape.default(add_43, [2, 32, 18]);  add_43 = None
        view_121 = torch.ops.aten.reshape.default(view_120, [-1, 9, 1]);  view_120 = None
        amax_6 = torch.ops.aten.amax.default(view_121, [1], True)
        sub_13 = torch.ops.aten.sub.Tensor(view_121, amax_6);  view_121 = amax_6 = None
        exp_6 = torch.ops.aten.exp.default(sub_13);  sub_13 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(exp_6, [1], True)
        div_9 = torch.ops.aten.div.Tensor(exp_6, sum_7);  exp_6 = sum_7 = None
        cat_default_16 = self._frozen_param403
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_17, view_110, cat_default_16);  cat_default_17 = view_110 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [128, 128, 128], 1);  addmm_default_8 = None
        getitem_74 = split_with_sizes_default_8[0]
        getitem_75 = split_with_sizes_default_8[1]
        view_111 = torch.ops.aten.reshape.default(getitem_75, [2, 32, 128]);  getitem_75 = None
        view_117 = torch.ops.aten.reshape.default(view_111, [2, 32, -1, 64]);  view_111 = None
        permute_64 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None
        getitem_76 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_113 = torch.ops.aten.reshape.default(getitem_76, [2, 32, 128]);  getitem_76 = None
        view_118 = torch.ops.aten.reshape.default(view_113, [2, 32, -1, 64]);  view_113 = None
        permute_65 = torch.ops.aten.permute.default(view_118, [0, 2, 1, 3]);  view_118 = None
        view_123 = torch.ops.aten.reshape.default(getitem_74, [2, 32, 128]);  getitem_74 = None
        permute_69 = torch.ops.aten.permute.default(view_123, [0, 2, 1]);  view_123 = None
        clone_22 = torch.ops.aten.clone.default(permute_69, memory_format = torch.contiguous_format);  permute_69 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(clone_22, -1);  clone_22 = None
        constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(unsqueeze_30, [0, 0, 4, 4], 0.0);  unsqueeze_30 = None
        index_4 = torch.ops.aten.index.Tensor(constant_pad_nd_3, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_3 = None
        permute_70 = torch.ops.aten.permute.default(index_4, [0, 1, 2, 4, 3, 5]);  index_4 = None
        view_125 = torch.ops.aten.reshape.default(permute_70, [2, 1152, 32]);  permute_70 = None
        permute_71 = torch.ops.aten.permute.default(view_125, [0, 2, 1]);  view_125 = None
        view_126 = torch.ops.aten.reshape.default(permute_71, [2, 32, 128, 9]);  permute_71 = None
        clone_23 = torch.ops.aten.clone.default(view_126, memory_format = torch.contiguous_format);  view_126 = None
        view_127 = torch.ops.aten.reshape.default(clone_23, [128, 64, 9]);  clone_23 = None
        expand_20 = torch.ops.aten.expand.default(view_127, [128, 64, 9]);  view_127 = None
        expand_21 = torch.ops.aten.expand.default(div_9, [128, 9, 1]);  div_9 = None
        bmm_9 = torch.ops.aten.bmm.default(expand_20, expand_21);  expand_20 = expand_21 = None
        view_131 = torch.ops.aten.reshape.default(bmm_9, [-1, 128]);  bmm_9 = None
        permute_72 = torch.ops.aten.permute.default(permute_64, [0, 1, 3, 2]);  permute_64 = None
        expand_22 = torch.ops.aten.expand.default(permute_63, [2, 2, 32, 64]);  permute_63 = None
        clone_24 = torch.ops.aten.clone.default(expand_22, memory_format = torch.contiguous_format);  expand_22 = None
        view_132 = torch.ops.aten.reshape.default(clone_24, [4, 32, 64]);  clone_24 = None
        expand_23 = torch.ops.aten.expand.default(permute_72, [2, 2, 64, 32]);  permute_72 = None
        clone_25 = torch.ops.aten.clone.default(expand_23, memory_format = torch.contiguous_format);  expand_23 = None
        view_133 = torch.ops.aten.reshape.default(clone_25, [4, 64, 32]);  clone_25 = None
        bmm_10 = torch.ops.aten.bmm.default(view_132, view_133);  view_132 = view_133 = None
        view_134 = torch.ops.aten.reshape.default(bmm_10, [2, 2, 32, 32]);  bmm_10 = None
        div_10 = torch.ops.aten.div.Tensor(view_134, 8.0);  view_134 = None
        add_46 = torch.ops.aten.add.Tensor(div_10, where);  div_10 = None
        amax_7 = torch.ops.aten.amax.default(add_46, [-1], True)
        sub_14 = torch.ops.aten.sub.Tensor(add_46, amax_7);  add_46 = amax_7 = None
        exp_7 = torch.ops.aten.exp.default(sub_14);  sub_14 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(exp_7, [-1], True)
        div_11 = torch.ops.aten.div.Tensor(exp_7, sum_8);  exp_7 = sum_8 = None
        expand_24 = torch.ops.aten.expand.default(div_11, [2, 2, 32, 32]);  div_11 = None
        view_135 = torch.ops.aten.reshape.default(expand_24, [4, 32, 32]);  expand_24 = None
        expand_25 = torch.ops.aten.expand.default(permute_65, [2, 2, 32, 64]);  permute_65 = None
        clone_26 = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_136 = torch.ops.aten.reshape.default(clone_26, [4, 32, 64]);  clone_26 = None
        bmm_11 = torch.ops.aten.bmm.default(view_135, view_136);  view_135 = view_136 = None
        view_137 = torch.ops.aten.reshape.default(bmm_11, [2, 2, 32, 64]);  bmm_11 = None
        permute_73 = torch.ops.aten.permute.default(view_137, [0, 2, 1, 3]);  view_137 = None
        clone_27 = torch.ops.aten.clone.default(permute_73, memory_format = torch.contiguous_format);  permute_73 = None
        view_138 = torch.ops.aten.reshape.default(view_131, [2, -1, 2, 64]);  view_131 = None
        cat_3 = torch.ops.aten.cat.default([clone_27, view_138], 2);  clone_27 = view_138 = None
        view_139 = torch.ops.aten.reshape.default(cat_3, [2, 32, 256]);  cat_3 = None
        view_140 = torch.ops.aten.reshape.default(view_139, [64, 256]);  view_139 = None
        permute_74 = self._frozen_param317
        addmm_26 = torch.ops.aten.addmm.default(arg90_1, view_140, permute_74);  arg90_1 = view_140 = permute_74 = None
        view_141 = torch.ops.aten.reshape.default(addmm_26, [2, 32, 256]);  addmm_26 = None
        add_47 = torch.ops.aten.add.Tensor(view_141, add_41);  view_141 = add_41 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_47, [2], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_48 = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        sub_15 = torch.ops.aten.sub.Tensor(add_47, getitem_15);  add_47 = getitem_15 = None
        mul_27 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_7);  sub_15 = rsqrt_7 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_27, arg91_1);  mul_27 = arg91_1 = None
        add_49 = torch.ops.aten.add.Tensor(mul_28, arg92_1);  mul_28 = arg92_1 = None
        view_142 = torch.ops.aten.reshape.default(add_49, [64, 256])
        permute_75 = self._frozen_param318
        addmm_27 = torch.ops.aten.addmm.default(arg94_1, view_142, permute_75);  arg94_1 = view_142 = permute_75 = None
        view_143 = torch.ops.aten.reshape.default(addmm_27, [2, 32, 1024]);  addmm_27 = None
        mul_29 = torch.ops.aten.mul.Tensor(view_143, 0.5)
        mul_30 = torch.ops.aten.mul.Tensor(view_143, 0.7071067811865476);  view_143 = None
        erf_3 = torch.ops.aten.erf.default(mul_30);  mul_30 = None
        add_50 = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_31 = torch.ops.aten.mul.Tensor(mul_29, add_50);  mul_29 = add_50 = None
        view_144 = torch.ops.aten.reshape.default(mul_31, [64, 1024]);  mul_31 = None
        permute_76 = self._frozen_param319
        addmm_28 = torch.ops.aten.addmm.default(arg96_1, view_144, permute_76);  arg96_1 = view_144 = permute_76 = None
        view_145 = torch.ops.aten.reshape.default(addmm_28, [2, 32, 256]);  addmm_28 = None
        add_51 = torch.ops.aten.add.Tensor(view_145, add_49);  view_145 = add_49 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_52 = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        sub_16 = torch.ops.aten.sub.Tensor(add_51, getitem_17);  add_51 = getitem_17 = None
        mul_32 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_8);  sub_16 = rsqrt_8 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, arg97_1);  mul_32 = arg97_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_33, arg98_1);  mul_33 = arg98_1 = None
        view_146 = torch.ops.aten.reshape.default(add_53, [64, 256])
        cat_default_15 = self._frozen_param404
        permute_79 = torch.ops.aten.permute.default(add_53, [0, 2, 1])
        convolution_8 = torch.ops.aten.convolution.default(permute_79, arg103_1, None, [1], [4], [1], False, [0], 256);  permute_79 = arg103_1 = None
        add_tensor_7 = self._frozen_param388
        convolution_default_7 = torch.ops.aten.convolution.default(convolution_8, arg104_1, add_tensor_7, [1], [0], [1], False, [0], 1);  convolution_8 = arg104_1 = add_tensor_7 = None
        permute_81 = self._frozen_param322
        addmm_31 = torch.ops.aten.addmm.default(arg107_1, view_146, permute_81);  arg107_1 = permute_81 = None
        view_151 = torch.ops.aten.reshape.default(addmm_31, [2, 32, 128]);  addmm_31 = None
        view_152 = torch.ops.aten.reshape.default(view_151, [2, 32, -1, 64])
        permute_82 = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        permute_85 = torch.ops.aten.permute.default(convolution_default_7, [0, 2, 1]);  convolution_default_7 = None
        mul_34 = torch.ops.aten.mul.Tensor(permute_85, view_151);  permute_85 = view_151 = None
        clone_28 = torch.ops.aten.clone.default(mul_34, memory_format = torch.contiguous_format);  mul_34 = None
        view_155 = torch.ops.aten.reshape.default(clone_28, [64, 128]);  clone_28 = None
        permute_86 = self._frozen_param323
        mm_4 = torch.ops.aten.mm.default(view_155, permute_86);  view_155 = permute_86 = None
        add_55 = torch.ops.aten.add.Tensor(mm_4, arg109_1);  mm_4 = arg109_1 = None
        view_156 = torch.ops.aten.reshape.default(add_55, [2, 32, 18]);  add_55 = None
        view_157 = torch.ops.aten.reshape.default(view_156, [-1, 9, 1]);  view_156 = None
        amax_8 = torch.ops.aten.amax.default(view_157, [1], True)
        sub_17 = torch.ops.aten.sub.Tensor(view_157, amax_8);  view_157 = amax_8 = None
        exp_8 = torch.ops.aten.exp.default(sub_17);  sub_17 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(exp_8, [1], True)
        div_12 = torch.ops.aten.div.Tensor(exp_8, sum_9);  exp_8 = sum_9 = None
        cat_default_14 = self._frozen_param405
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_15, view_146, cat_default_14);  cat_default_15 = view_146 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [128, 128, 128], 1);  addmm_default_7 = None
        getitem_71 = split_with_sizes_default_7[0]
        getitem_72 = split_with_sizes_default_7[1]
        view_147 = torch.ops.aten.reshape.default(getitem_72, [2, 32, 128]);  getitem_72 = None
        view_153 = torch.ops.aten.reshape.default(view_147, [2, 32, -1, 64]);  view_147 = None
        permute_83 = torch.ops.aten.permute.default(view_153, [0, 2, 1, 3]);  view_153 = None
        getitem_73 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_149 = torch.ops.aten.reshape.default(getitem_73, [2, 32, 128]);  getitem_73 = None
        view_154 = torch.ops.aten.reshape.default(view_149, [2, 32, -1, 64]);  view_149 = None
        permute_84 = torch.ops.aten.permute.default(view_154, [0, 2, 1, 3]);  view_154 = None
        view_159 = torch.ops.aten.reshape.default(getitem_71, [2, 32, 128]);  getitem_71 = None
        permute_88 = torch.ops.aten.permute.default(view_159, [0, 2, 1]);  view_159 = None
        clone_29 = torch.ops.aten.clone.default(permute_88, memory_format = torch.contiguous_format);  permute_88 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(clone_29, -1);  clone_29 = None
        constant_pad_nd_4 = torch.ops.aten.constant_pad_nd.default(unsqueeze_37, [0, 0, 4, 4], 0.0);  unsqueeze_37 = None
        index_5 = torch.ops.aten.index.Tensor(constant_pad_nd_4, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_4 = None
        permute_89 = torch.ops.aten.permute.default(index_5, [0, 1, 2, 4, 3, 5]);  index_5 = None
        view_161 = torch.ops.aten.reshape.default(permute_89, [2, 1152, 32]);  permute_89 = None
        permute_90 = torch.ops.aten.permute.default(view_161, [0, 2, 1]);  view_161 = None
        view_162 = torch.ops.aten.reshape.default(permute_90, [2, 32, 128, 9]);  permute_90 = None
        clone_30 = torch.ops.aten.clone.default(view_162, memory_format = torch.contiguous_format);  view_162 = None
        view_163 = torch.ops.aten.reshape.default(clone_30, [128, 64, 9]);  clone_30 = None
        expand_26 = torch.ops.aten.expand.default(view_163, [128, 64, 9]);  view_163 = None
        expand_27 = torch.ops.aten.expand.default(div_12, [128, 9, 1]);  div_12 = None
        bmm_12 = torch.ops.aten.bmm.default(expand_26, expand_27);  expand_26 = expand_27 = None
        view_167 = torch.ops.aten.reshape.default(bmm_12, [-1, 128]);  bmm_12 = None
        permute_91 = torch.ops.aten.permute.default(permute_83, [0, 1, 3, 2]);  permute_83 = None
        expand_28 = torch.ops.aten.expand.default(permute_82, [2, 2, 32, 64]);  permute_82 = None
        clone_31 = torch.ops.aten.clone.default(expand_28, memory_format = torch.contiguous_format);  expand_28 = None
        view_168 = torch.ops.aten.reshape.default(clone_31, [4, 32, 64]);  clone_31 = None
        expand_29 = torch.ops.aten.expand.default(permute_91, [2, 2, 64, 32]);  permute_91 = None
        clone_32 = torch.ops.aten.clone.default(expand_29, memory_format = torch.contiguous_format);  expand_29 = None
        view_169 = torch.ops.aten.reshape.default(clone_32, [4, 64, 32]);  clone_32 = None
        bmm_13 = torch.ops.aten.bmm.default(view_168, view_169);  view_168 = view_169 = None
        view_170 = torch.ops.aten.reshape.default(bmm_13, [2, 2, 32, 32]);  bmm_13 = None
        div_13 = torch.ops.aten.div.Tensor(view_170, 8.0);  view_170 = None
        add_58 = torch.ops.aten.add.Tensor(div_13, where);  div_13 = None
        amax_9 = torch.ops.aten.amax.default(add_58, [-1], True)
        sub_18 = torch.ops.aten.sub.Tensor(add_58, amax_9);  add_58 = amax_9 = None
        exp_9 = torch.ops.aten.exp.default(sub_18);  sub_18 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(exp_9, [-1], True)
        div_14 = torch.ops.aten.div.Tensor(exp_9, sum_10);  exp_9 = sum_10 = None
        expand_30 = torch.ops.aten.expand.default(div_14, [2, 2, 32, 32]);  div_14 = None
        view_171 = torch.ops.aten.reshape.default(expand_30, [4, 32, 32]);  expand_30 = None
        expand_31 = torch.ops.aten.expand.default(permute_84, [2, 2, 32, 64]);  permute_84 = None
        clone_33 = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_172 = torch.ops.aten.reshape.default(clone_33, [4, 32, 64]);  clone_33 = None
        bmm_14 = torch.ops.aten.bmm.default(view_171, view_172);  view_171 = view_172 = None
        view_173 = torch.ops.aten.reshape.default(bmm_14, [2, 2, 32, 64]);  bmm_14 = None
        permute_92 = torch.ops.aten.permute.default(view_173, [0, 2, 1, 3]);  view_173 = None
        clone_34 = torch.ops.aten.clone.default(permute_92, memory_format = torch.contiguous_format);  permute_92 = None
        view_174 = torch.ops.aten.reshape.default(view_167, [2, -1, 2, 64]);  view_167 = None
        cat_4 = torch.ops.aten.cat.default([clone_34, view_174], 2);  clone_34 = view_174 = None
        view_175 = torch.ops.aten.reshape.default(cat_4, [2, 32, 256]);  cat_4 = None
        view_176 = torch.ops.aten.reshape.default(view_175, [64, 256]);  view_175 = None
        permute_93 = self._frozen_param325
        addmm_33 = torch.ops.aten.addmm.default(arg113_1, view_176, permute_93);  arg113_1 = view_176 = permute_93 = None
        view_177 = torch.ops.aten.reshape.default(addmm_33, [2, 32, 256]);  addmm_33 = None
        add_59 = torch.ops.aten.add.Tensor(view_177, add_53);  view_177 = add_53 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_60 = torch.ops.aten.add.Tensor(getitem_18, 1e-12);  getitem_18 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        sub_19 = torch.ops.aten.sub.Tensor(add_59, getitem_19);  add_59 = getitem_19 = None
        mul_35 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_9);  sub_19 = rsqrt_9 = None
        mul_36 = torch.ops.aten.mul.Tensor(mul_35, arg114_1);  mul_35 = arg114_1 = None
        add_61 = torch.ops.aten.add.Tensor(mul_36, arg115_1);  mul_36 = arg115_1 = None
        view_178 = torch.ops.aten.reshape.default(add_61, [64, 256])
        permute_94 = self._frozen_param326
        addmm_34 = torch.ops.aten.addmm.default(arg117_1, view_178, permute_94);  arg117_1 = view_178 = permute_94 = None
        view_179 = torch.ops.aten.reshape.default(addmm_34, [2, 32, 1024]);  addmm_34 = None
        mul_37 = torch.ops.aten.mul.Tensor(view_179, 0.5)
        mul_38 = torch.ops.aten.mul.Tensor(view_179, 0.7071067811865476);  view_179 = None
        erf_4 = torch.ops.aten.erf.default(mul_38);  mul_38 = None
        add_62 = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_39 = torch.ops.aten.mul.Tensor(mul_37, add_62);  mul_37 = add_62 = None
        view_180 = torch.ops.aten.reshape.default(mul_39, [64, 1024]);  mul_39 = None
        permute_95 = self._frozen_param327
        addmm_35 = torch.ops.aten.addmm.default(arg119_1, view_180, permute_95);  arg119_1 = view_180 = permute_95 = None
        view_181 = torch.ops.aten.reshape.default(addmm_35, [2, 32, 256]);  addmm_35 = None
        add_63 = torch.ops.aten.add.Tensor(view_181, add_61);  view_181 = add_61 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_64 = torch.ops.aten.add.Tensor(getitem_20, 1e-12);  getitem_20 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        sub_20 = torch.ops.aten.sub.Tensor(add_63, getitem_21);  add_63 = getitem_21 = None
        mul_40 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_10);  sub_20 = rsqrt_10 = None
        mul_41 = torch.ops.aten.mul.Tensor(mul_40, arg120_1);  mul_40 = arg120_1 = None
        add_65 = torch.ops.aten.add.Tensor(mul_41, arg121_1);  mul_41 = arg121_1 = None
        view_182 = torch.ops.aten.reshape.default(add_65, [64, 256])
        cat_default_13 = self._frozen_param406
        permute_98 = torch.ops.aten.permute.default(add_65, [0, 2, 1])
        convolution_10 = torch.ops.aten.convolution.default(permute_98, arg126_1, None, [1], [4], [1], False, [0], 256);  permute_98 = arg126_1 = None
        add_tensor_6 = self._frozen_param389
        convolution_default_6 = torch.ops.aten.convolution.default(convolution_10, arg127_1, add_tensor_6, [1], [0], [1], False, [0], 1);  convolution_10 = arg127_1 = add_tensor_6 = None
        permute_100 = self._frozen_param330
        addmm_38 = torch.ops.aten.addmm.default(arg130_1, view_182, permute_100);  arg130_1 = permute_100 = None
        view_187 = torch.ops.aten.reshape.default(addmm_38, [2, 32, 128]);  addmm_38 = None
        view_188 = torch.ops.aten.reshape.default(view_187, [2, 32, -1, 64])
        permute_101 = torch.ops.aten.permute.default(view_188, [0, 2, 1, 3]);  view_188 = None
        permute_104 = torch.ops.aten.permute.default(convolution_default_6, [0, 2, 1]);  convolution_default_6 = None
        mul_42 = torch.ops.aten.mul.Tensor(permute_104, view_187);  permute_104 = view_187 = None
        clone_35 = torch.ops.aten.clone.default(mul_42, memory_format = torch.contiguous_format);  mul_42 = None
        view_191 = torch.ops.aten.reshape.default(clone_35, [64, 128]);  clone_35 = None
        permute_105 = self._frozen_param331
        mm_5 = torch.ops.aten.mm.default(view_191, permute_105);  view_191 = permute_105 = None
        add_67 = torch.ops.aten.add.Tensor(mm_5, arg132_1);  mm_5 = arg132_1 = None
        view_192 = torch.ops.aten.reshape.default(add_67, [2, 32, 18]);  add_67 = None
        view_193 = torch.ops.aten.reshape.default(view_192, [-1, 9, 1]);  view_192 = None
        amax_10 = torch.ops.aten.amax.default(view_193, [1], True)
        sub_21 = torch.ops.aten.sub.Tensor(view_193, amax_10);  view_193 = amax_10 = None
        exp_10 = torch.ops.aten.exp.default(sub_21);  sub_21 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(exp_10, [1], True)
        div_15 = torch.ops.aten.div.Tensor(exp_10, sum_11);  exp_10 = sum_11 = None
        cat_default_12 = self._frozen_param407
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_13, view_182, cat_default_12);  cat_default_13 = view_182 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [128, 128, 128], 1);  addmm_default_6 = None
        getitem_68 = split_with_sizes_default_6[0]
        getitem_69 = split_with_sizes_default_6[1]
        view_183 = torch.ops.aten.reshape.default(getitem_69, [2, 32, 128]);  getitem_69 = None
        view_189 = torch.ops.aten.reshape.default(view_183, [2, 32, -1, 64]);  view_183 = None
        permute_102 = torch.ops.aten.permute.default(view_189, [0, 2, 1, 3]);  view_189 = None
        getitem_70 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_185 = torch.ops.aten.reshape.default(getitem_70, [2, 32, 128]);  getitem_70 = None
        view_190 = torch.ops.aten.reshape.default(view_185, [2, 32, -1, 64]);  view_185 = None
        permute_103 = torch.ops.aten.permute.default(view_190, [0, 2, 1, 3]);  view_190 = None
        view_195 = torch.ops.aten.reshape.default(getitem_68, [2, 32, 128]);  getitem_68 = None
        permute_107 = torch.ops.aten.permute.default(view_195, [0, 2, 1]);  view_195 = None
        clone_36 = torch.ops.aten.clone.default(permute_107, memory_format = torch.contiguous_format);  permute_107 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(clone_36, -1);  clone_36 = None
        constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(unsqueeze_44, [0, 0, 4, 4], 0.0);  unsqueeze_44 = None
        index_6 = torch.ops.aten.index.Tensor(constant_pad_nd_5, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_5 = None
        permute_108 = torch.ops.aten.permute.default(index_6, [0, 1, 2, 4, 3, 5]);  index_6 = None
        view_197 = torch.ops.aten.reshape.default(permute_108, [2, 1152, 32]);  permute_108 = None
        permute_109 = torch.ops.aten.permute.default(view_197, [0, 2, 1]);  view_197 = None
        view_198 = torch.ops.aten.reshape.default(permute_109, [2, 32, 128, 9]);  permute_109 = None
        clone_37 = torch.ops.aten.clone.default(view_198, memory_format = torch.contiguous_format);  view_198 = None
        view_199 = torch.ops.aten.reshape.default(clone_37, [128, 64, 9]);  clone_37 = None
        expand_32 = torch.ops.aten.expand.default(view_199, [128, 64, 9]);  view_199 = None
        expand_33 = torch.ops.aten.expand.default(div_15, [128, 9, 1]);  div_15 = None
        bmm_15 = torch.ops.aten.bmm.default(expand_32, expand_33);  expand_32 = expand_33 = None
        view_203 = torch.ops.aten.reshape.default(bmm_15, [-1, 128]);  bmm_15 = None
        permute_110 = torch.ops.aten.permute.default(permute_102, [0, 1, 3, 2]);  permute_102 = None
        expand_34 = torch.ops.aten.expand.default(permute_101, [2, 2, 32, 64]);  permute_101 = None
        clone_38 = torch.ops.aten.clone.default(expand_34, memory_format = torch.contiguous_format);  expand_34 = None
        view_204 = torch.ops.aten.reshape.default(clone_38, [4, 32, 64]);  clone_38 = None
        expand_35 = torch.ops.aten.expand.default(permute_110, [2, 2, 64, 32]);  permute_110 = None
        clone_39 = torch.ops.aten.clone.default(expand_35, memory_format = torch.contiguous_format);  expand_35 = None
        view_205 = torch.ops.aten.reshape.default(clone_39, [4, 64, 32]);  clone_39 = None
        bmm_16 = torch.ops.aten.bmm.default(view_204, view_205);  view_204 = view_205 = None
        view_206 = torch.ops.aten.reshape.default(bmm_16, [2, 2, 32, 32]);  bmm_16 = None
        div_16 = torch.ops.aten.div.Tensor(view_206, 8.0);  view_206 = None
        add_70 = torch.ops.aten.add.Tensor(div_16, where);  div_16 = None
        amax_11 = torch.ops.aten.amax.default(add_70, [-1], True)
        sub_22 = torch.ops.aten.sub.Tensor(add_70, amax_11);  add_70 = amax_11 = None
        exp_11 = torch.ops.aten.exp.default(sub_22);  sub_22 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(exp_11, [-1], True)
        div_17 = torch.ops.aten.div.Tensor(exp_11, sum_12);  exp_11 = sum_12 = None
        expand_36 = torch.ops.aten.expand.default(div_17, [2, 2, 32, 32]);  div_17 = None
        view_207 = torch.ops.aten.reshape.default(expand_36, [4, 32, 32]);  expand_36 = None
        expand_37 = torch.ops.aten.expand.default(permute_103, [2, 2, 32, 64]);  permute_103 = None
        clone_40 = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_208 = torch.ops.aten.reshape.default(clone_40, [4, 32, 64]);  clone_40 = None
        bmm_17 = torch.ops.aten.bmm.default(view_207, view_208);  view_207 = view_208 = None
        view_209 = torch.ops.aten.reshape.default(bmm_17, [2, 2, 32, 64]);  bmm_17 = None
        permute_111 = torch.ops.aten.permute.default(view_209, [0, 2, 1, 3]);  view_209 = None
        clone_41 = torch.ops.aten.clone.default(permute_111, memory_format = torch.contiguous_format);  permute_111 = None
        view_210 = torch.ops.aten.reshape.default(view_203, [2, -1, 2, 64]);  view_203 = None
        cat_5 = torch.ops.aten.cat.default([clone_41, view_210], 2);  clone_41 = view_210 = None
        view_211 = torch.ops.aten.reshape.default(cat_5, [2, 32, 256]);  cat_5 = None
        view_212 = torch.ops.aten.reshape.default(view_211, [64, 256]);  view_211 = None
        permute_112 = self._frozen_param333
        addmm_40 = torch.ops.aten.addmm.default(arg136_1, view_212, permute_112);  arg136_1 = view_212 = permute_112 = None
        view_213 = torch.ops.aten.reshape.default(addmm_40, [2, 32, 256]);  addmm_40 = None
        add_71 = torch.ops.aten.add.Tensor(view_213, add_65);  view_213 = add_65 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_71, [2], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_72 = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        sub_23 = torch.ops.aten.sub.Tensor(add_71, getitem_23);  add_71 = getitem_23 = None
        mul_43 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_11);  sub_23 = rsqrt_11 = None
        mul_44 = torch.ops.aten.mul.Tensor(mul_43, arg137_1);  mul_43 = arg137_1 = None
        add_73 = torch.ops.aten.add.Tensor(mul_44, arg138_1);  mul_44 = arg138_1 = None
        view_214 = torch.ops.aten.reshape.default(add_73, [64, 256])
        permute_113 = self._frozen_param334
        addmm_41 = torch.ops.aten.addmm.default(arg140_1, view_214, permute_113);  arg140_1 = view_214 = permute_113 = None
        view_215 = torch.ops.aten.reshape.default(addmm_41, [2, 32, 1024]);  addmm_41 = None
        mul_45 = torch.ops.aten.mul.Tensor(view_215, 0.5)
        mul_46 = torch.ops.aten.mul.Tensor(view_215, 0.7071067811865476);  view_215 = None
        erf_5 = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_74 = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_45, add_74);  mul_45 = add_74 = None
        view_216 = torch.ops.aten.reshape.default(mul_47, [64, 1024]);  mul_47 = None
        permute_114 = self._frozen_param335
        addmm_42 = torch.ops.aten.addmm.default(arg142_1, view_216, permute_114);  arg142_1 = view_216 = permute_114 = None
        view_217 = torch.ops.aten.reshape.default(addmm_42, [2, 32, 256]);  addmm_42 = None
        add_75 = torch.ops.aten.add.Tensor(view_217, add_73);  view_217 = add_73 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_75, [2], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_76 = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        sub_24 = torch.ops.aten.sub.Tensor(add_75, getitem_25);  add_75 = getitem_25 = None
        mul_48 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_12);  sub_24 = rsqrt_12 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_48, arg143_1);  mul_48 = arg143_1 = None
        add_77 = torch.ops.aten.add.Tensor(mul_49, arg144_1);  mul_49 = arg144_1 = None
        view_218 = torch.ops.aten.reshape.default(add_77, [64, 256])
        cat_default_11 = self._frozen_param408
        permute_117 = torch.ops.aten.permute.default(add_77, [0, 2, 1])
        convolution_12 = torch.ops.aten.convolution.default(permute_117, arg149_1, None, [1], [4], [1], False, [0], 256);  permute_117 = arg149_1 = None
        add_tensor_5 = self._frozen_param390
        convolution_default_5 = torch.ops.aten.convolution.default(convolution_12, arg150_1, add_tensor_5, [1], [0], [1], False, [0], 1);  convolution_12 = arg150_1 = add_tensor_5 = None
        permute_119 = self._frozen_param338
        addmm_45 = torch.ops.aten.addmm.default(arg153_1, view_218, permute_119);  arg153_1 = permute_119 = None
        view_223 = torch.ops.aten.reshape.default(addmm_45, [2, 32, 128]);  addmm_45 = None
        view_224 = torch.ops.aten.reshape.default(view_223, [2, 32, -1, 64])
        permute_120 = torch.ops.aten.permute.default(view_224, [0, 2, 1, 3]);  view_224 = None
        permute_123 = torch.ops.aten.permute.default(convolution_default_5, [0, 2, 1]);  convolution_default_5 = None
        mul_50 = torch.ops.aten.mul.Tensor(permute_123, view_223);  permute_123 = view_223 = None
        clone_42 = torch.ops.aten.clone.default(mul_50, memory_format = torch.contiguous_format);  mul_50 = None
        view_227 = torch.ops.aten.reshape.default(clone_42, [64, 128]);  clone_42 = None
        permute_124 = self._frozen_param339
        mm_6 = torch.ops.aten.mm.default(view_227, permute_124);  view_227 = permute_124 = None
        add_79 = torch.ops.aten.add.Tensor(mm_6, arg155_1);  mm_6 = arg155_1 = None
        view_228 = torch.ops.aten.reshape.default(add_79, [2, 32, 18]);  add_79 = None
        view_229 = torch.ops.aten.reshape.default(view_228, [-1, 9, 1]);  view_228 = None
        amax_12 = torch.ops.aten.amax.default(view_229, [1], True)
        sub_25 = torch.ops.aten.sub.Tensor(view_229, amax_12);  view_229 = amax_12 = None
        exp_12 = torch.ops.aten.exp.default(sub_25);  sub_25 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(exp_12, [1], True)
        div_18 = torch.ops.aten.div.Tensor(exp_12, sum_13);  exp_12 = sum_13 = None
        cat_default_10 = self._frozen_param409
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_11, view_218, cat_default_10);  cat_default_11 = view_218 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [128, 128, 128], 1);  addmm_default_5 = None
        getitem_65 = split_with_sizes_default_5[0]
        getitem_66 = split_with_sizes_default_5[1]
        view_219 = torch.ops.aten.reshape.default(getitem_66, [2, 32, 128]);  getitem_66 = None
        view_225 = torch.ops.aten.reshape.default(view_219, [2, 32, -1, 64]);  view_219 = None
        permute_121 = torch.ops.aten.permute.default(view_225, [0, 2, 1, 3]);  view_225 = None
        getitem_67 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_221 = torch.ops.aten.reshape.default(getitem_67, [2, 32, 128]);  getitem_67 = None
        view_226 = torch.ops.aten.reshape.default(view_221, [2, 32, -1, 64]);  view_221 = None
        permute_122 = torch.ops.aten.permute.default(view_226, [0, 2, 1, 3]);  view_226 = None
        view_231 = torch.ops.aten.reshape.default(getitem_65, [2, 32, 128]);  getitem_65 = None
        permute_126 = torch.ops.aten.permute.default(view_231, [0, 2, 1]);  view_231 = None
        clone_43 = torch.ops.aten.clone.default(permute_126, memory_format = torch.contiguous_format);  permute_126 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(clone_43, -1);  clone_43 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(unsqueeze_51, [0, 0, 4, 4], 0.0);  unsqueeze_51 = None
        index_7 = torch.ops.aten.index.Tensor(constant_pad_nd_6, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_6 = None
        permute_127 = torch.ops.aten.permute.default(index_7, [0, 1, 2, 4, 3, 5]);  index_7 = None
        view_233 = torch.ops.aten.reshape.default(permute_127, [2, 1152, 32]);  permute_127 = None
        permute_128 = torch.ops.aten.permute.default(view_233, [0, 2, 1]);  view_233 = None
        view_234 = torch.ops.aten.reshape.default(permute_128, [2, 32, 128, 9]);  permute_128 = None
        clone_44 = torch.ops.aten.clone.default(view_234, memory_format = torch.contiguous_format);  view_234 = None
        view_235 = torch.ops.aten.reshape.default(clone_44, [128, 64, 9]);  clone_44 = None
        expand_38 = torch.ops.aten.expand.default(view_235, [128, 64, 9]);  view_235 = None
        expand_39 = torch.ops.aten.expand.default(div_18, [128, 9, 1]);  div_18 = None
        bmm_18 = torch.ops.aten.bmm.default(expand_38, expand_39);  expand_38 = expand_39 = None
        view_239 = torch.ops.aten.reshape.default(bmm_18, [-1, 128]);  bmm_18 = None
        permute_129 = torch.ops.aten.permute.default(permute_121, [0, 1, 3, 2]);  permute_121 = None
        expand_40 = torch.ops.aten.expand.default(permute_120, [2, 2, 32, 64]);  permute_120 = None
        clone_45 = torch.ops.aten.clone.default(expand_40, memory_format = torch.contiguous_format);  expand_40 = None
        view_240 = torch.ops.aten.reshape.default(clone_45, [4, 32, 64]);  clone_45 = None
        expand_41 = torch.ops.aten.expand.default(permute_129, [2, 2, 64, 32]);  permute_129 = None
        clone_46 = torch.ops.aten.clone.default(expand_41, memory_format = torch.contiguous_format);  expand_41 = None
        view_241 = torch.ops.aten.reshape.default(clone_46, [4, 64, 32]);  clone_46 = None
        bmm_19 = torch.ops.aten.bmm.default(view_240, view_241);  view_240 = view_241 = None
        view_242 = torch.ops.aten.reshape.default(bmm_19, [2, 2, 32, 32]);  bmm_19 = None
        div_19 = torch.ops.aten.div.Tensor(view_242, 8.0);  view_242 = None
        add_82 = torch.ops.aten.add.Tensor(div_19, where);  div_19 = None
        amax_13 = torch.ops.aten.amax.default(add_82, [-1], True)
        sub_26 = torch.ops.aten.sub.Tensor(add_82, amax_13);  add_82 = amax_13 = None
        exp_13 = torch.ops.aten.exp.default(sub_26);  sub_26 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(exp_13, [-1], True)
        div_20 = torch.ops.aten.div.Tensor(exp_13, sum_14);  exp_13 = sum_14 = None
        expand_42 = torch.ops.aten.expand.default(div_20, [2, 2, 32, 32]);  div_20 = None
        view_243 = torch.ops.aten.reshape.default(expand_42, [4, 32, 32]);  expand_42 = None
        expand_43 = torch.ops.aten.expand.default(permute_122, [2, 2, 32, 64]);  permute_122 = None
        clone_47 = torch.ops.aten.clone.default(expand_43, memory_format = torch.contiguous_format);  expand_43 = None
        view_244 = torch.ops.aten.reshape.default(clone_47, [4, 32, 64]);  clone_47 = None
        bmm_20 = torch.ops.aten.bmm.default(view_243, view_244);  view_243 = view_244 = None
        view_245 = torch.ops.aten.reshape.default(bmm_20, [2, 2, 32, 64]);  bmm_20 = None
        permute_130 = torch.ops.aten.permute.default(view_245, [0, 2, 1, 3]);  view_245 = None
        clone_48 = torch.ops.aten.clone.default(permute_130, memory_format = torch.contiguous_format);  permute_130 = None
        view_246 = torch.ops.aten.reshape.default(view_239, [2, -1, 2, 64]);  view_239 = None
        cat_6 = torch.ops.aten.cat.default([clone_48, view_246], 2);  clone_48 = view_246 = None
        view_247 = torch.ops.aten.reshape.default(cat_6, [2, 32, 256]);  cat_6 = None
        view_248 = torch.ops.aten.reshape.default(view_247, [64, 256]);  view_247 = None
        permute_131 = self._frozen_param341
        addmm_47 = torch.ops.aten.addmm.default(arg159_1, view_248, permute_131);  arg159_1 = view_248 = permute_131 = None
        view_249 = torch.ops.aten.reshape.default(addmm_47, [2, 32, 256]);  addmm_47 = None
        add_83 = torch.ops.aten.add.Tensor(view_249, add_77);  view_249 = add_77 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_84 = torch.ops.aten.add.Tensor(getitem_26, 1e-12);  getitem_26 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        sub_27 = torch.ops.aten.sub.Tensor(add_83, getitem_27);  add_83 = getitem_27 = None
        mul_51 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_13);  sub_27 = rsqrt_13 = None
        mul_52 = torch.ops.aten.mul.Tensor(mul_51, arg160_1);  mul_51 = arg160_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_52, arg161_1);  mul_52 = arg161_1 = None
        view_250 = torch.ops.aten.reshape.default(add_85, [64, 256])
        permute_132 = self._frozen_param342
        addmm_48 = torch.ops.aten.addmm.default(arg163_1, view_250, permute_132);  arg163_1 = view_250 = permute_132 = None
        view_251 = torch.ops.aten.reshape.default(addmm_48, [2, 32, 1024]);  addmm_48 = None
        mul_53 = torch.ops.aten.mul.Tensor(view_251, 0.5)
        mul_54 = torch.ops.aten.mul.Tensor(view_251, 0.7071067811865476);  view_251 = None
        erf_6 = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_86 = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_55 = torch.ops.aten.mul.Tensor(mul_53, add_86);  mul_53 = add_86 = None
        view_252 = torch.ops.aten.reshape.default(mul_55, [64, 1024]);  mul_55 = None
        permute_133 = self._frozen_param343
        addmm_49 = torch.ops.aten.addmm.default(arg165_1, view_252, permute_133);  arg165_1 = view_252 = permute_133 = None
        view_253 = torch.ops.aten.reshape.default(addmm_49, [2, 32, 256]);  addmm_49 = None
        add_87 = torch.ops.aten.add.Tensor(view_253, add_85);  view_253 = add_85 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_88 = torch.ops.aten.add.Tensor(getitem_28, 1e-12);  getitem_28 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        sub_28 = torch.ops.aten.sub.Tensor(add_87, getitem_29);  add_87 = getitem_29 = None
        mul_56 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_14);  sub_28 = rsqrt_14 = None
        mul_57 = torch.ops.aten.mul.Tensor(mul_56, arg166_1);  mul_56 = arg166_1 = None
        add_89 = torch.ops.aten.add.Tensor(mul_57, arg167_1);  mul_57 = arg167_1 = None
        view_254 = torch.ops.aten.reshape.default(add_89, [64, 256])
        cat_default_9 = self._frozen_param410
        permute_136 = torch.ops.aten.permute.default(add_89, [0, 2, 1])
        convolution_14 = torch.ops.aten.convolution.default(permute_136, arg172_1, None, [1], [4], [1], False, [0], 256);  permute_136 = arg172_1 = None
        add_tensor_4 = self._frozen_param391
        convolution_default_4 = torch.ops.aten.convolution.default(convolution_14, arg173_1, add_tensor_4, [1], [0], [1], False, [0], 1);  convolution_14 = arg173_1 = add_tensor_4 = None
        permute_138 = self._frozen_param346
        addmm_52 = torch.ops.aten.addmm.default(arg176_1, view_254, permute_138);  arg176_1 = permute_138 = None
        view_259 = torch.ops.aten.reshape.default(addmm_52, [2, 32, 128]);  addmm_52 = None
        view_260 = torch.ops.aten.reshape.default(view_259, [2, 32, -1, 64])
        permute_139 = torch.ops.aten.permute.default(view_260, [0, 2, 1, 3]);  view_260 = None
        permute_142 = torch.ops.aten.permute.default(convolution_default_4, [0, 2, 1]);  convolution_default_4 = None
        mul_58 = torch.ops.aten.mul.Tensor(permute_142, view_259);  permute_142 = view_259 = None
        clone_49 = torch.ops.aten.clone.default(mul_58, memory_format = torch.contiguous_format);  mul_58 = None
        view_263 = torch.ops.aten.reshape.default(clone_49, [64, 128]);  clone_49 = None
        permute_143 = self._frozen_param347
        mm_7 = torch.ops.aten.mm.default(view_263, permute_143);  view_263 = permute_143 = None
        add_91 = torch.ops.aten.add.Tensor(mm_7, arg178_1);  mm_7 = arg178_1 = None
        view_264 = torch.ops.aten.reshape.default(add_91, [2, 32, 18]);  add_91 = None
        view_265 = torch.ops.aten.reshape.default(view_264, [-1, 9, 1]);  view_264 = None
        amax_14 = torch.ops.aten.amax.default(view_265, [1], True)
        sub_29 = torch.ops.aten.sub.Tensor(view_265, amax_14);  view_265 = amax_14 = None
        exp_14 = torch.ops.aten.exp.default(sub_29);  sub_29 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(exp_14, [1], True)
        div_21 = torch.ops.aten.div.Tensor(exp_14, sum_15);  exp_14 = sum_15 = None
        cat_default_8 = self._frozen_param411
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_9, view_254, cat_default_8);  cat_default_9 = view_254 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [128, 128, 128], 1);  addmm_default_4 = None
        getitem_62 = split_with_sizes_default_4[0]
        getitem_63 = split_with_sizes_default_4[1]
        view_255 = torch.ops.aten.reshape.default(getitem_63, [2, 32, 128]);  getitem_63 = None
        view_261 = torch.ops.aten.reshape.default(view_255, [2, 32, -1, 64]);  view_255 = None
        permute_140 = torch.ops.aten.permute.default(view_261, [0, 2, 1, 3]);  view_261 = None
        getitem_64 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_257 = torch.ops.aten.reshape.default(getitem_64, [2, 32, 128]);  getitem_64 = None
        view_262 = torch.ops.aten.reshape.default(view_257, [2, 32, -1, 64]);  view_257 = None
        permute_141 = torch.ops.aten.permute.default(view_262, [0, 2, 1, 3]);  view_262 = None
        view_267 = torch.ops.aten.reshape.default(getitem_62, [2, 32, 128]);  getitem_62 = None
        permute_145 = torch.ops.aten.permute.default(view_267, [0, 2, 1]);  view_267 = None
        clone_50 = torch.ops.aten.clone.default(permute_145, memory_format = torch.contiguous_format);  permute_145 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(clone_50, -1);  clone_50 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(unsqueeze_58, [0, 0, 4, 4], 0.0);  unsqueeze_58 = None
        index_8 = torch.ops.aten.index.Tensor(constant_pad_nd_7, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_7 = None
        permute_146 = torch.ops.aten.permute.default(index_8, [0, 1, 2, 4, 3, 5]);  index_8 = None
        view_269 = torch.ops.aten.reshape.default(permute_146, [2, 1152, 32]);  permute_146 = None
        permute_147 = torch.ops.aten.permute.default(view_269, [0, 2, 1]);  view_269 = None
        view_270 = torch.ops.aten.reshape.default(permute_147, [2, 32, 128, 9]);  permute_147 = None
        clone_51 = torch.ops.aten.clone.default(view_270, memory_format = torch.contiguous_format);  view_270 = None
        view_271 = torch.ops.aten.reshape.default(clone_51, [128, 64, 9]);  clone_51 = None
        expand_44 = torch.ops.aten.expand.default(view_271, [128, 64, 9]);  view_271 = None
        expand_45 = torch.ops.aten.expand.default(div_21, [128, 9, 1]);  div_21 = None
        bmm_21 = torch.ops.aten.bmm.default(expand_44, expand_45);  expand_44 = expand_45 = None
        view_275 = torch.ops.aten.reshape.default(bmm_21, [-1, 128]);  bmm_21 = None
        permute_148 = torch.ops.aten.permute.default(permute_140, [0, 1, 3, 2]);  permute_140 = None
        expand_46 = torch.ops.aten.expand.default(permute_139, [2, 2, 32, 64]);  permute_139 = None
        clone_52 = torch.ops.aten.clone.default(expand_46, memory_format = torch.contiguous_format);  expand_46 = None
        view_276 = torch.ops.aten.reshape.default(clone_52, [4, 32, 64]);  clone_52 = None
        expand_47 = torch.ops.aten.expand.default(permute_148, [2, 2, 64, 32]);  permute_148 = None
        clone_53 = torch.ops.aten.clone.default(expand_47, memory_format = torch.contiguous_format);  expand_47 = None
        view_277 = torch.ops.aten.reshape.default(clone_53, [4, 64, 32]);  clone_53 = None
        bmm_22 = torch.ops.aten.bmm.default(view_276, view_277);  view_276 = view_277 = None
        view_278 = torch.ops.aten.reshape.default(bmm_22, [2, 2, 32, 32]);  bmm_22 = None
        div_22 = torch.ops.aten.div.Tensor(view_278, 8.0);  view_278 = None
        add_94 = torch.ops.aten.add.Tensor(div_22, where);  div_22 = None
        amax_15 = torch.ops.aten.amax.default(add_94, [-1], True)
        sub_30 = torch.ops.aten.sub.Tensor(add_94, amax_15);  add_94 = amax_15 = None
        exp_15 = torch.ops.aten.exp.default(sub_30);  sub_30 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(exp_15, [-1], True)
        div_23 = torch.ops.aten.div.Tensor(exp_15, sum_16);  exp_15 = sum_16 = None
        expand_48 = torch.ops.aten.expand.default(div_23, [2, 2, 32, 32]);  div_23 = None
        view_279 = torch.ops.aten.reshape.default(expand_48, [4, 32, 32]);  expand_48 = None
        expand_49 = torch.ops.aten.expand.default(permute_141, [2, 2, 32, 64]);  permute_141 = None
        clone_54 = torch.ops.aten.clone.default(expand_49, memory_format = torch.contiguous_format);  expand_49 = None
        view_280 = torch.ops.aten.reshape.default(clone_54, [4, 32, 64]);  clone_54 = None
        bmm_23 = torch.ops.aten.bmm.default(view_279, view_280);  view_279 = view_280 = None
        view_281 = torch.ops.aten.reshape.default(bmm_23, [2, 2, 32, 64]);  bmm_23 = None
        permute_149 = torch.ops.aten.permute.default(view_281, [0, 2, 1, 3]);  view_281 = None
        clone_55 = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None
        view_282 = torch.ops.aten.reshape.default(view_275, [2, -1, 2, 64]);  view_275 = None
        cat_7 = torch.ops.aten.cat.default([clone_55, view_282], 2);  clone_55 = view_282 = None
        view_283 = torch.ops.aten.reshape.default(cat_7, [2, 32, 256]);  cat_7 = None
        view_284 = torch.ops.aten.reshape.default(view_283, [64, 256]);  view_283 = None
        permute_150 = self._frozen_param349
        addmm_54 = torch.ops.aten.addmm.default(arg182_1, view_284, permute_150);  arg182_1 = view_284 = permute_150 = None
        view_285 = torch.ops.aten.reshape.default(addmm_54, [2, 32, 256]);  addmm_54 = None
        add_95 = torch.ops.aten.add.Tensor(view_285, add_89);  view_285 = add_89 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_95, [2], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_96 = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        sub_31 = torch.ops.aten.sub.Tensor(add_95, getitem_31);  add_95 = getitem_31 = None
        mul_59 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_15);  sub_31 = rsqrt_15 = None
        mul_60 = torch.ops.aten.mul.Tensor(mul_59, arg183_1);  mul_59 = arg183_1 = None
        add_97 = torch.ops.aten.add.Tensor(mul_60, arg184_1);  mul_60 = arg184_1 = None
        view_286 = torch.ops.aten.reshape.default(add_97, [64, 256])
        permute_151 = self._frozen_param350
        addmm_55 = torch.ops.aten.addmm.default(arg186_1, view_286, permute_151);  arg186_1 = view_286 = permute_151 = None
        view_287 = torch.ops.aten.reshape.default(addmm_55, [2, 32, 1024]);  addmm_55 = None
        mul_61 = torch.ops.aten.mul.Tensor(view_287, 0.5)
        mul_62 = torch.ops.aten.mul.Tensor(view_287, 0.7071067811865476);  view_287 = None
        erf_7 = torch.ops.aten.erf.default(mul_62);  mul_62 = None
        add_98 = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_61, add_98);  mul_61 = add_98 = None
        view_288 = torch.ops.aten.reshape.default(mul_63, [64, 1024]);  mul_63 = None
        permute_152 = self._frozen_param351
        addmm_56 = torch.ops.aten.addmm.default(arg188_1, view_288, permute_152);  arg188_1 = view_288 = permute_152 = None
        view_289 = torch.ops.aten.reshape.default(addmm_56, [2, 32, 256]);  addmm_56 = None
        add_99 = torch.ops.aten.add.Tensor(view_289, add_97);  view_289 = add_97 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_99, [2], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_100 = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        sub_32 = torch.ops.aten.sub.Tensor(add_99, getitem_33);  add_99 = getitem_33 = None
        mul_64 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_16);  sub_32 = rsqrt_16 = None
        mul_65 = torch.ops.aten.mul.Tensor(mul_64, arg189_1);  mul_64 = arg189_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_65, arg190_1);  mul_65 = arg190_1 = None
        view_290 = torch.ops.aten.reshape.default(add_101, [64, 256])
        cat_default_7 = self._frozen_param412
        permute_155 = torch.ops.aten.permute.default(add_101, [0, 2, 1])
        convolution_16 = torch.ops.aten.convolution.default(permute_155, arg195_1, None, [1], [4], [1], False, [0], 256);  permute_155 = arg195_1 = None
        add_tensor_3 = self._frozen_param392
        convolution_default_3 = torch.ops.aten.convolution.default(convolution_16, arg196_1, add_tensor_3, [1], [0], [1], False, [0], 1);  convolution_16 = arg196_1 = add_tensor_3 = None
        permute_157 = self._frozen_param354
        addmm_59 = torch.ops.aten.addmm.default(arg199_1, view_290, permute_157);  arg199_1 = permute_157 = None
        view_295 = torch.ops.aten.reshape.default(addmm_59, [2, 32, 128]);  addmm_59 = None
        view_296 = torch.ops.aten.reshape.default(view_295, [2, 32, -1, 64])
        permute_158 = torch.ops.aten.permute.default(view_296, [0, 2, 1, 3]);  view_296 = None
        permute_161 = torch.ops.aten.permute.default(convolution_default_3, [0, 2, 1]);  convolution_default_3 = None
        mul_66 = torch.ops.aten.mul.Tensor(permute_161, view_295);  permute_161 = view_295 = None
        clone_56 = torch.ops.aten.clone.default(mul_66, memory_format = torch.contiguous_format);  mul_66 = None
        view_299 = torch.ops.aten.reshape.default(clone_56, [64, 128]);  clone_56 = None
        permute_162 = self._frozen_param355
        mm_8 = torch.ops.aten.mm.default(view_299, permute_162);  view_299 = permute_162 = None
        add_103 = torch.ops.aten.add.Tensor(mm_8, arg201_1);  mm_8 = arg201_1 = None
        view_300 = torch.ops.aten.reshape.default(add_103, [2, 32, 18]);  add_103 = None
        view_301 = torch.ops.aten.reshape.default(view_300, [-1, 9, 1]);  view_300 = None
        amax_16 = torch.ops.aten.amax.default(view_301, [1], True)
        sub_33 = torch.ops.aten.sub.Tensor(view_301, amax_16);  view_301 = amax_16 = None
        exp_16 = torch.ops.aten.exp.default(sub_33);  sub_33 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(exp_16, [1], True)
        div_24 = torch.ops.aten.div.Tensor(exp_16, sum_17);  exp_16 = sum_17 = None
        cat_default_6 = self._frozen_param413
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_7, view_290, cat_default_6);  cat_default_7 = view_290 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [128, 128, 128], 1);  addmm_default_3 = None
        getitem_59 = split_with_sizes_default_3[0]
        getitem_60 = split_with_sizes_default_3[1]
        view_291 = torch.ops.aten.reshape.default(getitem_60, [2, 32, 128]);  getitem_60 = None
        view_297 = torch.ops.aten.reshape.default(view_291, [2, 32, -1, 64]);  view_291 = None
        permute_159 = torch.ops.aten.permute.default(view_297, [0, 2, 1, 3]);  view_297 = None
        getitem_61 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_293 = torch.ops.aten.reshape.default(getitem_61, [2, 32, 128]);  getitem_61 = None
        view_298 = torch.ops.aten.reshape.default(view_293, [2, 32, -1, 64]);  view_293 = None
        permute_160 = torch.ops.aten.permute.default(view_298, [0, 2, 1, 3]);  view_298 = None
        view_303 = torch.ops.aten.reshape.default(getitem_59, [2, 32, 128]);  getitem_59 = None
        permute_164 = torch.ops.aten.permute.default(view_303, [0, 2, 1]);  view_303 = None
        clone_57 = torch.ops.aten.clone.default(permute_164, memory_format = torch.contiguous_format);  permute_164 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(clone_57, -1);  clone_57 = None
        constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(unsqueeze_65, [0, 0, 4, 4], 0.0);  unsqueeze_65 = None
        index_9 = torch.ops.aten.index.Tensor(constant_pad_nd_8, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_8 = None
        permute_165 = torch.ops.aten.permute.default(index_9, [0, 1, 2, 4, 3, 5]);  index_9 = None
        view_305 = torch.ops.aten.reshape.default(permute_165, [2, 1152, 32]);  permute_165 = None
        permute_166 = torch.ops.aten.permute.default(view_305, [0, 2, 1]);  view_305 = None
        view_306 = torch.ops.aten.reshape.default(permute_166, [2, 32, 128, 9]);  permute_166 = None
        clone_58 = torch.ops.aten.clone.default(view_306, memory_format = torch.contiguous_format);  view_306 = None
        view_307 = torch.ops.aten.reshape.default(clone_58, [128, 64, 9]);  clone_58 = None
        expand_50 = torch.ops.aten.expand.default(view_307, [128, 64, 9]);  view_307 = None
        expand_51 = torch.ops.aten.expand.default(div_24, [128, 9, 1]);  div_24 = None
        bmm_24 = torch.ops.aten.bmm.default(expand_50, expand_51);  expand_50 = expand_51 = None
        view_311 = torch.ops.aten.reshape.default(bmm_24, [-1, 128]);  bmm_24 = None
        permute_167 = torch.ops.aten.permute.default(permute_159, [0, 1, 3, 2]);  permute_159 = None
        expand_52 = torch.ops.aten.expand.default(permute_158, [2, 2, 32, 64]);  permute_158 = None
        clone_59 = torch.ops.aten.clone.default(expand_52, memory_format = torch.contiguous_format);  expand_52 = None
        view_312 = torch.ops.aten.reshape.default(clone_59, [4, 32, 64]);  clone_59 = None
        expand_53 = torch.ops.aten.expand.default(permute_167, [2, 2, 64, 32]);  permute_167 = None
        clone_60 = torch.ops.aten.clone.default(expand_53, memory_format = torch.contiguous_format);  expand_53 = None
        view_313 = torch.ops.aten.reshape.default(clone_60, [4, 64, 32]);  clone_60 = None
        bmm_25 = torch.ops.aten.bmm.default(view_312, view_313);  view_312 = view_313 = None
        view_314 = torch.ops.aten.reshape.default(bmm_25, [2, 2, 32, 32]);  bmm_25 = None
        div_25 = torch.ops.aten.div.Tensor(view_314, 8.0);  view_314 = None
        add_106 = torch.ops.aten.add.Tensor(div_25, where);  div_25 = None
        amax_17 = torch.ops.aten.amax.default(add_106, [-1], True)
        sub_34 = torch.ops.aten.sub.Tensor(add_106, amax_17);  add_106 = amax_17 = None
        exp_17 = torch.ops.aten.exp.default(sub_34);  sub_34 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(exp_17, [-1], True)
        div_26 = torch.ops.aten.div.Tensor(exp_17, sum_18);  exp_17 = sum_18 = None
        expand_54 = torch.ops.aten.expand.default(div_26, [2, 2, 32, 32]);  div_26 = None
        view_315 = torch.ops.aten.reshape.default(expand_54, [4, 32, 32]);  expand_54 = None
        expand_55 = torch.ops.aten.expand.default(permute_160, [2, 2, 32, 64]);  permute_160 = None
        clone_61 = torch.ops.aten.clone.default(expand_55, memory_format = torch.contiguous_format);  expand_55 = None
        view_316 = torch.ops.aten.reshape.default(clone_61, [4, 32, 64]);  clone_61 = None
        bmm_26 = torch.ops.aten.bmm.default(view_315, view_316);  view_315 = view_316 = None
        view_317 = torch.ops.aten.reshape.default(bmm_26, [2, 2, 32, 64]);  bmm_26 = None
        permute_168 = torch.ops.aten.permute.default(view_317, [0, 2, 1, 3]);  view_317 = None
        clone_62 = torch.ops.aten.clone.default(permute_168, memory_format = torch.contiguous_format);  permute_168 = None
        view_318 = torch.ops.aten.reshape.default(view_311, [2, -1, 2, 64]);  view_311 = None
        cat_8 = torch.ops.aten.cat.default([clone_62, view_318], 2);  clone_62 = view_318 = None
        view_319 = torch.ops.aten.reshape.default(cat_8, [2, 32, 256]);  cat_8 = None
        view_320 = torch.ops.aten.reshape.default(view_319, [64, 256]);  view_319 = None
        permute_169 = self._frozen_param357
        addmm_61 = torch.ops.aten.addmm.default(arg205_1, view_320, permute_169);  arg205_1 = view_320 = permute_169 = None
        view_321 = torch.ops.aten.reshape.default(addmm_61, [2, 32, 256]);  addmm_61 = None
        add_107 = torch.ops.aten.add.Tensor(view_321, add_101);  view_321 = add_101 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_107, [2], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_108 = torch.ops.aten.add.Tensor(getitem_34, 1e-12);  getitem_34 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        sub_35 = torch.ops.aten.sub.Tensor(add_107, getitem_35);  add_107 = getitem_35 = None
        mul_67 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_17);  sub_35 = rsqrt_17 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, arg206_1);  mul_67 = arg206_1 = None
        add_109 = torch.ops.aten.add.Tensor(mul_68, arg207_1);  mul_68 = arg207_1 = None
        view_322 = torch.ops.aten.reshape.default(add_109, [64, 256])
        permute_170 = self._frozen_param358
        addmm_62 = torch.ops.aten.addmm.default(arg209_1, view_322, permute_170);  arg209_1 = view_322 = permute_170 = None
        view_323 = torch.ops.aten.reshape.default(addmm_62, [2, 32, 1024]);  addmm_62 = None
        mul_69 = torch.ops.aten.mul.Tensor(view_323, 0.5)
        mul_70 = torch.ops.aten.mul.Tensor(view_323, 0.7071067811865476);  view_323 = None
        erf_8 = torch.ops.aten.erf.default(mul_70);  mul_70 = None
        add_110 = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_71 = torch.ops.aten.mul.Tensor(mul_69, add_110);  mul_69 = add_110 = None
        view_324 = torch.ops.aten.reshape.default(mul_71, [64, 1024]);  mul_71 = None
        permute_171 = self._frozen_param359
        addmm_63 = torch.ops.aten.addmm.default(arg211_1, view_324, permute_171);  arg211_1 = view_324 = permute_171 = None
        view_325 = torch.ops.aten.reshape.default(addmm_63, [2, 32, 256]);  addmm_63 = None
        add_111 = torch.ops.aten.add.Tensor(view_325, add_109);  view_325 = add_109 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_111, [2], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_112 = torch.ops.aten.add.Tensor(getitem_36, 1e-12);  getitem_36 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        sub_36 = torch.ops.aten.sub.Tensor(add_111, getitem_37);  add_111 = getitem_37 = None
        mul_72 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_18);  sub_36 = rsqrt_18 = None
        mul_73 = torch.ops.aten.mul.Tensor(mul_72, arg212_1);  mul_72 = arg212_1 = None
        add_113 = torch.ops.aten.add.Tensor(mul_73, arg213_1);  mul_73 = arg213_1 = None
        view_326 = torch.ops.aten.reshape.default(add_113, [64, 256])
        cat_default_5 = self._frozen_param414
        permute_174 = torch.ops.aten.permute.default(add_113, [0, 2, 1])
        convolution_18 = torch.ops.aten.convolution.default(permute_174, arg218_1, None, [1], [4], [1], False, [0], 256);  permute_174 = arg218_1 = None
        add_tensor_2 = self._frozen_param393
        convolution_default_2 = torch.ops.aten.convolution.default(convolution_18, arg219_1, add_tensor_2, [1], [0], [1], False, [0], 1);  convolution_18 = arg219_1 = add_tensor_2 = None
        permute_176 = self._frozen_param362
        addmm_66 = torch.ops.aten.addmm.default(arg222_1, view_326, permute_176);  arg222_1 = permute_176 = None
        view_331 = torch.ops.aten.reshape.default(addmm_66, [2, 32, 128]);  addmm_66 = None
        view_332 = torch.ops.aten.reshape.default(view_331, [2, 32, -1, 64])
        permute_177 = torch.ops.aten.permute.default(view_332, [0, 2, 1, 3]);  view_332 = None
        permute_180 = torch.ops.aten.permute.default(convolution_default_2, [0, 2, 1]);  convolution_default_2 = None
        mul_74 = torch.ops.aten.mul.Tensor(permute_180, view_331);  permute_180 = view_331 = None
        clone_63 = torch.ops.aten.clone.default(mul_74, memory_format = torch.contiguous_format);  mul_74 = None
        view_335 = torch.ops.aten.reshape.default(clone_63, [64, 128]);  clone_63 = None
        permute_181 = self._frozen_param363
        mm_9 = torch.ops.aten.mm.default(view_335, permute_181);  view_335 = permute_181 = None
        add_115 = torch.ops.aten.add.Tensor(mm_9, arg224_1);  mm_9 = arg224_1 = None
        view_336 = torch.ops.aten.reshape.default(add_115, [2, 32, 18]);  add_115 = None
        view_337 = torch.ops.aten.reshape.default(view_336, [-1, 9, 1]);  view_336 = None
        amax_18 = torch.ops.aten.amax.default(view_337, [1], True)
        sub_37 = torch.ops.aten.sub.Tensor(view_337, amax_18);  view_337 = amax_18 = None
        exp_18 = torch.ops.aten.exp.default(sub_37);  sub_37 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(exp_18, [1], True)
        div_27 = torch.ops.aten.div.Tensor(exp_18, sum_19);  exp_18 = sum_19 = None
        cat_default_4 = self._frozen_param415
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_5, view_326, cat_default_4);  cat_default_5 = view_326 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [128, 128, 128], 1);  addmm_default_2 = None
        getitem_56 = split_with_sizes_default_2[0]
        getitem_57 = split_with_sizes_default_2[1]
        view_327 = torch.ops.aten.reshape.default(getitem_57, [2, 32, 128]);  getitem_57 = None
        view_333 = torch.ops.aten.reshape.default(view_327, [2, 32, -1, 64]);  view_327 = None
        permute_178 = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None
        getitem_58 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_329 = torch.ops.aten.reshape.default(getitem_58, [2, 32, 128]);  getitem_58 = None
        view_334 = torch.ops.aten.reshape.default(view_329, [2, 32, -1, 64]);  view_329 = None
        permute_179 = torch.ops.aten.permute.default(view_334, [0, 2, 1, 3]);  view_334 = None
        view_339 = torch.ops.aten.reshape.default(getitem_56, [2, 32, 128]);  getitem_56 = None
        permute_183 = torch.ops.aten.permute.default(view_339, [0, 2, 1]);  view_339 = None
        clone_64 = torch.ops.aten.clone.default(permute_183, memory_format = torch.contiguous_format);  permute_183 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(clone_64, -1);  clone_64 = None
        constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(unsqueeze_72, [0, 0, 4, 4], 0.0);  unsqueeze_72 = None
        index_10 = torch.ops.aten.index.Tensor(constant_pad_nd_9, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_9 = None
        permute_184 = torch.ops.aten.permute.default(index_10, [0, 1, 2, 4, 3, 5]);  index_10 = None
        view_341 = torch.ops.aten.reshape.default(permute_184, [2, 1152, 32]);  permute_184 = None
        permute_185 = torch.ops.aten.permute.default(view_341, [0, 2, 1]);  view_341 = None
        view_342 = torch.ops.aten.reshape.default(permute_185, [2, 32, 128, 9]);  permute_185 = None
        clone_65 = torch.ops.aten.clone.default(view_342, memory_format = torch.contiguous_format);  view_342 = None
        view_343 = torch.ops.aten.reshape.default(clone_65, [128, 64, 9]);  clone_65 = None
        expand_56 = torch.ops.aten.expand.default(view_343, [128, 64, 9]);  view_343 = None
        expand_57 = torch.ops.aten.expand.default(div_27, [128, 9, 1]);  div_27 = None
        bmm_27 = torch.ops.aten.bmm.default(expand_56, expand_57);  expand_56 = expand_57 = None
        view_347 = torch.ops.aten.reshape.default(bmm_27, [-1, 128]);  bmm_27 = None
        permute_186 = torch.ops.aten.permute.default(permute_178, [0, 1, 3, 2]);  permute_178 = None
        expand_58 = torch.ops.aten.expand.default(permute_177, [2, 2, 32, 64]);  permute_177 = None
        clone_66 = torch.ops.aten.clone.default(expand_58, memory_format = torch.contiguous_format);  expand_58 = None
        view_348 = torch.ops.aten.reshape.default(clone_66, [4, 32, 64]);  clone_66 = None
        expand_59 = torch.ops.aten.expand.default(permute_186, [2, 2, 64, 32]);  permute_186 = None
        clone_67 = torch.ops.aten.clone.default(expand_59, memory_format = torch.contiguous_format);  expand_59 = None
        view_349 = torch.ops.aten.reshape.default(clone_67, [4, 64, 32]);  clone_67 = None
        bmm_28 = torch.ops.aten.bmm.default(view_348, view_349);  view_348 = view_349 = None
        view_350 = torch.ops.aten.reshape.default(bmm_28, [2, 2, 32, 32]);  bmm_28 = None
        div_28 = torch.ops.aten.div.Tensor(view_350, 8.0);  view_350 = None
        add_118 = torch.ops.aten.add.Tensor(div_28, where);  div_28 = None
        amax_19 = torch.ops.aten.amax.default(add_118, [-1], True)
        sub_38 = torch.ops.aten.sub.Tensor(add_118, amax_19);  add_118 = amax_19 = None
        exp_19 = torch.ops.aten.exp.default(sub_38);  sub_38 = None
        sum_20 = torch.ops.aten.sum.dim_IntList(exp_19, [-1], True)
        div_29 = torch.ops.aten.div.Tensor(exp_19, sum_20);  exp_19 = sum_20 = None
        expand_60 = torch.ops.aten.expand.default(div_29, [2, 2, 32, 32]);  div_29 = None
        view_351 = torch.ops.aten.reshape.default(expand_60, [4, 32, 32]);  expand_60 = None
        expand_61 = torch.ops.aten.expand.default(permute_179, [2, 2, 32, 64]);  permute_179 = None
        clone_68 = torch.ops.aten.clone.default(expand_61, memory_format = torch.contiguous_format);  expand_61 = None
        view_352 = torch.ops.aten.reshape.default(clone_68, [4, 32, 64]);  clone_68 = None
        bmm_29 = torch.ops.aten.bmm.default(view_351, view_352);  view_351 = view_352 = None
        view_353 = torch.ops.aten.reshape.default(bmm_29, [2, 2, 32, 64]);  bmm_29 = None
        permute_187 = torch.ops.aten.permute.default(view_353, [0, 2, 1, 3]);  view_353 = None
        clone_69 = torch.ops.aten.clone.default(permute_187, memory_format = torch.contiguous_format);  permute_187 = None
        view_354 = torch.ops.aten.reshape.default(view_347, [2, -1, 2, 64]);  view_347 = None
        cat_9 = torch.ops.aten.cat.default([clone_69, view_354], 2);  clone_69 = view_354 = None
        view_355 = torch.ops.aten.reshape.default(cat_9, [2, 32, 256]);  cat_9 = None
        view_356 = torch.ops.aten.reshape.default(view_355, [64, 256]);  view_355 = None
        permute_188 = self._frozen_param365
        addmm_68 = torch.ops.aten.addmm.default(arg228_1, view_356, permute_188);  arg228_1 = view_356 = permute_188 = None
        view_357 = torch.ops.aten.reshape.default(addmm_68, [2, 32, 256]);  addmm_68 = None
        add_119 = torch.ops.aten.add.Tensor(view_357, add_113);  view_357 = add_113 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_119, [2], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_120 = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        sub_39 = torch.ops.aten.sub.Tensor(add_119, getitem_39);  add_119 = getitem_39 = None
        mul_75 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_19);  sub_39 = rsqrt_19 = None
        mul_76 = torch.ops.aten.mul.Tensor(mul_75, arg229_1);  mul_75 = arg229_1 = None
        add_121 = torch.ops.aten.add.Tensor(mul_76, arg230_1);  mul_76 = arg230_1 = None
        view_358 = torch.ops.aten.reshape.default(add_121, [64, 256])
        permute_189 = self._frozen_param366
        addmm_69 = torch.ops.aten.addmm.default(arg232_1, view_358, permute_189);  arg232_1 = view_358 = permute_189 = None
        view_359 = torch.ops.aten.reshape.default(addmm_69, [2, 32, 1024]);  addmm_69 = None
        mul_77 = torch.ops.aten.mul.Tensor(view_359, 0.5)
        mul_78 = torch.ops.aten.mul.Tensor(view_359, 0.7071067811865476);  view_359 = None
        erf_9 = torch.ops.aten.erf.default(mul_78);  mul_78 = None
        add_122 = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_79 = torch.ops.aten.mul.Tensor(mul_77, add_122);  mul_77 = add_122 = None
        view_360 = torch.ops.aten.reshape.default(mul_79, [64, 1024]);  mul_79 = None
        permute_190 = self._frozen_param367
        addmm_70 = torch.ops.aten.addmm.default(arg234_1, view_360, permute_190);  arg234_1 = view_360 = permute_190 = None
        view_361 = torch.ops.aten.reshape.default(addmm_70, [2, 32, 256]);  addmm_70 = None
        add_123 = torch.ops.aten.add.Tensor(view_361, add_121);  view_361 = add_121 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_123, [2], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_124 = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        sub_40 = torch.ops.aten.sub.Tensor(add_123, getitem_41);  add_123 = getitem_41 = None
        mul_80 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_20);  sub_40 = rsqrt_20 = None
        mul_81 = torch.ops.aten.mul.Tensor(mul_80, arg235_1);  mul_80 = arg235_1 = None
        add_125 = torch.ops.aten.add.Tensor(mul_81, arg236_1);  mul_81 = arg236_1 = None
        view_362 = torch.ops.aten.reshape.default(add_125, [64, 256])
        cat_default_3 = self._frozen_param416
        permute_193 = torch.ops.aten.permute.default(add_125, [0, 2, 1])
        convolution_20 = torch.ops.aten.convolution.default(permute_193, arg241_1, None, [1], [4], [1], False, [0], 256);  permute_193 = arg241_1 = None
        add_tensor_1 = self._frozen_param394
        convolution_default_1 = torch.ops.aten.convolution.default(convolution_20, arg242_1, add_tensor_1, [1], [0], [1], False, [0], 1);  convolution_20 = arg242_1 = add_tensor_1 = None
        permute_195 = self._frozen_param370
        addmm_73 = torch.ops.aten.addmm.default(arg245_1, view_362, permute_195);  arg245_1 = permute_195 = None
        view_367 = torch.ops.aten.reshape.default(addmm_73, [2, 32, 128]);  addmm_73 = None
        view_368 = torch.ops.aten.reshape.default(view_367, [2, 32, -1, 64])
        permute_196 = torch.ops.aten.permute.default(view_368, [0, 2, 1, 3]);  view_368 = None
        permute_199 = torch.ops.aten.permute.default(convolution_default_1, [0, 2, 1]);  convolution_default_1 = None
        mul_82 = torch.ops.aten.mul.Tensor(permute_199, view_367);  permute_199 = view_367 = None
        clone_70 = torch.ops.aten.clone.default(mul_82, memory_format = torch.contiguous_format);  mul_82 = None
        view_371 = torch.ops.aten.reshape.default(clone_70, [64, 128]);  clone_70 = None
        permute_200 = self._frozen_param371
        mm_10 = torch.ops.aten.mm.default(view_371, permute_200);  view_371 = permute_200 = None
        add_127 = torch.ops.aten.add.Tensor(mm_10, arg247_1);  mm_10 = arg247_1 = None
        view_372 = torch.ops.aten.reshape.default(add_127, [2, 32, 18]);  add_127 = None
        view_373 = torch.ops.aten.reshape.default(view_372, [-1, 9, 1]);  view_372 = None
        amax_20 = torch.ops.aten.amax.default(view_373, [1], True)
        sub_41 = torch.ops.aten.sub.Tensor(view_373, amax_20);  view_373 = amax_20 = None
        exp_20 = torch.ops.aten.exp.default(sub_41);  sub_41 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(exp_20, [1], True)
        div_30 = torch.ops.aten.div.Tensor(exp_20, sum_21);  exp_20 = sum_21 = None
        cat_default_2 = self._frozen_param417
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_3, view_362, cat_default_2);  cat_default_3 = view_362 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [128, 128, 128], 1);  addmm_default_1 = None
        getitem_53 = split_with_sizes_default_1[0]
        getitem_54 = split_with_sizes_default_1[1]
        view_363 = torch.ops.aten.reshape.default(getitem_54, [2, 32, 128]);  getitem_54 = None
        view_369 = torch.ops.aten.reshape.default(view_363, [2, 32, -1, 64]);  view_363 = None
        permute_197 = torch.ops.aten.permute.default(view_369, [0, 2, 1, 3]);  view_369 = None
        getitem_55 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_365 = torch.ops.aten.reshape.default(getitem_55, [2, 32, 128]);  getitem_55 = None
        view_370 = torch.ops.aten.reshape.default(view_365, [2, 32, -1, 64]);  view_365 = None
        permute_198 = torch.ops.aten.permute.default(view_370, [0, 2, 1, 3]);  view_370 = None
        view_375 = torch.ops.aten.reshape.default(getitem_53, [2, 32, 128]);  getitem_53 = None
        permute_202 = torch.ops.aten.permute.default(view_375, [0, 2, 1]);  view_375 = None
        clone_71 = torch.ops.aten.clone.default(permute_202, memory_format = torch.contiguous_format);  permute_202 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(clone_71, -1);  clone_71 = None
        constant_pad_nd_10 = torch.ops.aten.constant_pad_nd.default(unsqueeze_79, [0, 0, 4, 4], 0.0);  unsqueeze_79 = None
        index_11 = torch.ops.aten.index.Tensor(constant_pad_nd_10, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_10 = None
        permute_203 = torch.ops.aten.permute.default(index_11, [0, 1, 2, 4, 3, 5]);  index_11 = None
        view_377 = torch.ops.aten.reshape.default(permute_203, [2, 1152, 32]);  permute_203 = None
        permute_204 = torch.ops.aten.permute.default(view_377, [0, 2, 1]);  view_377 = None
        view_378 = torch.ops.aten.reshape.default(permute_204, [2, 32, 128, 9]);  permute_204 = None
        clone_72 = torch.ops.aten.clone.default(view_378, memory_format = torch.contiguous_format);  view_378 = None
        view_379 = torch.ops.aten.reshape.default(clone_72, [128, 64, 9]);  clone_72 = None
        expand_62 = torch.ops.aten.expand.default(view_379, [128, 64, 9]);  view_379 = None
        expand_63 = torch.ops.aten.expand.default(div_30, [128, 9, 1]);  div_30 = None
        bmm_30 = torch.ops.aten.bmm.default(expand_62, expand_63);  expand_62 = expand_63 = None
        view_383 = torch.ops.aten.reshape.default(bmm_30, [-1, 128]);  bmm_30 = None
        permute_205 = torch.ops.aten.permute.default(permute_197, [0, 1, 3, 2]);  permute_197 = None
        expand_64 = torch.ops.aten.expand.default(permute_196, [2, 2, 32, 64]);  permute_196 = None
        clone_73 = torch.ops.aten.clone.default(expand_64, memory_format = torch.contiguous_format);  expand_64 = None
        view_384 = torch.ops.aten.reshape.default(clone_73, [4, 32, 64]);  clone_73 = None
        expand_65 = torch.ops.aten.expand.default(permute_205, [2, 2, 64, 32]);  permute_205 = None
        clone_74 = torch.ops.aten.clone.default(expand_65, memory_format = torch.contiguous_format);  expand_65 = None
        view_385 = torch.ops.aten.reshape.default(clone_74, [4, 64, 32]);  clone_74 = None
        bmm_31 = torch.ops.aten.bmm.default(view_384, view_385);  view_384 = view_385 = None
        view_386 = torch.ops.aten.reshape.default(bmm_31, [2, 2, 32, 32]);  bmm_31 = None
        div_31 = torch.ops.aten.div.Tensor(view_386, 8.0);  view_386 = None
        add_130 = torch.ops.aten.add.Tensor(div_31, where);  div_31 = None
        amax_21 = torch.ops.aten.amax.default(add_130, [-1], True)
        sub_42 = torch.ops.aten.sub.Tensor(add_130, amax_21);  add_130 = amax_21 = None
        exp_21 = torch.ops.aten.exp.default(sub_42);  sub_42 = None
        sum_22 = torch.ops.aten.sum.dim_IntList(exp_21, [-1], True)
        div_32 = torch.ops.aten.div.Tensor(exp_21, sum_22);  exp_21 = sum_22 = None
        expand_66 = torch.ops.aten.expand.default(div_32, [2, 2, 32, 32]);  div_32 = None
        view_387 = torch.ops.aten.reshape.default(expand_66, [4, 32, 32]);  expand_66 = None
        expand_67 = torch.ops.aten.expand.default(permute_198, [2, 2, 32, 64]);  permute_198 = None
        clone_75 = torch.ops.aten.clone.default(expand_67, memory_format = torch.contiguous_format);  expand_67 = None
        view_388 = torch.ops.aten.reshape.default(clone_75, [4, 32, 64]);  clone_75 = None
        bmm_32 = torch.ops.aten.bmm.default(view_387, view_388);  view_387 = view_388 = None
        view_389 = torch.ops.aten.reshape.default(bmm_32, [2, 2, 32, 64]);  bmm_32 = None
        permute_206 = torch.ops.aten.permute.default(view_389, [0, 2, 1, 3]);  view_389 = None
        clone_76 = torch.ops.aten.clone.default(permute_206, memory_format = torch.contiguous_format);  permute_206 = None
        view_390 = torch.ops.aten.reshape.default(view_383, [2, -1, 2, 64]);  view_383 = None
        cat_10 = torch.ops.aten.cat.default([clone_76, view_390], 2);  clone_76 = view_390 = None
        view_391 = torch.ops.aten.reshape.default(cat_10, [2, 32, 256]);  cat_10 = None
        view_392 = torch.ops.aten.reshape.default(view_391, [64, 256]);  view_391 = None
        permute_207 = self._frozen_param373
        addmm_75 = torch.ops.aten.addmm.default(arg251_1, view_392, permute_207);  arg251_1 = view_392 = permute_207 = None
        view_393 = torch.ops.aten.reshape.default(addmm_75, [2, 32, 256]);  addmm_75 = None
        add_131 = torch.ops.aten.add.Tensor(view_393, add_125);  view_393 = add_125 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_131, [2], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_132 = torch.ops.aten.add.Tensor(getitem_42, 1e-12);  getitem_42 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        sub_43 = torch.ops.aten.sub.Tensor(add_131, getitem_43);  add_131 = getitem_43 = None
        mul_83 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_21);  sub_43 = rsqrt_21 = None
        mul_84 = torch.ops.aten.mul.Tensor(mul_83, arg252_1);  mul_83 = arg252_1 = None
        add_133 = torch.ops.aten.add.Tensor(mul_84, arg253_1);  mul_84 = arg253_1 = None
        view_394 = torch.ops.aten.reshape.default(add_133, [64, 256])
        permute_208 = self._frozen_param374
        addmm_76 = torch.ops.aten.addmm.default(arg255_1, view_394, permute_208);  arg255_1 = view_394 = permute_208 = None
        view_395 = torch.ops.aten.reshape.default(addmm_76, [2, 32, 1024]);  addmm_76 = None
        mul_85 = torch.ops.aten.mul.Tensor(view_395, 0.5)
        mul_86 = torch.ops.aten.mul.Tensor(view_395, 0.7071067811865476);  view_395 = None
        erf_10 = torch.ops.aten.erf.default(mul_86);  mul_86 = None
        add_134 = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_85, add_134);  mul_85 = add_134 = None
        view_396 = torch.ops.aten.reshape.default(mul_87, [64, 1024]);  mul_87 = None
        permute_209 = self._frozen_param375
        addmm_77 = torch.ops.aten.addmm.default(arg257_1, view_396, permute_209);  arg257_1 = view_396 = permute_209 = None
        view_397 = torch.ops.aten.reshape.default(addmm_77, [2, 32, 256]);  addmm_77 = None
        add_135 = torch.ops.aten.add.Tensor(view_397, add_133);  view_397 = add_133 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_135, [2], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_136 = torch.ops.aten.add.Tensor(getitem_44, 1e-12);  getitem_44 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        sub_44 = torch.ops.aten.sub.Tensor(add_135, getitem_45);  add_135 = getitem_45 = None
        mul_88 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_22);  sub_44 = rsqrt_22 = None
        mul_89 = torch.ops.aten.mul.Tensor(mul_88, arg258_1);  mul_88 = arg258_1 = None
        add_137 = torch.ops.aten.add.Tensor(mul_89, arg259_1);  mul_89 = arg259_1 = None
        view_398 = torch.ops.aten.reshape.default(add_137, [64, 256])
        cat_default_1 = self._frozen_param418
        permute_212 = torch.ops.aten.permute.default(add_137, [0, 2, 1])
        convolution_22 = torch.ops.aten.convolution.default(permute_212, arg264_1, None, [1], [4], [1], False, [0], 256);  permute_212 = arg264_1 = None
        add_tensor = self._frozen_param395
        convolution_default = torch.ops.aten.convolution.default(convolution_22, arg265_1, add_tensor, [1], [0], [1], False, [0], 1);  convolution_22 = arg265_1 = add_tensor = None
        permute_214 = self._frozen_param378
        addmm_80 = torch.ops.aten.addmm.default(arg268_1, view_398, permute_214);  arg268_1 = permute_214 = None
        view_403 = torch.ops.aten.reshape.default(addmm_80, [2, 32, 128]);  addmm_80 = None
        view_404 = torch.ops.aten.reshape.default(view_403, [2, 32, -1, 64])
        permute_215 = torch.ops.aten.permute.default(view_404, [0, 2, 1, 3]);  view_404 = None
        permute_218 = torch.ops.aten.permute.default(convolution_default, [0, 2, 1]);  convolution_default = None
        mul_90 = torch.ops.aten.mul.Tensor(permute_218, view_403);  permute_218 = view_403 = None
        clone_77 = torch.ops.aten.clone.default(mul_90, memory_format = torch.contiguous_format);  mul_90 = None
        view_407 = torch.ops.aten.reshape.default(clone_77, [64, 128]);  clone_77 = None
        permute_219 = self._frozen_param379
        mm_11 = torch.ops.aten.mm.default(view_407, permute_219);  view_407 = permute_219 = None
        add_139 = torch.ops.aten.add.Tensor(mm_11, arg270_1);  mm_11 = arg270_1 = None
        view_408 = torch.ops.aten.reshape.default(add_139, [2, 32, 18]);  add_139 = None
        view_409 = torch.ops.aten.reshape.default(view_408, [-1, 9, 1]);  view_408 = None
        amax_22 = torch.ops.aten.amax.default(view_409, [1], True)
        sub_45 = torch.ops.aten.sub.Tensor(view_409, amax_22);  view_409 = amax_22 = None
        exp_22 = torch.ops.aten.exp.default(sub_45);  sub_45 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(exp_22, [1], True)
        div_33 = torch.ops.aten.div.Tensor(exp_22, sum_23);  exp_22 = sum_23 = None
        cat_default = self._frozen_param419
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_398, cat_default);  cat_default_1 = view_398 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [128, 128, 128], 1);  addmm_default = None
        getitem_50 = split_with_sizes_default[0]
        getitem_51 = split_with_sizes_default[1]
        view_399 = torch.ops.aten.reshape.default(getitem_51, [2, 32, 128]);  getitem_51 = None
        view_405 = torch.ops.aten.reshape.default(view_399, [2, 32, -1, 64]);  view_399 = None
        permute_216 = torch.ops.aten.permute.default(view_405, [0, 2, 1, 3]);  view_405 = None
        getitem_52 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_401 = torch.ops.aten.reshape.default(getitem_52, [2, 32, 128]);  getitem_52 = None
        view_406 = torch.ops.aten.reshape.default(view_401, [2, 32, -1, 64]);  view_401 = None
        permute_217 = torch.ops.aten.permute.default(view_406, [0, 2, 1, 3]);  view_406 = None
        view_411 = torch.ops.aten.reshape.default(getitem_50, [2, 32, 128]);  getitem_50 = None
        permute_221 = torch.ops.aten.permute.default(view_411, [0, 2, 1]);  view_411 = None
        clone_78 = torch.ops.aten.clone.default(permute_221, memory_format = torch.contiguous_format);  permute_221 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(clone_78, -1);  clone_78 = None
        constant_pad_nd_11 = torch.ops.aten.constant_pad_nd.default(unsqueeze_86, [0, 0, 4, 4], 0.0);  unsqueeze_86 = None
        index_12 = torch.ops.aten.index.Tensor(constant_pad_nd_11, [None, None, unsqueeze_15, add_9]);  constant_pad_nd_11 = unsqueeze_15 = add_9 = None
        permute_222 = torch.ops.aten.permute.default(index_12, [0, 1, 2, 4, 3, 5]);  index_12 = None
        view_413 = torch.ops.aten.reshape.default(permute_222, [2, 1152, 32]);  permute_222 = None
        permute_223 = torch.ops.aten.permute.default(view_413, [0, 2, 1]);  view_413 = None
        view_414 = torch.ops.aten.reshape.default(permute_223, [2, 32, 128, 9]);  permute_223 = None
        clone_79 = torch.ops.aten.clone.default(view_414, memory_format = torch.contiguous_format);  view_414 = None
        view_415 = torch.ops.aten.reshape.default(clone_79, [128, 64, 9]);  clone_79 = None
        expand_68 = torch.ops.aten.expand.default(view_415, [128, 64, 9]);  view_415 = None
        expand_69 = torch.ops.aten.expand.default(div_33, [128, 9, 1]);  div_33 = None
        bmm_33 = torch.ops.aten.bmm.default(expand_68, expand_69);  expand_68 = expand_69 = None
        view_419 = torch.ops.aten.reshape.default(bmm_33, [-1, 128]);  bmm_33 = None
        permute_224 = torch.ops.aten.permute.default(permute_216, [0, 1, 3, 2]);  permute_216 = None
        expand_70 = torch.ops.aten.expand.default(permute_215, [2, 2, 32, 64]);  permute_215 = None
        clone_80 = torch.ops.aten.clone.default(expand_70, memory_format = torch.contiguous_format);  expand_70 = None
        view_420 = torch.ops.aten.reshape.default(clone_80, [4, 32, 64]);  clone_80 = None
        expand_71 = torch.ops.aten.expand.default(permute_224, [2, 2, 64, 32]);  permute_224 = None
        clone_81 = torch.ops.aten.clone.default(expand_71, memory_format = torch.contiguous_format);  expand_71 = None
        view_421 = torch.ops.aten.reshape.default(clone_81, [4, 64, 32]);  clone_81 = None
        bmm_34 = torch.ops.aten.bmm.default(view_420, view_421);  view_420 = view_421 = None
        view_422 = torch.ops.aten.reshape.default(bmm_34, [2, 2, 32, 32]);  bmm_34 = None
        div_34 = torch.ops.aten.div.Tensor(view_422, 8.0);  view_422 = None
        add_142 = torch.ops.aten.add.Tensor(div_34, where);  div_34 = where = None
        amax_23 = torch.ops.aten.amax.default(add_142, [-1], True)
        sub_46 = torch.ops.aten.sub.Tensor(add_142, amax_23);  add_142 = amax_23 = None
        exp_23 = torch.ops.aten.exp.default(sub_46);  sub_46 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(exp_23, [-1], True)
        div_35 = torch.ops.aten.div.Tensor(exp_23, sum_24);  exp_23 = sum_24 = None
        expand_72 = torch.ops.aten.expand.default(div_35, [2, 2, 32, 32]);  div_35 = None
        view_423 = torch.ops.aten.reshape.default(expand_72, [4, 32, 32]);  expand_72 = None
        expand_73 = torch.ops.aten.expand.default(permute_217, [2, 2, 32, 64]);  permute_217 = None
        clone_82 = torch.ops.aten.clone.default(expand_73, memory_format = torch.contiguous_format);  expand_73 = None
        view_424 = torch.ops.aten.reshape.default(clone_82, [4, 32, 64]);  clone_82 = None
        bmm_35 = torch.ops.aten.bmm.default(view_423, view_424);  view_423 = view_424 = None
        view_425 = torch.ops.aten.reshape.default(bmm_35, [2, 2, 32, 64]);  bmm_35 = None
        permute_225 = torch.ops.aten.permute.default(view_425, [0, 2, 1, 3]);  view_425 = None
        clone_83 = torch.ops.aten.clone.default(permute_225, memory_format = torch.contiguous_format);  permute_225 = None
        view_426 = torch.ops.aten.reshape.default(view_419, [2, -1, 2, 64]);  view_419 = None
        cat_11 = torch.ops.aten.cat.default([clone_83, view_426], 2);  clone_83 = view_426 = None
        view_427 = torch.ops.aten.reshape.default(cat_11, [2, 32, 256]);  cat_11 = None
        view_428 = torch.ops.aten.reshape.default(view_427, [64, 256]);  view_427 = None
        permute_226 = self._frozen_param381
        addmm_82 = torch.ops.aten.addmm.default(arg274_1, view_428, permute_226);  arg274_1 = view_428 = permute_226 = None
        view_429 = torch.ops.aten.reshape.default(addmm_82, [2, 32, 256]);  addmm_82 = None
        add_143 = torch.ops.aten.add.Tensor(view_429, add_137);  view_429 = add_137 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_143, [2], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_144 = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_144);  add_144 = None
        sub_47 = torch.ops.aten.sub.Tensor(add_143, getitem_47);  add_143 = getitem_47 = None
        mul_91 = torch.ops.aten.mul.Tensor(sub_47, rsqrt_23);  sub_47 = rsqrt_23 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, arg275_1);  mul_91 = arg275_1 = None
        add_145 = torch.ops.aten.add.Tensor(mul_92, arg276_1);  mul_92 = arg276_1 = None
        view_430 = torch.ops.aten.reshape.default(add_145, [64, 256])
        permute_227 = self._frozen_param382
        addmm_83 = torch.ops.aten.addmm.default(arg278_1, view_430, permute_227);  arg278_1 = view_430 = permute_227 = None
        view_431 = torch.ops.aten.reshape.default(addmm_83, [2, 32, 1024]);  addmm_83 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_431, 0.5)
        mul_94 = torch.ops.aten.mul.Tensor(view_431, 0.7071067811865476);  view_431 = None
        erf_11 = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_146 = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_95 = torch.ops.aten.mul.Tensor(mul_93, add_146);  mul_93 = add_146 = None
        view_432 = torch.ops.aten.reshape.default(mul_95, [64, 1024]);  mul_95 = None
        permute_228 = self._frozen_param383
        addmm_84 = torch.ops.aten.addmm.default(arg280_1, view_432, permute_228);  arg280_1 = view_432 = permute_228 = None
        view_433 = torch.ops.aten.reshape.default(addmm_84, [2, 32, 256]);  addmm_84 = None
        add_147 = torch.ops.aten.add.Tensor(view_433, add_145);  view_433 = add_145 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_147, [2], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_148 = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_148);  add_148 = None
        sub_48 = torch.ops.aten.sub.Tensor(add_147, getitem_49);  add_147 = getitem_49 = None
        mul_96 = torch.ops.aten.mul.Tensor(sub_48, rsqrt_24);  sub_48 = rsqrt_24 = None
        mul_97 = torch.ops.aten.mul.Tensor(mul_96, arg281_1);  mul_96 = arg281_1 = None
        add_149 = torch.ops.aten.add.Tensor(mul_97, arg282_1);  mul_97 = arg282_1 = None
        inductor_force_stride_order_default = torch.ops.prims.inductor_force_stride_order.default(add_149, (8192, 256, 1));  add_149 = None
        return (inductor_force_stride_order_default,)

def load_args(reader):
    buf0 = reader.storage(None, 512, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (2, 32), dtype=torch.int64, is_leaf=True)  # arg285_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
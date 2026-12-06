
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/extra/shape-hf10-V/B'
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
        self.register_buffer('_frozen_param272', torch.randn([32], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param276', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param279', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param283', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param286', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param290', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param293', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param297', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param300', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param304', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param307', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param311', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param314', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param318', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param321', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param325', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param328', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param332', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param335', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param339', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param342', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param346', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param349', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param353', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param356', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param360', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param363', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param367', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param370', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param374', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param377', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param381', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param384', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param388', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param391', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param395', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param398', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param402', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param405', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param409', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param412', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param416', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param419', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param423', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param426', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param430', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param433', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param437', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param440', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param444', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param447', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param451', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param454', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param458', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param461', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param465', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param468', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param472', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param475', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param479', torch.randn([576, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param482', torch.randn([1536, 576], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param483', torch.randn([576, 49152], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param484', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param485', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param486', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param487', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param488', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param489', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param490', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param491', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param492', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param493', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param494', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param495', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param496', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param497', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param498', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param499', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param500', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param501', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param502', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param503', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param504', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param505', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param506', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param507', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param508', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param509', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param510', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param511', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param512', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param513', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param514', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param515', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param516', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param517', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param518', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param519', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param520', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param521', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param522', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param523', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param524', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param525', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param526', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param527', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param528', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param529', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param530', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param531', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param532', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param533', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param534', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param535', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param536', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param537', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param538', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param539', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param540', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param541', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param542', torch.randn([576, 960], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param543', torch.randn([576, 3072], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([49152, 576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param15 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param19 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param24 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param33 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param37 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param55 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param73 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param82 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param87 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param91 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param100 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param105 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param109 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param118 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param123 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param136 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param141 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param145 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param150 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param154 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param159 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param163 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param168 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param172 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param177 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param181 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param186 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param195 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param199 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param204 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param208 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param213 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param217 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param222 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param226 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param231 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param235 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param240 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param244 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param249 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param253 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param258 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param262 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param267 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))
        self._frozen_param271 = torch.nn.Parameter(torch.randn([576], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg273_1):
        arg0_1 = self._frozen_param0
        arg1_1 = self._frozen_param1
        arg6_1 = self._frozen_param6
        arg10_1 = self._frozen_param10
        arg15_1 = self._frozen_param15
        arg19_1 = self._frozen_param19
        arg24_1 = self._frozen_param24
        arg28_1 = self._frozen_param28
        arg33_1 = self._frozen_param33
        arg37_1 = self._frozen_param37
        arg42_1 = self._frozen_param42
        arg46_1 = self._frozen_param46
        arg51_1 = self._frozen_param51
        arg55_1 = self._frozen_param55
        arg60_1 = self._frozen_param60
        arg64_1 = self._frozen_param64
        arg69_1 = self._frozen_param69
        arg73_1 = self._frozen_param73
        arg78_1 = self._frozen_param78
        arg82_1 = self._frozen_param82
        arg87_1 = self._frozen_param87
        arg91_1 = self._frozen_param91
        arg96_1 = self._frozen_param96
        arg100_1 = self._frozen_param100
        arg105_1 = self._frozen_param105
        arg109_1 = self._frozen_param109
        arg114_1 = self._frozen_param114
        arg118_1 = self._frozen_param118
        arg123_1 = self._frozen_param123
        arg127_1 = self._frozen_param127
        arg132_1 = self._frozen_param132
        arg136_1 = self._frozen_param136
        arg141_1 = self._frozen_param141
        arg145_1 = self._frozen_param145
        arg150_1 = self._frozen_param150
        arg154_1 = self._frozen_param154
        arg159_1 = self._frozen_param159
        arg163_1 = self._frozen_param163
        arg168_1 = self._frozen_param168
        arg172_1 = self._frozen_param172
        arg177_1 = self._frozen_param177
        arg181_1 = self._frozen_param181
        arg186_1 = self._frozen_param186
        arg190_1 = self._frozen_param190
        arg195_1 = self._frozen_param195
        arg199_1 = self._frozen_param199
        arg204_1 = self._frozen_param204
        arg208_1 = self._frozen_param208
        arg213_1 = self._frozen_param213
        arg217_1 = self._frozen_param217
        arg222_1 = self._frozen_param222
        arg226_1 = self._frozen_param226
        arg231_1 = self._frozen_param231
        arg235_1 = self._frozen_param235
        arg240_1 = self._frozen_param240
        arg244_1 = self._frozen_param244
        arg249_1 = self._frozen_param249
        arg253_1 = self._frozen_param253
        arg258_1 = self._frozen_param258
        arg262_1 = self._frozen_param262
        arg267_1 = self._frozen_param267
        arg271_1 = self._frozen_param271
        arg272_1 = self._frozen_param272
        embedding = torch.ops.aten.embedding.default(arg0_1, arg273_1);  arg0_1 = arg273_1 = None
        iota = torch.ops.prims.iota.default(48, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        slice_1 = torch.ops.aten.slice.Tensor(unsqueeze, 1, 0, 1)
        sub = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None
        cat = torch.ops.aten.cat.default([sub, unsqueeze], -1);  sub = None
        slice_2 = torch.ops.aten.slice.Tensor(cat, -1, 0, 48)
        slice_3 = torch.ops.aten.slice.Tensor(cat, -1, 1, 49);  cat = None
        sub_1 = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None
        ne = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum = torch.ops.aten.cumsum.default(ne, -1);  ne = None
        expand = torch.ops.aten.expand.default(unsqueeze, [1, -1])
        iota_1 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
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
        expand_1 = torch.ops.aten.expand.default(bitwise_and_1, [1, -1, 48, 48]);  bitwise_and_1 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul = torch.ops.aten.mul.Tensor(convert_element_type, arg272_1);  convert_element_type = arg272_1 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_2 = torch.ops.aten.expand.default(unsqueeze_11, [1, 48, 2, 32]);  unsqueeze_11 = None
        clone = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view = torch.ops.aten.reshape.default(clone, [1, 48, 64]);  clone = None
        cos = torch.ops.aten.cos.default(view)
        sin = torch.ops.aten.sin.default(view);  view = None
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(embedding, 2)
        mean = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add_3 = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        mul_3 = torch.ops.aten.mul.Tensor(embedding, rsqrt);  rsqrt = None
        mul_4 = torch.ops.aten.mul.Tensor(arg1_1, mul_3);  arg1_1 = mul_3 = None
        view_1 = torch.ops.aten.reshape.default(mul_4, [48, 576]);  mul_4 = None
        cat_default_59 = self._frozen_param484
        mm_default_59 = torch.ops.aten.mm.default(view_1, cat_default_59);  view_1 = cat_default_59 = None
        split_with_sizes_default_59 = torch.ops.aten.split_with_sizes.default(mm_default_59, [192, 576, 192], 1);  mm_default_59 = None
        getitem_264 = split_with_sizes_default_59[0]
        getitem_265 = split_with_sizes_default_59[1]
        view_2 = torch.ops.aten.reshape.default(getitem_265, [1, 48, 576]);  getitem_265 = None
        view_3 = torch.ops.aten.reshape.default(view_2, [1, 48, -1, 64]);  view_2 = None
        permute_1 = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None
        getitem_266 = split_with_sizes_default_59[2];  split_with_sizes_default_59 = None
        view_5 = torch.ops.aten.reshape.default(getitem_266, [1, 48, 192]);  getitem_266 = None
        view_6 = torch.ops.aten.reshape.default(view_5, [1, 48, -1, 64]);  view_5 = None
        permute_3 = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None
        view_8 = torch.ops.aten.reshape.default(getitem_264, [1, 48, 192]);  getitem_264 = None
        view_9 = torch.ops.aten.reshape.default(view_8, [1, 48, -1, 64]);  view_8 = None
        permute_5 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None
        mul_5 = torch.ops.aten.mul.Tensor(permute_1, unsqueeze_12)
        slice_4 = torch.ops.aten.slice.Tensor(permute_1, 3, 0, 32)
        slice_5 = torch.ops.aten.slice.Tensor(permute_1, 3, 32, 9223372036854775807);  permute_1 = None
        neg = torch.ops.aten.neg.default(slice_5);  slice_5 = None
        cat_1 = torch.ops.aten.cat.default([neg, slice_4], -1);  neg = slice_4 = None
        mul_6 = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_13);  cat_1 = None
        add_4 = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        mul_7 = torch.ops.aten.mul.Tensor(permute_3, unsqueeze_12)
        slice_6 = torch.ops.aten.slice.Tensor(permute_3, 3, 0, 32)
        slice_7 = torch.ops.aten.slice.Tensor(permute_3, 3, 32, 9223372036854775807);  permute_3 = None
        neg_1 = torch.ops.aten.neg.default(slice_7);  slice_7 = None
        cat_2 = torch.ops.aten.cat.default([neg_1, slice_6], -1);  neg_1 = slice_6 = None
        mul_8 = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_13);  cat_2 = None
        add_5 = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(add_5, 2);  add_5 = None
        expand_3 = torch.ops.aten.expand.default(unsqueeze_14, [1, 3, 3, 48, 64]);  unsqueeze_14 = None
        clone_2 = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_10 = torch.ops.aten.reshape.default(clone_2, [1, 9, 48, 64]);  clone_2 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(permute_5, 2);  permute_5 = None
        expand_4 = torch.ops.aten.expand.default(unsqueeze_15, [1, 3, 3, 48, 64]);  unsqueeze_15 = None
        clone_3 = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_11 = torch.ops.aten.reshape.default(clone_3, [1, 9, 48, 64]);  clone_3 = None
        full_default_1 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand_1, full_default_2, full_default_1);  expand_1 = full_default_2 = full_default_1 = None
        expand_5 = torch.ops.aten.expand.default(where, [1, 9, 48, 48]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_4, view_10, view_11, expand_5, False, scale = 0.125);  add_4 = view_10 = view_11 = None
        getitem = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_6 = torch.ops.aten.permute.default(getitem, [0, 2, 1, 3]);  getitem = None
        view_13 = torch.ops.aten.reshape.default(permute_6, [1, 48, -1]);  permute_6 = None
        permute_7 = self._frozen_param276
        view_14 = torch.ops.aten.reshape.default(view_13, [48, 576]);  view_13 = None
        mm_3 = torch.ops.aten.mm.default(view_14, permute_7);  view_14 = permute_7 = None
        view_16 = torch.ops.aten.reshape.default(embedding, [48, 576]);  embedding = None
        add_6 = torch.ops.aten.add.Tensor(view_16, mm_3);  view_16 = mm_3 = None
        view_18 = torch.ops.aten.reshape.default(add_6, [1, 48, 576]);  add_6 = None
        pow_2 = torch.ops.aten.pow.Tensor_Scalar(view_18, 2)
        mean_1 = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None
        add_7 = torch.ops.aten.add.Tensor(mean_1, 1e-05);  mean_1 = None
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_9 = torch.ops.aten.mul.Tensor(view_18, rsqrt_1);  rsqrt_1 = None
        mul_10 = torch.ops.aten.mul.Tensor(arg6_1, mul_9);  arg6_1 = mul_9 = None
        view_19 = torch.ops.aten.reshape.default(mul_10, [48, 576]);  mul_10 = None
        cat_default_58 = self._frozen_param485
        mm_default_58 = torch.ops.aten.mm.default(view_19, cat_default_58);  view_19 = cat_default_58 = None
        split_with_sizes_default_58 = torch.ops.aten.split_with_sizes.default(mm_default_58, [1536, 1536], 1);  mm_default_58 = None
        getitem_262 = split_with_sizes_default_58[0]
        getitem_263 = split_with_sizes_default_58[1];  split_with_sizes_default_58 = None
        view_20 = torch.ops.aten.reshape.default(getitem_263, [1, 48, 1536]);  getitem_263 = None
        neg_2 = torch.ops.aten.neg.default(view_20)
        exp = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_8 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div = torch.ops.aten.div.Tensor(view_20, add_8);  view_20 = add_8 = None
        view_22 = torch.ops.aten.reshape.default(getitem_262, [1, 48, 1536]);  getitem_262 = None
        mul_11 = torch.ops.aten.mul.Tensor(div, view_22);  div = view_22 = None
        permute_10 = self._frozen_param279
        view_23 = torch.ops.aten.reshape.default(mul_11, [48, 1536]);  mul_11 = None
        mm_6 = torch.ops.aten.mm.default(view_23, permute_10);  view_23 = permute_10 = None
        view_25 = torch.ops.aten.reshape.default(view_18, [48, 576]);  view_18 = None
        add_9 = torch.ops.aten.add.Tensor(view_25, mm_6);  view_25 = mm_6 = None
        view_27 = torch.ops.aten.reshape.default(add_9, [1, 48, 576]);  add_9 = None
        pow_3 = torch.ops.aten.pow.Tensor_Scalar(view_27, 2)
        mean_2 = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None
        add_10 = torch.ops.aten.add.Tensor(mean_2, 1e-05);  mean_2 = None
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_12 = torch.ops.aten.mul.Tensor(view_27, rsqrt_2);  rsqrt_2 = None
        mul_13 = torch.ops.aten.mul.Tensor(arg10_1, mul_12);  arg10_1 = mul_12 = None
        view_28 = torch.ops.aten.reshape.default(mul_13, [48, 576]);  mul_13 = None
        cat_default_57 = self._frozen_param486
        mm_default_57 = torch.ops.aten.mm.default(view_28, cat_default_57);  view_28 = cat_default_57 = None
        split_with_sizes_default_57 = torch.ops.aten.split_with_sizes.default(mm_default_57, [192, 576, 192], 1);  mm_default_57 = None
        getitem_259 = split_with_sizes_default_57[0]
        getitem_260 = split_with_sizes_default_57[1]
        view_29 = torch.ops.aten.reshape.default(getitem_260, [1, 48, 576]);  getitem_260 = None
        view_30 = torch.ops.aten.reshape.default(view_29, [1, 48, -1, 64]);  view_29 = None
        permute_12 = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3]);  view_30 = None
        getitem_261 = split_with_sizes_default_57[2];  split_with_sizes_default_57 = None
        view_32 = torch.ops.aten.reshape.default(getitem_261, [1, 48, 192]);  getitem_261 = None
        view_33 = torch.ops.aten.reshape.default(view_32, [1, 48, -1, 64]);  view_32 = None
        permute_14 = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3]);  view_33 = None
        view_35 = torch.ops.aten.reshape.default(getitem_259, [1, 48, 192]);  getitem_259 = None
        view_36 = torch.ops.aten.reshape.default(view_35, [1, 48, -1, 64]);  view_35 = None
        permute_16 = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        mul_14 = torch.ops.aten.mul.Tensor(permute_12, unsqueeze_12)
        slice_8 = torch.ops.aten.slice.Tensor(permute_12, 3, 0, 32)
        slice_9 = torch.ops.aten.slice.Tensor(permute_12, 3, 32, 9223372036854775807);  permute_12 = None
        neg_3 = torch.ops.aten.neg.default(slice_9);  slice_9 = None
        cat_3 = torch.ops.aten.cat.default([neg_3, slice_8], -1);  neg_3 = slice_8 = None
        mul_15 = torch.ops.aten.mul.Tensor(cat_3, unsqueeze_13);  cat_3 = None
        add_11 = torch.ops.aten.add.Tensor(mul_14, mul_15);  mul_14 = mul_15 = None
        mul_16 = torch.ops.aten.mul.Tensor(permute_14, unsqueeze_12)
        slice_10 = torch.ops.aten.slice.Tensor(permute_14, 3, 0, 32)
        slice_11 = torch.ops.aten.slice.Tensor(permute_14, 3, 32, 9223372036854775807);  permute_14 = None
        neg_4 = torch.ops.aten.neg.default(slice_11);  slice_11 = None
        cat_4 = torch.ops.aten.cat.default([neg_4, slice_10], -1);  neg_4 = slice_10 = None
        mul_17 = torch.ops.aten.mul.Tensor(cat_4, unsqueeze_13);  cat_4 = None
        add_12 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(add_12, 2);  add_12 = None
        expand_6 = torch.ops.aten.expand.default(unsqueeze_18, [1, 3, 3, 48, 64]);  unsqueeze_18 = None
        clone_4 = torch.ops.aten.clone.default(expand_6, memory_format = torch.contiguous_format);  expand_6 = None
        view_37 = torch.ops.aten.reshape.default(clone_4, [1, 9, 48, 64]);  clone_4 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(permute_16, 2);  permute_16 = None
        expand_7 = torch.ops.aten.expand.default(unsqueeze_19, [1, 3, 3, 48, 64]);  unsqueeze_19 = None
        clone_5 = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_38 = torch.ops.aten.reshape.default(clone_5, [1, 9, 48, 64]);  clone_5 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_11, view_37, view_38, expand_5, False, scale = 0.125);  add_11 = view_37 = view_38 = None
        getitem_4 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_17 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        view_40 = torch.ops.aten.reshape.default(permute_17, [1, 48, -1]);  permute_17 = None
        permute_18 = self._frozen_param283
        view_41 = torch.ops.aten.reshape.default(view_40, [48, 576]);  view_40 = None
        mm_10 = torch.ops.aten.mm.default(view_41, permute_18);  view_41 = permute_18 = None
        view_43 = torch.ops.aten.reshape.default(view_27, [48, 576]);  view_27 = None
        add_13 = torch.ops.aten.add.Tensor(view_43, mm_10);  view_43 = mm_10 = None
        view_45 = torch.ops.aten.reshape.default(add_13, [1, 48, 576]);  add_13 = None
        pow_4 = torch.ops.aten.pow.Tensor_Scalar(view_45, 2)
        mean_3 = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None
        add_14 = torch.ops.aten.add.Tensor(mean_3, 1e-05);  mean_3 = None
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_45, rsqrt_3);  rsqrt_3 = None
        mul_19 = torch.ops.aten.mul.Tensor(arg15_1, mul_18);  arg15_1 = mul_18 = None
        view_46 = torch.ops.aten.reshape.default(mul_19, [48, 576]);  mul_19 = None
        cat_default_56 = self._frozen_param487
        mm_default_56 = torch.ops.aten.mm.default(view_46, cat_default_56);  view_46 = cat_default_56 = None
        split_with_sizes_default_56 = torch.ops.aten.split_with_sizes.default(mm_default_56, [1536, 1536], 1);  mm_default_56 = None
        getitem_257 = split_with_sizes_default_56[0]
        getitem_258 = split_with_sizes_default_56[1];  split_with_sizes_default_56 = None
        view_47 = torch.ops.aten.reshape.default(getitem_258, [1, 48, 1536]);  getitem_258 = None
        neg_5 = torch.ops.aten.neg.default(view_47)
        exp_1 = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_15 = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1 = torch.ops.aten.div.Tensor(view_47, add_15);  view_47 = add_15 = None
        view_49 = torch.ops.aten.reshape.default(getitem_257, [1, 48, 1536]);  getitem_257 = None
        mul_20 = torch.ops.aten.mul.Tensor(div_1, view_49);  div_1 = view_49 = None
        permute_21 = self._frozen_param286
        view_50 = torch.ops.aten.reshape.default(mul_20, [48, 1536]);  mul_20 = None
        mm_13 = torch.ops.aten.mm.default(view_50, permute_21);  view_50 = permute_21 = None
        view_52 = torch.ops.aten.reshape.default(view_45, [48, 576]);  view_45 = None
        add_16 = torch.ops.aten.add.Tensor(view_52, mm_13);  view_52 = mm_13 = None
        view_54 = torch.ops.aten.reshape.default(add_16, [1, 48, 576]);  add_16 = None
        pow_5 = torch.ops.aten.pow.Tensor_Scalar(view_54, 2)
        mean_4 = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None
        add_17 = torch.ops.aten.add.Tensor(mean_4, 1e-05);  mean_4 = None
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        mul_21 = torch.ops.aten.mul.Tensor(view_54, rsqrt_4);  rsqrt_4 = None
        mul_22 = torch.ops.aten.mul.Tensor(arg19_1, mul_21);  arg19_1 = mul_21 = None
        view_55 = torch.ops.aten.reshape.default(mul_22, [48, 576]);  mul_22 = None
        cat_default_55 = self._frozen_param488
        mm_default_55 = torch.ops.aten.mm.default(view_55, cat_default_55);  view_55 = cat_default_55 = None
        split_with_sizes_default_55 = torch.ops.aten.split_with_sizes.default(mm_default_55, [192, 576, 192], 1);  mm_default_55 = None
        getitem_254 = split_with_sizes_default_55[0]
        getitem_255 = split_with_sizes_default_55[1]
        view_56 = torch.ops.aten.reshape.default(getitem_255, [1, 48, 576]);  getitem_255 = None
        view_57 = torch.ops.aten.reshape.default(view_56, [1, 48, -1, 64]);  view_56 = None
        permute_23 = torch.ops.aten.permute.default(view_57, [0, 2, 1, 3]);  view_57 = None
        getitem_256 = split_with_sizes_default_55[2];  split_with_sizes_default_55 = None
        view_59 = torch.ops.aten.reshape.default(getitem_256, [1, 48, 192]);  getitem_256 = None
        view_60 = torch.ops.aten.reshape.default(view_59, [1, 48, -1, 64]);  view_59 = None
        permute_25 = torch.ops.aten.permute.default(view_60, [0, 2, 1, 3]);  view_60 = None
        view_62 = torch.ops.aten.reshape.default(getitem_254, [1, 48, 192]);  getitem_254 = None
        view_63 = torch.ops.aten.reshape.default(view_62, [1, 48, -1, 64]);  view_62 = None
        permute_27 = torch.ops.aten.permute.default(view_63, [0, 2, 1, 3]);  view_63 = None
        mul_23 = torch.ops.aten.mul.Tensor(permute_23, unsqueeze_12)
        slice_12 = torch.ops.aten.slice.Tensor(permute_23, 3, 0, 32)
        slice_13 = torch.ops.aten.slice.Tensor(permute_23, 3, 32, 9223372036854775807);  permute_23 = None
        neg_6 = torch.ops.aten.neg.default(slice_13);  slice_13 = None
        cat_5 = torch.ops.aten.cat.default([neg_6, slice_12], -1);  neg_6 = slice_12 = None
        mul_24 = torch.ops.aten.mul.Tensor(cat_5, unsqueeze_13);  cat_5 = None
        add_18 = torch.ops.aten.add.Tensor(mul_23, mul_24);  mul_23 = mul_24 = None
        mul_25 = torch.ops.aten.mul.Tensor(permute_25, unsqueeze_12)
        slice_14 = torch.ops.aten.slice.Tensor(permute_25, 3, 0, 32)
        slice_15 = torch.ops.aten.slice.Tensor(permute_25, 3, 32, 9223372036854775807);  permute_25 = None
        neg_7 = torch.ops.aten.neg.default(slice_15);  slice_15 = None
        cat_6 = torch.ops.aten.cat.default([neg_7, slice_14], -1);  neg_7 = slice_14 = None
        mul_26 = torch.ops.aten.mul.Tensor(cat_6, unsqueeze_13);  cat_6 = None
        add_19 = torch.ops.aten.add.Tensor(mul_25, mul_26);  mul_25 = mul_26 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(add_19, 2);  add_19 = None
        expand_9 = torch.ops.aten.expand.default(unsqueeze_22, [1, 3, 3, 48, 64]);  unsqueeze_22 = None
        clone_6 = torch.ops.aten.clone.default(expand_9, memory_format = torch.contiguous_format);  expand_9 = None
        view_64 = torch.ops.aten.reshape.default(clone_6, [1, 9, 48, 64]);  clone_6 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(permute_27, 2);  permute_27 = None
        expand_10 = torch.ops.aten.expand.default(unsqueeze_23, [1, 3, 3, 48, 64]);  unsqueeze_23 = None
        clone_7 = torch.ops.aten.clone.default(expand_10, memory_format = torch.contiguous_format);  expand_10 = None
        view_65 = torch.ops.aten.reshape.default(clone_7, [1, 9, 48, 64]);  clone_7 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_18, view_64, view_65, expand_5, False, scale = 0.125);  add_18 = view_64 = view_65 = None
        getitem_8 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_28 = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_67 = torch.ops.aten.reshape.default(permute_28, [1, 48, -1]);  permute_28 = None
        permute_29 = self._frozen_param290
        view_68 = torch.ops.aten.reshape.default(view_67, [48, 576]);  view_67 = None
        mm_17 = torch.ops.aten.mm.default(view_68, permute_29);  view_68 = permute_29 = None
        view_70 = torch.ops.aten.reshape.default(view_54, [48, 576]);  view_54 = None
        add_20 = torch.ops.aten.add.Tensor(view_70, mm_17);  view_70 = mm_17 = None
        view_72 = torch.ops.aten.reshape.default(add_20, [1, 48, 576]);  add_20 = None
        pow_6 = torch.ops.aten.pow.Tensor_Scalar(view_72, 2)
        mean_5 = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None
        add_21 = torch.ops.aten.add.Tensor(mean_5, 1e-05);  mean_5 = None
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_27 = torch.ops.aten.mul.Tensor(view_72, rsqrt_5);  rsqrt_5 = None
        mul_28 = torch.ops.aten.mul.Tensor(arg24_1, mul_27);  arg24_1 = mul_27 = None
        view_73 = torch.ops.aten.reshape.default(mul_28, [48, 576]);  mul_28 = None
        cat_default_54 = self._frozen_param489
        mm_default_54 = torch.ops.aten.mm.default(view_73, cat_default_54);  view_73 = cat_default_54 = None
        split_with_sizes_default_54 = torch.ops.aten.split_with_sizes.default(mm_default_54, [1536, 1536], 1);  mm_default_54 = None
        getitem_252 = split_with_sizes_default_54[0]
        getitem_253 = split_with_sizes_default_54[1];  split_with_sizes_default_54 = None
        view_74 = torch.ops.aten.reshape.default(getitem_253, [1, 48, 1536]);  getitem_253 = None
        neg_8 = torch.ops.aten.neg.default(view_74)
        exp_2 = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_22 = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2 = torch.ops.aten.div.Tensor(view_74, add_22);  view_74 = add_22 = None
        view_76 = torch.ops.aten.reshape.default(getitem_252, [1, 48, 1536]);  getitem_252 = None
        mul_29 = torch.ops.aten.mul.Tensor(div_2, view_76);  div_2 = view_76 = None
        permute_32 = self._frozen_param293
        view_77 = torch.ops.aten.reshape.default(mul_29, [48, 1536]);  mul_29 = None
        mm_20 = torch.ops.aten.mm.default(view_77, permute_32);  view_77 = permute_32 = None
        view_79 = torch.ops.aten.reshape.default(view_72, [48, 576]);  view_72 = None
        add_23 = torch.ops.aten.add.Tensor(view_79, mm_20);  view_79 = mm_20 = None
        view_81 = torch.ops.aten.reshape.default(add_23, [1, 48, 576]);  add_23 = None
        pow_7 = torch.ops.aten.pow.Tensor_Scalar(view_81, 2)
        mean_6 = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None
        add_24 = torch.ops.aten.add.Tensor(mean_6, 1e-05);  mean_6 = None
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        mul_30 = torch.ops.aten.mul.Tensor(view_81, rsqrt_6);  rsqrt_6 = None
        mul_31 = torch.ops.aten.mul.Tensor(arg28_1, mul_30);  arg28_1 = mul_30 = None
        view_82 = torch.ops.aten.reshape.default(mul_31, [48, 576]);  mul_31 = None
        cat_default_53 = self._frozen_param490
        mm_default_53 = torch.ops.aten.mm.default(view_82, cat_default_53);  view_82 = cat_default_53 = None
        split_with_sizes_default_53 = torch.ops.aten.split_with_sizes.default(mm_default_53, [192, 576, 192], 1);  mm_default_53 = None
        getitem_249 = split_with_sizes_default_53[0]
        getitem_250 = split_with_sizes_default_53[1]
        view_83 = torch.ops.aten.reshape.default(getitem_250, [1, 48, 576]);  getitem_250 = None
        view_84 = torch.ops.aten.reshape.default(view_83, [1, 48, -1, 64]);  view_83 = None
        permute_34 = torch.ops.aten.permute.default(view_84, [0, 2, 1, 3]);  view_84 = None
        getitem_251 = split_with_sizes_default_53[2];  split_with_sizes_default_53 = None
        view_86 = torch.ops.aten.reshape.default(getitem_251, [1, 48, 192]);  getitem_251 = None
        view_87 = torch.ops.aten.reshape.default(view_86, [1, 48, -1, 64]);  view_86 = None
        permute_36 = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None
        view_89 = torch.ops.aten.reshape.default(getitem_249, [1, 48, 192]);  getitem_249 = None
        view_90 = torch.ops.aten.reshape.default(view_89, [1, 48, -1, 64]);  view_89 = None
        permute_38 = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3]);  view_90 = None
        mul_32 = torch.ops.aten.mul.Tensor(permute_34, unsqueeze_12)
        slice_16 = torch.ops.aten.slice.Tensor(permute_34, 3, 0, 32)
        slice_17 = torch.ops.aten.slice.Tensor(permute_34, 3, 32, 9223372036854775807);  permute_34 = None
        neg_9 = torch.ops.aten.neg.default(slice_17);  slice_17 = None
        cat_7 = torch.ops.aten.cat.default([neg_9, slice_16], -1);  neg_9 = slice_16 = None
        mul_33 = torch.ops.aten.mul.Tensor(cat_7, unsqueeze_13);  cat_7 = None
        add_25 = torch.ops.aten.add.Tensor(mul_32, mul_33);  mul_32 = mul_33 = None
        mul_34 = torch.ops.aten.mul.Tensor(permute_36, unsqueeze_12)
        slice_18 = torch.ops.aten.slice.Tensor(permute_36, 3, 0, 32)
        slice_19 = torch.ops.aten.slice.Tensor(permute_36, 3, 32, 9223372036854775807);  permute_36 = None
        neg_10 = torch.ops.aten.neg.default(slice_19);  slice_19 = None
        cat_8 = torch.ops.aten.cat.default([neg_10, slice_18], -1);  neg_10 = slice_18 = None
        mul_35 = torch.ops.aten.mul.Tensor(cat_8, unsqueeze_13);  cat_8 = None
        add_26 = torch.ops.aten.add.Tensor(mul_34, mul_35);  mul_34 = mul_35 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(add_26, 2);  add_26 = None
        expand_12 = torch.ops.aten.expand.default(unsqueeze_26, [1, 3, 3, 48, 64]);  unsqueeze_26 = None
        clone_8 = torch.ops.aten.clone.default(expand_12, memory_format = torch.contiguous_format);  expand_12 = None
        view_91 = torch.ops.aten.reshape.default(clone_8, [1, 9, 48, 64]);  clone_8 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(permute_38, 2);  permute_38 = None
        expand_13 = torch.ops.aten.expand.default(unsqueeze_27, [1, 3, 3, 48, 64]);  unsqueeze_27 = None
        clone_9 = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_92 = torch.ops.aten.reshape.default(clone_9, [1, 9, 48, 64]);  clone_9 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_25, view_91, view_92, expand_5, False, scale = 0.125);  add_25 = view_91 = view_92 = None
        getitem_12 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_39 = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None
        view_94 = torch.ops.aten.reshape.default(permute_39, [1, 48, -1]);  permute_39 = None
        permute_40 = self._frozen_param297
        view_95 = torch.ops.aten.reshape.default(view_94, [48, 576]);  view_94 = None
        mm_24 = torch.ops.aten.mm.default(view_95, permute_40);  view_95 = permute_40 = None
        view_97 = torch.ops.aten.reshape.default(view_81, [48, 576]);  view_81 = None
        add_27 = torch.ops.aten.add.Tensor(view_97, mm_24);  view_97 = mm_24 = None
        view_99 = torch.ops.aten.reshape.default(add_27, [1, 48, 576]);  add_27 = None
        pow_8 = torch.ops.aten.pow.Tensor_Scalar(view_99, 2)
        mean_7 = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None
        add_28 = torch.ops.aten.add.Tensor(mean_7, 1e-05);  mean_7 = None
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_36 = torch.ops.aten.mul.Tensor(view_99, rsqrt_7);  rsqrt_7 = None
        mul_37 = torch.ops.aten.mul.Tensor(arg33_1, mul_36);  arg33_1 = mul_36 = None
        view_100 = torch.ops.aten.reshape.default(mul_37, [48, 576]);  mul_37 = None
        cat_default_52 = self._frozen_param491
        mm_default_52 = torch.ops.aten.mm.default(view_100, cat_default_52);  view_100 = cat_default_52 = None
        split_with_sizes_default_52 = torch.ops.aten.split_with_sizes.default(mm_default_52, [1536, 1536], 1);  mm_default_52 = None
        getitem_247 = split_with_sizes_default_52[0]
        getitem_248 = split_with_sizes_default_52[1];  split_with_sizes_default_52 = None
        view_101 = torch.ops.aten.reshape.default(getitem_248, [1, 48, 1536]);  getitem_248 = None
        neg_11 = torch.ops.aten.neg.default(view_101)
        exp_3 = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_29 = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3 = torch.ops.aten.div.Tensor(view_101, add_29);  view_101 = add_29 = None
        view_103 = torch.ops.aten.reshape.default(getitem_247, [1, 48, 1536]);  getitem_247 = None
        mul_38 = torch.ops.aten.mul.Tensor(div_3, view_103);  div_3 = view_103 = None
        permute_43 = self._frozen_param300
        view_104 = torch.ops.aten.reshape.default(mul_38, [48, 1536]);  mul_38 = None
        mm_27 = torch.ops.aten.mm.default(view_104, permute_43);  view_104 = permute_43 = None
        view_106 = torch.ops.aten.reshape.default(view_99, [48, 576]);  view_99 = None
        add_30 = torch.ops.aten.add.Tensor(view_106, mm_27);  view_106 = mm_27 = None
        view_108 = torch.ops.aten.reshape.default(add_30, [1, 48, 576]);  add_30 = None
        pow_9 = torch.ops.aten.pow.Tensor_Scalar(view_108, 2)
        mean_8 = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None
        add_31 = torch.ops.aten.add.Tensor(mean_8, 1e-05);  mean_8 = None
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        mul_39 = torch.ops.aten.mul.Tensor(view_108, rsqrt_8);  rsqrt_8 = None
        mul_40 = torch.ops.aten.mul.Tensor(arg37_1, mul_39);  arg37_1 = mul_39 = None
        view_109 = torch.ops.aten.reshape.default(mul_40, [48, 576]);  mul_40 = None
        cat_default_51 = self._frozen_param492
        mm_default_51 = torch.ops.aten.mm.default(view_109, cat_default_51);  view_109 = cat_default_51 = None
        split_with_sizes_default_51 = torch.ops.aten.split_with_sizes.default(mm_default_51, [192, 576, 192], 1);  mm_default_51 = None
        getitem_244 = split_with_sizes_default_51[0]
        getitem_245 = split_with_sizes_default_51[1]
        view_110 = torch.ops.aten.reshape.default(getitem_245, [1, 48, 576]);  getitem_245 = None
        view_111 = torch.ops.aten.reshape.default(view_110, [1, 48, -1, 64]);  view_110 = None
        permute_45 = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None
        getitem_246 = split_with_sizes_default_51[2];  split_with_sizes_default_51 = None
        view_113 = torch.ops.aten.reshape.default(getitem_246, [1, 48, 192]);  getitem_246 = None
        view_114 = torch.ops.aten.reshape.default(view_113, [1, 48, -1, 64]);  view_113 = None
        permute_47 = torch.ops.aten.permute.default(view_114, [0, 2, 1, 3]);  view_114 = None
        view_116 = torch.ops.aten.reshape.default(getitem_244, [1, 48, 192]);  getitem_244 = None
        view_117 = torch.ops.aten.reshape.default(view_116, [1, 48, -1, 64]);  view_116 = None
        permute_49 = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None
        mul_41 = torch.ops.aten.mul.Tensor(permute_45, unsqueeze_12)
        slice_20 = torch.ops.aten.slice.Tensor(permute_45, 3, 0, 32)
        slice_21 = torch.ops.aten.slice.Tensor(permute_45, 3, 32, 9223372036854775807);  permute_45 = None
        neg_12 = torch.ops.aten.neg.default(slice_21);  slice_21 = None
        cat_9 = torch.ops.aten.cat.default([neg_12, slice_20], -1);  neg_12 = slice_20 = None
        mul_42 = torch.ops.aten.mul.Tensor(cat_9, unsqueeze_13);  cat_9 = None
        add_32 = torch.ops.aten.add.Tensor(mul_41, mul_42);  mul_41 = mul_42 = None
        mul_43 = torch.ops.aten.mul.Tensor(permute_47, unsqueeze_12)
        slice_22 = torch.ops.aten.slice.Tensor(permute_47, 3, 0, 32)
        slice_23 = torch.ops.aten.slice.Tensor(permute_47, 3, 32, 9223372036854775807);  permute_47 = None
        neg_13 = torch.ops.aten.neg.default(slice_23);  slice_23 = None
        cat_10 = torch.ops.aten.cat.default([neg_13, slice_22], -1);  neg_13 = slice_22 = None
        mul_44 = torch.ops.aten.mul.Tensor(cat_10, unsqueeze_13);  cat_10 = None
        add_33 = torch.ops.aten.add.Tensor(mul_43, mul_44);  mul_43 = mul_44 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(add_33, 2);  add_33 = None
        expand_15 = torch.ops.aten.expand.default(unsqueeze_30, [1, 3, 3, 48, 64]);  unsqueeze_30 = None
        clone_10 = torch.ops.aten.clone.default(expand_15, memory_format = torch.contiguous_format);  expand_15 = None
        view_118 = torch.ops.aten.reshape.default(clone_10, [1, 9, 48, 64]);  clone_10 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(permute_49, 2);  permute_49 = None
        expand_16 = torch.ops.aten.expand.default(unsqueeze_31, [1, 3, 3, 48, 64]);  unsqueeze_31 = None
        clone_11 = torch.ops.aten.clone.default(expand_16, memory_format = torch.contiguous_format);  expand_16 = None
        view_119 = torch.ops.aten.reshape.default(clone_11, [1, 9, 48, 64]);  clone_11 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_32, view_118, view_119, expand_5, False, scale = 0.125);  add_32 = view_118 = view_119 = None
        getitem_16 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_50 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_121 = torch.ops.aten.reshape.default(permute_50, [1, 48, -1]);  permute_50 = None
        permute_51 = self._frozen_param304
        view_122 = torch.ops.aten.reshape.default(view_121, [48, 576]);  view_121 = None
        mm_31 = torch.ops.aten.mm.default(view_122, permute_51);  view_122 = permute_51 = None
        view_124 = torch.ops.aten.reshape.default(view_108, [48, 576]);  view_108 = None
        add_34 = torch.ops.aten.add.Tensor(view_124, mm_31);  view_124 = mm_31 = None
        view_126 = torch.ops.aten.reshape.default(add_34, [1, 48, 576]);  add_34 = None
        pow_10 = torch.ops.aten.pow.Tensor_Scalar(view_126, 2)
        mean_9 = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None
        add_35 = torch.ops.aten.add.Tensor(mean_9, 1e-05);  mean_9 = None
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_45 = torch.ops.aten.mul.Tensor(view_126, rsqrt_9);  rsqrt_9 = None
        mul_46 = torch.ops.aten.mul.Tensor(arg42_1, mul_45);  arg42_1 = mul_45 = None
        view_127 = torch.ops.aten.reshape.default(mul_46, [48, 576]);  mul_46 = None
        cat_default_50 = self._frozen_param493
        mm_default_50 = torch.ops.aten.mm.default(view_127, cat_default_50);  view_127 = cat_default_50 = None
        split_with_sizes_default_50 = torch.ops.aten.split_with_sizes.default(mm_default_50, [1536, 1536], 1);  mm_default_50 = None
        getitem_242 = split_with_sizes_default_50[0]
        getitem_243 = split_with_sizes_default_50[1];  split_with_sizes_default_50 = None
        view_128 = torch.ops.aten.reshape.default(getitem_243, [1, 48, 1536]);  getitem_243 = None
        neg_14 = torch.ops.aten.neg.default(view_128)
        exp_4 = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_36 = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4 = torch.ops.aten.div.Tensor(view_128, add_36);  view_128 = add_36 = None
        view_130 = torch.ops.aten.reshape.default(getitem_242, [1, 48, 1536]);  getitem_242 = None
        mul_47 = torch.ops.aten.mul.Tensor(div_4, view_130);  div_4 = view_130 = None
        permute_54 = self._frozen_param307
        view_131 = torch.ops.aten.reshape.default(mul_47, [48, 1536]);  mul_47 = None
        mm_34 = torch.ops.aten.mm.default(view_131, permute_54);  view_131 = permute_54 = None
        view_133 = torch.ops.aten.reshape.default(view_126, [48, 576]);  view_126 = None
        add_37 = torch.ops.aten.add.Tensor(view_133, mm_34);  view_133 = mm_34 = None
        view_135 = torch.ops.aten.reshape.default(add_37, [1, 48, 576]);  add_37 = None
        pow_11 = torch.ops.aten.pow.Tensor_Scalar(view_135, 2)
        mean_10 = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None
        add_38 = torch.ops.aten.add.Tensor(mean_10, 1e-05);  mean_10 = None
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_48 = torch.ops.aten.mul.Tensor(view_135, rsqrt_10);  rsqrt_10 = None
        mul_49 = torch.ops.aten.mul.Tensor(arg46_1, mul_48);  arg46_1 = mul_48 = None
        view_136 = torch.ops.aten.reshape.default(mul_49, [48, 576]);  mul_49 = None
        cat_default_49 = self._frozen_param494
        mm_default_49 = torch.ops.aten.mm.default(view_136, cat_default_49);  view_136 = cat_default_49 = None
        split_with_sizes_default_49 = torch.ops.aten.split_with_sizes.default(mm_default_49, [192, 576, 192], 1);  mm_default_49 = None
        getitem_239 = split_with_sizes_default_49[0]
        getitem_240 = split_with_sizes_default_49[1]
        view_137 = torch.ops.aten.reshape.default(getitem_240, [1, 48, 576]);  getitem_240 = None
        view_138 = torch.ops.aten.reshape.default(view_137, [1, 48, -1, 64]);  view_137 = None
        permute_56 = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None
        getitem_241 = split_with_sizes_default_49[2];  split_with_sizes_default_49 = None
        view_140 = torch.ops.aten.reshape.default(getitem_241, [1, 48, 192]);  getitem_241 = None
        view_141 = torch.ops.aten.reshape.default(view_140, [1, 48, -1, 64]);  view_140 = None
        permute_58 = torch.ops.aten.permute.default(view_141, [0, 2, 1, 3]);  view_141 = None
        view_143 = torch.ops.aten.reshape.default(getitem_239, [1, 48, 192]);  getitem_239 = None
        view_144 = torch.ops.aten.reshape.default(view_143, [1, 48, -1, 64]);  view_143 = None
        permute_60 = torch.ops.aten.permute.default(view_144, [0, 2, 1, 3]);  view_144 = None
        mul_50 = torch.ops.aten.mul.Tensor(permute_56, unsqueeze_12)
        slice_24 = torch.ops.aten.slice.Tensor(permute_56, 3, 0, 32)
        slice_25 = torch.ops.aten.slice.Tensor(permute_56, 3, 32, 9223372036854775807);  permute_56 = None
        neg_15 = torch.ops.aten.neg.default(slice_25);  slice_25 = None
        cat_11 = torch.ops.aten.cat.default([neg_15, slice_24], -1);  neg_15 = slice_24 = None
        mul_51 = torch.ops.aten.mul.Tensor(cat_11, unsqueeze_13);  cat_11 = None
        add_39 = torch.ops.aten.add.Tensor(mul_50, mul_51);  mul_50 = mul_51 = None
        mul_52 = torch.ops.aten.mul.Tensor(permute_58, unsqueeze_12)
        slice_26 = torch.ops.aten.slice.Tensor(permute_58, 3, 0, 32)
        slice_27 = torch.ops.aten.slice.Tensor(permute_58, 3, 32, 9223372036854775807);  permute_58 = None
        neg_16 = torch.ops.aten.neg.default(slice_27);  slice_27 = None
        cat_12 = torch.ops.aten.cat.default([neg_16, slice_26], -1);  neg_16 = slice_26 = None
        mul_53 = torch.ops.aten.mul.Tensor(cat_12, unsqueeze_13);  cat_12 = None
        add_40 = torch.ops.aten.add.Tensor(mul_52, mul_53);  mul_52 = mul_53 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        expand_18 = torch.ops.aten.expand.default(unsqueeze_34, [1, 3, 3, 48, 64]);  unsqueeze_34 = None
        clone_12 = torch.ops.aten.clone.default(expand_18, memory_format = torch.contiguous_format);  expand_18 = None
        view_145 = torch.ops.aten.reshape.default(clone_12, [1, 9, 48, 64]);  clone_12 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(permute_60, 2);  permute_60 = None
        expand_19 = torch.ops.aten.expand.default(unsqueeze_35, [1, 3, 3, 48, 64]);  unsqueeze_35 = None
        clone_13 = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_146 = torch.ops.aten.reshape.default(clone_13, [1, 9, 48, 64]);  clone_13 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_39, view_145, view_146, expand_5, False, scale = 0.125);  add_39 = view_145 = view_146 = None
        getitem_20 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_61 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_148 = torch.ops.aten.reshape.default(permute_61, [1, 48, -1]);  permute_61 = None
        permute_62 = self._frozen_param311
        view_149 = torch.ops.aten.reshape.default(view_148, [48, 576]);  view_148 = None
        mm_38 = torch.ops.aten.mm.default(view_149, permute_62);  view_149 = permute_62 = None
        view_151 = torch.ops.aten.reshape.default(view_135, [48, 576]);  view_135 = None
        add_41 = torch.ops.aten.add.Tensor(view_151, mm_38);  view_151 = mm_38 = None
        view_153 = torch.ops.aten.reshape.default(add_41, [1, 48, 576]);  add_41 = None
        pow_12 = torch.ops.aten.pow.Tensor_Scalar(view_153, 2)
        mean_11 = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None
        add_42 = torch.ops.aten.add.Tensor(mean_11, 1e-05);  mean_11 = None
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_54 = torch.ops.aten.mul.Tensor(view_153, rsqrt_11);  rsqrt_11 = None
        mul_55 = torch.ops.aten.mul.Tensor(arg51_1, mul_54);  arg51_1 = mul_54 = None
        view_154 = torch.ops.aten.reshape.default(mul_55, [48, 576]);  mul_55 = None
        cat_default_48 = self._frozen_param495
        mm_default_48 = torch.ops.aten.mm.default(view_154, cat_default_48);  view_154 = cat_default_48 = None
        split_with_sizes_default_48 = torch.ops.aten.split_with_sizes.default(mm_default_48, [1536, 1536], 1);  mm_default_48 = None
        getitem_237 = split_with_sizes_default_48[0]
        getitem_238 = split_with_sizes_default_48[1];  split_with_sizes_default_48 = None
        view_155 = torch.ops.aten.reshape.default(getitem_238, [1, 48, 1536]);  getitem_238 = None
        neg_17 = torch.ops.aten.neg.default(view_155)
        exp_5 = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_43 = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5 = torch.ops.aten.div.Tensor(view_155, add_43);  view_155 = add_43 = None
        view_157 = torch.ops.aten.reshape.default(getitem_237, [1, 48, 1536]);  getitem_237 = None
        mul_56 = torch.ops.aten.mul.Tensor(div_5, view_157);  div_5 = view_157 = None
        permute_65 = self._frozen_param314
        view_158 = torch.ops.aten.reshape.default(mul_56, [48, 1536]);  mul_56 = None
        mm_41 = torch.ops.aten.mm.default(view_158, permute_65);  view_158 = permute_65 = None
        view_160 = torch.ops.aten.reshape.default(view_153, [48, 576]);  view_153 = None
        add_44 = torch.ops.aten.add.Tensor(view_160, mm_41);  view_160 = mm_41 = None
        view_162 = torch.ops.aten.reshape.default(add_44, [1, 48, 576]);  add_44 = None
        pow_13 = torch.ops.aten.pow.Tensor_Scalar(view_162, 2)
        mean_12 = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None
        add_45 = torch.ops.aten.add.Tensor(mean_12, 1e-05);  mean_12 = None
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        mul_57 = torch.ops.aten.mul.Tensor(view_162, rsqrt_12);  rsqrt_12 = None
        mul_58 = torch.ops.aten.mul.Tensor(arg55_1, mul_57);  arg55_1 = mul_57 = None
        view_163 = torch.ops.aten.reshape.default(mul_58, [48, 576]);  mul_58 = None
        cat_default_47 = self._frozen_param496
        mm_default_47 = torch.ops.aten.mm.default(view_163, cat_default_47);  view_163 = cat_default_47 = None
        split_with_sizes_default_47 = torch.ops.aten.split_with_sizes.default(mm_default_47, [192, 576, 192], 1);  mm_default_47 = None
        getitem_234 = split_with_sizes_default_47[0]
        getitem_235 = split_with_sizes_default_47[1]
        view_164 = torch.ops.aten.reshape.default(getitem_235, [1, 48, 576]);  getitem_235 = None
        view_165 = torch.ops.aten.reshape.default(view_164, [1, 48, -1, 64]);  view_164 = None
        permute_67 = torch.ops.aten.permute.default(view_165, [0, 2, 1, 3]);  view_165 = None
        getitem_236 = split_with_sizes_default_47[2];  split_with_sizes_default_47 = None
        view_167 = torch.ops.aten.reshape.default(getitem_236, [1, 48, 192]);  getitem_236 = None
        view_168 = torch.ops.aten.reshape.default(view_167, [1, 48, -1, 64]);  view_167 = None
        permute_69 = torch.ops.aten.permute.default(view_168, [0, 2, 1, 3]);  view_168 = None
        view_170 = torch.ops.aten.reshape.default(getitem_234, [1, 48, 192]);  getitem_234 = None
        view_171 = torch.ops.aten.reshape.default(view_170, [1, 48, -1, 64]);  view_170 = None
        permute_71 = torch.ops.aten.permute.default(view_171, [0, 2, 1, 3]);  view_171 = None
        mul_59 = torch.ops.aten.mul.Tensor(permute_67, unsqueeze_12)
        slice_28 = torch.ops.aten.slice.Tensor(permute_67, 3, 0, 32)
        slice_29 = torch.ops.aten.slice.Tensor(permute_67, 3, 32, 9223372036854775807);  permute_67 = None
        neg_18 = torch.ops.aten.neg.default(slice_29);  slice_29 = None
        cat_13 = torch.ops.aten.cat.default([neg_18, slice_28], -1);  neg_18 = slice_28 = None
        mul_60 = torch.ops.aten.mul.Tensor(cat_13, unsqueeze_13);  cat_13 = None
        add_46 = torch.ops.aten.add.Tensor(mul_59, mul_60);  mul_59 = mul_60 = None
        mul_61 = torch.ops.aten.mul.Tensor(permute_69, unsqueeze_12)
        slice_30 = torch.ops.aten.slice.Tensor(permute_69, 3, 0, 32)
        slice_31 = torch.ops.aten.slice.Tensor(permute_69, 3, 32, 9223372036854775807);  permute_69 = None
        neg_19 = torch.ops.aten.neg.default(slice_31);  slice_31 = None
        cat_14 = torch.ops.aten.cat.default([neg_19, slice_30], -1);  neg_19 = slice_30 = None
        mul_62 = torch.ops.aten.mul.Tensor(cat_14, unsqueeze_13);  cat_14 = None
        add_47 = torch.ops.aten.add.Tensor(mul_61, mul_62);  mul_61 = mul_62 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(add_47, 2);  add_47 = None
        expand_21 = torch.ops.aten.expand.default(unsqueeze_38, [1, 3, 3, 48, 64]);  unsqueeze_38 = None
        clone_14 = torch.ops.aten.clone.default(expand_21, memory_format = torch.contiguous_format);  expand_21 = None
        view_172 = torch.ops.aten.reshape.default(clone_14, [1, 9, 48, 64]);  clone_14 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(permute_71, 2);  permute_71 = None
        expand_22 = torch.ops.aten.expand.default(unsqueeze_39, [1, 3, 3, 48, 64]);  unsqueeze_39 = None
        clone_15 = torch.ops.aten.clone.default(expand_22, memory_format = torch.contiguous_format);  expand_22 = None
        view_173 = torch.ops.aten.reshape.default(clone_15, [1, 9, 48, 64]);  clone_15 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_46, view_172, view_173, expand_5, False, scale = 0.125);  add_46 = view_172 = view_173 = None
        getitem_24 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_72 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_175 = torch.ops.aten.reshape.default(permute_72, [1, 48, -1]);  permute_72 = None
        permute_73 = self._frozen_param318
        view_176 = torch.ops.aten.reshape.default(view_175, [48, 576]);  view_175 = None
        mm_45 = torch.ops.aten.mm.default(view_176, permute_73);  view_176 = permute_73 = None
        view_178 = torch.ops.aten.reshape.default(view_162, [48, 576]);  view_162 = None
        add_48 = torch.ops.aten.add.Tensor(view_178, mm_45);  view_178 = mm_45 = None
        view_180 = torch.ops.aten.reshape.default(add_48, [1, 48, 576]);  add_48 = None
        pow_14 = torch.ops.aten.pow.Tensor_Scalar(view_180, 2)
        mean_13 = torch.ops.aten.mean.dim(pow_14, [-1], True);  pow_14 = None
        add_49 = torch.ops.aten.add.Tensor(mean_13, 1e-05);  mean_13 = None
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_63 = torch.ops.aten.mul.Tensor(view_180, rsqrt_13);  rsqrt_13 = None
        mul_64 = torch.ops.aten.mul.Tensor(arg60_1, mul_63);  arg60_1 = mul_63 = None
        view_181 = torch.ops.aten.reshape.default(mul_64, [48, 576]);  mul_64 = None
        cat_default_46 = self._frozen_param497
        mm_default_46 = torch.ops.aten.mm.default(view_181, cat_default_46);  view_181 = cat_default_46 = None
        split_with_sizes_default_46 = torch.ops.aten.split_with_sizes.default(mm_default_46, [1536, 1536], 1);  mm_default_46 = None
        getitem_232 = split_with_sizes_default_46[0]
        getitem_233 = split_with_sizes_default_46[1];  split_with_sizes_default_46 = None
        view_182 = torch.ops.aten.reshape.default(getitem_233, [1, 48, 1536]);  getitem_233 = None
        neg_20 = torch.ops.aten.neg.default(view_182)
        exp_6 = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_50 = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6 = torch.ops.aten.div.Tensor(view_182, add_50);  view_182 = add_50 = None
        view_184 = torch.ops.aten.reshape.default(getitem_232, [1, 48, 1536]);  getitem_232 = None
        mul_65 = torch.ops.aten.mul.Tensor(div_6, view_184);  div_6 = view_184 = None
        permute_76 = self._frozen_param321
        view_185 = torch.ops.aten.reshape.default(mul_65, [48, 1536]);  mul_65 = None
        mm_48 = torch.ops.aten.mm.default(view_185, permute_76);  view_185 = permute_76 = None
        view_187 = torch.ops.aten.reshape.default(view_180, [48, 576]);  view_180 = None
        add_51 = torch.ops.aten.add.Tensor(view_187, mm_48);  view_187 = mm_48 = None
        view_189 = torch.ops.aten.reshape.default(add_51, [1, 48, 576]);  add_51 = None
        pow_15 = torch.ops.aten.pow.Tensor_Scalar(view_189, 2)
        mean_14 = torch.ops.aten.mean.dim(pow_15, [-1], True);  pow_15 = None
        add_52 = torch.ops.aten.add.Tensor(mean_14, 1e-05);  mean_14 = None
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_189, rsqrt_14);  rsqrt_14 = None
        mul_67 = torch.ops.aten.mul.Tensor(arg64_1, mul_66);  arg64_1 = mul_66 = None
        view_190 = torch.ops.aten.reshape.default(mul_67, [48, 576]);  mul_67 = None
        cat_default_45 = self._frozen_param498
        mm_default_45 = torch.ops.aten.mm.default(view_190, cat_default_45);  view_190 = cat_default_45 = None
        split_with_sizes_default_45 = torch.ops.aten.split_with_sizes.default(mm_default_45, [192, 576, 192], 1);  mm_default_45 = None
        getitem_229 = split_with_sizes_default_45[0]
        getitem_230 = split_with_sizes_default_45[1]
        view_191 = torch.ops.aten.reshape.default(getitem_230, [1, 48, 576]);  getitem_230 = None
        view_192 = torch.ops.aten.reshape.default(view_191, [1, 48, -1, 64]);  view_191 = None
        permute_78 = torch.ops.aten.permute.default(view_192, [0, 2, 1, 3]);  view_192 = None
        getitem_231 = split_with_sizes_default_45[2];  split_with_sizes_default_45 = None
        view_194 = torch.ops.aten.reshape.default(getitem_231, [1, 48, 192]);  getitem_231 = None
        view_195 = torch.ops.aten.reshape.default(view_194, [1, 48, -1, 64]);  view_194 = None
        permute_80 = torch.ops.aten.permute.default(view_195, [0, 2, 1, 3]);  view_195 = None
        view_197 = torch.ops.aten.reshape.default(getitem_229, [1, 48, 192]);  getitem_229 = None
        view_198 = torch.ops.aten.reshape.default(view_197, [1, 48, -1, 64]);  view_197 = None
        permute_82 = torch.ops.aten.permute.default(view_198, [0, 2, 1, 3]);  view_198 = None
        mul_68 = torch.ops.aten.mul.Tensor(permute_78, unsqueeze_12)
        slice_32 = torch.ops.aten.slice.Tensor(permute_78, 3, 0, 32)
        slice_33 = torch.ops.aten.slice.Tensor(permute_78, 3, 32, 9223372036854775807);  permute_78 = None
        neg_21 = torch.ops.aten.neg.default(slice_33);  slice_33 = None
        cat_15 = torch.ops.aten.cat.default([neg_21, slice_32], -1);  neg_21 = slice_32 = None
        mul_69 = torch.ops.aten.mul.Tensor(cat_15, unsqueeze_13);  cat_15 = None
        add_53 = torch.ops.aten.add.Tensor(mul_68, mul_69);  mul_68 = mul_69 = None
        mul_70 = torch.ops.aten.mul.Tensor(permute_80, unsqueeze_12)
        slice_34 = torch.ops.aten.slice.Tensor(permute_80, 3, 0, 32)
        slice_35 = torch.ops.aten.slice.Tensor(permute_80, 3, 32, 9223372036854775807);  permute_80 = None
        neg_22 = torch.ops.aten.neg.default(slice_35);  slice_35 = None
        cat_16 = torch.ops.aten.cat.default([neg_22, slice_34], -1);  neg_22 = slice_34 = None
        mul_71 = torch.ops.aten.mul.Tensor(cat_16, unsqueeze_13);  cat_16 = None
        add_54 = torch.ops.aten.add.Tensor(mul_70, mul_71);  mul_70 = mul_71 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(add_54, 2);  add_54 = None
        expand_24 = torch.ops.aten.expand.default(unsqueeze_42, [1, 3, 3, 48, 64]);  unsqueeze_42 = None
        clone_16 = torch.ops.aten.clone.default(expand_24, memory_format = torch.contiguous_format);  expand_24 = None
        view_199 = torch.ops.aten.reshape.default(clone_16, [1, 9, 48, 64]);  clone_16 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(permute_82, 2);  permute_82 = None
        expand_25 = torch.ops.aten.expand.default(unsqueeze_43, [1, 3, 3, 48, 64]);  unsqueeze_43 = None
        clone_17 = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_200 = torch.ops.aten.reshape.default(clone_17, [1, 9, 48, 64]);  clone_17 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_53, view_199, view_200, expand_5, False, scale = 0.125);  add_53 = view_199 = view_200 = None
        getitem_28 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_83 = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None
        view_202 = torch.ops.aten.reshape.default(permute_83, [1, 48, -1]);  permute_83 = None
        permute_84 = self._frozen_param325
        view_203 = torch.ops.aten.reshape.default(view_202, [48, 576]);  view_202 = None
        mm_52 = torch.ops.aten.mm.default(view_203, permute_84);  view_203 = permute_84 = None
        view_205 = torch.ops.aten.reshape.default(view_189, [48, 576]);  view_189 = None
        add_55 = torch.ops.aten.add.Tensor(view_205, mm_52);  view_205 = mm_52 = None
        view_207 = torch.ops.aten.reshape.default(add_55, [1, 48, 576]);  add_55 = None
        pow_16 = torch.ops.aten.pow.Tensor_Scalar(view_207, 2)
        mean_15 = torch.ops.aten.mean.dim(pow_16, [-1], True);  pow_16 = None
        add_56 = torch.ops.aten.add.Tensor(mean_15, 1e-05);  mean_15 = None
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_72 = torch.ops.aten.mul.Tensor(view_207, rsqrt_15);  rsqrt_15 = None
        mul_73 = torch.ops.aten.mul.Tensor(arg69_1, mul_72);  arg69_1 = mul_72 = None
        view_208 = torch.ops.aten.reshape.default(mul_73, [48, 576]);  mul_73 = None
        cat_default_44 = self._frozen_param499
        mm_default_44 = torch.ops.aten.mm.default(view_208, cat_default_44);  view_208 = cat_default_44 = None
        split_with_sizes_default_44 = torch.ops.aten.split_with_sizes.default(mm_default_44, [1536, 1536], 1);  mm_default_44 = None
        getitem_227 = split_with_sizes_default_44[0]
        getitem_228 = split_with_sizes_default_44[1];  split_with_sizes_default_44 = None
        view_209 = torch.ops.aten.reshape.default(getitem_228, [1, 48, 1536]);  getitem_228 = None
        neg_23 = torch.ops.aten.neg.default(view_209)
        exp_7 = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_57 = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7 = torch.ops.aten.div.Tensor(view_209, add_57);  view_209 = add_57 = None
        view_211 = torch.ops.aten.reshape.default(getitem_227, [1, 48, 1536]);  getitem_227 = None
        mul_74 = torch.ops.aten.mul.Tensor(div_7, view_211);  div_7 = view_211 = None
        permute_87 = self._frozen_param328
        view_212 = torch.ops.aten.reshape.default(mul_74, [48, 1536]);  mul_74 = None
        mm_55 = torch.ops.aten.mm.default(view_212, permute_87);  view_212 = permute_87 = None
        view_214 = torch.ops.aten.reshape.default(view_207, [48, 576]);  view_207 = None
        add_58 = torch.ops.aten.add.Tensor(view_214, mm_55);  view_214 = mm_55 = None
        view_216 = torch.ops.aten.reshape.default(add_58, [1, 48, 576]);  add_58 = None
        pow_17 = torch.ops.aten.pow.Tensor_Scalar(view_216, 2)
        mean_16 = torch.ops.aten.mean.dim(pow_17, [-1], True);  pow_17 = None
        add_59 = torch.ops.aten.add.Tensor(mean_16, 1e-05);  mean_16 = None
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        mul_75 = torch.ops.aten.mul.Tensor(view_216, rsqrt_16);  rsqrt_16 = None
        mul_76 = torch.ops.aten.mul.Tensor(arg73_1, mul_75);  arg73_1 = mul_75 = None
        view_217 = torch.ops.aten.reshape.default(mul_76, [48, 576]);  mul_76 = None
        cat_default_43 = self._frozen_param500
        mm_default_43 = torch.ops.aten.mm.default(view_217, cat_default_43);  view_217 = cat_default_43 = None
        split_with_sizes_default_43 = torch.ops.aten.split_with_sizes.default(mm_default_43, [192, 576, 192], 1);  mm_default_43 = None
        getitem_224 = split_with_sizes_default_43[0]
        getitem_225 = split_with_sizes_default_43[1]
        view_218 = torch.ops.aten.reshape.default(getitem_225, [1, 48, 576]);  getitem_225 = None
        view_219 = torch.ops.aten.reshape.default(view_218, [1, 48, -1, 64]);  view_218 = None
        permute_89 = torch.ops.aten.permute.default(view_219, [0, 2, 1, 3]);  view_219 = None
        getitem_226 = split_with_sizes_default_43[2];  split_with_sizes_default_43 = None
        view_221 = torch.ops.aten.reshape.default(getitem_226, [1, 48, 192]);  getitem_226 = None
        view_222 = torch.ops.aten.reshape.default(view_221, [1, 48, -1, 64]);  view_221 = None
        permute_91 = torch.ops.aten.permute.default(view_222, [0, 2, 1, 3]);  view_222 = None
        view_224 = torch.ops.aten.reshape.default(getitem_224, [1, 48, 192]);  getitem_224 = None
        view_225 = torch.ops.aten.reshape.default(view_224, [1, 48, -1, 64]);  view_224 = None
        permute_93 = torch.ops.aten.permute.default(view_225, [0, 2, 1, 3]);  view_225 = None
        mul_77 = torch.ops.aten.mul.Tensor(permute_89, unsqueeze_12)
        slice_36 = torch.ops.aten.slice.Tensor(permute_89, 3, 0, 32)
        slice_37 = torch.ops.aten.slice.Tensor(permute_89, 3, 32, 9223372036854775807);  permute_89 = None
        neg_24 = torch.ops.aten.neg.default(slice_37);  slice_37 = None
        cat_17 = torch.ops.aten.cat.default([neg_24, slice_36], -1);  neg_24 = slice_36 = None
        mul_78 = torch.ops.aten.mul.Tensor(cat_17, unsqueeze_13);  cat_17 = None
        add_60 = torch.ops.aten.add.Tensor(mul_77, mul_78);  mul_77 = mul_78 = None
        mul_79 = torch.ops.aten.mul.Tensor(permute_91, unsqueeze_12)
        slice_38 = torch.ops.aten.slice.Tensor(permute_91, 3, 0, 32)
        slice_39 = torch.ops.aten.slice.Tensor(permute_91, 3, 32, 9223372036854775807);  permute_91 = None
        neg_25 = torch.ops.aten.neg.default(slice_39);  slice_39 = None
        cat_18 = torch.ops.aten.cat.default([neg_25, slice_38], -1);  neg_25 = slice_38 = None
        mul_80 = torch.ops.aten.mul.Tensor(cat_18, unsqueeze_13);  cat_18 = None
        add_61 = torch.ops.aten.add.Tensor(mul_79, mul_80);  mul_79 = mul_80 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(add_61, 2);  add_61 = None
        expand_27 = torch.ops.aten.expand.default(unsqueeze_46, [1, 3, 3, 48, 64]);  unsqueeze_46 = None
        clone_18 = torch.ops.aten.clone.default(expand_27, memory_format = torch.contiguous_format);  expand_27 = None
        view_226 = torch.ops.aten.reshape.default(clone_18, [1, 9, 48, 64]);  clone_18 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(permute_93, 2);  permute_93 = None
        expand_28 = torch.ops.aten.expand.default(unsqueeze_47, [1, 3, 3, 48, 64]);  unsqueeze_47 = None
        clone_19 = torch.ops.aten.clone.default(expand_28, memory_format = torch.contiguous_format);  expand_28 = None
        view_227 = torch.ops.aten.reshape.default(clone_19, [1, 9, 48, 64]);  clone_19 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_60, view_226, view_227, expand_5, False, scale = 0.125);  add_60 = view_226 = view_227 = None
        getitem_32 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_94 = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None
        view_229 = torch.ops.aten.reshape.default(permute_94, [1, 48, -1]);  permute_94 = None
        permute_95 = self._frozen_param332
        view_230 = torch.ops.aten.reshape.default(view_229, [48, 576]);  view_229 = None
        mm_59 = torch.ops.aten.mm.default(view_230, permute_95);  view_230 = permute_95 = None
        view_232 = torch.ops.aten.reshape.default(view_216, [48, 576]);  view_216 = None
        add_62 = torch.ops.aten.add.Tensor(view_232, mm_59);  view_232 = mm_59 = None
        view_234 = torch.ops.aten.reshape.default(add_62, [1, 48, 576]);  add_62 = None
        pow_18 = torch.ops.aten.pow.Tensor_Scalar(view_234, 2)
        mean_17 = torch.ops.aten.mean.dim(pow_18, [-1], True);  pow_18 = None
        add_63 = torch.ops.aten.add.Tensor(mean_17, 1e-05);  mean_17 = None
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_234, rsqrt_17);  rsqrt_17 = None
        mul_82 = torch.ops.aten.mul.Tensor(arg78_1, mul_81);  arg78_1 = mul_81 = None
        view_235 = torch.ops.aten.reshape.default(mul_82, [48, 576]);  mul_82 = None
        cat_default_42 = self._frozen_param501
        mm_default_42 = torch.ops.aten.mm.default(view_235, cat_default_42);  view_235 = cat_default_42 = None
        split_with_sizes_default_42 = torch.ops.aten.split_with_sizes.default(mm_default_42, [1536, 1536], 1);  mm_default_42 = None
        getitem_222 = split_with_sizes_default_42[0]
        getitem_223 = split_with_sizes_default_42[1];  split_with_sizes_default_42 = None
        view_236 = torch.ops.aten.reshape.default(getitem_223, [1, 48, 1536]);  getitem_223 = None
        neg_26 = torch.ops.aten.neg.default(view_236)
        exp_8 = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_64 = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8 = torch.ops.aten.div.Tensor(view_236, add_64);  view_236 = add_64 = None
        view_238 = torch.ops.aten.reshape.default(getitem_222, [1, 48, 1536]);  getitem_222 = None
        mul_83 = torch.ops.aten.mul.Tensor(div_8, view_238);  div_8 = view_238 = None
        permute_98 = self._frozen_param335
        view_239 = torch.ops.aten.reshape.default(mul_83, [48, 1536]);  mul_83 = None
        mm_62 = torch.ops.aten.mm.default(view_239, permute_98);  view_239 = permute_98 = None
        view_241 = torch.ops.aten.reshape.default(view_234, [48, 576]);  view_234 = None
        add_65 = torch.ops.aten.add.Tensor(view_241, mm_62);  view_241 = mm_62 = None
        view_243 = torch.ops.aten.reshape.default(add_65, [1, 48, 576]);  add_65 = None
        pow_19 = torch.ops.aten.pow.Tensor_Scalar(view_243, 2)
        mean_18 = torch.ops.aten.mean.dim(pow_19, [-1], True);  pow_19 = None
        add_66 = torch.ops.aten.add.Tensor(mean_18, 1e-05);  mean_18 = None
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        mul_84 = torch.ops.aten.mul.Tensor(view_243, rsqrt_18);  rsqrt_18 = None
        mul_85 = torch.ops.aten.mul.Tensor(arg82_1, mul_84);  arg82_1 = mul_84 = None
        view_244 = torch.ops.aten.reshape.default(mul_85, [48, 576]);  mul_85 = None
        cat_default_41 = self._frozen_param502
        mm_default_41 = torch.ops.aten.mm.default(view_244, cat_default_41);  view_244 = cat_default_41 = None
        split_with_sizes_default_41 = torch.ops.aten.split_with_sizes.default(mm_default_41, [192, 576, 192], 1);  mm_default_41 = None
        getitem_219 = split_with_sizes_default_41[0]
        getitem_220 = split_with_sizes_default_41[1]
        view_245 = torch.ops.aten.reshape.default(getitem_220, [1, 48, 576]);  getitem_220 = None
        view_246 = torch.ops.aten.reshape.default(view_245, [1, 48, -1, 64]);  view_245 = None
        permute_100 = torch.ops.aten.permute.default(view_246, [0, 2, 1, 3]);  view_246 = None
        getitem_221 = split_with_sizes_default_41[2];  split_with_sizes_default_41 = None
        view_248 = torch.ops.aten.reshape.default(getitem_221, [1, 48, 192]);  getitem_221 = None
        view_249 = torch.ops.aten.reshape.default(view_248, [1, 48, -1, 64]);  view_248 = None
        permute_102 = torch.ops.aten.permute.default(view_249, [0, 2, 1, 3]);  view_249 = None
        view_251 = torch.ops.aten.reshape.default(getitem_219, [1, 48, 192]);  getitem_219 = None
        view_252 = torch.ops.aten.reshape.default(view_251, [1, 48, -1, 64]);  view_251 = None
        permute_104 = torch.ops.aten.permute.default(view_252, [0, 2, 1, 3]);  view_252 = None
        mul_86 = torch.ops.aten.mul.Tensor(permute_100, unsqueeze_12)
        slice_40 = torch.ops.aten.slice.Tensor(permute_100, 3, 0, 32)
        slice_41 = torch.ops.aten.slice.Tensor(permute_100, 3, 32, 9223372036854775807);  permute_100 = None
        neg_27 = torch.ops.aten.neg.default(slice_41);  slice_41 = None
        cat_19 = torch.ops.aten.cat.default([neg_27, slice_40], -1);  neg_27 = slice_40 = None
        mul_87 = torch.ops.aten.mul.Tensor(cat_19, unsqueeze_13);  cat_19 = None
        add_67 = torch.ops.aten.add.Tensor(mul_86, mul_87);  mul_86 = mul_87 = None
        mul_88 = torch.ops.aten.mul.Tensor(permute_102, unsqueeze_12)
        slice_42 = torch.ops.aten.slice.Tensor(permute_102, 3, 0, 32)
        slice_43 = torch.ops.aten.slice.Tensor(permute_102, 3, 32, 9223372036854775807);  permute_102 = None
        neg_28 = torch.ops.aten.neg.default(slice_43);  slice_43 = None
        cat_20 = torch.ops.aten.cat.default([neg_28, slice_42], -1);  neg_28 = slice_42 = None
        mul_89 = torch.ops.aten.mul.Tensor(cat_20, unsqueeze_13);  cat_20 = None
        add_68 = torch.ops.aten.add.Tensor(mul_88, mul_89);  mul_88 = mul_89 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(add_68, 2);  add_68 = None
        expand_30 = torch.ops.aten.expand.default(unsqueeze_50, [1, 3, 3, 48, 64]);  unsqueeze_50 = None
        clone_20 = torch.ops.aten.clone.default(expand_30, memory_format = torch.contiguous_format);  expand_30 = None
        view_253 = torch.ops.aten.reshape.default(clone_20, [1, 9, 48, 64]);  clone_20 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(permute_104, 2);  permute_104 = None
        expand_31 = torch.ops.aten.expand.default(unsqueeze_51, [1, 3, 3, 48, 64]);  unsqueeze_51 = None
        clone_21 = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_254 = torch.ops.aten.reshape.default(clone_21, [1, 9, 48, 64]);  clone_21 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_67, view_253, view_254, expand_5, False, scale = 0.125);  add_67 = view_253 = view_254 = None
        getitem_36 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_105 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_256 = torch.ops.aten.reshape.default(permute_105, [1, 48, -1]);  permute_105 = None
        permute_106 = self._frozen_param339
        view_257 = torch.ops.aten.reshape.default(view_256, [48, 576]);  view_256 = None
        mm_66 = torch.ops.aten.mm.default(view_257, permute_106);  view_257 = permute_106 = None
        view_259 = torch.ops.aten.reshape.default(view_243, [48, 576]);  view_243 = None
        add_69 = torch.ops.aten.add.Tensor(view_259, mm_66);  view_259 = mm_66 = None
        view_261 = torch.ops.aten.reshape.default(add_69, [1, 48, 576]);  add_69 = None
        pow_20 = torch.ops.aten.pow.Tensor_Scalar(view_261, 2)
        mean_19 = torch.ops.aten.mean.dim(pow_20, [-1], True);  pow_20 = None
        add_70 = torch.ops.aten.add.Tensor(mean_19, 1e-05);  mean_19 = None
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_90 = torch.ops.aten.mul.Tensor(view_261, rsqrt_19);  rsqrt_19 = None
        mul_91 = torch.ops.aten.mul.Tensor(arg87_1, mul_90);  arg87_1 = mul_90 = None
        view_262 = torch.ops.aten.reshape.default(mul_91, [48, 576]);  mul_91 = None
        cat_default_40 = self._frozen_param503
        mm_default_40 = torch.ops.aten.mm.default(view_262, cat_default_40);  view_262 = cat_default_40 = None
        split_with_sizes_default_40 = torch.ops.aten.split_with_sizes.default(mm_default_40, [1536, 1536], 1);  mm_default_40 = None
        getitem_217 = split_with_sizes_default_40[0]
        getitem_218 = split_with_sizes_default_40[1];  split_with_sizes_default_40 = None
        view_263 = torch.ops.aten.reshape.default(getitem_218, [1, 48, 1536]);  getitem_218 = None
        neg_29 = torch.ops.aten.neg.default(view_263)
        exp_9 = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_71 = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9 = torch.ops.aten.div.Tensor(view_263, add_71);  view_263 = add_71 = None
        view_265 = torch.ops.aten.reshape.default(getitem_217, [1, 48, 1536]);  getitem_217 = None
        mul_92 = torch.ops.aten.mul.Tensor(div_9, view_265);  div_9 = view_265 = None
        permute_109 = self._frozen_param342
        view_266 = torch.ops.aten.reshape.default(mul_92, [48, 1536]);  mul_92 = None
        mm_69 = torch.ops.aten.mm.default(view_266, permute_109);  view_266 = permute_109 = None
        view_268 = torch.ops.aten.reshape.default(view_261, [48, 576]);  view_261 = None
        add_72 = torch.ops.aten.add.Tensor(view_268, mm_69);  view_268 = mm_69 = None
        view_270 = torch.ops.aten.reshape.default(add_72, [1, 48, 576]);  add_72 = None
        pow_21 = torch.ops.aten.pow.Tensor_Scalar(view_270, 2)
        mean_20 = torch.ops.aten.mean.dim(pow_21, [-1], True);  pow_21 = None
        add_73 = torch.ops.aten.add.Tensor(mean_20, 1e-05);  mean_20 = None
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        mul_93 = torch.ops.aten.mul.Tensor(view_270, rsqrt_20);  rsqrt_20 = None
        mul_94 = torch.ops.aten.mul.Tensor(arg91_1, mul_93);  arg91_1 = mul_93 = None
        view_271 = torch.ops.aten.reshape.default(mul_94, [48, 576]);  mul_94 = None
        cat_default_39 = self._frozen_param504
        mm_default_39 = torch.ops.aten.mm.default(view_271, cat_default_39);  view_271 = cat_default_39 = None
        split_with_sizes_default_39 = torch.ops.aten.split_with_sizes.default(mm_default_39, [192, 576, 192], 1);  mm_default_39 = None
        getitem_214 = split_with_sizes_default_39[0]
        getitem_215 = split_with_sizes_default_39[1]
        view_272 = torch.ops.aten.reshape.default(getitem_215, [1, 48, 576]);  getitem_215 = None
        view_273 = torch.ops.aten.reshape.default(view_272, [1, 48, -1, 64]);  view_272 = None
        permute_111 = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None
        getitem_216 = split_with_sizes_default_39[2];  split_with_sizes_default_39 = None
        view_275 = torch.ops.aten.reshape.default(getitem_216, [1, 48, 192]);  getitem_216 = None
        view_276 = torch.ops.aten.reshape.default(view_275, [1, 48, -1, 64]);  view_275 = None
        permute_113 = torch.ops.aten.permute.default(view_276, [0, 2, 1, 3]);  view_276 = None
        view_278 = torch.ops.aten.reshape.default(getitem_214, [1, 48, 192]);  getitem_214 = None
        view_279 = torch.ops.aten.reshape.default(view_278, [1, 48, -1, 64]);  view_278 = None
        permute_115 = torch.ops.aten.permute.default(view_279, [0, 2, 1, 3]);  view_279 = None
        mul_95 = torch.ops.aten.mul.Tensor(permute_111, unsqueeze_12)
        slice_44 = torch.ops.aten.slice.Tensor(permute_111, 3, 0, 32)
        slice_45 = torch.ops.aten.slice.Tensor(permute_111, 3, 32, 9223372036854775807);  permute_111 = None
        neg_30 = torch.ops.aten.neg.default(slice_45);  slice_45 = None
        cat_21 = torch.ops.aten.cat.default([neg_30, slice_44], -1);  neg_30 = slice_44 = None
        mul_96 = torch.ops.aten.mul.Tensor(cat_21, unsqueeze_13);  cat_21 = None
        add_74 = torch.ops.aten.add.Tensor(mul_95, mul_96);  mul_95 = mul_96 = None
        mul_97 = torch.ops.aten.mul.Tensor(permute_113, unsqueeze_12)
        slice_46 = torch.ops.aten.slice.Tensor(permute_113, 3, 0, 32)
        slice_47 = torch.ops.aten.slice.Tensor(permute_113, 3, 32, 9223372036854775807);  permute_113 = None
        neg_31 = torch.ops.aten.neg.default(slice_47);  slice_47 = None
        cat_22 = torch.ops.aten.cat.default([neg_31, slice_46], -1);  neg_31 = slice_46 = None
        mul_98 = torch.ops.aten.mul.Tensor(cat_22, unsqueeze_13);  cat_22 = None
        add_75 = torch.ops.aten.add.Tensor(mul_97, mul_98);  mul_97 = mul_98 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(add_75, 2);  add_75 = None
        expand_33 = torch.ops.aten.expand.default(unsqueeze_54, [1, 3, 3, 48, 64]);  unsqueeze_54 = None
        clone_22 = torch.ops.aten.clone.default(expand_33, memory_format = torch.contiguous_format);  expand_33 = None
        view_280 = torch.ops.aten.reshape.default(clone_22, [1, 9, 48, 64]);  clone_22 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(permute_115, 2);  permute_115 = None
        expand_34 = torch.ops.aten.expand.default(unsqueeze_55, [1, 3, 3, 48, 64]);  unsqueeze_55 = None
        clone_23 = torch.ops.aten.clone.default(expand_34, memory_format = torch.contiguous_format);  expand_34 = None
        view_281 = torch.ops.aten.reshape.default(clone_23, [1, 9, 48, 64]);  clone_23 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_74, view_280, view_281, expand_5, False, scale = 0.125);  add_74 = view_280 = view_281 = None
        getitem_40 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_116 = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_283 = torch.ops.aten.reshape.default(permute_116, [1, 48, -1]);  permute_116 = None
        permute_117 = self._frozen_param346
        view_284 = torch.ops.aten.reshape.default(view_283, [48, 576]);  view_283 = None
        mm_73 = torch.ops.aten.mm.default(view_284, permute_117);  view_284 = permute_117 = None
        view_286 = torch.ops.aten.reshape.default(view_270, [48, 576]);  view_270 = None
        add_76 = torch.ops.aten.add.Tensor(view_286, mm_73);  view_286 = mm_73 = None
        view_288 = torch.ops.aten.reshape.default(add_76, [1, 48, 576]);  add_76 = None
        pow_22 = torch.ops.aten.pow.Tensor_Scalar(view_288, 2)
        mean_21 = torch.ops.aten.mean.dim(pow_22, [-1], True);  pow_22 = None
        add_77 = torch.ops.aten.add.Tensor(mean_21, 1e-05);  mean_21 = None
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_99 = torch.ops.aten.mul.Tensor(view_288, rsqrt_21);  rsqrt_21 = None
        mul_100 = torch.ops.aten.mul.Tensor(arg96_1, mul_99);  arg96_1 = mul_99 = None
        view_289 = torch.ops.aten.reshape.default(mul_100, [48, 576]);  mul_100 = None
        cat_default_38 = self._frozen_param505
        mm_default_38 = torch.ops.aten.mm.default(view_289, cat_default_38);  view_289 = cat_default_38 = None
        split_with_sizes_default_38 = torch.ops.aten.split_with_sizes.default(mm_default_38, [1536, 1536], 1);  mm_default_38 = None
        getitem_212 = split_with_sizes_default_38[0]
        getitem_213 = split_with_sizes_default_38[1];  split_with_sizes_default_38 = None
        view_290 = torch.ops.aten.reshape.default(getitem_213, [1, 48, 1536]);  getitem_213 = None
        neg_32 = torch.ops.aten.neg.default(view_290)
        exp_10 = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_78 = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10 = torch.ops.aten.div.Tensor(view_290, add_78);  view_290 = add_78 = None
        view_292 = torch.ops.aten.reshape.default(getitem_212, [1, 48, 1536]);  getitem_212 = None
        mul_101 = torch.ops.aten.mul.Tensor(div_10, view_292);  div_10 = view_292 = None
        permute_120 = self._frozen_param349
        view_293 = torch.ops.aten.reshape.default(mul_101, [48, 1536]);  mul_101 = None
        mm_76 = torch.ops.aten.mm.default(view_293, permute_120);  view_293 = permute_120 = None
        view_295 = torch.ops.aten.reshape.default(view_288, [48, 576]);  view_288 = None
        add_79 = torch.ops.aten.add.Tensor(view_295, mm_76);  view_295 = mm_76 = None
        view_297 = torch.ops.aten.reshape.default(add_79, [1, 48, 576]);  add_79 = None
        pow_23 = torch.ops.aten.pow.Tensor_Scalar(view_297, 2)
        mean_22 = torch.ops.aten.mean.dim(pow_23, [-1], True);  pow_23 = None
        add_80 = torch.ops.aten.add.Tensor(mean_22, 1e-05);  mean_22 = None
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        mul_102 = torch.ops.aten.mul.Tensor(view_297, rsqrt_22);  rsqrt_22 = None
        mul_103 = torch.ops.aten.mul.Tensor(arg100_1, mul_102);  arg100_1 = mul_102 = None
        view_298 = torch.ops.aten.reshape.default(mul_103, [48, 576]);  mul_103 = None
        cat_default_37 = self._frozen_param506
        mm_default_37 = torch.ops.aten.mm.default(view_298, cat_default_37);  view_298 = cat_default_37 = None
        split_with_sizes_default_37 = torch.ops.aten.split_with_sizes.default(mm_default_37, [192, 576, 192], 1);  mm_default_37 = None
        getitem_209 = split_with_sizes_default_37[0]
        getitem_210 = split_with_sizes_default_37[1]
        view_299 = torch.ops.aten.reshape.default(getitem_210, [1, 48, 576]);  getitem_210 = None
        view_300 = torch.ops.aten.reshape.default(view_299, [1, 48, -1, 64]);  view_299 = None
        permute_122 = torch.ops.aten.permute.default(view_300, [0, 2, 1, 3]);  view_300 = None
        getitem_211 = split_with_sizes_default_37[2];  split_with_sizes_default_37 = None
        view_302 = torch.ops.aten.reshape.default(getitem_211, [1, 48, 192]);  getitem_211 = None
        view_303 = torch.ops.aten.reshape.default(view_302, [1, 48, -1, 64]);  view_302 = None
        permute_124 = torch.ops.aten.permute.default(view_303, [0, 2, 1, 3]);  view_303 = None
        view_305 = torch.ops.aten.reshape.default(getitem_209, [1, 48, 192]);  getitem_209 = None
        view_306 = torch.ops.aten.reshape.default(view_305, [1, 48, -1, 64]);  view_305 = None
        permute_126 = torch.ops.aten.permute.default(view_306, [0, 2, 1, 3]);  view_306 = None
        mul_104 = torch.ops.aten.mul.Tensor(permute_122, unsqueeze_12)
        slice_48 = torch.ops.aten.slice.Tensor(permute_122, 3, 0, 32)
        slice_49 = torch.ops.aten.slice.Tensor(permute_122, 3, 32, 9223372036854775807);  permute_122 = None
        neg_33 = torch.ops.aten.neg.default(slice_49);  slice_49 = None
        cat_23 = torch.ops.aten.cat.default([neg_33, slice_48], -1);  neg_33 = slice_48 = None
        mul_105 = torch.ops.aten.mul.Tensor(cat_23, unsqueeze_13);  cat_23 = None
        add_81 = torch.ops.aten.add.Tensor(mul_104, mul_105);  mul_104 = mul_105 = None
        mul_106 = torch.ops.aten.mul.Tensor(permute_124, unsqueeze_12)
        slice_50 = torch.ops.aten.slice.Tensor(permute_124, 3, 0, 32)
        slice_51 = torch.ops.aten.slice.Tensor(permute_124, 3, 32, 9223372036854775807);  permute_124 = None
        neg_34 = torch.ops.aten.neg.default(slice_51);  slice_51 = None
        cat_24 = torch.ops.aten.cat.default([neg_34, slice_50], -1);  neg_34 = slice_50 = None
        mul_107 = torch.ops.aten.mul.Tensor(cat_24, unsqueeze_13);  cat_24 = None
        add_82 = torch.ops.aten.add.Tensor(mul_106, mul_107);  mul_106 = mul_107 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(add_82, 2);  add_82 = None
        expand_36 = torch.ops.aten.expand.default(unsqueeze_58, [1, 3, 3, 48, 64]);  unsqueeze_58 = None
        clone_24 = torch.ops.aten.clone.default(expand_36, memory_format = torch.contiguous_format);  expand_36 = None
        view_307 = torch.ops.aten.reshape.default(clone_24, [1, 9, 48, 64]);  clone_24 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(permute_126, 2);  permute_126 = None
        expand_37 = torch.ops.aten.expand.default(unsqueeze_59, [1, 3, 3, 48, 64]);  unsqueeze_59 = None
        clone_25 = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_308 = torch.ops.aten.reshape.default(clone_25, [1, 9, 48, 64]);  clone_25 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_81, view_307, view_308, expand_5, False, scale = 0.125);  add_81 = view_307 = view_308 = None
        getitem_44 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_127 = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None
        view_310 = torch.ops.aten.reshape.default(permute_127, [1, 48, -1]);  permute_127 = None
        permute_128 = self._frozen_param353
        view_311 = torch.ops.aten.reshape.default(view_310, [48, 576]);  view_310 = None
        mm_80 = torch.ops.aten.mm.default(view_311, permute_128);  view_311 = permute_128 = None
        view_313 = torch.ops.aten.reshape.default(view_297, [48, 576]);  view_297 = None
        add_83 = torch.ops.aten.add.Tensor(view_313, mm_80);  view_313 = mm_80 = None
        view_315 = torch.ops.aten.reshape.default(add_83, [1, 48, 576]);  add_83 = None
        pow_24 = torch.ops.aten.pow.Tensor_Scalar(view_315, 2)
        mean_23 = torch.ops.aten.mean.dim(pow_24, [-1], True);  pow_24 = None
        add_84 = torch.ops.aten.add.Tensor(mean_23, 1e-05);  mean_23 = None
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        mul_108 = torch.ops.aten.mul.Tensor(view_315, rsqrt_23);  rsqrt_23 = None
        mul_109 = torch.ops.aten.mul.Tensor(arg105_1, mul_108);  arg105_1 = mul_108 = None
        view_316 = torch.ops.aten.reshape.default(mul_109, [48, 576]);  mul_109 = None
        cat_default_36 = self._frozen_param507
        mm_default_36 = torch.ops.aten.mm.default(view_316, cat_default_36);  view_316 = cat_default_36 = None
        split_with_sizes_default_36 = torch.ops.aten.split_with_sizes.default(mm_default_36, [1536, 1536], 1);  mm_default_36 = None
        getitem_207 = split_with_sizes_default_36[0]
        getitem_208 = split_with_sizes_default_36[1];  split_with_sizes_default_36 = None
        view_317 = torch.ops.aten.reshape.default(getitem_208, [1, 48, 1536]);  getitem_208 = None
        neg_35 = torch.ops.aten.neg.default(view_317)
        exp_11 = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_85 = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11 = torch.ops.aten.div.Tensor(view_317, add_85);  view_317 = add_85 = None
        view_319 = torch.ops.aten.reshape.default(getitem_207, [1, 48, 1536]);  getitem_207 = None
        mul_110 = torch.ops.aten.mul.Tensor(div_11, view_319);  div_11 = view_319 = None
        permute_131 = self._frozen_param356
        view_320 = torch.ops.aten.reshape.default(mul_110, [48, 1536]);  mul_110 = None
        mm_83 = torch.ops.aten.mm.default(view_320, permute_131);  view_320 = permute_131 = None
        view_322 = torch.ops.aten.reshape.default(view_315, [48, 576]);  view_315 = None
        add_86 = torch.ops.aten.add.Tensor(view_322, mm_83);  view_322 = mm_83 = None
        view_324 = torch.ops.aten.reshape.default(add_86, [1, 48, 576]);  add_86 = None
        pow_25 = torch.ops.aten.pow.Tensor_Scalar(view_324, 2)
        mean_24 = torch.ops.aten.mean.dim(pow_25, [-1], True);  pow_25 = None
        add_87 = torch.ops.aten.add.Tensor(mean_24, 1e-05);  mean_24 = None
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        mul_111 = torch.ops.aten.mul.Tensor(view_324, rsqrt_24);  rsqrt_24 = None
        mul_112 = torch.ops.aten.mul.Tensor(arg109_1, mul_111);  arg109_1 = mul_111 = None
        view_325 = torch.ops.aten.reshape.default(mul_112, [48, 576]);  mul_112 = None
        cat_default_35 = self._frozen_param508
        mm_default_35 = torch.ops.aten.mm.default(view_325, cat_default_35);  view_325 = cat_default_35 = None
        split_with_sizes_default_35 = torch.ops.aten.split_with_sizes.default(mm_default_35, [192, 576, 192], 1);  mm_default_35 = None
        getitem_204 = split_with_sizes_default_35[0]
        getitem_205 = split_with_sizes_default_35[1]
        view_326 = torch.ops.aten.reshape.default(getitem_205, [1, 48, 576]);  getitem_205 = None
        view_327 = torch.ops.aten.reshape.default(view_326, [1, 48, -1, 64]);  view_326 = None
        permute_133 = torch.ops.aten.permute.default(view_327, [0, 2, 1, 3]);  view_327 = None
        getitem_206 = split_with_sizes_default_35[2];  split_with_sizes_default_35 = None
        view_329 = torch.ops.aten.reshape.default(getitem_206, [1, 48, 192]);  getitem_206 = None
        view_330 = torch.ops.aten.reshape.default(view_329, [1, 48, -1, 64]);  view_329 = None
        permute_135 = torch.ops.aten.permute.default(view_330, [0, 2, 1, 3]);  view_330 = None
        view_332 = torch.ops.aten.reshape.default(getitem_204, [1, 48, 192]);  getitem_204 = None
        view_333 = torch.ops.aten.reshape.default(view_332, [1, 48, -1, 64]);  view_332 = None
        permute_137 = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None
        mul_113 = torch.ops.aten.mul.Tensor(permute_133, unsqueeze_12)
        slice_52 = torch.ops.aten.slice.Tensor(permute_133, 3, 0, 32)
        slice_53 = torch.ops.aten.slice.Tensor(permute_133, 3, 32, 9223372036854775807);  permute_133 = None
        neg_36 = torch.ops.aten.neg.default(slice_53);  slice_53 = None
        cat_25 = torch.ops.aten.cat.default([neg_36, slice_52], -1);  neg_36 = slice_52 = None
        mul_114 = torch.ops.aten.mul.Tensor(cat_25, unsqueeze_13);  cat_25 = None
        add_88 = torch.ops.aten.add.Tensor(mul_113, mul_114);  mul_113 = mul_114 = None
        mul_115 = torch.ops.aten.mul.Tensor(permute_135, unsqueeze_12)
        slice_54 = torch.ops.aten.slice.Tensor(permute_135, 3, 0, 32)
        slice_55 = torch.ops.aten.slice.Tensor(permute_135, 3, 32, 9223372036854775807);  permute_135 = None
        neg_37 = torch.ops.aten.neg.default(slice_55);  slice_55 = None
        cat_26 = torch.ops.aten.cat.default([neg_37, slice_54], -1);  neg_37 = slice_54 = None
        mul_116 = torch.ops.aten.mul.Tensor(cat_26, unsqueeze_13);  cat_26 = None
        add_89 = torch.ops.aten.add.Tensor(mul_115, mul_116);  mul_115 = mul_116 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(add_89, 2);  add_89 = None
        expand_39 = torch.ops.aten.expand.default(unsqueeze_62, [1, 3, 3, 48, 64]);  unsqueeze_62 = None
        clone_26 = torch.ops.aten.clone.default(expand_39, memory_format = torch.contiguous_format);  expand_39 = None
        view_334 = torch.ops.aten.reshape.default(clone_26, [1, 9, 48, 64]);  clone_26 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(permute_137, 2);  permute_137 = None
        expand_40 = torch.ops.aten.expand.default(unsqueeze_63, [1, 3, 3, 48, 64]);  unsqueeze_63 = None
        clone_27 = torch.ops.aten.clone.default(expand_40, memory_format = torch.contiguous_format);  expand_40 = None
        view_335 = torch.ops.aten.reshape.default(clone_27, [1, 9, 48, 64]);  clone_27 = None
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_88, view_334, view_335, expand_5, False, scale = 0.125);  add_88 = view_334 = view_335 = None
        getitem_48 = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None
        permute_138 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_337 = torch.ops.aten.reshape.default(permute_138, [1, 48, -1]);  permute_138 = None
        permute_139 = self._frozen_param360
        view_338 = torch.ops.aten.reshape.default(view_337, [48, 576]);  view_337 = None
        mm_87 = torch.ops.aten.mm.default(view_338, permute_139);  view_338 = permute_139 = None
        view_340 = torch.ops.aten.reshape.default(view_324, [48, 576]);  view_324 = None
        add_90 = torch.ops.aten.add.Tensor(view_340, mm_87);  view_340 = mm_87 = None
        view_342 = torch.ops.aten.reshape.default(add_90, [1, 48, 576]);  add_90 = None
        pow_26 = torch.ops.aten.pow.Tensor_Scalar(view_342, 2)
        mean_25 = torch.ops.aten.mean.dim(pow_26, [-1], True);  pow_26 = None
        add_91 = torch.ops.aten.add.Tensor(mean_25, 1e-05);  mean_25 = None
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        mul_117 = torch.ops.aten.mul.Tensor(view_342, rsqrt_25);  rsqrt_25 = None
        mul_118 = torch.ops.aten.mul.Tensor(arg114_1, mul_117);  arg114_1 = mul_117 = None
        view_343 = torch.ops.aten.reshape.default(mul_118, [48, 576]);  mul_118 = None
        cat_default_34 = self._frozen_param509
        mm_default_34 = torch.ops.aten.mm.default(view_343, cat_default_34);  view_343 = cat_default_34 = None
        split_with_sizes_default_34 = torch.ops.aten.split_with_sizes.default(mm_default_34, [1536, 1536], 1);  mm_default_34 = None
        getitem_202 = split_with_sizes_default_34[0]
        getitem_203 = split_with_sizes_default_34[1];  split_with_sizes_default_34 = None
        view_344 = torch.ops.aten.reshape.default(getitem_203, [1, 48, 1536]);  getitem_203 = None
        neg_38 = torch.ops.aten.neg.default(view_344)
        exp_12 = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_92 = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12 = torch.ops.aten.div.Tensor(view_344, add_92);  view_344 = add_92 = None
        view_346 = torch.ops.aten.reshape.default(getitem_202, [1, 48, 1536]);  getitem_202 = None
        mul_119 = torch.ops.aten.mul.Tensor(div_12, view_346);  div_12 = view_346 = None
        permute_142 = self._frozen_param363
        view_347 = torch.ops.aten.reshape.default(mul_119, [48, 1536]);  mul_119 = None
        mm_90 = torch.ops.aten.mm.default(view_347, permute_142);  view_347 = permute_142 = None
        view_349 = torch.ops.aten.reshape.default(view_342, [48, 576]);  view_342 = None
        add_93 = torch.ops.aten.add.Tensor(view_349, mm_90);  view_349 = mm_90 = None
        view_351 = torch.ops.aten.reshape.default(add_93, [1, 48, 576]);  add_93 = None
        pow_27 = torch.ops.aten.pow.Tensor_Scalar(view_351, 2)
        mean_26 = torch.ops.aten.mean.dim(pow_27, [-1], True);  pow_27 = None
        add_94 = torch.ops.aten.add.Tensor(mean_26, 1e-05);  mean_26 = None
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_94);  add_94 = None
        mul_120 = torch.ops.aten.mul.Tensor(view_351, rsqrt_26);  rsqrt_26 = None
        mul_121 = torch.ops.aten.mul.Tensor(arg118_1, mul_120);  arg118_1 = mul_120 = None
        view_352 = torch.ops.aten.reshape.default(mul_121, [48, 576]);  mul_121 = None
        cat_default_33 = self._frozen_param510
        mm_default_33 = torch.ops.aten.mm.default(view_352, cat_default_33);  view_352 = cat_default_33 = None
        split_with_sizes_default_33 = torch.ops.aten.split_with_sizes.default(mm_default_33, [192, 576, 192], 1);  mm_default_33 = None
        getitem_199 = split_with_sizes_default_33[0]
        getitem_200 = split_with_sizes_default_33[1]
        view_353 = torch.ops.aten.reshape.default(getitem_200, [1, 48, 576]);  getitem_200 = None
        view_354 = torch.ops.aten.reshape.default(view_353, [1, 48, -1, 64]);  view_353 = None
        permute_144 = torch.ops.aten.permute.default(view_354, [0, 2, 1, 3]);  view_354 = None
        getitem_201 = split_with_sizes_default_33[2];  split_with_sizes_default_33 = None
        view_356 = torch.ops.aten.reshape.default(getitem_201, [1, 48, 192]);  getitem_201 = None
        view_357 = torch.ops.aten.reshape.default(view_356, [1, 48, -1, 64]);  view_356 = None
        permute_146 = torch.ops.aten.permute.default(view_357, [0, 2, 1, 3]);  view_357 = None
        view_359 = torch.ops.aten.reshape.default(getitem_199, [1, 48, 192]);  getitem_199 = None
        view_360 = torch.ops.aten.reshape.default(view_359, [1, 48, -1, 64]);  view_359 = None
        permute_148 = torch.ops.aten.permute.default(view_360, [0, 2, 1, 3]);  view_360 = None
        mul_122 = torch.ops.aten.mul.Tensor(permute_144, unsqueeze_12)
        slice_56 = torch.ops.aten.slice.Tensor(permute_144, 3, 0, 32)
        slice_57 = torch.ops.aten.slice.Tensor(permute_144, 3, 32, 9223372036854775807);  permute_144 = None
        neg_39 = torch.ops.aten.neg.default(slice_57);  slice_57 = None
        cat_27 = torch.ops.aten.cat.default([neg_39, slice_56], -1);  neg_39 = slice_56 = None
        mul_123 = torch.ops.aten.mul.Tensor(cat_27, unsqueeze_13);  cat_27 = None
        add_95 = torch.ops.aten.add.Tensor(mul_122, mul_123);  mul_122 = mul_123 = None
        mul_124 = torch.ops.aten.mul.Tensor(permute_146, unsqueeze_12)
        slice_58 = torch.ops.aten.slice.Tensor(permute_146, 3, 0, 32)
        slice_59 = torch.ops.aten.slice.Tensor(permute_146, 3, 32, 9223372036854775807);  permute_146 = None
        neg_40 = torch.ops.aten.neg.default(slice_59);  slice_59 = None
        cat_28 = torch.ops.aten.cat.default([neg_40, slice_58], -1);  neg_40 = slice_58 = None
        mul_125 = torch.ops.aten.mul.Tensor(cat_28, unsqueeze_13);  cat_28 = None
        add_96 = torch.ops.aten.add.Tensor(mul_124, mul_125);  mul_124 = mul_125 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(add_96, 2);  add_96 = None
        expand_42 = torch.ops.aten.expand.default(unsqueeze_66, [1, 3, 3, 48, 64]);  unsqueeze_66 = None
        clone_28 = torch.ops.aten.clone.default(expand_42, memory_format = torch.contiguous_format);  expand_42 = None
        view_361 = torch.ops.aten.reshape.default(clone_28, [1, 9, 48, 64]);  clone_28 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(permute_148, 2);  permute_148 = None
        expand_43 = torch.ops.aten.expand.default(unsqueeze_67, [1, 3, 3, 48, 64]);  unsqueeze_67 = None
        clone_29 = torch.ops.aten.clone.default(expand_43, memory_format = torch.contiguous_format);  expand_43 = None
        view_362 = torch.ops.aten.reshape.default(clone_29, [1, 9, 48, 64]);  clone_29 = None
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_95, view_361, view_362, expand_5, False, scale = 0.125);  add_95 = view_361 = view_362 = None
        getitem_52 = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None
        permute_149 = torch.ops.aten.permute.default(getitem_52, [0, 2, 1, 3]);  getitem_52 = None
        view_364 = torch.ops.aten.reshape.default(permute_149, [1, 48, -1]);  permute_149 = None
        permute_150 = self._frozen_param367
        view_365 = torch.ops.aten.reshape.default(view_364, [48, 576]);  view_364 = None
        mm_94 = torch.ops.aten.mm.default(view_365, permute_150);  view_365 = permute_150 = None
        view_367 = torch.ops.aten.reshape.default(view_351, [48, 576]);  view_351 = None
        add_97 = torch.ops.aten.add.Tensor(view_367, mm_94);  view_367 = mm_94 = None
        view_369 = torch.ops.aten.reshape.default(add_97, [1, 48, 576]);  add_97 = None
        pow_28 = torch.ops.aten.pow.Tensor_Scalar(view_369, 2)
        mean_27 = torch.ops.aten.mean.dim(pow_28, [-1], True);  pow_28 = None
        add_98 = torch.ops.aten.add.Tensor(mean_27, 1e-05);  mean_27 = None
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        mul_126 = torch.ops.aten.mul.Tensor(view_369, rsqrt_27);  rsqrt_27 = None
        mul_127 = torch.ops.aten.mul.Tensor(arg123_1, mul_126);  arg123_1 = mul_126 = None
        view_370 = torch.ops.aten.reshape.default(mul_127, [48, 576]);  mul_127 = None
        cat_default_32 = self._frozen_param511
        mm_default_32 = torch.ops.aten.mm.default(view_370, cat_default_32);  view_370 = cat_default_32 = None
        split_with_sizes_default_32 = torch.ops.aten.split_with_sizes.default(mm_default_32, [1536, 1536], 1);  mm_default_32 = None
        getitem_197 = split_with_sizes_default_32[0]
        getitem_198 = split_with_sizes_default_32[1];  split_with_sizes_default_32 = None
        view_371 = torch.ops.aten.reshape.default(getitem_198, [1, 48, 1536]);  getitem_198 = None
        neg_41 = torch.ops.aten.neg.default(view_371)
        exp_13 = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_99 = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13 = torch.ops.aten.div.Tensor(view_371, add_99);  view_371 = add_99 = None
        view_373 = torch.ops.aten.reshape.default(getitem_197, [1, 48, 1536]);  getitem_197 = None
        mul_128 = torch.ops.aten.mul.Tensor(div_13, view_373);  div_13 = view_373 = None
        permute_153 = self._frozen_param370
        view_374 = torch.ops.aten.reshape.default(mul_128, [48, 1536]);  mul_128 = None
        mm_97 = torch.ops.aten.mm.default(view_374, permute_153);  view_374 = permute_153 = None
        view_376 = torch.ops.aten.reshape.default(view_369, [48, 576]);  view_369 = None
        add_100 = torch.ops.aten.add.Tensor(view_376, mm_97);  view_376 = mm_97 = None
        view_378 = torch.ops.aten.reshape.default(add_100, [1, 48, 576]);  add_100 = None
        pow_29 = torch.ops.aten.pow.Tensor_Scalar(view_378, 2)
        mean_28 = torch.ops.aten.mean.dim(pow_29, [-1], True);  pow_29 = None
        add_101 = torch.ops.aten.add.Tensor(mean_28, 1e-05);  mean_28 = None
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        mul_129 = torch.ops.aten.mul.Tensor(view_378, rsqrt_28);  rsqrt_28 = None
        mul_130 = torch.ops.aten.mul.Tensor(arg127_1, mul_129);  arg127_1 = mul_129 = None
        view_379 = torch.ops.aten.reshape.default(mul_130, [48, 576]);  mul_130 = None
        cat_default_31 = self._frozen_param512
        mm_default_31 = torch.ops.aten.mm.default(view_379, cat_default_31);  view_379 = cat_default_31 = None
        split_with_sizes_default_31 = torch.ops.aten.split_with_sizes.default(mm_default_31, [192, 576, 192], 1);  mm_default_31 = None
        getitem_194 = split_with_sizes_default_31[0]
        getitem_195 = split_with_sizes_default_31[1]
        view_380 = torch.ops.aten.reshape.default(getitem_195, [1, 48, 576]);  getitem_195 = None
        view_381 = torch.ops.aten.reshape.default(view_380, [1, 48, -1, 64]);  view_380 = None
        permute_155 = torch.ops.aten.permute.default(view_381, [0, 2, 1, 3]);  view_381 = None
        getitem_196 = split_with_sizes_default_31[2];  split_with_sizes_default_31 = None
        view_383 = torch.ops.aten.reshape.default(getitem_196, [1, 48, 192]);  getitem_196 = None
        view_384 = torch.ops.aten.reshape.default(view_383, [1, 48, -1, 64]);  view_383 = None
        permute_157 = torch.ops.aten.permute.default(view_384, [0, 2, 1, 3]);  view_384 = None
        view_386 = torch.ops.aten.reshape.default(getitem_194, [1, 48, 192]);  getitem_194 = None
        view_387 = torch.ops.aten.reshape.default(view_386, [1, 48, -1, 64]);  view_386 = None
        permute_159 = torch.ops.aten.permute.default(view_387, [0, 2, 1, 3]);  view_387 = None
        mul_131 = torch.ops.aten.mul.Tensor(permute_155, unsqueeze_12)
        slice_60 = torch.ops.aten.slice.Tensor(permute_155, 3, 0, 32)
        slice_61 = torch.ops.aten.slice.Tensor(permute_155, 3, 32, 9223372036854775807);  permute_155 = None
        neg_42 = torch.ops.aten.neg.default(slice_61);  slice_61 = None
        cat_29 = torch.ops.aten.cat.default([neg_42, slice_60], -1);  neg_42 = slice_60 = None
        mul_132 = torch.ops.aten.mul.Tensor(cat_29, unsqueeze_13);  cat_29 = None
        add_102 = torch.ops.aten.add.Tensor(mul_131, mul_132);  mul_131 = mul_132 = None
        mul_133 = torch.ops.aten.mul.Tensor(permute_157, unsqueeze_12)
        slice_62 = torch.ops.aten.slice.Tensor(permute_157, 3, 0, 32)
        slice_63 = torch.ops.aten.slice.Tensor(permute_157, 3, 32, 9223372036854775807);  permute_157 = None
        neg_43 = torch.ops.aten.neg.default(slice_63);  slice_63 = None
        cat_30 = torch.ops.aten.cat.default([neg_43, slice_62], -1);  neg_43 = slice_62 = None
        mul_134 = torch.ops.aten.mul.Tensor(cat_30, unsqueeze_13);  cat_30 = None
        add_103 = torch.ops.aten.add.Tensor(mul_133, mul_134);  mul_133 = mul_134 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(add_103, 2);  add_103 = None
        expand_45 = torch.ops.aten.expand.default(unsqueeze_70, [1, 3, 3, 48, 64]);  unsqueeze_70 = None
        clone_30 = torch.ops.aten.clone.default(expand_45, memory_format = torch.contiguous_format);  expand_45 = None
        view_388 = torch.ops.aten.reshape.default(clone_30, [1, 9, 48, 64]);  clone_30 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(permute_159, 2);  permute_159 = None
        expand_46 = torch.ops.aten.expand.default(unsqueeze_71, [1, 3, 3, 48, 64]);  unsqueeze_71 = None
        clone_31 = torch.ops.aten.clone.default(expand_46, memory_format = torch.contiguous_format);  expand_46 = None
        view_389 = torch.ops.aten.reshape.default(clone_31, [1, 9, 48, 64]);  clone_31 = None
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_102, view_388, view_389, expand_5, False, scale = 0.125);  add_102 = view_388 = view_389 = None
        getitem_56 = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None
        permute_160 = torch.ops.aten.permute.default(getitem_56, [0, 2, 1, 3]);  getitem_56 = None
        view_391 = torch.ops.aten.reshape.default(permute_160, [1, 48, -1]);  permute_160 = None
        permute_161 = self._frozen_param374
        view_392 = torch.ops.aten.reshape.default(view_391, [48, 576]);  view_391 = None
        mm_101 = torch.ops.aten.mm.default(view_392, permute_161);  view_392 = permute_161 = None
        view_394 = torch.ops.aten.reshape.default(view_378, [48, 576]);  view_378 = None
        add_104 = torch.ops.aten.add.Tensor(view_394, mm_101);  view_394 = mm_101 = None
        view_396 = torch.ops.aten.reshape.default(add_104, [1, 48, 576]);  add_104 = None
        pow_30 = torch.ops.aten.pow.Tensor_Scalar(view_396, 2)
        mean_29 = torch.ops.aten.mean.dim(pow_30, [-1], True);  pow_30 = None
        add_105 = torch.ops.aten.add.Tensor(mean_29, 1e-05);  mean_29 = None
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        mul_135 = torch.ops.aten.mul.Tensor(view_396, rsqrt_29);  rsqrt_29 = None
        mul_136 = torch.ops.aten.mul.Tensor(arg132_1, mul_135);  arg132_1 = mul_135 = None
        view_397 = torch.ops.aten.reshape.default(mul_136, [48, 576]);  mul_136 = None
        cat_default_30 = self._frozen_param513
        mm_default_30 = torch.ops.aten.mm.default(view_397, cat_default_30);  view_397 = cat_default_30 = None
        split_with_sizes_default_30 = torch.ops.aten.split_with_sizes.default(mm_default_30, [1536, 1536], 1);  mm_default_30 = None
        getitem_192 = split_with_sizes_default_30[0]
        getitem_193 = split_with_sizes_default_30[1];  split_with_sizes_default_30 = None
        view_398 = torch.ops.aten.reshape.default(getitem_193, [1, 48, 1536]);  getitem_193 = None
        neg_44 = torch.ops.aten.neg.default(view_398)
        exp_14 = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_106 = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14 = torch.ops.aten.div.Tensor(view_398, add_106);  view_398 = add_106 = None
        view_400 = torch.ops.aten.reshape.default(getitem_192, [1, 48, 1536]);  getitem_192 = None
        mul_137 = torch.ops.aten.mul.Tensor(div_14, view_400);  div_14 = view_400 = None
        permute_164 = self._frozen_param377
        view_401 = torch.ops.aten.reshape.default(mul_137, [48, 1536]);  mul_137 = None
        mm_104 = torch.ops.aten.mm.default(view_401, permute_164);  view_401 = permute_164 = None
        view_403 = torch.ops.aten.reshape.default(view_396, [48, 576]);  view_396 = None
        add_107 = torch.ops.aten.add.Tensor(view_403, mm_104);  view_403 = mm_104 = None
        view_405 = torch.ops.aten.reshape.default(add_107, [1, 48, 576]);  add_107 = None
        pow_31 = torch.ops.aten.pow.Tensor_Scalar(view_405, 2)
        mean_30 = torch.ops.aten.mean.dim(pow_31, [-1], True);  pow_31 = None
        add_108 = torch.ops.aten.add.Tensor(mean_30, 1e-05);  mean_30 = None
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        mul_138 = torch.ops.aten.mul.Tensor(view_405, rsqrt_30);  rsqrt_30 = None
        mul_139 = torch.ops.aten.mul.Tensor(arg136_1, mul_138);  arg136_1 = mul_138 = None
        view_406 = torch.ops.aten.reshape.default(mul_139, [48, 576]);  mul_139 = None
        cat_default_29 = self._frozen_param514
        mm_default_29 = torch.ops.aten.mm.default(view_406, cat_default_29);  view_406 = cat_default_29 = None
        split_with_sizes_default_29 = torch.ops.aten.split_with_sizes.default(mm_default_29, [192, 576, 192], 1);  mm_default_29 = None
        getitem_189 = split_with_sizes_default_29[0]
        getitem_190 = split_with_sizes_default_29[1]
        view_407 = torch.ops.aten.reshape.default(getitem_190, [1, 48, 576]);  getitem_190 = None
        view_408 = torch.ops.aten.reshape.default(view_407, [1, 48, -1, 64]);  view_407 = None
        permute_166 = torch.ops.aten.permute.default(view_408, [0, 2, 1, 3]);  view_408 = None
        getitem_191 = split_with_sizes_default_29[2];  split_with_sizes_default_29 = None
        view_410 = torch.ops.aten.reshape.default(getitem_191, [1, 48, 192]);  getitem_191 = None
        view_411 = torch.ops.aten.reshape.default(view_410, [1, 48, -1, 64]);  view_410 = None
        permute_168 = torch.ops.aten.permute.default(view_411, [0, 2, 1, 3]);  view_411 = None
        view_413 = torch.ops.aten.reshape.default(getitem_189, [1, 48, 192]);  getitem_189 = None
        view_414 = torch.ops.aten.reshape.default(view_413, [1, 48, -1, 64]);  view_413 = None
        permute_170 = torch.ops.aten.permute.default(view_414, [0, 2, 1, 3]);  view_414 = None
        mul_140 = torch.ops.aten.mul.Tensor(permute_166, unsqueeze_12)
        slice_64 = torch.ops.aten.slice.Tensor(permute_166, 3, 0, 32)
        slice_65 = torch.ops.aten.slice.Tensor(permute_166, 3, 32, 9223372036854775807);  permute_166 = None
        neg_45 = torch.ops.aten.neg.default(slice_65);  slice_65 = None
        cat_31 = torch.ops.aten.cat.default([neg_45, slice_64], -1);  neg_45 = slice_64 = None
        mul_141 = torch.ops.aten.mul.Tensor(cat_31, unsqueeze_13);  cat_31 = None
        add_109 = torch.ops.aten.add.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None
        mul_142 = torch.ops.aten.mul.Tensor(permute_168, unsqueeze_12)
        slice_66 = torch.ops.aten.slice.Tensor(permute_168, 3, 0, 32)
        slice_67 = torch.ops.aten.slice.Tensor(permute_168, 3, 32, 9223372036854775807);  permute_168 = None
        neg_46 = torch.ops.aten.neg.default(slice_67);  slice_67 = None
        cat_32 = torch.ops.aten.cat.default([neg_46, slice_66], -1);  neg_46 = slice_66 = None
        mul_143 = torch.ops.aten.mul.Tensor(cat_32, unsqueeze_13);  cat_32 = None
        add_110 = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(add_110, 2);  add_110 = None
        expand_48 = torch.ops.aten.expand.default(unsqueeze_74, [1, 3, 3, 48, 64]);  unsqueeze_74 = None
        clone_32 = torch.ops.aten.clone.default(expand_48, memory_format = torch.contiguous_format);  expand_48 = None
        view_415 = torch.ops.aten.reshape.default(clone_32, [1, 9, 48, 64]);  clone_32 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(permute_170, 2);  permute_170 = None
        expand_49 = torch.ops.aten.expand.default(unsqueeze_75, [1, 3, 3, 48, 64]);  unsqueeze_75 = None
        clone_33 = torch.ops.aten.clone.default(expand_49, memory_format = torch.contiguous_format);  expand_49 = None
        view_416 = torch.ops.aten.reshape.default(clone_33, [1, 9, 48, 64]);  clone_33 = None
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_109, view_415, view_416, expand_5, False, scale = 0.125);  add_109 = view_415 = view_416 = None
        getitem_60 = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None
        permute_171 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_418 = torch.ops.aten.reshape.default(permute_171, [1, 48, -1]);  permute_171 = None
        permute_172 = self._frozen_param381
        view_419 = torch.ops.aten.reshape.default(view_418, [48, 576]);  view_418 = None
        mm_108 = torch.ops.aten.mm.default(view_419, permute_172);  view_419 = permute_172 = None
        view_421 = torch.ops.aten.reshape.default(view_405, [48, 576]);  view_405 = None
        add_111 = torch.ops.aten.add.Tensor(view_421, mm_108);  view_421 = mm_108 = None
        view_423 = torch.ops.aten.reshape.default(add_111, [1, 48, 576]);  add_111 = None
        pow_32 = torch.ops.aten.pow.Tensor_Scalar(view_423, 2)
        mean_31 = torch.ops.aten.mean.dim(pow_32, [-1], True);  pow_32 = None
        add_112 = torch.ops.aten.add.Tensor(mean_31, 1e-05);  mean_31 = None
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        mul_144 = torch.ops.aten.mul.Tensor(view_423, rsqrt_31);  rsqrt_31 = None
        mul_145 = torch.ops.aten.mul.Tensor(arg141_1, mul_144);  arg141_1 = mul_144 = None
        view_424 = torch.ops.aten.reshape.default(mul_145, [48, 576]);  mul_145 = None
        cat_default_28 = self._frozen_param515
        mm_default_28 = torch.ops.aten.mm.default(view_424, cat_default_28);  view_424 = cat_default_28 = None
        split_with_sizes_default_28 = torch.ops.aten.split_with_sizes.default(mm_default_28, [1536, 1536], 1);  mm_default_28 = None
        getitem_187 = split_with_sizes_default_28[0]
        getitem_188 = split_with_sizes_default_28[1];  split_with_sizes_default_28 = None
        view_425 = torch.ops.aten.reshape.default(getitem_188, [1, 48, 1536]);  getitem_188 = None
        neg_47 = torch.ops.aten.neg.default(view_425)
        exp_15 = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_113 = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15 = torch.ops.aten.div.Tensor(view_425, add_113);  view_425 = add_113 = None
        view_427 = torch.ops.aten.reshape.default(getitem_187, [1, 48, 1536]);  getitem_187 = None
        mul_146 = torch.ops.aten.mul.Tensor(div_15, view_427);  div_15 = view_427 = None
        permute_175 = self._frozen_param384
        view_428 = torch.ops.aten.reshape.default(mul_146, [48, 1536]);  mul_146 = None
        mm_111 = torch.ops.aten.mm.default(view_428, permute_175);  view_428 = permute_175 = None
        view_430 = torch.ops.aten.reshape.default(view_423, [48, 576]);  view_423 = None
        add_114 = torch.ops.aten.add.Tensor(view_430, mm_111);  view_430 = mm_111 = None
        view_432 = torch.ops.aten.reshape.default(add_114, [1, 48, 576]);  add_114 = None
        pow_33 = torch.ops.aten.pow.Tensor_Scalar(view_432, 2)
        mean_32 = torch.ops.aten.mean.dim(pow_33, [-1], True);  pow_33 = None
        add_115 = torch.ops.aten.add.Tensor(mean_32, 1e-05);  mean_32 = None
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        mul_147 = torch.ops.aten.mul.Tensor(view_432, rsqrt_32);  rsqrt_32 = None
        mul_148 = torch.ops.aten.mul.Tensor(arg145_1, mul_147);  arg145_1 = mul_147 = None
        view_433 = torch.ops.aten.reshape.default(mul_148, [48, 576]);  mul_148 = None
        cat_default_27 = self._frozen_param516
        mm_default_27 = torch.ops.aten.mm.default(view_433, cat_default_27);  view_433 = cat_default_27 = None
        split_with_sizes_default_27 = torch.ops.aten.split_with_sizes.default(mm_default_27, [192, 576, 192], 1);  mm_default_27 = None
        getitem_184 = split_with_sizes_default_27[0]
        getitem_185 = split_with_sizes_default_27[1]
        view_434 = torch.ops.aten.reshape.default(getitem_185, [1, 48, 576]);  getitem_185 = None
        view_435 = torch.ops.aten.reshape.default(view_434, [1, 48, -1, 64]);  view_434 = None
        permute_177 = torch.ops.aten.permute.default(view_435, [0, 2, 1, 3]);  view_435 = None
        getitem_186 = split_with_sizes_default_27[2];  split_with_sizes_default_27 = None
        view_437 = torch.ops.aten.reshape.default(getitem_186, [1, 48, 192]);  getitem_186 = None
        view_438 = torch.ops.aten.reshape.default(view_437, [1, 48, -1, 64]);  view_437 = None
        permute_179 = torch.ops.aten.permute.default(view_438, [0, 2, 1, 3]);  view_438 = None
        view_440 = torch.ops.aten.reshape.default(getitem_184, [1, 48, 192]);  getitem_184 = None
        view_441 = torch.ops.aten.reshape.default(view_440, [1, 48, -1, 64]);  view_440 = None
        permute_181 = torch.ops.aten.permute.default(view_441, [0, 2, 1, 3]);  view_441 = None
        mul_149 = torch.ops.aten.mul.Tensor(permute_177, unsqueeze_12)
        slice_68 = torch.ops.aten.slice.Tensor(permute_177, 3, 0, 32)
        slice_69 = torch.ops.aten.slice.Tensor(permute_177, 3, 32, 9223372036854775807);  permute_177 = None
        neg_48 = torch.ops.aten.neg.default(slice_69);  slice_69 = None
        cat_33 = torch.ops.aten.cat.default([neg_48, slice_68], -1);  neg_48 = slice_68 = None
        mul_150 = torch.ops.aten.mul.Tensor(cat_33, unsqueeze_13);  cat_33 = None
        add_116 = torch.ops.aten.add.Tensor(mul_149, mul_150);  mul_149 = mul_150 = None
        mul_151 = torch.ops.aten.mul.Tensor(permute_179, unsqueeze_12)
        slice_70 = torch.ops.aten.slice.Tensor(permute_179, 3, 0, 32)
        slice_71 = torch.ops.aten.slice.Tensor(permute_179, 3, 32, 9223372036854775807);  permute_179 = None
        neg_49 = torch.ops.aten.neg.default(slice_71);  slice_71 = None
        cat_34 = torch.ops.aten.cat.default([neg_49, slice_70], -1);  neg_49 = slice_70 = None
        mul_152 = torch.ops.aten.mul.Tensor(cat_34, unsqueeze_13);  cat_34 = None
        add_117 = torch.ops.aten.add.Tensor(mul_151, mul_152);  mul_151 = mul_152 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(add_117, 2);  add_117 = None
        expand_51 = torch.ops.aten.expand.default(unsqueeze_78, [1, 3, 3, 48, 64]);  unsqueeze_78 = None
        clone_34 = torch.ops.aten.clone.default(expand_51, memory_format = torch.contiguous_format);  expand_51 = None
        view_442 = torch.ops.aten.reshape.default(clone_34, [1, 9, 48, 64]);  clone_34 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(permute_181, 2);  permute_181 = None
        expand_52 = torch.ops.aten.expand.default(unsqueeze_79, [1, 3, 3, 48, 64]);  unsqueeze_79 = None
        clone_35 = torch.ops.aten.clone.default(expand_52, memory_format = torch.contiguous_format);  expand_52 = None
        view_443 = torch.ops.aten.reshape.default(clone_35, [1, 9, 48, 64]);  clone_35 = None
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_116, view_442, view_443, expand_5, False, scale = 0.125);  add_116 = view_442 = view_443 = None
        getitem_64 = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None
        permute_182 = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None
        view_445 = torch.ops.aten.reshape.default(permute_182, [1, 48, -1]);  permute_182 = None
        permute_183 = self._frozen_param388
        view_446 = torch.ops.aten.reshape.default(view_445, [48, 576]);  view_445 = None
        mm_115 = torch.ops.aten.mm.default(view_446, permute_183);  view_446 = permute_183 = None
        view_448 = torch.ops.aten.reshape.default(view_432, [48, 576]);  view_432 = None
        add_118 = torch.ops.aten.add.Tensor(view_448, mm_115);  view_448 = mm_115 = None
        view_450 = torch.ops.aten.reshape.default(add_118, [1, 48, 576]);  add_118 = None
        pow_34 = torch.ops.aten.pow.Tensor_Scalar(view_450, 2)
        mean_33 = torch.ops.aten.mean.dim(pow_34, [-1], True);  pow_34 = None
        add_119 = torch.ops.aten.add.Tensor(mean_33, 1e-05);  mean_33 = None
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        mul_153 = torch.ops.aten.mul.Tensor(view_450, rsqrt_33);  rsqrt_33 = None
        mul_154 = torch.ops.aten.mul.Tensor(arg150_1, mul_153);  arg150_1 = mul_153 = None
        view_451 = torch.ops.aten.reshape.default(mul_154, [48, 576]);  mul_154 = None
        cat_default_26 = self._frozen_param517
        mm_default_26 = torch.ops.aten.mm.default(view_451, cat_default_26);  view_451 = cat_default_26 = None
        split_with_sizes_default_26 = torch.ops.aten.split_with_sizes.default(mm_default_26, [1536, 1536], 1);  mm_default_26 = None
        getitem_182 = split_with_sizes_default_26[0]
        getitem_183 = split_with_sizes_default_26[1];  split_with_sizes_default_26 = None
        view_452 = torch.ops.aten.reshape.default(getitem_183, [1, 48, 1536]);  getitem_183 = None
        neg_50 = torch.ops.aten.neg.default(view_452)
        exp_16 = torch.ops.aten.exp.default(neg_50);  neg_50 = None
        add_120 = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16 = torch.ops.aten.div.Tensor(view_452, add_120);  view_452 = add_120 = None
        view_454 = torch.ops.aten.reshape.default(getitem_182, [1, 48, 1536]);  getitem_182 = None
        mul_155 = torch.ops.aten.mul.Tensor(div_16, view_454);  div_16 = view_454 = None
        permute_186 = self._frozen_param391
        view_455 = torch.ops.aten.reshape.default(mul_155, [48, 1536]);  mul_155 = None
        mm_118 = torch.ops.aten.mm.default(view_455, permute_186);  view_455 = permute_186 = None
        view_457 = torch.ops.aten.reshape.default(view_450, [48, 576]);  view_450 = None
        add_121 = torch.ops.aten.add.Tensor(view_457, mm_118);  view_457 = mm_118 = None
        view_459 = torch.ops.aten.reshape.default(add_121, [1, 48, 576]);  add_121 = None
        pow_35 = torch.ops.aten.pow.Tensor_Scalar(view_459, 2)
        mean_34 = torch.ops.aten.mean.dim(pow_35, [-1], True);  pow_35 = None
        add_122 = torch.ops.aten.add.Tensor(mean_34, 1e-05);  mean_34 = None
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        mul_156 = torch.ops.aten.mul.Tensor(view_459, rsqrt_34);  rsqrt_34 = None
        mul_157 = torch.ops.aten.mul.Tensor(arg154_1, mul_156);  arg154_1 = mul_156 = None
        view_460 = torch.ops.aten.reshape.default(mul_157, [48, 576]);  mul_157 = None
        cat_default_25 = self._frozen_param518
        mm_default_25 = torch.ops.aten.mm.default(view_460, cat_default_25);  view_460 = cat_default_25 = None
        split_with_sizes_default_25 = torch.ops.aten.split_with_sizes.default(mm_default_25, [192, 576, 192], 1);  mm_default_25 = None
        getitem_179 = split_with_sizes_default_25[0]
        getitem_180 = split_with_sizes_default_25[1]
        view_461 = torch.ops.aten.reshape.default(getitem_180, [1, 48, 576]);  getitem_180 = None
        view_462 = torch.ops.aten.reshape.default(view_461, [1, 48, -1, 64]);  view_461 = None
        permute_188 = torch.ops.aten.permute.default(view_462, [0, 2, 1, 3]);  view_462 = None
        getitem_181 = split_with_sizes_default_25[2];  split_with_sizes_default_25 = None
        view_464 = torch.ops.aten.reshape.default(getitem_181, [1, 48, 192]);  getitem_181 = None
        view_465 = torch.ops.aten.reshape.default(view_464, [1, 48, -1, 64]);  view_464 = None
        permute_190 = torch.ops.aten.permute.default(view_465, [0, 2, 1, 3]);  view_465 = None
        view_467 = torch.ops.aten.reshape.default(getitem_179, [1, 48, 192]);  getitem_179 = None
        view_468 = torch.ops.aten.reshape.default(view_467, [1, 48, -1, 64]);  view_467 = None
        permute_192 = torch.ops.aten.permute.default(view_468, [0, 2, 1, 3]);  view_468 = None
        mul_158 = torch.ops.aten.mul.Tensor(permute_188, unsqueeze_12)
        slice_72 = torch.ops.aten.slice.Tensor(permute_188, 3, 0, 32)
        slice_73 = torch.ops.aten.slice.Tensor(permute_188, 3, 32, 9223372036854775807);  permute_188 = None
        neg_51 = torch.ops.aten.neg.default(slice_73);  slice_73 = None
        cat_35 = torch.ops.aten.cat.default([neg_51, slice_72], -1);  neg_51 = slice_72 = None
        mul_159 = torch.ops.aten.mul.Tensor(cat_35, unsqueeze_13);  cat_35 = None
        add_123 = torch.ops.aten.add.Tensor(mul_158, mul_159);  mul_158 = mul_159 = None
        mul_160 = torch.ops.aten.mul.Tensor(permute_190, unsqueeze_12)
        slice_74 = torch.ops.aten.slice.Tensor(permute_190, 3, 0, 32)
        slice_75 = torch.ops.aten.slice.Tensor(permute_190, 3, 32, 9223372036854775807);  permute_190 = None
        neg_52 = torch.ops.aten.neg.default(slice_75);  slice_75 = None
        cat_36 = torch.ops.aten.cat.default([neg_52, slice_74], -1);  neg_52 = slice_74 = None
        mul_161 = torch.ops.aten.mul.Tensor(cat_36, unsqueeze_13);  cat_36 = None
        add_124 = torch.ops.aten.add.Tensor(mul_160, mul_161);  mul_160 = mul_161 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(add_124, 2);  add_124 = None
        expand_54 = torch.ops.aten.expand.default(unsqueeze_82, [1, 3, 3, 48, 64]);  unsqueeze_82 = None
        clone_36 = torch.ops.aten.clone.default(expand_54, memory_format = torch.contiguous_format);  expand_54 = None
        view_469 = torch.ops.aten.reshape.default(clone_36, [1, 9, 48, 64]);  clone_36 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(permute_192, 2);  permute_192 = None
        expand_55 = torch.ops.aten.expand.default(unsqueeze_83, [1, 3, 3, 48, 64]);  unsqueeze_83 = None
        clone_37 = torch.ops.aten.clone.default(expand_55, memory_format = torch.contiguous_format);  expand_55 = None
        view_470 = torch.ops.aten.reshape.default(clone_37, [1, 9, 48, 64]);  clone_37 = None
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_123, view_469, view_470, expand_5, False, scale = 0.125);  add_123 = view_469 = view_470 = None
        getitem_68 = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None
        permute_193 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        view_472 = torch.ops.aten.reshape.default(permute_193, [1, 48, -1]);  permute_193 = None
        permute_194 = self._frozen_param395
        view_473 = torch.ops.aten.reshape.default(view_472, [48, 576]);  view_472 = None
        mm_122 = torch.ops.aten.mm.default(view_473, permute_194);  view_473 = permute_194 = None
        view_475 = torch.ops.aten.reshape.default(view_459, [48, 576]);  view_459 = None
        add_125 = torch.ops.aten.add.Tensor(view_475, mm_122);  view_475 = mm_122 = None
        view_477 = torch.ops.aten.reshape.default(add_125, [1, 48, 576]);  add_125 = None
        pow_36 = torch.ops.aten.pow.Tensor_Scalar(view_477, 2)
        mean_35 = torch.ops.aten.mean.dim(pow_36, [-1], True);  pow_36 = None
        add_126 = torch.ops.aten.add.Tensor(mean_35, 1e-05);  mean_35 = None
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        mul_162 = torch.ops.aten.mul.Tensor(view_477, rsqrt_35);  rsqrt_35 = None
        mul_163 = torch.ops.aten.mul.Tensor(arg159_1, mul_162);  arg159_1 = mul_162 = None
        view_478 = torch.ops.aten.reshape.default(mul_163, [48, 576]);  mul_163 = None
        cat_default_24 = self._frozen_param519
        mm_default_24 = torch.ops.aten.mm.default(view_478, cat_default_24);  view_478 = cat_default_24 = None
        split_with_sizes_default_24 = torch.ops.aten.split_with_sizes.default(mm_default_24, [1536, 1536], 1);  mm_default_24 = None
        getitem_177 = split_with_sizes_default_24[0]
        getitem_178 = split_with_sizes_default_24[1];  split_with_sizes_default_24 = None
        view_479 = torch.ops.aten.reshape.default(getitem_178, [1, 48, 1536]);  getitem_178 = None
        neg_53 = torch.ops.aten.neg.default(view_479)
        exp_17 = torch.ops.aten.exp.default(neg_53);  neg_53 = None
        add_127 = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17 = torch.ops.aten.div.Tensor(view_479, add_127);  view_479 = add_127 = None
        view_481 = torch.ops.aten.reshape.default(getitem_177, [1, 48, 1536]);  getitem_177 = None
        mul_164 = torch.ops.aten.mul.Tensor(div_17, view_481);  div_17 = view_481 = None
        permute_197 = self._frozen_param398
        view_482 = torch.ops.aten.reshape.default(mul_164, [48, 1536]);  mul_164 = None
        mm_125 = torch.ops.aten.mm.default(view_482, permute_197);  view_482 = permute_197 = None
        view_484 = torch.ops.aten.reshape.default(view_477, [48, 576]);  view_477 = None
        add_128 = torch.ops.aten.add.Tensor(view_484, mm_125);  view_484 = mm_125 = None
        view_486 = torch.ops.aten.reshape.default(add_128, [1, 48, 576]);  add_128 = None
        pow_37 = torch.ops.aten.pow.Tensor_Scalar(view_486, 2)
        mean_36 = torch.ops.aten.mean.dim(pow_37, [-1], True);  pow_37 = None
        add_129 = torch.ops.aten.add.Tensor(mean_36, 1e-05);  mean_36 = None
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        mul_165 = torch.ops.aten.mul.Tensor(view_486, rsqrt_36);  rsqrt_36 = None
        mul_166 = torch.ops.aten.mul.Tensor(arg163_1, mul_165);  arg163_1 = mul_165 = None
        view_487 = torch.ops.aten.reshape.default(mul_166, [48, 576]);  mul_166 = None
        cat_default_23 = self._frozen_param520
        mm_default_23 = torch.ops.aten.mm.default(view_487, cat_default_23);  view_487 = cat_default_23 = None
        split_with_sizes_default_23 = torch.ops.aten.split_with_sizes.default(mm_default_23, [192, 576, 192], 1);  mm_default_23 = None
        getitem_174 = split_with_sizes_default_23[0]
        getitem_175 = split_with_sizes_default_23[1]
        view_488 = torch.ops.aten.reshape.default(getitem_175, [1, 48, 576]);  getitem_175 = None
        view_489 = torch.ops.aten.reshape.default(view_488, [1, 48, -1, 64]);  view_488 = None
        permute_199 = torch.ops.aten.permute.default(view_489, [0, 2, 1, 3]);  view_489 = None
        getitem_176 = split_with_sizes_default_23[2];  split_with_sizes_default_23 = None
        view_491 = torch.ops.aten.reshape.default(getitem_176, [1, 48, 192]);  getitem_176 = None
        view_492 = torch.ops.aten.reshape.default(view_491, [1, 48, -1, 64]);  view_491 = None
        permute_201 = torch.ops.aten.permute.default(view_492, [0, 2, 1, 3]);  view_492 = None
        view_494 = torch.ops.aten.reshape.default(getitem_174, [1, 48, 192]);  getitem_174 = None
        view_495 = torch.ops.aten.reshape.default(view_494, [1, 48, -1, 64]);  view_494 = None
        permute_203 = torch.ops.aten.permute.default(view_495, [0, 2, 1, 3]);  view_495 = None
        mul_167 = torch.ops.aten.mul.Tensor(permute_199, unsqueeze_12)
        slice_76 = torch.ops.aten.slice.Tensor(permute_199, 3, 0, 32)
        slice_77 = torch.ops.aten.slice.Tensor(permute_199, 3, 32, 9223372036854775807);  permute_199 = None
        neg_54 = torch.ops.aten.neg.default(slice_77);  slice_77 = None
        cat_37 = torch.ops.aten.cat.default([neg_54, slice_76], -1);  neg_54 = slice_76 = None
        mul_168 = torch.ops.aten.mul.Tensor(cat_37, unsqueeze_13);  cat_37 = None
        add_130 = torch.ops.aten.add.Tensor(mul_167, mul_168);  mul_167 = mul_168 = None
        mul_169 = torch.ops.aten.mul.Tensor(permute_201, unsqueeze_12)
        slice_78 = torch.ops.aten.slice.Tensor(permute_201, 3, 0, 32)
        slice_79 = torch.ops.aten.slice.Tensor(permute_201, 3, 32, 9223372036854775807);  permute_201 = None
        neg_55 = torch.ops.aten.neg.default(slice_79);  slice_79 = None
        cat_38 = torch.ops.aten.cat.default([neg_55, slice_78], -1);  neg_55 = slice_78 = None
        mul_170 = torch.ops.aten.mul.Tensor(cat_38, unsqueeze_13);  cat_38 = None
        add_131 = torch.ops.aten.add.Tensor(mul_169, mul_170);  mul_169 = mul_170 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(add_131, 2);  add_131 = None
        expand_57 = torch.ops.aten.expand.default(unsqueeze_86, [1, 3, 3, 48, 64]);  unsqueeze_86 = None
        clone_38 = torch.ops.aten.clone.default(expand_57, memory_format = torch.contiguous_format);  expand_57 = None
        view_496 = torch.ops.aten.reshape.default(clone_38, [1, 9, 48, 64]);  clone_38 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(permute_203, 2);  permute_203 = None
        expand_58 = torch.ops.aten.expand.default(unsqueeze_87, [1, 3, 3, 48, 64]);  unsqueeze_87 = None
        clone_39 = torch.ops.aten.clone.default(expand_58, memory_format = torch.contiguous_format);  expand_58 = None
        view_497 = torch.ops.aten.reshape.default(clone_39, [1, 9, 48, 64]);  clone_39 = None
        _scaled_dot_product_efficient_attention_18 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_130, view_496, view_497, expand_5, False, scale = 0.125);  add_130 = view_496 = view_497 = None
        getitem_72 = _scaled_dot_product_efficient_attention_18[0];  _scaled_dot_product_efficient_attention_18 = None
        permute_204 = torch.ops.aten.permute.default(getitem_72, [0, 2, 1, 3]);  getitem_72 = None
        view_499 = torch.ops.aten.reshape.default(permute_204, [1, 48, -1]);  permute_204 = None
        permute_205 = self._frozen_param402
        view_500 = torch.ops.aten.reshape.default(view_499, [48, 576]);  view_499 = None
        mm_129 = torch.ops.aten.mm.default(view_500, permute_205);  view_500 = permute_205 = None
        view_502 = torch.ops.aten.reshape.default(view_486, [48, 576]);  view_486 = None
        add_132 = torch.ops.aten.add.Tensor(view_502, mm_129);  view_502 = mm_129 = None
        view_504 = torch.ops.aten.reshape.default(add_132, [1, 48, 576]);  add_132 = None
        pow_38 = torch.ops.aten.pow.Tensor_Scalar(view_504, 2)
        mean_37 = torch.ops.aten.mean.dim(pow_38, [-1], True);  pow_38 = None
        add_133 = torch.ops.aten.add.Tensor(mean_37, 1e-05);  mean_37 = None
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        mul_171 = torch.ops.aten.mul.Tensor(view_504, rsqrt_37);  rsqrt_37 = None
        mul_172 = torch.ops.aten.mul.Tensor(arg168_1, mul_171);  arg168_1 = mul_171 = None
        view_505 = torch.ops.aten.reshape.default(mul_172, [48, 576]);  mul_172 = None
        cat_default_22 = self._frozen_param521
        mm_default_22 = torch.ops.aten.mm.default(view_505, cat_default_22);  view_505 = cat_default_22 = None
        split_with_sizes_default_22 = torch.ops.aten.split_with_sizes.default(mm_default_22, [1536, 1536], 1);  mm_default_22 = None
        getitem_172 = split_with_sizes_default_22[0]
        getitem_173 = split_with_sizes_default_22[1];  split_with_sizes_default_22 = None
        view_506 = torch.ops.aten.reshape.default(getitem_173, [1, 48, 1536]);  getitem_173 = None
        neg_56 = torch.ops.aten.neg.default(view_506)
        exp_18 = torch.ops.aten.exp.default(neg_56);  neg_56 = None
        add_134 = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18 = torch.ops.aten.div.Tensor(view_506, add_134);  view_506 = add_134 = None
        view_508 = torch.ops.aten.reshape.default(getitem_172, [1, 48, 1536]);  getitem_172 = None
        mul_173 = torch.ops.aten.mul.Tensor(div_18, view_508);  div_18 = view_508 = None
        permute_208 = self._frozen_param405
        view_509 = torch.ops.aten.reshape.default(mul_173, [48, 1536]);  mul_173 = None
        mm_132 = torch.ops.aten.mm.default(view_509, permute_208);  view_509 = permute_208 = None
        view_511 = torch.ops.aten.reshape.default(view_504, [48, 576]);  view_504 = None
        add_135 = torch.ops.aten.add.Tensor(view_511, mm_132);  view_511 = mm_132 = None
        view_513 = torch.ops.aten.reshape.default(add_135, [1, 48, 576]);  add_135 = None
        pow_39 = torch.ops.aten.pow.Tensor_Scalar(view_513, 2)
        mean_38 = torch.ops.aten.mean.dim(pow_39, [-1], True);  pow_39 = None
        add_136 = torch.ops.aten.add.Tensor(mean_38, 1e-05);  mean_38 = None
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        mul_174 = torch.ops.aten.mul.Tensor(view_513, rsqrt_38);  rsqrt_38 = None
        mul_175 = torch.ops.aten.mul.Tensor(arg172_1, mul_174);  arg172_1 = mul_174 = None
        view_514 = torch.ops.aten.reshape.default(mul_175, [48, 576]);  mul_175 = None
        cat_default_21 = self._frozen_param522
        mm_default_21 = torch.ops.aten.mm.default(view_514, cat_default_21);  view_514 = cat_default_21 = None
        split_with_sizes_default_21 = torch.ops.aten.split_with_sizes.default(mm_default_21, [192, 576, 192], 1);  mm_default_21 = None
        getitem_169 = split_with_sizes_default_21[0]
        getitem_170 = split_with_sizes_default_21[1]
        view_515 = torch.ops.aten.reshape.default(getitem_170, [1, 48, 576]);  getitem_170 = None
        view_516 = torch.ops.aten.reshape.default(view_515, [1, 48, -1, 64]);  view_515 = None
        permute_210 = torch.ops.aten.permute.default(view_516, [0, 2, 1, 3]);  view_516 = None
        getitem_171 = split_with_sizes_default_21[2];  split_with_sizes_default_21 = None
        view_518 = torch.ops.aten.reshape.default(getitem_171, [1, 48, 192]);  getitem_171 = None
        view_519 = torch.ops.aten.reshape.default(view_518, [1, 48, -1, 64]);  view_518 = None
        permute_212 = torch.ops.aten.permute.default(view_519, [0, 2, 1, 3]);  view_519 = None
        view_521 = torch.ops.aten.reshape.default(getitem_169, [1, 48, 192]);  getitem_169 = None
        view_522 = torch.ops.aten.reshape.default(view_521, [1, 48, -1, 64]);  view_521 = None
        permute_214 = torch.ops.aten.permute.default(view_522, [0, 2, 1, 3]);  view_522 = None
        mul_176 = torch.ops.aten.mul.Tensor(permute_210, unsqueeze_12)
        slice_80 = torch.ops.aten.slice.Tensor(permute_210, 3, 0, 32)
        slice_81 = torch.ops.aten.slice.Tensor(permute_210, 3, 32, 9223372036854775807);  permute_210 = None
        neg_57 = torch.ops.aten.neg.default(slice_81);  slice_81 = None
        cat_39 = torch.ops.aten.cat.default([neg_57, slice_80], -1);  neg_57 = slice_80 = None
        mul_177 = torch.ops.aten.mul.Tensor(cat_39, unsqueeze_13);  cat_39 = None
        add_137 = torch.ops.aten.add.Tensor(mul_176, mul_177);  mul_176 = mul_177 = None
        mul_178 = torch.ops.aten.mul.Tensor(permute_212, unsqueeze_12)
        slice_82 = torch.ops.aten.slice.Tensor(permute_212, 3, 0, 32)
        slice_83 = torch.ops.aten.slice.Tensor(permute_212, 3, 32, 9223372036854775807);  permute_212 = None
        neg_58 = torch.ops.aten.neg.default(slice_83);  slice_83 = None
        cat_40 = torch.ops.aten.cat.default([neg_58, slice_82], -1);  neg_58 = slice_82 = None
        mul_179 = torch.ops.aten.mul.Tensor(cat_40, unsqueeze_13);  cat_40 = None
        add_138 = torch.ops.aten.add.Tensor(mul_178, mul_179);  mul_178 = mul_179 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(add_138, 2);  add_138 = None
        expand_60 = torch.ops.aten.expand.default(unsqueeze_90, [1, 3, 3, 48, 64]);  unsqueeze_90 = None
        clone_40 = torch.ops.aten.clone.default(expand_60, memory_format = torch.contiguous_format);  expand_60 = None
        view_523 = torch.ops.aten.reshape.default(clone_40, [1, 9, 48, 64]);  clone_40 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(permute_214, 2);  permute_214 = None
        expand_61 = torch.ops.aten.expand.default(unsqueeze_91, [1, 3, 3, 48, 64]);  unsqueeze_91 = None
        clone_41 = torch.ops.aten.clone.default(expand_61, memory_format = torch.contiguous_format);  expand_61 = None
        view_524 = torch.ops.aten.reshape.default(clone_41, [1, 9, 48, 64]);  clone_41 = None
        _scaled_dot_product_efficient_attention_19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_137, view_523, view_524, expand_5, False, scale = 0.125);  add_137 = view_523 = view_524 = None
        getitem_76 = _scaled_dot_product_efficient_attention_19[0];  _scaled_dot_product_efficient_attention_19 = None
        permute_215 = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None
        view_526 = torch.ops.aten.reshape.default(permute_215, [1, 48, -1]);  permute_215 = None
        permute_216 = self._frozen_param409
        view_527 = torch.ops.aten.reshape.default(view_526, [48, 576]);  view_526 = None
        mm_136 = torch.ops.aten.mm.default(view_527, permute_216);  view_527 = permute_216 = None
        view_529 = torch.ops.aten.reshape.default(view_513, [48, 576]);  view_513 = None
        add_139 = torch.ops.aten.add.Tensor(view_529, mm_136);  view_529 = mm_136 = None
        view_531 = torch.ops.aten.reshape.default(add_139, [1, 48, 576]);  add_139 = None
        pow_40 = torch.ops.aten.pow.Tensor_Scalar(view_531, 2)
        mean_39 = torch.ops.aten.mean.dim(pow_40, [-1], True);  pow_40 = None
        add_140 = torch.ops.aten.add.Tensor(mean_39, 1e-05);  mean_39 = None
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        mul_180 = torch.ops.aten.mul.Tensor(view_531, rsqrt_39);  rsqrt_39 = None
        mul_181 = torch.ops.aten.mul.Tensor(arg177_1, mul_180);  arg177_1 = mul_180 = None
        view_532 = torch.ops.aten.reshape.default(mul_181, [48, 576]);  mul_181 = None
        cat_default_20 = self._frozen_param523
        mm_default_20 = torch.ops.aten.mm.default(view_532, cat_default_20);  view_532 = cat_default_20 = None
        split_with_sizes_default_20 = torch.ops.aten.split_with_sizes.default(mm_default_20, [1536, 1536], 1);  mm_default_20 = None
        getitem_167 = split_with_sizes_default_20[0]
        getitem_168 = split_with_sizes_default_20[1];  split_with_sizes_default_20 = None
        view_533 = torch.ops.aten.reshape.default(getitem_168, [1, 48, 1536]);  getitem_168 = None
        neg_59 = torch.ops.aten.neg.default(view_533)
        exp_19 = torch.ops.aten.exp.default(neg_59);  neg_59 = None
        add_141 = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19 = torch.ops.aten.div.Tensor(view_533, add_141);  view_533 = add_141 = None
        view_535 = torch.ops.aten.reshape.default(getitem_167, [1, 48, 1536]);  getitem_167 = None
        mul_182 = torch.ops.aten.mul.Tensor(div_19, view_535);  div_19 = view_535 = None
        permute_219 = self._frozen_param412
        view_536 = torch.ops.aten.reshape.default(mul_182, [48, 1536]);  mul_182 = None
        mm_139 = torch.ops.aten.mm.default(view_536, permute_219);  view_536 = permute_219 = None
        view_538 = torch.ops.aten.reshape.default(view_531, [48, 576]);  view_531 = None
        add_142 = torch.ops.aten.add.Tensor(view_538, mm_139);  view_538 = mm_139 = None
        view_540 = torch.ops.aten.reshape.default(add_142, [1, 48, 576]);  add_142 = None
        pow_41 = torch.ops.aten.pow.Tensor_Scalar(view_540, 2)
        mean_40 = torch.ops.aten.mean.dim(pow_41, [-1], True);  pow_41 = None
        add_143 = torch.ops.aten.add.Tensor(mean_40, 1e-05);  mean_40 = None
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        mul_183 = torch.ops.aten.mul.Tensor(view_540, rsqrt_40);  rsqrt_40 = None
        mul_184 = torch.ops.aten.mul.Tensor(arg181_1, mul_183);  arg181_1 = mul_183 = None
        view_541 = torch.ops.aten.reshape.default(mul_184, [48, 576]);  mul_184 = None
        cat_default_19 = self._frozen_param524
        mm_default_19 = torch.ops.aten.mm.default(view_541, cat_default_19);  view_541 = cat_default_19 = None
        split_with_sizes_default_19 = torch.ops.aten.split_with_sizes.default(mm_default_19, [192, 576, 192], 1);  mm_default_19 = None
        getitem_164 = split_with_sizes_default_19[0]
        getitem_165 = split_with_sizes_default_19[1]
        view_542 = torch.ops.aten.reshape.default(getitem_165, [1, 48, 576]);  getitem_165 = None
        view_543 = torch.ops.aten.reshape.default(view_542, [1, 48, -1, 64]);  view_542 = None
        permute_221 = torch.ops.aten.permute.default(view_543, [0, 2, 1, 3]);  view_543 = None
        getitem_166 = split_with_sizes_default_19[2];  split_with_sizes_default_19 = None
        view_545 = torch.ops.aten.reshape.default(getitem_166, [1, 48, 192]);  getitem_166 = None
        view_546 = torch.ops.aten.reshape.default(view_545, [1, 48, -1, 64]);  view_545 = None
        permute_223 = torch.ops.aten.permute.default(view_546, [0, 2, 1, 3]);  view_546 = None
        view_548 = torch.ops.aten.reshape.default(getitem_164, [1, 48, 192]);  getitem_164 = None
        view_549 = torch.ops.aten.reshape.default(view_548, [1, 48, -1, 64]);  view_548 = None
        permute_225 = torch.ops.aten.permute.default(view_549, [0, 2, 1, 3]);  view_549 = None
        mul_185 = torch.ops.aten.mul.Tensor(permute_221, unsqueeze_12)
        slice_84 = torch.ops.aten.slice.Tensor(permute_221, 3, 0, 32)
        slice_85 = torch.ops.aten.slice.Tensor(permute_221, 3, 32, 9223372036854775807);  permute_221 = None
        neg_60 = torch.ops.aten.neg.default(slice_85);  slice_85 = None
        cat_41 = torch.ops.aten.cat.default([neg_60, slice_84], -1);  neg_60 = slice_84 = None
        mul_186 = torch.ops.aten.mul.Tensor(cat_41, unsqueeze_13);  cat_41 = None
        add_144 = torch.ops.aten.add.Tensor(mul_185, mul_186);  mul_185 = mul_186 = None
        mul_187 = torch.ops.aten.mul.Tensor(permute_223, unsqueeze_12)
        slice_86 = torch.ops.aten.slice.Tensor(permute_223, 3, 0, 32)
        slice_87 = torch.ops.aten.slice.Tensor(permute_223, 3, 32, 9223372036854775807);  permute_223 = None
        neg_61 = torch.ops.aten.neg.default(slice_87);  slice_87 = None
        cat_42 = torch.ops.aten.cat.default([neg_61, slice_86], -1);  neg_61 = slice_86 = None
        mul_188 = torch.ops.aten.mul.Tensor(cat_42, unsqueeze_13);  cat_42 = None
        add_145 = torch.ops.aten.add.Tensor(mul_187, mul_188);  mul_187 = mul_188 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(add_145, 2);  add_145 = None
        expand_63 = torch.ops.aten.expand.default(unsqueeze_94, [1, 3, 3, 48, 64]);  unsqueeze_94 = None
        clone_42 = torch.ops.aten.clone.default(expand_63, memory_format = torch.contiguous_format);  expand_63 = None
        view_550 = torch.ops.aten.reshape.default(clone_42, [1, 9, 48, 64]);  clone_42 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(permute_225, 2);  permute_225 = None
        expand_64 = torch.ops.aten.expand.default(unsqueeze_95, [1, 3, 3, 48, 64]);  unsqueeze_95 = None
        clone_43 = torch.ops.aten.clone.default(expand_64, memory_format = torch.contiguous_format);  expand_64 = None
        view_551 = torch.ops.aten.reshape.default(clone_43, [1, 9, 48, 64]);  clone_43 = None
        _scaled_dot_product_efficient_attention_20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_144, view_550, view_551, expand_5, False, scale = 0.125);  add_144 = view_550 = view_551 = None
        getitem_80 = _scaled_dot_product_efficient_attention_20[0];  _scaled_dot_product_efficient_attention_20 = None
        permute_226 = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None
        view_553 = torch.ops.aten.reshape.default(permute_226, [1, 48, -1]);  permute_226 = None
        permute_227 = self._frozen_param416
        view_554 = torch.ops.aten.reshape.default(view_553, [48, 576]);  view_553 = None
        mm_143 = torch.ops.aten.mm.default(view_554, permute_227);  view_554 = permute_227 = None
        view_556 = torch.ops.aten.reshape.default(view_540, [48, 576]);  view_540 = None
        add_146 = torch.ops.aten.add.Tensor(view_556, mm_143);  view_556 = mm_143 = None
        view_558 = torch.ops.aten.reshape.default(add_146, [1, 48, 576]);  add_146 = None
        pow_42 = torch.ops.aten.pow.Tensor_Scalar(view_558, 2)
        mean_41 = torch.ops.aten.mean.dim(pow_42, [-1], True);  pow_42 = None
        add_147 = torch.ops.aten.add.Tensor(mean_41, 1e-05);  mean_41 = None
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        mul_189 = torch.ops.aten.mul.Tensor(view_558, rsqrt_41);  rsqrt_41 = None
        mul_190 = torch.ops.aten.mul.Tensor(arg186_1, mul_189);  arg186_1 = mul_189 = None
        view_559 = torch.ops.aten.reshape.default(mul_190, [48, 576]);  mul_190 = None
        cat_default_18 = self._frozen_param525
        mm_default_18 = torch.ops.aten.mm.default(view_559, cat_default_18);  view_559 = cat_default_18 = None
        split_with_sizes_default_18 = torch.ops.aten.split_with_sizes.default(mm_default_18, [1536, 1536], 1);  mm_default_18 = None
        getitem_162 = split_with_sizes_default_18[0]
        getitem_163 = split_with_sizes_default_18[1];  split_with_sizes_default_18 = None
        view_560 = torch.ops.aten.reshape.default(getitem_163, [1, 48, 1536]);  getitem_163 = None
        neg_62 = torch.ops.aten.neg.default(view_560)
        exp_20 = torch.ops.aten.exp.default(neg_62);  neg_62 = None
        add_148 = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20 = torch.ops.aten.div.Tensor(view_560, add_148);  view_560 = add_148 = None
        view_562 = torch.ops.aten.reshape.default(getitem_162, [1, 48, 1536]);  getitem_162 = None
        mul_191 = torch.ops.aten.mul.Tensor(div_20, view_562);  div_20 = view_562 = None
        permute_230 = self._frozen_param419
        view_563 = torch.ops.aten.reshape.default(mul_191, [48, 1536]);  mul_191 = None
        mm_146 = torch.ops.aten.mm.default(view_563, permute_230);  view_563 = permute_230 = None
        view_565 = torch.ops.aten.reshape.default(view_558, [48, 576]);  view_558 = None
        add_149 = torch.ops.aten.add.Tensor(view_565, mm_146);  view_565 = mm_146 = None
        view_567 = torch.ops.aten.reshape.default(add_149, [1, 48, 576]);  add_149 = None
        pow_43 = torch.ops.aten.pow.Tensor_Scalar(view_567, 2)
        mean_42 = torch.ops.aten.mean.dim(pow_43, [-1], True);  pow_43 = None
        add_150 = torch.ops.aten.add.Tensor(mean_42, 1e-05);  mean_42 = None
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        mul_192 = torch.ops.aten.mul.Tensor(view_567, rsqrt_42);  rsqrt_42 = None
        mul_193 = torch.ops.aten.mul.Tensor(arg190_1, mul_192);  arg190_1 = mul_192 = None
        view_568 = torch.ops.aten.reshape.default(mul_193, [48, 576]);  mul_193 = None
        cat_default_17 = self._frozen_param526
        mm_default_17 = torch.ops.aten.mm.default(view_568, cat_default_17);  view_568 = cat_default_17 = None
        split_with_sizes_default_17 = torch.ops.aten.split_with_sizes.default(mm_default_17, [192, 576, 192], 1);  mm_default_17 = None
        getitem_159 = split_with_sizes_default_17[0]
        getitem_160 = split_with_sizes_default_17[1]
        view_569 = torch.ops.aten.reshape.default(getitem_160, [1, 48, 576]);  getitem_160 = None
        view_570 = torch.ops.aten.reshape.default(view_569, [1, 48, -1, 64]);  view_569 = None
        permute_232 = torch.ops.aten.permute.default(view_570, [0, 2, 1, 3]);  view_570 = None
        getitem_161 = split_with_sizes_default_17[2];  split_with_sizes_default_17 = None
        view_572 = torch.ops.aten.reshape.default(getitem_161, [1, 48, 192]);  getitem_161 = None
        view_573 = torch.ops.aten.reshape.default(view_572, [1, 48, -1, 64]);  view_572 = None
        permute_234 = torch.ops.aten.permute.default(view_573, [0, 2, 1, 3]);  view_573 = None
        view_575 = torch.ops.aten.reshape.default(getitem_159, [1, 48, 192]);  getitem_159 = None
        view_576 = torch.ops.aten.reshape.default(view_575, [1, 48, -1, 64]);  view_575 = None
        permute_236 = torch.ops.aten.permute.default(view_576, [0, 2, 1, 3]);  view_576 = None
        mul_194 = torch.ops.aten.mul.Tensor(permute_232, unsqueeze_12)
        slice_88 = torch.ops.aten.slice.Tensor(permute_232, 3, 0, 32)
        slice_89 = torch.ops.aten.slice.Tensor(permute_232, 3, 32, 9223372036854775807);  permute_232 = None
        neg_63 = torch.ops.aten.neg.default(slice_89);  slice_89 = None
        cat_43 = torch.ops.aten.cat.default([neg_63, slice_88], -1);  neg_63 = slice_88 = None
        mul_195 = torch.ops.aten.mul.Tensor(cat_43, unsqueeze_13);  cat_43 = None
        add_151 = torch.ops.aten.add.Tensor(mul_194, mul_195);  mul_194 = mul_195 = None
        mul_196 = torch.ops.aten.mul.Tensor(permute_234, unsqueeze_12)
        slice_90 = torch.ops.aten.slice.Tensor(permute_234, 3, 0, 32)
        slice_91 = torch.ops.aten.slice.Tensor(permute_234, 3, 32, 9223372036854775807);  permute_234 = None
        neg_64 = torch.ops.aten.neg.default(slice_91);  slice_91 = None
        cat_44 = torch.ops.aten.cat.default([neg_64, slice_90], -1);  neg_64 = slice_90 = None
        mul_197 = torch.ops.aten.mul.Tensor(cat_44, unsqueeze_13);  cat_44 = None
        add_152 = torch.ops.aten.add.Tensor(mul_196, mul_197);  mul_196 = mul_197 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(add_152, 2);  add_152 = None
        expand_66 = torch.ops.aten.expand.default(unsqueeze_98, [1, 3, 3, 48, 64]);  unsqueeze_98 = None
        clone_44 = torch.ops.aten.clone.default(expand_66, memory_format = torch.contiguous_format);  expand_66 = None
        view_577 = torch.ops.aten.reshape.default(clone_44, [1, 9, 48, 64]);  clone_44 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(permute_236, 2);  permute_236 = None
        expand_67 = torch.ops.aten.expand.default(unsqueeze_99, [1, 3, 3, 48, 64]);  unsqueeze_99 = None
        clone_45 = torch.ops.aten.clone.default(expand_67, memory_format = torch.contiguous_format);  expand_67 = None
        view_578 = torch.ops.aten.reshape.default(clone_45, [1, 9, 48, 64]);  clone_45 = None
        _scaled_dot_product_efficient_attention_21 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_151, view_577, view_578, expand_5, False, scale = 0.125);  add_151 = view_577 = view_578 = None
        getitem_84 = _scaled_dot_product_efficient_attention_21[0];  _scaled_dot_product_efficient_attention_21 = None
        permute_237 = torch.ops.aten.permute.default(getitem_84, [0, 2, 1, 3]);  getitem_84 = None
        view_580 = torch.ops.aten.reshape.default(permute_237, [1, 48, -1]);  permute_237 = None
        permute_238 = self._frozen_param423
        view_581 = torch.ops.aten.reshape.default(view_580, [48, 576]);  view_580 = None
        mm_150 = torch.ops.aten.mm.default(view_581, permute_238);  view_581 = permute_238 = None
        view_583 = torch.ops.aten.reshape.default(view_567, [48, 576]);  view_567 = None
        add_153 = torch.ops.aten.add.Tensor(view_583, mm_150);  view_583 = mm_150 = None
        view_585 = torch.ops.aten.reshape.default(add_153, [1, 48, 576]);  add_153 = None
        pow_44 = torch.ops.aten.pow.Tensor_Scalar(view_585, 2)
        mean_43 = torch.ops.aten.mean.dim(pow_44, [-1], True);  pow_44 = None
        add_154 = torch.ops.aten.add.Tensor(mean_43, 1e-05);  mean_43 = None
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_154);  add_154 = None
        mul_198 = torch.ops.aten.mul.Tensor(view_585, rsqrt_43);  rsqrt_43 = None
        mul_199 = torch.ops.aten.mul.Tensor(arg195_1, mul_198);  arg195_1 = mul_198 = None
        view_586 = torch.ops.aten.reshape.default(mul_199, [48, 576]);  mul_199 = None
        cat_default_16 = self._frozen_param527
        mm_default_16 = torch.ops.aten.mm.default(view_586, cat_default_16);  view_586 = cat_default_16 = None
        split_with_sizes_default_16 = torch.ops.aten.split_with_sizes.default(mm_default_16, [1536, 1536], 1);  mm_default_16 = None
        getitem_157 = split_with_sizes_default_16[0]
        getitem_158 = split_with_sizes_default_16[1];  split_with_sizes_default_16 = None
        view_587 = torch.ops.aten.reshape.default(getitem_158, [1, 48, 1536]);  getitem_158 = None
        neg_65 = torch.ops.aten.neg.default(view_587)
        exp_21 = torch.ops.aten.exp.default(neg_65);  neg_65 = None
        add_155 = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21 = torch.ops.aten.div.Tensor(view_587, add_155);  view_587 = add_155 = None
        view_589 = torch.ops.aten.reshape.default(getitem_157, [1, 48, 1536]);  getitem_157 = None
        mul_200 = torch.ops.aten.mul.Tensor(div_21, view_589);  div_21 = view_589 = None
        permute_241 = self._frozen_param426
        view_590 = torch.ops.aten.reshape.default(mul_200, [48, 1536]);  mul_200 = None
        mm_153 = torch.ops.aten.mm.default(view_590, permute_241);  view_590 = permute_241 = None
        view_592 = torch.ops.aten.reshape.default(view_585, [48, 576]);  view_585 = None
        add_156 = torch.ops.aten.add.Tensor(view_592, mm_153);  view_592 = mm_153 = None
        view_594 = torch.ops.aten.reshape.default(add_156, [1, 48, 576]);  add_156 = None
        pow_45 = torch.ops.aten.pow.Tensor_Scalar(view_594, 2)
        mean_44 = torch.ops.aten.mean.dim(pow_45, [-1], True);  pow_45 = None
        add_157 = torch.ops.aten.add.Tensor(mean_44, 1e-05);  mean_44 = None
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        mul_201 = torch.ops.aten.mul.Tensor(view_594, rsqrt_44);  rsqrt_44 = None
        mul_202 = torch.ops.aten.mul.Tensor(arg199_1, mul_201);  arg199_1 = mul_201 = None
        view_595 = torch.ops.aten.reshape.default(mul_202, [48, 576]);  mul_202 = None
        cat_default_15 = self._frozen_param528
        mm_default_15 = torch.ops.aten.mm.default(view_595, cat_default_15);  view_595 = cat_default_15 = None
        split_with_sizes_default_15 = torch.ops.aten.split_with_sizes.default(mm_default_15, [192, 576, 192], 1);  mm_default_15 = None
        getitem_154 = split_with_sizes_default_15[0]
        getitem_155 = split_with_sizes_default_15[1]
        view_596 = torch.ops.aten.reshape.default(getitem_155, [1, 48, 576]);  getitem_155 = None
        view_597 = torch.ops.aten.reshape.default(view_596, [1, 48, -1, 64]);  view_596 = None
        permute_243 = torch.ops.aten.permute.default(view_597, [0, 2, 1, 3]);  view_597 = None
        getitem_156 = split_with_sizes_default_15[2];  split_with_sizes_default_15 = None
        view_599 = torch.ops.aten.reshape.default(getitem_156, [1, 48, 192]);  getitem_156 = None
        view_600 = torch.ops.aten.reshape.default(view_599, [1, 48, -1, 64]);  view_599 = None
        permute_245 = torch.ops.aten.permute.default(view_600, [0, 2, 1, 3]);  view_600 = None
        view_602 = torch.ops.aten.reshape.default(getitem_154, [1, 48, 192]);  getitem_154 = None
        view_603 = torch.ops.aten.reshape.default(view_602, [1, 48, -1, 64]);  view_602 = None
        permute_247 = torch.ops.aten.permute.default(view_603, [0, 2, 1, 3]);  view_603 = None
        mul_203 = torch.ops.aten.mul.Tensor(permute_243, unsqueeze_12)
        slice_92 = torch.ops.aten.slice.Tensor(permute_243, 3, 0, 32)
        slice_93 = torch.ops.aten.slice.Tensor(permute_243, 3, 32, 9223372036854775807);  permute_243 = None
        neg_66 = torch.ops.aten.neg.default(slice_93);  slice_93 = None
        cat_45 = torch.ops.aten.cat.default([neg_66, slice_92], -1);  neg_66 = slice_92 = None
        mul_204 = torch.ops.aten.mul.Tensor(cat_45, unsqueeze_13);  cat_45 = None
        add_158 = torch.ops.aten.add.Tensor(mul_203, mul_204);  mul_203 = mul_204 = None
        mul_205 = torch.ops.aten.mul.Tensor(permute_245, unsqueeze_12)
        slice_94 = torch.ops.aten.slice.Tensor(permute_245, 3, 0, 32)
        slice_95 = torch.ops.aten.slice.Tensor(permute_245, 3, 32, 9223372036854775807);  permute_245 = None
        neg_67 = torch.ops.aten.neg.default(slice_95);  slice_95 = None
        cat_46 = torch.ops.aten.cat.default([neg_67, slice_94], -1);  neg_67 = slice_94 = None
        mul_206 = torch.ops.aten.mul.Tensor(cat_46, unsqueeze_13);  cat_46 = None
        add_159 = torch.ops.aten.add.Tensor(mul_205, mul_206);  mul_205 = mul_206 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(add_159, 2);  add_159 = None
        expand_69 = torch.ops.aten.expand.default(unsqueeze_102, [1, 3, 3, 48, 64]);  unsqueeze_102 = None
        clone_46 = torch.ops.aten.clone.default(expand_69, memory_format = torch.contiguous_format);  expand_69 = None
        view_604 = torch.ops.aten.reshape.default(clone_46, [1, 9, 48, 64]);  clone_46 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(permute_247, 2);  permute_247 = None
        expand_70 = torch.ops.aten.expand.default(unsqueeze_103, [1, 3, 3, 48, 64]);  unsqueeze_103 = None
        clone_47 = torch.ops.aten.clone.default(expand_70, memory_format = torch.contiguous_format);  expand_70 = None
        view_605 = torch.ops.aten.reshape.default(clone_47, [1, 9, 48, 64]);  clone_47 = None
        _scaled_dot_product_efficient_attention_22 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_158, view_604, view_605, expand_5, False, scale = 0.125);  add_158 = view_604 = view_605 = None
        getitem_88 = _scaled_dot_product_efficient_attention_22[0];  _scaled_dot_product_efficient_attention_22 = None
        permute_248 = torch.ops.aten.permute.default(getitem_88, [0, 2, 1, 3]);  getitem_88 = None
        view_607 = torch.ops.aten.reshape.default(permute_248, [1, 48, -1]);  permute_248 = None
        permute_249 = self._frozen_param430
        view_608 = torch.ops.aten.reshape.default(view_607, [48, 576]);  view_607 = None
        mm_157 = torch.ops.aten.mm.default(view_608, permute_249);  view_608 = permute_249 = None
        view_610 = torch.ops.aten.reshape.default(view_594, [48, 576]);  view_594 = None
        add_160 = torch.ops.aten.add.Tensor(view_610, mm_157);  view_610 = mm_157 = None
        view_612 = torch.ops.aten.reshape.default(add_160, [1, 48, 576]);  add_160 = None
        pow_46 = torch.ops.aten.pow.Tensor_Scalar(view_612, 2)
        mean_45 = torch.ops.aten.mean.dim(pow_46, [-1], True);  pow_46 = None
        add_161 = torch.ops.aten.add.Tensor(mean_45, 1e-05);  mean_45 = None
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_161);  add_161 = None
        mul_207 = torch.ops.aten.mul.Tensor(view_612, rsqrt_45);  rsqrt_45 = None
        mul_208 = torch.ops.aten.mul.Tensor(arg204_1, mul_207);  arg204_1 = mul_207 = None
        view_613 = torch.ops.aten.reshape.default(mul_208, [48, 576]);  mul_208 = None
        cat_default_14 = self._frozen_param529
        mm_default_14 = torch.ops.aten.mm.default(view_613, cat_default_14);  view_613 = cat_default_14 = None
        split_with_sizes_default_14 = torch.ops.aten.split_with_sizes.default(mm_default_14, [1536, 1536], 1);  mm_default_14 = None
        getitem_152 = split_with_sizes_default_14[0]
        getitem_153 = split_with_sizes_default_14[1];  split_with_sizes_default_14 = None
        view_614 = torch.ops.aten.reshape.default(getitem_153, [1, 48, 1536]);  getitem_153 = None
        neg_68 = torch.ops.aten.neg.default(view_614)
        exp_22 = torch.ops.aten.exp.default(neg_68);  neg_68 = None
        add_162 = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22 = torch.ops.aten.div.Tensor(view_614, add_162);  view_614 = add_162 = None
        view_616 = torch.ops.aten.reshape.default(getitem_152, [1, 48, 1536]);  getitem_152 = None
        mul_209 = torch.ops.aten.mul.Tensor(div_22, view_616);  div_22 = view_616 = None
        permute_252 = self._frozen_param433
        view_617 = torch.ops.aten.reshape.default(mul_209, [48, 1536]);  mul_209 = None
        mm_160 = torch.ops.aten.mm.default(view_617, permute_252);  view_617 = permute_252 = None
        view_619 = torch.ops.aten.reshape.default(view_612, [48, 576]);  view_612 = None
        add_163 = torch.ops.aten.add.Tensor(view_619, mm_160);  view_619 = mm_160 = None
        view_621 = torch.ops.aten.reshape.default(add_163, [1, 48, 576]);  add_163 = None
        pow_47 = torch.ops.aten.pow.Tensor_Scalar(view_621, 2)
        mean_46 = torch.ops.aten.mean.dim(pow_47, [-1], True);  pow_47 = None
        add_164 = torch.ops.aten.add.Tensor(mean_46, 1e-05);  mean_46 = None
        rsqrt_46 = torch.ops.aten.rsqrt.default(add_164);  add_164 = None
        mul_210 = torch.ops.aten.mul.Tensor(view_621, rsqrt_46);  rsqrt_46 = None
        mul_211 = torch.ops.aten.mul.Tensor(arg208_1, mul_210);  arg208_1 = mul_210 = None
        view_622 = torch.ops.aten.reshape.default(mul_211, [48, 576]);  mul_211 = None
        cat_default_13 = self._frozen_param530
        mm_default_13 = torch.ops.aten.mm.default(view_622, cat_default_13);  view_622 = cat_default_13 = None
        split_with_sizes_default_13 = torch.ops.aten.split_with_sizes.default(mm_default_13, [192, 576, 192], 1);  mm_default_13 = None
        getitem_149 = split_with_sizes_default_13[0]
        getitem_150 = split_with_sizes_default_13[1]
        view_623 = torch.ops.aten.reshape.default(getitem_150, [1, 48, 576]);  getitem_150 = None
        view_624 = torch.ops.aten.reshape.default(view_623, [1, 48, -1, 64]);  view_623 = None
        permute_254 = torch.ops.aten.permute.default(view_624, [0, 2, 1, 3]);  view_624 = None
        getitem_151 = split_with_sizes_default_13[2];  split_with_sizes_default_13 = None
        view_626 = torch.ops.aten.reshape.default(getitem_151, [1, 48, 192]);  getitem_151 = None
        view_627 = torch.ops.aten.reshape.default(view_626, [1, 48, -1, 64]);  view_626 = None
        permute_256 = torch.ops.aten.permute.default(view_627, [0, 2, 1, 3]);  view_627 = None
        view_629 = torch.ops.aten.reshape.default(getitem_149, [1, 48, 192]);  getitem_149 = None
        view_630 = torch.ops.aten.reshape.default(view_629, [1, 48, -1, 64]);  view_629 = None
        permute_258 = torch.ops.aten.permute.default(view_630, [0, 2, 1, 3]);  view_630 = None
        mul_212 = torch.ops.aten.mul.Tensor(permute_254, unsqueeze_12)
        slice_96 = torch.ops.aten.slice.Tensor(permute_254, 3, 0, 32)
        slice_97 = torch.ops.aten.slice.Tensor(permute_254, 3, 32, 9223372036854775807);  permute_254 = None
        neg_69 = torch.ops.aten.neg.default(slice_97);  slice_97 = None
        cat_47 = torch.ops.aten.cat.default([neg_69, slice_96], -1);  neg_69 = slice_96 = None
        mul_213 = torch.ops.aten.mul.Tensor(cat_47, unsqueeze_13);  cat_47 = None
        add_165 = torch.ops.aten.add.Tensor(mul_212, mul_213);  mul_212 = mul_213 = None
        mul_214 = torch.ops.aten.mul.Tensor(permute_256, unsqueeze_12)
        slice_98 = torch.ops.aten.slice.Tensor(permute_256, 3, 0, 32)
        slice_99 = torch.ops.aten.slice.Tensor(permute_256, 3, 32, 9223372036854775807);  permute_256 = None
        neg_70 = torch.ops.aten.neg.default(slice_99);  slice_99 = None
        cat_48 = torch.ops.aten.cat.default([neg_70, slice_98], -1);  neg_70 = slice_98 = None
        mul_215 = torch.ops.aten.mul.Tensor(cat_48, unsqueeze_13);  cat_48 = None
        add_166 = torch.ops.aten.add.Tensor(mul_214, mul_215);  mul_214 = mul_215 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(add_166, 2);  add_166 = None
        expand_72 = torch.ops.aten.expand.default(unsqueeze_106, [1, 3, 3, 48, 64]);  unsqueeze_106 = None
        clone_48 = torch.ops.aten.clone.default(expand_72, memory_format = torch.contiguous_format);  expand_72 = None
        view_631 = torch.ops.aten.reshape.default(clone_48, [1, 9, 48, 64]);  clone_48 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(permute_258, 2);  permute_258 = None
        expand_73 = torch.ops.aten.expand.default(unsqueeze_107, [1, 3, 3, 48, 64]);  unsqueeze_107 = None
        clone_49 = torch.ops.aten.clone.default(expand_73, memory_format = torch.contiguous_format);  expand_73 = None
        view_632 = torch.ops.aten.reshape.default(clone_49, [1, 9, 48, 64]);  clone_49 = None
        _scaled_dot_product_efficient_attention_23 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_165, view_631, view_632, expand_5, False, scale = 0.125);  add_165 = view_631 = view_632 = None
        getitem_92 = _scaled_dot_product_efficient_attention_23[0];  _scaled_dot_product_efficient_attention_23 = None
        permute_259 = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None
        view_634 = torch.ops.aten.reshape.default(permute_259, [1, 48, -1]);  permute_259 = None
        permute_260 = self._frozen_param437
        view_635 = torch.ops.aten.reshape.default(view_634, [48, 576]);  view_634 = None
        mm_164 = torch.ops.aten.mm.default(view_635, permute_260);  view_635 = permute_260 = None
        view_637 = torch.ops.aten.reshape.default(view_621, [48, 576]);  view_621 = None
        add_167 = torch.ops.aten.add.Tensor(view_637, mm_164);  view_637 = mm_164 = None
        view_639 = torch.ops.aten.reshape.default(add_167, [1, 48, 576]);  add_167 = None
        pow_48 = torch.ops.aten.pow.Tensor_Scalar(view_639, 2)
        mean_47 = torch.ops.aten.mean.dim(pow_48, [-1], True);  pow_48 = None
        add_168 = torch.ops.aten.add.Tensor(mean_47, 1e-05);  mean_47 = None
        rsqrt_47 = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        mul_216 = torch.ops.aten.mul.Tensor(view_639, rsqrt_47);  rsqrt_47 = None
        mul_217 = torch.ops.aten.mul.Tensor(arg213_1, mul_216);  arg213_1 = mul_216 = None
        view_640 = torch.ops.aten.reshape.default(mul_217, [48, 576]);  mul_217 = None
        cat_default_12 = self._frozen_param531
        mm_default_12 = torch.ops.aten.mm.default(view_640, cat_default_12);  view_640 = cat_default_12 = None
        split_with_sizes_default_12 = torch.ops.aten.split_with_sizes.default(mm_default_12, [1536, 1536], 1);  mm_default_12 = None
        getitem_147 = split_with_sizes_default_12[0]
        getitem_148 = split_with_sizes_default_12[1];  split_with_sizes_default_12 = None
        view_641 = torch.ops.aten.reshape.default(getitem_148, [1, 48, 1536]);  getitem_148 = None
        neg_71 = torch.ops.aten.neg.default(view_641)
        exp_23 = torch.ops.aten.exp.default(neg_71);  neg_71 = None
        add_169 = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23 = torch.ops.aten.div.Tensor(view_641, add_169);  view_641 = add_169 = None
        view_643 = torch.ops.aten.reshape.default(getitem_147, [1, 48, 1536]);  getitem_147 = None
        mul_218 = torch.ops.aten.mul.Tensor(div_23, view_643);  div_23 = view_643 = None
        permute_263 = self._frozen_param440
        view_644 = torch.ops.aten.reshape.default(mul_218, [48, 1536]);  mul_218 = None
        mm_167 = torch.ops.aten.mm.default(view_644, permute_263);  view_644 = permute_263 = None
        view_646 = torch.ops.aten.reshape.default(view_639, [48, 576]);  view_639 = None
        add_170 = torch.ops.aten.add.Tensor(view_646, mm_167);  view_646 = mm_167 = None
        view_648 = torch.ops.aten.reshape.default(add_170, [1, 48, 576]);  add_170 = None
        pow_49 = torch.ops.aten.pow.Tensor_Scalar(view_648, 2)
        mean_48 = torch.ops.aten.mean.dim(pow_49, [-1], True);  pow_49 = None
        add_171 = torch.ops.aten.add.Tensor(mean_48, 1e-05);  mean_48 = None
        rsqrt_48 = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        mul_219 = torch.ops.aten.mul.Tensor(view_648, rsqrt_48);  rsqrt_48 = None
        mul_220 = torch.ops.aten.mul.Tensor(arg217_1, mul_219);  arg217_1 = mul_219 = None
        view_649 = torch.ops.aten.reshape.default(mul_220, [48, 576]);  mul_220 = None
        cat_default_11 = self._frozen_param532
        mm_default_11 = torch.ops.aten.mm.default(view_649, cat_default_11);  view_649 = cat_default_11 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(mm_default_11, [192, 576, 192], 1);  mm_default_11 = None
        getitem_144 = split_with_sizes_default_11[0]
        getitem_145 = split_with_sizes_default_11[1]
        view_650 = torch.ops.aten.reshape.default(getitem_145, [1, 48, 576]);  getitem_145 = None
        view_651 = torch.ops.aten.reshape.default(view_650, [1, 48, -1, 64]);  view_650 = None
        permute_265 = torch.ops.aten.permute.default(view_651, [0, 2, 1, 3]);  view_651 = None
        getitem_146 = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None
        view_653 = torch.ops.aten.reshape.default(getitem_146, [1, 48, 192]);  getitem_146 = None
        view_654 = torch.ops.aten.reshape.default(view_653, [1, 48, -1, 64]);  view_653 = None
        permute_267 = torch.ops.aten.permute.default(view_654, [0, 2, 1, 3]);  view_654 = None
        view_656 = torch.ops.aten.reshape.default(getitem_144, [1, 48, 192]);  getitem_144 = None
        view_657 = torch.ops.aten.reshape.default(view_656, [1, 48, -1, 64]);  view_656 = None
        permute_269 = torch.ops.aten.permute.default(view_657, [0, 2, 1, 3]);  view_657 = None
        mul_221 = torch.ops.aten.mul.Tensor(permute_265, unsqueeze_12)
        slice_100 = torch.ops.aten.slice.Tensor(permute_265, 3, 0, 32)
        slice_101 = torch.ops.aten.slice.Tensor(permute_265, 3, 32, 9223372036854775807);  permute_265 = None
        neg_72 = torch.ops.aten.neg.default(slice_101);  slice_101 = None
        cat_49 = torch.ops.aten.cat.default([neg_72, slice_100], -1);  neg_72 = slice_100 = None
        mul_222 = torch.ops.aten.mul.Tensor(cat_49, unsqueeze_13);  cat_49 = None
        add_172 = torch.ops.aten.add.Tensor(mul_221, mul_222);  mul_221 = mul_222 = None
        mul_223 = torch.ops.aten.mul.Tensor(permute_267, unsqueeze_12)
        slice_102 = torch.ops.aten.slice.Tensor(permute_267, 3, 0, 32)
        slice_103 = torch.ops.aten.slice.Tensor(permute_267, 3, 32, 9223372036854775807);  permute_267 = None
        neg_73 = torch.ops.aten.neg.default(slice_103);  slice_103 = None
        cat_50 = torch.ops.aten.cat.default([neg_73, slice_102], -1);  neg_73 = slice_102 = None
        mul_224 = torch.ops.aten.mul.Tensor(cat_50, unsqueeze_13);  cat_50 = None
        add_173 = torch.ops.aten.add.Tensor(mul_223, mul_224);  mul_223 = mul_224 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(add_173, 2);  add_173 = None
        expand_75 = torch.ops.aten.expand.default(unsqueeze_110, [1, 3, 3, 48, 64]);  unsqueeze_110 = None
        clone_50 = torch.ops.aten.clone.default(expand_75, memory_format = torch.contiguous_format);  expand_75 = None
        view_658 = torch.ops.aten.reshape.default(clone_50, [1, 9, 48, 64]);  clone_50 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(permute_269, 2);  permute_269 = None
        expand_76 = torch.ops.aten.expand.default(unsqueeze_111, [1, 3, 3, 48, 64]);  unsqueeze_111 = None
        clone_51 = torch.ops.aten.clone.default(expand_76, memory_format = torch.contiguous_format);  expand_76 = None
        view_659 = torch.ops.aten.reshape.default(clone_51, [1, 9, 48, 64]);  clone_51 = None
        _scaled_dot_product_efficient_attention_24 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_172, view_658, view_659, expand_5, False, scale = 0.125);  add_172 = view_658 = view_659 = None
        getitem_96 = _scaled_dot_product_efficient_attention_24[0];  _scaled_dot_product_efficient_attention_24 = None
        permute_270 = torch.ops.aten.permute.default(getitem_96, [0, 2, 1, 3]);  getitem_96 = None
        view_661 = torch.ops.aten.reshape.default(permute_270, [1, 48, -1]);  permute_270 = None
        permute_271 = self._frozen_param444
        view_662 = torch.ops.aten.reshape.default(view_661, [48, 576]);  view_661 = None
        mm_171 = torch.ops.aten.mm.default(view_662, permute_271);  view_662 = permute_271 = None
        view_664 = torch.ops.aten.reshape.default(view_648, [48, 576]);  view_648 = None
        add_174 = torch.ops.aten.add.Tensor(view_664, mm_171);  view_664 = mm_171 = None
        view_666 = torch.ops.aten.reshape.default(add_174, [1, 48, 576]);  add_174 = None
        pow_50 = torch.ops.aten.pow.Tensor_Scalar(view_666, 2)
        mean_49 = torch.ops.aten.mean.dim(pow_50, [-1], True);  pow_50 = None
        add_175 = torch.ops.aten.add.Tensor(mean_49, 1e-05);  mean_49 = None
        rsqrt_49 = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
        mul_225 = torch.ops.aten.mul.Tensor(view_666, rsqrt_49);  rsqrt_49 = None
        mul_226 = torch.ops.aten.mul.Tensor(arg222_1, mul_225);  arg222_1 = mul_225 = None
        view_667 = torch.ops.aten.reshape.default(mul_226, [48, 576]);  mul_226 = None
        cat_default_10 = self._frozen_param533
        mm_default_10 = torch.ops.aten.mm.default(view_667, cat_default_10);  view_667 = cat_default_10 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(mm_default_10, [1536, 1536], 1);  mm_default_10 = None
        getitem_142 = split_with_sizes_default_10[0]
        getitem_143 = split_with_sizes_default_10[1];  split_with_sizes_default_10 = None
        view_668 = torch.ops.aten.reshape.default(getitem_143, [1, 48, 1536]);  getitem_143 = None
        neg_74 = torch.ops.aten.neg.default(view_668)
        exp_24 = torch.ops.aten.exp.default(neg_74);  neg_74 = None
        add_176 = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24 = torch.ops.aten.div.Tensor(view_668, add_176);  view_668 = add_176 = None
        view_670 = torch.ops.aten.reshape.default(getitem_142, [1, 48, 1536]);  getitem_142 = None
        mul_227 = torch.ops.aten.mul.Tensor(div_24, view_670);  div_24 = view_670 = None
        permute_274 = self._frozen_param447
        view_671 = torch.ops.aten.reshape.default(mul_227, [48, 1536]);  mul_227 = None
        mm_174 = torch.ops.aten.mm.default(view_671, permute_274);  view_671 = permute_274 = None
        view_673 = torch.ops.aten.reshape.default(view_666, [48, 576]);  view_666 = None
        add_177 = torch.ops.aten.add.Tensor(view_673, mm_174);  view_673 = mm_174 = None
        view_675 = torch.ops.aten.reshape.default(add_177, [1, 48, 576]);  add_177 = None
        pow_51 = torch.ops.aten.pow.Tensor_Scalar(view_675, 2)
        mean_50 = torch.ops.aten.mean.dim(pow_51, [-1], True);  pow_51 = None
        add_178 = torch.ops.aten.add.Tensor(mean_50, 1e-05);  mean_50 = None
        rsqrt_50 = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        mul_228 = torch.ops.aten.mul.Tensor(view_675, rsqrt_50);  rsqrt_50 = None
        mul_229 = torch.ops.aten.mul.Tensor(arg226_1, mul_228);  arg226_1 = mul_228 = None
        view_676 = torch.ops.aten.reshape.default(mul_229, [48, 576]);  mul_229 = None
        cat_default_9 = self._frozen_param534
        mm_default_9 = torch.ops.aten.mm.default(view_676, cat_default_9);  view_676 = cat_default_9 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(mm_default_9, [192, 576, 192], 1);  mm_default_9 = None
        getitem_139 = split_with_sizes_default_9[0]
        getitem_140 = split_with_sizes_default_9[1]
        view_677 = torch.ops.aten.reshape.default(getitem_140, [1, 48, 576]);  getitem_140 = None
        view_678 = torch.ops.aten.reshape.default(view_677, [1, 48, -1, 64]);  view_677 = None
        permute_276 = torch.ops.aten.permute.default(view_678, [0, 2, 1, 3]);  view_678 = None
        getitem_141 = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None
        view_680 = torch.ops.aten.reshape.default(getitem_141, [1, 48, 192]);  getitem_141 = None
        view_681 = torch.ops.aten.reshape.default(view_680, [1, 48, -1, 64]);  view_680 = None
        permute_278 = torch.ops.aten.permute.default(view_681, [0, 2, 1, 3]);  view_681 = None
        view_683 = torch.ops.aten.reshape.default(getitem_139, [1, 48, 192]);  getitem_139 = None
        view_684 = torch.ops.aten.reshape.default(view_683, [1, 48, -1, 64]);  view_683 = None
        permute_280 = torch.ops.aten.permute.default(view_684, [0, 2, 1, 3]);  view_684 = None
        mul_230 = torch.ops.aten.mul.Tensor(permute_276, unsqueeze_12)
        slice_104 = torch.ops.aten.slice.Tensor(permute_276, 3, 0, 32)
        slice_105 = torch.ops.aten.slice.Tensor(permute_276, 3, 32, 9223372036854775807);  permute_276 = None
        neg_75 = torch.ops.aten.neg.default(slice_105);  slice_105 = None
        cat_51 = torch.ops.aten.cat.default([neg_75, slice_104], -1);  neg_75 = slice_104 = None
        mul_231 = torch.ops.aten.mul.Tensor(cat_51, unsqueeze_13);  cat_51 = None
        add_179 = torch.ops.aten.add.Tensor(mul_230, mul_231);  mul_230 = mul_231 = None
        mul_232 = torch.ops.aten.mul.Tensor(permute_278, unsqueeze_12)
        slice_106 = torch.ops.aten.slice.Tensor(permute_278, 3, 0, 32)
        slice_107 = torch.ops.aten.slice.Tensor(permute_278, 3, 32, 9223372036854775807);  permute_278 = None
        neg_76 = torch.ops.aten.neg.default(slice_107);  slice_107 = None
        cat_52 = torch.ops.aten.cat.default([neg_76, slice_106], -1);  neg_76 = slice_106 = None
        mul_233 = torch.ops.aten.mul.Tensor(cat_52, unsqueeze_13);  cat_52 = None
        add_180 = torch.ops.aten.add.Tensor(mul_232, mul_233);  mul_232 = mul_233 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(add_180, 2);  add_180 = None
        expand_78 = torch.ops.aten.expand.default(unsqueeze_114, [1, 3, 3, 48, 64]);  unsqueeze_114 = None
        clone_52 = torch.ops.aten.clone.default(expand_78, memory_format = torch.contiguous_format);  expand_78 = None
        view_685 = torch.ops.aten.reshape.default(clone_52, [1, 9, 48, 64]);  clone_52 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(permute_280, 2);  permute_280 = None
        expand_79 = torch.ops.aten.expand.default(unsqueeze_115, [1, 3, 3, 48, 64]);  unsqueeze_115 = None
        clone_53 = torch.ops.aten.clone.default(expand_79, memory_format = torch.contiguous_format);  expand_79 = None
        view_686 = torch.ops.aten.reshape.default(clone_53, [1, 9, 48, 64]);  clone_53 = None
        _scaled_dot_product_efficient_attention_25 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_179, view_685, view_686, expand_5, False, scale = 0.125);  add_179 = view_685 = view_686 = None
        getitem_100 = _scaled_dot_product_efficient_attention_25[0];  _scaled_dot_product_efficient_attention_25 = None
        permute_281 = torch.ops.aten.permute.default(getitem_100, [0, 2, 1, 3]);  getitem_100 = None
        view_688 = torch.ops.aten.reshape.default(permute_281, [1, 48, -1]);  permute_281 = None
        permute_282 = self._frozen_param451
        view_689 = torch.ops.aten.reshape.default(view_688, [48, 576]);  view_688 = None
        mm_178 = torch.ops.aten.mm.default(view_689, permute_282);  view_689 = permute_282 = None
        view_691 = torch.ops.aten.reshape.default(view_675, [48, 576]);  view_675 = None
        add_181 = torch.ops.aten.add.Tensor(view_691, mm_178);  view_691 = mm_178 = None
        view_693 = torch.ops.aten.reshape.default(add_181, [1, 48, 576]);  add_181 = None
        pow_52 = torch.ops.aten.pow.Tensor_Scalar(view_693, 2)
        mean_51 = torch.ops.aten.mean.dim(pow_52, [-1], True);  pow_52 = None
        add_182 = torch.ops.aten.add.Tensor(mean_51, 1e-05);  mean_51 = None
        rsqrt_51 = torch.ops.aten.rsqrt.default(add_182);  add_182 = None
        mul_234 = torch.ops.aten.mul.Tensor(view_693, rsqrt_51);  rsqrt_51 = None
        mul_235 = torch.ops.aten.mul.Tensor(arg231_1, mul_234);  arg231_1 = mul_234 = None
        view_694 = torch.ops.aten.reshape.default(mul_235, [48, 576]);  mul_235 = None
        cat_default_8 = self._frozen_param535
        mm_default_8 = torch.ops.aten.mm.default(view_694, cat_default_8);  view_694 = cat_default_8 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(mm_default_8, [1536, 1536], 1);  mm_default_8 = None
        getitem_137 = split_with_sizes_default_8[0]
        getitem_138 = split_with_sizes_default_8[1];  split_with_sizes_default_8 = None
        view_695 = torch.ops.aten.reshape.default(getitem_138, [1, 48, 1536]);  getitem_138 = None
        neg_77 = torch.ops.aten.neg.default(view_695)
        exp_25 = torch.ops.aten.exp.default(neg_77);  neg_77 = None
        add_183 = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25 = torch.ops.aten.div.Tensor(view_695, add_183);  view_695 = add_183 = None
        view_697 = torch.ops.aten.reshape.default(getitem_137, [1, 48, 1536]);  getitem_137 = None
        mul_236 = torch.ops.aten.mul.Tensor(div_25, view_697);  div_25 = view_697 = None
        permute_285 = self._frozen_param454
        view_698 = torch.ops.aten.reshape.default(mul_236, [48, 1536]);  mul_236 = None
        mm_181 = torch.ops.aten.mm.default(view_698, permute_285);  view_698 = permute_285 = None
        view_700 = torch.ops.aten.reshape.default(view_693, [48, 576]);  view_693 = None
        add_184 = torch.ops.aten.add.Tensor(view_700, mm_181);  view_700 = mm_181 = None
        view_702 = torch.ops.aten.reshape.default(add_184, [1, 48, 576]);  add_184 = None
        pow_53 = torch.ops.aten.pow.Tensor_Scalar(view_702, 2)
        mean_52 = torch.ops.aten.mean.dim(pow_53, [-1], True);  pow_53 = None
        add_185 = torch.ops.aten.add.Tensor(mean_52, 1e-05);  mean_52 = None
        rsqrt_52 = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        mul_237 = torch.ops.aten.mul.Tensor(view_702, rsqrt_52);  rsqrt_52 = None
        mul_238 = torch.ops.aten.mul.Tensor(arg235_1, mul_237);  arg235_1 = mul_237 = None
        view_703 = torch.ops.aten.reshape.default(mul_238, [48, 576]);  mul_238 = None
        cat_default_7 = self._frozen_param536
        mm_default_7 = torch.ops.aten.mm.default(view_703, cat_default_7);  view_703 = cat_default_7 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(mm_default_7, [192, 576, 192], 1);  mm_default_7 = None
        getitem_134 = split_with_sizes_default_7[0]
        getitem_135 = split_with_sizes_default_7[1]
        view_704 = torch.ops.aten.reshape.default(getitem_135, [1, 48, 576]);  getitem_135 = None
        view_705 = torch.ops.aten.reshape.default(view_704, [1, 48, -1, 64]);  view_704 = None
        permute_287 = torch.ops.aten.permute.default(view_705, [0, 2, 1, 3]);  view_705 = None
        getitem_136 = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None
        view_707 = torch.ops.aten.reshape.default(getitem_136, [1, 48, 192]);  getitem_136 = None
        view_708 = torch.ops.aten.reshape.default(view_707, [1, 48, -1, 64]);  view_707 = None
        permute_289 = torch.ops.aten.permute.default(view_708, [0, 2, 1, 3]);  view_708 = None
        view_710 = torch.ops.aten.reshape.default(getitem_134, [1, 48, 192]);  getitem_134 = None
        view_711 = torch.ops.aten.reshape.default(view_710, [1, 48, -1, 64]);  view_710 = None
        permute_291 = torch.ops.aten.permute.default(view_711, [0, 2, 1, 3]);  view_711 = None
        mul_239 = torch.ops.aten.mul.Tensor(permute_287, unsqueeze_12)
        slice_108 = torch.ops.aten.slice.Tensor(permute_287, 3, 0, 32)
        slice_109 = torch.ops.aten.slice.Tensor(permute_287, 3, 32, 9223372036854775807);  permute_287 = None
        neg_78 = torch.ops.aten.neg.default(slice_109);  slice_109 = None
        cat_53 = torch.ops.aten.cat.default([neg_78, slice_108], -1);  neg_78 = slice_108 = None
        mul_240 = torch.ops.aten.mul.Tensor(cat_53, unsqueeze_13);  cat_53 = None
        add_186 = torch.ops.aten.add.Tensor(mul_239, mul_240);  mul_239 = mul_240 = None
        mul_241 = torch.ops.aten.mul.Tensor(permute_289, unsqueeze_12)
        slice_110 = torch.ops.aten.slice.Tensor(permute_289, 3, 0, 32)
        slice_111 = torch.ops.aten.slice.Tensor(permute_289, 3, 32, 9223372036854775807);  permute_289 = None
        neg_79 = torch.ops.aten.neg.default(slice_111);  slice_111 = None
        cat_54 = torch.ops.aten.cat.default([neg_79, slice_110], -1);  neg_79 = slice_110 = None
        mul_242 = torch.ops.aten.mul.Tensor(cat_54, unsqueeze_13);  cat_54 = None
        add_187 = torch.ops.aten.add.Tensor(mul_241, mul_242);  mul_241 = mul_242 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(add_187, 2);  add_187 = None
        expand_81 = torch.ops.aten.expand.default(unsqueeze_118, [1, 3, 3, 48, 64]);  unsqueeze_118 = None
        clone_54 = torch.ops.aten.clone.default(expand_81, memory_format = torch.contiguous_format);  expand_81 = None
        view_712 = torch.ops.aten.reshape.default(clone_54, [1, 9, 48, 64]);  clone_54 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(permute_291, 2);  permute_291 = None
        expand_82 = torch.ops.aten.expand.default(unsqueeze_119, [1, 3, 3, 48, 64]);  unsqueeze_119 = None
        clone_55 = torch.ops.aten.clone.default(expand_82, memory_format = torch.contiguous_format);  expand_82 = None
        view_713 = torch.ops.aten.reshape.default(clone_55, [1, 9, 48, 64]);  clone_55 = None
        _scaled_dot_product_efficient_attention_26 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_186, view_712, view_713, expand_5, False, scale = 0.125);  add_186 = view_712 = view_713 = None
        getitem_104 = _scaled_dot_product_efficient_attention_26[0];  _scaled_dot_product_efficient_attention_26 = None
        permute_292 = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_715 = torch.ops.aten.reshape.default(permute_292, [1, 48, -1]);  permute_292 = None
        permute_293 = self._frozen_param458
        view_716 = torch.ops.aten.reshape.default(view_715, [48, 576]);  view_715 = None
        mm_185 = torch.ops.aten.mm.default(view_716, permute_293);  view_716 = permute_293 = None
        view_718 = torch.ops.aten.reshape.default(view_702, [48, 576]);  view_702 = None
        add_188 = torch.ops.aten.add.Tensor(view_718, mm_185);  view_718 = mm_185 = None
        view_720 = torch.ops.aten.reshape.default(add_188, [1, 48, 576]);  add_188 = None
        pow_54 = torch.ops.aten.pow.Tensor_Scalar(view_720, 2)
        mean_53 = torch.ops.aten.mean.dim(pow_54, [-1], True);  pow_54 = None
        add_189 = torch.ops.aten.add.Tensor(mean_53, 1e-05);  mean_53 = None
        rsqrt_53 = torch.ops.aten.rsqrt.default(add_189);  add_189 = None
        mul_243 = torch.ops.aten.mul.Tensor(view_720, rsqrt_53);  rsqrt_53 = None
        mul_244 = torch.ops.aten.mul.Tensor(arg240_1, mul_243);  arg240_1 = mul_243 = None
        view_721 = torch.ops.aten.reshape.default(mul_244, [48, 576]);  mul_244 = None
        cat_default_6 = self._frozen_param537
        mm_default_6 = torch.ops.aten.mm.default(view_721, cat_default_6);  view_721 = cat_default_6 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(mm_default_6, [1536, 1536], 1);  mm_default_6 = None
        getitem_132 = split_with_sizes_default_6[0]
        getitem_133 = split_with_sizes_default_6[1];  split_with_sizes_default_6 = None
        view_722 = torch.ops.aten.reshape.default(getitem_133, [1, 48, 1536]);  getitem_133 = None
        neg_80 = torch.ops.aten.neg.default(view_722)
        exp_26 = torch.ops.aten.exp.default(neg_80);  neg_80 = None
        add_190 = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26 = torch.ops.aten.div.Tensor(view_722, add_190);  view_722 = add_190 = None
        view_724 = torch.ops.aten.reshape.default(getitem_132, [1, 48, 1536]);  getitem_132 = None
        mul_245 = torch.ops.aten.mul.Tensor(div_26, view_724);  div_26 = view_724 = None
        permute_296 = self._frozen_param461
        view_725 = torch.ops.aten.reshape.default(mul_245, [48, 1536]);  mul_245 = None
        mm_188 = torch.ops.aten.mm.default(view_725, permute_296);  view_725 = permute_296 = None
        view_727 = torch.ops.aten.reshape.default(view_720, [48, 576]);  view_720 = None
        add_191 = torch.ops.aten.add.Tensor(view_727, mm_188);  view_727 = mm_188 = None
        view_729 = torch.ops.aten.reshape.default(add_191, [1, 48, 576]);  add_191 = None
        pow_55 = torch.ops.aten.pow.Tensor_Scalar(view_729, 2)
        mean_54 = torch.ops.aten.mean.dim(pow_55, [-1], True);  pow_55 = None
        add_192 = torch.ops.aten.add.Tensor(mean_54, 1e-05);  mean_54 = None
        rsqrt_54 = torch.ops.aten.rsqrt.default(add_192);  add_192 = None
        mul_246 = torch.ops.aten.mul.Tensor(view_729, rsqrt_54);  rsqrt_54 = None
        mul_247 = torch.ops.aten.mul.Tensor(arg244_1, mul_246);  arg244_1 = mul_246 = None
        view_730 = torch.ops.aten.reshape.default(mul_247, [48, 576]);  mul_247 = None
        cat_default_5 = self._frozen_param538
        mm_default_5 = torch.ops.aten.mm.default(view_730, cat_default_5);  view_730 = cat_default_5 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(mm_default_5, [192, 576, 192], 1);  mm_default_5 = None
        getitem_129 = split_with_sizes_default_5[0]
        getitem_130 = split_with_sizes_default_5[1]
        view_731 = torch.ops.aten.reshape.default(getitem_130, [1, 48, 576]);  getitem_130 = None
        view_732 = torch.ops.aten.reshape.default(view_731, [1, 48, -1, 64]);  view_731 = None
        permute_298 = torch.ops.aten.permute.default(view_732, [0, 2, 1, 3]);  view_732 = None
        getitem_131 = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None
        view_734 = torch.ops.aten.reshape.default(getitem_131, [1, 48, 192]);  getitem_131 = None
        view_735 = torch.ops.aten.reshape.default(view_734, [1, 48, -1, 64]);  view_734 = None
        permute_300 = torch.ops.aten.permute.default(view_735, [0, 2, 1, 3]);  view_735 = None
        view_737 = torch.ops.aten.reshape.default(getitem_129, [1, 48, 192]);  getitem_129 = None
        view_738 = torch.ops.aten.reshape.default(view_737, [1, 48, -1, 64]);  view_737 = None
        permute_302 = torch.ops.aten.permute.default(view_738, [0, 2, 1, 3]);  view_738 = None
        mul_248 = torch.ops.aten.mul.Tensor(permute_298, unsqueeze_12)
        slice_112 = torch.ops.aten.slice.Tensor(permute_298, 3, 0, 32)
        slice_113 = torch.ops.aten.slice.Tensor(permute_298, 3, 32, 9223372036854775807);  permute_298 = None
        neg_81 = torch.ops.aten.neg.default(slice_113);  slice_113 = None
        cat_55 = torch.ops.aten.cat.default([neg_81, slice_112], -1);  neg_81 = slice_112 = None
        mul_249 = torch.ops.aten.mul.Tensor(cat_55, unsqueeze_13);  cat_55 = None
        add_193 = torch.ops.aten.add.Tensor(mul_248, mul_249);  mul_248 = mul_249 = None
        mul_250 = torch.ops.aten.mul.Tensor(permute_300, unsqueeze_12)
        slice_114 = torch.ops.aten.slice.Tensor(permute_300, 3, 0, 32)
        slice_115 = torch.ops.aten.slice.Tensor(permute_300, 3, 32, 9223372036854775807);  permute_300 = None
        neg_82 = torch.ops.aten.neg.default(slice_115);  slice_115 = None
        cat_56 = torch.ops.aten.cat.default([neg_82, slice_114], -1);  neg_82 = slice_114 = None
        mul_251 = torch.ops.aten.mul.Tensor(cat_56, unsqueeze_13);  cat_56 = None
        add_194 = torch.ops.aten.add.Tensor(mul_250, mul_251);  mul_250 = mul_251 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(add_194, 2);  add_194 = None
        expand_84 = torch.ops.aten.expand.default(unsqueeze_122, [1, 3, 3, 48, 64]);  unsqueeze_122 = None
        clone_56 = torch.ops.aten.clone.default(expand_84, memory_format = torch.contiguous_format);  expand_84 = None
        view_739 = torch.ops.aten.reshape.default(clone_56, [1, 9, 48, 64]);  clone_56 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(permute_302, 2);  permute_302 = None
        expand_85 = torch.ops.aten.expand.default(unsqueeze_123, [1, 3, 3, 48, 64]);  unsqueeze_123 = None
        clone_57 = torch.ops.aten.clone.default(expand_85, memory_format = torch.contiguous_format);  expand_85 = None
        view_740 = torch.ops.aten.reshape.default(clone_57, [1, 9, 48, 64]);  clone_57 = None
        _scaled_dot_product_efficient_attention_27 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_193, view_739, view_740, expand_5, False, scale = 0.125);  add_193 = view_739 = view_740 = None
        getitem_108 = _scaled_dot_product_efficient_attention_27[0];  _scaled_dot_product_efficient_attention_27 = None
        permute_303 = torch.ops.aten.permute.default(getitem_108, [0, 2, 1, 3]);  getitem_108 = None
        view_742 = torch.ops.aten.reshape.default(permute_303, [1, 48, -1]);  permute_303 = None
        permute_304 = self._frozen_param465
        view_743 = torch.ops.aten.reshape.default(view_742, [48, 576]);  view_742 = None
        mm_192 = torch.ops.aten.mm.default(view_743, permute_304);  view_743 = permute_304 = None
        view_745 = torch.ops.aten.reshape.default(view_729, [48, 576]);  view_729 = None
        add_195 = torch.ops.aten.add.Tensor(view_745, mm_192);  view_745 = mm_192 = None
        view_747 = torch.ops.aten.reshape.default(add_195, [1, 48, 576]);  add_195 = None
        pow_56 = torch.ops.aten.pow.Tensor_Scalar(view_747, 2)
        mean_55 = torch.ops.aten.mean.dim(pow_56, [-1], True);  pow_56 = None
        add_196 = torch.ops.aten.add.Tensor(mean_55, 1e-05);  mean_55 = None
        rsqrt_55 = torch.ops.aten.rsqrt.default(add_196);  add_196 = None
        mul_252 = torch.ops.aten.mul.Tensor(view_747, rsqrt_55);  rsqrt_55 = None
        mul_253 = torch.ops.aten.mul.Tensor(arg249_1, mul_252);  arg249_1 = mul_252 = None
        view_748 = torch.ops.aten.reshape.default(mul_253, [48, 576]);  mul_253 = None
        cat_default_4 = self._frozen_param539
        mm_default_4 = torch.ops.aten.mm.default(view_748, cat_default_4);  view_748 = cat_default_4 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(mm_default_4, [1536, 1536], 1);  mm_default_4 = None
        getitem_127 = split_with_sizes_default_4[0]
        getitem_128 = split_with_sizes_default_4[1];  split_with_sizes_default_4 = None
        view_749 = torch.ops.aten.reshape.default(getitem_128, [1, 48, 1536]);  getitem_128 = None
        neg_83 = torch.ops.aten.neg.default(view_749)
        exp_27 = torch.ops.aten.exp.default(neg_83);  neg_83 = None
        add_197 = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27 = torch.ops.aten.div.Tensor(view_749, add_197);  view_749 = add_197 = None
        view_751 = torch.ops.aten.reshape.default(getitem_127, [1, 48, 1536]);  getitem_127 = None
        mul_254 = torch.ops.aten.mul.Tensor(div_27, view_751);  div_27 = view_751 = None
        permute_307 = self._frozen_param468
        view_752 = torch.ops.aten.reshape.default(mul_254, [48, 1536]);  mul_254 = None
        mm_195 = torch.ops.aten.mm.default(view_752, permute_307);  view_752 = permute_307 = None
        view_754 = torch.ops.aten.reshape.default(view_747, [48, 576]);  view_747 = None
        add_198 = torch.ops.aten.add.Tensor(view_754, mm_195);  view_754 = mm_195 = None
        view_756 = torch.ops.aten.reshape.default(add_198, [1, 48, 576]);  add_198 = None
        pow_57 = torch.ops.aten.pow.Tensor_Scalar(view_756, 2)
        mean_56 = torch.ops.aten.mean.dim(pow_57, [-1], True);  pow_57 = None
        add_199 = torch.ops.aten.add.Tensor(mean_56, 1e-05);  mean_56 = None
        rsqrt_56 = torch.ops.aten.rsqrt.default(add_199);  add_199 = None
        mul_255 = torch.ops.aten.mul.Tensor(view_756, rsqrt_56);  rsqrt_56 = None
        mul_256 = torch.ops.aten.mul.Tensor(arg253_1, mul_255);  arg253_1 = mul_255 = None
        view_757 = torch.ops.aten.reshape.default(mul_256, [48, 576]);  mul_256 = None
        cat_default_3 = self._frozen_param540
        mm_default_3 = torch.ops.aten.mm.default(view_757, cat_default_3);  view_757 = cat_default_3 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(mm_default_3, [192, 576, 192], 1);  mm_default_3 = None
        getitem_124 = split_with_sizes_default_3[0]
        getitem_125 = split_with_sizes_default_3[1]
        view_758 = torch.ops.aten.reshape.default(getitem_125, [1, 48, 576]);  getitem_125 = None
        view_759 = torch.ops.aten.reshape.default(view_758, [1, 48, -1, 64]);  view_758 = None
        permute_309 = torch.ops.aten.permute.default(view_759, [0, 2, 1, 3]);  view_759 = None
        getitem_126 = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None
        view_761 = torch.ops.aten.reshape.default(getitem_126, [1, 48, 192]);  getitem_126 = None
        view_762 = torch.ops.aten.reshape.default(view_761, [1, 48, -1, 64]);  view_761 = None
        permute_311 = torch.ops.aten.permute.default(view_762, [0, 2, 1, 3]);  view_762 = None
        view_764 = torch.ops.aten.reshape.default(getitem_124, [1, 48, 192]);  getitem_124 = None
        view_765 = torch.ops.aten.reshape.default(view_764, [1, 48, -1, 64]);  view_764 = None
        permute_313 = torch.ops.aten.permute.default(view_765, [0, 2, 1, 3]);  view_765 = None
        mul_257 = torch.ops.aten.mul.Tensor(permute_309, unsqueeze_12)
        slice_116 = torch.ops.aten.slice.Tensor(permute_309, 3, 0, 32)
        slice_117 = torch.ops.aten.slice.Tensor(permute_309, 3, 32, 9223372036854775807);  permute_309 = None
        neg_84 = torch.ops.aten.neg.default(slice_117);  slice_117 = None
        cat_57 = torch.ops.aten.cat.default([neg_84, slice_116], -1);  neg_84 = slice_116 = None
        mul_258 = torch.ops.aten.mul.Tensor(cat_57, unsqueeze_13);  cat_57 = None
        add_200 = torch.ops.aten.add.Tensor(mul_257, mul_258);  mul_257 = mul_258 = None
        mul_259 = torch.ops.aten.mul.Tensor(permute_311, unsqueeze_12)
        slice_118 = torch.ops.aten.slice.Tensor(permute_311, 3, 0, 32)
        slice_119 = torch.ops.aten.slice.Tensor(permute_311, 3, 32, 9223372036854775807);  permute_311 = None
        neg_85 = torch.ops.aten.neg.default(slice_119);  slice_119 = None
        cat_58 = torch.ops.aten.cat.default([neg_85, slice_118], -1);  neg_85 = slice_118 = None
        mul_260 = torch.ops.aten.mul.Tensor(cat_58, unsqueeze_13);  cat_58 = None
        add_201 = torch.ops.aten.add.Tensor(mul_259, mul_260);  mul_259 = mul_260 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(add_201, 2);  add_201 = None
        expand_87 = torch.ops.aten.expand.default(unsqueeze_126, [1, 3, 3, 48, 64]);  unsqueeze_126 = None
        clone_58 = torch.ops.aten.clone.default(expand_87, memory_format = torch.contiguous_format);  expand_87 = None
        view_766 = torch.ops.aten.reshape.default(clone_58, [1, 9, 48, 64]);  clone_58 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(permute_313, 2);  permute_313 = None
        expand_88 = torch.ops.aten.expand.default(unsqueeze_127, [1, 3, 3, 48, 64]);  unsqueeze_127 = None
        clone_59 = torch.ops.aten.clone.default(expand_88, memory_format = torch.contiguous_format);  expand_88 = None
        view_767 = torch.ops.aten.reshape.default(clone_59, [1, 9, 48, 64]);  clone_59 = None
        _scaled_dot_product_efficient_attention_28 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_200, view_766, view_767, expand_5, False, scale = 0.125);  add_200 = view_766 = view_767 = None
        getitem_112 = _scaled_dot_product_efficient_attention_28[0];  _scaled_dot_product_efficient_attention_28 = None
        permute_314 = torch.ops.aten.permute.default(getitem_112, [0, 2, 1, 3]);  getitem_112 = None
        view_769 = torch.ops.aten.reshape.default(permute_314, [1, 48, -1]);  permute_314 = None
        permute_315 = self._frozen_param472
        view_770 = torch.ops.aten.reshape.default(view_769, [48, 576]);  view_769 = None
        mm_199 = torch.ops.aten.mm.default(view_770, permute_315);  view_770 = permute_315 = None
        view_772 = torch.ops.aten.reshape.default(view_756, [48, 576]);  view_756 = None
        add_202 = torch.ops.aten.add.Tensor(view_772, mm_199);  view_772 = mm_199 = None
        view_774 = torch.ops.aten.reshape.default(add_202, [1, 48, 576]);  add_202 = None
        pow_58 = torch.ops.aten.pow.Tensor_Scalar(view_774, 2)
        mean_57 = torch.ops.aten.mean.dim(pow_58, [-1], True);  pow_58 = None
        add_203 = torch.ops.aten.add.Tensor(mean_57, 1e-05);  mean_57 = None
        rsqrt_57 = torch.ops.aten.rsqrt.default(add_203);  add_203 = None
        mul_261 = torch.ops.aten.mul.Tensor(view_774, rsqrt_57);  rsqrt_57 = None
        mul_262 = torch.ops.aten.mul.Tensor(arg258_1, mul_261);  arg258_1 = mul_261 = None
        view_775 = torch.ops.aten.reshape.default(mul_262, [48, 576]);  mul_262 = None
        cat_default_2 = self._frozen_param541
        mm_default_2 = torch.ops.aten.mm.default(view_775, cat_default_2);  view_775 = cat_default_2 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(mm_default_2, [1536, 1536], 1);  mm_default_2 = None
        getitem_122 = split_with_sizes_default_2[0]
        getitem_123 = split_with_sizes_default_2[1];  split_with_sizes_default_2 = None
        view_776 = torch.ops.aten.reshape.default(getitem_123, [1, 48, 1536]);  getitem_123 = None
        neg_86 = torch.ops.aten.neg.default(view_776)
        exp_28 = torch.ops.aten.exp.default(neg_86);  neg_86 = None
        add_204 = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28 = torch.ops.aten.div.Tensor(view_776, add_204);  view_776 = add_204 = None
        view_778 = torch.ops.aten.reshape.default(getitem_122, [1, 48, 1536]);  getitem_122 = None
        mul_263 = torch.ops.aten.mul.Tensor(div_28, view_778);  div_28 = view_778 = None
        permute_318 = self._frozen_param475
        view_779 = torch.ops.aten.reshape.default(mul_263, [48, 1536]);  mul_263 = None
        mm_202 = torch.ops.aten.mm.default(view_779, permute_318);  view_779 = permute_318 = None
        view_781 = torch.ops.aten.reshape.default(view_774, [48, 576]);  view_774 = None
        add_205 = torch.ops.aten.add.Tensor(view_781, mm_202);  view_781 = mm_202 = None
        view_783 = torch.ops.aten.reshape.default(add_205, [1, 48, 576]);  add_205 = None
        pow_59 = torch.ops.aten.pow.Tensor_Scalar(view_783, 2)
        mean_58 = torch.ops.aten.mean.dim(pow_59, [-1], True);  pow_59 = None
        add_206 = torch.ops.aten.add.Tensor(mean_58, 1e-05);  mean_58 = None
        rsqrt_58 = torch.ops.aten.rsqrt.default(add_206);  add_206 = None
        mul_264 = torch.ops.aten.mul.Tensor(view_783, rsqrt_58);  rsqrt_58 = None
        mul_265 = torch.ops.aten.mul.Tensor(arg262_1, mul_264);  arg262_1 = mul_264 = None
        view_784 = torch.ops.aten.reshape.default(mul_265, [48, 576]);  mul_265 = None
        cat_default_1 = self._frozen_param542
        mm_default_1 = torch.ops.aten.mm.default(view_784, cat_default_1);  view_784 = cat_default_1 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(mm_default_1, [192, 576, 192], 1);  mm_default_1 = None
        getitem_119 = split_with_sizes_default_1[0]
        getitem_120 = split_with_sizes_default_1[1]
        view_785 = torch.ops.aten.reshape.default(getitem_120, [1, 48, 576]);  getitem_120 = None
        view_786 = torch.ops.aten.reshape.default(view_785, [1, 48, -1, 64]);  view_785 = None
        permute_320 = torch.ops.aten.permute.default(view_786, [0, 2, 1, 3]);  view_786 = None
        getitem_121 = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None
        view_788 = torch.ops.aten.reshape.default(getitem_121, [1, 48, 192]);  getitem_121 = None
        view_789 = torch.ops.aten.reshape.default(view_788, [1, 48, -1, 64]);  view_788 = None
        permute_322 = torch.ops.aten.permute.default(view_789, [0, 2, 1, 3]);  view_789 = None
        view_791 = torch.ops.aten.reshape.default(getitem_119, [1, 48, 192]);  getitem_119 = None
        view_792 = torch.ops.aten.reshape.default(view_791, [1, 48, -1, 64]);  view_791 = None
        permute_324 = torch.ops.aten.permute.default(view_792, [0, 2, 1, 3]);  view_792 = None
        mul_266 = torch.ops.aten.mul.Tensor(permute_320, unsqueeze_12)
        slice_120 = torch.ops.aten.slice.Tensor(permute_320, 3, 0, 32)
        slice_121 = torch.ops.aten.slice.Tensor(permute_320, 3, 32, 9223372036854775807);  permute_320 = None
        neg_87 = torch.ops.aten.neg.default(slice_121);  slice_121 = None
        cat_59 = torch.ops.aten.cat.default([neg_87, slice_120], -1);  neg_87 = slice_120 = None
        mul_267 = torch.ops.aten.mul.Tensor(cat_59, unsqueeze_13);  cat_59 = None
        add_207 = torch.ops.aten.add.Tensor(mul_266, mul_267);  mul_266 = mul_267 = None
        mul_268 = torch.ops.aten.mul.Tensor(permute_322, unsqueeze_12);  unsqueeze_12 = None
        slice_122 = torch.ops.aten.slice.Tensor(permute_322, 3, 0, 32)
        slice_123 = torch.ops.aten.slice.Tensor(permute_322, 3, 32, 9223372036854775807);  permute_322 = None
        neg_88 = torch.ops.aten.neg.default(slice_123);  slice_123 = None
        cat_60 = torch.ops.aten.cat.default([neg_88, slice_122], -1);  neg_88 = slice_122 = None
        mul_269 = torch.ops.aten.mul.Tensor(cat_60, unsqueeze_13);  cat_60 = unsqueeze_13 = None
        add_208 = torch.ops.aten.add.Tensor(mul_268, mul_269);  mul_268 = mul_269 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(add_208, 2);  add_208 = None
        expand_90 = torch.ops.aten.expand.default(unsqueeze_130, [1, 3, 3, 48, 64]);  unsqueeze_130 = None
        clone_60 = torch.ops.aten.clone.default(expand_90, memory_format = torch.contiguous_format);  expand_90 = None
        view_793 = torch.ops.aten.reshape.default(clone_60, [1, 9, 48, 64]);  clone_60 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(permute_324, 2);  permute_324 = None
        expand_91 = torch.ops.aten.expand.default(unsqueeze_131, [1, 3, 3, 48, 64]);  unsqueeze_131 = None
        clone_61 = torch.ops.aten.clone.default(expand_91, memory_format = torch.contiguous_format);  expand_91 = None
        view_794 = torch.ops.aten.reshape.default(clone_61, [1, 9, 48, 64]);  clone_61 = None
        _scaled_dot_product_efficient_attention_29 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_207, view_793, view_794, expand_5, False, scale = 0.125);  add_207 = view_793 = view_794 = expand_5 = None
        getitem_116 = _scaled_dot_product_efficient_attention_29[0];  _scaled_dot_product_efficient_attention_29 = None
        permute_325 = torch.ops.aten.permute.default(getitem_116, [0, 2, 1, 3]);  getitem_116 = None
        view_796 = torch.ops.aten.reshape.default(permute_325, [1, 48, -1]);  permute_325 = None
        permute_326 = self._frozen_param479
        view_797 = torch.ops.aten.reshape.default(view_796, [48, 576]);  view_796 = None
        mm_206 = torch.ops.aten.mm.default(view_797, permute_326);  view_797 = permute_326 = None
        view_799 = torch.ops.aten.reshape.default(view_783, [48, 576]);  view_783 = None
        add_209 = torch.ops.aten.add.Tensor(view_799, mm_206);  view_799 = mm_206 = None
        view_801 = torch.ops.aten.reshape.default(add_209, [1, 48, 576]);  add_209 = None
        pow_60 = torch.ops.aten.pow.Tensor_Scalar(view_801, 2)
        mean_59 = torch.ops.aten.mean.dim(pow_60, [-1], True);  pow_60 = None
        add_210 = torch.ops.aten.add.Tensor(mean_59, 1e-05);  mean_59 = None
        rsqrt_59 = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        mul_270 = torch.ops.aten.mul.Tensor(view_801, rsqrt_59);  rsqrt_59 = None
        mul_271 = torch.ops.aten.mul.Tensor(arg267_1, mul_270);  arg267_1 = mul_270 = None
        view_802 = torch.ops.aten.reshape.default(mul_271, [48, 576]);  mul_271 = None
        cat_default = self._frozen_param543
        mm_default = torch.ops.aten.mm.default(view_802, cat_default);  view_802 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(mm_default, [1536, 1536], 1);  mm_default = None
        getitem_117 = split_with_sizes_default[0]
        getitem_118 = split_with_sizes_default[1];  split_with_sizes_default = None
        view_803 = torch.ops.aten.reshape.default(getitem_118, [1, 48, 1536]);  getitem_118 = None
        neg_89 = torch.ops.aten.neg.default(view_803)
        exp_29 = torch.ops.aten.exp.default(neg_89);  neg_89 = None
        add_211 = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29 = torch.ops.aten.div.Tensor(view_803, add_211);  view_803 = add_211 = None
        view_805 = torch.ops.aten.reshape.default(getitem_117, [1, 48, 1536]);  getitem_117 = None
        mul_272 = torch.ops.aten.mul.Tensor(div_29, view_805);  div_29 = view_805 = None
        permute_329 = self._frozen_param482
        view_806 = torch.ops.aten.reshape.default(mul_272, [48, 1536]);  mul_272 = None
        mm_209 = torch.ops.aten.mm.default(view_806, permute_329);  view_806 = permute_329 = None
        view_808 = torch.ops.aten.reshape.default(view_801, [48, 576]);  view_801 = None
        add_212 = torch.ops.aten.add.Tensor(view_808, mm_209);  view_808 = mm_209 = None
        view_810 = torch.ops.aten.reshape.default(add_212, [1, 48, 576]);  add_212 = None
        pow_61 = torch.ops.aten.pow.Tensor_Scalar(view_810, 2)
        mean_60 = torch.ops.aten.mean.dim(pow_61, [-1], True);  pow_61 = None
        add_213 = torch.ops.aten.add.Tensor(mean_60, 1e-05);  mean_60 = None
        rsqrt_60 = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        mul_273 = torch.ops.aten.mul.Tensor(view_810, rsqrt_60);  view_810 = rsqrt_60 = None
        mul_274 = torch.ops.aten.mul.Tensor(arg271_1, mul_273);  arg271_1 = mul_273 = None
        permute_330 = self._frozen_param483
        view_811 = torch.ops.aten.reshape.default(mul_274, [48, 576]);  mul_274 = None
        mm_210 = torch.ops.aten.mm.default(view_811, permute_330);  view_811 = permute_330 = None
        view_812 = torch.ops.aten.reshape.default(mm_210, [1, 48, 49152]);  mm_210 = None
        return (view_812,)

def load_args(reader):
    buf0 = reader.storage(None, 384, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (1, 48), dtype=torch.int64, is_leaf=True)  # arg273_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)
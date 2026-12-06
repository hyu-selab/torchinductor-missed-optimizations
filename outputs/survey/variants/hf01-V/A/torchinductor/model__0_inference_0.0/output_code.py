# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (50304, 2048) (2048, 1) 7dc8b6bc6870
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b805f0
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bc7650
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b2bdd0
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80350
_frozen_param7 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80290
_frozen_param8 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b802f0
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819b80470
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b804d0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2bf50
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80830
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b2b9b0
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2bcb0
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2bb90
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2bbf0
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819b2b8f0
_frozen_param24 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2be90
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8a690
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2b6b0
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b2b650
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8ca026d50
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8b1d0
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2b830
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8ca07c530
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8a630
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8ab10
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2b770
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6c8a9f0
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8a870
_frozen_param43 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8aa50
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b2b5f0
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6c8a930
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8aab0
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8af90
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8a7b0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6c8ac90
_frozen_param54 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80a70
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b809b0
_frozen_param56 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80a10
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6c8adb0
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8af30
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8b410
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8ac30
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b80f50
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8ca0da5d0
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b810d0
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81130
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819b80dd0
_frozen_param72 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c8b3b0
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80bf0
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80c50
_frozen_param76 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b812b0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81670
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81430
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b814f0
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8ca0dbb90
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b80b30
_frozen_param85 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81850
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81370
_frozen_param88 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b81250
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81d90
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81a30
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81b50
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819b81c10
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b817f0
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348170
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b81a90
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819b821b0
_frozen_param102 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63480b0
_frozen_param103 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b826f0
_frozen_param104 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b82690
_frozen_param106 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819b82330
_frozen_param108 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348110
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63485f0
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b82630
_frozen_param112 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b63484d0
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348350
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348530
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819b82570
_frozen_param118 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6348410
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348590
_frozen_param121 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348a70
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348290
_frozen_param124 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6348950
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63487d0
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63489b0
_frozen_param128 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63481d0
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6348890
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348a10
_frozen_param133 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348ef0
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348710
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6348dd0
_frozen_param138 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348c50
_frozen_param139 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348e30
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348650
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6348d10
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348e90
_frozen_param145 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6349370
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6348b90
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6349250
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63490d0
_frozen_param151 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b63492b0
_frozen_param152 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6349130
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6349190
_frozen_param156 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6349310
_frozen_param157 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc1d0
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc290
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b63494f0
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc710
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc2f0
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc350
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bcc4d0
_frozen_param168 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6349790
_frozen_param169 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc8f0
_frozen_param170 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc410
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6349910
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bccdd0
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcca10
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bccb90
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bccc50
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcc890
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd070
_frozen_param182 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bccad0
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bccf50
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd490
_frozen_param187 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd0d0
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd250
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bcd310
_frozen_param192 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd010
_frozen_param193 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd6d0
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8ca192b10
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bcd910
_frozen_param198 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdd90
_frozen_param199 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdcd0
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdd30
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bcd9d0
_frozen_param204 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd670
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd730
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdb50
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bcdeb0
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce210
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdfd0
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce090
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8ca1929f0
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcd7f0
_frozen_param217 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce3f0
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcdf10
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bcddf0
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce8d0
_frozen_param223 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce510
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce690
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bce750
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce390
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bceab0
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bce5d0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bce570
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcef90
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcebd0
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bced50
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bcee10
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcea50
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf170
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcec90
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bcec30
_frozen_param246 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf650
_frozen_param247 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf290
_frozen_param248 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf410
_frozen_param250 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc819bcf4d0
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf110
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c01370
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf350
_frozen_param256 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc819bcf590
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6cf5c10
_frozen_param259 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c00890
_frozen_param260 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcf710
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b79df710
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c00d70
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bbc8f0
_frozen_param266 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcfa10
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6d5b350
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6d5a570
_frozen_param271 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6d5b710
_frozen_param272 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc819bcfdd0
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6d5ad50
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bbc110
_frozen_param277 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bc6330
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6d59cd0
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (6144,) (1,) 7dc8b6bc48f0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bbeab0
_frozen_param283 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bc5010
_frozen_param284 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6c01af0
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (8192,) (1,) 7dc8b6bbf6b0
_frozen_param288 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bc58b0
_frozen_param289 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bc6e10
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7dc8b6bbdcd0
_frozen_param292 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1bcb750
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc81c1300d0
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc7ff2e2d50
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a04750
_frozen_param296 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a04850
_frozen_param297 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a04550
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a04050
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a045d0
_frozen_param300 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a044d0
_frozen_param301 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a04250
_frozen_param302 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a048d0
_frozen_param303 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a049d0
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a04950
_frozen_param305 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a04a50
_frozen_param306 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a04ad0
_frozen_param307 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a04bd0
_frozen_param308 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a04b50
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a04c50
_frozen_param310 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a04cd0
_frozen_param311 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a04dd0
_frozen_param312 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a04d50
_frozen_param313 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a04e50
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a04ed0
_frozen_param315 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a04fd0
_frozen_param316 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a04f50
_frozen_param317 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05050
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a050d0
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a051d0
_frozen_param320 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05150
_frozen_param321 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05250
_frozen_param322 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a052d0
_frozen_param323 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a053d0
_frozen_param324 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05350
_frozen_param325 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05450
_frozen_param326 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a054d0
_frozen_param327 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a055d0
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05550
_frozen_param329 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05650
_frozen_param330 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a056d0
_frozen_param331 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a057d0
_frozen_param332 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05750
_frozen_param333 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05850
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a058d0
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a059d0
_frozen_param336 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05950
_frozen_param337 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05a50
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a05ad0
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a05bd0
_frozen_param340 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05b50
_frozen_param341 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05c50
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a05cd0
_frozen_param343 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a05dd0
_frozen_param344 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05d50
_frozen_param345 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a05e50
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a05ed0
_frozen_param347 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a05fd0
_frozen_param348 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a05f50
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06050
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a060d0
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a061d0
_frozen_param352 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06150
_frozen_param353 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06250
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a062d0
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a063d0
_frozen_param356 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06350
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06450
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a064d0
_frozen_param359 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a065d0
_frozen_param360 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06550
_frozen_param361 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06650
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a066d0
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a067d0
_frozen_param364 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06750
_frozen_param365 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06850
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a068d0
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a069d0
_frozen_param368 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06950
_frozen_param369 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06a50
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a06ad0
_frozen_param371 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a06bd0
_frozen_param372 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06b50
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06c50
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a06cd0
_frozen_param375 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a06dd0
_frozen_param376 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06d50
_frozen_param377 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a06e50
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a06ed0
_frozen_param379 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a06fd0
_frozen_param380 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a06f50
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a07050
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a070d0
_frozen_param383 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a071d0
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (2048, 6144) (1, 2048) 7dc8a1a07150
_frozen_param385 = None  # device(type='cuda', index=0) torch.float32 (2048, 2048) (1, 2048) 7dc8a1a07250
_frozen_param386 = None  # device(type='cuda', index=0) torch.float32 (2048, 8192) (1, 2048) 7dc8a1a072d0
_frozen_param387 = None  # device(type='cuda', index=0) torch.float32 (8192, 2048) (1, 8192) 7dc8a1a073d0
_frozen_param388 = None  # device(type='cuda', index=0) torch.float32 (2048, 50304) (1, 2048) 7dc8a1a07350


# kernel path: /workspace/work/survey/cache/rr/crrfxolm5pegpbhl4fb4dwrphgme7o67f6x7zft4yyw6bdzmcrhq.py
# Topologically Sorted Source Nodes: [inputs_embeds, attention_layernorm_out], Original ATen: [aten.embedding, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attention_layernorm_out => add_3, add_4, mul_5, mul_6, rsqrt, sub_3, var_mean
#   inputs_embeds => embedding
# Graph fragment:
#   %arg292_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg292_1]
#   %_frozen_param0 : Tensor "f32[50304, 2048][2048, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param1 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %_frozen_param2 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %embedding : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg292_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%embedding, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %arg1_1), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %arg2_1), kwargs = {})
#   return %getitem_1,%buf1,%add_4
triton_red_fused_embedding_native_layer_norm_0 = async_compile.triton('triton_red_fused_embedding_native_layer_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_embedding_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 1064960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_embedding_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp4_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
        tmp2 = tl.load(in_ptr1 + (r0_1 + 2048*tmp0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp4_mean_next, tmp4_m2_next, tmp4_weight_next = triton_helpers.welford_reduce(
            tmp3, tmp4_mean, tmp4_m2, tmp4_weight, roffset == 0
        )
        tmp4_mean = tl.where(r0_mask & xmask, tmp4_mean_next, tmp4_mean)
        tmp4_m2 = tl.where(r0_mask & xmask, tmp4_m2_next, tmp4_m2)
        tmp4_weight = tl.where(r0_mask & xmask, tmp4_weight_next, tmp4_weight)
    tmp5, tmp6, tmp7 = triton_helpers.welford(tmp4_mean, tmp4_m2, tmp4_weight, 1)
    tmp4 = tmp5[:, None]
    tmp8 = tmp6[:, None]
    tmp9 = tmp7[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp19 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp21 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
        tmp11 = tl.load(in_ptr1 + (r0_1 + 2048*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp12 = tmp11 - tmp4
        tmp13 = tl.full([1, 1], 2048.0, tl.float32)
        tmp14 = (tmp8 / tmp13)
        tmp15 = tl.full([1, 1], 1e-05, tl.float32)
        tmp16 = tmp14 + tmp15
        tmp17 = libdevice.rsqrt(tmp16)
        tmp18 = tmp12 * tmp17
        tmp20 = tmp18 * tmp19
        tmp22 = tmp20 + tmp21
        tl.store(out_ptr2 + (r0_1 + 2048*x0), tmp22, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uk/cuk25oczu3sakl4h46bx2h6bpjuiqstd7u7nzdhh42kkqmincu2z.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem_2, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
# Source node to ATen node mapping:
#   first_dummy_value => sub_1
#   getitem_2 => slice_1
#   position_ids => iota_1
#   position_ids_1 => unsqueeze_2
#   position_ids_2 => expand
# Graph fragment:
#   %iota_1 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_2 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   return %sub_1
triton_poi_fused_add_expand_slice_sub_unsqueeze_1 = async_compile.triton('triton_poi_fused_add_expand_slice_sub_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_expand_slice_sub_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_slice_sub_unsqueeze_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], -1, tl.int64)
    tl.store(out_ptr0 + (33*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dq/cdqo4rtw4mqpcyrorcfr3cbrrf3c5sgf4kmme6u7zva7kdr73uux.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem_2, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
# Source node to ATen node mapping:
#   first_dummy_value => sub_1
#   getitem_2 => slice_1
#   position_diff => cat
#   position_ids => iota_1
#   position_ids_1 => unsqueeze_2
#   position_ids_2 => expand
# Graph fragment:
#   %iota_1 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_2 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_1, %expand], -1), kwargs = {})
#   return %buf6
triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2 = async_compile.triton('triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = xindex // 32
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tl.store(out_ptr0 + (x0 + 33*x1), tmp1, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5l/c5lm6j5bj44vjp4oang6dacxiqj43a7islistbbkc6acmy4dlgjo.py
# Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
# Source node to ATen node mapping:
#   ne => ne
#   packed_sequence_mask => cumsum_1
#   position_diff => slice_2, slice_3, sub_2
# Graph fragment:
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0" = PlaceHolder[target=cat]
#   %slice_3 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 1, 33), kwargs = {})
#   %slice_2 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 0, 32), kwargs = {})
#   %sub_2 : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_3, %slice_2), kwargs = {})
#   %ne : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_2, 1), kwargs = {})
#   %cumsum_1 : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cumsum.default](args = (%ne, -1), kwargs = {})
#   return %cumsum_1
triton_per_fused_cumsum_ne_slice_sub_3 = async_compile.triton('triton_per_fused_cumsum_ne_slice_sub_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    tmp0 = arg0_0 + arg1_0
    return tmp0

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cumsum_ne_slice_sub_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cumsum_ne_slice_sub_3(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2
    r0_numel = 32
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + r0_1 + 33*x0), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1 + 33*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 - tmp1
    tmp3 = tl.full([1, 1], 1, tl.int64)
    tmp4 = tmp2 != tmp3
    tmp5 = tmp4.to(tl.int64)
    tmp6 = tmp5.to(tl.int64)
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp8, = tl.associative_scan((tmp7,), 1, _triton_helper_fn_add0)
    tl.store(out_ptr0 + (r0_1 + 32*x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uw/cuw3oj4xxk4jtlly7lnlo772awfkostl3mvbct7dpjgu3skyfel2.py
# Topologically Sorted Source Nodes: [result, position_ids, position_ids_1, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_8, getitem_7, le, result_1, getitem_9, getitem_10, eq, result_2, attention_mask, full_1, causal_mask, lt, base, powers, slopes, getitem_1, bfloat16, cumsum, mul, arange_tensor, alibi, reshape, alibi_1, alibi_2, truediv, causal_mask_1], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.full, aten.scalar_tensor, aten.where, aten.lt, aten.pow, aten._to_copy, aten.cumsum, aten.mul, aten.view, aten.div, aten.masked_fill]
# Source node to ATen node mapping:
#   alibi => mul_1
#   alibi_1 => convert_element_type_1
#   alibi_2 => view_1
#   arange_tensor => unsqueeze
#   attention_mask => expand_2
#   base => full_default_1
#   batch_arange => iota_2
#   batch_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   bfloat16 => convert_element_type
#   causal_mask => full_default_4, where
#   causal_mask_1 => where_1
#   cumsum => expand_default, iota_default, mul_tensor, view_default
#   eq => eq
#   full_1 => full_default_3
#   getitem_1 => unsqueeze_1
#   getitem_10 => index_3
#   getitem_7 => index
#   getitem_8 => index_1
#   getitem_9 => index_2
#   kv_indices => unsqueeze_11
#   le => le
#   lt => lt
#   mul => sub
#   position_ids => iota_1
#   position_ids_1 => unsqueeze_2
#   position_ids_2 => expand
#   powers => iota
#   q_indices => unsqueeze_7, unsqueeze_8
#   reshape => view
#   result => full_default_2
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   slopes => pow_1
#   truediv => div
# Graph fragment:
#   %cumsum_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=cumsum_1]
#   %full_default_2 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_1 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_2 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [2, -1]), kwargs = {})
#   %iota_2 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 1), kwargs = {})
#   %unsqueeze_11 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_5, %unsqueeze_11]), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_5, %unsqueeze_8]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_2, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum_1, [%unsqueeze_5, %unsqueeze_8]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum_1, [%unsqueeze_5, %unsqueeze_11]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_4 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_3, %full_default_4), kwargs = {})
#   %lt : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%where, -1), kwargs = {})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.8408964152537145), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota : Tensor "i32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 1, step: 1, dtype: torch.int32, device: cuda:0, requires_grad: False})
#   %pow_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%full_default_1, %iota), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%pow_1, 1), kwargs = {})
#   %convert_element_type : Tensor "bf16[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_1, torch.bfloat16), kwargs = {})
#   %iota_default : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 1, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %mul_tensor : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%iota_default, 1), kwargs = {})
#   %view_default : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view.default](args = (%mul_tensor, [1, 32]), kwargs = {})
#   %expand_default : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_default, [2, 32]), kwargs = {})
#   %sub : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%expand_default, 1), kwargs = {})
#   %unsqueeze : Tensor "i64[2, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub, 1), kwargs = {})
#   %mul_1 : Tensor "bf16[2, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %unsqueeze), kwargs = {})
#   %view : Tensor "bf16[64, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_1, [64, 1, 32]), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[64, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %view_1 : Tensor "f32[2, 32, 1, 32][1024, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_1, [2, -1, 1, 32]), kwargs = {})
#   %div : Tensor "f32[2, 32, 1, 32][1024, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_1, 8.0), kwargs = {})
#   %where_1 : Tensor "f32[2, 32, 32, 32][32768, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %full_default_4, %div), kwargs = {})
#   return %expand_4
triton_poi_fused__to_copy_add_arange_bitwise_and_cumsum_div_eq_expand_full_index_le_lt_masked_fill_mul_new_ones_pow_scalar_tensor_unsqueeze_view_where_4 = async_compile.triton('triton_poi_fused__to_copy_add_arange_bitwise_and_cumsum_div_eq_expand_full_index_le_lt_masked_fill_mul_new_ones_pow_scalar_tensor_unsqueeze_view_where_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_arange_bitwise_and_cumsum_div_eq_expand_full_index_le_lt_masked_fill_mul_new_ones_pow_scalar_tensor_unsqueeze_view_where_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 525312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_arange_bitwise_and_cumsum_div_eq_expand_full_index_le_lt_masked_fill_mul_new_ones_pow_scalar_tensor_unsqueeze_view_where_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 32)
    x3 = xindex // 32768
    x2 = ((xindex // 1024) % 32)
    x6 = xindex
    tmp7 = tl.load(in_ptr0 + (x1 + 32*x3), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (x0 + 32*x3), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = (x1).to(tl.int64)
    tmp3 = (tmp2).to(tl.int64)
    tmp4 = tmp1 <= tmp3
    tmp5 = tl.full([1], True, tl.int1)
    tmp6 = tmp5 & tmp4
    tmp9 = tmp7 == tmp8
    tmp10 = tmp6 & tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.full([1], -3.4028234663852886e+38, tl.float32)
    tmp13 = tl.where(tmp10, tmp11, tmp12)
    tmp14 = tl.full([1], -1.0, tl.float32)
    tmp15 = tmp13 < tmp14
    tmp16 = tl.full([1], 0.8408964152537145, tl.float32)
    tmp17 = (1 + x2).to(tl.float32)
    tmp18 = (tmp17).to(tl.float32)
    tmp19 = libdevice.pow(tmp16, tmp18)
    tmp20 = tmp19.to(tl.float32)
    tmp21 = (x0).to(tl.float32)
    tmp22 = (tmp21).to(tl.float32)
    tmp23 = tmp20 * tmp22
    tmp24 = tmp23.to(tl.float32)
    tmp25 = tl.full([1], 0.125, tl.float32)
    tmp26 = tmp24 * tmp25
    tmp27 = tl.where(tmp15, tmp12, tmp26)
    tl.store(out_ptr0 + (x6), tmp27, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vx/cvxhcfu4qqjtnkforjg3x2psq7cqs4q5t7ft4schxlbhckc7qlx7.py
# Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   add_3 => add_5
#   attn_output => _scaled_dot_product_efficient_attention
#   fused_qkv => view_5
#   hidden_states => view_4
#   key_states_1 => permute_2
#   query_states_1 => permute_1
#   unbind => unbind
#   unflatten => view_6
#   value_states_1 => permute_3
# Graph fragment:
#   %mm : Tensor "f32[64, 6144][6144, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param4 : Tensor "f32[6144][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %view_4 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 6144]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %arg4_1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 96, 64][196608, 6144, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_5, [2, 32, -1, 64]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 32, 3, 64][196608, 6144, 192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, 32, 3, 64]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -2), kwargs = {})
#   %permute_1 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_2, [0, 2, 1, 3]), kwargs = {})
#   %permute_2 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_3, [0, 2, 1, 3]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_4, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_1, %permute_2, %permute_3, %expand_4, False), kwargs = {scale: 0.125})
#   return %buf10
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1581056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x3 = xindex // 64
    x1 = ((xindex // 64) % 32)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 192*x3), None)
    tmp1 = tl.load(in_ptr1 + (x0 + 192*x1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pd/cpdxhk37oxnlfp5vybjajjiagutapkvuiusdymom6edhkluckp45.py
# Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   add_3 => add_5
#   attn_output => _scaled_dot_product_efficient_attention
#   fused_qkv => view_5
#   hidden_states => view_4
#   key_states_1 => permute_2
#   query_states_1 => permute_1
#   unbind => unbind
#   unflatten => view_6
#   value_states_1 => permute_3
# Graph fragment:
#   %mm : Tensor "f32[64, 6144][6144, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param4 : Tensor "f32[6144][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %view_4 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 6144]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %arg4_1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 96, 64][196608, 6144, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_5, [2, 32, -1, 64]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 32, 3, 64][196608, 6144, 192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, 32, 3, 64]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -2), kwargs = {})
#   %permute_1 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_2, [0, 2, 1, 3]), kwargs = {})
#   %permute_2 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_3, [0, 2, 1, 3]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_4, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_1, %permute_2, %permute_3, %expand_4, False), kwargs = {scale: 0.125})
#   return %buf11
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1581056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x3 = xindex // 64
    x1 = ((xindex // 64) % 32)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (64 + x0 + 192*x3), None)
    tmp1 = tl.load(in_ptr1 + (64 + x0 + 192*x1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sw/cswautgvgeamxlzth4nsaaqltwyhk3fsrnaupn6aoskk7qkeloza.py
# Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   add_3 => add_5
#   attn_output => _scaled_dot_product_efficient_attention
#   fused_qkv => view_5
#   hidden_states => view_4
#   key_states_1 => permute_2
#   query_states_1 => permute_1
#   unbind => unbind
#   unflatten => view_6
#   value_states_1 => permute_3
# Graph fragment:
#   %mm : Tensor "f32[64, 6144][6144, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param4 : Tensor "f32[6144][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %view_4 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 6144]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 6144][196608, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %arg4_1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 96, 64][196608, 6144, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_5, [2, 32, -1, 64]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 32, 3, 64][196608, 6144, 192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, 32, 3, 64]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%view_6, -2), kwargs = {})
#   %permute_1 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_2, [0, 2, 1, 3]), kwargs = {})
#   %permute_2 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_3, [0, 2, 1, 3]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 32, 32, 64][196608, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_4, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_1, %permute_2, %permute_3, %expand_4, False), kwargs = {scale: 0.125})
#   return %buf12
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1581056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x3 = xindex // 64
    x1 = ((xindex // 64) % 32)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (128 + x0 + 192*x3), None)
    tmp1 = tl.load(in_ptr1 + (128 + x0 + 192*x1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tj/ctjdw6ji7x67hnfb3iwlqh4yquu62hlyywbwzxbrfgijxqeuruah.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_1, attn_output_4, out_1, mlp_layernorm_out], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_4 => add_6
#   hidden_states_1 => view_10
#   inputs_embeds => embedding
#   mlp_layernorm_out => add_8, add_9, mul_7, mul_8, rsqrt_1, sub_4, var_mean_1
#   out_1 => add_7
# Graph fragment:
#   %arg292_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg292_1]
#   %_frozen_param0 : Tensor "f32[50304, 2048][2048, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_1 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %_frozen_param6 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %getitem_10 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf20 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf20]
#   %_frozen_param7 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param7]
#   %_frozen_param8 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param8]
#   %embedding : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg292_1), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2, 32, 2048]), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %arg6_1), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %add_6), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_7, %getitem_10), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %arg7_1), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %arg8_1), kwargs = {})
#   return %getitem_10,%buf20,%add_9
triton_red_fused__unsafe_view_add_embedding_native_layer_norm_8 = async_compile.triton('triton_red_fused__unsafe_view_add_embedding_native_layer_norm_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_embedding_native_layer_norm_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 1597440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_embedding_native_layer_norm_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp8_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp8_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp8_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp3 = tl.load(in_ptr2 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
        tmp2 = tl.load(in_ptr1 + (r0_1 + 2048*tmp0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp5 = tmp3 + tmp4
        tmp6 = tmp2 + tmp5
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp8_mean_next, tmp8_m2_next, tmp8_weight_next = triton_helpers.welford_reduce(
            tmp7, tmp8_mean, tmp8_m2, tmp8_weight, roffset == 0
        )
        tmp8_mean = tl.where(r0_mask & xmask, tmp8_mean_next, tmp8_mean)
        tmp8_m2 = tl.where(r0_mask & xmask, tmp8_m2_next, tmp8_m2)
        tmp8_weight = tl.where(r0_mask & xmask, tmp8_weight_next, tmp8_weight)
    tmp9, tmp10, tmp11 = triton_helpers.welford(tmp8_mean, tmp8_m2, tmp8_weight, 1)
    tmp8 = tmp9[:, None]
    tmp12 = tmp10[:, None]
    tmp13 = tmp11[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp16 = tl.load(in_ptr2 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp17 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp27 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp29 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
        tmp15 = tl.load(in_ptr1 + (r0_1 + 2048*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp18 = tmp16 + tmp17
        tmp19 = tmp15 + tmp18
        tmp20 = tmp19 - tmp8
        tmp21 = tl.full([1, 1], 2048.0, tl.float32)
        tmp22 = (tmp12 / tmp21)
        tmp23 = tl.full([1, 1], 1e-05, tl.float32)
        tmp24 = tmp22 + tmp23
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp20 * tmp25
        tmp28 = tmp26 * tmp27
        tmp30 = tmp28 + tmp29
        tl.store(out_ptr2 + (r0_1 + 2048*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o2/co2phvjaz3z2gwf6bamqe5enh3dro2p4beqsepwrnivno3dtdois.py
# Topologically Sorted Source Nodes: [hidden_states_2, add_6, x], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
# Source node to ATen node mapping:
#   add_6 => add_10
#   hidden_states_2 => view_12
#   x => add_11, erf, mul_10, mul_11, mul_9
# Graph fragment:
#   %mm_2 : Tensor "f32[64, 8192][8192, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %_frozen_param10 : Tensor "f32[8192][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %view_12 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 32, 8192]), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %arg10_1), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_10, 0.5), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_10, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_10,), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 8192][262144, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %add_11), kwargs = {})
#   return %mul_11
triton_poi_fused__unsafe_view_add_gelu_9 = async_compile.triton('triton_poi_fused__unsafe_view_add_gelu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_gelu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6324224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_gelu_9(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 8192)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hp/chpzukak24rxqahlprm4ygn7vaig3jt7f4k4ul3c7aw753btgaol.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_1, attn_output_4, out_1, hidden_states_3, x_1, out_3, attention_layernorm_out_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attention_layernorm_out_1 => add_14, add_15, mul_12, mul_13, rsqrt_2, sub_5, var_mean_2
#   attn_output_4 => add_6
#   hidden_states_1 => view_10
#   hidden_states_3 => view_14
#   inputs_embeds => embedding
#   out_1 => add_7
#   out_3 => add_13
#   x_1 => add_12
# Graph fragment:
#   %arg292_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg292_1]
#   %_frozen_param0 : Tensor "f32[50304, 2048][2048, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_1 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %_frozen_param6 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %mm_3 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %_frozen_param12 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %add_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_13]
#   %getitem_12 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf28 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf28]
#   %_frozen_param13 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %_frozen_param14 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %embedding : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg292_1), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2, 32, 2048]), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %arg6_1), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %add_6), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 2048]), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_14, %arg12_1), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %add_12), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_13, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_13, %getitem_12), kwargs = {})
#   %add_14 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_2), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %arg13_1), kwargs = {})
#   %add_15 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %arg14_1), kwargs = {})
#   return %add_13,%getitem_12,%buf28,%add_15
triton_red_fused__unsafe_view_add_embedding_native_layer_norm_10 = async_compile.triton('triton_red_fused__unsafe_view_add_embedding_native_layer_norm_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_embedding_native_layer_norm_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 3178496}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_embedding_native_layer_norm_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp12_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp12_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp12_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp3 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp7 = tl.load(in_ptr3 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp8 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
        tmp2 = tl.load(in_ptr1 + (r0_1 + 2048*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tmp3 + tmp4
        tmp6 = tmp2 + tmp5
        tmp9 = tmp7 + tmp8
        tmp10 = tmp6 + tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp12_mean_next, tmp12_m2_next, tmp12_weight_next = triton_helpers.welford_reduce(
            tmp11, tmp12_mean, tmp12_m2, tmp12_weight, roffset == 0
        )
        tmp12_mean = tl.where(r0_mask & xmask, tmp12_mean_next, tmp12_mean)
        tmp12_m2 = tl.where(r0_mask & xmask, tmp12_m2_next, tmp12_m2)
        tmp12_weight = tl.where(r0_mask & xmask, tmp12_weight_next, tmp12_weight)
        tl.store(in_out_ptr0 + (r0_1 + 2048*x0), tmp10, r0_mask & xmask)
    tmp13, tmp14, tmp15 = triton_helpers.welford(tmp12_mean, tmp12_m2, tmp12_weight, 1)
    tmp12 = tmp13[:, None]
    tmp16 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.debug_barrier()
        tmp18 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp28 = tl.load(in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp19 = tmp18 - tmp12
        tmp20 = tl.full([1, 1], 2048.0, tl.float32)
        tmp21 = (tmp16 / tmp20)
        tmp22 = tl.full([1, 1], 1e-05, tl.float32)
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp19 * tmp24
        tmp27 = tmp25 * tmp26
        tmp29 = tmp27 + tmp28
        tl.store(out_ptr2 + (r0_1 + 2048*x0), tmp29, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uf/cufh4ajvkijctvk3nxev2nsa67pm6ckzzrrwgqhtwgju5dyjuv5z.py
# Topologically Sorted Source Nodes: [hidden_states_5, attn_output_9, out_5, mlp_layernorm_out_1], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_9 => add_17
#   hidden_states_5 => view_22
#   mlp_layernorm_out_1 => add_19, add_20, mul_14, mul_15, rsqrt_3, sub_6, var_mean_3
#   out_5 => add_18
# Graph fragment:
#   %add_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_13]
#   %mm_5 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %_frozen_param18 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %getitem_21 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf42 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf42]
#   %_frozen_param19 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param19]
#   %_frozen_param20 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param20]
#   %view_22 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 2048]), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %arg18_1), kwargs = {})
#   %add_18 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %add_17), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_18, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_18, %getitem_21), kwargs = {})
#   %add_19 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg19_1), kwargs = {})
#   %add_20 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg20_1), kwargs = {})
#   return %getitem_21,%buf42,%add_20
triton_red_fused__unsafe_view_add_native_layer_norm_11 = async_compile.triton('triton_red_fused__unsafe_view_add_native_layer_norm_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_native_layer_norm_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2121728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_native_layer_norm_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask & xmask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp12 = tl.load(in_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 2048.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (r0_1 + 2048*x0), tmp27, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zd/czdoy2w3wqx5tgxv52wasctyzxr6ccfjcvm6hdiovsmvitbgtrwf.py
# Topologically Sorted Source Nodes: [hidden_states_5, attn_output_9, out_5, hidden_states_7, x_3, out_7, attention_layernorm_out_2], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attention_layernorm_out_2 => add_25, add_26, mul_19, mul_20, rsqrt_4, sub_7, var_mean_4
#   attn_output_9 => add_17
#   hidden_states_5 => view_22
#   hidden_states_7 => view_26
#   out_5 => add_18
#   out_7 => add_24
#   x_3 => add_23
# Graph fragment:
#   %add_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_13]
#   %mm_5 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %_frozen_param18 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %mm_7 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_7]
#   %_frozen_param24 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param24]
#   %add_24 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_24]
#   %getitem_23 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf50 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf50]
#   %_frozen_param25 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param25]
#   %_frozen_param26 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param26]
#   %view_22 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 2048]), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %arg18_1), kwargs = {})
#   %add_18 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %add_17), kwargs = {})
#   %view_26 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_7, [2, 32, 2048]), kwargs = {})
#   %add_23 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_26, %arg24_1), kwargs = {})
#   %add_24 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %add_23), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_24, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_24, %getitem_23), kwargs = {})
#   %add_25 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %mul_19 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_4), kwargs = {})
#   %mul_20 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_19, %arg25_1), kwargs = {})
#   %add_26 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_20, %arg26_1), kwargs = {})
#   return %add_24,%getitem_23,%buf50,%add_26
triton_red_fused__unsafe_view_add_native_layer_norm_12 = async_compile.triton('triton_red_fused__unsafe_view_add_native_layer_norm_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_native_layer_norm_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 3702784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_native_layer_norm_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask & xmask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask & xmask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask & xmask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (r0_1 + 2048*x0), tmp8, r0_mask & xmask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 2048.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (r0_1 + 2048*x0), tmp27, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kh/ckhztz4yxjjysfb4g7l6d74cie5tzshqcctvn4clgm3vpt6raxup.py
# Topologically Sorted Source Nodes: [hidden_states_93, attn_output_119, out_93, hidden_states_95, x_47, out_95, hidden_states_96], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_119 => add_259
#   hidden_states_93 => view_286
#   hidden_states_95 => view_290
#   hidden_states_96 => add_267, add_268, mul_173, mul_174, rsqrt_48, sub_51, var_mean_48
#   out_93 => add_260
#   out_95 => add_266
#   x_47 => add_265
# Graph fragment:
#   %add_255 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_255]
#   %mm_93 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_93]
#   %_frozen_param282 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param282]
#   %mm_95 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_95]
#   %_frozen_param288 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param288]
#   %add_266 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=add_266]
#   %getitem_265 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_265]
#   %buf534 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf534]
#   %_frozen_param289 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param289]
#   %_frozen_param290 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param290]
#   %view_286 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_93, [2, 32, 2048]), kwargs = {})
#   %add_259 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_286, %arg282_1), kwargs = {})
#   %add_260 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_255, %add_259), kwargs = {})
#   %view_290 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_95, [2, 32, 2048]), kwargs = {})
#   %add_265 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_290, %arg288_1), kwargs = {})
#   %add_266 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_260, %add_265), kwargs = {})
#   %var_mean_48 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_266, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_51 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_266, %getitem_265), kwargs = {})
#   %add_267 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_264, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_267,), kwargs = {})
#   %mul_173 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %rsqrt_48), kwargs = {})
#   %mul_174 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_173, %arg289_1), kwargs = {})
#   %add_268 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_174, %arg290_1), kwargs = {})
#   return %add_266,%getitem_265,%buf534,%add_268
triton_red_fused__unsafe_view_add_native_layer_norm_13 = async_compile.triton('triton_red_fused__unsafe_view_add_native_layer_norm_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_native_layer_norm_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2654208}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_native_layer_norm_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2048
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask & xmask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask & xmask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask & xmask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (r0_1 + 2048*x0), tmp8, r0_mask & xmask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_1 + 2048*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 2048.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(in_out_ptr0 + (r0_1 + 2048*x0), tmp27, r0_mask & xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg292_1, = args
        args.clear()
        assert_size_stride(arg292_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg292_1 = copy_if_misaligned(arg292_1)
            buf3 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, attention_layernorm_out], Original ATen: [aten.embedding, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_embedding_native_layer_norm_0.run(arg292_1, _frozen_param0, _frozen_param1, _frozen_param2, buf3, 64, 2048, stream=raw_stream0)
            buf4 = empty_strided_cuda((64, 6144), (6144, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, attention_layernorm_out, hidden_states], Original ATen: [aten.embedding, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf3, (64, 2048), (2048, 1), 0), _frozen_param292, out=buf4)
            buf7 = empty_strided_cuda((2, 33), (33, 1), torch.int64)
            buf5 = reinterpret_tensor(buf7, (2, 1), (33, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem_2, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_slice_sub_unsqueeze_1.run(buf5, 2, stream=raw_stream0)
            buf6 = reinterpret_tensor(buf7, (2, 32), (33, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem_2, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2.run(buf6, 64, stream=raw_stream0)
            buf8 = empty_strided_cuda((2, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cumsum_ne_slice_sub_3.run(buf7, buf8, 2, 32, stream=raw_stream0)
            del buf5
            del buf6
            del buf7
            buf9 = empty_strided_cuda((2, 32, 32, 32), (32768, 1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, position_ids, position_ids_1, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_8, getitem_7, le, result_1, getitem_9, getitem_10, eq, result_2, attention_mask, full_1, causal_mask, lt, base, powers, slopes, getitem_1, bfloat16, cumsum, mul, arange_tensor, alibi, reshape, alibi_1, alibi_2, truediv, causal_mask_1], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.full, aten.scalar_tensor, aten.where, aten.lt, aten.pow, aten._to_copy, aten.cumsum, aten.mul, aten.view, aten.div, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_arange_bitwise_and_cumsum_div_eq_expand_full_index_le_lt_masked_fill_mul_new_ones_pow_scalar_tensor_unsqueeze_view_where_4.run(buf8, buf9, 65536, stream=raw_stream0)
            del buf8
            buf10 = reinterpret_tensor(buf3, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf4, _frozen_param4, buf10, 131072, stream=raw_stream0)
            buf11 = empty_strided_cuda((2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf4, _frozen_param4, buf11, 131072, stream=raw_stream0)
            buf12 = empty_strided_cuda((2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf4, _frozen_param4, buf12, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states, add_3, fused_qkv, unflatten, unbind, query_states_1, key_states_1, value_states_1, attn_output], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf10, buf11, buf12, buf9, False, scale=0.125)
            buf14 = buf13[0]
            assert_tensor_metadata(buf14, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf14, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf13
            buf18 = reinterpret_tensor(buf12, (64, 2048), (2048, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_3, hidden_states_1], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf14, (64, 2048), (2048, 1), 0), _frozen_param293, out=buf18)
            buf22 = reinterpret_tensor(buf14, (2, 32, 2048), (65536, 2048, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_1, attn_output_4, out_1, mlp_layernorm_out], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_embedding_native_layer_norm_8.run(arg292_1, _frozen_param0, buf18, _frozen_param6, _frozen_param7, _frozen_param8, buf22, 64, 2048, stream=raw_stream0)
            buf23 = empty_strided_cuda((64, 8192), (8192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_1, attn_output_4, out_1, mlp_layernorm_out, hidden_states_2], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf22, (64, 2048), (2048, 1), 0), _frozen_param294, out=buf23)
            buf24 = reinterpret_tensor(buf23, (2, 32, 8192), (262144, 8192, 1), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, add_6, x], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf24, _frozen_param10, 524288, stream=raw_stream0)
            buf25 = reinterpret_tensor(buf22, (64, 2048), (2048, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, add_6, x, hidden_states_3], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf24, (64, 8192), (8192, 1), 0), _frozen_param295, out=buf25)
            buf26 = reinterpret_tensor(buf18, (2, 32, 2048), (65536, 2048, 1), 0); del buf18  # reuse
            buf30 = reinterpret_tensor(buf11, (2, 32, 2048), (65536, 2048, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_1, attn_output_4, out_1, hidden_states_3, x_1, out_3, attention_layernorm_out_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_embedding_native_layer_norm_10.run(buf26, arg292_1, _frozen_param0, _frozen_param6, buf25, _frozen_param12, _frozen_param13, _frozen_param14, buf30, 64, 2048, stream=raw_stream0)
            del arg292_1
            buf31 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_1, hidden_states_4], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf30, (64, 2048), (2048, 1), 0), _frozen_param296, out=buf31)
            buf32 = reinterpret_tensor(buf30, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, add_9, fused_qkv_1, unflatten_1, unbind_1, query_states_3, key_states_3, value_states_3, attn_output_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf31, _frozen_param16, buf32, 131072, stream=raw_stream0)
            buf33 = reinterpret_tensor(buf25, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, add_9, fused_qkv_1, unflatten_1, unbind_1, query_states_3, key_states_3, value_states_3, attn_output_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf31, _frozen_param16, buf33, 131072, stream=raw_stream0)
            buf34 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, add_9, fused_qkv_1, unflatten_1, unbind_1, query_states_3, key_states_3, value_states_3, attn_output_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf31, _frozen_param16, buf34, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_4, add_9, fused_qkv_1, unflatten_1, unbind_1, query_states_3, key_states_3, value_states_3, attn_output_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf35 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf32, buf33, buf34, buf9, False, scale=0.125)
            del buf32
            buf36 = buf35[0]
            assert_tensor_metadata(buf36, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf36, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf35
            buf40 = reinterpret_tensor(buf34, (64, 2048), (2048, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_5, hidden_states_5], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf36, (64, 2048), (2048, 1), 0), _frozen_param297, out=buf40)
            buf44 = reinterpret_tensor(buf36, (2, 32, 2048), (65536, 2048, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, attn_output_9, out_5, mlp_layernorm_out_1], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf26, buf40, _frozen_param18, _frozen_param19, _frozen_param20, buf44, 64, 2048, stream=raw_stream0)
            buf45 = reinterpret_tensor(buf24, (64, 8192), (8192, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, attn_output_9, out_5, mlp_layernorm_out_1, hidden_states_6], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0), _frozen_param298, out=buf45)
            buf46 = reinterpret_tensor(buf45, (2, 32, 8192), (262144, 8192, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, add_12, x_2], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf46, _frozen_param22, 524288, stream=raw_stream0)
            buf47 = reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, add_12, x_2, hidden_states_7], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf46, (64, 8192), (8192, 1), 0), _frozen_param299, out=buf47)
            buf48 = buf26; del buf26  # reuse
            buf52 = reinterpret_tensor(buf33, (2, 32, 2048), (65536, 2048, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, attn_output_9, out_5, hidden_states_7, x_3, out_7, attention_layernorm_out_2], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf48, buf40, _frozen_param18, buf47, _frozen_param24, _frozen_param25, _frozen_param26, buf52, 64, 2048, stream=raw_stream0)
            buf53 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_2, hidden_states_8], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf52, (64, 2048), (2048, 1), 0), _frozen_param300, out=buf53)
            buf54 = reinterpret_tensor(buf52, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_15, fused_qkv_2, unflatten_2, unbind_2, query_states_5, key_states_5, value_states_5, attn_output_10], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf53, _frozen_param28, buf54, 131072, stream=raw_stream0)
            buf55 = reinterpret_tensor(buf47, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_15, fused_qkv_2, unflatten_2, unbind_2, query_states_5, key_states_5, value_states_5, attn_output_10], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf53, _frozen_param28, buf55, 131072, stream=raw_stream0)
            buf56 = reinterpret_tensor(buf40, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_15, fused_qkv_2, unflatten_2, unbind_2, query_states_5, key_states_5, value_states_5, attn_output_10], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf53, _frozen_param28, buf56, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_8, add_15, fused_qkv_2, unflatten_2, unbind_2, query_states_5, key_states_5, value_states_5, attn_output_10], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf57 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf54, buf55, buf56, buf9, False, scale=0.125)
            del buf54
            buf58 = buf57[0]
            assert_tensor_metadata(buf58, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf58, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf57
            buf62 = reinterpret_tensor(buf56, (64, 2048), (2048, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_7, hidden_states_9], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf58, (64, 2048), (2048, 1), 0), _frozen_param301, out=buf62)
            buf66 = reinterpret_tensor(buf58, (2, 32, 2048), (65536, 2048, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, attn_output_14, out_9, mlp_layernorm_out_2], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf48, buf62, _frozen_param30, _frozen_param31, _frozen_param32, buf66, 64, 2048, stream=raw_stream0)
            buf67 = reinterpret_tensor(buf46, (64, 8192), (8192, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, attn_output_14, out_9, mlp_layernorm_out_2, hidden_states_10], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf66, (64, 2048), (2048, 1), 0), _frozen_param302, out=buf67)
            buf68 = reinterpret_tensor(buf67, (2, 32, 8192), (262144, 8192, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, add_18, x_4], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf68, _frozen_param34, 524288, stream=raw_stream0)
            buf69 = reinterpret_tensor(buf66, (64, 2048), (2048, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, add_18, x_4, hidden_states_11], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf68, (64, 8192), (8192, 1), 0), _frozen_param303, out=buf69)
            buf70 = buf48; del buf48  # reuse
            buf74 = reinterpret_tensor(buf55, (2, 32, 2048), (65536, 2048, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, attn_output_14, out_9, hidden_states_11, x_5, out_11, attention_layernorm_out_3], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf70, buf62, _frozen_param30, buf69, _frozen_param36, _frozen_param37, _frozen_param38, buf74, 64, 2048, stream=raw_stream0)
            buf75 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_3, hidden_states_12], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf74, (64, 2048), (2048, 1), 0), _frozen_param304, out=buf75)
            buf76 = reinterpret_tensor(buf74, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, add_21, fused_qkv_3, unflatten_3, unbind_3, query_states_7, key_states_7, value_states_7, attn_output_15], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf75, _frozen_param40, buf76, 131072, stream=raw_stream0)
            buf77 = reinterpret_tensor(buf69, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, add_21, fused_qkv_3, unflatten_3, unbind_3, query_states_7, key_states_7, value_states_7, attn_output_15], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf75, _frozen_param40, buf77, 131072, stream=raw_stream0)
            buf78 = reinterpret_tensor(buf62, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, add_21, fused_qkv_3, unflatten_3, unbind_3, query_states_7, key_states_7, value_states_7, attn_output_15], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf75, _frozen_param40, buf78, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_12, add_21, fused_qkv_3, unflatten_3, unbind_3, query_states_7, key_states_7, value_states_7, attn_output_15], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf79 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf76, buf77, buf78, buf9, False, scale=0.125)
            del buf76
            buf80 = buf79[0]
            assert_tensor_metadata(buf80, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf80, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf79
            buf84 = reinterpret_tensor(buf78, (64, 2048), (2048, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_9, hidden_states_13], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf80, (64, 2048), (2048, 1), 0), _frozen_param305, out=buf84)
            buf88 = reinterpret_tensor(buf80, (2, 32, 2048), (65536, 2048, 1), 0); del buf80  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, attn_output_19, out_13, mlp_layernorm_out_3], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf70, buf84, _frozen_param42, _frozen_param43, _frozen_param44, buf88, 64, 2048, stream=raw_stream0)
            buf89 = reinterpret_tensor(buf68, (64, 8192), (8192, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, attn_output_19, out_13, mlp_layernorm_out_3, hidden_states_14], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf88, (64, 2048), (2048, 1), 0), _frozen_param306, out=buf89)
            buf90 = reinterpret_tensor(buf89, (2, 32, 8192), (262144, 8192, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, add_24, x_6], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf90, _frozen_param46, 524288, stream=raw_stream0)
            buf91 = reinterpret_tensor(buf88, (64, 2048), (2048, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, add_24, x_6, hidden_states_15], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf90, (64, 8192), (8192, 1), 0), _frozen_param307, out=buf91)
            buf92 = buf70; del buf70  # reuse
            buf96 = reinterpret_tensor(buf77, (2, 32, 2048), (65536, 2048, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, attn_output_19, out_13, hidden_states_15, x_7, out_15, attention_layernorm_out_4], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf92, buf84, _frozen_param42, buf91, _frozen_param48, _frozen_param49, _frozen_param50, buf96, 64, 2048, stream=raw_stream0)
            buf97 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_4, hidden_states_16], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf96, (64, 2048), (2048, 1), 0), _frozen_param308, out=buf97)
            buf98 = reinterpret_tensor(buf96, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_27, fused_qkv_4, unflatten_4, unbind_4, query_states_9, key_states_9, value_states_9, attn_output_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf97, _frozen_param52, buf98, 131072, stream=raw_stream0)
            buf99 = reinterpret_tensor(buf91, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_27, fused_qkv_4, unflatten_4, unbind_4, query_states_9, key_states_9, value_states_9, attn_output_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf97, _frozen_param52, buf99, 131072, stream=raw_stream0)
            buf100 = reinterpret_tensor(buf84, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_27, fused_qkv_4, unflatten_4, unbind_4, query_states_9, key_states_9, value_states_9, attn_output_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf97, _frozen_param52, buf100, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_16, add_27, fused_qkv_4, unflatten_4, unbind_4, query_states_9, key_states_9, value_states_9, attn_output_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf101 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf98, buf99, buf100, buf9, False, scale=0.125)
            del buf100
            buf102 = buf101[0]
            assert_tensor_metadata(buf102, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf102, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf101
            buf106 = reinterpret_tensor(buf99, (64, 2048), (2048, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_11, hidden_states_17], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf102, (64, 2048), (2048, 1), 0), _frozen_param309, out=buf106)
            buf110 = reinterpret_tensor(buf102, (2, 32, 2048), (65536, 2048, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, attn_output_24, out_17, mlp_layernorm_out_4], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf92, buf106, _frozen_param54, _frozen_param55, _frozen_param56, buf110, 64, 2048, stream=raw_stream0)
            buf111 = reinterpret_tensor(buf90, (64, 8192), (8192, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, attn_output_24, out_17, mlp_layernorm_out_4, hidden_states_18], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf110, (64, 2048), (2048, 1), 0), _frozen_param310, out=buf111)
            buf112 = reinterpret_tensor(buf111, (2, 32, 8192), (262144, 8192, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, add_30, x_8], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf112, _frozen_param58, 524288, stream=raw_stream0)
            buf113 = reinterpret_tensor(buf110, (64, 2048), (2048, 1), 0); del buf110  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, add_30, x_8, hidden_states_19], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf112, (64, 8192), (8192, 1), 0), _frozen_param311, out=buf113)
            buf114 = buf92; del buf92  # reuse
            buf118 = reinterpret_tensor(buf98, (2, 32, 2048), (65536, 2048, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, attn_output_24, out_17, hidden_states_19, x_9, out_19, attention_layernorm_out_5], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf114, buf106, _frozen_param54, buf113, _frozen_param60, _frozen_param61, _frozen_param62, buf118, 64, 2048, stream=raw_stream0)
            buf119 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_5, hidden_states_20], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf118, (64, 2048), (2048, 1), 0), _frozen_param312, out=buf119)
            buf120 = reinterpret_tensor(buf118, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, add_33, fused_qkv_5, unflatten_5, unbind_5, query_states_11, key_states_11, value_states_11, attn_output_25], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf119, _frozen_param64, buf120, 131072, stream=raw_stream0)
            buf121 = reinterpret_tensor(buf113, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, add_33, fused_qkv_5, unflatten_5, unbind_5, query_states_11, key_states_11, value_states_11, attn_output_25], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf119, _frozen_param64, buf121, 131072, stream=raw_stream0)
            buf122 = reinterpret_tensor(buf106, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, add_33, fused_qkv_5, unflatten_5, unbind_5, query_states_11, key_states_11, value_states_11, attn_output_25], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf119, _frozen_param64, buf122, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_20, add_33, fused_qkv_5, unflatten_5, unbind_5, query_states_11, key_states_11, value_states_11, attn_output_25], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf123 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf120, buf121, buf122, buf9, False, scale=0.125)
            del buf120
            buf124 = buf123[0]
            assert_tensor_metadata(buf124, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf124, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf123
            buf128 = reinterpret_tensor(buf122, (64, 2048), (2048, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_13, hidden_states_21], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf124, (64, 2048), (2048, 1), 0), _frozen_param313, out=buf128)
            buf132 = reinterpret_tensor(buf124, (2, 32, 2048), (65536, 2048, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, attn_output_29, out_21, mlp_layernorm_out_5], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf114, buf128, _frozen_param66, _frozen_param67, _frozen_param68, buf132, 64, 2048, stream=raw_stream0)
            buf133 = reinterpret_tensor(buf112, (64, 8192), (8192, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, attn_output_29, out_21, mlp_layernorm_out_5, hidden_states_22], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf132, (64, 2048), (2048, 1), 0), _frozen_param314, out=buf133)
            buf134 = reinterpret_tensor(buf133, (2, 32, 8192), (262144, 8192, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, add_36, x_10], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf134, _frozen_param70, 524288, stream=raw_stream0)
            buf135 = reinterpret_tensor(buf132, (64, 2048), (2048, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, add_36, x_10, hidden_states_23], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf134, (64, 8192), (8192, 1), 0), _frozen_param315, out=buf135)
            buf136 = buf114; del buf114  # reuse
            buf140 = reinterpret_tensor(buf121, (2, 32, 2048), (65536, 2048, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, attn_output_29, out_21, hidden_states_23, x_11, out_23, attention_layernorm_out_6], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf136, buf128, _frozen_param66, buf135, _frozen_param72, _frozen_param73, _frozen_param74, buf140, 64, 2048, stream=raw_stream0)
            buf141 = buf119; del buf119  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_6, hidden_states_24], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf140, (64, 2048), (2048, 1), 0), _frozen_param316, out=buf141)
            buf142 = reinterpret_tensor(buf140, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_39, fused_qkv_6, unflatten_6, unbind_6, query_states_13, key_states_13, value_states_13, attn_output_30], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf141, _frozen_param76, buf142, 131072, stream=raw_stream0)
            buf143 = reinterpret_tensor(buf135, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_39, fused_qkv_6, unflatten_6, unbind_6, query_states_13, key_states_13, value_states_13, attn_output_30], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf141, _frozen_param76, buf143, 131072, stream=raw_stream0)
            buf144 = reinterpret_tensor(buf128, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_39, fused_qkv_6, unflatten_6, unbind_6, query_states_13, key_states_13, value_states_13, attn_output_30], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf141, _frozen_param76, buf144, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_24, add_39, fused_qkv_6, unflatten_6, unbind_6, query_states_13, key_states_13, value_states_13, attn_output_30], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf145 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf142, buf143, buf144, buf9, False, scale=0.125)
            del buf142
            buf146 = buf145[0]
            assert_tensor_metadata(buf146, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf146, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf145
            buf150 = reinterpret_tensor(buf144, (64, 2048), (2048, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_15, hidden_states_25], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf146, (64, 2048), (2048, 1), 0), _frozen_param317, out=buf150)
            buf154 = reinterpret_tensor(buf146, (2, 32, 2048), (65536, 2048, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, attn_output_34, out_25, mlp_layernorm_out_6], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf136, buf150, _frozen_param78, _frozen_param79, _frozen_param80, buf154, 64, 2048, stream=raw_stream0)
            buf155 = reinterpret_tensor(buf134, (64, 8192), (8192, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, attn_output_34, out_25, mlp_layernorm_out_6, hidden_states_26], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf154, (64, 2048), (2048, 1), 0), _frozen_param318, out=buf155)
            buf156 = reinterpret_tensor(buf155, (2, 32, 8192), (262144, 8192, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, add_42, x_12], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf156, _frozen_param82, 524288, stream=raw_stream0)
            buf157 = reinterpret_tensor(buf154, (64, 2048), (2048, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, add_42, x_12, hidden_states_27], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf156, (64, 8192), (8192, 1), 0), _frozen_param319, out=buf157)
            buf158 = buf136; del buf136  # reuse
            buf162 = reinterpret_tensor(buf143, (2, 32, 2048), (65536, 2048, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, attn_output_34, out_25, hidden_states_27, x_13, out_27, attention_layernorm_out_7], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf158, buf150, _frozen_param78, buf157, _frozen_param84, _frozen_param85, _frozen_param86, buf162, 64, 2048, stream=raw_stream0)
            buf163 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_7, hidden_states_28], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf162, (64, 2048), (2048, 1), 0), _frozen_param320, out=buf163)
            buf164 = reinterpret_tensor(buf162, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf162  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, add_45, fused_qkv_7, unflatten_7, unbind_7, query_states_15, key_states_15, value_states_15, attn_output_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf163, _frozen_param88, buf164, 131072, stream=raw_stream0)
            buf165 = reinterpret_tensor(buf157, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, add_45, fused_qkv_7, unflatten_7, unbind_7, query_states_15, key_states_15, value_states_15, attn_output_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf163, _frozen_param88, buf165, 131072, stream=raw_stream0)
            buf166 = reinterpret_tensor(buf150, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, add_45, fused_qkv_7, unflatten_7, unbind_7, query_states_15, key_states_15, value_states_15, attn_output_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf163, _frozen_param88, buf166, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_28, add_45, fused_qkv_7, unflatten_7, unbind_7, query_states_15, key_states_15, value_states_15, attn_output_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf167 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf164, buf165, buf166, buf9, False, scale=0.125)
            del buf164
            buf168 = buf167[0]
            assert_tensor_metadata(buf168, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf168, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf167
            buf172 = reinterpret_tensor(buf166, (64, 2048), (2048, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_17, hidden_states_29], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf168, (64, 2048), (2048, 1), 0), _frozen_param321, out=buf172)
            buf176 = reinterpret_tensor(buf168, (2, 32, 2048), (65536, 2048, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, attn_output_39, out_29, mlp_layernorm_out_7], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf158, buf172, _frozen_param90, _frozen_param91, _frozen_param92, buf176, 64, 2048, stream=raw_stream0)
            buf177 = reinterpret_tensor(buf156, (64, 8192), (8192, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, attn_output_39, out_29, mlp_layernorm_out_7, hidden_states_30], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf176, (64, 2048), (2048, 1), 0), _frozen_param322, out=buf177)
            buf178 = reinterpret_tensor(buf177, (2, 32, 8192), (262144, 8192, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, add_48, x_14], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf178, _frozen_param94, 524288, stream=raw_stream0)
            buf179 = reinterpret_tensor(buf176, (64, 2048), (2048, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, add_48, x_14, hidden_states_31], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf178, (64, 8192), (8192, 1), 0), _frozen_param323, out=buf179)
            buf180 = buf158; del buf158  # reuse
            buf184 = reinterpret_tensor(buf165, (2, 32, 2048), (65536, 2048, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, attn_output_39, out_29, hidden_states_31, x_15, out_31, attention_layernorm_out_8], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf180, buf172, _frozen_param90, buf179, _frozen_param96, _frozen_param97, _frozen_param98, buf184, 64, 2048, stream=raw_stream0)
            buf185 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_8, hidden_states_32], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf184, (64, 2048), (2048, 1), 0), _frozen_param324, out=buf185)
            buf186 = reinterpret_tensor(buf184, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_51, fused_qkv_8, unflatten_8, unbind_8, query_states_17, key_states_17, value_states_17, attn_output_40], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf185, _frozen_param100, buf186, 131072, stream=raw_stream0)
            buf187 = reinterpret_tensor(buf179, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_51, fused_qkv_8, unflatten_8, unbind_8, query_states_17, key_states_17, value_states_17, attn_output_40], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf185, _frozen_param100, buf187, 131072, stream=raw_stream0)
            buf188 = reinterpret_tensor(buf172, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_51, fused_qkv_8, unflatten_8, unbind_8, query_states_17, key_states_17, value_states_17, attn_output_40], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf185, _frozen_param100, buf188, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_32, add_51, fused_qkv_8, unflatten_8, unbind_8, query_states_17, key_states_17, value_states_17, attn_output_40], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf189 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf186, buf187, buf188, buf9, False, scale=0.125)
            del buf186
            buf190 = buf189[0]
            assert_tensor_metadata(buf190, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf190, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf189
            buf194 = reinterpret_tensor(buf188, (64, 2048), (2048, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_19, hidden_states_33], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf190, (64, 2048), (2048, 1), 0), _frozen_param325, out=buf194)
            buf198 = reinterpret_tensor(buf190, (2, 32, 2048), (65536, 2048, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, attn_output_44, out_33, mlp_layernorm_out_8], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf180, buf194, _frozen_param102, _frozen_param103, _frozen_param104, buf198, 64, 2048, stream=raw_stream0)
            buf199 = reinterpret_tensor(buf178, (64, 8192), (8192, 1), 0); del buf178  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, attn_output_44, out_33, mlp_layernorm_out_8, hidden_states_34], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf198, (64, 2048), (2048, 1), 0), _frozen_param326, out=buf199)
            buf200 = reinterpret_tensor(buf199, (2, 32, 8192), (262144, 8192, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, add_54, x_16], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf200, _frozen_param106, 524288, stream=raw_stream0)
            buf201 = reinterpret_tensor(buf198, (64, 2048), (2048, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, add_54, x_16, hidden_states_35], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf200, (64, 8192), (8192, 1), 0), _frozen_param327, out=buf201)
            buf202 = buf180; del buf180  # reuse
            buf206 = reinterpret_tensor(buf187, (2, 32, 2048), (65536, 2048, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, attn_output_44, out_33, hidden_states_35, x_17, out_35, attention_layernorm_out_9], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf202, buf194, _frozen_param102, buf201, _frozen_param108, _frozen_param109, _frozen_param110, buf206, 64, 2048, stream=raw_stream0)
            buf207 = buf185; del buf185  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_9, hidden_states_36], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf206, (64, 2048), (2048, 1), 0), _frozen_param328, out=buf207)
            buf208 = reinterpret_tensor(buf206, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, add_57, fused_qkv_9, unflatten_9, unbind_9, query_states_19, key_states_19, value_states_19, attn_output_45], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf207, _frozen_param112, buf208, 131072, stream=raw_stream0)
            buf209 = reinterpret_tensor(buf201, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, add_57, fused_qkv_9, unflatten_9, unbind_9, query_states_19, key_states_19, value_states_19, attn_output_45], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf207, _frozen_param112, buf209, 131072, stream=raw_stream0)
            buf210 = reinterpret_tensor(buf194, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, add_57, fused_qkv_9, unflatten_9, unbind_9, query_states_19, key_states_19, value_states_19, attn_output_45], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf207, _frozen_param112, buf210, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_36, add_57, fused_qkv_9, unflatten_9, unbind_9, query_states_19, key_states_19, value_states_19, attn_output_45], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf211 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf208, buf209, buf210, buf9, False, scale=0.125)
            del buf208
            buf212 = buf211[0]
            assert_tensor_metadata(buf212, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf212, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf211
            buf216 = reinterpret_tensor(buf210, (64, 2048), (2048, 1), 0); del buf210  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_21, hidden_states_37], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf212, (64, 2048), (2048, 1), 0), _frozen_param329, out=buf216)
            buf220 = reinterpret_tensor(buf212, (2, 32, 2048), (65536, 2048, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, attn_output_49, out_37, mlp_layernorm_out_9], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf202, buf216, _frozen_param114, _frozen_param115, _frozen_param116, buf220, 64, 2048, stream=raw_stream0)
            buf221 = reinterpret_tensor(buf200, (64, 8192), (8192, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, attn_output_49, out_37, mlp_layernorm_out_9, hidden_states_38], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf220, (64, 2048), (2048, 1), 0), _frozen_param330, out=buf221)
            buf222 = reinterpret_tensor(buf221, (2, 32, 8192), (262144, 8192, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, add_60, x_18], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf222, _frozen_param118, 524288, stream=raw_stream0)
            buf223 = reinterpret_tensor(buf220, (64, 2048), (2048, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, add_60, x_18, hidden_states_39], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf222, (64, 8192), (8192, 1), 0), _frozen_param331, out=buf223)
            buf224 = buf202; del buf202  # reuse
            buf228 = reinterpret_tensor(buf209, (2, 32, 2048), (65536, 2048, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, attn_output_49, out_37, hidden_states_39, x_19, out_39, attention_layernorm_out_10], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf224, buf216, _frozen_param114, buf223, _frozen_param120, _frozen_param121, _frozen_param122, buf228, 64, 2048, stream=raw_stream0)
            buf229 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_10, hidden_states_40], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf228, (64, 2048), (2048, 1), 0), _frozen_param332, out=buf229)
            buf230 = reinterpret_tensor(buf228, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_63, fused_qkv_10, unflatten_10, unbind_10, query_states_21, key_states_21, value_states_21, attn_output_50], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf229, _frozen_param124, buf230, 131072, stream=raw_stream0)
            buf231 = reinterpret_tensor(buf223, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_63, fused_qkv_10, unflatten_10, unbind_10, query_states_21, key_states_21, value_states_21, attn_output_50], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf229, _frozen_param124, buf231, 131072, stream=raw_stream0)
            buf232 = reinterpret_tensor(buf216, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_63, fused_qkv_10, unflatten_10, unbind_10, query_states_21, key_states_21, value_states_21, attn_output_50], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf229, _frozen_param124, buf232, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_40, add_63, fused_qkv_10, unflatten_10, unbind_10, query_states_21, key_states_21, value_states_21, attn_output_50], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf233 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf230, buf231, buf232, buf9, False, scale=0.125)
            del buf230
            buf234 = buf233[0]
            assert_tensor_metadata(buf234, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf234, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf233
            buf238 = reinterpret_tensor(buf232, (64, 2048), (2048, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_23, hidden_states_41], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf234, (64, 2048), (2048, 1), 0), _frozen_param333, out=buf238)
            buf242 = reinterpret_tensor(buf234, (2, 32, 2048), (65536, 2048, 1), 0); del buf234  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, attn_output_54, out_41, mlp_layernorm_out_10], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf224, buf238, _frozen_param126, _frozen_param127, _frozen_param128, buf242, 64, 2048, stream=raw_stream0)
            buf243 = reinterpret_tensor(buf222, (64, 8192), (8192, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, attn_output_54, out_41, mlp_layernorm_out_10, hidden_states_42], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf242, (64, 2048), (2048, 1), 0), _frozen_param334, out=buf243)
            buf244 = reinterpret_tensor(buf243, (2, 32, 8192), (262144, 8192, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, add_66, x_20], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf244, _frozen_param130, 524288, stream=raw_stream0)
            buf245 = reinterpret_tensor(buf242, (64, 2048), (2048, 1), 0); del buf242  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, add_66, x_20, hidden_states_43], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf244, (64, 8192), (8192, 1), 0), _frozen_param335, out=buf245)
            buf246 = buf224; del buf224  # reuse
            buf250 = reinterpret_tensor(buf231, (2, 32, 2048), (65536, 2048, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, attn_output_54, out_41, hidden_states_43, x_21, out_43, attention_layernorm_out_11], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf246, buf238, _frozen_param126, buf245, _frozen_param132, _frozen_param133, _frozen_param134, buf250, 64, 2048, stream=raw_stream0)
            buf251 = buf229; del buf229  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_11, hidden_states_44], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf250, (64, 2048), (2048, 1), 0), _frozen_param336, out=buf251)
            buf252 = reinterpret_tensor(buf250, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, add_69, fused_qkv_11, unflatten_11, unbind_11, query_states_23, key_states_23, value_states_23, attn_output_55], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf251, _frozen_param136, buf252, 131072, stream=raw_stream0)
            buf253 = reinterpret_tensor(buf245, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf245  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, add_69, fused_qkv_11, unflatten_11, unbind_11, query_states_23, key_states_23, value_states_23, attn_output_55], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf251, _frozen_param136, buf253, 131072, stream=raw_stream0)
            buf254 = reinterpret_tensor(buf238, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, add_69, fused_qkv_11, unflatten_11, unbind_11, query_states_23, key_states_23, value_states_23, attn_output_55], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf251, _frozen_param136, buf254, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_44, add_69, fused_qkv_11, unflatten_11, unbind_11, query_states_23, key_states_23, value_states_23, attn_output_55], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf255 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf252, buf253, buf254, buf9, False, scale=0.125)
            del buf252
            buf256 = buf255[0]
            assert_tensor_metadata(buf256, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf256, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf255
            buf260 = reinterpret_tensor(buf254, (64, 2048), (2048, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_25, hidden_states_45], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf256, (64, 2048), (2048, 1), 0), _frozen_param337, out=buf260)
            buf264 = reinterpret_tensor(buf256, (2, 32, 2048), (65536, 2048, 1), 0); del buf256  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, attn_output_59, out_45, mlp_layernorm_out_11], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf246, buf260, _frozen_param138, _frozen_param139, _frozen_param140, buf264, 64, 2048, stream=raw_stream0)
            buf265 = reinterpret_tensor(buf244, (64, 8192), (8192, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, attn_output_59, out_45, mlp_layernorm_out_11, hidden_states_46], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf264, (64, 2048), (2048, 1), 0), _frozen_param338, out=buf265)
            buf266 = reinterpret_tensor(buf265, (2, 32, 8192), (262144, 8192, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, add_72, x_22], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf266, _frozen_param142, 524288, stream=raw_stream0)
            buf267 = reinterpret_tensor(buf264, (64, 2048), (2048, 1), 0); del buf264  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, add_72, x_22, hidden_states_47], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf266, (64, 8192), (8192, 1), 0), _frozen_param339, out=buf267)
            buf268 = buf246; del buf246  # reuse
            buf272 = reinterpret_tensor(buf253, (2, 32, 2048), (65536, 2048, 1), 0); del buf253  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, attn_output_59, out_45, hidden_states_47, x_23, out_47, attention_layernorm_out_12], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf268, buf260, _frozen_param138, buf267, _frozen_param144, _frozen_param145, _frozen_param146, buf272, 64, 2048, stream=raw_stream0)
            buf273 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_12, hidden_states_48], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf272, (64, 2048), (2048, 1), 0), _frozen_param340, out=buf273)
            buf274 = reinterpret_tensor(buf272, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf272  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_75, fused_qkv_12, unflatten_12, unbind_12, query_states_25, key_states_25, value_states_25, attn_output_60], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf273, _frozen_param148, buf274, 131072, stream=raw_stream0)
            buf275 = reinterpret_tensor(buf267, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_75, fused_qkv_12, unflatten_12, unbind_12, query_states_25, key_states_25, value_states_25, attn_output_60], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf273, _frozen_param148, buf275, 131072, stream=raw_stream0)
            buf276 = reinterpret_tensor(buf260, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf260  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_75, fused_qkv_12, unflatten_12, unbind_12, query_states_25, key_states_25, value_states_25, attn_output_60], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf273, _frozen_param148, buf276, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_48, add_75, fused_qkv_12, unflatten_12, unbind_12, query_states_25, key_states_25, value_states_25, attn_output_60], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf277 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf274, buf275, buf276, buf9, False, scale=0.125)
            del buf274
            buf278 = buf277[0]
            assert_tensor_metadata(buf278, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf278, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf277
            buf282 = reinterpret_tensor(buf276, (64, 2048), (2048, 1), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_27, hidden_states_49], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf278, (64, 2048), (2048, 1), 0), _frozen_param341, out=buf282)
            buf286 = reinterpret_tensor(buf278, (2, 32, 2048), (65536, 2048, 1), 0); del buf278  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, attn_output_64, out_49, mlp_layernorm_out_12], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf268, buf282, _frozen_param150, _frozen_param151, _frozen_param152, buf286, 64, 2048, stream=raw_stream0)
            buf287 = reinterpret_tensor(buf266, (64, 8192), (8192, 1), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, attn_output_64, out_49, mlp_layernorm_out_12, hidden_states_50], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf286, (64, 2048), (2048, 1), 0), _frozen_param342, out=buf287)
            buf288 = reinterpret_tensor(buf287, (2, 32, 8192), (262144, 8192, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, add_78, x_24], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf288, _frozen_param154, 524288, stream=raw_stream0)
            buf289 = reinterpret_tensor(buf286, (64, 2048), (2048, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, add_78, x_24, hidden_states_51], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf288, (64, 8192), (8192, 1), 0), _frozen_param343, out=buf289)
            buf290 = buf268; del buf268  # reuse
            buf294 = reinterpret_tensor(buf275, (2, 32, 2048), (65536, 2048, 1), 0); del buf275  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, attn_output_64, out_49, hidden_states_51, x_25, out_51, attention_layernorm_out_13], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf290, buf282, _frozen_param150, buf289, _frozen_param156, _frozen_param157, _frozen_param158, buf294, 64, 2048, stream=raw_stream0)
            buf295 = buf273; del buf273  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_13, hidden_states_52], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf294, (64, 2048), (2048, 1), 0), _frozen_param344, out=buf295)
            buf296 = reinterpret_tensor(buf294, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, add_81, fused_qkv_13, unflatten_13, unbind_13, query_states_27, key_states_27, value_states_27, attn_output_65], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf295, _frozen_param160, buf296, 131072, stream=raw_stream0)
            buf297 = reinterpret_tensor(buf289, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, add_81, fused_qkv_13, unflatten_13, unbind_13, query_states_27, key_states_27, value_states_27, attn_output_65], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf295, _frozen_param160, buf297, 131072, stream=raw_stream0)
            buf298 = reinterpret_tensor(buf282, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, add_81, fused_qkv_13, unflatten_13, unbind_13, query_states_27, key_states_27, value_states_27, attn_output_65], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf295, _frozen_param160, buf298, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_52, add_81, fused_qkv_13, unflatten_13, unbind_13, query_states_27, key_states_27, value_states_27, attn_output_65], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf299 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf296, buf297, buf298, buf9, False, scale=0.125)
            del buf296
            buf300 = buf299[0]
            assert_tensor_metadata(buf300, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf300, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf299
            buf304 = reinterpret_tensor(buf298, (64, 2048), (2048, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_29, hidden_states_53], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf300, (64, 2048), (2048, 1), 0), _frozen_param345, out=buf304)
            buf308 = reinterpret_tensor(buf300, (2, 32, 2048), (65536, 2048, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, attn_output_69, out_53, mlp_layernorm_out_13], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf290, buf304, _frozen_param162, _frozen_param163, _frozen_param164, buf308, 64, 2048, stream=raw_stream0)
            buf309 = reinterpret_tensor(buf288, (64, 8192), (8192, 1), 0); del buf288  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, attn_output_69, out_53, mlp_layernorm_out_13, hidden_states_54], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf308, (64, 2048), (2048, 1), 0), _frozen_param346, out=buf309)
            buf310 = reinterpret_tensor(buf309, (2, 32, 8192), (262144, 8192, 1), 0); del buf309  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, add_84, x_26], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf310, _frozen_param166, 524288, stream=raw_stream0)
            buf311 = reinterpret_tensor(buf308, (64, 2048), (2048, 1), 0); del buf308  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, add_84, x_26, hidden_states_55], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf310, (64, 8192), (8192, 1), 0), _frozen_param347, out=buf311)
            buf312 = buf290; del buf290  # reuse
            buf316 = reinterpret_tensor(buf297, (2, 32, 2048), (65536, 2048, 1), 0); del buf297  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, attn_output_69, out_53, hidden_states_55, x_27, out_55, attention_layernorm_out_14], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf312, buf304, _frozen_param162, buf311, _frozen_param168, _frozen_param169, _frozen_param170, buf316, 64, 2048, stream=raw_stream0)
            buf317 = buf295; del buf295  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_14, hidden_states_56], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf316, (64, 2048), (2048, 1), 0), _frozen_param348, out=buf317)
            buf318 = reinterpret_tensor(buf316, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_87, fused_qkv_14, unflatten_14, unbind_14, query_states_29, key_states_29, value_states_29, attn_output_70], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf317, _frozen_param172, buf318, 131072, stream=raw_stream0)
            buf319 = reinterpret_tensor(buf311, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf311  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_87, fused_qkv_14, unflatten_14, unbind_14, query_states_29, key_states_29, value_states_29, attn_output_70], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf317, _frozen_param172, buf319, 131072, stream=raw_stream0)
            buf320 = reinterpret_tensor(buf304, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf304  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_87, fused_qkv_14, unflatten_14, unbind_14, query_states_29, key_states_29, value_states_29, attn_output_70], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf317, _frozen_param172, buf320, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_56, add_87, fused_qkv_14, unflatten_14, unbind_14, query_states_29, key_states_29, value_states_29, attn_output_70], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf321 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf318, buf319, buf320, buf9, False, scale=0.125)
            del buf318
            buf322 = buf321[0]
            assert_tensor_metadata(buf322, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf322, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf321
            buf326 = reinterpret_tensor(buf320, (64, 2048), (2048, 1), 0); del buf320  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_31, hidden_states_57], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf322, (64, 2048), (2048, 1), 0), _frozen_param349, out=buf326)
            buf330 = reinterpret_tensor(buf322, (2, 32, 2048), (65536, 2048, 1), 0); del buf322  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, attn_output_74, out_57, mlp_layernorm_out_14], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf312, buf326, _frozen_param174, _frozen_param175, _frozen_param176, buf330, 64, 2048, stream=raw_stream0)
            buf331 = reinterpret_tensor(buf310, (64, 8192), (8192, 1), 0); del buf310  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, attn_output_74, out_57, mlp_layernorm_out_14, hidden_states_58], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf330, (64, 2048), (2048, 1), 0), _frozen_param350, out=buf331)
            buf332 = reinterpret_tensor(buf331, (2, 32, 8192), (262144, 8192, 1), 0); del buf331  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, add_90, x_28], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf332, _frozen_param178, 524288, stream=raw_stream0)
            buf333 = reinterpret_tensor(buf330, (64, 2048), (2048, 1), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, add_90, x_28, hidden_states_59], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf332, (64, 8192), (8192, 1), 0), _frozen_param351, out=buf333)
            buf334 = buf312; del buf312  # reuse
            buf338 = reinterpret_tensor(buf319, (2, 32, 2048), (65536, 2048, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, attn_output_74, out_57, hidden_states_59, x_29, out_59, attention_layernorm_out_15], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf334, buf326, _frozen_param174, buf333, _frozen_param180, _frozen_param181, _frozen_param182, buf338, 64, 2048, stream=raw_stream0)
            buf339 = buf317; del buf317  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_15, hidden_states_60], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf338, (64, 2048), (2048, 1), 0), _frozen_param352, out=buf339)
            buf340 = reinterpret_tensor(buf338, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf338  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, add_93, fused_qkv_15, unflatten_15, unbind_15, query_states_31, key_states_31, value_states_31, attn_output_75], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf339, _frozen_param184, buf340, 131072, stream=raw_stream0)
            buf341 = reinterpret_tensor(buf333, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf333  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, add_93, fused_qkv_15, unflatten_15, unbind_15, query_states_31, key_states_31, value_states_31, attn_output_75], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf339, _frozen_param184, buf341, 131072, stream=raw_stream0)
            buf342 = reinterpret_tensor(buf326, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf326  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, add_93, fused_qkv_15, unflatten_15, unbind_15, query_states_31, key_states_31, value_states_31, attn_output_75], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf339, _frozen_param184, buf342, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_60, add_93, fused_qkv_15, unflatten_15, unbind_15, query_states_31, key_states_31, value_states_31, attn_output_75], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf343 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf340, buf341, buf342, buf9, False, scale=0.125)
            del buf340
            buf344 = buf343[0]
            assert_tensor_metadata(buf344, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf344, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf343
            buf348 = reinterpret_tensor(buf342, (64, 2048), (2048, 1), 0); del buf342  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_33, hidden_states_61], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf344, (64, 2048), (2048, 1), 0), _frozen_param353, out=buf348)
            buf352 = reinterpret_tensor(buf344, (2, 32, 2048), (65536, 2048, 1), 0); del buf344  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, attn_output_79, out_61, mlp_layernorm_out_15], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf334, buf348, _frozen_param186, _frozen_param187, _frozen_param188, buf352, 64, 2048, stream=raw_stream0)
            buf353 = reinterpret_tensor(buf332, (64, 8192), (8192, 1), 0); del buf332  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, attn_output_79, out_61, mlp_layernorm_out_15, hidden_states_62], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf352, (64, 2048), (2048, 1), 0), _frozen_param354, out=buf353)
            buf354 = reinterpret_tensor(buf353, (2, 32, 8192), (262144, 8192, 1), 0); del buf353  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, add_96, x_30], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf354, _frozen_param190, 524288, stream=raw_stream0)
            buf355 = reinterpret_tensor(buf352, (64, 2048), (2048, 1), 0); del buf352  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, add_96, x_30, hidden_states_63], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf354, (64, 8192), (8192, 1), 0), _frozen_param355, out=buf355)
            buf356 = buf334; del buf334  # reuse
            buf360 = reinterpret_tensor(buf341, (2, 32, 2048), (65536, 2048, 1), 0); del buf341  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, attn_output_79, out_61, hidden_states_63, x_31, out_63, attention_layernorm_out_16], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf356, buf348, _frozen_param186, buf355, _frozen_param192, _frozen_param193, _frozen_param194, buf360, 64, 2048, stream=raw_stream0)
            buf361 = buf339; del buf339  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_16, hidden_states_64], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf360, (64, 2048), (2048, 1), 0), _frozen_param356, out=buf361)
            buf362 = reinterpret_tensor(buf360, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf360  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_99, fused_qkv_16, unflatten_16, unbind_16, query_states_33, key_states_33, value_states_33, attn_output_80], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf361, _frozen_param196, buf362, 131072, stream=raw_stream0)
            buf363 = reinterpret_tensor(buf355, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf355  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_99, fused_qkv_16, unflatten_16, unbind_16, query_states_33, key_states_33, value_states_33, attn_output_80], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf361, _frozen_param196, buf363, 131072, stream=raw_stream0)
            buf364 = reinterpret_tensor(buf348, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf348  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_99, fused_qkv_16, unflatten_16, unbind_16, query_states_33, key_states_33, value_states_33, attn_output_80], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf361, _frozen_param196, buf364, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_64, add_99, fused_qkv_16, unflatten_16, unbind_16, query_states_33, key_states_33, value_states_33, attn_output_80], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf365 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf362, buf363, buf364, buf9, False, scale=0.125)
            del buf362
            buf366 = buf365[0]
            assert_tensor_metadata(buf366, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf366, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf365
            buf370 = reinterpret_tensor(buf364, (64, 2048), (2048, 1), 0); del buf364  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_35, hidden_states_65], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf366, (64, 2048), (2048, 1), 0), _frozen_param357, out=buf370)
            buf374 = reinterpret_tensor(buf366, (2, 32, 2048), (65536, 2048, 1), 0); del buf366  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, attn_output_84, out_65, mlp_layernorm_out_16], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf356, buf370, _frozen_param198, _frozen_param199, _frozen_param200, buf374, 64, 2048, stream=raw_stream0)
            buf375 = reinterpret_tensor(buf354, (64, 8192), (8192, 1), 0); del buf354  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, attn_output_84, out_65, mlp_layernorm_out_16, hidden_states_66], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf374, (64, 2048), (2048, 1), 0), _frozen_param358, out=buf375)
            buf376 = reinterpret_tensor(buf375, (2, 32, 8192), (262144, 8192, 1), 0); del buf375  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, add_102, x_32], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf376, _frozen_param202, 524288, stream=raw_stream0)
            buf377 = reinterpret_tensor(buf374, (64, 2048), (2048, 1), 0); del buf374  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, add_102, x_32, hidden_states_67], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf376, (64, 8192), (8192, 1), 0), _frozen_param359, out=buf377)
            buf378 = buf356; del buf356  # reuse
            buf382 = reinterpret_tensor(buf363, (2, 32, 2048), (65536, 2048, 1), 0); del buf363  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, attn_output_84, out_65, hidden_states_67, x_33, out_67, attention_layernorm_out_17], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf378, buf370, _frozen_param198, buf377, _frozen_param204, _frozen_param205, _frozen_param206, buf382, 64, 2048, stream=raw_stream0)
            buf383 = buf361; del buf361  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_17, hidden_states_68], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf382, (64, 2048), (2048, 1), 0), _frozen_param360, out=buf383)
            buf384 = reinterpret_tensor(buf382, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf382  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, add_105, fused_qkv_17, unflatten_17, unbind_17, query_states_35, key_states_35, value_states_35, attn_output_85], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf383, _frozen_param208, buf384, 131072, stream=raw_stream0)
            buf385 = reinterpret_tensor(buf377, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf377  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, add_105, fused_qkv_17, unflatten_17, unbind_17, query_states_35, key_states_35, value_states_35, attn_output_85], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf383, _frozen_param208, buf385, 131072, stream=raw_stream0)
            buf386 = reinterpret_tensor(buf370, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, add_105, fused_qkv_17, unflatten_17, unbind_17, query_states_35, key_states_35, value_states_35, attn_output_85], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf383, _frozen_param208, buf386, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_68, add_105, fused_qkv_17, unflatten_17, unbind_17, query_states_35, key_states_35, value_states_35, attn_output_85], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf387 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf384, buf385, buf386, buf9, False, scale=0.125)
            del buf384
            buf388 = buf387[0]
            assert_tensor_metadata(buf388, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf388, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf387
            buf392 = reinterpret_tensor(buf386, (64, 2048), (2048, 1), 0); del buf386  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_37, hidden_states_69], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf388, (64, 2048), (2048, 1), 0), _frozen_param361, out=buf392)
            buf396 = reinterpret_tensor(buf388, (2, 32, 2048), (65536, 2048, 1), 0); del buf388  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, attn_output_89, out_69, mlp_layernorm_out_17], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf378, buf392, _frozen_param210, _frozen_param211, _frozen_param212, buf396, 64, 2048, stream=raw_stream0)
            buf397 = reinterpret_tensor(buf376, (64, 8192), (8192, 1), 0); del buf376  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, attn_output_89, out_69, mlp_layernorm_out_17, hidden_states_70], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf396, (64, 2048), (2048, 1), 0), _frozen_param362, out=buf397)
            buf398 = reinterpret_tensor(buf397, (2, 32, 8192), (262144, 8192, 1), 0); del buf397  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, add_108, x_34], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf398, _frozen_param214, 524288, stream=raw_stream0)
            buf399 = reinterpret_tensor(buf396, (64, 2048), (2048, 1), 0); del buf396  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, add_108, x_34, hidden_states_71], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf398, (64, 8192), (8192, 1), 0), _frozen_param363, out=buf399)
            buf400 = buf378; del buf378  # reuse
            buf404 = reinterpret_tensor(buf385, (2, 32, 2048), (65536, 2048, 1), 0); del buf385  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, attn_output_89, out_69, hidden_states_71, x_35, out_71, attention_layernorm_out_18], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf400, buf392, _frozen_param210, buf399, _frozen_param216, _frozen_param217, _frozen_param218, buf404, 64, 2048, stream=raw_stream0)
            buf405 = buf383; del buf383  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_18, hidden_states_72], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf404, (64, 2048), (2048, 1), 0), _frozen_param364, out=buf405)
            buf406 = reinterpret_tensor(buf404, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf404  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_111, fused_qkv_18, unflatten_18, unbind_18, query_states_37, key_states_37, value_states_37, attn_output_90], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf405, _frozen_param220, buf406, 131072, stream=raw_stream0)
            buf407 = reinterpret_tensor(buf399, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf399  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_111, fused_qkv_18, unflatten_18, unbind_18, query_states_37, key_states_37, value_states_37, attn_output_90], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf405, _frozen_param220, buf407, 131072, stream=raw_stream0)
            buf408 = reinterpret_tensor(buf392, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf392  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_111, fused_qkv_18, unflatten_18, unbind_18, query_states_37, key_states_37, value_states_37, attn_output_90], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf405, _frozen_param220, buf408, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_72, add_111, fused_qkv_18, unflatten_18, unbind_18, query_states_37, key_states_37, value_states_37, attn_output_90], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf409 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf406, buf407, buf408, buf9, False, scale=0.125)
            del buf406
            buf410 = buf409[0]
            assert_tensor_metadata(buf410, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf410, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf409
            buf414 = reinterpret_tensor(buf408, (64, 2048), (2048, 1), 0); del buf408  # reuse
            # Topologically Sorted Source Nodes: [transpose_75, reshape_39, hidden_states_73], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf410, (64, 2048), (2048, 1), 0), _frozen_param365, out=buf414)
            buf418 = reinterpret_tensor(buf410, (2, 32, 2048), (65536, 2048, 1), 0); del buf410  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, attn_output_94, out_73, mlp_layernorm_out_18], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf400, buf414, _frozen_param222, _frozen_param223, _frozen_param224, buf418, 64, 2048, stream=raw_stream0)
            buf419 = reinterpret_tensor(buf398, (64, 8192), (8192, 1), 0); del buf398  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, attn_output_94, out_73, mlp_layernorm_out_18, hidden_states_74], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf418, (64, 2048), (2048, 1), 0), _frozen_param366, out=buf419)
            buf420 = reinterpret_tensor(buf419, (2, 32, 8192), (262144, 8192, 1), 0); del buf419  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, add_114, x_36], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf420, _frozen_param226, 524288, stream=raw_stream0)
            buf421 = reinterpret_tensor(buf418, (64, 2048), (2048, 1), 0); del buf418  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, add_114, x_36, hidden_states_75], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf420, (64, 8192), (8192, 1), 0), _frozen_param367, out=buf421)
            buf422 = buf400; del buf400  # reuse
            buf426 = reinterpret_tensor(buf407, (2, 32, 2048), (65536, 2048, 1), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, attn_output_94, out_73, hidden_states_75, x_37, out_75, attention_layernorm_out_19], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf422, buf414, _frozen_param222, buf421, _frozen_param228, _frozen_param229, _frozen_param230, buf426, 64, 2048, stream=raw_stream0)
            buf427 = buf405; del buf405  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_19, hidden_states_76], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf426, (64, 2048), (2048, 1), 0), _frozen_param368, out=buf427)
            buf428 = reinterpret_tensor(buf426, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf426  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, add_117, fused_qkv_19, unflatten_19, unbind_19, query_states_39, key_states_39, value_states_39, attn_output_95], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf427, _frozen_param232, buf428, 131072, stream=raw_stream0)
            buf429 = reinterpret_tensor(buf421, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf421  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, add_117, fused_qkv_19, unflatten_19, unbind_19, query_states_39, key_states_39, value_states_39, attn_output_95], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf427, _frozen_param232, buf429, 131072, stream=raw_stream0)
            buf430 = reinterpret_tensor(buf414, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf414  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, add_117, fused_qkv_19, unflatten_19, unbind_19, query_states_39, key_states_39, value_states_39, attn_output_95], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf427, _frozen_param232, buf430, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_76, add_117, fused_qkv_19, unflatten_19, unbind_19, query_states_39, key_states_39, value_states_39, attn_output_95], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf431 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf428, buf429, buf430, buf9, False, scale=0.125)
            del buf428
            buf432 = buf431[0]
            assert_tensor_metadata(buf432, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf432, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf431
            buf436 = reinterpret_tensor(buf430, (64, 2048), (2048, 1), 0); del buf430  # reuse
            # Topologically Sorted Source Nodes: [transpose_79, reshape_41, hidden_states_77], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf432, (64, 2048), (2048, 1), 0), _frozen_param369, out=buf436)
            buf440 = reinterpret_tensor(buf432, (2, 32, 2048), (65536, 2048, 1), 0); del buf432  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, attn_output_99, out_77, mlp_layernorm_out_19], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf422, buf436, _frozen_param234, _frozen_param235, _frozen_param236, buf440, 64, 2048, stream=raw_stream0)
            buf441 = reinterpret_tensor(buf420, (64, 8192), (8192, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, attn_output_99, out_77, mlp_layernorm_out_19, hidden_states_78], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf440, (64, 2048), (2048, 1), 0), _frozen_param370, out=buf441)
            buf442 = reinterpret_tensor(buf441, (2, 32, 8192), (262144, 8192, 1), 0); del buf441  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, add_120, x_38], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf442, _frozen_param238, 524288, stream=raw_stream0)
            buf443 = reinterpret_tensor(buf440, (64, 2048), (2048, 1), 0); del buf440  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, add_120, x_38, hidden_states_79], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf442, (64, 8192), (8192, 1), 0), _frozen_param371, out=buf443)
            buf444 = buf422; del buf422  # reuse
            buf448 = reinterpret_tensor(buf429, (2, 32, 2048), (65536, 2048, 1), 0); del buf429  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, attn_output_99, out_77, hidden_states_79, x_39, out_79, attention_layernorm_out_20], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf444, buf436, _frozen_param234, buf443, _frozen_param240, _frozen_param241, _frozen_param242, buf448, 64, 2048, stream=raw_stream0)
            buf449 = buf427; del buf427  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_20, hidden_states_80], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf448, (64, 2048), (2048, 1), 0), _frozen_param372, out=buf449)
            buf450 = reinterpret_tensor(buf448, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf448  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_123, fused_qkv_20, unflatten_20, unbind_20, query_states_41, key_states_41, value_states_41, attn_output_100], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf449, _frozen_param244, buf450, 131072, stream=raw_stream0)
            buf451 = reinterpret_tensor(buf443, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf443  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_123, fused_qkv_20, unflatten_20, unbind_20, query_states_41, key_states_41, value_states_41, attn_output_100], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf449, _frozen_param244, buf451, 131072, stream=raw_stream0)
            buf452 = reinterpret_tensor(buf436, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf436  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_123, fused_qkv_20, unflatten_20, unbind_20, query_states_41, key_states_41, value_states_41, attn_output_100], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf449, _frozen_param244, buf452, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_80, add_123, fused_qkv_20, unflatten_20, unbind_20, query_states_41, key_states_41, value_states_41, attn_output_100], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf453 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf450, buf451, buf452, buf9, False, scale=0.125)
            del buf450
            buf454 = buf453[0]
            assert_tensor_metadata(buf454, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf454, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf453
            buf458 = reinterpret_tensor(buf452, (64, 2048), (2048, 1), 0); del buf452  # reuse
            # Topologically Sorted Source Nodes: [transpose_83, reshape_43, hidden_states_81], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf454, (64, 2048), (2048, 1), 0), _frozen_param373, out=buf458)
            buf462 = reinterpret_tensor(buf454, (2, 32, 2048), (65536, 2048, 1), 0); del buf454  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, attn_output_104, out_81, mlp_layernorm_out_20], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf444, buf458, _frozen_param246, _frozen_param247, _frozen_param248, buf462, 64, 2048, stream=raw_stream0)
            buf463 = reinterpret_tensor(buf442, (64, 8192), (8192, 1), 0); del buf442  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, attn_output_104, out_81, mlp_layernorm_out_20, hidden_states_82], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf462, (64, 2048), (2048, 1), 0), _frozen_param374, out=buf463)
            buf464 = reinterpret_tensor(buf463, (2, 32, 8192), (262144, 8192, 1), 0); del buf463  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, add_126, x_40], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf464, _frozen_param250, 524288, stream=raw_stream0)
            buf465 = reinterpret_tensor(buf462, (64, 2048), (2048, 1), 0); del buf462  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, add_126, x_40, hidden_states_83], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf464, (64, 8192), (8192, 1), 0), _frozen_param375, out=buf465)
            buf466 = buf444; del buf444  # reuse
            buf470 = reinterpret_tensor(buf451, (2, 32, 2048), (65536, 2048, 1), 0); del buf451  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, attn_output_104, out_81, hidden_states_83, x_41, out_83, attention_layernorm_out_21], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf466, buf458, _frozen_param246, buf465, _frozen_param252, _frozen_param253, _frozen_param254, buf470, 64, 2048, stream=raw_stream0)
            buf471 = buf449; del buf449  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_21, hidden_states_84], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf470, (64, 2048), (2048, 1), 0), _frozen_param376, out=buf471)
            buf472 = reinterpret_tensor(buf470, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, add_129, fused_qkv_21, unflatten_21, unbind_21, query_states_43, key_states_43, value_states_43, attn_output_105], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf471, _frozen_param256, buf472, 131072, stream=raw_stream0)
            buf473 = reinterpret_tensor(buf465, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf465  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, add_129, fused_qkv_21, unflatten_21, unbind_21, query_states_43, key_states_43, value_states_43, attn_output_105], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf471, _frozen_param256, buf473, 131072, stream=raw_stream0)
            buf474 = reinterpret_tensor(buf458, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf458  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, add_129, fused_qkv_21, unflatten_21, unbind_21, query_states_43, key_states_43, value_states_43, attn_output_105], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf471, _frozen_param256, buf474, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_84, add_129, fused_qkv_21, unflatten_21, unbind_21, query_states_43, key_states_43, value_states_43, attn_output_105], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf475 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf472, buf473, buf474, buf9, False, scale=0.125)
            del buf472
            buf476 = buf475[0]
            assert_tensor_metadata(buf476, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf476, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf475
            buf480 = reinterpret_tensor(buf474, (64, 2048), (2048, 1), 0); del buf474  # reuse
            # Topologically Sorted Source Nodes: [transpose_87, reshape_45, hidden_states_85], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf476, (64, 2048), (2048, 1), 0), _frozen_param377, out=buf480)
            buf484 = reinterpret_tensor(buf476, (2, 32, 2048), (65536, 2048, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, attn_output_109, out_85, mlp_layernorm_out_21], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf466, buf480, _frozen_param258, _frozen_param259, _frozen_param260, buf484, 64, 2048, stream=raw_stream0)
            buf485 = reinterpret_tensor(buf464, (64, 8192), (8192, 1), 0); del buf464  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, attn_output_109, out_85, mlp_layernorm_out_21, hidden_states_86], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf484, (64, 2048), (2048, 1), 0), _frozen_param378, out=buf485)
            buf486 = reinterpret_tensor(buf485, (2, 32, 8192), (262144, 8192, 1), 0); del buf485  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, add_132, x_42], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf486, _frozen_param262, 524288, stream=raw_stream0)
            buf487 = reinterpret_tensor(buf484, (64, 2048), (2048, 1), 0); del buf484  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, add_132, x_42, hidden_states_87], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf486, (64, 8192), (8192, 1), 0), _frozen_param379, out=buf487)
            buf488 = buf466; del buf466  # reuse
            buf492 = reinterpret_tensor(buf473, (2, 32, 2048), (65536, 2048, 1), 0); del buf473  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, attn_output_109, out_85, hidden_states_87, x_43, out_87, attention_layernorm_out_22], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf488, buf480, _frozen_param258, buf487, _frozen_param264, _frozen_param265, _frozen_param266, buf492, 64, 2048, stream=raw_stream0)
            buf493 = buf471; del buf471  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_22, hidden_states_88], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf492, (64, 2048), (2048, 1), 0), _frozen_param380, out=buf493)
            buf494 = reinterpret_tensor(buf492, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf492  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_135, fused_qkv_22, unflatten_22, unbind_22, query_states_45, key_states_45, value_states_45, attn_output_110], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf493, _frozen_param268, buf494, 131072, stream=raw_stream0)
            buf495 = reinterpret_tensor(buf487, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf487  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_135, fused_qkv_22, unflatten_22, unbind_22, query_states_45, key_states_45, value_states_45, attn_output_110], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf493, _frozen_param268, buf495, 131072, stream=raw_stream0)
            buf496 = reinterpret_tensor(buf480, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf480  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_135, fused_qkv_22, unflatten_22, unbind_22, query_states_45, key_states_45, value_states_45, attn_output_110], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf493, _frozen_param268, buf496, 131072, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states_88, add_135, fused_qkv_22, unflatten_22, unbind_22, query_states_45, key_states_45, value_states_45, attn_output_110], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf497 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf494, buf495, buf496, buf9, False, scale=0.125)
            del buf494
            buf498 = buf497[0]
            assert_tensor_metadata(buf498, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf498, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf497
            buf502 = reinterpret_tensor(buf496, (64, 2048), (2048, 1), 0); del buf496  # reuse
            # Topologically Sorted Source Nodes: [transpose_91, reshape_47, hidden_states_89], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf498, (64, 2048), (2048, 1), 0), _frozen_param381, out=buf502)
            buf506 = reinterpret_tensor(buf498, (2, 32, 2048), (65536, 2048, 1), 0); del buf498  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, attn_output_114, out_89, mlp_layernorm_out_22], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf488, buf502, _frozen_param270, _frozen_param271, _frozen_param272, buf506, 64, 2048, stream=raw_stream0)
            buf507 = reinterpret_tensor(buf486, (64, 8192), (8192, 1), 0); del buf486  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, attn_output_114, out_89, mlp_layernorm_out_22, hidden_states_90], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf506, (64, 2048), (2048, 1), 0), _frozen_param382, out=buf507)
            buf508 = reinterpret_tensor(buf507, (2, 32, 8192), (262144, 8192, 1), 0); del buf507  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, add_138, x_44], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf508, _frozen_param274, 524288, stream=raw_stream0)
            buf509 = reinterpret_tensor(buf506, (64, 2048), (2048, 1), 0); del buf506  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, add_138, x_44, hidden_states_91], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf508, (64, 8192), (8192, 1), 0), _frozen_param383, out=buf509)
            buf510 = buf488; del buf488  # reuse
            buf514 = reinterpret_tensor(buf495, (2, 32, 2048), (65536, 2048, 1), 0); del buf495  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, attn_output_114, out_89, hidden_states_91, x_45, out_91, attention_layernorm_out_23], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_12.run(buf510, buf502, _frozen_param270, buf509, _frozen_param276, _frozen_param277, _frozen_param278, buf514, 64, 2048, stream=raw_stream0)
            buf515 = buf493; del buf493  # reuse
            # Topologically Sorted Source Nodes: [attention_layernorm_out_23, hidden_states_92], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf514, (64, 2048), (2048, 1), 0), _frozen_param384, out=buf515)
            buf516 = reinterpret_tensor(buf514, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf514  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, add_141, fused_qkv_23, unflatten_23, unbind_23, query_states_47, key_states_47, value_states_47, attn_output_115], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_5.run(buf515, _frozen_param280, buf516, 131072, stream=raw_stream0)
            buf517 = reinterpret_tensor(buf509, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf509  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, add_141, fused_qkv_23, unflatten_23, unbind_23, query_states_47, key_states_47, value_states_47, attn_output_115], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_6.run(buf515, _frozen_param280, buf517, 131072, stream=raw_stream0)
            buf518 = reinterpret_tensor(buf502, (2, 32, 32, 64), (65536, 64, 2048, 1), 0); del buf502  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, add_141, fused_qkv_23, unflatten_23, unbind_23, query_states_47, key_states_47, value_states_47, attn_output_115], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_transpose_unbind_view_7.run(buf515, _frozen_param280, buf518, 131072, stream=raw_stream0)
            del buf515
            # Topologically Sorted Source Nodes: [hidden_states_92, add_141, fused_qkv_23, unflatten_23, unbind_23, query_states_47, key_states_47, value_states_47, attn_output_115], Original ATen: [aten._unsafe_view, aten.add, aten.view, aten.unbind, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf519 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf516, buf517, buf518, buf9, False, scale=0.125)
            del buf516
            del buf517
            del buf9
            buf520 = buf519[0]
            assert_tensor_metadata(buf520, (2, 32, 32, 64), (65536, 64, 2048, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf520, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf519
            buf524 = reinterpret_tensor(buf518, (64, 2048), (2048, 1), 0); del buf518  # reuse
            # Topologically Sorted Source Nodes: [transpose_95, reshape_49, hidden_states_93], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf520, (64, 2048), (2048, 1), 0), _frozen_param385, out=buf524)
            buf528 = reinterpret_tensor(buf520, (2, 32, 2048), (65536, 2048, 1), 0); del buf520  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, attn_output_119, out_93, mlp_layernorm_out_23], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_11.run(buf510, buf524, _frozen_param282, _frozen_param283, _frozen_param284, buf528, 64, 2048, stream=raw_stream0)
            buf529 = reinterpret_tensor(buf508, (64, 8192), (8192, 1), 0); del buf508  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, attn_output_119, out_93, mlp_layernorm_out_23, hidden_states_94], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf528, (64, 2048), (2048, 1), 0), _frozen_param386, out=buf529)
            buf530 = reinterpret_tensor(buf529, (2, 32, 8192), (262144, 8192, 1), 0); del buf529  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, add_144, x_46], Original ATen: [aten._unsafe_view, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_gelu_9.run(buf530, _frozen_param286, 524288, stream=raw_stream0)
            buf531 = reinterpret_tensor(buf528, (64, 2048), (2048, 1), 0); del buf528  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, add_144, x_46, hidden_states_95], Original ATen: [aten._unsafe_view, aten.add, aten.gelu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf530, (64, 8192), (8192, 1), 0), _frozen_param387, out=buf531)
            del buf530
            buf532 = buf510; del buf510  # reuse
            buf536 = buf532; del buf532  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, attn_output_119, out_93, hidden_states_95, x_47, out_95, hidden_states_96], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_native_layer_norm_13.run(buf536, buf524, _frozen_param282, buf531, _frozen_param288, _frozen_param289, _frozen_param290, 64, 2048, stream=raw_stream0)
            del buf524
            del buf531
            buf537 = empty_strided_cuda((64, 50304), (50304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_96, lm_logits], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf536, (64, 2048), (2048, 1), 0), _frozen_param388, out=buf537)
            del buf536
        return (reinterpret_tensor(buf537, (2, 32, 50304), (1609728, 50304, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((50304, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param7
    _frozen_param7 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param8
    _frozen_param8 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param24
    _frozen_param24 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param25
    _frozen_param25 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param40
    _frozen_param40 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param43
    _frozen_param43 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param54
    _frozen_param54 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param56
    _frozen_param56 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param58
    _frozen_param58 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param72
    _frozen_param72 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param76
    _frozen_param76 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param85
    _frozen_param85 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param86
    _frozen_param86 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param88
    _frozen_param88 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param90
    _frozen_param90 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param102
    _frozen_param102 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param103
    _frozen_param103 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param104
    _frozen_param104 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param106
    _frozen_param106 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param108
    _frozen_param108 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param112
    _frozen_param112 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param115
    _frozen_param115 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param118
    _frozen_param118 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param120
    _frozen_param120 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param121
    _frozen_param121 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param122
    _frozen_param122 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param124
    _frozen_param124 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param128
    _frozen_param128 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param133
    _frozen_param133 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param134
    _frozen_param134 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param138
    _frozen_param138 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param139
    _frozen_param139 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param145
    _frozen_param145 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param151
    _frozen_param151 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param152
    _frozen_param152 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param154
    _frozen_param154 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param156
    _frozen_param156 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param157
    _frozen_param157 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param168
    _frozen_param168 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param169
    _frozen_param169 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param170
    _frozen_param170 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param175
    _frozen_param175 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param181
    _frozen_param181 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param182
    _frozen_param182 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param184
    _frozen_param184 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param187
    _frozen_param187 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param192
    _frozen_param192 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param193
    _frozen_param193 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param198
    _frozen_param198 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param199
    _frozen_param199 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param200
    _frozen_param200 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param204
    _frozen_param204 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param205
    _frozen_param205 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param210
    _frozen_param210 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param211
    _frozen_param211 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param212
    _frozen_param212 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param216
    _frozen_param216 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param217
    _frozen_param217 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param222
    _frozen_param222 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param223
    _frozen_param223 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param229
    _frozen_param229 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param234
    _frozen_param234 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param235
    _frozen_param235 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param241
    _frozen_param241 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param246
    _frozen_param246 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param247
    _frozen_param247 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param248
    _frozen_param248 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param250
    _frozen_param250 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param256
    _frozen_param256 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param259
    _frozen_param259 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param260
    _frozen_param260 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param265
    _frozen_param265 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param266
    _frozen_param266 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param270
    _frozen_param270 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param271
    _frozen_param271 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param272
    _frozen_param272 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param277
    _frozen_param277 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((6144, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param283
    _frozen_param283 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param284
    _frozen_param284 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((8192, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param288
    _frozen_param288 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param289
    _frozen_param289 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param292
    _frozen_param292 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param296
    _frozen_param296 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param297
    _frozen_param297 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param300
    _frozen_param300 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param301
    _frozen_param301 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param302
    _frozen_param302 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param303
    _frozen_param303 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param305
    _frozen_param305 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param306
    _frozen_param306 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param307
    _frozen_param307 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param308
    _frozen_param308 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param309
    _frozen_param309 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param310
    _frozen_param310 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param311
    _frozen_param311 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param312
    _frozen_param312 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param313
    _frozen_param313 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param315
    _frozen_param315 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param316
    _frozen_param316 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param317
    _frozen_param317 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param319
    _frozen_param319 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param320
    _frozen_param320 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param321
    _frozen_param321 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param322
    _frozen_param322 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param323
    _frozen_param323 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param324
    _frozen_param324 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param325
    _frozen_param325 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param326
    _frozen_param326 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param327
    _frozen_param327 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param329
    _frozen_param329 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param330
    _frozen_param330 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param331
    _frozen_param331 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param332
    _frozen_param332 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param333
    _frozen_param333 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param334
    _frozen_param334 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param336
    _frozen_param336 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param337
    _frozen_param337 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param340
    _frozen_param340 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param341
    _frozen_param341 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param342
    _frozen_param342 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param343
    _frozen_param343 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param344
    _frozen_param344 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param345
    _frozen_param345 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param346
    _frozen_param346 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param347
    _frozen_param347 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param348
    _frozen_param348 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param350
    _frozen_param350 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param351
    _frozen_param351 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param352
    _frozen_param352 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param353
    _frozen_param353 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param355
    _frozen_param355 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param356
    _frozen_param356 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param357
    _frozen_param357 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param358
    _frozen_param358 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param359
    _frozen_param359 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param360
    _frozen_param360 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param361
    _frozen_param361 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param362
    _frozen_param362 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param364
    _frozen_param364 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param365
    _frozen_param365 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param366
    _frozen_param366 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param367
    _frozen_param367 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param368
    _frozen_param368 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param369
    _frozen_param369 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param371
    _frozen_param371 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param372
    _frozen_param372 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param373
    _frozen_param373 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param375
    _frozen_param375 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param376
    _frozen_param376 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param377
    _frozen_param377 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param378
    _frozen_param378 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param379
    _frozen_param379 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param380
    _frozen_param380 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param382
    _frozen_param382 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param383
    _frozen_param383 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param384
    _frozen_param384 = rand_strided((2048, 6144), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param385
    _frozen_param385 = rand_strided((2048, 2048), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param386
    _frozen_param386 = rand_strided((2048, 8192), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param387
    _frozen_param387 = rand_strided((8192, 2048), (1, 8192), device='cuda:0', dtype=torch.float32)
    global _frozen_param388
    _frozen_param388 = rand_strided((2048, 50304), (1, 2048), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg292_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

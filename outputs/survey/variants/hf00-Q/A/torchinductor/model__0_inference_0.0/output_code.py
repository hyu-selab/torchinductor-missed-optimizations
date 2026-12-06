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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (30522, 128) (128, 1) 7d68a48224b0
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822510
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (2, 512) (512, 1) 7d68a4822630
_frozen_param5 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822450
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8b650
_frozen_param9 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3af51f0
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3a3d250
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3971c10
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822690
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822930
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822870
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a48227b0
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822750
_frozen_param24 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a48226f0
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822b70
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993b90
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993ad0
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993950
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b3993a10
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993dd0
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993d10
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993b30
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b3993c50
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993fb0
_frozen_param41 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993f50
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3993d70
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b3993e90
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b3971cd0
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822c90
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4822c30
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822db0
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822d50
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4822cf0
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604830
_frozen_param56 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604890
_frozen_param59 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3a9b530
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06042f0
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604110
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604230
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06043b0
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b88470
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b88410
_frozen_param72 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0604710
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604c50
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604b90
_frozen_param76 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06049b0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0604ad0
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604e90
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604dd0
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604bf0
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0604d10
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06050d0
_frozen_param87 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605010
_frozen_param88 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604e30
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0604f50
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604a10
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604530
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604350
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0604770
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06046b0
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06045f0
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605910
_frozen_param102 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605970
_frozen_param105 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605a90
_frozen_param106 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604470
_frozen_param108 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605190
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605310
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605490
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06053d0
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0604590
_frozen_param118 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06057f0
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605d30
_frozen_param121 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3af4dd0
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605af0
_frozen_param124 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0605c10
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605f70
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605eb0
_frozen_param128 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605cd0
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0605df0
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06061b0
_frozen_param133 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06060f0
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605f10
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0606030
_frozen_param138 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605b50
_frozen_param139 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605610
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605430
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0605850
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0605790
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06056d0
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06069f0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606a50
_frozen_param151 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606b70
_frozen_param152 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605550
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606270
_frozen_param156 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06063f0
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606570
_frozen_param161 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06064b0
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0605670
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06068d0
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606e70
_frozen_param167 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606db0
_frozen_param168 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606bd0
_frozen_param170 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0606cf0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06070b0
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606ff0
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606e10
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0606f30
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06072f0
_frozen_param179 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607230
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607050
_frozen_param182 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0607170
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606c30
_frozen_param185 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06066f0
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606510
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0606930
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0606870
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06067b0
_frozen_param193 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607ad0
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607b30
_frozen_param197 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607c50
_frozen_param198 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606630
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3b6be30
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06074d0
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607650
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607590
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0606750
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06079b0
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607f50
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607e90
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607cb0
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0607dd0
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06801d0
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680110
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0607ef0
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680050
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680410
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680350
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680170
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680290
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b0c8f0
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b0c770
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b0c7d0
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a6b0c830
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a6b0c890
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a6b0c950
_frozen_param239 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680c50
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680cb0
_frozen_param243 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680dd0
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680710
_frozen_param246 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06804d0
_frozen_param248 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680650
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06807d0
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b0c6b0
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a6b0c650
_frozen_param256 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680b30
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06810d0
_frozen_param259 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681010
_frozen_param260 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680e30
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680f50
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681310
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681250
_frozen_param266 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681070
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0681190
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681550
_frozen_param271 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681490
_frozen_param272 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06812b0
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06813d0
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680e90
_frozen_param277 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680950
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680770
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680b90
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680ad0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0680a10
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681d90
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681df0
_frozen_param289 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681f10
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0680890
_frozen_param292 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681610
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681790
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681910
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681850
_frozen_param300 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06809b0
_frozen_param302 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0681c70
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682210
_frozen_param305 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682150
_frozen_param306 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681f70
_frozen_param308 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682090
_frozen_param310 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682450
_frozen_param311 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682390
_frozen_param312 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06821b0
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06822d0
_frozen_param316 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682690
_frozen_param317 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06825d0
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06823f0
_frozen_param320 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682510
_frozen_param322 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681fd0
_frozen_param323 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681a90
_frozen_param324 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06818b0
_frozen_param326 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0681cd0
_frozen_param327 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0681c10
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0681b50
_frozen_param331 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682ed0
_frozen_param332 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682f30
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683050
_frozen_param336 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06819d0
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682750
_frozen_param340 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06828d0
_frozen_param344 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682a50
_frozen_param345 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682990
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0681af0
_frozen_param348 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682db0
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683110
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683290
_frozen_param352 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06830b0
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b06831d0
_frozen_param356 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683590
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06834d0
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06832f0
_frozen_param360 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683410
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06837d0
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683710
_frozen_param364 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683530
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683650
_frozen_param368 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afbe02f0
_frozen_param369 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682bd0
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b06829f0
_frozen_param372 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682e10
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682d50
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0682c90
_frozen_param377 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c050
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c0b0
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c1d0
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682b10
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683890
_frozen_param386 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683a10
_frozen_param390 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683b90
_frozen_param391 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683ad0
_frozen_param392 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0682c30
_frozen_param394 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683ef0
_frozen_param396 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c4d0
_frozen_param397 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c410
_frozen_param398 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c230
_frozen_param400 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3c350
_frozen_param402 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c710
_frozen_param403 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c650
_frozen_param404 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c470
_frozen_param406 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3c590
_frozen_param408 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c950
_frozen_param409 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c890
_frozen_param410 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c6b0
_frozen_param412 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3c7d0
_frozen_param414 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3c290
_frozen_param415 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683d10
_frozen_param416 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683b30
_frozen_param418 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683f50
_frozen_param419 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683e90
_frozen_param420 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0683dd0
_frozen_param423 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3d190
_frozen_param424 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3d1f0
_frozen_param427 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54230
_frozen_param428 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a543b0
_frozen_param430 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3ca10
_frozen_param432 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3cb90
_frozen_param436 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3cd10
_frozen_param437 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683c50
_frozen_param438 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0683d70
_frozen_param440 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a54cb0
_frozen_param442 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55370
_frozen_param443 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55310
_frozen_param444 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a553d0
_frozen_param446 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a552b0
_frozen_param448 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55130
_frozen_param449 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a542f0
_frozen_param450 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a551f0
_frozen_param452 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a54830
_frozen_param454 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54ef0
_frozen_param455 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54f50
_frozen_param456 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54fb0
_frozen_param458 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a54e30
_frozen_param460 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55550
_frozen_param461 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54d10
_frozen_param462 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54d70
_frozen_param464 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a54ad0
_frozen_param465 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a54c50
_frozen_param466 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a545f0
_frozen_param469 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54110
_frozen_param470 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54470
_frozen_param473 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54650
_frozen_param474 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a546b0
_frozen_param476 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a547d0
_frozen_param478 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a548f0
_frozen_param482 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a549b0
_frozen_param483 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54a10
_frozen_param484 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a54a70
_frozen_param486 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3e1b0
_frozen_param488 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e750
_frozen_param489 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e690
_frozen_param490 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e4b0
_frozen_param492 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3e5d0
_frozen_param494 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e990
_frozen_param495 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e8d0
_frozen_param496 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e6f0
_frozen_param498 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afd3e810
_frozen_param500 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3ebd0
_frozen_param501 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3eb10
_frozen_param502 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afd3e930
_frozen_param504 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56270
_frozen_param506 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55f70
_frozen_param507 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55fd0
_frozen_param508 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a561b0
_frozen_param510 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56030
_frozen_param511 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56090
_frozen_param512 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a55910
_frozen_param515 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0790710
_frozen_param516 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0790ad0
_frozen_param519 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0792330
_frozen_param520 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b05d8b90
_frozen_param522 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0f11970
_frozen_param524 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b05d8410
_frozen_param528 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b05d9c70
_frozen_param529 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a560f0
_frozen_param530 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a55eb0
_frozen_param532 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0790110
_frozen_param534 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0799c70
_frozen_param535 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0798a70
_frozen_param536 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07927b0
_frozen_param538 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b0793e30
_frozen_param540 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07a6cf0
_frozen_param541 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b079bbf0
_frozen_param542 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0799370
_frozen_param544 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b079ac30
_frozen_param546 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07a4d70
_frozen_param547 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07a41d0
_frozen_param548 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07a6210
_frozen_param550 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b07a7a10
_frozen_param552 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b073a630
_frozen_param553 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3bebdd0
_frozen_param554 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b05d9310
_frozen_param556 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b073bb30
_frozen_param557 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b073b8f0
_frozen_param558 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68b073b050
_frozen_param561 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a570b0
_frozen_param562 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57110
_frozen_param565 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e7cb0
_frozen_param566 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b0793050
_frozen_param568 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b07a54f0
_frozen_param570 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e79b0
_frozen_param574 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e6f30
_frozen_param575 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e75f0
_frozen_param576 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68b05da750
_frozen_param578 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a564b0
_frozen_param580 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56b70
_frozen_param581 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a572f0
_frozen_param582 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57350
_frozen_param584 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56ed0
_frozen_param586 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a573b0
_frozen_param587 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56d50
_frozen_param588 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57230
_frozen_param590 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56e10
_frozen_param592 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56c90
_frozen_param593 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56cf0
_frozen_param594 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56a50
_frozen_param596 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a56bd0
_frozen_param598 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57290
_frozen_param599 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e6ff0
_frozen_param600 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e7650
_frozen_param602 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a57530
_frozen_param603 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a57590
_frozen_param604 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4a575f0
_frozen_param607 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aecb90
_frozen_param608 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4050
_frozen_param611 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4170
_frozen_param612 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aeccb0
_frozen_param614 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57b30
_frozen_param616 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57650
_frozen_param620 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a57cb0
_frozen_param621 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4a56330
_frozen_param622 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c39e71d0
_frozen_param624 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4aecad0
_frozen_param626 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4470
_frozen_param627 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb43b0
_frozen_param628 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb41d0
_frozen_param630 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb42f0
_frozen_param632 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb46b0
_frozen_param633 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb45f0
_frozen_param634 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4410
_frozen_param636 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb4530
_frozen_param638 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb48f0
_frozen_param639 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4830
_frozen_param640 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4650
_frozen_param642 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb4770
_frozen_param644 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aec7d0
_frozen_param645 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aec9b0
_frozen_param646 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aeca10
_frozen_param648 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4aec890
_frozen_param649 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4aec8f0
_frozen_param650 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68a4aec950
_frozen_param653 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5130
_frozen_param654 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5190
_frozen_param657 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb52b0
_frozen_param658 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4230
_frozen_param660 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb49b0
_frozen_param662 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4b30
_frozen_param666 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4cb0
_frozen_param667 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4bf0
_frozen_param668 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4aeebd0
_frozen_param670 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb5010
_frozen_param672 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb55b0
_frozen_param673 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb54f0
_frozen_param674 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5310
_frozen_param676 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb5430
_frozen_param678 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb57f0
_frozen_param679 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5730
_frozen_param680 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5550
_frozen_param682 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb5670
_frozen_param684 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5a30
_frozen_param685 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5970
_frozen_param686 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5790
_frozen_param688 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb58b0
_frozen_param690 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4e90
_frozen_param691 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4e30
_frozen_param692 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4c50
_frozen_param694 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb5070
_frozen_param695 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb4fb0
_frozen_param696 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb4ef0
_frozen_param699 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6270
_frozen_param700 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb62d0
_frozen_param703 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb63f0
_frozen_param704 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5370
_frozen_param706 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5af0
_frozen_param708 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5c70
_frozen_param712 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5df0
_frozen_param713 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5d30
_frozen_param714 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb4d70
_frozen_param716 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb6150
_frozen_param718 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb66f0
_frozen_param719 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6630
_frozen_param720 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6450
_frozen_param722 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb6570
_frozen_param724 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6930
_frozen_param725 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6870
_frozen_param726 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6690
_frozen_param728 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb67b0
_frozen_param730 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6b70
_frozen_param731 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6ab0
_frozen_param732 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb68d0
_frozen_param734 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb69f0
_frozen_param736 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5fd0
_frozen_param737 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5f70
_frozen_param738 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5d90
_frozen_param740 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb61b0
_frozen_param741 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb60f0
_frozen_param742 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb6030
_frozen_param745 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb73b0
_frozen_param746 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7410
_frozen_param749 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7530
_frozen_param750 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb64b0
_frozen_param752 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6c30
_frozen_param754 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6db0
_frozen_param758 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6f30
_frozen_param759 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6e70
_frozen_param760 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb5eb0
_frozen_param762 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb7290
_frozen_param764 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7830
_frozen_param765 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7770
_frozen_param766 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7590
_frozen_param768 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb76b0
_frozen_param770 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7a70
_frozen_param771 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb79b0
_frozen_param772 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb77d0
_frozen_param774 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb78f0
_frozen_param776 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7cb0
_frozen_param777 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7bf0
_frozen_param778 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb7a10
_frozen_param780 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb7b30
_frozen_param782 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4985af0
_frozen_param783 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb70b0
_frozen_param784 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afdb6ed0
_frozen_param786 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb72f0
_frozen_param787 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb7230
_frozen_param788 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afdb7170
_frozen_param791 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20530
_frozen_param792 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20590
_frozen_param795 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc206b0
_frozen_param796 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc200b0
_frozen_param798 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4984650
_frozen_param800 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4985910
_frozen_param804 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4985b50
_frozen_param805 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a49859d0
_frozen_param806 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68a4985a30
_frozen_param808 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc20410
_frozen_param810 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc209b0
_frozen_param811 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc208f0
_frozen_param812 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20710
_frozen_param814 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc20830
_frozen_param816 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20bf0
_frozen_param817 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20b30
_frozen_param818 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20950
_frozen_param820 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc20a70
_frozen_param822 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20e30
_frozen_param823 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20d70
_frozen_param824 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20b90
_frozen_param826 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc20cb0
_frozen_param828 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20290
_frozen_param829 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20230
_frozen_param830 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20050
_frozen_param832 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc20470
_frozen_param833 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc203b0
_frozen_param834 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc202f0
_frozen_param837 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21670
_frozen_param838 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc216d0
_frozen_param841 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc217f0
_frozen_param842 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20770
_frozen_param844 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20ef0
_frozen_param846 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21070
_frozen_param850 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc211f0
_frozen_param851 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21130
_frozen_param852 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc20170
_frozen_param854 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc21550
_frozen_param856 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21af0
_frozen_param857 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21a30
_frozen_param858 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21850
_frozen_param860 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc21970
_frozen_param862 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21d30
_frozen_param863 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21c70
_frozen_param864 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21a90
_frozen_param866 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc21bb0
_frozen_param868 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21f70
_frozen_param869 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21eb0
_frozen_param870 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21cd0
_frozen_param872 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc21df0
_frozen_param874 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc213d0
_frozen_param875 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21370
_frozen_param876 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc21190
_frozen_param878 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc215b0
_frozen_param879 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc214f0
_frozen_param880 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc21430
_frozen_param883 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc227b0
_frozen_param884 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22810
_frozen_param887 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22930
_frozen_param888 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc218b0
_frozen_param890 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22030
_frozen_param892 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc221b0
_frozen_param896 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22330
_frozen_param897 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22270
_frozen_param898 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc212b0
_frozen_param900 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22690
_frozen_param902 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22c30
_frozen_param903 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22b70
_frozen_param904 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22990
_frozen_param906 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22ab0
_frozen_param908 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22e70
_frozen_param909 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22db0
_frozen_param910 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22bd0
_frozen_param912 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22cf0
_frozen_param914 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc230b0
_frozen_param915 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22ff0
_frozen_param916 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22e10
_frozen_param918 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22f30
_frozen_param920 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc22510
_frozen_param921 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc224b0
_frozen_param922 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc222d0
_frozen_param924 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc226f0
_frozen_param925 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22630
_frozen_param926 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc22570
_frozen_param929 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23890
_frozen_param930 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc238f0
_frozen_param933 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23a10
_frozen_param934 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc229f0
_frozen_param936 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23170
_frozen_param938 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc232f0
_frozen_param942 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23470
_frozen_param943 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc233b0
_frozen_param944 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc223f0
_frozen_param946 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc23770
_frozen_param948 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23d10
_frozen_param949 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23c50
_frozen_param950 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23a70
_frozen_param952 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc23b90
_frozen_param954 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23f50
_frozen_param955 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23e90
_frozen_param956 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23cb0
_frozen_param958 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc23dd0
_frozen_param960 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc881d0
_frozen_param961 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88110
_frozen_param962 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23ef0
_frozen_param964 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88050
_frozen_param966 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc235f0
_frozen_param967 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3bebfb0
_frozen_param968 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23410
_frozen_param970 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc237d0
_frozen_param971 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc23710
_frozen_param972 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc23650
_frozen_param975 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3a9b890
_frozen_param976 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc889b0
_frozen_param979 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88ad0
_frozen_param980 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23ad0
_frozen_param982 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88290
_frozen_param984 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88410
_frozen_param988 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88530
_frozen_param989 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3a9aa50
_frozen_param990 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc23530
_frozen_param992 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88890
_frozen_param994 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88dd0
_frozen_param995 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88d10
_frozen_param996 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88b30
_frozen_param998 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88c50
_frozen_param1000 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89010
_frozen_param1001 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88f50
_frozen_param1002 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88d70
_frozen_param1004 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88e90
_frozen_param1006 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc891f0
_frozen_param1007 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3b6bbf0
_frozen_param1008 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88fb0
_frozen_param1010 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc890d0
_frozen_param1012 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88710
_frozen_param1013 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc886b0
_frozen_param1014 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc884d0
_frozen_param1016 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc888f0
_frozen_param1017 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88830
_frozen_param1018 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc88770
_frozen_param1021 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc899d0
_frozen_param1022 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89a30
_frozen_param1025 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89b50
_frozen_param1026 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc88b90
_frozen_param1028 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc892b0
_frozen_param1030 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68c3a9a1b0
_frozen_param1034 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89550
_frozen_param1035 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89490
_frozen_param1036 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc885f0
_frozen_param1038 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc898b0
_frozen_param1040 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89e50
_frozen_param1041 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89d90
_frozen_param1042 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89bb0
_frozen_param1044 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc89cd0
_frozen_param1046 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a090
_frozen_param1047 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89fd0
_frozen_param1048 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89df0
_frozen_param1050 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc89f10
_frozen_param1052 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a2d0
_frozen_param1053 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a210
_frozen_param1054 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a030
_frozen_param1056 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8a150
_frozen_param1058 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89730
_frozen_param1059 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc896d0
_frozen_param1060 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc894f0
_frozen_param1062 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc89910
_frozen_param1063 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc89850
_frozen_param1064 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc89790
_frozen_param1067 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8ab10
_frozen_param1068 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8ab70
_frozen_param1071 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8ac90
_frozen_param1072 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89c10
_frozen_param1074 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a390
_frozen_param1076 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a510
_frozen_param1080 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a690
_frozen_param1081 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a5d0
_frozen_param1082 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc89610
_frozen_param1084 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8a9f0
_frozen_param1086 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8af90
_frozen_param1087 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8aed0
_frozen_param1088 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8acf0
_frozen_param1090 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8ae10
_frozen_param1092 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8b1d0
_frozen_param1093 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8b110
_frozen_param1094 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8af30
_frozen_param1096 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8b050
_frozen_param1098 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8b3b0
_frozen_param1099 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8b2f0
_frozen_param1100 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8b170
_frozen_param1102 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68c3a9abd0
_frozen_param1104 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a870
_frozen_param1105 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a810
_frozen_param1106 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7d68afc8a630
_frozen_param1108 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8aa50
_frozen_param1109 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8a990
_frozen_param1110 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8a8d0
_frozen_param1112 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68c3a9b650
_frozen_param1113 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8b470
_frozen_param1114 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7d68afc8b4d0
_frozen_param1116 = None  # device(type='cuda', index=0) torch.float32 (30522,) (1,) 7d68a48223f0
_frozen_param1120 = None  # device(type='cuda', index=0) torch.float32 (384, 512) (1, 384) 7d68a424f8d0
_frozen_param1121 = None  # device(type='cuda', index=0) torch.float32 (1, 32, 512) (16384, 512, 1) 7d6894456d50
_frozen_param1485 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f98aed0
_frozen_param1124 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d6894456cd0
_frozen_param1125 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d6894456ed0
_frozen_param1486 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f9da1d0
_frozen_param1127 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d6894455fd0
_frozen_param1128 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d6894456bd0
_frozen_param1129 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d6894456050
_frozen_param1130 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d6894456550
_frozen_param1131 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d6894457b50
_frozen_param1132 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d6894457bd0
_frozen_param1133 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d6894457c50
_frozen_param1134 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d6894457cd0
_frozen_param1135 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d6894457d50
_frozen_param1136 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d6894457dd0
_frozen_param1487 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f855a50
_frozen_param1139 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d6894457f50
_frozen_param1140 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c564050
_frozen_param1488 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663fae90d0
_frozen_param1142 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d6894455d50
_frozen_param1143 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5641d0
_frozen_param1144 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564250
_frozen_param1145 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5642d0
_frozen_param1146 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564350
_frozen_param1147 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5643d0
_frozen_param1148 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564450
_frozen_param1149 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5644d0
_frozen_param1150 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564550
_frozen_param1151 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5645d0
_frozen_param1489 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d68ac0325d0
_frozen_param1154 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c564750
_frozen_param1155 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5647d0
_frozen_param1490 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f82b650
_frozen_param1157 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c564150
_frozen_param1158 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c564950
_frozen_param1159 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5649d0
_frozen_param1160 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c564a50
_frozen_param1161 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564ad0
_frozen_param1162 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c564b50
_frozen_param1163 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564bd0
_frozen_param1164 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c564c50
_frozen_param1165 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c564cd0
_frozen_param1166 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c564d50
_frozen_param1491 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663faeb2d0
_frozen_param1169 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c564ed0
_frozen_param1170 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c564f50
_frozen_param1492 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f829050
_frozen_param1172 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5648d0
_frozen_param1173 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5650d0
_frozen_param1174 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565150
_frozen_param1175 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5651d0
_frozen_param1176 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565250
_frozen_param1177 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5652d0
_frozen_param1178 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565350
_frozen_param1179 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5653d0
_frozen_param1180 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565450
_frozen_param1181 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5654d0
_frozen_param1493 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f82b5d0
_frozen_param1184 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c565650
_frozen_param1185 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5656d0
_frozen_param1494 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f82b7d0
_frozen_param1187 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c565050
_frozen_param1188 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565850
_frozen_param1189 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5658d0
_frozen_param1190 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565950
_frozen_param1191 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5659d0
_frozen_param1192 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565a50
_frozen_param1193 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565ad0
_frozen_param1194 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565b50
_frozen_param1195 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c565bd0
_frozen_param1196 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565c50
_frozen_param1495 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f82b750
_frozen_param1199 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c565dd0
_frozen_param1200 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c565e50
_frozen_param1496 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f882e50
_frozen_param1202 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5657d0
_frozen_param1203 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c565fd0
_frozen_param1204 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566050
_frozen_param1205 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5660d0
_frozen_param1206 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566150
_frozen_param1207 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5661d0
_frozen_param1208 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566250
_frozen_param1209 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5662d0
_frozen_param1210 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566350
_frozen_param1211 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5663d0
_frozen_param1497 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8298d0
_frozen_param1214 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c566550
_frozen_param1215 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5665d0
_frozen_param1498 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f8a6dd0
_frozen_param1217 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c565f50
_frozen_param1218 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566750
_frozen_param1219 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5667d0
_frozen_param1220 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566850
_frozen_param1221 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5668d0
_frozen_param1222 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566950
_frozen_param1223 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5669d0
_frozen_param1224 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566a50
_frozen_param1225 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566ad0
_frozen_param1226 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566b50
_frozen_param1499 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8a5ad0
_frozen_param1229 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c566cd0
_frozen_param1230 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c566d50
_frozen_param1500 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f8a4a50
_frozen_param1232 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5666d0
_frozen_param1233 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566ed0
_frozen_param1234 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c566f50
_frozen_param1235 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c566fd0
_frozen_param1236 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c567050
_frozen_param1237 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5670d0
_frozen_param1238 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c567150
_frozen_param1239 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5671d0
_frozen_param1240 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c567250
_frozen_param1241 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5672d0
_frozen_param1501 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8a6e50
_frozen_param1244 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c567450
_frozen_param1245 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5674d0
_frozen_param1502 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f8a7d50
_frozen_param1247 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c566e50
_frozen_param1248 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567650
_frozen_param1249 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5676d0
_frozen_param1250 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567750
_frozen_param1251 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5677d0
_frozen_param1252 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567850
_frozen_param1253 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5678d0
_frozen_param1254 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567950
_frozen_param1255 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5679d0
_frozen_param1256 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567a50
_frozen_param1503 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8a7a50
_frozen_param1259 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c567bd0
_frozen_param1260 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c567c50
_frozen_param1504 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f8a7e50
_frozen_param1262 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5675d0
_frozen_param1263 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567dd0
_frozen_param1264 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c567e50
_frozen_param1265 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c567ed0
_frozen_param1266 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c567f50
_frozen_param1267 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568050
_frozen_param1268 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5680d0
_frozen_param1269 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568150
_frozen_param1270 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5681d0
_frozen_param1271 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568250
_frozen_param1505 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8a7dd0
_frozen_param1274 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5683d0
_frozen_param1275 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c568450
_frozen_param1506 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f8a7f50
_frozen_param1277 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c567d50
_frozen_param1278 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5685d0
_frozen_param1279 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568650
_frozen_param1280 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5686d0
_frozen_param1281 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568750
_frozen_param1282 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5687d0
_frozen_param1283 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568850
_frozen_param1284 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5688d0
_frozen_param1285 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568950
_frozen_param1286 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5689d0
_frozen_param1507 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f8a7ed0
_frozen_param1289 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c568b50
_frozen_param1290 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c568bd0
_frozen_param1508 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7380d0
_frozen_param1292 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c568550
_frozen_param1293 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568d50
_frozen_param1294 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568dd0
_frozen_param1295 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568e50
_frozen_param1296 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568ed0
_frozen_param1297 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c568f50
_frozen_param1298 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c568fd0
_frozen_param1299 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569050
_frozen_param1300 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c5690d0
_frozen_param1301 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569150
_frozen_param1509 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738050
_frozen_param1304 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c5692d0
_frozen_param1305 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c569350
_frozen_param1510 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7381d0
_frozen_param1307 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c568cd0
_frozen_param1308 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5694d0
_frozen_param1309 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569550
_frozen_param1310 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5695d0
_frozen_param1311 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569650
_frozen_param1312 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5696d0
_frozen_param1313 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569750
_frozen_param1314 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5697d0
_frozen_param1315 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569850
_frozen_param1316 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c5698d0
_frozen_param1511 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738150
_frozen_param1319 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c569a50
_frozen_param1320 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c569ad0
_frozen_param1512 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7382d0
_frozen_param1322 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c569450
_frozen_param1323 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569c50
_frozen_param1324 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569cd0
_frozen_param1325 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569d50
_frozen_param1326 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569dd0
_frozen_param1327 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569e50
_frozen_param1328 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569ed0
_frozen_param1329 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c569f50
_frozen_param1330 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c569fd0
_frozen_param1331 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a050
_frozen_param1513 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738250
_frozen_param1334 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56a1d0
_frozen_param1335 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56a250
_frozen_param1514 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7383d0
_frozen_param1337 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c569bd0
_frozen_param1338 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a3d0
_frozen_param1339 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56a450
_frozen_param1340 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a4d0
_frozen_param1341 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56a550
_frozen_param1342 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a5d0
_frozen_param1343 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56a650
_frozen_param1344 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a6d0
_frozen_param1345 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56a750
_frozen_param1346 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56a7d0
_frozen_param1515 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738350
_frozen_param1349 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56a950
_frozen_param1350 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56a9d0
_frozen_param1516 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7384d0
_frozen_param1352 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56a350
_frozen_param1353 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ab50
_frozen_param1354 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56abd0
_frozen_param1355 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ac50
_frozen_param1356 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56acd0
_frozen_param1357 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ad50
_frozen_param1358 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56add0
_frozen_param1359 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ae50
_frozen_param1360 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56aed0
_frozen_param1361 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56af50
_frozen_param1517 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738450
_frozen_param1364 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b0d0
_frozen_param1365 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b150
_frozen_param1518 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7385d0
_frozen_param1367 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56aad0
_frozen_param1368 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56b2d0
_frozen_param1369 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56b350
_frozen_param1370 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56b3d0
_frozen_param1371 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56b450
_frozen_param1372 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56b4d0
_frozen_param1373 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56b550
_frozen_param1374 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56b5d0
_frozen_param1375 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56b650
_frozen_param1376 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56b6d0
_frozen_param1519 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738550
_frozen_param1379 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b850
_frozen_param1380 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b8d0
_frozen_param1520 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7386d0
_frozen_param1382 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b250
_frozen_param1383 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ba50
_frozen_param1384 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56bad0
_frozen_param1385 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56bb50
_frozen_param1386 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56bbd0
_frozen_param1387 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56bc50
_frozen_param1388 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56bcd0
_frozen_param1389 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56bd50
_frozen_param1390 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56bdd0
_frozen_param1391 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56be50
_frozen_param1521 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738650
_frozen_param1394 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c050
_frozen_param1395 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c0d0
_frozen_param1522 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7387d0
_frozen_param1397 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56b9d0
_frozen_param1398 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c250
_frozen_param1399 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56c2d0
_frozen_param1400 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c350
_frozen_param1401 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56c3d0
_frozen_param1402 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c450
_frozen_param1403 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56c4d0
_frozen_param1404 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c550
_frozen_param1405 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56c5d0
_frozen_param1406 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c650
_frozen_param1523 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738750
_frozen_param1409 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c7d0
_frozen_param1410 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c850
_frozen_param1524 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7388d0
_frozen_param1412 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c1d0
_frozen_param1413 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56c9d0
_frozen_param1414 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56ca50
_frozen_param1415 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56cad0
_frozen_param1416 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56cb50
_frozen_param1417 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56cbd0
_frozen_param1418 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56cc50
_frozen_param1419 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ccd0
_frozen_param1420 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56cd50
_frozen_param1421 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56cdd0
_frozen_param1525 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738850
_frozen_param1424 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56cf50
_frozen_param1425 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56cfd0
_frozen_param1526 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f7389d0
_frozen_param1427 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56c950
_frozen_param1428 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d150
_frozen_param1429 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56d1d0
_frozen_param1430 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d250
_frozen_param1431 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56d2d0
_frozen_param1432 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d350
_frozen_param1433 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56d3d0
_frozen_param1434 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d450
_frozen_param1435 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56d4d0
_frozen_param1436 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d550
_frozen_param1527 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738950
_frozen_param1439 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56d6d0
_frozen_param1440 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56d750
_frozen_param1528 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f738ad0
_frozen_param1442 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56d0d0
_frozen_param1443 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d8d0
_frozen_param1444 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56d950
_frozen_param1445 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56d9d0
_frozen_param1446 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56da50
_frozen_param1447 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56dad0
_frozen_param1448 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56db50
_frozen_param1449 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56dbd0
_frozen_param1450 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56dc50
_frozen_param1451 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56dcd0
_frozen_param1529 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738a50
_frozen_param1454 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56de50
_frozen_param1455 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56ded0
_frozen_param1530 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f738bd0
_frozen_param1457 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56d850
_frozen_param1458 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e050
_frozen_param1459 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e0d0
_frozen_param1460 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e150
_frozen_param1461 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e1d0
_frozen_param1462 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e250
_frozen_param1463 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e2d0
_frozen_param1464 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e350
_frozen_param1465 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e3d0
_frozen_param1466 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e450
_frozen_param1531 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7d663f738b50
_frozen_param1469 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56e5d0
_frozen_param1470 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56e650
_frozen_param1532 = None  # device(type='cuda', index=0) torch.float32 (512, 384) (384, 1) 7d663f738cd0
_frozen_param1472 = None  # device(type='cuda', index=0) torch.float32 (128, 128) (1, 128) 7d665c56dfd0
_frozen_param1473 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e7d0
_frozen_param1474 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e850
_frozen_param1475 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e8d0
_frozen_param1476 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56e950
_frozen_param1477 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56e9d0
_frozen_param1478 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56ea50
_frozen_param1479 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ead0
_frozen_param1480 = None  # device(type='cuda', index=0) torch.float32 (512, 128) (1, 512) 7d665c56eb50
_frozen_param1481 = None  # device(type='cuda', index=0) torch.float32 (128, 512) (1, 128) 7d665c56ebd0
_frozen_param1482 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7d665c56ec50
_frozen_param1483 = None  # device(type='cuda', index=0) torch.float32 (512, 30522) (30522, 1) 7d665c56ed50
_frozen_param1484 = None  # device(type='cuda', index=0) torch.float32 (512, 2) (1, 512) 7d665c56e750


# kernel path: /workspace/work/survey/cache/3u/c3u6jzlvtw5n3ob6wsw6ejhstwd64vqfxq7y4f3rwpxump5npptm.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_poi_fused_0 = async_compile.triton('triton_poi_fused_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 1, tl.int64)
    tmp3 = tmp1 < tmp2
    tmp4 = tl.full([1], 0.23645401000976562, tl.float32)
    tmp5 = tl.full([1], 0.07719732820987701, tl.float32)
    tmp6 = tl.where(tmp3, tmp4, tmp5)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ls/clsunmfhbl5xigs6uwpzfh2yl5kqmaiqrvahvohxbzl3ppqn2kv7.py
# Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => full_default_1
#   attention_mask_1 => expand
#   attn_output => _scaled_dot_product_efficient_attention, expand_1, full_default_3, full_default_4, where
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_7 => index
#   key_layer => permute_6
#   kv_indices => unsqueeze_8
#   linear_3 => view_7
#   linear_4 => view_10
#   linear_5 => view_13
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   query_layer => permute_4
#   result => full_default_2
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   value_layer => permute_8
#   view => view_8
#   view_1 => view_11
#   view_2 => view_14
# Graph fragment:
#   %split_with_sizes_default_23 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_23, [128, 128, 128], 1), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_3, [2, 32, 128]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 4, 32][4096, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 32, -1, 32]), kwargs = {})
#   %permute_4 : Tensor "f32[2, 4, 32, 32][4096, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_4, [2, 32, 128]), kwargs = {})
#   %view_11 : Tensor "f32[2, 32, 4, 32][4096, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_10, [2, 32, -1, 32]), kwargs = {})
#   %permute_6 : Tensor "f32[2, 4, 32, 32][4096, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 2, 1, 3]), kwargs = {})
#   %view_13 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_167, [2, 32, 128]), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 4, 32][12288, 384, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_13, [2, 32, -1, 32]), kwargs = {})
#   %permute_8 : Tensor "f32[2, 4, 32, 32][12288, 32, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 2, 1, 3]), kwargs = {})
#   %full_default_2 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %ge : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_2, %ge), kwargs = {})
#   %full_default_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 32], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %index : Tensor "b8[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%full_default_1, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_4 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %full_default_4, %full_default_3), kwargs = {})
#   %expand_1 : Tensor "f32[2, 4, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=24] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 4, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_4, %permute_6, %permute_8, %expand_1, False), kwargs = {scale: 0.1767766952966369})
#   return %buf10
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 32) % 32)
    x3 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], True, tl.int1)
    tmp5 = tmp4 & tmp3
    tmp6 = tmp5 & tmp4
    tmp7 = tl.full([1], 0.0, tl.float32)
    tmp8 = tl.full([1], float("-inf"), tl.float32)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tl.store(out_ptr0 + (x3), tmp9, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7i/c7i53z5z4oioartbnrnb2nmpqn67cevyb6pnapsojgdsc6jv6h6t.py
# Topologically Sorted Source Nodes: [inputs_embeds, getitem_1, pad, getitem_2, pad_1], Original ATen: [aten.embedding, aten.slice, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   getitem_1 => slice_2
#   getitem_2 => slice_3
#   inputs_embeds => embedding
#   pad => constant_pad_nd
#   pad_1 => constant_pad_nd_1
# Graph fragment:
#   %arg1120_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg1120_1]
#   %_frozen_param0 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %embedding : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg1120_1, 0), kwargs = {})
#   %slice_2 : Tensor "f32[2, 31, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%embedding, 1, 1, 9223372036854775807), kwargs = {})
#   %constant_pad_nd : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%slice_2, [0, 0, 0, 1, 0, 0], 0.0), kwargs = {})
#   %slice_3 : Tensor "f32[2, 31, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%embedding, 1, 0, -1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%slice_3, [0, 0, 1, 0, 0, 0], 0.0), kwargs = {})
#   return %constant_pad_nd,%embedding,%constant_pad_nd_1
triton_poi_fused_constant_pad_nd_embedding_slice_2 = async_compile.triton('triton_poi_fused_constant_pad_nd_embedding_slice_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_constant_pad_nd_embedding_slice_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 198144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_embedding_slice_2(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 128) % 32)
    x2 = xindex // 4096
    x0 = (xindex % 128)
    x3 = xindex // 128
    tmp17 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 31, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (1 + 32*x2 + (x1)), tmp6, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tl.broadcast_to(tmp7, [XBLOCK])) & (tl.broadcast_to(tmp7, [XBLOCK]) < 30522)) | ~(tmp6), "index out of bounds: 0 <= tl.broadcast_to(tmp7, [XBLOCK]) < 30522")
    tmp9 = tl.load(in_ptr1 + (x0 + 128*tmp7), tmp6, other=0.0)
    tmp10 = tmp0 >= tmp5
    tmp11 = tl.full([1], 32, tl.int64)
    tmp12 = tmp0 < tmp11
    tmp13 = tl.full([1], 0.0, tl.float32)
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp10, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp9, tmp15)
    tl.device_assert((0 <= tmp17) & (tmp17 < 30522), "index out of bounds: 0 <= tmp17 < 30522")
    tmp19 = tl.load(in_ptr1 + (x0 + 128*tmp17), None)
    tmp20 = ((-1) + x1).to(tl.int32)
    tmp21 = tmp20 >= tmp1
    tmp22 = tl.load(in_ptr0 + ((-1) + x3), tmp21, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tl.broadcast_to(tmp22, [XBLOCK])) & (tl.broadcast_to(tmp22, [XBLOCK]) < 30522)) | ~(tmp21), "index out of bounds: 0 <= tl.broadcast_to(tmp22, [XBLOCK]) < 30522")
    tmp24 = tl.load(in_ptr1 + (x0 + 128*tmp22), tmp21, other=0.0)
    tl.store(out_ptr0 + (x0 + 384*x3), tmp16, None)
    tl.store(out_ptr1 + (x0 + 384*x3), tmp19, None)
    tl.store(out_ptr2 + (x0 + 384*x3), tmp24, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l2/cl2l7e2yfqxqypokjqfbm667zg5x7txvza7ftqszy3md7azme2un.py
# Topologically Sorted Source Nodes: [inputs_embeds_2, add, token_type_ids, token_type_embeddings, embeddings, mul, embeddings_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.zeros, aten.embedding, aten.mul]
# Source node to ATen node mapping:
#   add => add
#   embeddings => add_1
#   embeddings_1 => add_2
#   inputs_embeds_2 => add_tensor_241, view_1
#   mul => mul
#   token_type_embeddings => embedding_2
#   token_type_ids => full_default
# Graph fragment:
#   %_frozen_param2 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %mm_default_241 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_241]
#   %_frozen_param1121 : Tensor "f32[1, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=_frozen_param1121]
#   %_frozen_param4 : Tensor "f32[2, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %_frozen_param5 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param5]
#   %_frozen_param6 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %add_tensor_241 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mm_default_241), kwargs = {})
#   %view_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_241, [2, 32, 512]), kwargs = {})
#   %add : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %embedding_1), kwargs = {})
#   %full_default : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 32], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %embedding_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg4_1, %full_default), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %mul : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, %arg5_1), kwargs = {})
#   %add_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %arg6_1), kwargs = {})
#   return %add_2
triton_poi_fused__unsafe_view_add_addmm_embedding_mul_zeros_3 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_embedding_mul_zeros_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_embedding_mul_zeros_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 466944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_embedding_mul_zeros_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x3 = xindex
    x4 = (xindex % 16384)
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x3), None)
    tmp3 = tl.load(in_ptr1 + (x4), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 * tmp7
    tmp10 = tmp8 + tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3o/c3ogubeg32mjejk7pslex2bekmnt7okyui2oxsjqosmpiq56l2an.py
# Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   layer_input_2 => view_5
#   layer_input_3 => add_6
#   mul_2 => mul_2
# Graph fragment:
#   %addmm_default_23 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=addmm_default_23]
#   %_frozen_param13 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %_frozen_param14 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %split_with_sizes_default_23 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_23, [128, 128, 128], 1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_169, [2, 32, 128]), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %arg13_1), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %arg14_1), kwargs = {})
#   return %add_6
triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 99328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x1 = xindex // 128
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (256 + x0 + 384*x1), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = tmp2 + tmp3
    tl.store(out_ptr0 + (x2), tmp4, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ha/cha3jbqpibzox7huv3mo3wqdt4pw5jfawkgi2xs5lgnvvdzocbi4.py
# Topologically Sorted Source Nodes: [layer_outputs, layer_input, mul_1, layer_input_1, add_7, mul_3, layer_outputs_1], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   add_7 => add_7
#   layer_input => view_3
#   layer_input_1 => add_5
#   layer_outputs => add_tensor_240, view_18
#   layer_outputs_1 => add_8
#   mul_1 => mul_1
#   mul_3 => mul_3
# Graph fragment:
#   %_frozen_param22 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param22]
#   %mm_default_240 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_240]
#   %addmm_default_23 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=addmm_default_23]
#   %_frozen_param9 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param9]
#   %_frozen_param10 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %_frozen_param23 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param23]
#   %_frozen_param24 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param24]
#   %split_with_sizes_default_23 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_23, [128, 128, 128], 1), kwargs = {})
#   %add_tensor_240 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg22_1, %mm_default_240), kwargs = {})
#   %view_18 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_240, [2, 32, 128]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_168, [2, 32, 128]), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %arg9_1), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg10_1), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_18, %add_5), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_7, %arg23_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg24_1), kwargs = {})
#   return %add_8
triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 133632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    x1 = xindex // 128
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (128 + x0 + 384*x1), None)
    tmp4 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 * tmp4
    tmp7 = tmp5 + tmp6
    tmp8 = tmp2 + tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tl.store(in_out_ptr0 + (x2), tmp12, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vf/cvfbxtiwpembm7jfcmyzmj7y7af2vlxd3asblzybovijqofsa3lh.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states => add_tensor_239, view_20
#   hidden_states_1 => relu
# Graph fragment:
#   %_frozen_param26 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param26]
#   %mm_default_239 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_239]
#   %add_tensor_239 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg26_1, %mm_default_239), kwargs = {})
#   %view_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_239, [2, 32, 512]), kwargs = {})
#   %relu : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_20,), kwargs = {})
#   return %relu
triton_poi_fused__unsafe_view_addmm_relu_6 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_relu_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_relu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_relu_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ib/cibwmv7acvocu4ckelbmmmse2bxfctukwz7xgtjwjuackd4x2k77.py
# Topologically Sorted Source Nodes: [layer_outputs_2, add_9, mul_4, layer_outputs_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_9 => add_9
#   layer_outputs_2 => add_tensor_238, view_22
#   layer_outputs_3 => add_10
#   mul_4 => mul_4
# Graph fragment:
#   %_frozen_param28 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param28]
#   %mm_default_238 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_238]
#   %add_8 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=add_8]
#   %_frozen_param29 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param29]
#   %_frozen_param30 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param30]
#   %add_tensor_238 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, %mm_default_238), kwargs = {})
#   %view_22 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_238, [2, 32, 128]), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %add_8), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, %arg29_1), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg30_1), kwargs = {})
#   return %add_10
triton_poi_fused__unsafe_view_add_addmm_mul_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 132608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x2), None)
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pv/cpvclmbs4c6xqagr4mduwscr5pt6zekmimswggphqhqydhfgkvw2.py
# Topologically Sorted Source Nodes: [layer_outputs_8, add_17, mul_8, layer_outputs_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_17 => add_17
#   layer_outputs_10 => add_18
#   layer_outputs_8 => add_tensor_231, view_36
#   mul_8 => mul_8
# Graph fragment:
#   %_frozen_param50 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param50]
#   %mm_default_231 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_231]
#   %add_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_2]
#   %_frozen_param51 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param51]
#   %_frozen_param52 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param52]
#   %add_tensor_231 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg50_1, %mm_default_231), kwargs = {})
#   %view_36 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_231, [2, 32, 512]), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_36, %add_2), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_17, %arg51_1), kwargs = {})
#   %add_18 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %arg52_1), kwargs = {})
#   return %add_18
triton_poi_fused__unsafe_view_add_addmm_mul_8 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 530432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x2), None)
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/im/cimaprq56tiv2lp3jnzh2cot2kcrg4hctsolyom36yqwyjcthljc.py
# Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states_192 => add_tensor, view_843
#   hidden_states_193 => relu_96
#   hidden_states_194 => add_341, add_342, mul_193, mul_194, rsqrt, sub, var_mean
# Graph fragment:
#   %_frozen_param1112 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param1112]
#   %mm_default : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %getitem_97 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_97]
#   %buf728 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf728]
#   %_frozen_param1113 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param1113]
#   %_frozen_param1114 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param1114]
#   %add_tensor : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg1112_1, %mm_default), kwargs = {})
#   %view_843 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 32, 512]), kwargs = {})
#   %relu_96 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_843,), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%relu_96, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_96, %getitem_97), kwargs = {})
#   %add_341 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_96, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_341,), kwargs = {})
#   %mul_193 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_194 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_193, %arg1113_1), kwargs = {})
#   %add_342 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_194, %arg1114_1), kwargs = {})
#   return %getitem_97,%buf728,%add_342
triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_9 = async_compile.triton('triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 399360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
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
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 512.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-12, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y6/cy6q4hj5wvoee6riolharxa57xbr4hhseqmd2fbtdn4crdbtg7ow.py
# Topologically Sorted Source Nodes: [hidden_states_195, hidden_states_196], Original ATen: [aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   hidden_states_195 => view_845
#   hidden_states_196 => add_343
# Graph fragment:
#   %mm : Tensor "f32[64, 30522][30522, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param1116 : Tensor "f32[30522][1]cuda:0" = PlaceHolder[target=_frozen_param1116]
#   %view_845 : Tensor "f32[2, 32, 30522][976704, 30522, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 30522]), kwargs = {})
#   %add_343 : Tensor "f32[2, 32, 30522][976704, 30522, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_845, %arg1116_1), kwargs = {})
#   return %add_343
triton_poi_fused__unsafe_view_add_10 = async_compile.triton('triton_poi_fused__unsafe_view_add_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 23562984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1953408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 30522)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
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
        arg1120_1, = args
        args.clear()
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf733 = empty_strided_cuda((2, ), (1, ), torch.float32)
            # Unsorted Source Nodes: [], Original ATen: []
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_0.run(buf733, 2, stream=raw_stream0)
            buf10 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf10, 2048, stream=raw_stream0)
            buf40 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_18, view_3, query_layer_1, linear_19, view_4, key_layer_1, linear_20, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf40, 2048, stream=raw_stream0)
            buf70 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_33, view_6, query_layer_2, linear_34, view_7, key_layer_2, linear_35, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf70, 2048, stream=raw_stream0)
            buf100 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_48, view_9, query_layer_3, linear_49, view_10, key_layer_3, linear_50, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf100, 2048, stream=raw_stream0)
            buf130 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_63, view_12, query_layer_4, linear_64, view_13, key_layer_4, linear_65, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf130, 2048, stream=raw_stream0)
            buf160 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_78, view_15, query_layer_5, linear_79, view_16, key_layer_5, linear_80, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf160, 2048, stream=raw_stream0)
            buf190 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_93, view_18, query_layer_6, linear_94, view_19, key_layer_6, linear_95, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf190, 2048, stream=raw_stream0)
            buf220 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_108, view_21, query_layer_7, linear_109, view_22, key_layer_7, linear_110, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf220, 2048, stream=raw_stream0)
            buf250 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_123, view_24, query_layer_8, linear_124, view_25, key_layer_8, linear_125, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf250, 2048, stream=raw_stream0)
            buf280 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_138, view_27, query_layer_9, linear_139, view_28, key_layer_9, linear_140, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf280, 2048, stream=raw_stream0)
            buf310 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_153, view_30, query_layer_10, linear_154, view_31, key_layer_10, linear_155, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf310, 2048, stream=raw_stream0)
            buf340 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_168, view_33, query_layer_11, linear_169, view_34, key_layer_11, linear_170, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf340, 2048, stream=raw_stream0)
            buf370 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_183, view_36, query_layer_12, linear_184, view_37, key_layer_12, linear_185, view_38, value_layer_12, attn_output_48], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf370, 2048, stream=raw_stream0)
            buf400 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_198, view_39, query_layer_13, linear_199, view_40, key_layer_13, linear_200, view_41, value_layer_13, attn_output_52], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf400, 2048, stream=raw_stream0)
            buf430 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_213, view_42, query_layer_14, linear_214, view_43, key_layer_14, linear_215, view_44, value_layer_14, attn_output_56], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf430, 2048, stream=raw_stream0)
            buf460 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_228, view_45, query_layer_15, linear_229, view_46, key_layer_15, linear_230, view_47, value_layer_15, attn_output_60], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf460, 2048, stream=raw_stream0)
            buf490 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_243, view_48, query_layer_16, linear_244, view_49, key_layer_16, linear_245, view_50, value_layer_16, attn_output_64], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf490, 2048, stream=raw_stream0)
            buf520 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_258, view_51, query_layer_17, linear_259, view_52, key_layer_17, linear_260, view_53, value_layer_17, attn_output_68], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf520, 2048, stream=raw_stream0)
            buf550 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_273, view_54, query_layer_18, linear_274, view_55, key_layer_18, linear_275, view_56, value_layer_18, attn_output_72], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf550, 2048, stream=raw_stream0)
            buf580 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_288, view_57, query_layer_19, linear_289, view_58, key_layer_19, linear_290, view_59, value_layer_19, attn_output_76], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf580, 2048, stream=raw_stream0)
            buf610 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_303, view_60, query_layer_20, linear_304, view_61, key_layer_20, linear_305, view_62, value_layer_20, attn_output_80], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf610, 2048, stream=raw_stream0)
            buf640 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_318, view_63, query_layer_21, linear_319, view_64, key_layer_21, linear_320, view_65, value_layer_21, attn_output_84], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf640, 2048, stream=raw_stream0)
            buf670 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_333, view_66, query_layer_22, linear_334, view_67, key_layer_22, linear_335, view_68, value_layer_22, attn_output_88], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf670, 2048, stream=raw_stream0)
            buf700 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_348, view_69, query_layer_23, linear_349, view_70, key_layer_23, linear_350, view_71, value_layer_23, attn_output_92], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf700, 2048, stream=raw_stream0)
            assert_size_stride(arg1120_1, (2, 32), (32, 1), 'input')
            arg1120_1 = copy_if_misaligned(arg1120_1)
            buf3 = empty_strided_cuda((2, 32, 384), (12288, 384, 1), torch.float32)
            buf0 = reinterpret_tensor(buf3, (2, 32, 128), (12288, 384, 1), 0)  # alias
            buf1 = reinterpret_tensor(buf3, (2, 32, 128), (12288, 384, 1), 128)  # alias
            buf2 = reinterpret_tensor(buf3, (2, 32, 128), (12288, 384, 1), 256)  # alias
            # Topologically Sorted Source Nodes: [inputs_embeds, getitem_1, pad, getitem_2, pad_1], Original ATen: [aten.embedding, aten.slice, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_embedding_slice_2.run(arg1120_1, _frozen_param0, buf0, buf1, buf2, 8192, stream=raw_stream0)
            del arg1120_1
            del buf0
            del buf1
            del buf2
            buf4 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf3, (64, 384), (384, 1), 0), _frozen_param1120, out=buf4)
            buf5 = reinterpret_tensor(buf4, (2, 32, 512), (16384, 512, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds_2, add, token_type_ids, token_type_embeddings, embeddings, mul, embeddings_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.zeros, aten.embedding, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_embedding_mul_zeros_3.run(buf5, _frozen_param2, _frozen_param1121, _frozen_param4, _frozen_param5, _frozen_param6, 32768, stream=raw_stream0)
            buf6 = reinterpret_tensor(buf3, (64, 384), (384, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [layer_input], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1485, reinterpret_tensor(buf5, (64, 512), (512, 1), 0), _frozen_param1486, alpha=1, beta=1, out=buf6)
            buf7 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf6, _frozen_param13, _frozen_param14, buf7, 8192, stream=raw_stream0)
            buf8 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3, linear_3], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param16, reinterpret_tensor(buf7, (64, 128), (128, 1), 0), _frozen_param1124, alpha=1, beta=1, out=buf8)
            buf9 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3, linear_3, linear_4], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param18, reinterpret_tensor(buf7, (64, 128), (128, 1), 0), _frozen_param1125, alpha=1, beta=1, out=buf9)
            del buf7
            # Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf8, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf9, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf6, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf10, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf10
            buf12 = buf11[0]
            assert_tensor_metadata(buf12, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf12, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf11
            buf16 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, layer_outputs], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf12, (64, 128), (128, 1), 0), _frozen_param1127, out=buf16)
            buf17 = reinterpret_tensor(buf16, (2, 32, 128), (4096, 128, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs, layer_input, mul_1, layer_input_1, add_7, mul_3, layer_outputs_1], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf17, _frozen_param22, buf6, _frozen_param9, _frozen_param10, _frozen_param23, _frozen_param24, 8192, stream=raw_stream0)
            buf18 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf17, (64, 128), (128, 1), 0), _frozen_param1128, out=buf18)
            buf19 = reinterpret_tensor(buf18, (2, 32, 512), (16384, 512, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf19, _frozen_param26, 32768, stream=raw_stream0)
            buf20 = reinterpret_tensor(buf12, (64, 128), (128, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, layer_outputs_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf19, (64, 512), (512, 1), 0), _frozen_param1129, out=buf20)
            buf21 = reinterpret_tensor(buf20, (2, 32, 128), (4096, 128, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_2, add_9, mul_4, layer_outputs_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf21, _frozen_param28, buf17, _frozen_param29, _frozen_param30, 8192, stream=raw_stream0)
            buf22 = reinterpret_tensor(buf19, (64, 512), (512, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf21, (64, 128), (128, 1), 0), _frozen_param1130, out=buf22)
            buf23 = reinterpret_tensor(buf22, (2, 32, 512), (16384, 512, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, hidden_states_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf23, _frozen_param32, 32768, stream=raw_stream0)
            buf24 = reinterpret_tensor(buf17, (64, 128), (128, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, hidden_states_3, layer_outputs_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf23, (64, 512), (512, 1), 0), _frozen_param1131, out=buf24)
            buf25 = reinterpret_tensor(buf24, (2, 32, 128), (4096, 128, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_4, add_11, mul_5, layer_outputs_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf25, _frozen_param34, buf21, _frozen_param35, _frozen_param36, 8192, stream=raw_stream0)
            buf26 = reinterpret_tensor(buf23, (64, 512), (512, 1), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf25, (64, 128), (128, 1), 0), _frozen_param1132, out=buf26)
            buf27 = reinterpret_tensor(buf26, (2, 32, 512), (16384, 512, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf27, _frozen_param38, 32768, stream=raw_stream0)
            buf28 = reinterpret_tensor(buf21, (64, 128), (128, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5, layer_outputs_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 512), (512, 1), 0), _frozen_param1133, out=buf28)
            buf29 = reinterpret_tensor(buf28, (2, 32, 128), (4096, 128, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_6, add_13, mul_6, layer_outputs_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf29, _frozen_param40, buf25, _frozen_param41, _frozen_param42, 8192, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf27, (64, 512), (512, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf29, (64, 128), (128, 1), 0), _frozen_param1134, out=buf30)
            buf31 = reinterpret_tensor(buf30, (2, 32, 512), (16384, 512, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf31, _frozen_param44, 32768, stream=raw_stream0)
            buf32 = reinterpret_tensor(buf25, (64, 128), (128, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, hidden_states_7, layer_output], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf31, (64, 512), (512, 1), 0), _frozen_param1135, out=buf32)
            buf33 = reinterpret_tensor(buf32, (2, 32, 128), (4096, 128, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [layer_output, add_15, mul_7, layer_output_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf33, _frozen_param46, buf29, _frozen_param47, _frozen_param48, 8192, stream=raw_stream0)
            buf34 = reinterpret_tensor(buf31, (64, 512), (512, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [layer_output, add_15, mul_7, layer_output_1, layer_outputs_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf33, (64, 128), (128, 1), 0), _frozen_param1136, out=buf34)
            buf35 = reinterpret_tensor(buf34, (2, 32, 512), (16384, 512, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_8, add_17, mul_8, layer_outputs_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf35, _frozen_param50, buf5, _frozen_param51, _frozen_param52, 32768, stream=raw_stream0)
            buf36 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [layer_input_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1487, reinterpret_tensor(buf35, (64, 512), (512, 1), 0), _frozen_param1488, alpha=1, beta=1, out=buf36)
            buf37 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6, mul_10, layer_input_7], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf36, _frozen_param59, _frozen_param60, buf37, 8192, stream=raw_stream0)
            buf38 = reinterpret_tensor(buf29, (64, 128), (128, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6, mul_10, layer_input_7, linear_18], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param62, reinterpret_tensor(buf37, (64, 128), (128, 1), 0), _frozen_param1139, alpha=1, beta=1, out=buf38)
            buf39 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6, mul_10, layer_input_7, linear_18, linear_19], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param64, reinterpret_tensor(buf37, (64, 128), (128, 1), 0), _frozen_param1140, alpha=1, beta=1, out=buf39)
            del buf37
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_18, view_3, query_layer_1, linear_19, view_4, key_layer_1, linear_20, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf41 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf38, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf39, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf36, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf40, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf40
            buf42 = buf41[0]
            assert_tensor_metadata(buf42, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf42, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf41
            buf46 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, layer_outputs_11], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf42, (64, 128), (128, 1), 0), _frozen_param1142, out=buf46)
            buf47 = reinterpret_tensor(buf46, (2, 32, 128), (4096, 128, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_11, layer_input_4, mul_9, layer_input_5, add_21, mul_11, layer_outputs_12], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf47, _frozen_param68, buf36, _frozen_param55, _frozen_param56, _frozen_param69, _frozen_param70, 8192, stream=raw_stream0)
            buf48 = reinterpret_tensor(buf5, (64, 512), (512, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf47, (64, 128), (128, 1), 0), _frozen_param1143, out=buf48)
            buf49 = reinterpret_tensor(buf48, (2, 32, 512), (16384, 512, 1), 0); del buf48  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf49, _frozen_param72, 32768, stream=raw_stream0)
            buf50 = reinterpret_tensor(buf42, (64, 128), (128, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_9, layer_outputs_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf49, (64, 512), (512, 1), 0), _frozen_param1144, out=buf50)
            buf51 = reinterpret_tensor(buf50, (2, 32, 128), (4096, 128, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_13, add_23, mul_12, layer_outputs_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf51, _frozen_param74, buf47, _frozen_param75, _frozen_param76, 8192, stream=raw_stream0)
            buf52 = reinterpret_tensor(buf49, (64, 512), (512, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf51, (64, 128), (128, 1), 0), _frozen_param1145, out=buf52)
            buf53 = reinterpret_tensor(buf52, (2, 32, 512), (16384, 512, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf53, _frozen_param78, 32768, stream=raw_stream0)
            buf54 = reinterpret_tensor(buf47, (64, 128), (128, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11, layer_outputs_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf53, (64, 512), (512, 1), 0), _frozen_param1146, out=buf54)
            buf55 = reinterpret_tensor(buf54, (2, 32, 128), (4096, 128, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_15, add_25, mul_13, layer_outputs_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf55, _frozen_param80, buf51, _frozen_param81, _frozen_param82, 8192, stream=raw_stream0)
            buf56 = reinterpret_tensor(buf53, (64, 512), (512, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf55, (64, 128), (128, 1), 0), _frozen_param1147, out=buf56)
            buf57 = reinterpret_tensor(buf56, (2, 32, 512), (16384, 512, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf57, _frozen_param84, 32768, stream=raw_stream0)
            buf58 = reinterpret_tensor(buf51, (64, 128), (128, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13, layer_outputs_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf57, (64, 512), (512, 1), 0), _frozen_param1148, out=buf58)
            buf59 = reinterpret_tensor(buf58, (2, 32, 128), (4096, 128, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_17, add_27, mul_14, layer_outputs_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf59, _frozen_param86, buf55, _frozen_param87, _frozen_param88, 8192, stream=raw_stream0)
            buf60 = reinterpret_tensor(buf57, (64, 512), (512, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf59, (64, 128), (128, 1), 0), _frozen_param1149, out=buf60)
            buf61 = reinterpret_tensor(buf60, (2, 32, 512), (16384, 512, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf61, _frozen_param90, 32768, stream=raw_stream0)
            buf62 = reinterpret_tensor(buf55, (64, 128), (128, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, hidden_states_15, layer_output_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf61, (64, 512), (512, 1), 0), _frozen_param1150, out=buf62)
            buf63 = reinterpret_tensor(buf62, (2, 32, 128), (4096, 128, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, add_29, mul_15, layer_output_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf63, _frozen_param92, buf59, _frozen_param93, _frozen_param94, 8192, stream=raw_stream0)
            buf64 = reinterpret_tensor(buf61, (64, 512), (512, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, add_29, mul_15, layer_output_3, layer_outputs_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf63, (64, 128), (128, 1), 0), _frozen_param1151, out=buf64)
            buf65 = reinterpret_tensor(buf64, (2, 32, 512), (16384, 512, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_19, add_31, mul_16, layer_outputs_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf65, _frozen_param96, buf35, _frozen_param97, _frozen_param98, 32768, stream=raw_stream0)
            buf66 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [layer_input_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1489, reinterpret_tensor(buf65, (64, 512), (512, 1), 0), _frozen_param1490, alpha=1, beta=1, out=buf66)
            buf67 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10, mul_18, layer_input_11], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf66, _frozen_param105, _frozen_param106, buf67, 8192, stream=raw_stream0)
            buf68 = reinterpret_tensor(buf59, (64, 128), (128, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10, mul_18, layer_input_11, linear_33], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param108, reinterpret_tensor(buf67, (64, 128), (128, 1), 0), _frozen_param1154, alpha=1, beta=1, out=buf68)
            buf69 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10, mul_18, layer_input_11, linear_33, linear_34], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param110, reinterpret_tensor(buf67, (64, 128), (128, 1), 0), _frozen_param1155, alpha=1, beta=1, out=buf69)
            del buf67
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_33, view_6, query_layer_2, linear_34, view_7, key_layer_2, linear_35, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf71 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf68, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf69, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf66, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf70, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf70
            buf72 = buf71[0]
            assert_tensor_metadata(buf72, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf72, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf71
            buf76 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, layer_outputs_22], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf72, (64, 128), (128, 1), 0), _frozen_param1157, out=buf76)
            buf77 = reinterpret_tensor(buf76, (2, 32, 128), (4096, 128, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_22, layer_input_8, mul_17, layer_input_9, add_35, mul_19, layer_outputs_23], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf77, _frozen_param114, buf66, _frozen_param101, _frozen_param102, _frozen_param115, _frozen_param116, 8192, stream=raw_stream0)
            buf78 = reinterpret_tensor(buf35, (64, 512), (512, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (64, 128), (128, 1), 0), _frozen_param1158, out=buf78)
            buf79 = reinterpret_tensor(buf78, (2, 32, 512), (16384, 512, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, hidden_states_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf79, _frozen_param118, 32768, stream=raw_stream0)
            buf80 = reinterpret_tensor(buf72, (64, 128), (128, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, hidden_states_17, layer_outputs_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf79, (64, 512), (512, 1), 0), _frozen_param1159, out=buf80)
            buf81 = reinterpret_tensor(buf80, (2, 32, 128), (4096, 128, 1), 0); del buf80  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_24, add_37, mul_20, layer_outputs_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf81, _frozen_param120, buf77, _frozen_param121, _frozen_param122, 8192, stream=raw_stream0)
            buf82 = reinterpret_tensor(buf79, (64, 512), (512, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf81, (64, 128), (128, 1), 0), _frozen_param1160, out=buf82)
            buf83 = reinterpret_tensor(buf82, (2, 32, 512), (16384, 512, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf83, _frozen_param124, 32768, stream=raw_stream0)
            buf84 = reinterpret_tensor(buf77, (64, 128), (128, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, hidden_states_19, layer_outputs_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf83, (64, 512), (512, 1), 0), _frozen_param1161, out=buf84)
            buf85 = reinterpret_tensor(buf84, (2, 32, 128), (4096, 128, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_26, add_39, mul_21, layer_outputs_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf85, _frozen_param126, buf81, _frozen_param127, _frozen_param128, 8192, stream=raw_stream0)
            buf86 = reinterpret_tensor(buf83, (64, 512), (512, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf85, (64, 128), (128, 1), 0), _frozen_param1162, out=buf86)
            buf87 = reinterpret_tensor(buf86, (2, 32, 512), (16384, 512, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf87, _frozen_param130, 32768, stream=raw_stream0)
            buf88 = reinterpret_tensor(buf81, (64, 128), (128, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21, layer_outputs_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf87, (64, 512), (512, 1), 0), _frozen_param1163, out=buf88)
            buf89 = reinterpret_tensor(buf88, (2, 32, 128), (4096, 128, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_28, add_41, mul_22, layer_outputs_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf89, _frozen_param132, buf85, _frozen_param133, _frozen_param134, 8192, stream=raw_stream0)
            buf90 = reinterpret_tensor(buf87, (64, 512), (512, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf89, (64, 128), (128, 1), 0), _frozen_param1164, out=buf90)
            buf91 = reinterpret_tensor(buf90, (2, 32, 512), (16384, 512, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf91, _frozen_param136, 32768, stream=raw_stream0)
            buf92 = reinterpret_tensor(buf85, (64, 128), (128, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, hidden_states_23, layer_output_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf91, (64, 512), (512, 1), 0), _frozen_param1165, out=buf92)
            buf93 = reinterpret_tensor(buf92, (2, 32, 128), (4096, 128, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, add_43, mul_23, layer_output_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf93, _frozen_param138, buf89, _frozen_param139, _frozen_param140, 8192, stream=raw_stream0)
            buf94 = reinterpret_tensor(buf91, (64, 512), (512, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, add_43, mul_23, layer_output_5, layer_outputs_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf93, (64, 128), (128, 1), 0), _frozen_param1166, out=buf94)
            buf95 = reinterpret_tensor(buf94, (2, 32, 512), (16384, 512, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_30, add_45, mul_24, layer_outputs_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf95, _frozen_param142, buf65, _frozen_param143, _frozen_param144, 32768, stream=raw_stream0)
            buf96 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [layer_input_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1491, reinterpret_tensor(buf95, (64, 512), (512, 1), 0), _frozen_param1492, alpha=1, beta=1, out=buf96)
            buf97 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14, mul_26, layer_input_15], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf96, _frozen_param151, _frozen_param152, buf97, 8192, stream=raw_stream0)
            buf98 = reinterpret_tensor(buf89, (64, 128), (128, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14, mul_26, layer_input_15, linear_48], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param154, reinterpret_tensor(buf97, (64, 128), (128, 1), 0), _frozen_param1169, alpha=1, beta=1, out=buf98)
            buf99 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14, mul_26, layer_input_15, linear_48, linear_49], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param156, reinterpret_tensor(buf97, (64, 128), (128, 1), 0), _frozen_param1170, alpha=1, beta=1, out=buf99)
            del buf97
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_48, view_9, query_layer_3, linear_49, view_10, key_layer_3, linear_50, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf101 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf98, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf99, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf96, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf100, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf100
            buf102 = buf101[0]
            assert_tensor_metadata(buf102, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf102, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf101
            buf106 = buf99; del buf99  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, layer_outputs_33], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf102, (64, 128), (128, 1), 0), _frozen_param1172, out=buf106)
            buf107 = reinterpret_tensor(buf106, (2, 32, 128), (4096, 128, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_33, layer_input_12, mul_25, layer_input_13, add_49, mul_27, layer_outputs_34], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf107, _frozen_param160, buf96, _frozen_param147, _frozen_param148, _frozen_param161, _frozen_param162, 8192, stream=raw_stream0)
            buf108 = reinterpret_tensor(buf65, (64, 512), (512, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf107, (64, 128), (128, 1), 0), _frozen_param1173, out=buf108)
            buf109 = reinterpret_tensor(buf108, (2, 32, 512), (16384, 512, 1), 0); del buf108  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf109, _frozen_param164, 32768, stream=raw_stream0)
            buf110 = reinterpret_tensor(buf102, (64, 128), (128, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25, layer_outputs_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf109, (64, 512), (512, 1), 0), _frozen_param1174, out=buf110)
            buf111 = reinterpret_tensor(buf110, (2, 32, 128), (4096, 128, 1), 0); del buf110  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_35, add_51, mul_28, layer_outputs_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf111, _frozen_param166, buf107, _frozen_param167, _frozen_param168, 8192, stream=raw_stream0)
            buf112 = reinterpret_tensor(buf109, (64, 512), (512, 1), 0); del buf109  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf111, (64, 128), (128, 1), 0), _frozen_param1175, out=buf112)
            buf113 = reinterpret_tensor(buf112, (2, 32, 512), (16384, 512, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, hidden_states_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf113, _frozen_param170, 32768, stream=raw_stream0)
            buf114 = reinterpret_tensor(buf107, (64, 128), (128, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, hidden_states_27, layer_outputs_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf113, (64, 512), (512, 1), 0), _frozen_param1176, out=buf114)
            buf115 = reinterpret_tensor(buf114, (2, 32, 128), (4096, 128, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_37, add_53, mul_29, layer_outputs_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf115, _frozen_param172, buf111, _frozen_param173, _frozen_param174, 8192, stream=raw_stream0)
            buf116 = reinterpret_tensor(buf113, (64, 512), (512, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf115, (64, 128), (128, 1), 0), _frozen_param1177, out=buf116)
            buf117 = reinterpret_tensor(buf116, (2, 32, 512), (16384, 512, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf117, _frozen_param176, 32768, stream=raw_stream0)
            buf118 = reinterpret_tensor(buf111, (64, 128), (128, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29, layer_outputs_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf117, (64, 512), (512, 1), 0), _frozen_param1178, out=buf118)
            buf119 = reinterpret_tensor(buf118, (2, 32, 128), (4096, 128, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_39, add_55, mul_30, layer_outputs_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf119, _frozen_param178, buf115, _frozen_param179, _frozen_param180, 8192, stream=raw_stream0)
            buf120 = reinterpret_tensor(buf117, (64, 512), (512, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf119, (64, 128), (128, 1), 0), _frozen_param1179, out=buf120)
            buf121 = reinterpret_tensor(buf120, (2, 32, 512), (16384, 512, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf121, _frozen_param182, 32768, stream=raw_stream0)
            buf122 = reinterpret_tensor(buf115, (64, 128), (128, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, hidden_states_31, layer_output_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf121, (64, 512), (512, 1), 0), _frozen_param1180, out=buf122)
            buf123 = reinterpret_tensor(buf122, (2, 32, 128), (4096, 128, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [layer_output_6, add_57, mul_31, layer_output_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf123, _frozen_param184, buf119, _frozen_param185, _frozen_param186, 8192, stream=raw_stream0)
            buf124 = reinterpret_tensor(buf121, (64, 512), (512, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [layer_output_6, add_57, mul_31, layer_output_7, layer_outputs_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf123, (64, 128), (128, 1), 0), _frozen_param1181, out=buf124)
            buf125 = reinterpret_tensor(buf124, (2, 32, 512), (16384, 512, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_41, add_59, mul_32, layer_outputs_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf125, _frozen_param188, buf95, _frozen_param189, _frozen_param190, 32768, stream=raw_stream0)
            buf126 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [layer_input_16], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1493, reinterpret_tensor(buf125, (64, 512), (512, 1), 0), _frozen_param1494, alpha=1, beta=1, out=buf126)
            buf127 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18, mul_34, layer_input_19], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf126, _frozen_param197, _frozen_param198, buf127, 8192, stream=raw_stream0)
            buf128 = reinterpret_tensor(buf119, (64, 128), (128, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18, mul_34, layer_input_19, linear_63], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param200, reinterpret_tensor(buf127, (64, 128), (128, 1), 0), _frozen_param1184, alpha=1, beta=1, out=buf128)
            buf129 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18, mul_34, layer_input_19, linear_63, linear_64], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param202, reinterpret_tensor(buf127, (64, 128), (128, 1), 0), _frozen_param1185, alpha=1, beta=1, out=buf129)
            del buf127
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_63, view_12, query_layer_4, linear_64, view_13, key_layer_4, linear_65, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf131 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf128, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf129, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf126, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf130, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf130
            buf132 = buf131[0]
            assert_tensor_metadata(buf132, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf132, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf131
            buf136 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, layer_outputs_44], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf132, (64, 128), (128, 1), 0), _frozen_param1187, out=buf136)
            buf137 = reinterpret_tensor(buf136, (2, 32, 128), (4096, 128, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_44, layer_input_16, mul_33, layer_input_17, add_63, mul_35, layer_outputs_45], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf137, _frozen_param206, buf126, _frozen_param193, _frozen_param194, _frozen_param207, _frozen_param208, 8192, stream=raw_stream0)
            buf138 = reinterpret_tensor(buf95, (64, 512), (512, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf137, (64, 128), (128, 1), 0), _frozen_param1188, out=buf138)
            buf139 = reinterpret_tensor(buf138, (2, 32, 512), (16384, 512, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, hidden_states_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf139, _frozen_param210, 32768, stream=raw_stream0)
            buf140 = reinterpret_tensor(buf132, (64, 128), (128, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, hidden_states_33, layer_outputs_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf139, (64, 512), (512, 1), 0), _frozen_param1189, out=buf140)
            buf141 = reinterpret_tensor(buf140, (2, 32, 128), (4096, 128, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_46, add_65, mul_36, layer_outputs_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf141, _frozen_param212, buf137, _frozen_param213, _frozen_param214, 8192, stream=raw_stream0)
            buf142 = reinterpret_tensor(buf139, (64, 512), (512, 1), 0); del buf139  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf141, (64, 128), (128, 1), 0), _frozen_param1190, out=buf142)
            buf143 = reinterpret_tensor(buf142, (2, 32, 512), (16384, 512, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf143, _frozen_param216, 32768, stream=raw_stream0)
            buf144 = reinterpret_tensor(buf137, (64, 128), (128, 1), 0); del buf137  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, hidden_states_35, layer_outputs_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf143, (64, 512), (512, 1), 0), _frozen_param1191, out=buf144)
            buf145 = reinterpret_tensor(buf144, (2, 32, 128), (4096, 128, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_48, add_67, mul_37, layer_outputs_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf145, _frozen_param218, buf141, _frozen_param219, _frozen_param220, 8192, stream=raw_stream0)
            buf146 = reinterpret_tensor(buf143, (64, 512), (512, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf145, (64, 128), (128, 1), 0), _frozen_param1192, out=buf146)
            buf147 = reinterpret_tensor(buf146, (2, 32, 512), (16384, 512, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf147, _frozen_param222, 32768, stream=raw_stream0)
            buf148 = reinterpret_tensor(buf141, (64, 128), (128, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37, layer_outputs_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf147, (64, 512), (512, 1), 0), _frozen_param1193, out=buf148)
            buf149 = reinterpret_tensor(buf148, (2, 32, 128), (4096, 128, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_50, add_69, mul_38, layer_outputs_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf149, _frozen_param224, buf145, _frozen_param225, _frozen_param226, 8192, stream=raw_stream0)
            buf150 = reinterpret_tensor(buf147, (64, 512), (512, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (64, 128), (128, 1), 0), _frozen_param1194, out=buf150)
            buf151 = reinterpret_tensor(buf150, (2, 32, 512), (16384, 512, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf151, _frozen_param228, 32768, stream=raw_stream0)
            buf152 = reinterpret_tensor(buf145, (64, 128), (128, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39, layer_output_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf151, (64, 512), (512, 1), 0), _frozen_param1195, out=buf152)
            buf153 = reinterpret_tensor(buf152, (2, 32, 128), (4096, 128, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [layer_output_8, add_71, mul_39, layer_output_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf153, _frozen_param230, buf149, _frozen_param231, _frozen_param232, 8192, stream=raw_stream0)
            buf154 = reinterpret_tensor(buf151, (64, 512), (512, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [layer_output_8, add_71, mul_39, layer_output_9, layer_outputs_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf153, (64, 128), (128, 1), 0), _frozen_param1196, out=buf154)
            buf155 = reinterpret_tensor(buf154, (2, 32, 512), (16384, 512, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_52, add_73, mul_40, layer_outputs_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf155, _frozen_param234, buf125, _frozen_param235, _frozen_param236, 32768, stream=raw_stream0)
            buf156 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [layer_input_20], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1495, reinterpret_tensor(buf155, (64, 512), (512, 1), 0), _frozen_param1496, alpha=1, beta=1, out=buf156)
            buf157 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22, mul_42, layer_input_23], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf156, _frozen_param243, _frozen_param244, buf157, 8192, stream=raw_stream0)
            buf158 = reinterpret_tensor(buf149, (64, 128), (128, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22, mul_42, layer_input_23, linear_78], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param246, reinterpret_tensor(buf157, (64, 128), (128, 1), 0), _frozen_param1199, alpha=1, beta=1, out=buf158)
            buf159 = buf128; del buf128  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22, mul_42, layer_input_23, linear_78, linear_79], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param248, reinterpret_tensor(buf157, (64, 128), (128, 1), 0), _frozen_param1200, alpha=1, beta=1, out=buf159)
            del buf157
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_78, view_15, query_layer_5, linear_79, view_16, key_layer_5, linear_80, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf161 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf158, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf159, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf156, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf160, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf160
            buf162 = buf161[0]
            assert_tensor_metadata(buf162, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf162, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf161
            buf166 = buf159; del buf159  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, layer_outputs_55], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf162, (64, 128), (128, 1), 0), _frozen_param1202, out=buf166)
            buf167 = reinterpret_tensor(buf166, (2, 32, 128), (4096, 128, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_55, layer_input_20, mul_41, layer_input_21, add_77, mul_43, layer_outputs_56], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf167, _frozen_param252, buf156, _frozen_param239, _frozen_param240, _frozen_param253, _frozen_param254, 8192, stream=raw_stream0)
            buf168 = reinterpret_tensor(buf125, (64, 512), (512, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf167, (64, 128), (128, 1), 0), _frozen_param1203, out=buf168)
            buf169 = reinterpret_tensor(buf168, (2, 32, 512), (16384, 512, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, hidden_states_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf169, _frozen_param256, 32768, stream=raw_stream0)
            buf170 = reinterpret_tensor(buf162, (64, 128), (128, 1), 0); del buf162  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, hidden_states_41, layer_outputs_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf169, (64, 512), (512, 1), 0), _frozen_param1204, out=buf170)
            buf171 = reinterpret_tensor(buf170, (2, 32, 128), (4096, 128, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_57, add_79, mul_44, layer_outputs_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf171, _frozen_param258, buf167, _frozen_param259, _frozen_param260, 8192, stream=raw_stream0)
            buf172 = reinterpret_tensor(buf169, (64, 512), (512, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf171, (64, 128), (128, 1), 0), _frozen_param1205, out=buf172)
            buf173 = reinterpret_tensor(buf172, (2, 32, 512), (16384, 512, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf173, _frozen_param262, 32768, stream=raw_stream0)
            buf174 = reinterpret_tensor(buf167, (64, 128), (128, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, hidden_states_43, layer_outputs_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf173, (64, 512), (512, 1), 0), _frozen_param1206, out=buf174)
            buf175 = reinterpret_tensor(buf174, (2, 32, 128), (4096, 128, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_59, add_81, mul_45, layer_outputs_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf175, _frozen_param264, buf171, _frozen_param265, _frozen_param266, 8192, stream=raw_stream0)
            buf176 = reinterpret_tensor(buf173, (64, 512), (512, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf175, (64, 128), (128, 1), 0), _frozen_param1207, out=buf176)
            buf177 = reinterpret_tensor(buf176, (2, 32, 512), (16384, 512, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf177, _frozen_param268, 32768, stream=raw_stream0)
            buf178 = reinterpret_tensor(buf171, (64, 128), (128, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45, layer_outputs_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf177, (64, 512), (512, 1), 0), _frozen_param1208, out=buf178)
            buf179 = reinterpret_tensor(buf178, (2, 32, 128), (4096, 128, 1), 0); del buf178  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_61, add_83, mul_46, layer_outputs_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf179, _frozen_param270, buf175, _frozen_param271, _frozen_param272, 8192, stream=raw_stream0)
            buf180 = reinterpret_tensor(buf177, (64, 512), (512, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf179, (64, 128), (128, 1), 0), _frozen_param1209, out=buf180)
            buf181 = reinterpret_tensor(buf180, (2, 32, 512), (16384, 512, 1), 0); del buf180  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf181, _frozen_param274, 32768, stream=raw_stream0)
            buf182 = reinterpret_tensor(buf175, (64, 128), (128, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, hidden_states_47, layer_output_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf181, (64, 512), (512, 1), 0), _frozen_param1210, out=buf182)
            buf183 = reinterpret_tensor(buf182, (2, 32, 128), (4096, 128, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [layer_output_10, add_85, mul_47, layer_output_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf183, _frozen_param276, buf179, _frozen_param277, _frozen_param278, 8192, stream=raw_stream0)
            buf184 = reinterpret_tensor(buf181, (64, 512), (512, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [layer_output_10, add_85, mul_47, layer_output_11, layer_outputs_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf183, (64, 128), (128, 1), 0), _frozen_param1211, out=buf184)
            buf185 = reinterpret_tensor(buf184, (2, 32, 512), (16384, 512, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_63, add_87, mul_48, layer_outputs_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf185, _frozen_param280, buf155, _frozen_param281, _frozen_param282, 32768, stream=raw_stream0)
            buf186 = buf156; del buf156  # reuse
            # Topologically Sorted Source Nodes: [layer_input_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1497, reinterpret_tensor(buf185, (64, 512), (512, 1), 0), _frozen_param1498, alpha=1, beta=1, out=buf186)
            buf187 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26, mul_50, layer_input_27], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf186, _frozen_param289, _frozen_param290, buf187, 8192, stream=raw_stream0)
            buf188 = reinterpret_tensor(buf179, (64, 128), (128, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26, mul_50, layer_input_27, linear_93], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param292, reinterpret_tensor(buf187, (64, 128), (128, 1), 0), _frozen_param1214, alpha=1, beta=1, out=buf188)
            buf189 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26, mul_50, layer_input_27, linear_93, linear_94], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param294, reinterpret_tensor(buf187, (64, 128), (128, 1), 0), _frozen_param1215, alpha=1, beta=1, out=buf189)
            del buf187
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_93, view_18, query_layer_6, linear_94, view_19, key_layer_6, linear_95, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf191 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf188, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf189, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf186, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf190, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf190
            buf192 = buf191[0]
            assert_tensor_metadata(buf192, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf192, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf191
            buf196 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, layer_outputs_66], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf192, (64, 128), (128, 1), 0), _frozen_param1217, out=buf196)
            buf197 = reinterpret_tensor(buf196, (2, 32, 128), (4096, 128, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_66, layer_input_24, mul_49, layer_input_25, add_91, mul_51, layer_outputs_67], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf197, _frozen_param298, buf186, _frozen_param285, _frozen_param286, _frozen_param299, _frozen_param300, 8192, stream=raw_stream0)
            buf198 = reinterpret_tensor(buf155, (64, 512), (512, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf197, (64, 128), (128, 1), 0), _frozen_param1218, out=buf198)
            buf199 = reinterpret_tensor(buf198, (2, 32, 512), (16384, 512, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, hidden_states_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf199, _frozen_param302, 32768, stream=raw_stream0)
            buf200 = reinterpret_tensor(buf192, (64, 128), (128, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, hidden_states_49, layer_outputs_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf199, (64, 512), (512, 1), 0), _frozen_param1219, out=buf200)
            buf201 = reinterpret_tensor(buf200, (2, 32, 128), (4096, 128, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_68, add_93, mul_52, layer_outputs_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf201, _frozen_param304, buf197, _frozen_param305, _frozen_param306, 8192, stream=raw_stream0)
            buf202 = reinterpret_tensor(buf199, (64, 512), (512, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf201, (64, 128), (128, 1), 0), _frozen_param1220, out=buf202)
            buf203 = reinterpret_tensor(buf202, (2, 32, 512), (16384, 512, 1), 0); del buf202  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf203, _frozen_param308, 32768, stream=raw_stream0)
            buf204 = reinterpret_tensor(buf197, (64, 128), (128, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51, layer_outputs_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf203, (64, 512), (512, 1), 0), _frozen_param1221, out=buf204)
            buf205 = reinterpret_tensor(buf204, (2, 32, 128), (4096, 128, 1), 0); del buf204  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_70, add_95, mul_53, layer_outputs_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf205, _frozen_param310, buf201, _frozen_param311, _frozen_param312, 8192, stream=raw_stream0)
            buf206 = reinterpret_tensor(buf203, (64, 512), (512, 1), 0); del buf203  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf205, (64, 128), (128, 1), 0), _frozen_param1222, out=buf206)
            buf207 = reinterpret_tensor(buf206, (2, 32, 512), (16384, 512, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf207, _frozen_param314, 32768, stream=raw_stream0)
            buf208 = reinterpret_tensor(buf201, (64, 128), (128, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53, layer_outputs_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf207, (64, 512), (512, 1), 0), _frozen_param1223, out=buf208)
            buf209 = reinterpret_tensor(buf208, (2, 32, 128), (4096, 128, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_72, add_97, mul_54, layer_outputs_73], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf209, _frozen_param316, buf205, _frozen_param317, _frozen_param318, 8192, stream=raw_stream0)
            buf210 = reinterpret_tensor(buf207, (64, 512), (512, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf209, (64, 128), (128, 1), 0), _frozen_param1224, out=buf210)
            buf211 = reinterpret_tensor(buf210, (2, 32, 512), (16384, 512, 1), 0); del buf210  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf211, _frozen_param320, 32768, stream=raw_stream0)
            buf212 = reinterpret_tensor(buf205, (64, 128), (128, 1), 0); del buf205  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, hidden_states_55, layer_output_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf211, (64, 512), (512, 1), 0), _frozen_param1225, out=buf212)
            buf213 = reinterpret_tensor(buf212, (2, 32, 128), (4096, 128, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [layer_output_12, add_99, mul_55, layer_output_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf213, _frozen_param322, buf209, _frozen_param323, _frozen_param324, 8192, stream=raw_stream0)
            buf214 = reinterpret_tensor(buf211, (64, 512), (512, 1), 0); del buf211  # reuse
            # Topologically Sorted Source Nodes: [layer_output_12, add_99, mul_55, layer_output_13, layer_outputs_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf213, (64, 128), (128, 1), 0), _frozen_param1226, out=buf214)
            buf215 = reinterpret_tensor(buf214, (2, 32, 512), (16384, 512, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_74, add_101, mul_56, layer_outputs_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf215, _frozen_param326, buf185, _frozen_param327, _frozen_param328, 32768, stream=raw_stream0)
            buf216 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [layer_input_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1499, reinterpret_tensor(buf215, (64, 512), (512, 1), 0), _frozen_param1500, alpha=1, beta=1, out=buf216)
            buf217 = buf213; del buf213  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30, mul_58, layer_input_31], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf216, _frozen_param335, _frozen_param336, buf217, 8192, stream=raw_stream0)
            buf218 = reinterpret_tensor(buf209, (64, 128), (128, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30, mul_58, layer_input_31, linear_108], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param338, reinterpret_tensor(buf217, (64, 128), (128, 1), 0), _frozen_param1229, alpha=1, beta=1, out=buf218)
            buf219 = buf188; del buf188  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30, mul_58, layer_input_31, linear_108, linear_109], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param340, reinterpret_tensor(buf217, (64, 128), (128, 1), 0), _frozen_param1230, alpha=1, beta=1, out=buf219)
            del buf217
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_108, view_21, query_layer_7, linear_109, view_22, key_layer_7, linear_110, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf221 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf218, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf219, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf216, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf220, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf220
            buf222 = buf221[0]
            assert_tensor_metadata(buf222, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf222, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf221
            buf226 = buf219; del buf219  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, layer_outputs_77], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf222, (64, 128), (128, 1), 0), _frozen_param1232, out=buf226)
            buf227 = reinterpret_tensor(buf226, (2, 32, 128), (4096, 128, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_77, layer_input_28, mul_57, layer_input_29, add_105, mul_59, layer_outputs_78], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf227, _frozen_param344, buf216, _frozen_param331, _frozen_param332, _frozen_param345, _frozen_param346, 8192, stream=raw_stream0)
            buf228 = reinterpret_tensor(buf185, (64, 512), (512, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf227, (64, 128), (128, 1), 0), _frozen_param1233, out=buf228)
            buf229 = reinterpret_tensor(buf228, (2, 32, 512), (16384, 512, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, hidden_states_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf229, _frozen_param348, 32768, stream=raw_stream0)
            buf230 = reinterpret_tensor(buf222, (64, 128), (128, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, hidden_states_57, layer_outputs_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf229, (64, 512), (512, 1), 0), _frozen_param1234, out=buf230)
            buf231 = reinterpret_tensor(buf230, (2, 32, 128), (4096, 128, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_79, add_107, mul_60, layer_outputs_80], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf231, _frozen_param350, buf227, _frozen_param351, _frozen_param352, 8192, stream=raw_stream0)
            buf232 = reinterpret_tensor(buf229, (64, 512), (512, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf231, (64, 128), (128, 1), 0), _frozen_param1235, out=buf232)
            buf233 = reinterpret_tensor(buf232, (2, 32, 512), (16384, 512, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf233, _frozen_param354, 32768, stream=raw_stream0)
            buf234 = reinterpret_tensor(buf227, (64, 128), (128, 1), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59, layer_outputs_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf233, (64, 512), (512, 1), 0), _frozen_param1236, out=buf234)
            buf235 = reinterpret_tensor(buf234, (2, 32, 128), (4096, 128, 1), 0); del buf234  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_81, add_109, mul_61, layer_outputs_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf235, _frozen_param356, buf231, _frozen_param357, _frozen_param358, 8192, stream=raw_stream0)
            buf236 = reinterpret_tensor(buf233, (64, 512), (512, 1), 0); del buf233  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf235, (64, 128), (128, 1), 0), _frozen_param1237, out=buf236)
            buf237 = reinterpret_tensor(buf236, (2, 32, 512), (16384, 512, 1), 0); del buf236  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf237, _frozen_param360, 32768, stream=raw_stream0)
            buf238 = reinterpret_tensor(buf231, (64, 128), (128, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61, layer_outputs_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf237, (64, 512), (512, 1), 0), _frozen_param1238, out=buf238)
            buf239 = reinterpret_tensor(buf238, (2, 32, 128), (4096, 128, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_83, add_111, mul_62, layer_outputs_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf239, _frozen_param362, buf235, _frozen_param363, _frozen_param364, 8192, stream=raw_stream0)
            buf240 = reinterpret_tensor(buf237, (64, 512), (512, 1), 0); del buf237  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf239, (64, 128), (128, 1), 0), _frozen_param1239, out=buf240)
            buf241 = reinterpret_tensor(buf240, (2, 32, 512), (16384, 512, 1), 0); del buf240  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf241, _frozen_param366, 32768, stream=raw_stream0)
            buf242 = reinterpret_tensor(buf235, (64, 128), (128, 1), 0); del buf235  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, hidden_states_63, layer_output_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf241, (64, 512), (512, 1), 0), _frozen_param1240, out=buf242)
            buf243 = reinterpret_tensor(buf242, (2, 32, 128), (4096, 128, 1), 0); del buf242  # reuse
            # Topologically Sorted Source Nodes: [layer_output_14, add_113, mul_63, layer_output_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf243, _frozen_param368, buf239, _frozen_param369, _frozen_param370, 8192, stream=raw_stream0)
            buf244 = reinterpret_tensor(buf241, (64, 512), (512, 1), 0); del buf241  # reuse
            # Topologically Sorted Source Nodes: [layer_output_14, add_113, mul_63, layer_output_15, layer_outputs_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf243, (64, 128), (128, 1), 0), _frozen_param1241, out=buf244)
            buf245 = reinterpret_tensor(buf244, (2, 32, 512), (16384, 512, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_85, add_115, mul_64, layer_outputs_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf245, _frozen_param372, buf215, _frozen_param373, _frozen_param374, 32768, stream=raw_stream0)
            buf246 = buf216; del buf216  # reuse
            # Topologically Sorted Source Nodes: [layer_input_32], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1501, reinterpret_tensor(buf245, (64, 512), (512, 1), 0), _frozen_param1502, alpha=1, beta=1, out=buf246)
            buf247 = buf243; del buf243  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34, mul_66, layer_input_35], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf246, _frozen_param381, _frozen_param382, buf247, 8192, stream=raw_stream0)
            buf248 = reinterpret_tensor(buf239, (64, 128), (128, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34, mul_66, layer_input_35, linear_123], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param384, reinterpret_tensor(buf247, (64, 128), (128, 1), 0), _frozen_param1244, alpha=1, beta=1, out=buf248)
            buf249 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34, mul_66, layer_input_35, linear_123, linear_124], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param386, reinterpret_tensor(buf247, (64, 128), (128, 1), 0), _frozen_param1245, alpha=1, beta=1, out=buf249)
            del buf247
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_123, view_24, query_layer_8, linear_124, view_25, key_layer_8, linear_125, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf251 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf248, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf249, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf246, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf250, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf250
            buf252 = buf251[0]
            assert_tensor_metadata(buf252, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf252, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf251
            buf256 = buf249; del buf249  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, layer_outputs_88], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf252, (64, 128), (128, 1), 0), _frozen_param1247, out=buf256)
            buf257 = reinterpret_tensor(buf256, (2, 32, 128), (4096, 128, 1), 0); del buf256  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_88, layer_input_32, mul_65, layer_input_33, add_119, mul_67, layer_outputs_89], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf257, _frozen_param390, buf246, _frozen_param377, _frozen_param378, _frozen_param391, _frozen_param392, 8192, stream=raw_stream0)
            buf258 = reinterpret_tensor(buf215, (64, 512), (512, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf257, (64, 128), (128, 1), 0), _frozen_param1248, out=buf258)
            buf259 = reinterpret_tensor(buf258, (2, 32, 512), (16384, 512, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, hidden_states_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf259, _frozen_param394, 32768, stream=raw_stream0)
            buf260 = reinterpret_tensor(buf252, (64, 128), (128, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, hidden_states_65, layer_outputs_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf259, (64, 512), (512, 1), 0), _frozen_param1249, out=buf260)
            buf261 = reinterpret_tensor(buf260, (2, 32, 128), (4096, 128, 1), 0); del buf260  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_90, add_121, mul_68, layer_outputs_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf261, _frozen_param396, buf257, _frozen_param397, _frozen_param398, 8192, stream=raw_stream0)
            buf262 = reinterpret_tensor(buf259, (64, 512), (512, 1), 0); del buf259  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf261, (64, 128), (128, 1), 0), _frozen_param1250, out=buf262)
            buf263 = reinterpret_tensor(buf262, (2, 32, 512), (16384, 512, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf263, _frozen_param400, 32768, stream=raw_stream0)
            buf264 = reinterpret_tensor(buf257, (64, 128), (128, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67, layer_outputs_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf263, (64, 512), (512, 1), 0), _frozen_param1251, out=buf264)
            buf265 = reinterpret_tensor(buf264, (2, 32, 128), (4096, 128, 1), 0); del buf264  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_92, add_123, mul_69, layer_outputs_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf265, _frozen_param402, buf261, _frozen_param403, _frozen_param404, 8192, stream=raw_stream0)
            buf266 = reinterpret_tensor(buf263, (64, 512), (512, 1), 0); del buf263  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf265, (64, 128), (128, 1), 0), _frozen_param1252, out=buf266)
            buf267 = reinterpret_tensor(buf266, (2, 32, 512), (16384, 512, 1), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf267, _frozen_param406, 32768, stream=raw_stream0)
            buf268 = reinterpret_tensor(buf261, (64, 128), (128, 1), 0); del buf261  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69, layer_outputs_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf267, (64, 512), (512, 1), 0), _frozen_param1253, out=buf268)
            buf269 = reinterpret_tensor(buf268, (2, 32, 128), (4096, 128, 1), 0); del buf268  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_94, add_125, mul_70, layer_outputs_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf269, _frozen_param408, buf265, _frozen_param409, _frozen_param410, 8192, stream=raw_stream0)
            buf270 = reinterpret_tensor(buf267, (64, 512), (512, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf269, (64, 128), (128, 1), 0), _frozen_param1254, out=buf270)
            buf271 = reinterpret_tensor(buf270, (2, 32, 512), (16384, 512, 1), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf271, _frozen_param412, 32768, stream=raw_stream0)
            buf272 = reinterpret_tensor(buf265, (64, 128), (128, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, hidden_states_71, layer_output_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf271, (64, 512), (512, 1), 0), _frozen_param1255, out=buf272)
            buf273 = reinterpret_tensor(buf272, (2, 32, 128), (4096, 128, 1), 0); del buf272  # reuse
            # Topologically Sorted Source Nodes: [layer_output_16, add_127, mul_71, layer_output_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf273, _frozen_param414, buf269, _frozen_param415, _frozen_param416, 8192, stream=raw_stream0)
            buf274 = reinterpret_tensor(buf271, (64, 512), (512, 1), 0); del buf271  # reuse
            # Topologically Sorted Source Nodes: [layer_output_16, add_127, mul_71, layer_output_17, layer_outputs_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf273, (64, 128), (128, 1), 0), _frozen_param1256, out=buf274)
            buf275 = reinterpret_tensor(buf274, (2, 32, 512), (16384, 512, 1), 0); del buf274  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_96, add_129, mul_72, layer_outputs_98], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf275, _frozen_param418, buf245, _frozen_param419, _frozen_param420, 32768, stream=raw_stream0)
            buf276 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [layer_input_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1503, reinterpret_tensor(buf275, (64, 512), (512, 1), 0), _frozen_param1504, alpha=1, beta=1, out=buf276)
            buf277 = buf273; del buf273  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38, mul_74, layer_input_39], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf276, _frozen_param427, _frozen_param428, buf277, 8192, stream=raw_stream0)
            buf278 = reinterpret_tensor(buf269, (64, 128), (128, 1), 0); del buf269  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38, mul_74, layer_input_39, linear_138], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param430, reinterpret_tensor(buf277, (64, 128), (128, 1), 0), _frozen_param1259, alpha=1, beta=1, out=buf278)
            buf279 = buf248; del buf248  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38, mul_74, layer_input_39, linear_138, linear_139], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param432, reinterpret_tensor(buf277, (64, 128), (128, 1), 0), _frozen_param1260, alpha=1, beta=1, out=buf279)
            del buf277
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_138, view_27, query_layer_9, linear_139, view_28, key_layer_9, linear_140, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf281 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf278, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf279, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf276, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf280, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf280
            buf282 = buf281[0]
            assert_tensor_metadata(buf282, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf282, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf281
            buf286 = buf279; del buf279  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, layer_outputs_99], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf282, (64, 128), (128, 1), 0), _frozen_param1262, out=buf286)
            buf287 = reinterpret_tensor(buf286, (2, 32, 128), (4096, 128, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_99, layer_input_36, mul_73, layer_input_37, add_133, mul_75, layer_outputs_100], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf287, _frozen_param436, buf276, _frozen_param423, _frozen_param424, _frozen_param437, _frozen_param438, 8192, stream=raw_stream0)
            buf288 = reinterpret_tensor(buf245, (64, 512), (512, 1), 0); del buf245  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf287, (64, 128), (128, 1), 0), _frozen_param1263, out=buf288)
            buf289 = reinterpret_tensor(buf288, (2, 32, 512), (16384, 512, 1), 0); del buf288  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, hidden_states_73], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf289, _frozen_param440, 32768, stream=raw_stream0)
            buf290 = reinterpret_tensor(buf282, (64, 128), (128, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, hidden_states_73, layer_outputs_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf289, (64, 512), (512, 1), 0), _frozen_param1264, out=buf290)
            buf291 = reinterpret_tensor(buf290, (2, 32, 128), (4096, 128, 1), 0); del buf290  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_101, add_135, mul_76, layer_outputs_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf291, _frozen_param442, buf287, _frozen_param443, _frozen_param444, 8192, stream=raw_stream0)
            buf292 = reinterpret_tensor(buf289, (64, 512), (512, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf291, (64, 128), (128, 1), 0), _frozen_param1265, out=buf292)
            buf293 = reinterpret_tensor(buf292, (2, 32, 512), (16384, 512, 1), 0); del buf292  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf293, _frozen_param446, 32768, stream=raw_stream0)
            buf294 = reinterpret_tensor(buf287, (64, 128), (128, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75, layer_outputs_103], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf293, (64, 512), (512, 1), 0), _frozen_param1266, out=buf294)
            buf295 = reinterpret_tensor(buf294, (2, 32, 128), (4096, 128, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_103, add_137, mul_77, layer_outputs_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf295, _frozen_param448, buf291, _frozen_param449, _frozen_param450, 8192, stream=raw_stream0)
            buf296 = reinterpret_tensor(buf293, (64, 512), (512, 1), 0); del buf293  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf295, (64, 128), (128, 1), 0), _frozen_param1267, out=buf296)
            buf297 = reinterpret_tensor(buf296, (2, 32, 512), (16384, 512, 1), 0); del buf296  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf297, _frozen_param452, 32768, stream=raw_stream0)
            buf298 = reinterpret_tensor(buf291, (64, 128), (128, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77, layer_outputs_105], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf297, (64, 512), (512, 1), 0), _frozen_param1268, out=buf298)
            buf299 = reinterpret_tensor(buf298, (2, 32, 128), (4096, 128, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_105, add_139, mul_78, layer_outputs_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf299, _frozen_param454, buf295, _frozen_param455, _frozen_param456, 8192, stream=raw_stream0)
            buf300 = reinterpret_tensor(buf297, (64, 512), (512, 1), 0); del buf297  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf299, (64, 128), (128, 1), 0), _frozen_param1269, out=buf300)
            buf301 = reinterpret_tensor(buf300, (2, 32, 512), (16384, 512, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, hidden_states_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf301, _frozen_param458, 32768, stream=raw_stream0)
            buf302 = reinterpret_tensor(buf295, (64, 128), (128, 1), 0); del buf295  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, hidden_states_79, layer_output_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf301, (64, 512), (512, 1), 0), _frozen_param1270, out=buf302)
            buf303 = reinterpret_tensor(buf302, (2, 32, 128), (4096, 128, 1), 0); del buf302  # reuse
            # Topologically Sorted Source Nodes: [layer_output_18, add_141, mul_79, layer_output_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf303, _frozen_param460, buf299, _frozen_param461, _frozen_param462, 8192, stream=raw_stream0)
            buf304 = reinterpret_tensor(buf301, (64, 512), (512, 1), 0); del buf301  # reuse
            # Topologically Sorted Source Nodes: [layer_output_18, add_141, mul_79, layer_output_19, layer_outputs_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf303, (64, 128), (128, 1), 0), _frozen_param1271, out=buf304)
            buf305 = reinterpret_tensor(buf304, (2, 32, 512), (16384, 512, 1), 0); del buf304  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_107, add_143, mul_80, layer_outputs_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf305, _frozen_param464, buf275, _frozen_param465, _frozen_param466, 32768, stream=raw_stream0)
            buf306 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [layer_input_40], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1505, reinterpret_tensor(buf305, (64, 512), (512, 1), 0), _frozen_param1506, alpha=1, beta=1, out=buf306)
            buf307 = buf303; del buf303  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42, mul_82, layer_input_43], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf306, _frozen_param473, _frozen_param474, buf307, 8192, stream=raw_stream0)
            buf308 = reinterpret_tensor(buf299, (64, 128), (128, 1), 0); del buf299  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42, mul_82, layer_input_43, linear_153], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param476, reinterpret_tensor(buf307, (64, 128), (128, 1), 0), _frozen_param1274, alpha=1, beta=1, out=buf308)
            buf309 = buf278; del buf278  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42, mul_82, layer_input_43, linear_153, linear_154], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param478, reinterpret_tensor(buf307, (64, 128), (128, 1), 0), _frozen_param1275, alpha=1, beta=1, out=buf309)
            del buf307
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_153, view_30, query_layer_10, linear_154, view_31, key_layer_10, linear_155, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf311 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf308, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf309, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf306, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf310, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf310
            buf312 = buf311[0]
            assert_tensor_metadata(buf312, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf312, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf311
            buf316 = buf309; del buf309  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, layer_outputs_110], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf312, (64, 128), (128, 1), 0), _frozen_param1277, out=buf316)
            buf317 = reinterpret_tensor(buf316, (2, 32, 128), (4096, 128, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_110, layer_input_40, mul_81, layer_input_41, add_147, mul_83, layer_outputs_111], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf317, _frozen_param482, buf306, _frozen_param469, _frozen_param470, _frozen_param483, _frozen_param484, 8192, stream=raw_stream0)
            buf318 = reinterpret_tensor(buf275, (64, 512), (512, 1), 0); del buf275  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf317, (64, 128), (128, 1), 0), _frozen_param1278, out=buf318)
            buf319 = reinterpret_tensor(buf318, (2, 32, 512), (16384, 512, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, hidden_states_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf319, _frozen_param486, 32768, stream=raw_stream0)
            buf320 = reinterpret_tensor(buf312, (64, 128), (128, 1), 0); del buf312  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, hidden_states_81, layer_outputs_112], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf319, (64, 512), (512, 1), 0), _frozen_param1279, out=buf320)
            buf321 = reinterpret_tensor(buf320, (2, 32, 128), (4096, 128, 1), 0); del buf320  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_112, add_149, mul_84, layer_outputs_113], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf321, _frozen_param488, buf317, _frozen_param489, _frozen_param490, 8192, stream=raw_stream0)
            buf322 = reinterpret_tensor(buf319, (64, 512), (512, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf321, (64, 128), (128, 1), 0), _frozen_param1280, out=buf322)
            buf323 = reinterpret_tensor(buf322, (2, 32, 512), (16384, 512, 1), 0); del buf322  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf323, _frozen_param492, 32768, stream=raw_stream0)
            buf324 = reinterpret_tensor(buf317, (64, 128), (128, 1), 0); del buf317  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83, layer_outputs_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf323, (64, 512), (512, 1), 0), _frozen_param1281, out=buf324)
            buf325 = reinterpret_tensor(buf324, (2, 32, 128), (4096, 128, 1), 0); del buf324  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_114, add_151, mul_85, layer_outputs_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf325, _frozen_param494, buf321, _frozen_param495, _frozen_param496, 8192, stream=raw_stream0)
            buf326 = reinterpret_tensor(buf323, (64, 512), (512, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf325, (64, 128), (128, 1), 0), _frozen_param1282, out=buf326)
            buf327 = reinterpret_tensor(buf326, (2, 32, 512), (16384, 512, 1), 0); del buf326  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf327, _frozen_param498, 32768, stream=raw_stream0)
            buf328 = reinterpret_tensor(buf321, (64, 128), (128, 1), 0); del buf321  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85, layer_outputs_116], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf327, (64, 512), (512, 1), 0), _frozen_param1283, out=buf328)
            buf329 = reinterpret_tensor(buf328, (2, 32, 128), (4096, 128, 1), 0); del buf328  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_116, add_153, mul_86, layer_outputs_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf329, _frozen_param500, buf325, _frozen_param501, _frozen_param502, 8192, stream=raw_stream0)
            buf330 = reinterpret_tensor(buf327, (64, 512), (512, 1), 0); del buf327  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf329, (64, 128), (128, 1), 0), _frozen_param1284, out=buf330)
            buf331 = reinterpret_tensor(buf330, (2, 32, 512), (16384, 512, 1), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf331, _frozen_param504, 32768, stream=raw_stream0)
            buf332 = reinterpret_tensor(buf325, (64, 128), (128, 1), 0); del buf325  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, hidden_states_87, layer_output_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf331, (64, 512), (512, 1), 0), _frozen_param1285, out=buf332)
            buf333 = reinterpret_tensor(buf332, (2, 32, 128), (4096, 128, 1), 0); del buf332  # reuse
            # Topologically Sorted Source Nodes: [layer_output_20, add_155, mul_87, layer_output_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf333, _frozen_param506, buf329, _frozen_param507, _frozen_param508, 8192, stream=raw_stream0)
            buf334 = reinterpret_tensor(buf331, (64, 512), (512, 1), 0); del buf331  # reuse
            # Topologically Sorted Source Nodes: [layer_output_20, add_155, mul_87, layer_output_21, layer_outputs_118], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf333, (64, 128), (128, 1), 0), _frozen_param1286, out=buf334)
            buf335 = reinterpret_tensor(buf334, (2, 32, 512), (16384, 512, 1), 0); del buf334  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_118, add_157, mul_88, layer_outputs_120], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf335, _frozen_param510, buf305, _frozen_param511, _frozen_param512, 32768, stream=raw_stream0)
            buf336 = buf306; del buf306  # reuse
            # Topologically Sorted Source Nodes: [layer_input_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1507, reinterpret_tensor(buf335, (64, 512), (512, 1), 0), _frozen_param1508, alpha=1, beta=1, out=buf336)
            buf337 = buf333; del buf333  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46, mul_90, layer_input_47], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf336, _frozen_param519, _frozen_param520, buf337, 8192, stream=raw_stream0)
            buf338 = reinterpret_tensor(buf329, (64, 128), (128, 1), 0); del buf329  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46, mul_90, layer_input_47, linear_168], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param522, reinterpret_tensor(buf337, (64, 128), (128, 1), 0), _frozen_param1289, alpha=1, beta=1, out=buf338)
            buf339 = buf308; del buf308  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46, mul_90, layer_input_47, linear_168, linear_169], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param524, reinterpret_tensor(buf337, (64, 128), (128, 1), 0), _frozen_param1290, alpha=1, beta=1, out=buf339)
            del buf337
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_168, view_33, query_layer_11, linear_169, view_34, key_layer_11, linear_170, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf341 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf338, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf339, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf336, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf340, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf340
            buf342 = buf341[0]
            assert_tensor_metadata(buf342, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf342, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf341
            buf346 = buf339; del buf339  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, layer_outputs_121], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf342, (64, 128), (128, 1), 0), _frozen_param1292, out=buf346)
            buf347 = reinterpret_tensor(buf346, (2, 32, 128), (4096, 128, 1), 0); del buf346  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_121, layer_input_44, mul_89, layer_input_45, add_161, mul_91, layer_outputs_122], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf347, _frozen_param528, buf336, _frozen_param515, _frozen_param516, _frozen_param529, _frozen_param530, 8192, stream=raw_stream0)
            buf348 = reinterpret_tensor(buf305, (64, 512), (512, 1), 0); del buf305  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf347, (64, 128), (128, 1), 0), _frozen_param1293, out=buf348)
            buf349 = reinterpret_tensor(buf348, (2, 32, 512), (16384, 512, 1), 0); del buf348  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, hidden_states_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf349, _frozen_param532, 32768, stream=raw_stream0)
            buf350 = reinterpret_tensor(buf342, (64, 128), (128, 1), 0); del buf342  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, hidden_states_89, layer_outputs_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf349, (64, 512), (512, 1), 0), _frozen_param1294, out=buf350)
            buf351 = reinterpret_tensor(buf350, (2, 32, 128), (4096, 128, 1), 0); del buf350  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_123, add_163, mul_92, layer_outputs_124], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf351, _frozen_param534, buf347, _frozen_param535, _frozen_param536, 8192, stream=raw_stream0)
            buf352 = reinterpret_tensor(buf349, (64, 512), (512, 1), 0); del buf349  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf351, (64, 128), (128, 1), 0), _frozen_param1295, out=buf352)
            buf353 = reinterpret_tensor(buf352, (2, 32, 512), (16384, 512, 1), 0); del buf352  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf353, _frozen_param538, 32768, stream=raw_stream0)
            buf354 = reinterpret_tensor(buf347, (64, 128), (128, 1), 0); del buf347  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91, layer_outputs_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf353, (64, 512), (512, 1), 0), _frozen_param1296, out=buf354)
            buf355 = reinterpret_tensor(buf354, (2, 32, 128), (4096, 128, 1), 0); del buf354  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_125, add_165, mul_93, layer_outputs_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf355, _frozen_param540, buf351, _frozen_param541, _frozen_param542, 8192, stream=raw_stream0)
            buf356 = reinterpret_tensor(buf353, (64, 512), (512, 1), 0); del buf353  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf355, (64, 128), (128, 1), 0), _frozen_param1297, out=buf356)
            buf357 = reinterpret_tensor(buf356, (2, 32, 512), (16384, 512, 1), 0); del buf356  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf357, _frozen_param544, 32768, stream=raw_stream0)
            buf358 = reinterpret_tensor(buf351, (64, 128), (128, 1), 0); del buf351  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93, layer_outputs_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf357, (64, 512), (512, 1), 0), _frozen_param1298, out=buf358)
            buf359 = reinterpret_tensor(buf358, (2, 32, 128), (4096, 128, 1), 0); del buf358  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_127, add_167, mul_94, layer_outputs_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf359, _frozen_param546, buf355, _frozen_param547, _frozen_param548, 8192, stream=raw_stream0)
            buf360 = reinterpret_tensor(buf357, (64, 512), (512, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf359, (64, 128), (128, 1), 0), _frozen_param1299, out=buf360)
            buf361 = reinterpret_tensor(buf360, (2, 32, 512), (16384, 512, 1), 0); del buf360  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf361, _frozen_param550, 32768, stream=raw_stream0)
            buf362 = reinterpret_tensor(buf355, (64, 128), (128, 1), 0); del buf355  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, hidden_states_95, layer_output_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf361, (64, 512), (512, 1), 0), _frozen_param1300, out=buf362)
            buf363 = reinterpret_tensor(buf362, (2, 32, 128), (4096, 128, 1), 0); del buf362  # reuse
            # Topologically Sorted Source Nodes: [layer_output_22, add_169, mul_95, layer_output_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf363, _frozen_param552, buf359, _frozen_param553, _frozen_param554, 8192, stream=raw_stream0)
            buf364 = reinterpret_tensor(buf361, (64, 512), (512, 1), 0); del buf361  # reuse
            # Topologically Sorted Source Nodes: [layer_output_22, add_169, mul_95, layer_output_23, layer_outputs_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf363, (64, 128), (128, 1), 0), _frozen_param1301, out=buf364)
            buf365 = reinterpret_tensor(buf364, (2, 32, 512), (16384, 512, 1), 0); del buf364  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_129, add_171, mul_96, layer_outputs_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf365, _frozen_param556, buf335, _frozen_param557, _frozen_param558, 32768, stream=raw_stream0)
            buf366 = buf336; del buf336  # reuse
            # Topologically Sorted Source Nodes: [layer_input_48], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1509, reinterpret_tensor(buf365, (64, 512), (512, 1), 0), _frozen_param1510, alpha=1, beta=1, out=buf366)
            buf367 = buf363; del buf363  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50, mul_98, layer_input_51], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf366, _frozen_param565, _frozen_param566, buf367, 8192, stream=raw_stream0)
            buf368 = reinterpret_tensor(buf359, (64, 128), (128, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50, mul_98, layer_input_51, linear_183], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param568, reinterpret_tensor(buf367, (64, 128), (128, 1), 0), _frozen_param1304, alpha=1, beta=1, out=buf368)
            buf369 = buf338; del buf338  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50, mul_98, layer_input_51, linear_183, linear_184], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param570, reinterpret_tensor(buf367, (64, 128), (128, 1), 0), _frozen_param1305, alpha=1, beta=1, out=buf369)
            del buf367
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_183, view_36, query_layer_12, linear_184, view_37, key_layer_12, linear_185, view_38, value_layer_12, attn_output_48], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf371 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf368, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf369, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf366, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf370, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf370
            buf372 = buf371[0]
            assert_tensor_metadata(buf372, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf372, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf371
            buf376 = buf369; del buf369  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_25, layer_outputs_132], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf372, (64, 128), (128, 1), 0), _frozen_param1307, out=buf376)
            buf377 = reinterpret_tensor(buf376, (2, 32, 128), (4096, 128, 1), 0); del buf376  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_132, layer_input_48, mul_97, layer_input_49, add_175, mul_99, layer_outputs_133], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf377, _frozen_param574, buf366, _frozen_param561, _frozen_param562, _frozen_param575, _frozen_param576, 8192, stream=raw_stream0)
            buf378 = reinterpret_tensor(buf335, (64, 512), (512, 1), 0); del buf335  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf377, (64, 128), (128, 1), 0), _frozen_param1308, out=buf378)
            buf379 = reinterpret_tensor(buf378, (2, 32, 512), (16384, 512, 1), 0); del buf378  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96, hidden_states_97], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf379, _frozen_param578, 32768, stream=raw_stream0)
            buf380 = reinterpret_tensor(buf372, (64, 128), (128, 1), 0); del buf372  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96, hidden_states_97, layer_outputs_134], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf379, (64, 512), (512, 1), 0), _frozen_param1309, out=buf380)
            buf381 = reinterpret_tensor(buf380, (2, 32, 128), (4096, 128, 1), 0); del buf380  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_134, add_177, mul_100, layer_outputs_135], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf381, _frozen_param580, buf377, _frozen_param581, _frozen_param582, 8192, stream=raw_stream0)
            buf382 = reinterpret_tensor(buf379, (64, 512), (512, 1), 0); del buf379  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf381, (64, 128), (128, 1), 0), _frozen_param1310, out=buf382)
            buf383 = reinterpret_tensor(buf382, (2, 32, 512), (16384, 512, 1), 0); del buf382  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98, hidden_states_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf383, _frozen_param584, 32768, stream=raw_stream0)
            buf384 = reinterpret_tensor(buf377, (64, 128), (128, 1), 0); del buf377  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98, hidden_states_99, layer_outputs_136], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf383, (64, 512), (512, 1), 0), _frozen_param1311, out=buf384)
            buf385 = reinterpret_tensor(buf384, (2, 32, 128), (4096, 128, 1), 0); del buf384  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_136, add_179, mul_101, layer_outputs_137], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf385, _frozen_param586, buf381, _frozen_param587, _frozen_param588, 8192, stream=raw_stream0)
            buf386 = reinterpret_tensor(buf383, (64, 512), (512, 1), 0); del buf383  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf385, (64, 128), (128, 1), 0), _frozen_param1312, out=buf386)
            buf387 = reinterpret_tensor(buf386, (2, 32, 512), (16384, 512, 1), 0); del buf386  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100, hidden_states_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf387, _frozen_param590, 32768, stream=raw_stream0)
            buf388 = reinterpret_tensor(buf381, (64, 128), (128, 1), 0); del buf381  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100, hidden_states_101, layer_outputs_138], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf387, (64, 512), (512, 1), 0), _frozen_param1313, out=buf388)
            buf389 = reinterpret_tensor(buf388, (2, 32, 128), (4096, 128, 1), 0); del buf388  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_138, add_181, mul_102, layer_outputs_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf389, _frozen_param592, buf385, _frozen_param593, _frozen_param594, 8192, stream=raw_stream0)
            buf390 = reinterpret_tensor(buf387, (64, 512), (512, 1), 0); del buf387  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (64, 128), (128, 1), 0), _frozen_param1314, out=buf390)
            buf391 = reinterpret_tensor(buf390, (2, 32, 512), (16384, 512, 1), 0); del buf390  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102, hidden_states_103], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf391, _frozen_param596, 32768, stream=raw_stream0)
            buf392 = reinterpret_tensor(buf385, (64, 128), (128, 1), 0); del buf385  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102, hidden_states_103, layer_output_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf391, (64, 512), (512, 1), 0), _frozen_param1315, out=buf392)
            buf393 = reinterpret_tensor(buf392, (2, 32, 128), (4096, 128, 1), 0); del buf392  # reuse
            # Topologically Sorted Source Nodes: [layer_output_24, add_183, mul_103, layer_output_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf393, _frozen_param598, buf389, _frozen_param599, _frozen_param600, 8192, stream=raw_stream0)
            buf394 = reinterpret_tensor(buf391, (64, 512), (512, 1), 0); del buf391  # reuse
            # Topologically Sorted Source Nodes: [layer_output_24, add_183, mul_103, layer_output_25, layer_outputs_140], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf393, (64, 128), (128, 1), 0), _frozen_param1316, out=buf394)
            buf395 = reinterpret_tensor(buf394, (2, 32, 512), (16384, 512, 1), 0); del buf394  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_140, add_185, mul_104, layer_outputs_142], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf395, _frozen_param602, buf365, _frozen_param603, _frozen_param604, 32768, stream=raw_stream0)
            buf396 = buf366; del buf366  # reuse
            # Topologically Sorted Source Nodes: [layer_input_52], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1511, reinterpret_tensor(buf395, (64, 512), (512, 1), 0), _frozen_param1512, alpha=1, beta=1, out=buf396)
            buf397 = buf393; del buf393  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54, mul_106, layer_input_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf396, _frozen_param611, _frozen_param612, buf397, 8192, stream=raw_stream0)
            buf398 = reinterpret_tensor(buf389, (64, 128), (128, 1), 0); del buf389  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54, mul_106, layer_input_55, linear_198], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param614, reinterpret_tensor(buf397, (64, 128), (128, 1), 0), _frozen_param1319, alpha=1, beta=1, out=buf398)
            buf399 = buf368; del buf368  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54, mul_106, layer_input_55, linear_198, linear_199], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param616, reinterpret_tensor(buf397, (64, 128), (128, 1), 0), _frozen_param1320, alpha=1, beta=1, out=buf399)
            del buf397
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_198, view_39, query_layer_13, linear_199, view_40, key_layer_13, linear_200, view_41, value_layer_13, attn_output_52], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf401 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf398, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf399, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf396, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf400, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf400
            buf402 = buf401[0]
            assert_tensor_metadata(buf402, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf402, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf401
            buf406 = buf399; del buf399  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_27, layer_outputs_143], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf402, (64, 128), (128, 1), 0), _frozen_param1322, out=buf406)
            buf407 = reinterpret_tensor(buf406, (2, 32, 128), (4096, 128, 1), 0); del buf406  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_143, layer_input_52, mul_105, layer_input_53, add_189, mul_107, layer_outputs_144], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf407, _frozen_param620, buf396, _frozen_param607, _frozen_param608, _frozen_param621, _frozen_param622, 8192, stream=raw_stream0)
            buf408 = reinterpret_tensor(buf365, (64, 512), (512, 1), 0); del buf365  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf407, (64, 128), (128, 1), 0), _frozen_param1323, out=buf408)
            buf409 = reinterpret_tensor(buf408, (2, 32, 512), (16384, 512, 1), 0); del buf408  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104, hidden_states_105], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf409, _frozen_param624, 32768, stream=raw_stream0)
            buf410 = reinterpret_tensor(buf402, (64, 128), (128, 1), 0); del buf402  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104, hidden_states_105, layer_outputs_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf409, (64, 512), (512, 1), 0), _frozen_param1324, out=buf410)
            buf411 = reinterpret_tensor(buf410, (2, 32, 128), (4096, 128, 1), 0); del buf410  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_145, add_191, mul_108, layer_outputs_146], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf411, _frozen_param626, buf407, _frozen_param627, _frozen_param628, 8192, stream=raw_stream0)
            buf412 = reinterpret_tensor(buf409, (64, 512), (512, 1), 0); del buf409  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf411, (64, 128), (128, 1), 0), _frozen_param1325, out=buf412)
            buf413 = reinterpret_tensor(buf412, (2, 32, 512), (16384, 512, 1), 0); del buf412  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106, hidden_states_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf413, _frozen_param630, 32768, stream=raw_stream0)
            buf414 = reinterpret_tensor(buf407, (64, 128), (128, 1), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106, hidden_states_107, layer_outputs_147], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf413, (64, 512), (512, 1), 0), _frozen_param1326, out=buf414)
            buf415 = reinterpret_tensor(buf414, (2, 32, 128), (4096, 128, 1), 0); del buf414  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_147, add_193, mul_109, layer_outputs_148], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf415, _frozen_param632, buf411, _frozen_param633, _frozen_param634, 8192, stream=raw_stream0)
            buf416 = reinterpret_tensor(buf413, (64, 512), (512, 1), 0); del buf413  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf415, (64, 128), (128, 1), 0), _frozen_param1327, out=buf416)
            buf417 = reinterpret_tensor(buf416, (2, 32, 512), (16384, 512, 1), 0); del buf416  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108, hidden_states_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf417, _frozen_param636, 32768, stream=raw_stream0)
            buf418 = reinterpret_tensor(buf411, (64, 128), (128, 1), 0); del buf411  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108, hidden_states_109, layer_outputs_149], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf417, (64, 512), (512, 1), 0), _frozen_param1328, out=buf418)
            buf419 = reinterpret_tensor(buf418, (2, 32, 128), (4096, 128, 1), 0); del buf418  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_149, add_195, mul_110, layer_outputs_150], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf419, _frozen_param638, buf415, _frozen_param639, _frozen_param640, 8192, stream=raw_stream0)
            buf420 = reinterpret_tensor(buf417, (64, 512), (512, 1), 0); del buf417  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf419, (64, 128), (128, 1), 0), _frozen_param1329, out=buf420)
            buf421 = reinterpret_tensor(buf420, (2, 32, 512), (16384, 512, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110, hidden_states_111], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf421, _frozen_param642, 32768, stream=raw_stream0)
            buf422 = reinterpret_tensor(buf415, (64, 128), (128, 1), 0); del buf415  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110, hidden_states_111, layer_output_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf421, (64, 512), (512, 1), 0), _frozen_param1330, out=buf422)
            buf423 = reinterpret_tensor(buf422, (2, 32, 128), (4096, 128, 1), 0); del buf422  # reuse
            # Topologically Sorted Source Nodes: [layer_output_26, add_197, mul_111, layer_output_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf423, _frozen_param644, buf419, _frozen_param645, _frozen_param646, 8192, stream=raw_stream0)
            buf424 = reinterpret_tensor(buf421, (64, 512), (512, 1), 0); del buf421  # reuse
            # Topologically Sorted Source Nodes: [layer_output_26, add_197, mul_111, layer_output_27, layer_outputs_151], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf423, (64, 128), (128, 1), 0), _frozen_param1331, out=buf424)
            buf425 = reinterpret_tensor(buf424, (2, 32, 512), (16384, 512, 1), 0); del buf424  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_151, add_199, mul_112, layer_outputs_153], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf425, _frozen_param648, buf395, _frozen_param649, _frozen_param650, 32768, stream=raw_stream0)
            buf426 = buf396; del buf396  # reuse
            # Topologically Sorted Source Nodes: [layer_input_56], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1513, reinterpret_tensor(buf425, (64, 512), (512, 1), 0), _frozen_param1514, alpha=1, beta=1, out=buf426)
            buf427 = buf423; del buf423  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58, mul_114, layer_input_59], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf426, _frozen_param657, _frozen_param658, buf427, 8192, stream=raw_stream0)
            buf428 = reinterpret_tensor(buf419, (64, 128), (128, 1), 0); del buf419  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58, mul_114, layer_input_59, linear_213], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param660, reinterpret_tensor(buf427, (64, 128), (128, 1), 0), _frozen_param1334, alpha=1, beta=1, out=buf428)
            buf429 = buf398; del buf398  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58, mul_114, layer_input_59, linear_213, linear_214], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param662, reinterpret_tensor(buf427, (64, 128), (128, 1), 0), _frozen_param1335, alpha=1, beta=1, out=buf429)
            del buf427
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_213, view_42, query_layer_14, linear_214, view_43, key_layer_14, linear_215, view_44, value_layer_14, attn_output_56], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf431 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf428, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf429, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf426, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf430, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf430
            buf432 = buf431[0]
            assert_tensor_metadata(buf432, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf432, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf431
            buf436 = buf429; del buf429  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_29, layer_outputs_154], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf432, (64, 128), (128, 1), 0), _frozen_param1337, out=buf436)
            buf437 = reinterpret_tensor(buf436, (2, 32, 128), (4096, 128, 1), 0); del buf436  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_154, layer_input_56, mul_113, layer_input_57, add_203, mul_115, layer_outputs_155], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf437, _frozen_param666, buf426, _frozen_param653, _frozen_param654, _frozen_param667, _frozen_param668, 8192, stream=raw_stream0)
            buf438 = reinterpret_tensor(buf395, (64, 512), (512, 1), 0); del buf395  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf437, (64, 128), (128, 1), 0), _frozen_param1338, out=buf438)
            buf439 = reinterpret_tensor(buf438, (2, 32, 512), (16384, 512, 1), 0); del buf438  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112, hidden_states_113], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf439, _frozen_param670, 32768, stream=raw_stream0)
            buf440 = reinterpret_tensor(buf432, (64, 128), (128, 1), 0); del buf432  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112, hidden_states_113, layer_outputs_156], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf439, (64, 512), (512, 1), 0), _frozen_param1339, out=buf440)
            buf441 = reinterpret_tensor(buf440, (2, 32, 128), (4096, 128, 1), 0); del buf440  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_156, add_205, mul_116, layer_outputs_157], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf441, _frozen_param672, buf437, _frozen_param673, _frozen_param674, 8192, stream=raw_stream0)
            buf442 = reinterpret_tensor(buf439, (64, 512), (512, 1), 0); del buf439  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf441, (64, 128), (128, 1), 0), _frozen_param1340, out=buf442)
            buf443 = reinterpret_tensor(buf442, (2, 32, 512), (16384, 512, 1), 0); del buf442  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114, hidden_states_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf443, _frozen_param676, 32768, stream=raw_stream0)
            buf444 = reinterpret_tensor(buf437, (64, 128), (128, 1), 0); del buf437  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114, hidden_states_115, layer_outputs_158], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf443, (64, 512), (512, 1), 0), _frozen_param1341, out=buf444)
            buf445 = reinterpret_tensor(buf444, (2, 32, 128), (4096, 128, 1), 0); del buf444  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_158, add_207, mul_117, layer_outputs_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf445, _frozen_param678, buf441, _frozen_param679, _frozen_param680, 8192, stream=raw_stream0)
            buf446 = reinterpret_tensor(buf443, (64, 512), (512, 1), 0); del buf443  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf445, (64, 128), (128, 1), 0), _frozen_param1342, out=buf446)
            buf447 = reinterpret_tensor(buf446, (2, 32, 512), (16384, 512, 1), 0); del buf446  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116, hidden_states_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf447, _frozen_param682, 32768, stream=raw_stream0)
            buf448 = reinterpret_tensor(buf441, (64, 128), (128, 1), 0); del buf441  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116, hidden_states_117, layer_outputs_160], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf447, (64, 512), (512, 1), 0), _frozen_param1343, out=buf448)
            buf449 = reinterpret_tensor(buf448, (2, 32, 128), (4096, 128, 1), 0); del buf448  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_160, add_209, mul_118, layer_outputs_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf449, _frozen_param684, buf445, _frozen_param685, _frozen_param686, 8192, stream=raw_stream0)
            buf450 = reinterpret_tensor(buf447, (64, 512), (512, 1), 0); del buf447  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf449, (64, 128), (128, 1), 0), _frozen_param1344, out=buf450)
            buf451 = reinterpret_tensor(buf450, (2, 32, 512), (16384, 512, 1), 0); del buf450  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118, hidden_states_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf451, _frozen_param688, 32768, stream=raw_stream0)
            buf452 = reinterpret_tensor(buf445, (64, 128), (128, 1), 0); del buf445  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118, hidden_states_119, layer_output_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf451, (64, 512), (512, 1), 0), _frozen_param1345, out=buf452)
            buf453 = reinterpret_tensor(buf452, (2, 32, 128), (4096, 128, 1), 0); del buf452  # reuse
            # Topologically Sorted Source Nodes: [layer_output_28, add_211, mul_119, layer_output_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf453, _frozen_param690, buf449, _frozen_param691, _frozen_param692, 8192, stream=raw_stream0)
            buf454 = reinterpret_tensor(buf451, (64, 512), (512, 1), 0); del buf451  # reuse
            # Topologically Sorted Source Nodes: [layer_output_28, add_211, mul_119, layer_output_29, layer_outputs_162], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf453, (64, 128), (128, 1), 0), _frozen_param1346, out=buf454)
            buf455 = reinterpret_tensor(buf454, (2, 32, 512), (16384, 512, 1), 0); del buf454  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_162, add_213, mul_120, layer_outputs_164], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf455, _frozen_param694, buf425, _frozen_param695, _frozen_param696, 32768, stream=raw_stream0)
            buf456 = buf426; del buf426  # reuse
            # Topologically Sorted Source Nodes: [layer_input_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1515, reinterpret_tensor(buf455, (64, 512), (512, 1), 0), _frozen_param1516, alpha=1, beta=1, out=buf456)
            buf457 = buf453; del buf453  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62, mul_122, layer_input_63], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf456, _frozen_param703, _frozen_param704, buf457, 8192, stream=raw_stream0)
            buf458 = reinterpret_tensor(buf449, (64, 128), (128, 1), 0); del buf449  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62, mul_122, layer_input_63, linear_228], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param706, reinterpret_tensor(buf457, (64, 128), (128, 1), 0), _frozen_param1349, alpha=1, beta=1, out=buf458)
            buf459 = buf428; del buf428  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62, mul_122, layer_input_63, linear_228, linear_229], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param708, reinterpret_tensor(buf457, (64, 128), (128, 1), 0), _frozen_param1350, alpha=1, beta=1, out=buf459)
            del buf457
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_228, view_45, query_layer_15, linear_229, view_46, key_layer_15, linear_230, view_47, value_layer_15, attn_output_60], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf461 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf458, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf459, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf456, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf460, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf460
            buf462 = buf461[0]
            assert_tensor_metadata(buf462, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf462, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf461
            buf466 = buf459; del buf459  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_31, layer_outputs_165], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf462, (64, 128), (128, 1), 0), _frozen_param1352, out=buf466)
            buf467 = reinterpret_tensor(buf466, (2, 32, 128), (4096, 128, 1), 0); del buf466  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_165, layer_input_60, mul_121, layer_input_61, add_217, mul_123, layer_outputs_166], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf467, _frozen_param712, buf456, _frozen_param699, _frozen_param700, _frozen_param713, _frozen_param714, 8192, stream=raw_stream0)
            buf468 = reinterpret_tensor(buf425, (64, 512), (512, 1), 0); del buf425  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf467, (64, 128), (128, 1), 0), _frozen_param1353, out=buf468)
            buf469 = reinterpret_tensor(buf468, (2, 32, 512), (16384, 512, 1), 0); del buf468  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120, hidden_states_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf469, _frozen_param716, 32768, stream=raw_stream0)
            buf470 = reinterpret_tensor(buf462, (64, 128), (128, 1), 0); del buf462  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120, hidden_states_121, layer_outputs_167], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf469, (64, 512), (512, 1), 0), _frozen_param1354, out=buf470)
            buf471 = reinterpret_tensor(buf470, (2, 32, 128), (4096, 128, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_167, add_219, mul_124, layer_outputs_168], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf471, _frozen_param718, buf467, _frozen_param719, _frozen_param720, 8192, stream=raw_stream0)
            buf472 = reinterpret_tensor(buf469, (64, 512), (512, 1), 0); del buf469  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf471, (64, 128), (128, 1), 0), _frozen_param1355, out=buf472)
            buf473 = reinterpret_tensor(buf472, (2, 32, 512), (16384, 512, 1), 0); del buf472  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122, hidden_states_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf473, _frozen_param722, 32768, stream=raw_stream0)
            buf474 = reinterpret_tensor(buf467, (64, 128), (128, 1), 0); del buf467  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122, hidden_states_123, layer_outputs_169], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf473, (64, 512), (512, 1), 0), _frozen_param1356, out=buf474)
            buf475 = reinterpret_tensor(buf474, (2, 32, 128), (4096, 128, 1), 0); del buf474  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_169, add_221, mul_125, layer_outputs_170], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf475, _frozen_param724, buf471, _frozen_param725, _frozen_param726, 8192, stream=raw_stream0)
            buf476 = reinterpret_tensor(buf473, (64, 512), (512, 1), 0); del buf473  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf475, (64, 128), (128, 1), 0), _frozen_param1357, out=buf476)
            buf477 = reinterpret_tensor(buf476, (2, 32, 512), (16384, 512, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124, hidden_states_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf477, _frozen_param728, 32768, stream=raw_stream0)
            buf478 = reinterpret_tensor(buf471, (64, 128), (128, 1), 0); del buf471  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124, hidden_states_125, layer_outputs_171], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf477, (64, 512), (512, 1), 0), _frozen_param1358, out=buf478)
            buf479 = reinterpret_tensor(buf478, (2, 32, 128), (4096, 128, 1), 0); del buf478  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_171, add_223, mul_126, layer_outputs_172], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf479, _frozen_param730, buf475, _frozen_param731, _frozen_param732, 8192, stream=raw_stream0)
            buf480 = reinterpret_tensor(buf477, (64, 512), (512, 1), 0); del buf477  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf479, (64, 128), (128, 1), 0), _frozen_param1359, out=buf480)
            buf481 = reinterpret_tensor(buf480, (2, 32, 512), (16384, 512, 1), 0); del buf480  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126, hidden_states_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf481, _frozen_param734, 32768, stream=raw_stream0)
            buf482 = reinterpret_tensor(buf475, (64, 128), (128, 1), 0); del buf475  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126, hidden_states_127, layer_output_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf481, (64, 512), (512, 1), 0), _frozen_param1360, out=buf482)
            buf483 = reinterpret_tensor(buf482, (2, 32, 128), (4096, 128, 1), 0); del buf482  # reuse
            # Topologically Sorted Source Nodes: [layer_output_30, add_225, mul_127, layer_output_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf483, _frozen_param736, buf479, _frozen_param737, _frozen_param738, 8192, stream=raw_stream0)
            buf484 = reinterpret_tensor(buf481, (64, 512), (512, 1), 0); del buf481  # reuse
            # Topologically Sorted Source Nodes: [layer_output_30, add_225, mul_127, layer_output_31, layer_outputs_173], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf483, (64, 128), (128, 1), 0), _frozen_param1361, out=buf484)
            buf485 = reinterpret_tensor(buf484, (2, 32, 512), (16384, 512, 1), 0); del buf484  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_173, add_227, mul_128, layer_outputs_175], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf485, _frozen_param740, buf455, _frozen_param741, _frozen_param742, 32768, stream=raw_stream0)
            buf486 = buf456; del buf456  # reuse
            # Topologically Sorted Source Nodes: [layer_input_64], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1517, reinterpret_tensor(buf485, (64, 512), (512, 1), 0), _frozen_param1518, alpha=1, beta=1, out=buf486)
            buf487 = buf483; del buf483  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66, mul_130, layer_input_67], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf486, _frozen_param749, _frozen_param750, buf487, 8192, stream=raw_stream0)
            buf488 = reinterpret_tensor(buf479, (64, 128), (128, 1), 0); del buf479  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66, mul_130, layer_input_67, linear_243], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param752, reinterpret_tensor(buf487, (64, 128), (128, 1), 0), _frozen_param1364, alpha=1, beta=1, out=buf488)
            buf489 = buf458; del buf458  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66, mul_130, layer_input_67, linear_243, linear_244], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param754, reinterpret_tensor(buf487, (64, 128), (128, 1), 0), _frozen_param1365, alpha=1, beta=1, out=buf489)
            del buf487
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_243, view_48, query_layer_16, linear_244, view_49, key_layer_16, linear_245, view_50, value_layer_16, attn_output_64], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf491 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf488, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf489, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf486, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf490, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf490
            buf492 = buf491[0]
            assert_tensor_metadata(buf492, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf492, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf491
            buf496 = buf489; del buf489  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_33, layer_outputs_176], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf492, (64, 128), (128, 1), 0), _frozen_param1367, out=buf496)
            buf497 = reinterpret_tensor(buf496, (2, 32, 128), (4096, 128, 1), 0); del buf496  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_176, layer_input_64, mul_129, layer_input_65, add_231, mul_131, layer_outputs_177], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf497, _frozen_param758, buf486, _frozen_param745, _frozen_param746, _frozen_param759, _frozen_param760, 8192, stream=raw_stream0)
            buf498 = reinterpret_tensor(buf455, (64, 512), (512, 1), 0); del buf455  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf497, (64, 128), (128, 1), 0), _frozen_param1368, out=buf498)
            buf499 = reinterpret_tensor(buf498, (2, 32, 512), (16384, 512, 1), 0); del buf498  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128, hidden_states_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf499, _frozen_param762, 32768, stream=raw_stream0)
            buf500 = reinterpret_tensor(buf492, (64, 128), (128, 1), 0); del buf492  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128, hidden_states_129, layer_outputs_178], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf499, (64, 512), (512, 1), 0), _frozen_param1369, out=buf500)
            buf501 = reinterpret_tensor(buf500, (2, 32, 128), (4096, 128, 1), 0); del buf500  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_178, add_233, mul_132, layer_outputs_179], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf501, _frozen_param764, buf497, _frozen_param765, _frozen_param766, 8192, stream=raw_stream0)
            buf502 = reinterpret_tensor(buf499, (64, 512), (512, 1), 0); del buf499  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf501, (64, 128), (128, 1), 0), _frozen_param1370, out=buf502)
            buf503 = reinterpret_tensor(buf502, (2, 32, 512), (16384, 512, 1), 0); del buf502  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130, hidden_states_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf503, _frozen_param768, 32768, stream=raw_stream0)
            buf504 = reinterpret_tensor(buf497, (64, 128), (128, 1), 0); del buf497  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130, hidden_states_131, layer_outputs_180], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf503, (64, 512), (512, 1), 0), _frozen_param1371, out=buf504)
            buf505 = reinterpret_tensor(buf504, (2, 32, 128), (4096, 128, 1), 0); del buf504  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_180, add_235, mul_133, layer_outputs_181], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf505, _frozen_param770, buf501, _frozen_param771, _frozen_param772, 8192, stream=raw_stream0)
            buf506 = reinterpret_tensor(buf503, (64, 512), (512, 1), 0); del buf503  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf505, (64, 128), (128, 1), 0), _frozen_param1372, out=buf506)
            buf507 = reinterpret_tensor(buf506, (2, 32, 512), (16384, 512, 1), 0); del buf506  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132, hidden_states_133], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf507, _frozen_param774, 32768, stream=raw_stream0)
            buf508 = reinterpret_tensor(buf501, (64, 128), (128, 1), 0); del buf501  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132, hidden_states_133, layer_outputs_182], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf507, (64, 512), (512, 1), 0), _frozen_param1373, out=buf508)
            buf509 = reinterpret_tensor(buf508, (2, 32, 128), (4096, 128, 1), 0); del buf508  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_182, add_237, mul_134, layer_outputs_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf509, _frozen_param776, buf505, _frozen_param777, _frozen_param778, 8192, stream=raw_stream0)
            buf510 = reinterpret_tensor(buf507, (64, 512), (512, 1), 0); del buf507  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf509, (64, 128), (128, 1), 0), _frozen_param1374, out=buf510)
            buf511 = reinterpret_tensor(buf510, (2, 32, 512), (16384, 512, 1), 0); del buf510  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134, hidden_states_135], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf511, _frozen_param780, 32768, stream=raw_stream0)
            buf512 = reinterpret_tensor(buf505, (64, 128), (128, 1), 0); del buf505  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134, hidden_states_135, layer_output_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf511, (64, 512), (512, 1), 0), _frozen_param1375, out=buf512)
            buf513 = reinterpret_tensor(buf512, (2, 32, 128), (4096, 128, 1), 0); del buf512  # reuse
            # Topologically Sorted Source Nodes: [layer_output_32, add_239, mul_135, layer_output_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf513, _frozen_param782, buf509, _frozen_param783, _frozen_param784, 8192, stream=raw_stream0)
            buf514 = reinterpret_tensor(buf511, (64, 512), (512, 1), 0); del buf511  # reuse
            # Topologically Sorted Source Nodes: [layer_output_32, add_239, mul_135, layer_output_33, layer_outputs_184], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf513, (64, 128), (128, 1), 0), _frozen_param1376, out=buf514)
            buf515 = reinterpret_tensor(buf514, (2, 32, 512), (16384, 512, 1), 0); del buf514  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_184, add_241, mul_136, layer_outputs_186], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf515, _frozen_param786, buf485, _frozen_param787, _frozen_param788, 32768, stream=raw_stream0)
            buf516 = buf486; del buf486  # reuse
            # Topologically Sorted Source Nodes: [layer_input_68], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1519, reinterpret_tensor(buf515, (64, 512), (512, 1), 0), _frozen_param1520, alpha=1, beta=1, out=buf516)
            buf517 = buf513; del buf513  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70, mul_138, layer_input_71], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf516, _frozen_param795, _frozen_param796, buf517, 8192, stream=raw_stream0)
            buf518 = reinterpret_tensor(buf509, (64, 128), (128, 1), 0); del buf509  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70, mul_138, layer_input_71, linear_258], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param798, reinterpret_tensor(buf517, (64, 128), (128, 1), 0), _frozen_param1379, alpha=1, beta=1, out=buf518)
            buf519 = buf488; del buf488  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70, mul_138, layer_input_71, linear_258, linear_259], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param800, reinterpret_tensor(buf517, (64, 128), (128, 1), 0), _frozen_param1380, alpha=1, beta=1, out=buf519)
            del buf517
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_258, view_51, query_layer_17, linear_259, view_52, key_layer_17, linear_260, view_53, value_layer_17, attn_output_68], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf521 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf518, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf519, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf516, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf520, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf520
            buf522 = buf521[0]
            assert_tensor_metadata(buf522, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf522, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf521
            buf526 = buf519; del buf519  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_35, layer_outputs_187], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf522, (64, 128), (128, 1), 0), _frozen_param1382, out=buf526)
            buf527 = reinterpret_tensor(buf526, (2, 32, 128), (4096, 128, 1), 0); del buf526  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_187, layer_input_68, mul_137, layer_input_69, add_245, mul_139, layer_outputs_188], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf527, _frozen_param804, buf516, _frozen_param791, _frozen_param792, _frozen_param805, _frozen_param806, 8192, stream=raw_stream0)
            buf528 = reinterpret_tensor(buf485, (64, 512), (512, 1), 0); del buf485  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf527, (64, 128), (128, 1), 0), _frozen_param1383, out=buf528)
            buf529 = reinterpret_tensor(buf528, (2, 32, 512), (16384, 512, 1), 0); del buf528  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136, hidden_states_137], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf529, _frozen_param808, 32768, stream=raw_stream0)
            buf530 = reinterpret_tensor(buf522, (64, 128), (128, 1), 0); del buf522  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136, hidden_states_137, layer_outputs_189], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf529, (64, 512), (512, 1), 0), _frozen_param1384, out=buf530)
            buf531 = reinterpret_tensor(buf530, (2, 32, 128), (4096, 128, 1), 0); del buf530  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_189, add_247, mul_140, layer_outputs_190], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf531, _frozen_param810, buf527, _frozen_param811, _frozen_param812, 8192, stream=raw_stream0)
            buf532 = reinterpret_tensor(buf529, (64, 512), (512, 1), 0); del buf529  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf531, (64, 128), (128, 1), 0), _frozen_param1385, out=buf532)
            buf533 = reinterpret_tensor(buf532, (2, 32, 512), (16384, 512, 1), 0); del buf532  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138, hidden_states_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf533, _frozen_param814, 32768, stream=raw_stream0)
            buf534 = reinterpret_tensor(buf527, (64, 128), (128, 1), 0); del buf527  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138, hidden_states_139, layer_outputs_191], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf533, (64, 512), (512, 1), 0), _frozen_param1386, out=buf534)
            buf535 = reinterpret_tensor(buf534, (2, 32, 128), (4096, 128, 1), 0); del buf534  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_191, add_249, mul_141, layer_outputs_192], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf535, _frozen_param816, buf531, _frozen_param817, _frozen_param818, 8192, stream=raw_stream0)
            buf536 = reinterpret_tensor(buf533, (64, 512), (512, 1), 0); del buf533  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf535, (64, 128), (128, 1), 0), _frozen_param1387, out=buf536)
            buf537 = reinterpret_tensor(buf536, (2, 32, 512), (16384, 512, 1), 0); del buf536  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140, hidden_states_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf537, _frozen_param820, 32768, stream=raw_stream0)
            buf538 = reinterpret_tensor(buf531, (64, 128), (128, 1), 0); del buf531  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140, hidden_states_141, layer_outputs_193], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf537, (64, 512), (512, 1), 0), _frozen_param1388, out=buf538)
            buf539 = reinterpret_tensor(buf538, (2, 32, 128), (4096, 128, 1), 0); del buf538  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_193, add_251, mul_142, layer_outputs_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf539, _frozen_param822, buf535, _frozen_param823, _frozen_param824, 8192, stream=raw_stream0)
            buf540 = reinterpret_tensor(buf537, (64, 512), (512, 1), 0); del buf537  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf539, (64, 128), (128, 1), 0), _frozen_param1389, out=buf540)
            buf541 = reinterpret_tensor(buf540, (2, 32, 512), (16384, 512, 1), 0); del buf540  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142, hidden_states_143], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf541, _frozen_param826, 32768, stream=raw_stream0)
            buf542 = reinterpret_tensor(buf535, (64, 128), (128, 1), 0); del buf535  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142, hidden_states_143, layer_output_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf541, (64, 512), (512, 1), 0), _frozen_param1390, out=buf542)
            buf543 = reinterpret_tensor(buf542, (2, 32, 128), (4096, 128, 1), 0); del buf542  # reuse
            # Topologically Sorted Source Nodes: [layer_output_34, add_253, mul_143, layer_output_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf543, _frozen_param828, buf539, _frozen_param829, _frozen_param830, 8192, stream=raw_stream0)
            buf544 = reinterpret_tensor(buf541, (64, 512), (512, 1), 0); del buf541  # reuse
            # Topologically Sorted Source Nodes: [layer_output_34, add_253, mul_143, layer_output_35, layer_outputs_195], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf543, (64, 128), (128, 1), 0), _frozen_param1391, out=buf544)
            buf545 = reinterpret_tensor(buf544, (2, 32, 512), (16384, 512, 1), 0); del buf544  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_195, add_255, mul_144, layer_outputs_197], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf545, _frozen_param832, buf515, _frozen_param833, _frozen_param834, 32768, stream=raw_stream0)
            buf546 = buf516; del buf516  # reuse
            # Topologically Sorted Source Nodes: [layer_input_72], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1521, reinterpret_tensor(buf545, (64, 512), (512, 1), 0), _frozen_param1522, alpha=1, beta=1, out=buf546)
            buf547 = buf543; del buf543  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74, mul_146, layer_input_75], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf546, _frozen_param841, _frozen_param842, buf547, 8192, stream=raw_stream0)
            buf548 = reinterpret_tensor(buf539, (64, 128), (128, 1), 0); del buf539  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74, mul_146, layer_input_75, linear_273], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param844, reinterpret_tensor(buf547, (64, 128), (128, 1), 0), _frozen_param1394, alpha=1, beta=1, out=buf548)
            buf549 = buf518; del buf518  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74, mul_146, layer_input_75, linear_273, linear_274], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param846, reinterpret_tensor(buf547, (64, 128), (128, 1), 0), _frozen_param1395, alpha=1, beta=1, out=buf549)
            del buf547
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_273, view_54, query_layer_18, linear_274, view_55, key_layer_18, linear_275, view_56, value_layer_18, attn_output_72], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf551 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf548, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf549, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf546, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf550, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf550
            buf552 = buf551[0]
            assert_tensor_metadata(buf552, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf552, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf551
            buf556 = buf549; del buf549  # reuse
            # Topologically Sorted Source Nodes: [transpose_75, reshape_37, layer_outputs_198], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf552, (64, 128), (128, 1), 0), _frozen_param1397, out=buf556)
            buf557 = reinterpret_tensor(buf556, (2, 32, 128), (4096, 128, 1), 0); del buf556  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_198, layer_input_72, mul_145, layer_input_73, add_259, mul_147, layer_outputs_199], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf557, _frozen_param850, buf546, _frozen_param837, _frozen_param838, _frozen_param851, _frozen_param852, 8192, stream=raw_stream0)
            buf558 = reinterpret_tensor(buf515, (64, 512), (512, 1), 0); del buf515  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf557, (64, 128), (128, 1), 0), _frozen_param1398, out=buf558)
            buf559 = reinterpret_tensor(buf558, (2, 32, 512), (16384, 512, 1), 0); del buf558  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144, hidden_states_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf559, _frozen_param854, 32768, stream=raw_stream0)
            buf560 = reinterpret_tensor(buf552, (64, 128), (128, 1), 0); del buf552  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144, hidden_states_145, layer_outputs_200], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf559, (64, 512), (512, 1), 0), _frozen_param1399, out=buf560)
            buf561 = reinterpret_tensor(buf560, (2, 32, 128), (4096, 128, 1), 0); del buf560  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_200, add_261, mul_148, layer_outputs_201], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf561, _frozen_param856, buf557, _frozen_param857, _frozen_param858, 8192, stream=raw_stream0)
            buf562 = reinterpret_tensor(buf559, (64, 512), (512, 1), 0); del buf559  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf561, (64, 128), (128, 1), 0), _frozen_param1400, out=buf562)
            buf563 = reinterpret_tensor(buf562, (2, 32, 512), (16384, 512, 1), 0); del buf562  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146, hidden_states_147], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf563, _frozen_param860, 32768, stream=raw_stream0)
            buf564 = reinterpret_tensor(buf557, (64, 128), (128, 1), 0); del buf557  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146, hidden_states_147, layer_outputs_202], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf563, (64, 512), (512, 1), 0), _frozen_param1401, out=buf564)
            buf565 = reinterpret_tensor(buf564, (2, 32, 128), (4096, 128, 1), 0); del buf564  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_202, add_263, mul_149, layer_outputs_203], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf565, _frozen_param862, buf561, _frozen_param863, _frozen_param864, 8192, stream=raw_stream0)
            buf566 = reinterpret_tensor(buf563, (64, 512), (512, 1), 0); del buf563  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf565, (64, 128), (128, 1), 0), _frozen_param1402, out=buf566)
            buf567 = reinterpret_tensor(buf566, (2, 32, 512), (16384, 512, 1), 0); del buf566  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148, hidden_states_149], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf567, _frozen_param866, 32768, stream=raw_stream0)
            buf568 = reinterpret_tensor(buf561, (64, 128), (128, 1), 0); del buf561  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148, hidden_states_149, layer_outputs_204], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf567, (64, 512), (512, 1), 0), _frozen_param1403, out=buf568)
            buf569 = reinterpret_tensor(buf568, (2, 32, 128), (4096, 128, 1), 0); del buf568  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_204, add_265, mul_150, layer_outputs_205], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf569, _frozen_param868, buf565, _frozen_param869, _frozen_param870, 8192, stream=raw_stream0)
            buf570 = reinterpret_tensor(buf567, (64, 512), (512, 1), 0); del buf567  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf569, (64, 128), (128, 1), 0), _frozen_param1404, out=buf570)
            buf571 = reinterpret_tensor(buf570, (2, 32, 512), (16384, 512, 1), 0); del buf570  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150, hidden_states_151], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf571, _frozen_param872, 32768, stream=raw_stream0)
            buf572 = reinterpret_tensor(buf565, (64, 128), (128, 1), 0); del buf565  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150, hidden_states_151, layer_output_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf571, (64, 512), (512, 1), 0), _frozen_param1405, out=buf572)
            buf573 = reinterpret_tensor(buf572, (2, 32, 128), (4096, 128, 1), 0); del buf572  # reuse
            # Topologically Sorted Source Nodes: [layer_output_36, add_267, mul_151, layer_output_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf573, _frozen_param874, buf569, _frozen_param875, _frozen_param876, 8192, stream=raw_stream0)
            buf574 = reinterpret_tensor(buf571, (64, 512), (512, 1), 0); del buf571  # reuse
            # Topologically Sorted Source Nodes: [layer_output_36, add_267, mul_151, layer_output_37, layer_outputs_206], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf573, (64, 128), (128, 1), 0), _frozen_param1406, out=buf574)
            buf575 = reinterpret_tensor(buf574, (2, 32, 512), (16384, 512, 1), 0); del buf574  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_206, add_269, mul_152, layer_outputs_208], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf575, _frozen_param878, buf545, _frozen_param879, _frozen_param880, 32768, stream=raw_stream0)
            buf576 = buf546; del buf546  # reuse
            # Topologically Sorted Source Nodes: [layer_input_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1523, reinterpret_tensor(buf575, (64, 512), (512, 1), 0), _frozen_param1524, alpha=1, beta=1, out=buf576)
            buf577 = buf573; del buf573  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78, mul_154, layer_input_79], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf576, _frozen_param887, _frozen_param888, buf577, 8192, stream=raw_stream0)
            buf578 = reinterpret_tensor(buf569, (64, 128), (128, 1), 0); del buf569  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78, mul_154, layer_input_79, linear_288], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param890, reinterpret_tensor(buf577, (64, 128), (128, 1), 0), _frozen_param1409, alpha=1, beta=1, out=buf578)
            buf579 = buf548; del buf548  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78, mul_154, layer_input_79, linear_288, linear_289], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param892, reinterpret_tensor(buf577, (64, 128), (128, 1), 0), _frozen_param1410, alpha=1, beta=1, out=buf579)
            del buf577
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_288, view_57, query_layer_19, linear_289, view_58, key_layer_19, linear_290, view_59, value_layer_19, attn_output_76], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf581 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf578, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf579, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf576, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf580, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf580
            buf582 = buf581[0]
            assert_tensor_metadata(buf582, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf582, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf581
            buf586 = buf579; del buf579  # reuse
            # Topologically Sorted Source Nodes: [transpose_79, reshape_39, layer_outputs_209], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf582, (64, 128), (128, 1), 0), _frozen_param1412, out=buf586)
            buf587 = reinterpret_tensor(buf586, (2, 32, 128), (4096, 128, 1), 0); del buf586  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_209, layer_input_76, mul_153, layer_input_77, add_273, mul_155, layer_outputs_210], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf587, _frozen_param896, buf576, _frozen_param883, _frozen_param884, _frozen_param897, _frozen_param898, 8192, stream=raw_stream0)
            buf588 = reinterpret_tensor(buf545, (64, 512), (512, 1), 0); del buf545  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf587, (64, 128), (128, 1), 0), _frozen_param1413, out=buf588)
            buf589 = reinterpret_tensor(buf588, (2, 32, 512), (16384, 512, 1), 0); del buf588  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152, hidden_states_153], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf589, _frozen_param900, 32768, stream=raw_stream0)
            buf590 = reinterpret_tensor(buf582, (64, 128), (128, 1), 0); del buf582  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152, hidden_states_153, layer_outputs_211], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf589, (64, 512), (512, 1), 0), _frozen_param1414, out=buf590)
            buf591 = reinterpret_tensor(buf590, (2, 32, 128), (4096, 128, 1), 0); del buf590  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_211, add_275, mul_156, layer_outputs_212], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf591, _frozen_param902, buf587, _frozen_param903, _frozen_param904, 8192, stream=raw_stream0)
            buf592 = reinterpret_tensor(buf589, (64, 512), (512, 1), 0); del buf589  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf591, (64, 128), (128, 1), 0), _frozen_param1415, out=buf592)
            buf593 = reinterpret_tensor(buf592, (2, 32, 512), (16384, 512, 1), 0); del buf592  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154, hidden_states_155], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf593, _frozen_param906, 32768, stream=raw_stream0)
            buf594 = reinterpret_tensor(buf587, (64, 128), (128, 1), 0); del buf587  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154, hidden_states_155, layer_outputs_213], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf593, (64, 512), (512, 1), 0), _frozen_param1416, out=buf594)
            buf595 = reinterpret_tensor(buf594, (2, 32, 128), (4096, 128, 1), 0); del buf594  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_213, add_277, mul_157, layer_outputs_214], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf595, _frozen_param908, buf591, _frozen_param909, _frozen_param910, 8192, stream=raw_stream0)
            buf596 = reinterpret_tensor(buf593, (64, 512), (512, 1), 0); del buf593  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf595, (64, 128), (128, 1), 0), _frozen_param1417, out=buf596)
            buf597 = reinterpret_tensor(buf596, (2, 32, 512), (16384, 512, 1), 0); del buf596  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156, hidden_states_157], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf597, _frozen_param912, 32768, stream=raw_stream0)
            buf598 = reinterpret_tensor(buf591, (64, 128), (128, 1), 0); del buf591  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156, hidden_states_157, layer_outputs_215], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf597, (64, 512), (512, 1), 0), _frozen_param1418, out=buf598)
            buf599 = reinterpret_tensor(buf598, (2, 32, 128), (4096, 128, 1), 0); del buf598  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_215, add_279, mul_158, layer_outputs_216], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf599, _frozen_param914, buf595, _frozen_param915, _frozen_param916, 8192, stream=raw_stream0)
            buf600 = reinterpret_tensor(buf597, (64, 512), (512, 1), 0); del buf597  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf599, (64, 128), (128, 1), 0), _frozen_param1419, out=buf600)
            buf601 = reinterpret_tensor(buf600, (2, 32, 512), (16384, 512, 1), 0); del buf600  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158, hidden_states_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf601, _frozen_param918, 32768, stream=raw_stream0)
            buf602 = reinterpret_tensor(buf595, (64, 128), (128, 1), 0); del buf595  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158, hidden_states_159, layer_output_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf601, (64, 512), (512, 1), 0), _frozen_param1420, out=buf602)
            buf603 = reinterpret_tensor(buf602, (2, 32, 128), (4096, 128, 1), 0); del buf602  # reuse
            # Topologically Sorted Source Nodes: [layer_output_38, add_281, mul_159, layer_output_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf603, _frozen_param920, buf599, _frozen_param921, _frozen_param922, 8192, stream=raw_stream0)
            buf604 = reinterpret_tensor(buf601, (64, 512), (512, 1), 0); del buf601  # reuse
            # Topologically Sorted Source Nodes: [layer_output_38, add_281, mul_159, layer_output_39, layer_outputs_217], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf603, (64, 128), (128, 1), 0), _frozen_param1421, out=buf604)
            buf605 = reinterpret_tensor(buf604, (2, 32, 512), (16384, 512, 1), 0); del buf604  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_217, add_283, mul_160, layer_outputs_219], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf605, _frozen_param924, buf575, _frozen_param925, _frozen_param926, 32768, stream=raw_stream0)
            buf606 = buf576; del buf576  # reuse
            # Topologically Sorted Source Nodes: [layer_input_80], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1525, reinterpret_tensor(buf605, (64, 512), (512, 1), 0), _frozen_param1526, alpha=1, beta=1, out=buf606)
            buf607 = buf603; del buf603  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82, mul_162, layer_input_83], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf606, _frozen_param933, _frozen_param934, buf607, 8192, stream=raw_stream0)
            buf608 = reinterpret_tensor(buf599, (64, 128), (128, 1), 0); del buf599  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82, mul_162, layer_input_83, linear_303], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param936, reinterpret_tensor(buf607, (64, 128), (128, 1), 0), _frozen_param1424, alpha=1, beta=1, out=buf608)
            buf609 = buf578; del buf578  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82, mul_162, layer_input_83, linear_303, linear_304], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param938, reinterpret_tensor(buf607, (64, 128), (128, 1), 0), _frozen_param1425, alpha=1, beta=1, out=buf609)
            del buf607
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_303, view_60, query_layer_20, linear_304, view_61, key_layer_20, linear_305, view_62, value_layer_20, attn_output_80], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf611 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf608, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf609, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf606, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf610, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf610
            buf612 = buf611[0]
            assert_tensor_metadata(buf612, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf612, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf611
            buf616 = buf609; del buf609  # reuse
            # Topologically Sorted Source Nodes: [transpose_83, reshape_41, layer_outputs_220], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf612, (64, 128), (128, 1), 0), _frozen_param1427, out=buf616)
            buf617 = reinterpret_tensor(buf616, (2, 32, 128), (4096, 128, 1), 0); del buf616  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_220, layer_input_80, mul_161, layer_input_81, add_287, mul_163, layer_outputs_221], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf617, _frozen_param942, buf606, _frozen_param929, _frozen_param930, _frozen_param943, _frozen_param944, 8192, stream=raw_stream0)
            buf618 = reinterpret_tensor(buf575, (64, 512), (512, 1), 0); del buf575  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf617, (64, 128), (128, 1), 0), _frozen_param1428, out=buf618)
            buf619 = reinterpret_tensor(buf618, (2, 32, 512), (16384, 512, 1), 0); del buf618  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160, hidden_states_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf619, _frozen_param946, 32768, stream=raw_stream0)
            buf620 = reinterpret_tensor(buf612, (64, 128), (128, 1), 0); del buf612  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160, hidden_states_161, layer_outputs_222], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf619, (64, 512), (512, 1), 0), _frozen_param1429, out=buf620)
            buf621 = reinterpret_tensor(buf620, (2, 32, 128), (4096, 128, 1), 0); del buf620  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_222, add_289, mul_164, layer_outputs_223], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf621, _frozen_param948, buf617, _frozen_param949, _frozen_param950, 8192, stream=raw_stream0)
            buf622 = reinterpret_tensor(buf619, (64, 512), (512, 1), 0); del buf619  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf621, (64, 128), (128, 1), 0), _frozen_param1430, out=buf622)
            buf623 = reinterpret_tensor(buf622, (2, 32, 512), (16384, 512, 1), 0); del buf622  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162, hidden_states_163], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf623, _frozen_param952, 32768, stream=raw_stream0)
            buf624 = reinterpret_tensor(buf617, (64, 128), (128, 1), 0); del buf617  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162, hidden_states_163, layer_outputs_224], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf623, (64, 512), (512, 1), 0), _frozen_param1431, out=buf624)
            buf625 = reinterpret_tensor(buf624, (2, 32, 128), (4096, 128, 1), 0); del buf624  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_224, add_291, mul_165, layer_outputs_225], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf625, _frozen_param954, buf621, _frozen_param955, _frozen_param956, 8192, stream=raw_stream0)
            buf626 = reinterpret_tensor(buf623, (64, 512), (512, 1), 0); del buf623  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf625, (64, 128), (128, 1), 0), _frozen_param1432, out=buf626)
            buf627 = reinterpret_tensor(buf626, (2, 32, 512), (16384, 512, 1), 0); del buf626  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164, hidden_states_165], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf627, _frozen_param958, 32768, stream=raw_stream0)
            buf628 = reinterpret_tensor(buf621, (64, 128), (128, 1), 0); del buf621  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164, hidden_states_165, layer_outputs_226], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf627, (64, 512), (512, 1), 0), _frozen_param1433, out=buf628)
            buf629 = reinterpret_tensor(buf628, (2, 32, 128), (4096, 128, 1), 0); del buf628  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_226, add_293, mul_166, layer_outputs_227], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf629, _frozen_param960, buf625, _frozen_param961, _frozen_param962, 8192, stream=raw_stream0)
            buf630 = reinterpret_tensor(buf627, (64, 512), (512, 1), 0); del buf627  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf629, (64, 128), (128, 1), 0), _frozen_param1434, out=buf630)
            buf631 = reinterpret_tensor(buf630, (2, 32, 512), (16384, 512, 1), 0); del buf630  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166, hidden_states_167], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf631, _frozen_param964, 32768, stream=raw_stream0)
            buf632 = reinterpret_tensor(buf625, (64, 128), (128, 1), 0); del buf625  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166, hidden_states_167, layer_output_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf631, (64, 512), (512, 1), 0), _frozen_param1435, out=buf632)
            buf633 = reinterpret_tensor(buf632, (2, 32, 128), (4096, 128, 1), 0); del buf632  # reuse
            # Topologically Sorted Source Nodes: [layer_output_40, add_295, mul_167, layer_output_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf633, _frozen_param966, buf629, _frozen_param967, _frozen_param968, 8192, stream=raw_stream0)
            buf634 = reinterpret_tensor(buf631, (64, 512), (512, 1), 0); del buf631  # reuse
            # Topologically Sorted Source Nodes: [layer_output_40, add_295, mul_167, layer_output_41, layer_outputs_228], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf633, (64, 128), (128, 1), 0), _frozen_param1436, out=buf634)
            buf635 = reinterpret_tensor(buf634, (2, 32, 512), (16384, 512, 1), 0); del buf634  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_228, add_297, mul_168, layer_outputs_230], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf635, _frozen_param970, buf605, _frozen_param971, _frozen_param972, 32768, stream=raw_stream0)
            buf636 = buf606; del buf606  # reuse
            # Topologically Sorted Source Nodes: [layer_input_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1527, reinterpret_tensor(buf635, (64, 512), (512, 1), 0), _frozen_param1528, alpha=1, beta=1, out=buf636)
            buf637 = buf633; del buf633  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86, mul_170, layer_input_87], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf636, _frozen_param979, _frozen_param980, buf637, 8192, stream=raw_stream0)
            buf638 = reinterpret_tensor(buf629, (64, 128), (128, 1), 0); del buf629  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86, mul_170, layer_input_87, linear_318], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param982, reinterpret_tensor(buf637, (64, 128), (128, 1), 0), _frozen_param1439, alpha=1, beta=1, out=buf638)
            buf639 = buf608; del buf608  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86, mul_170, layer_input_87, linear_318, linear_319], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param984, reinterpret_tensor(buf637, (64, 128), (128, 1), 0), _frozen_param1440, alpha=1, beta=1, out=buf639)
            del buf637
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_318, view_63, query_layer_21, linear_319, view_64, key_layer_21, linear_320, view_65, value_layer_21, attn_output_84], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf641 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf638, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf639, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf636, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf640, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf640
            buf642 = buf641[0]
            assert_tensor_metadata(buf642, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf642, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf641
            buf646 = buf639; del buf639  # reuse
            # Topologically Sorted Source Nodes: [transpose_87, reshape_43, layer_outputs_231], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf642, (64, 128), (128, 1), 0), _frozen_param1442, out=buf646)
            buf647 = reinterpret_tensor(buf646, (2, 32, 128), (4096, 128, 1), 0); del buf646  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_231, layer_input_84, mul_169, layer_input_85, add_301, mul_171, layer_outputs_232], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf647, _frozen_param988, buf636, _frozen_param975, _frozen_param976, _frozen_param989, _frozen_param990, 8192, stream=raw_stream0)
            buf648 = reinterpret_tensor(buf605, (64, 512), (512, 1), 0); del buf605  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf647, (64, 128), (128, 1), 0), _frozen_param1443, out=buf648)
            buf649 = reinterpret_tensor(buf648, (2, 32, 512), (16384, 512, 1), 0); del buf648  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168, hidden_states_169], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf649, _frozen_param992, 32768, stream=raw_stream0)
            buf650 = reinterpret_tensor(buf642, (64, 128), (128, 1), 0); del buf642  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168, hidden_states_169, layer_outputs_233], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf649, (64, 512), (512, 1), 0), _frozen_param1444, out=buf650)
            buf651 = reinterpret_tensor(buf650, (2, 32, 128), (4096, 128, 1), 0); del buf650  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_233, add_303, mul_172, layer_outputs_234], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf651, _frozen_param994, buf647, _frozen_param995, _frozen_param996, 8192, stream=raw_stream0)
            buf652 = reinterpret_tensor(buf649, (64, 512), (512, 1), 0); del buf649  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf651, (64, 128), (128, 1), 0), _frozen_param1445, out=buf652)
            buf653 = reinterpret_tensor(buf652, (2, 32, 512), (16384, 512, 1), 0); del buf652  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170, hidden_states_171], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf653, _frozen_param998, 32768, stream=raw_stream0)
            buf654 = reinterpret_tensor(buf647, (64, 128), (128, 1), 0); del buf647  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170, hidden_states_171, layer_outputs_235], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf653, (64, 512), (512, 1), 0), _frozen_param1446, out=buf654)
            buf655 = reinterpret_tensor(buf654, (2, 32, 128), (4096, 128, 1), 0); del buf654  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_235, add_305, mul_173, layer_outputs_236], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf655, _frozen_param1000, buf651, _frozen_param1001, _frozen_param1002, 8192, stream=raw_stream0)
            buf656 = reinterpret_tensor(buf653, (64, 512), (512, 1), 0); del buf653  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf655, (64, 128), (128, 1), 0), _frozen_param1447, out=buf656)
            buf657 = reinterpret_tensor(buf656, (2, 32, 512), (16384, 512, 1), 0); del buf656  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172, hidden_states_173], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf657, _frozen_param1004, 32768, stream=raw_stream0)
            buf658 = reinterpret_tensor(buf651, (64, 128), (128, 1), 0); del buf651  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172, hidden_states_173, layer_outputs_237], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf657, (64, 512), (512, 1), 0), _frozen_param1448, out=buf658)
            buf659 = reinterpret_tensor(buf658, (2, 32, 128), (4096, 128, 1), 0); del buf658  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_237, add_307, mul_174, layer_outputs_238], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf659, _frozen_param1006, buf655, _frozen_param1007, _frozen_param1008, 8192, stream=raw_stream0)
            buf660 = reinterpret_tensor(buf657, (64, 512), (512, 1), 0); del buf657  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf659, (64, 128), (128, 1), 0), _frozen_param1449, out=buf660)
            buf661 = reinterpret_tensor(buf660, (2, 32, 512), (16384, 512, 1), 0); del buf660  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174, hidden_states_175], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf661, _frozen_param1010, 32768, stream=raw_stream0)
            buf662 = reinterpret_tensor(buf655, (64, 128), (128, 1), 0); del buf655  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174, hidden_states_175, layer_output_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf661, (64, 512), (512, 1), 0), _frozen_param1450, out=buf662)
            buf663 = reinterpret_tensor(buf662, (2, 32, 128), (4096, 128, 1), 0); del buf662  # reuse
            # Topologically Sorted Source Nodes: [layer_output_42, add_309, mul_175, layer_output_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf663, _frozen_param1012, buf659, _frozen_param1013, _frozen_param1014, 8192, stream=raw_stream0)
            buf664 = reinterpret_tensor(buf661, (64, 512), (512, 1), 0); del buf661  # reuse
            # Topologically Sorted Source Nodes: [layer_output_42, add_309, mul_175, layer_output_43, layer_outputs_239], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf663, (64, 128), (128, 1), 0), _frozen_param1451, out=buf664)
            buf665 = reinterpret_tensor(buf664, (2, 32, 512), (16384, 512, 1), 0); del buf664  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_239, add_311, mul_176, layer_outputs_241], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf665, _frozen_param1016, buf635, _frozen_param1017, _frozen_param1018, 32768, stream=raw_stream0)
            buf666 = buf636; del buf636  # reuse
            # Topologically Sorted Source Nodes: [layer_input_88], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1529, reinterpret_tensor(buf665, (64, 512), (512, 1), 0), _frozen_param1530, alpha=1, beta=1, out=buf666)
            buf667 = buf663; del buf663  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90, mul_178, layer_input_91], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf666, _frozen_param1025, _frozen_param1026, buf667, 8192, stream=raw_stream0)
            buf668 = reinterpret_tensor(buf659, (64, 128), (128, 1), 0); del buf659  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90, mul_178, layer_input_91, linear_333], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1028, reinterpret_tensor(buf667, (64, 128), (128, 1), 0), _frozen_param1454, alpha=1, beta=1, out=buf668)
            buf669 = buf638; del buf638  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90, mul_178, layer_input_91, linear_333, linear_334], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1030, reinterpret_tensor(buf667, (64, 128), (128, 1), 0), _frozen_param1455, alpha=1, beta=1, out=buf669)
            del buf667
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_333, view_66, query_layer_22, linear_334, view_67, key_layer_22, linear_335, view_68, value_layer_22, attn_output_88], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf671 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf668, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf669, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf666, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf670, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf670
            buf672 = buf671[0]
            assert_tensor_metadata(buf672, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf672, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf671
            buf676 = buf669; del buf669  # reuse
            # Topologically Sorted Source Nodes: [transpose_91, reshape_45, layer_outputs_242], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf672, (64, 128), (128, 1), 0), _frozen_param1457, out=buf676)
            buf677 = reinterpret_tensor(buf676, (2, 32, 128), (4096, 128, 1), 0); del buf676  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_242, layer_input_88, mul_177, layer_input_89, add_315, mul_179, layer_outputs_243], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf677, _frozen_param1034, buf666, _frozen_param1021, _frozen_param1022, _frozen_param1035, _frozen_param1036, 8192, stream=raw_stream0)
            buf678 = reinterpret_tensor(buf635, (64, 512), (512, 1), 0); del buf635  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf677, (64, 128), (128, 1), 0), _frozen_param1458, out=buf678)
            buf679 = reinterpret_tensor(buf678, (2, 32, 512), (16384, 512, 1), 0); del buf678  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176, hidden_states_177], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf679, _frozen_param1038, 32768, stream=raw_stream0)
            buf680 = reinterpret_tensor(buf672, (64, 128), (128, 1), 0); del buf672  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176, hidden_states_177, layer_outputs_244], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf679, (64, 512), (512, 1), 0), _frozen_param1459, out=buf680)
            buf681 = reinterpret_tensor(buf680, (2, 32, 128), (4096, 128, 1), 0); del buf680  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_244, add_317, mul_180, layer_outputs_245], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf681, _frozen_param1040, buf677, _frozen_param1041, _frozen_param1042, 8192, stream=raw_stream0)
            buf682 = reinterpret_tensor(buf679, (64, 512), (512, 1), 0); del buf679  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf681, (64, 128), (128, 1), 0), _frozen_param1460, out=buf682)
            buf683 = reinterpret_tensor(buf682, (2, 32, 512), (16384, 512, 1), 0); del buf682  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178, hidden_states_179], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf683, _frozen_param1044, 32768, stream=raw_stream0)
            buf684 = reinterpret_tensor(buf677, (64, 128), (128, 1), 0); del buf677  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178, hidden_states_179, layer_outputs_246], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf683, (64, 512), (512, 1), 0), _frozen_param1461, out=buf684)
            buf685 = reinterpret_tensor(buf684, (2, 32, 128), (4096, 128, 1), 0); del buf684  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_246, add_319, mul_181, layer_outputs_247], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf685, _frozen_param1046, buf681, _frozen_param1047, _frozen_param1048, 8192, stream=raw_stream0)
            buf686 = reinterpret_tensor(buf683, (64, 512), (512, 1), 0); del buf683  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf685, (64, 128), (128, 1), 0), _frozen_param1462, out=buf686)
            buf687 = reinterpret_tensor(buf686, (2, 32, 512), (16384, 512, 1), 0); del buf686  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180, hidden_states_181], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf687, _frozen_param1050, 32768, stream=raw_stream0)
            buf688 = reinterpret_tensor(buf681, (64, 128), (128, 1), 0); del buf681  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180, hidden_states_181, layer_outputs_248], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf687, (64, 512), (512, 1), 0), _frozen_param1463, out=buf688)
            buf689 = reinterpret_tensor(buf688, (2, 32, 128), (4096, 128, 1), 0); del buf688  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_248, add_321, mul_182, layer_outputs_249], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf689, _frozen_param1052, buf685, _frozen_param1053, _frozen_param1054, 8192, stream=raw_stream0)
            buf690 = reinterpret_tensor(buf687, (64, 512), (512, 1), 0); del buf687  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf689, (64, 128), (128, 1), 0), _frozen_param1464, out=buf690)
            buf691 = reinterpret_tensor(buf690, (2, 32, 512), (16384, 512, 1), 0); del buf690  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182, hidden_states_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf691, _frozen_param1056, 32768, stream=raw_stream0)
            buf692 = reinterpret_tensor(buf685, (64, 128), (128, 1), 0); del buf685  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182, hidden_states_183, layer_output_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf691, (64, 512), (512, 1), 0), _frozen_param1465, out=buf692)
            buf693 = reinterpret_tensor(buf692, (2, 32, 128), (4096, 128, 1), 0); del buf692  # reuse
            # Topologically Sorted Source Nodes: [layer_output_44, add_323, mul_183, layer_output_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf693, _frozen_param1058, buf689, _frozen_param1059, _frozen_param1060, 8192, stream=raw_stream0)
            buf694 = reinterpret_tensor(buf691, (64, 512), (512, 1), 0); del buf691  # reuse
            # Topologically Sorted Source Nodes: [layer_output_44, add_323, mul_183, layer_output_45, layer_outputs_250], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf693, (64, 128), (128, 1), 0), _frozen_param1466, out=buf694)
            buf695 = reinterpret_tensor(buf694, (2, 32, 512), (16384, 512, 1), 0); del buf694  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_250, add_325, mul_184, layer_outputs_252], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf695, _frozen_param1062, buf665, _frozen_param1063, _frozen_param1064, 32768, stream=raw_stream0)
            buf696 = buf666; del buf666  # reuse
            # Topologically Sorted Source Nodes: [layer_input_92], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1531, reinterpret_tensor(buf695, (64, 512), (512, 1), 0), _frozen_param1532, alpha=1, beta=1, out=buf696)
            buf697 = buf693; del buf693  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94, mul_186, layer_input_95], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mul_split_with_sizes_4.run(buf696, _frozen_param1071, _frozen_param1072, buf697, 8192, stream=raw_stream0)
            buf698 = reinterpret_tensor(buf689, (64, 128), (128, 1), 0); del buf689  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94, mul_186, layer_input_95, linear_348], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1074, reinterpret_tensor(buf697, (64, 128), (128, 1), 0), _frozen_param1469, alpha=1, beta=1, out=buf698)
            buf699 = buf668; del buf668  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94, mul_186, layer_input_95, linear_348, linear_349], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param1076, reinterpret_tensor(buf697, (64, 128), (128, 1), 0), _frozen_param1470, alpha=1, beta=1, out=buf699)
            del buf697
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_348, view_69, query_layer_23, linear_349, view_70, key_layer_23, linear_350, view_71, value_layer_23, attn_output_92], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf701 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf698, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf699, (2, 4, 32, 32), (4096, 32, 128, 1), 0), reinterpret_tensor(buf696, (2, 4, 32, 32), (12288, 32, 384, 1), 0), reinterpret_tensor(buf700, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf698
            del buf700
            buf702 = buf701[0]
            assert_tensor_metadata(buf702, (2, 4, 32, 32), (4096, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf702, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf701
            buf706 = buf699; del buf699  # reuse
            # Topologically Sorted Source Nodes: [transpose_95, reshape_47, layer_outputs_253], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf702, (64, 128), (128, 1), 0), _frozen_param1472, out=buf706)
            buf707 = reinterpret_tensor(buf706, (2, 32, 128), (4096, 128, 1), 0); del buf706  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_253, layer_input_92, mul_185, layer_input_93, add_329, mul_187, layer_outputs_254], Original ATen: [aten.split_with_sizes, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_split_with_sizes_5.run(buf707, _frozen_param1080, buf696, _frozen_param1067, _frozen_param1068, _frozen_param1081, _frozen_param1082, 8192, stream=raw_stream0)
            del buf696
            buf708 = reinterpret_tensor(buf665, (64, 512), (512, 1), 0); del buf665  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf707, (64, 128), (128, 1), 0), _frozen_param1473, out=buf708)
            buf709 = reinterpret_tensor(buf708, (2, 32, 512), (16384, 512, 1), 0); del buf708  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184, hidden_states_185], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf709, _frozen_param1084, 32768, stream=raw_stream0)
            buf710 = reinterpret_tensor(buf702, (64, 128), (128, 1), 0); del buf702  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184, hidden_states_185, layer_outputs_255], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf709, (64, 512), (512, 1), 0), _frozen_param1474, out=buf710)
            buf711 = reinterpret_tensor(buf710, (2, 32, 128), (4096, 128, 1), 0); del buf710  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_255, add_331, mul_188, layer_outputs_256], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf711, _frozen_param1086, buf707, _frozen_param1087, _frozen_param1088, 8192, stream=raw_stream0)
            buf712 = reinterpret_tensor(buf709, (64, 512), (512, 1), 0); del buf709  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf711, (64, 128), (128, 1), 0), _frozen_param1475, out=buf712)
            buf713 = reinterpret_tensor(buf712, (2, 32, 512), (16384, 512, 1), 0); del buf712  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186, hidden_states_187], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf713, _frozen_param1090, 32768, stream=raw_stream0)
            buf714 = reinterpret_tensor(buf707, (64, 128), (128, 1), 0); del buf707  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186, hidden_states_187, layer_outputs_257], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf713, (64, 512), (512, 1), 0), _frozen_param1476, out=buf714)
            buf715 = reinterpret_tensor(buf714, (2, 32, 128), (4096, 128, 1), 0); del buf714  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_257, add_333, mul_189, layer_outputs_258], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf715, _frozen_param1092, buf711, _frozen_param1093, _frozen_param1094, 8192, stream=raw_stream0)
            buf716 = reinterpret_tensor(buf713, (64, 512), (512, 1), 0); del buf713  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf715, (64, 128), (128, 1), 0), _frozen_param1477, out=buf716)
            buf717 = reinterpret_tensor(buf716, (2, 32, 512), (16384, 512, 1), 0); del buf716  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188, hidden_states_189], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf717, _frozen_param1096, 32768, stream=raw_stream0)
            buf718 = reinterpret_tensor(buf711, (64, 128), (128, 1), 0); del buf711  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188, hidden_states_189, layer_outputs_259], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf717, (64, 512), (512, 1), 0), _frozen_param1478, out=buf718)
            buf719 = reinterpret_tensor(buf718, (2, 32, 128), (4096, 128, 1), 0); del buf718  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_259, add_335, mul_190, layer_outputs_260], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf719, _frozen_param1098, buf715, _frozen_param1099, _frozen_param1100, 8192, stream=raw_stream0)
            buf720 = reinterpret_tensor(buf717, (64, 512), (512, 1), 0); del buf717  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf719, (64, 128), (128, 1), 0), _frozen_param1479, out=buf720)
            buf721 = reinterpret_tensor(buf720, (2, 32, 512), (16384, 512, 1), 0); del buf720  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190, hidden_states_191], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_6.run(buf721, _frozen_param1102, 32768, stream=raw_stream0)
            buf722 = reinterpret_tensor(buf715, (64, 128), (128, 1), 0); del buf715  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190, hidden_states_191, layer_output_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf721, (64, 512), (512, 1), 0), _frozen_param1480, out=buf722)
            buf723 = reinterpret_tensor(buf722, (2, 32, 128), (4096, 128, 1), 0); del buf722  # reuse
            # Topologically Sorted Source Nodes: [layer_output_46, add_337, mul_191, layer_output_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf723, _frozen_param1104, buf719, _frozen_param1105, _frozen_param1106, 8192, stream=raw_stream0)
            del buf719
            buf724 = reinterpret_tensor(buf721, (64, 512), (512, 1), 0); del buf721  # reuse
            # Topologically Sorted Source Nodes: [layer_output_46, add_337, mul_191, layer_output_47, layer_outputs_261], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf723, (64, 128), (128, 1), 0), _frozen_param1481, out=buf724)
            del buf723
            buf725 = reinterpret_tensor(buf724, (2, 32, 512), (16384, 512, 1), 0); del buf724  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_261, add_339, mul_192, layer_outputs_263], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_8.run(buf725, _frozen_param1108, buf695, _frozen_param1109, _frozen_param1110, 32768, stream=raw_stream0)
            buf734 = empty_strided_cuda((2, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [first_token_tensor, seq_relationship_score], Original ATen: [aten.select, aten.addmm]
            extern_kernels.addmm(buf733, reinterpret_tensor(buf725, (2, 512), (16384, 1), 0), _frozen_param1484, alpha=1, beta=1, out=buf734)
            del buf733
            buf726 = reinterpret_tensor(buf695, (64, 512), (512, 1), 0); del buf695  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_192], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf725, (64, 512), (512, 1), 0), _frozen_param1482, out=buf726)
            del buf725
            buf730 = reinterpret_tensor(buf726, (2, 32, 512), (16384, 512, 1), 0); del buf726  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_9.run(buf730, _frozen_param1112, _frozen_param1113, _frozen_param1114, 64, 512, stream=raw_stream0)
            buf731 = empty_strided_cuda((64, 30522), (30522, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194, hidden_states_195], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf730, (64, 512), (512, 1), 0), _frozen_param1483, out=buf731)
            del buf730
            buf732 = reinterpret_tensor(buf731, (2, 32, 30522), (976704, 30522, 1), 0); del buf731  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_195, hidden_states_196], Original ATen: [aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_10.run(buf732, _frozen_param1116, 1953408, stream=raw_stream0)
        return (buf732, buf734, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((30522, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((2, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param5
    _frozen_param5 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param9
    _frozen_param9 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param23
    _frozen_param23 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param24
    _frozen_param24 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param40
    _frozen_param40 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param41
    _frozen_param41 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param56
    _frozen_param56 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param59
    _frozen_param59 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param72
    _frozen_param72 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param76
    _frozen_param76 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param86
    _frozen_param86 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param87
    _frozen_param87 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param88
    _frozen_param88 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param90
    _frozen_param90 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param102
    _frozen_param102 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param105
    _frozen_param105 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param106
    _frozen_param106 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param108
    _frozen_param108 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param115
    _frozen_param115 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param118
    _frozen_param118 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param120
    _frozen_param120 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param121
    _frozen_param121 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param122
    _frozen_param122 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param124
    _frozen_param124 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param128
    _frozen_param128 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param133
    _frozen_param133 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param134
    _frozen_param134 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param138
    _frozen_param138 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param139
    _frozen_param139 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param143
    _frozen_param143 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param147
    _frozen_param147 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param151
    _frozen_param151 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param152
    _frozen_param152 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param154
    _frozen_param154 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param156
    _frozen_param156 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param161
    _frozen_param161 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param167
    _frozen_param167 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param168
    _frozen_param168 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param170
    _frozen_param170 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param173
    _frozen_param173 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param179
    _frozen_param179 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param182
    _frozen_param182 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param184
    _frozen_param184 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param185
    _frozen_param185 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param189
    _frozen_param189 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param193
    _frozen_param193 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param197
    _frozen_param197 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param198
    _frozen_param198 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param200
    _frozen_param200 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param207
    _frozen_param207 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param210
    _frozen_param210 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param212
    _frozen_param212 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param213
    _frozen_param213 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param216
    _frozen_param216 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param219
    _frozen_param219 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param222
    _frozen_param222 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param225
    _frozen_param225 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param234
    _frozen_param234 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param235
    _frozen_param235 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param239
    _frozen_param239 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param243
    _frozen_param243 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param246
    _frozen_param246 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param248
    _frozen_param248 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param256
    _frozen_param256 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param259
    _frozen_param259 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param260
    _frozen_param260 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param265
    _frozen_param265 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param266
    _frozen_param266 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param270
    _frozen_param270 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param271
    _frozen_param271 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param272
    _frozen_param272 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param277
    _frozen_param277 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param281
    _frozen_param281 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param285
    _frozen_param285 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param289
    _frozen_param289 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param292
    _frozen_param292 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param300
    _frozen_param300 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param302
    _frozen_param302 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param305
    _frozen_param305 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param306
    _frozen_param306 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param308
    _frozen_param308 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param310
    _frozen_param310 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param311
    _frozen_param311 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param312
    _frozen_param312 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param316
    _frozen_param316 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param317
    _frozen_param317 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param320
    _frozen_param320 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param322
    _frozen_param322 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param323
    _frozen_param323 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param324
    _frozen_param324 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param326
    _frozen_param326 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param327
    _frozen_param327 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param331
    _frozen_param331 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param332
    _frozen_param332 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param336
    _frozen_param336 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param340
    _frozen_param340 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param344
    _frozen_param344 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param345
    _frozen_param345 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param346
    _frozen_param346 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param348
    _frozen_param348 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param350
    _frozen_param350 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param351
    _frozen_param351 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param352
    _frozen_param352 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param356
    _frozen_param356 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param357
    _frozen_param357 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param358
    _frozen_param358 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param360
    _frozen_param360 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param362
    _frozen_param362 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param364
    _frozen_param364 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param366
    _frozen_param366 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param368
    _frozen_param368 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param369
    _frozen_param369 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param372
    _frozen_param372 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param373
    _frozen_param373 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param377
    _frozen_param377 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param378
    _frozen_param378 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param382
    _frozen_param382 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param384
    _frozen_param384 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param386
    _frozen_param386 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param390
    _frozen_param390 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param391
    _frozen_param391 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param392
    _frozen_param392 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param394
    _frozen_param394 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param396
    _frozen_param396 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param397
    _frozen_param397 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param398
    _frozen_param398 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param400
    _frozen_param400 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param402
    _frozen_param402 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param403
    _frozen_param403 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param404
    _frozen_param404 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param406
    _frozen_param406 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param408
    _frozen_param408 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param409
    _frozen_param409 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param410
    _frozen_param410 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param412
    _frozen_param412 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param414
    _frozen_param414 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param415
    _frozen_param415 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param416
    _frozen_param416 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param418
    _frozen_param418 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param419
    _frozen_param419 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param420
    _frozen_param420 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param423
    _frozen_param423 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param424
    _frozen_param424 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param427
    _frozen_param427 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param428
    _frozen_param428 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param430
    _frozen_param430 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param432
    _frozen_param432 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param436
    _frozen_param436 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param437
    _frozen_param437 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param438
    _frozen_param438 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param440
    _frozen_param440 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param442
    _frozen_param442 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param443
    _frozen_param443 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param444
    _frozen_param444 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param446
    _frozen_param446 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param448
    _frozen_param448 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param449
    _frozen_param449 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param450
    _frozen_param450 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param452
    _frozen_param452 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param454
    _frozen_param454 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param455
    _frozen_param455 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param456
    _frozen_param456 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param458
    _frozen_param458 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param460
    _frozen_param460 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param461
    _frozen_param461 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param462
    _frozen_param462 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param464
    _frozen_param464 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param465
    _frozen_param465 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param466
    _frozen_param466 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param469
    _frozen_param469 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param470
    _frozen_param470 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param473
    _frozen_param473 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param474
    _frozen_param474 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param476
    _frozen_param476 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param478
    _frozen_param478 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param482
    _frozen_param482 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param483
    _frozen_param483 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param484
    _frozen_param484 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param486
    _frozen_param486 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param488
    _frozen_param488 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param489
    _frozen_param489 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param490
    _frozen_param490 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param492
    _frozen_param492 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param494
    _frozen_param494 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param495
    _frozen_param495 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param496
    _frozen_param496 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param498
    _frozen_param498 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param500
    _frozen_param500 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param501
    _frozen_param501 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param502
    _frozen_param502 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param504
    _frozen_param504 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param506
    _frozen_param506 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param507
    _frozen_param507 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param508
    _frozen_param508 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param510
    _frozen_param510 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param511
    _frozen_param511 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param512
    _frozen_param512 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param515
    _frozen_param515 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param516
    _frozen_param516 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param519
    _frozen_param519 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param520
    _frozen_param520 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param522
    _frozen_param522 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param524
    _frozen_param524 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param528
    _frozen_param528 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param529
    _frozen_param529 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param530
    _frozen_param530 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param532
    _frozen_param532 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param534
    _frozen_param534 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param535
    _frozen_param535 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param536
    _frozen_param536 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param538
    _frozen_param538 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param540
    _frozen_param540 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param541
    _frozen_param541 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param542
    _frozen_param542 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param544
    _frozen_param544 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param546
    _frozen_param546 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param547
    _frozen_param547 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param548
    _frozen_param548 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param550
    _frozen_param550 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param552
    _frozen_param552 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param553
    _frozen_param553 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param554
    _frozen_param554 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param556
    _frozen_param556 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param557
    _frozen_param557 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param558
    _frozen_param558 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param561
    _frozen_param561 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param562
    _frozen_param562 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param565
    _frozen_param565 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param566
    _frozen_param566 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param568
    _frozen_param568 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param570
    _frozen_param570 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param574
    _frozen_param574 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param575
    _frozen_param575 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param576
    _frozen_param576 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param578
    _frozen_param578 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param580
    _frozen_param580 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param581
    _frozen_param581 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param582
    _frozen_param582 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param584
    _frozen_param584 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param586
    _frozen_param586 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param587
    _frozen_param587 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param588
    _frozen_param588 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param590
    _frozen_param590 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param592
    _frozen_param592 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param593
    _frozen_param593 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param594
    _frozen_param594 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param596
    _frozen_param596 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param598
    _frozen_param598 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param599
    _frozen_param599 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param600
    _frozen_param600 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param602
    _frozen_param602 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param603
    _frozen_param603 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param604
    _frozen_param604 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param607
    _frozen_param607 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param608
    _frozen_param608 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param611
    _frozen_param611 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param612
    _frozen_param612 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param614
    _frozen_param614 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param616
    _frozen_param616 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param620
    _frozen_param620 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param621
    _frozen_param621 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param622
    _frozen_param622 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param624
    _frozen_param624 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param626
    _frozen_param626 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param627
    _frozen_param627 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param628
    _frozen_param628 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param630
    _frozen_param630 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param632
    _frozen_param632 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param633
    _frozen_param633 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param634
    _frozen_param634 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param636
    _frozen_param636 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param638
    _frozen_param638 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param639
    _frozen_param639 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param640
    _frozen_param640 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param642
    _frozen_param642 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param644
    _frozen_param644 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param645
    _frozen_param645 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param646
    _frozen_param646 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param648
    _frozen_param648 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param649
    _frozen_param649 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param650
    _frozen_param650 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param653
    _frozen_param653 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param654
    _frozen_param654 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param657
    _frozen_param657 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param658
    _frozen_param658 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param660
    _frozen_param660 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param662
    _frozen_param662 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param666
    _frozen_param666 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param667
    _frozen_param667 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param668
    _frozen_param668 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param670
    _frozen_param670 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param672
    _frozen_param672 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param673
    _frozen_param673 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param674
    _frozen_param674 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param676
    _frozen_param676 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param678
    _frozen_param678 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param679
    _frozen_param679 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param680
    _frozen_param680 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param682
    _frozen_param682 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param684
    _frozen_param684 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param685
    _frozen_param685 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param686
    _frozen_param686 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param688
    _frozen_param688 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param690
    _frozen_param690 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param691
    _frozen_param691 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param692
    _frozen_param692 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param694
    _frozen_param694 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param695
    _frozen_param695 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param696
    _frozen_param696 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param699
    _frozen_param699 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param700
    _frozen_param700 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param703
    _frozen_param703 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param704
    _frozen_param704 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param706
    _frozen_param706 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param708
    _frozen_param708 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param712
    _frozen_param712 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param713
    _frozen_param713 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param714
    _frozen_param714 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param716
    _frozen_param716 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param718
    _frozen_param718 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param719
    _frozen_param719 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param720
    _frozen_param720 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param722
    _frozen_param722 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param724
    _frozen_param724 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param725
    _frozen_param725 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param726
    _frozen_param726 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param728
    _frozen_param728 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param730
    _frozen_param730 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param731
    _frozen_param731 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param732
    _frozen_param732 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param734
    _frozen_param734 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param736
    _frozen_param736 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param737
    _frozen_param737 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param738
    _frozen_param738 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param740
    _frozen_param740 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param741
    _frozen_param741 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param742
    _frozen_param742 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param745
    _frozen_param745 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param746
    _frozen_param746 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param749
    _frozen_param749 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param750
    _frozen_param750 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param752
    _frozen_param752 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param754
    _frozen_param754 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param758
    _frozen_param758 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param759
    _frozen_param759 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param760
    _frozen_param760 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param762
    _frozen_param762 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param764
    _frozen_param764 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param765
    _frozen_param765 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param766
    _frozen_param766 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param768
    _frozen_param768 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param770
    _frozen_param770 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param771
    _frozen_param771 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param772
    _frozen_param772 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param774
    _frozen_param774 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param776
    _frozen_param776 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param777
    _frozen_param777 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param778
    _frozen_param778 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param780
    _frozen_param780 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param782
    _frozen_param782 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param783
    _frozen_param783 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param784
    _frozen_param784 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param786
    _frozen_param786 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param787
    _frozen_param787 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param788
    _frozen_param788 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param791
    _frozen_param791 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param792
    _frozen_param792 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param795
    _frozen_param795 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param796
    _frozen_param796 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param798
    _frozen_param798 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param800
    _frozen_param800 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param804
    _frozen_param804 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param805
    _frozen_param805 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param806
    _frozen_param806 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param808
    _frozen_param808 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param810
    _frozen_param810 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param811
    _frozen_param811 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param812
    _frozen_param812 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param814
    _frozen_param814 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param816
    _frozen_param816 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param817
    _frozen_param817 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param818
    _frozen_param818 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param820
    _frozen_param820 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param822
    _frozen_param822 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param823
    _frozen_param823 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param824
    _frozen_param824 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param826
    _frozen_param826 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param828
    _frozen_param828 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param829
    _frozen_param829 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param830
    _frozen_param830 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param832
    _frozen_param832 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param833
    _frozen_param833 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param834
    _frozen_param834 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param837
    _frozen_param837 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param838
    _frozen_param838 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param841
    _frozen_param841 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param842
    _frozen_param842 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param844
    _frozen_param844 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param846
    _frozen_param846 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param850
    _frozen_param850 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param851
    _frozen_param851 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param852
    _frozen_param852 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param854
    _frozen_param854 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param856
    _frozen_param856 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param857
    _frozen_param857 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param858
    _frozen_param858 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param860
    _frozen_param860 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param862
    _frozen_param862 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param863
    _frozen_param863 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param864
    _frozen_param864 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param866
    _frozen_param866 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param868
    _frozen_param868 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param869
    _frozen_param869 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param870
    _frozen_param870 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param872
    _frozen_param872 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param874
    _frozen_param874 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param875
    _frozen_param875 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param876
    _frozen_param876 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param878
    _frozen_param878 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param879
    _frozen_param879 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param880
    _frozen_param880 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param883
    _frozen_param883 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param884
    _frozen_param884 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param887
    _frozen_param887 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param888
    _frozen_param888 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param890
    _frozen_param890 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param892
    _frozen_param892 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param896
    _frozen_param896 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param897
    _frozen_param897 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param898
    _frozen_param898 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param900
    _frozen_param900 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param902
    _frozen_param902 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param903
    _frozen_param903 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param904
    _frozen_param904 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param906
    _frozen_param906 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param908
    _frozen_param908 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param909
    _frozen_param909 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param910
    _frozen_param910 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param912
    _frozen_param912 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param914
    _frozen_param914 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param915
    _frozen_param915 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param916
    _frozen_param916 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param918
    _frozen_param918 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param920
    _frozen_param920 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param921
    _frozen_param921 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param922
    _frozen_param922 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param924
    _frozen_param924 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param925
    _frozen_param925 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param926
    _frozen_param926 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param929
    _frozen_param929 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param930
    _frozen_param930 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param933
    _frozen_param933 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param934
    _frozen_param934 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param936
    _frozen_param936 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param938
    _frozen_param938 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param942
    _frozen_param942 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param943
    _frozen_param943 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param944
    _frozen_param944 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param946
    _frozen_param946 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param948
    _frozen_param948 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param949
    _frozen_param949 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param950
    _frozen_param950 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param952
    _frozen_param952 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param954
    _frozen_param954 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param955
    _frozen_param955 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param956
    _frozen_param956 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param958
    _frozen_param958 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param960
    _frozen_param960 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param961
    _frozen_param961 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param962
    _frozen_param962 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param964
    _frozen_param964 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param966
    _frozen_param966 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param967
    _frozen_param967 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param968
    _frozen_param968 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param970
    _frozen_param970 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param971
    _frozen_param971 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param972
    _frozen_param972 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param975
    _frozen_param975 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param976
    _frozen_param976 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param979
    _frozen_param979 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param980
    _frozen_param980 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param982
    _frozen_param982 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param984
    _frozen_param984 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param988
    _frozen_param988 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param989
    _frozen_param989 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param990
    _frozen_param990 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param992
    _frozen_param992 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param994
    _frozen_param994 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param995
    _frozen_param995 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param996
    _frozen_param996 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param998
    _frozen_param998 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1000
    _frozen_param1000 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1001
    _frozen_param1001 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1002
    _frozen_param1002 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1004
    _frozen_param1004 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1006
    _frozen_param1006 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1007
    _frozen_param1007 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1008
    _frozen_param1008 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1010
    _frozen_param1010 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1012
    _frozen_param1012 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1013
    _frozen_param1013 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1014
    _frozen_param1014 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1016
    _frozen_param1016 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1017
    _frozen_param1017 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1018
    _frozen_param1018 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1021
    _frozen_param1021 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1022
    _frozen_param1022 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1025
    _frozen_param1025 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1026
    _frozen_param1026 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1028
    _frozen_param1028 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1030
    _frozen_param1030 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1034
    _frozen_param1034 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1035
    _frozen_param1035 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1036
    _frozen_param1036 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1038
    _frozen_param1038 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1040
    _frozen_param1040 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1041
    _frozen_param1041 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1042
    _frozen_param1042 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1044
    _frozen_param1044 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1046
    _frozen_param1046 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1047
    _frozen_param1047 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1048
    _frozen_param1048 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1050
    _frozen_param1050 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1052
    _frozen_param1052 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1053
    _frozen_param1053 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1054
    _frozen_param1054 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1056
    _frozen_param1056 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1058
    _frozen_param1058 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1059
    _frozen_param1059 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1060
    _frozen_param1060 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1062
    _frozen_param1062 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1063
    _frozen_param1063 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1064
    _frozen_param1064 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1067
    _frozen_param1067 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1068
    _frozen_param1068 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1071
    _frozen_param1071 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1072
    _frozen_param1072 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1074
    _frozen_param1074 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1076
    _frozen_param1076 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1080
    _frozen_param1080 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1081
    _frozen_param1081 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1082
    _frozen_param1082 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1084
    _frozen_param1084 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1086
    _frozen_param1086 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1087
    _frozen_param1087 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1088
    _frozen_param1088 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1090
    _frozen_param1090 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1092
    _frozen_param1092 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1093
    _frozen_param1093 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1094
    _frozen_param1094 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1096
    _frozen_param1096 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1098
    _frozen_param1098 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1099
    _frozen_param1099 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1100
    _frozen_param1100 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1102
    _frozen_param1102 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1104
    _frozen_param1104 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1105
    _frozen_param1105 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1106
    _frozen_param1106 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1108
    _frozen_param1108 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1109
    _frozen_param1109 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1110
    _frozen_param1110 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1112
    _frozen_param1112 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1113
    _frozen_param1113 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1114
    _frozen_param1114 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1116
    _frozen_param1116 = rand_strided((30522, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1120
    _frozen_param1120 = rand_strided((384, 512), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param1121
    _frozen_param1121 = rand_strided((1, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1485
    _frozen_param1485 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1124
    _frozen_param1124 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1125
    _frozen_param1125 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1486
    _frozen_param1486 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1127
    _frozen_param1127 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1128
    _frozen_param1128 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1129
    _frozen_param1129 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1130
    _frozen_param1130 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1131
    _frozen_param1131 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1132
    _frozen_param1132 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1133
    _frozen_param1133 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1134
    _frozen_param1134 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1135
    _frozen_param1135 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1136
    _frozen_param1136 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1487
    _frozen_param1487 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1139
    _frozen_param1139 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1140
    _frozen_param1140 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1488
    _frozen_param1488 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1142
    _frozen_param1142 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1143
    _frozen_param1143 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1144
    _frozen_param1144 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1145
    _frozen_param1145 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1146
    _frozen_param1146 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1147
    _frozen_param1147 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1148
    _frozen_param1148 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1149
    _frozen_param1149 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1150
    _frozen_param1150 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1151
    _frozen_param1151 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1489
    _frozen_param1489 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1154
    _frozen_param1154 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1155
    _frozen_param1155 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1490
    _frozen_param1490 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1157
    _frozen_param1157 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1158
    _frozen_param1158 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1159
    _frozen_param1159 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1160
    _frozen_param1160 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1161
    _frozen_param1161 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1162
    _frozen_param1162 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1163
    _frozen_param1163 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1164
    _frozen_param1164 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1165
    _frozen_param1165 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1166
    _frozen_param1166 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1491
    _frozen_param1491 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1169
    _frozen_param1169 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1170
    _frozen_param1170 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1492
    _frozen_param1492 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1172
    _frozen_param1172 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1173
    _frozen_param1173 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1174
    _frozen_param1174 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1175
    _frozen_param1175 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1176
    _frozen_param1176 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1177
    _frozen_param1177 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1178
    _frozen_param1178 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1179
    _frozen_param1179 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1180
    _frozen_param1180 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1181
    _frozen_param1181 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1493
    _frozen_param1493 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1184
    _frozen_param1184 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1185
    _frozen_param1185 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1494
    _frozen_param1494 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1187
    _frozen_param1187 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1188
    _frozen_param1188 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1189
    _frozen_param1189 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1190
    _frozen_param1190 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1191
    _frozen_param1191 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1192
    _frozen_param1192 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1193
    _frozen_param1193 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1194
    _frozen_param1194 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1195
    _frozen_param1195 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1196
    _frozen_param1196 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1495
    _frozen_param1495 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1199
    _frozen_param1199 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1200
    _frozen_param1200 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1496
    _frozen_param1496 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1202
    _frozen_param1202 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1203
    _frozen_param1203 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1204
    _frozen_param1204 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1205
    _frozen_param1205 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1206
    _frozen_param1206 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1207
    _frozen_param1207 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1208
    _frozen_param1208 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1209
    _frozen_param1209 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1210
    _frozen_param1210 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1211
    _frozen_param1211 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1497
    _frozen_param1497 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1214
    _frozen_param1214 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1215
    _frozen_param1215 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1498
    _frozen_param1498 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1217
    _frozen_param1217 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1218
    _frozen_param1218 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1219
    _frozen_param1219 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1220
    _frozen_param1220 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1221
    _frozen_param1221 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1222
    _frozen_param1222 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1223
    _frozen_param1223 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1224
    _frozen_param1224 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1225
    _frozen_param1225 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1226
    _frozen_param1226 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1499
    _frozen_param1499 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1229
    _frozen_param1229 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1230
    _frozen_param1230 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1500
    _frozen_param1500 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1232
    _frozen_param1232 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1233
    _frozen_param1233 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1234
    _frozen_param1234 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1235
    _frozen_param1235 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1236
    _frozen_param1236 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1237
    _frozen_param1237 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1238
    _frozen_param1238 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1239
    _frozen_param1239 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1240
    _frozen_param1240 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1241
    _frozen_param1241 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1501
    _frozen_param1501 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1244
    _frozen_param1244 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1245
    _frozen_param1245 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1502
    _frozen_param1502 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1247
    _frozen_param1247 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1248
    _frozen_param1248 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1249
    _frozen_param1249 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1250
    _frozen_param1250 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1251
    _frozen_param1251 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1252
    _frozen_param1252 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1253
    _frozen_param1253 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1254
    _frozen_param1254 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1255
    _frozen_param1255 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1256
    _frozen_param1256 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1503
    _frozen_param1503 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1259
    _frozen_param1259 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1260
    _frozen_param1260 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1504
    _frozen_param1504 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1262
    _frozen_param1262 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1263
    _frozen_param1263 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1264
    _frozen_param1264 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1265
    _frozen_param1265 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1266
    _frozen_param1266 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1267
    _frozen_param1267 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1268
    _frozen_param1268 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1269
    _frozen_param1269 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1270
    _frozen_param1270 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1271
    _frozen_param1271 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1505
    _frozen_param1505 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1274
    _frozen_param1274 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1275
    _frozen_param1275 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1506
    _frozen_param1506 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1277
    _frozen_param1277 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1278
    _frozen_param1278 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1279
    _frozen_param1279 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1280
    _frozen_param1280 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1281
    _frozen_param1281 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1282
    _frozen_param1282 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1283
    _frozen_param1283 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1284
    _frozen_param1284 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1285
    _frozen_param1285 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1286
    _frozen_param1286 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1507
    _frozen_param1507 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1289
    _frozen_param1289 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1290
    _frozen_param1290 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1508
    _frozen_param1508 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1292
    _frozen_param1292 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1293
    _frozen_param1293 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1294
    _frozen_param1294 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1295
    _frozen_param1295 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1296
    _frozen_param1296 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1297
    _frozen_param1297 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1298
    _frozen_param1298 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1299
    _frozen_param1299 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1300
    _frozen_param1300 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1301
    _frozen_param1301 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1509
    _frozen_param1509 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1304
    _frozen_param1304 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1305
    _frozen_param1305 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1510
    _frozen_param1510 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1307
    _frozen_param1307 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1308
    _frozen_param1308 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1309
    _frozen_param1309 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1310
    _frozen_param1310 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1311
    _frozen_param1311 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1312
    _frozen_param1312 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1313
    _frozen_param1313 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1314
    _frozen_param1314 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1315
    _frozen_param1315 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1316
    _frozen_param1316 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1511
    _frozen_param1511 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1319
    _frozen_param1319 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1320
    _frozen_param1320 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1512
    _frozen_param1512 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1322
    _frozen_param1322 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1323
    _frozen_param1323 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1324
    _frozen_param1324 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1325
    _frozen_param1325 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1326
    _frozen_param1326 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1327
    _frozen_param1327 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1328
    _frozen_param1328 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1329
    _frozen_param1329 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1330
    _frozen_param1330 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1331
    _frozen_param1331 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1513
    _frozen_param1513 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1334
    _frozen_param1334 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1335
    _frozen_param1335 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1514
    _frozen_param1514 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1337
    _frozen_param1337 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1338
    _frozen_param1338 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1339
    _frozen_param1339 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1340
    _frozen_param1340 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1341
    _frozen_param1341 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1342
    _frozen_param1342 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1343
    _frozen_param1343 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1344
    _frozen_param1344 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1345
    _frozen_param1345 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1346
    _frozen_param1346 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1515
    _frozen_param1515 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1349
    _frozen_param1349 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1350
    _frozen_param1350 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1516
    _frozen_param1516 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1352
    _frozen_param1352 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1353
    _frozen_param1353 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1354
    _frozen_param1354 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1355
    _frozen_param1355 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1356
    _frozen_param1356 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1357
    _frozen_param1357 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1358
    _frozen_param1358 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1359
    _frozen_param1359 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1360
    _frozen_param1360 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1361
    _frozen_param1361 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1517
    _frozen_param1517 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1364
    _frozen_param1364 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1365
    _frozen_param1365 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1518
    _frozen_param1518 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1367
    _frozen_param1367 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1368
    _frozen_param1368 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1369
    _frozen_param1369 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1370
    _frozen_param1370 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1371
    _frozen_param1371 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1372
    _frozen_param1372 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1373
    _frozen_param1373 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1374
    _frozen_param1374 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1375
    _frozen_param1375 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1376
    _frozen_param1376 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1519
    _frozen_param1519 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1379
    _frozen_param1379 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1380
    _frozen_param1380 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1520
    _frozen_param1520 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1382
    _frozen_param1382 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1383
    _frozen_param1383 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1384
    _frozen_param1384 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1385
    _frozen_param1385 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1386
    _frozen_param1386 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1387
    _frozen_param1387 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1388
    _frozen_param1388 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1389
    _frozen_param1389 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1390
    _frozen_param1390 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1391
    _frozen_param1391 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1521
    _frozen_param1521 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1394
    _frozen_param1394 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1395
    _frozen_param1395 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1522
    _frozen_param1522 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1397
    _frozen_param1397 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1398
    _frozen_param1398 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1399
    _frozen_param1399 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1400
    _frozen_param1400 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1401
    _frozen_param1401 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1402
    _frozen_param1402 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1403
    _frozen_param1403 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1404
    _frozen_param1404 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1405
    _frozen_param1405 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1406
    _frozen_param1406 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1523
    _frozen_param1523 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1409
    _frozen_param1409 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1410
    _frozen_param1410 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1524
    _frozen_param1524 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1412
    _frozen_param1412 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1413
    _frozen_param1413 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1414
    _frozen_param1414 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1415
    _frozen_param1415 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1416
    _frozen_param1416 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1417
    _frozen_param1417 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1418
    _frozen_param1418 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1419
    _frozen_param1419 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1420
    _frozen_param1420 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1421
    _frozen_param1421 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1525
    _frozen_param1525 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1424
    _frozen_param1424 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1425
    _frozen_param1425 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1526
    _frozen_param1526 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1427
    _frozen_param1427 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1428
    _frozen_param1428 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1429
    _frozen_param1429 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1430
    _frozen_param1430 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1431
    _frozen_param1431 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1432
    _frozen_param1432 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1433
    _frozen_param1433 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1434
    _frozen_param1434 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1435
    _frozen_param1435 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1436
    _frozen_param1436 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1527
    _frozen_param1527 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1439
    _frozen_param1439 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1440
    _frozen_param1440 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1528
    _frozen_param1528 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1442
    _frozen_param1442 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1443
    _frozen_param1443 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1444
    _frozen_param1444 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1445
    _frozen_param1445 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1446
    _frozen_param1446 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1447
    _frozen_param1447 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1448
    _frozen_param1448 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1449
    _frozen_param1449 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1450
    _frozen_param1450 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1451
    _frozen_param1451 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1529
    _frozen_param1529 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1454
    _frozen_param1454 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1455
    _frozen_param1455 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1530
    _frozen_param1530 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1457
    _frozen_param1457 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1458
    _frozen_param1458 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1459
    _frozen_param1459 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1460
    _frozen_param1460 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1461
    _frozen_param1461 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1462
    _frozen_param1462 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1463
    _frozen_param1463 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1464
    _frozen_param1464 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1465
    _frozen_param1465 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1466
    _frozen_param1466 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1531
    _frozen_param1531 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param1469
    _frozen_param1469 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1470
    _frozen_param1470 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1532
    _frozen_param1532 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1472
    _frozen_param1472 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1473
    _frozen_param1473 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1474
    _frozen_param1474 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1475
    _frozen_param1475 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1476
    _frozen_param1476 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1477
    _frozen_param1477 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1478
    _frozen_param1478 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1479
    _frozen_param1479 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1480
    _frozen_param1480 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1481
    _frozen_param1481 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    global _frozen_param1482
    _frozen_param1482 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param1483
    _frozen_param1483 = rand_strided((512, 30522), (30522, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1484
    _frozen_param1484 = rand_strided((512, 2), (1, 512), device='cuda:0', dtype=torch.float32)
    arg1120_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg1120_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

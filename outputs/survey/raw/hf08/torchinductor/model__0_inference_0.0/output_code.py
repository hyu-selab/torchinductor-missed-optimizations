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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (50265, 768) (768, 1) 78468820d3d0
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (1026, 768) (768, 1) 78468820e390
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e510
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e3f0
_frozen_param11 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e2d0
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820edb0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820ea50
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78468820e630
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e690
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e570
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e750
_frozen_param27 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f3b0
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f470
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f650
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78468820f050
_frozen_param33 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78469dadad50
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78469d998d10
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78469d929a90
_frozen_param43 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468d945790
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93590
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93ef0
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78468820ee70
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d935f0
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d937d0
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d936b0
_frozen_param59 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93830
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93b90
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d938f0
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689d93530
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93bf0
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93dd0
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93cb0
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93e30
_frozen_param76 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f830
_frozen_param77 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689d93f50
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689d93b30
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820fe90
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820fd10
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820fdd0
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820d910
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820d730
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820d970
_frozen_param95 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78468820f9b0
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f590
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820ef30
_frozen_param99 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820f7d0
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (1026, 768) (768, 1) 784688269790
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c6b0
_frozen_param102 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de0bf0
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95370
_frozen_param111 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de0fb0
_frozen_param112 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de0d10
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b94bf0
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de1010
_frozen_param121 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b94cb0
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b94dd0
_frozen_param124 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689b94c50
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b94e90
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b94fb0
_frozen_param128 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95070
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de1610
_frozen_param137 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78469d99bd70
_frozen_param138 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96030
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b958b0
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95490
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b957f0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95af0
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78469dadbe30
_frozen_param152 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de1cd0
_frozen_param153 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95d90
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95bb0
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b969f0
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96bd0
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96db0
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b962d0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b95fd0
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de2390
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de2450
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689b96270
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689de2690
_frozen_param179 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b967b0
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b965d0
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b979b0
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97ad0
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97b30
_frozen_param192 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b970b0
_frozen_param198 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96ed0
_frozen_param199 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97050
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96f90
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689b97590
_frozen_param204 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b96c30
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b975f0
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97770
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820c8f0
_frozen_param215 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820ccb0
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820cd70
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97e30
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b976b0
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820c290
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689b97e90
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 78468820c110
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820c0b0
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820c6b0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820c410
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820db50
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820e030
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820deb0
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c290
_frozen_param250 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c050
_frozen_param251 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c110
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 78468820d670
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 784689c2c3b0
_frozen_param256 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c350
_frozen_param257 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c5f0
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 784689c2c4d0
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0308d0
_frozen_param356 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843eae6b550
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eb4d2850
_frozen_param263 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843f0702850
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eae6b2d0
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843eae6bbd0
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0eefd0
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eae6b0d0
_frozen_param269 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eae6b8d0
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eae6bed0
_frozen_param359 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843f04ad250
_frozen_param360 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ecc50
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eae6b5d0
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eae6aed0
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eae6abd0
_frozen_param361 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0eeb50
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ecb50
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec8050
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec81d0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec8350
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef350
_frozen_param364 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ef450
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec83d0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec8550
_frozen_param288 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec8650
_frozen_param365 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef050
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ef4d0
_frozen_param292 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec86d0
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec8850
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec8950
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef3d0
_frozen_param368 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ef5d0
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec89d0
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec8b50
_frozen_param369 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef650
_frozen_param302 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec8bd0
_frozen_param303 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec8d50
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec8e50
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef6d0
_frozen_param371 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ef750
_frozen_param308 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec8ed0
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9050
_frozen_param372 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef7d0
_frozen_param312 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec90d0
_frozen_param313 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec9250
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec9350
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef850
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0ef8d0
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec93d0
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9550
_frozen_param375 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef950
_frozen_param322 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec95d0
_frozen_param323 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec9750
_frozen_param324 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec9850
_frozen_param376 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0ef9d0
_frozen_param377 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efa50
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec98d0
_frozen_param329 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9a50
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0efad0
_frozen_param332 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9ad0
_frozen_param333 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaec9c50
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaec9d50
_frozen_param379 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0efb50
_frozen_param380 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efbd0
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9dd0
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9f50
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efc50
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efcd0
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaec9fd0
_frozen_param343 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaeca150
_frozen_param344 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaeca250
_frozen_param383 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 7843ea0efd50
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efdd0
_frozen_param348 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaeca2d0
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaeca450
_frozen_param385 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efe50
_frozen_param386 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 7843ea0efed0
_frozen_param352 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (1, 768) 7843eaeca4d0
_frozen_param353 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (1, 768) 7843eaeca650
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (1, 3072) 7843eaeca750


# kernel path: /workspace/work/survey/cache/at/catqsijms3u5cgjdyb6ubvywiejmoihaalj4umuwjmtsdapih7i3.py
# Topologically Sorted Source Nodes: [inputs_embeds, arange, position_ids, add, embed_pos, hidden_states, hidden_states_1], Original ATen: [aten.mul, aten.arange, aten.expand, aten.add, aten.embedding, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   arange => iota
#   embed_pos => embedding_1
#   hidden_states => add_1
#   hidden_states_1 => add_2, add_3, mul_1, mul_2, rsqrt, sub, var_mean
#   inputs_embeds => embedding
#   position_ids => expand
# Graph fragment:
#   %arg259_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg259_1]
#   %_frozen_param0 : Tensor "f32[50265, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[1026, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param2 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %_frozen_param3 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %embedding : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg259_1, 1), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%iota, [2, -1]), kwargs = {})
#   %add : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%expand, 2), kwargs = {})
#   %embedding_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %add), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %arg2_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %arg3_1), kwargs = {})
#   return %getitem_1,%buf1,%add_3
triton_per_fused_add_arange_embedding_expand_mul_native_layer_norm_0 = async_compile.triton('triton_per_fused_add_arange_embedding_expand_mul_native_layer_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_arange_embedding_expand_mul_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 497664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_arange_embedding_expand_mul_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 768
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    x3 = xindex
    r0_2 = r0_index
    x0 = (xindex % 32)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (1536 + r0_2 + 768*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 50265)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50265")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 768*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 768.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 768*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2y/c2yddkhy54mw5xofifauv6gpjx2j2uce4fsvdmgstkilejgjx3ne.py
# Topologically Sorted Source Nodes: [attn_output_4, hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_4 => add_tensor_41, view_12
#   hidden_states_4 => add_4
#   hidden_states_5 => add_5, add_6, mul_3, mul_4, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %add_3 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_3]
#   %_frozen_param11 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param11]
#   %mm_default_41 : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_41]
#   %getitem_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf12 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf12]
#   %_frozen_param12 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %_frozen_param13 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %add_tensor_41 : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_41), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_41, [2, 32, 768]), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_12), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_7), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg12_1), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg13_1), kwargs = {})
#   return %getitem_7,%buf12,%add_6
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 795648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 768
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 768.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wk/cwkyccayjnyeqzm5gufnnyve2n73rdextgo5qkfvkiuh3yg6hti5.py
# Topologically Sorted Source Nodes: [linear_4, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_6 => add_7, erf, mul_5, mul_6, mul_7
#   linear_4 => add_tensor_40, view_14
# Graph fragment:
#   %_frozen_param15 : Tensor "f32[3072][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %mm_default_40 : Tensor "f32[64, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_40]
#   %add_tensor_40 : Tensor "f32[64, 3072][3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg15_1, %mm_default_40), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_40, [2, 32, 3072]), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.5), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_6,), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %add_7), kwargs = {})
#   return %mul_7
triton_poi_fused__unsafe_view_addmm_gelu_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2371584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_2(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 3072)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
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


# kernel path: /workspace/work/survey/cache/uu/cuu5epi3kzzebbfm5qagvmkfj47qvzfzko57hxatg4sgf6zgefpr.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, position_ids_1, position_ids_2, add_15, positions, hidden_states_57, hidden_states_58], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.embedding, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_15 => add_47
#   getitem => slice_1
#   hidden_states_57 => add_48
#   hidden_states_58 => add_49, add_50, mul_46, mul_47, rsqrt_13, sub_13, var_mean_13
#   inputs_embeds_1 => embedding_2
#   position_ids_1 => iota_1
#   position_ids_2 => unsqueeze
#   positions => embedding_3
# Graph fragment:
#   %arg259_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg259_1]
#   %_frozen_param0 : Tensor "f32[50265, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param100 : Tensor "f32[1026, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param100]
#   %getitem_51 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=getitem_51]
#   %buf112 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf112]
#   %_frozen_param101 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param101]
#   %_frozen_param102 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param102]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg259_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1, 1), kwargs = {})
#   %iota_1 : Tensor "i64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 0), kwargs = {})
#   %add_47 : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze, 2), kwargs = {})
#   %embedding_3 : Tensor "f32[1, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg100_1, %add_47), kwargs = {})
#   %add_48 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding_2, %embedding_3), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_48, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_13 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_48, %getitem_51), kwargs = {})
#   %add_49 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_50, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_49,), kwargs = {})
#   %mul_46 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %mul_47 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %arg101_1), kwargs = {})
#   %add_50 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %arg102_1), kwargs = {})
#   return %getitem_51,%buf112,%add_50
triton_per_fused_add_embedding_mul_native_layer_norm_slice_unsqueeze_3 = async_compile.triton('triton_per_fused_add_embedding_mul_native_layer_norm_slice_unsqueeze_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mul_native_layer_norm_slice_unsqueeze_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 251904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mul_native_layer_norm_slice_unsqueeze_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
    r0_numel = 768
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    x0 = (xindex % 16)
    x1 = xindex // 16
    r0_2 = r0_index
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (1536 + r0_2 + 768*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 50265)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50265")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 768*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 768.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 768*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jc/cjctrdqzesm3kdf4rgud3azabtp23fdutpsrnhv2blgpbrkakb5h.py
# Topologically Sorted Source Nodes: [attn_output_34, hidden_states_61, hidden_states_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_34 => add_tensor_23, view_114
#   hidden_states_61 => add_51
#   hidden_states_62 => add_52, add_53, mul_48, mul_49, rsqrt_14, sub_14, var_mean_14
# Graph fragment:
#   %add_50 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0" = PlaceHolder[target=add_50]
#   %_frozen_param110 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param110]
#   %mm_default_23 : Tensor "f32[32, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %getitem_57 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=getitem_57]
#   %buf123 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf123]
#   %_frozen_param111 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param111]
#   %_frozen_param112 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param112]
#   %add_tensor_23 : Tensor "f32[32, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg110_1, %mm_default_23), kwargs = {})
#   %view_114 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [2, 16, 768]), kwargs = {})
#   %add_51 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_50, %view_114), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_51, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_51, %getitem_57), kwargs = {})
#   %add_52 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %mul_48 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %mul_49 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %arg111_1), kwargs = {})
#   %add_53 : Tensor "f32[2, 16, 768][12288, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %arg112_1), kwargs = {})
#   return %getitem_57,%buf123,%add_53
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 402432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
    r0_numel = 768
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 768.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/br/cbregrvl5crvcv4hclubiikpyhwwrj2urplxmtvfr3jwmbtskole.py
# Topologically Sorted Source Nodes: [linear_44, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_66 => add_57, erf_6, mul_52, mul_53, mul_54
#   linear_44 => add_tensor_21, view_129
# Graph fragment:
#   %_frozen_param124 : Tensor "f32[3072][1]cuda:0" = PlaceHolder[target=_frozen_param124]
#   %mm_default_21 : Tensor "f32[32, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %add_tensor_21 : Tensor "f32[32, 3072][3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg124_1, %mm_default_21), kwargs = {})
#   %view_129 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [2, 16, 3072]), kwargs = {})
#   %mul_52 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_129, 0.5), kwargs = {})
#   %mul_53 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_129, 0.7071067811865476), kwargs = {})
#   %erf_6 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_53,), kwargs = {})
#   %add_57 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_6, 1), kwargs = {})
#   %mul_54 : Tensor "f32[2, 16, 3072][49152, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %add_57), kwargs = {})
#   return %mul_54
triton_poi_fused__unsafe_view_addmm_gelu_5 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1191936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_5(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 3072)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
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
        arg259_1, = args
        args.clear()
        assert_size_stride(arg259_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg259_1 = copy_if_misaligned(arg259_1)
            buf3 = empty_strided_cuda((2, 32, 768), (24576, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, arange, position_ids, add, embed_pos, hidden_states, hidden_states_1], Original ATen: [aten.mul, aten.arange, aten.expand, aten.add, aten.embedding, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_arange_embedding_expand_mul_native_layer_norm_0.run(arg259_1, _frozen_param0, _frozen_param1, _frozen_param2, _frozen_param3, buf3, 64, 768, stream=raw_stream0)
            buf4 = empty_strided_cuda((64, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param355, reinterpret_tensor(buf3, (64, 768), (768, 1), 0), _frozen_param356, alpha=1, beta=1, out=buf4)
            # Topologically Sorted Source Nodes: [linear, view, query_states, key_states, view_1, key_states_1, value_states, view_2, value_states_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf6 = buf5[0]
            assert_tensor_metadata(buf6, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf6, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf5
            buf10 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, attn_output_4], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf6, (64, 768), (768, 1), 0), _frozen_param262, out=buf10)
            del buf6
            buf14 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [attn_output_4, hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf14, _frozen_param11, buf10, _frozen_param12, _frozen_param13, 64, 768, stream=raw_stream0)
            buf15 = empty_strided_cuda((64, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf14, (64, 768), (768, 1), 0), _frozen_param263, out=buf15)
            buf16 = reinterpret_tensor(buf15, (2, 32, 3072), (98304, 3072, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [linear_4, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf16, _frozen_param15, 196608, stream=raw_stream0)
            buf17 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [linear_4, hidden_states_6, hidden_states_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf16, (64, 3072), (3072, 1), 0), _frozen_param264, out=buf17)
            buf21 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_10, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf21, _frozen_param17, buf17, _frozen_param18, _frozen_param19, 64, 768, stream=raw_stream0)
            buf22 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [linear_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param357, reinterpret_tensor(buf21, (64, 768), (768, 1), 0), _frozen_param358, alpha=1, beta=1, out=buf22)
            # Topologically Sorted Source Nodes: [linear_6, view_3, query_states_1, key_states_2, view_4, key_states_3, value_states_2, view_5, value_states_3, attn_output_5], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf23 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf22, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf22, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf22, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf24 = buf23[0]
            assert_tensor_metadata(buf24, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf24, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf23
            buf28 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, attn_output_9], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf24, (64, 768), (768, 1), 0), _frozen_param268, out=buf28)
            del buf24
            buf32 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [attn_output_9, hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf32, _frozen_param27, buf28, _frozen_param28, _frozen_param29, 64, 768, stream=raw_stream0)
            buf33 = reinterpret_tensor(buf16, (64, 3072), (3072, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [linear_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf32, (64, 768), (768, 1), 0), _frozen_param269, out=buf33)
            buf34 = reinterpret_tensor(buf33, (2, 32, 3072), (98304, 3072, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [linear_10, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf34, _frozen_param31, 196608, stream=raw_stream0)
            buf35 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [linear_10, hidden_states_15, hidden_states_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf34, (64, 3072), (3072, 1), 0), _frozen_param270, out=buf35)
            buf39 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_19, hidden_states_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf39, _frozen_param33, buf35, _frozen_param34, _frozen_param35, 64, 768, stream=raw_stream0)
            buf40 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param359, reinterpret_tensor(buf39, (64, 768), (768, 1), 0), _frozen_param360, alpha=1, beta=1, out=buf40)
            # Topologically Sorted Source Nodes: [linear_12, view_6, query_states_2, key_states_4, view_7, key_states_5, value_states_4, view_8, value_states_5, attn_output_10], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf41 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf40, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf40, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf40, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf42 = buf41[0]
            assert_tensor_metadata(buf42, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf42, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf41
            buf46 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, attn_output_14], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf42, (64, 768), (768, 1), 0), _frozen_param274, out=buf46)
            del buf42
            buf50 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [attn_output_14, hidden_states_22, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf50, _frozen_param43, buf46, _frozen_param44, _frozen_param45, 64, 768, stream=raw_stream0)
            buf51 = reinterpret_tensor(buf34, (64, 3072), (3072, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [linear_16], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf50, (64, 768), (768, 1), 0), _frozen_param275, out=buf51)
            buf52 = reinterpret_tensor(buf51, (2, 32, 3072), (98304, 3072, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [linear_16, hidden_states_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf52, _frozen_param47, 196608, stream=raw_stream0)
            buf53 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [linear_16, hidden_states_24, hidden_states_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf52, (64, 3072), (3072, 1), 0), _frozen_param276, out=buf53)
            buf57 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf57, _frozen_param49, buf53, _frozen_param50, _frozen_param51, 64, 768, stream=raw_stream0)
            buf58 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param361, reinterpret_tensor(buf57, (64, 768), (768, 1), 0), _frozen_param362, alpha=1, beta=1, out=buf58)
            # Topologically Sorted Source Nodes: [linear_18, view_9, query_states_3, key_states_6, view_10, key_states_7, value_states_6, view_11, value_states_7, attn_output_15], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf59 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf58, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf58, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf58, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf60 = buf59[0]
            assert_tensor_metadata(buf60, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf60, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf59
            buf64 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, attn_output_19], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf60, (64, 768), (768, 1), 0), _frozen_param280, out=buf64)
            del buf60
            buf68 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [attn_output_19, hidden_states_31, hidden_states_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf68, _frozen_param59, buf64, _frozen_param60, _frozen_param61, 64, 768, stream=raw_stream0)
            buf69 = reinterpret_tensor(buf52, (64, 3072), (3072, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [linear_22], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf68, (64, 768), (768, 1), 0), _frozen_param281, out=buf69)
            buf70 = reinterpret_tensor(buf69, (2, 32, 3072), (98304, 3072, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [linear_22, hidden_states_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf70, _frozen_param63, 196608, stream=raw_stream0)
            buf71 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [linear_22, hidden_states_33, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf70, (64, 3072), (3072, 1), 0), _frozen_param282, out=buf71)
            buf75 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf75, _frozen_param65, buf71, _frozen_param66, _frozen_param67, 64, 768, stream=raw_stream0)
            buf76 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param363, reinterpret_tensor(buf75, (64, 768), (768, 1), 0), _frozen_param364, alpha=1, beta=1, out=buf76)
            # Topologically Sorted Source Nodes: [linear_24, view_12, query_states_4, key_states_8, view_13, key_states_9, value_states_8, view_14, value_states_9, attn_output_20], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf77 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf76, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf76, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf76, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf78 = buf77[0]
            assert_tensor_metadata(buf78, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf78, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf77
            buf82 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, attn_output_24], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf78, (64, 768), (768, 1), 0), _frozen_param286, out=buf82)
            del buf78
            buf86 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [attn_output_24, hidden_states_40, hidden_states_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf86, _frozen_param75, buf82, _frozen_param76, _frozen_param77, 64, 768, stream=raw_stream0)
            buf87 = reinterpret_tensor(buf70, (64, 3072), (3072, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [linear_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf86, (64, 768), (768, 1), 0), _frozen_param287, out=buf87)
            buf88 = reinterpret_tensor(buf87, (2, 32, 3072), (98304, 3072, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [linear_28, hidden_states_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf88, _frozen_param79, 196608, stream=raw_stream0)
            buf89 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [linear_28, hidden_states_42, hidden_states_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf88, (64, 3072), (3072, 1), 0), _frozen_param288, out=buf89)
            buf93 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_46, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf93, _frozen_param81, buf89, _frozen_param82, _frozen_param83, 64, 768, stream=raw_stream0)
            buf94 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [linear_30], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param365, reinterpret_tensor(buf93, (64, 768), (768, 1), 0), _frozen_param366, alpha=1, beta=1, out=buf94)
            # Topologically Sorted Source Nodes: [linear_30, view_15, query_states_5, key_states_10, view_16, key_states_11, value_states_10, view_17, value_states_11, attn_output_25], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf95 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf94, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf94, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf94, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            buf96 = buf95[0]
            assert_tensor_metadata(buf96, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf96, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf95
            buf100 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, attn_output_29], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf96, (64, 768), (768, 1), 0), _frozen_param292, out=buf100)
            del buf96
            buf104 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [attn_output_29, hidden_states_49, hidden_states_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf104, _frozen_param91, buf100, _frozen_param92, _frozen_param93, 64, 768, stream=raw_stream0)
            buf105 = reinterpret_tensor(buf88, (64, 3072), (3072, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [linear_34], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf104, (64, 768), (768, 1), 0), _frozen_param293, out=buf105)
            buf106 = reinterpret_tensor(buf105, (2, 32, 3072), (98304, 3072, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [linear_34, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_2.run(buf106, _frozen_param95, 196608, stream=raw_stream0)
            buf107 = buf100; del buf100  # reuse
            # Topologically Sorted Source Nodes: [linear_34, hidden_states_51, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf106, (64, 3072), (3072, 1), 0), _frozen_param294, out=buf107)
            del buf106
            buf125 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, hidden_states_55, hidden_states_56], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf125, _frozen_param97, buf107, _frozen_param98, _frozen_param99, 64, 768, stream=raw_stream0)
            del buf107
            buf114 = empty_strided_cuda((2, 16, 768), (12288, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, position_ids_1, position_ids_2, add_15, positions, hidden_states_57, hidden_states_58], Original ATen: [aten.slice, aten.mul, aten.add, aten.unsqueeze, aten.embedding, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mul_native_layer_norm_slice_unsqueeze_3.run(arg259_1, _frozen_param0, _frozen_param100, _frozen_param101, _frozen_param102, buf114, 32, 768, stream=raw_stream0)
            del arg259_1
            buf115 = empty_strided_cuda((32, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param367, reinterpret_tensor(buf114, (32, 768), (768, 1), 0), _frozen_param368, alpha=1, beta=1, out=buf115)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, key_states_12, view_19, key_states_13, value_states_12, view_20, value_states_13, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf116 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf115, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf115, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf115, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf115
            buf117 = buf116[0]
            assert_tensor_metadata(buf117, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf117, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf116
            buf121 = empty_strided_cuda((32, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, attn_output_34], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf117, (32, 768), (768, 1), 0), _frozen_param298, out=buf121)
            del buf117
            buf130 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [attn_output_34, hidden_states_61, hidden_states_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf130, _frozen_param110, buf121, _frozen_param111, _frozen_param112, 32, 768, stream=raw_stream0)
            buf126 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, hidden_states_55, hidden_states_56, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param378, reinterpret_tensor(buf125, (64, 768), (768, 1), 0), _frozen_param381, alpha=1, beta=1, out=buf126)
            buf127 = empty_strided_cuda((64, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_53, hidden_states_55, hidden_states_56, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param375, reinterpret_tensor(buf125, (64, 768), (768, 1), 0), _frozen_param382, alpha=1, beta=1, out=buf127)
            buf128 = empty_strided_cuda((64, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_53, hidden_states_55, hidden_states_56, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param372, reinterpret_tensor(buf125, (64, 768), (768, 1), 0), _frozen_param385, alpha=1, beta=1, out=buf128)
            buf129 = empty_strided_cuda((64, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_53, hidden_states_55, hidden_states_56, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param369, reinterpret_tensor(buf125, (64, 768), (768, 1), 0), _frozen_param386, alpha=1, beta=1, out=buf129)
            del buf125
            buf131 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param114, reinterpret_tensor(buf130, (32, 768), (768, 1), 0), _frozen_param299, alpha=1, beta=1, out=buf131)
            # Topologically Sorted Source Nodes: [linear_40, view_21, query_states_7, key_states_14, view_22, key_states_15, value_states_14, view_23, value_states_15, attn_output_35], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf132 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf131, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf129, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf129, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), None, False, scale=0.125)
            buf133 = buf132[0]
            assert_tensor_metadata(buf133, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf133, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf132
            buf137 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, attn_output_39], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf133, (32, 768), (768, 1), 0), _frozen_param302, out=buf137)
            del buf133
            buf141 = buf130; del buf130  # reuse
            # Topologically Sorted Source Nodes: [attn_output_39, hidden_states_64, hidden_states_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf141, _frozen_param120, buf137, _frozen_param121, _frozen_param122, 32, 768, stream=raw_stream0)
            del buf137
            buf142 = empty_strided_cuda((32, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf141, (32, 768), (768, 1), 0), _frozen_param303, out=buf142)
            buf143 = reinterpret_tensor(buf142, (2, 16, 3072), (49152, 3072, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [linear_44, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf143, _frozen_param124, 98304, stream=raw_stream0)
            buf144 = empty_strided_cuda((32, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_44, hidden_states_66, hidden_states_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf143, (32, 3072), (3072, 1), 0), _frozen_param304, out=buf144)
            del buf143
            buf148 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_70, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf148, _frozen_param126, buf144, _frozen_param127, _frozen_param128, 32, 768, stream=raw_stream0)
            buf149 = empty_strided_cuda((32, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param370, reinterpret_tensor(buf148, (32, 768), (768, 1), 0), _frozen_param371, alpha=1, beta=1, out=buf149)
            # Topologically Sorted Source Nodes: [linear_46, view_24, query_states_8, key_states_16, view_25, key_states_17, value_states_16, view_26, value_states_17, attn_output_40], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf150 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf149, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf149, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf149, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf149
            buf151 = buf150[0]
            assert_tensor_metadata(buf151, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf151, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf150
            buf155 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, attn_output_44], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf151, (32, 768), (768, 1), 0), _frozen_param308, out=buf155)
            del buf151
            buf159 = buf148; del buf148  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, hidden_states_73, hidden_states_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf159, _frozen_param136, buf155, _frozen_param137, _frozen_param138, 32, 768, stream=raw_stream0)
            buf160 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [linear_50], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param140, reinterpret_tensor(buf159, (32, 768), (768, 1), 0), _frozen_param309, alpha=1, beta=1, out=buf160)
            # Topologically Sorted Source Nodes: [linear_50, view_27, query_states_9, key_states_18, view_28, key_states_19, value_states_18, view_29, value_states_19, attn_output_45], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf161 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf160, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf128, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf128, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), None, False, scale=0.125)
            buf162 = buf161[0]
            assert_tensor_metadata(buf162, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf162, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf161
            buf166 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, attn_output_49], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf162, (32, 768), (768, 1), 0), _frozen_param312, out=buf166)
            del buf162
            buf170 = buf159; del buf159  # reuse
            # Topologically Sorted Source Nodes: [attn_output_49, hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf170, _frozen_param146, buf166, _frozen_param147, _frozen_param148, 32, 768, stream=raw_stream0)
            del buf166
            buf171 = empty_strided_cuda((32, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf170, (32, 768), (768, 1), 0), _frozen_param313, out=buf171)
            buf172 = reinterpret_tensor(buf171, (2, 16, 3072), (49152, 3072, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [linear_54, hidden_states_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf172, _frozen_param150, 98304, stream=raw_stream0)
            buf173 = empty_strided_cuda((32, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54, hidden_states_78, hidden_states_80], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf172, (32, 3072), (3072, 1), 0), _frozen_param314, out=buf173)
            del buf172
            buf177 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, hidden_states_82, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf177, _frozen_param152, buf173, _frozen_param153, _frozen_param154, 32, 768, stream=raw_stream0)
            buf178 = empty_strided_cuda((32, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_56], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param373, reinterpret_tensor(buf177, (32, 768), (768, 1), 0), _frozen_param374, alpha=1, beta=1, out=buf178)
            # Topologically Sorted Source Nodes: [linear_56, view_30, query_states_10, key_states_20, view_31, key_states_21, value_states_20, view_32, value_states_21, attn_output_50], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf179 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf178, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf178, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf178, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf178
            buf180 = buf179[0]
            assert_tensor_metadata(buf180, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf180, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf179
            buf184 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, attn_output_54], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf180, (32, 768), (768, 1), 0), _frozen_param318, out=buf184)
            del buf180
            buf188 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [attn_output_54, hidden_states_85, hidden_states_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf188, _frozen_param162, buf184, _frozen_param163, _frozen_param164, 32, 768, stream=raw_stream0)
            buf189 = buf184; del buf184  # reuse
            # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param166, reinterpret_tensor(buf188, (32, 768), (768, 1), 0), _frozen_param319, alpha=1, beta=1, out=buf189)
            # Topologically Sorted Source Nodes: [linear_60, view_33, query_states_11, key_states_22, view_34, key_states_23, value_states_22, view_35, value_states_23, attn_output_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf190 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf189, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf127, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf127, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), None, False, scale=0.125)
            buf191 = buf190[0]
            assert_tensor_metadata(buf191, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf191, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf190
            buf195 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, attn_output_59], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf191, (32, 768), (768, 1), 0), _frozen_param322, out=buf195)
            del buf191
            buf199 = buf188; del buf188  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, hidden_states_88, hidden_states_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf199, _frozen_param172, buf195, _frozen_param173, _frozen_param174, 32, 768, stream=raw_stream0)
            del buf195
            buf200 = empty_strided_cuda((32, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf199, (32, 768), (768, 1), 0), _frozen_param323, out=buf200)
            buf201 = reinterpret_tensor(buf200, (2, 16, 3072), (49152, 3072, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [linear_64, hidden_states_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf201, _frozen_param176, 98304, stream=raw_stream0)
            buf202 = empty_strided_cuda((32, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_64, hidden_states_90, hidden_states_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf201, (32, 3072), (3072, 1), 0), _frozen_param324, out=buf202)
            del buf201
            buf206 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_94, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf206, _frozen_param178, buf202, _frozen_param179, _frozen_param180, 32, 768, stream=raw_stream0)
            buf207 = empty_strided_cuda((32, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_66], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param376, reinterpret_tensor(buf206, (32, 768), (768, 1), 0), _frozen_param377, alpha=1, beta=1, out=buf207)
            # Topologically Sorted Source Nodes: [linear_66, view_36, query_states_12, key_states_24, view_37, key_states_25, value_states_24, view_38, value_states_25, attn_output_60], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf208 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf207, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf207, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf207, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf207
            buf209 = buf208[0]
            assert_tensor_metadata(buf209, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf209, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf208
            buf213 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_25, attn_output_64], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf209, (32, 768), (768, 1), 0), _frozen_param328, out=buf213)
            del buf209
            buf217 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [attn_output_64, hidden_states_97, hidden_states_98], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf217, _frozen_param188, buf213, _frozen_param189, _frozen_param190, 32, 768, stream=raw_stream0)
            buf218 = buf213; del buf213  # reuse
            # Topologically Sorted Source Nodes: [linear_70], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param192, reinterpret_tensor(buf217, (32, 768), (768, 1), 0), _frozen_param329, alpha=1, beta=1, out=buf218)
            # Topologically Sorted Source Nodes: [linear_70, view_39, query_states_13, key_states_26, view_40, key_states_27, value_states_26, view_41, value_states_27, attn_output_65], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf219 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf218, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf126, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf126, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), None, False, scale=0.125)
            buf220 = buf219[0]
            assert_tensor_metadata(buf220, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf220, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf219
            buf224 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_27, attn_output_69], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf220, (32, 768), (768, 1), 0), _frozen_param332, out=buf224)
            del buf220
            buf228 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [attn_output_69, hidden_states_100, hidden_states_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf228, _frozen_param198, buf224, _frozen_param199, _frozen_param200, 32, 768, stream=raw_stream0)
            del buf224
            buf229 = empty_strided_cuda((32, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf228, (32, 768), (768, 1), 0), _frozen_param333, out=buf229)
            buf230 = reinterpret_tensor(buf229, (2, 16, 3072), (49152, 3072, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [linear_74, hidden_states_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf230, _frozen_param202, 98304, stream=raw_stream0)
            buf231 = empty_strided_cuda((32, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_74, hidden_states_102, hidden_states_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf230, (32, 3072), (3072, 1), 0), _frozen_param334, out=buf231)
            del buf230
            buf235 = buf228; del buf228  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104, hidden_states_106, hidden_states_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf235, _frozen_param204, buf231, _frozen_param205, _frozen_param206, 32, 768, stream=raw_stream0)
            buf236 = empty_strided_cuda((32, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param379, reinterpret_tensor(buf235, (32, 768), (768, 1), 0), _frozen_param380, alpha=1, beta=1, out=buf236)
            # Topologically Sorted Source Nodes: [linear_76, view_42, query_states_14, key_states_28, view_43, key_states_29, value_states_28, view_44, value_states_29, attn_output_70], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf237 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf236, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf236, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf236, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            buf238 = buf237[0]
            assert_tensor_metadata(buf238, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf238, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf237
            buf242 = buf231; del buf231  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_29, attn_output_74], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf238, (32, 768), (768, 1), 0), _frozen_param338, out=buf242)
            del buf238
            buf246 = buf235; del buf235  # reuse
            # Topologically Sorted Source Nodes: [attn_output_74, hidden_states_109, hidden_states_110], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf246, _frozen_param214, buf242, _frozen_param215, _frozen_param216, 32, 768, stream=raw_stream0)
            buf247 = buf242; del buf242  # reuse
            # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param218, reinterpret_tensor(buf246, (32, 768), (768, 1), 0), _frozen_param339, alpha=1, beta=1, out=buf247)
            # Topologically Sorted Source Nodes: [linear_80, view_45, query_states_15, key_states_30, view_46, key_states_31, value_states_30, view_47, value_states_31, attn_output_75], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf248 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf247, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf126, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf127, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            del buf126
            del buf127
            buf249 = buf248[0]
            assert_tensor_metadata(buf249, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf249, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf248
            buf253 = buf247; del buf247  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_31, attn_output_79], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf249, (32, 768), (768, 1), 0), _frozen_param342, out=buf253)
            del buf249
            buf257 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [attn_output_79, hidden_states_112, hidden_states_113], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf257, _frozen_param224, buf253, _frozen_param225, _frozen_param226, 32, 768, stream=raw_stream0)
            buf258 = empty_strided_cuda((32, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf257, (32, 768), (768, 1), 0), _frozen_param343, out=buf258)
            buf259 = reinterpret_tensor(buf258, (2, 16, 3072), (49152, 3072, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [linear_84, hidden_states_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf259, _frozen_param228, 98304, stream=raw_stream0)
            buf260 = buf253; del buf253  # reuse
            # Topologically Sorted Source Nodes: [linear_84, hidden_states_114, hidden_states_116], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf259, (32, 3072), (3072, 1), 0), _frozen_param344, out=buf260)
            buf264 = buf257; del buf257  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116, hidden_states_118, hidden_states_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf264, _frozen_param230, buf260, _frozen_param231, _frozen_param232, 32, 768, stream=raw_stream0)
            buf265 = buf236; del buf236  # reuse
            # Topologically Sorted Source Nodes: [linear_86], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param383, reinterpret_tensor(buf264, (32, 768), (768, 1), 0), _frozen_param384, alpha=1, beta=1, out=buf265)
            # Topologically Sorted Source Nodes: [linear_86, view_48, query_states_16, key_states_32, view_49, key_states_33, value_states_32, view_50, value_states_33, attn_output_80], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf266 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf265, (2, 12, 16, 64), (36864, 64, 2304, 1), 768), reinterpret_tensor(buf265, (2, 12, 16, 64), (36864, 64, 2304, 1), 1536), reinterpret_tensor(buf265, (2, 12, 16, 64), (36864, 64, 2304, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf265
            buf267 = buf266[0]
            assert_tensor_metadata(buf267, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf267, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf266
            buf271 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_33, attn_output_84], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf267, (32, 768), (768, 1), 0), _frozen_param348, out=buf271)
            del buf267
            buf275 = buf264; del buf264  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, hidden_states_121, hidden_states_122], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf275, _frozen_param240, buf271, _frozen_param241, _frozen_param242, 32, 768, stream=raw_stream0)
            buf276 = buf271; del buf271  # reuse
            # Topologically Sorted Source Nodes: [linear_90], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param244, reinterpret_tensor(buf275, (32, 768), (768, 1), 0), _frozen_param349, alpha=1, beta=1, out=buf276)
            # Topologically Sorted Source Nodes: [linear_90, view_51, query_states_17, key_states_34, view_52, key_states_35, value_states_34, view_53, value_states_35, attn_output_85], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf277 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf276, (2, 12, 16, 64), (12288, 64, 768, 1), 0), reinterpret_tensor(buf128, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf129, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), None, False, scale=0.125)
            del buf128
            del buf129
            buf278 = buf277[0]
            assert_tensor_metadata(buf278, (2, 12, 16, 64), (12288, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf278, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf277
            buf282 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_35, attn_output_89], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf278, (32, 768), (768, 1), 0), _frozen_param352, out=buf282)
            del buf278
            buf286 = buf275; del buf275  # reuse
            # Topologically Sorted Source Nodes: [attn_output_89, hidden_states_124, hidden_states_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf286, _frozen_param250, buf282, _frozen_param251, _frozen_param252, 32, 768, stream=raw_stream0)
            buf287 = reinterpret_tensor(buf259, (32, 3072), (3072, 1), 0); del buf259  # reuse
            # Topologically Sorted Source Nodes: [linear_94], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf286, (32, 768), (768, 1), 0), _frozen_param353, out=buf287)
            buf288 = reinterpret_tensor(buf287, (2, 16, 3072), (49152, 3072, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [linear_94, hidden_states_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_5.run(buf288, _frozen_param254, 98304, stream=raw_stream0)
            buf289 = buf282; del buf282  # reuse
            # Topologically Sorted Source Nodes: [linear_94, hidden_states_126, hidden_states_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf288, (32, 3072), (3072, 1), 0), _frozen_param354, out=buf289)
            del buf288
            buf293 = buf286; del buf286  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128, hidden_states_130, hidden_states_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf293, _frozen_param256, buf289, _frozen_param257, _frozen_param258, 32, 768, stream=raw_stream0)
            del buf289
        return (buf293, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((50265, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((1026, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param3
    _frozen_param3 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param11
    _frozen_param11 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param17
    _frozen_param17 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param27
    _frozen_param27 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param33
    _frozen_param33 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param43
    _frozen_param43 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param59
    _frozen_param59 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param65
    _frozen_param65 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param76
    _frozen_param76 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param77
    _frozen_param77 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param83
    _frozen_param83 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param95
    _frozen_param95 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param99
    _frozen_param99 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((1026, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param102
    _frozen_param102 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param111
    _frozen_param111 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param112
    _frozen_param112 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param120
    _frozen_param120 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param121
    _frozen_param121 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param122
    _frozen_param122 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param124
    _frozen_param124 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param128
    _frozen_param128 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param137
    _frozen_param137 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param138
    _frozen_param138 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param147
    _frozen_param147 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param152
    _frozen_param152 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param153
    _frozen_param153 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param154
    _frozen_param154 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param173
    _frozen_param173 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param179
    _frozen_param179 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param189
    _frozen_param189 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param192
    _frozen_param192 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param198
    _frozen_param198 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param199
    _frozen_param199 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param200
    _frozen_param200 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param204
    _frozen_param204 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param205
    _frozen_param205 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param215
    _frozen_param215 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param216
    _frozen_param216 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param225
    _frozen_param225 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param241
    _frozen_param241 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param250
    _frozen_param250 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param251
    _frozen_param251 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param256
    _frozen_param256 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param257
    _frozen_param257 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param355
    _frozen_param355 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param356
    _frozen_param356 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param263
    _frozen_param263 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param357
    _frozen_param357 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param358
    _frozen_param358 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param269
    _frozen_param269 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param270
    _frozen_param270 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param359
    _frozen_param359 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param360
    _frozen_param360 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param275
    _frozen_param275 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param361
    _frozen_param361 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param362
    _frozen_param362 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param281
    _frozen_param281 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param364
    _frozen_param364 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param287
    _frozen_param287 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param288
    _frozen_param288 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param365
    _frozen_param365 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param366
    _frozen_param366 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param292
    _frozen_param292 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param367
    _frozen_param367 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param368
    _frozen_param368 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param369
    _frozen_param369 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param302
    _frozen_param302 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param303
    _frozen_param303 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param371
    _frozen_param371 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param308
    _frozen_param308 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param309
    _frozen_param309 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param372
    _frozen_param372 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param312
    _frozen_param312 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param313
    _frozen_param313 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param373
    _frozen_param373 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param319
    _frozen_param319 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param375
    _frozen_param375 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param322
    _frozen_param322 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param323
    _frozen_param323 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param324
    _frozen_param324 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param376
    _frozen_param376 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param377
    _frozen_param377 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param329
    _frozen_param329 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param378
    _frozen_param378 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param332
    _frozen_param332 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param333
    _frozen_param333 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param334
    _frozen_param334 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param379
    _frozen_param379 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param380
    _frozen_param380 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param382
    _frozen_param382 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param342
    _frozen_param342 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param343
    _frozen_param343 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param344
    _frozen_param344 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    global _frozen_param383
    _frozen_param383 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param384
    _frozen_param384 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param348
    _frozen_param348 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param385
    _frozen_param385 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param386
    _frozen_param386 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param352
    _frozen_param352 = rand_strided((768, 768), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param353
    _frozen_param353 = rand_strided((768, 3072), (1, 768), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((3072, 768), (1, 3072), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg259_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

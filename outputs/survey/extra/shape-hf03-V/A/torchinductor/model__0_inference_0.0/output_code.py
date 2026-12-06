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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (30522, 128) (128, 1) 7a09f8e67ef0
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f8e66ab0
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f8d55a90
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e66810
_frozen_param11 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f8e658b0
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f8e654f0
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f8e652b0
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f8e66ed0
_frozen_param21 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e66750
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e66210
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e66450
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f8e64b30
_frozen_param27 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e644d0
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a0a0cd7f110
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e64830
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09fcc52150
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09fcc4ee10
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09fcc4ee70
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09fcc4f110
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e67d70
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f170
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f8e67f50
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09fcc4ed50
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f350
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f3b0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f1d0
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a0a0cdd06b0
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09fcc4f590
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09fcc4f5f0
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09fcc4f950
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f290
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f9b0
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a0a0cd7cbf0
_frozen_param71 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a0a0cdd0d10
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4fb30
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4fb90
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4fa10
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09fcc4fcb0
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09fcc4fe30
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09fcc4fe90
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f90741d0
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a0a0cdd07d0
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074230
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4f650
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09fcc4fd70
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074410
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074470
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074290
_frozen_param103 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f9074590
_frozen_param104 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f9074710
_frozen_param107 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f9074770
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9074a70
_frozen_param113 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074350
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074ad0
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09fcc4fef0
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f9074650
_frozen_param119 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074cb0
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074d10
_frozen_param121 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074b30
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f9074e30
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f9074fb0
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f9075010
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9075310
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9074bf0
_frozen_param137 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075370
_frozen_param138 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90747d0
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f9074ef0
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075550
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90755b0
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90753d0
_frozen_param149 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f90756d0
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f9075850
_frozen_param153 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f90758b0
_frozen_param155 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9075bb0
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075490
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075c10
_frozen_param161 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075070
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f9075790
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075df0
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075e50
_frozen_param167 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075c70
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a0a0cd7e690
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f9076030
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f9076090
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9076390
_frozen_param182 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075d30
_frozen_param183 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90763f0
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9075910
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a0a0cd7e510
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90765d0
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076630
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076450
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f9076750
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f90768d0
_frozen_param199 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f9076930
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9076c30
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076510
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076c90
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90760f0
_frozen_param209 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f9076810
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076e70
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076ed0
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076cf0
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f9076ff0
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f9077170
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f90771d0
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9077470
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076db0
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90774d0
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9076990
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f90770b0
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90776b0
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077710
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077530
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f9077830
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f90779b0
_frozen_param245 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f9077a10
_frozen_param247 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f9077d10
_frozen_param251 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90775f0
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077d70
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077230
_frozen_param255 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f90778f0
_frozen_param257 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077f50
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077fb0
_frozen_param259 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077dd0
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 7a09f90e4110
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 7a09f90e4290
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a09f90e42f0
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 7a09f90e45f0
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077e90
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90e4650
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f9077a70
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 7a09f90e41d0
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90e4830
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90e4890
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7a09f90e46b0
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (1, 48, 128) (6144, 128, 1) 7a075ff6dfd0
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (1, 48, 128) (6144, 128, 1) 7a075ff6ebd0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (128, 256) (256, 1) 7a076d19c950
_frozen_param396 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f765c50
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1750
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075ff6eed0
_frozen_param291 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075ff6e3d0
_frozen_param397 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f767350
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075ff6ec50
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075ff6e150
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075ff6f150
_frozen_param398 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a04d0
_frozen_param385 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1250
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075ff6f450
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075ff6f4d0
_frozen_param399 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0450
_frozen_param301 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075ff6f350
_frozen_param302 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075ff6f5d0
_frozen_param303 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075ff6f6d0
_frozen_param400 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f8a53d0
_frozen_param386 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd10d0
_frozen_param306 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075ff6f850
_frozen_param307 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075ff6f8d0
_frozen_param401 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0650
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075ff6f750
_frozen_param310 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075ff6f9d0
_frozen_param311 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075ff6fad0
_frozen_param402 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a05d0
_frozen_param387 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1bd0
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075ff6fc50
_frozen_param315 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075ff6fcd0
_frozen_param403 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0750
_frozen_param317 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075ff6fb50
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075ff6fdd0
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075ff6fed0
_frozen_param404 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a06d0
_frozen_param388 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1c50
_frozen_param322 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb80d0
_frozen_param323 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb8150
_frozen_param405 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0850
_frozen_param325 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075ff6ff50
_frozen_param326 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb8250
_frozen_param327 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb8350
_frozen_param406 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a07d0
_frozen_param389 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1a50
_frozen_param330 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb84d0
_frozen_param331 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb8550
_frozen_param407 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0950
_frozen_param333 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb83d0
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb8650
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb8750
_frozen_param408 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a08d0
_frozen_param390 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd01d0
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb88d0
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb8950
_frozen_param409 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0a50
_frozen_param341 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb87d0
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb8a50
_frozen_param343 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb8b50
_frozen_param410 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a09d0
_frozen_param391 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd0950
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb8cd0
_frozen_param347 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb8d50
_frozen_param411 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0b50
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb8bd0
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb8e50
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb8f50
_frozen_param412 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a0ad0
_frozen_param392 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1b50
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb90d0
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb9150
_frozen_param413 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0c50
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb8fd0
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb9250
_frozen_param359 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb9350
_frozen_param414 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a0bd0
_frozen_param393 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1550
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb94d0
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb9550
_frozen_param415 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0d50
_frozen_param365 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb93d0
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb9650
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb9750
_frozen_param416 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a0cd0
_frozen_param394 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1e50
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb98d0
_frozen_param371 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb9950
_frozen_param417 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0e50
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb97d0
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb9a50
_frozen_param375 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb9b50
_frozen_param418 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7a075f7a0dd0
_frozen_param395 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7a075fdd1ed0
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7a075fdb9cd0
_frozen_param379 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7a075fdb9d50
_frozen_param419 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7a075f7a0f50
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7a075fdb9bd0
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7a075fdb9e50
_frozen_param383 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7a075fdb9f50


# kernel path: /workspace/work/survey/cache/nt/cnt62sbv3ps2hsustdnhw3uhbjqa7zyphystsvtm6ggnxbztz52y.py
# Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   embeddings => add_1
#   embeddings_1 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   inputs_embeds => embedding
# Graph fragment:
#   %arg285_1 : Tensor "i64[1, 48][48, 1]cuda:0" = PlaceHolder[target=arg285_1]
#   %_frozen_param0 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param285 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param285]
#   %_frozen_param286 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param286]
#   %getitem_1 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param3 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %_frozen_param4 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %embedding : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg285_1, 0), kwargs = {})
#   %add : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_2 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   return %getitem_1,%buf1,%add_3
triton_per_fused_add_embedding_native_layer_norm_0 = async_compile.triton('triton_per_fused_add_embedding_native_layer_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 384, 'r0_': 99328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 30522")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 128*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 128.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-12, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp32, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bc/cbcxzvhgkt7wh7ppurasuphdwdfrnje7kdiwcghiztwrmstzal4i.py
# Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attention_mask => full_default
#   attention_mask_1 => expand_1
#   attention_probs => div_2, exp_default_23, sub_tensor_23
#   attention_scores => view_26
#   attention_scores_1 => div_1
#   attention_scores_2 => add_10
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_6 => index
#   kv_indices => unsqueeze_8
#   mask => full_default_3, where
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   result => full_default_1
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   zeros => full_default_2
# Graph fragment:
#   %bmm_1 : Tensor "f32[2, 48, 48][2304, 48, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %getitem_132 : Tensor "f32[1, 2, 48, 1][96, 48, 1, 96]cuda:0" = PlaceHolder[target=getitem_132]
#   %getitem_133 : Tensor "f32[1, 2, 48, 1][96, 48, 1, 96]cuda:0" = PlaceHolder[target=getitem_133]
#   %view_26 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1, 2, 48, 48]), kwargs = {})
#   %div_1 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_26, 8.0), kwargs = {})
#   %full_default_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (48,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 48][48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 48][48, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 48, 1][48, 48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %ge : Tensor "b8[1, 1, 48, 1][48, 48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 48, 1][48, 48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_1, %ge), kwargs = {})
#   %full_default : Tensor "b8[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 48], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota : Tensor "i64[1][1]cuda:0"[num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 48][48, 48, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %index : Tensor "b8[1, 1, 1, 48][48, 48, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%full_default, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1, 1, 48, 48][2304, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand_1 : Tensor "b8[1, 1, 48, 48][2304, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [1, -1, 48, 48]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 1, 48, 48][2304, 2304, 48, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.where.self](args = (%expand_1, %full_default_2, %full_default_3), kwargs = {})
#   %add_10 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_1, %where), kwargs = {})
#   %prepare_softmax_online_default_23 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_10, -1), kwargs = {})
#   %sub_tensor_23 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_132), kwargs = {})
#   %exp_default_23 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_23,), kwargs = {})
#   %div_2 : Tensor "f32[1, 2, 48, 48][4608, 2304, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_23, %getitem_133), kwargs = {})
#   return %getitem_132,%getitem_133,%expand_6
triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1 = async_compile.triton('triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 55296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1(in_out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 48
    R0_BLOCK: tl.constexpr = 64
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 48*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 0.125, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 0, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tl.full([1, 1], True, tl.int1)
    tmp8 = tmp7 & tmp6
    tmp9 = tmp8 & tmp7
    tmp10 = tl.full([1, 1], 0.0, tl.float32)
    tmp11 = tl.full([1, 1], -3.4028234663852886e+38, tl.float32)
    tmp12 = tl.where(tmp9, tmp10, tmp11)
    tmp13 = tmp2 + tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, float("-inf"))
    tmp19 = triton_helpers.fmax2(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp14 - tmp19
    tmp21 = libdevice.exp(tmp20)
    tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(r0_mask & xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = tmp13 - tmp19
    tmp27 = libdevice.exp(tmp26)
    tmp28 = (tmp27 / tmp25)
    tl.store(in_out_ptr0 + (r0_2 + 48*x3), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wi/cwitt76ibe4x7rtkh4yi3adi2i4fprm2lpqxrcw4j2xqg3qy6wi4.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %addmm : Tensor "f32[48, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_1 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 48, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[1, 256, 48][12288, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[1, 256, 48][12288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg11_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf12
triton_poi_fused__unsafe_view_convolution_transpose_2 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 49152, 'x': 98304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_2(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 48
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 256*x1), xmask & ymask)
    tl.store(out_ptr0 + (x1 + 48*y0), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iv/civbblm6prkonz2oa35xqecmtgpi5r74x5qycgcf5fxcntyhbhhy.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %_frozen_param11 : Tensor "f32[256, 1, 9][1, 1, 256]cuda:0" = PlaceHolder[target=_frozen_param11]
#   %view_1 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 48, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[1, 256, 48][12288, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[1, 256, 48][12288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg11_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf13
triton_poi_fused__unsafe_view_convolution_transpose_3 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 9216, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_3(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 256*x1), xmask & ymask)
    tl.store(out_ptr0 + (x1 + 9*y0), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fx/cfxkvmhkkilvp7v5fu4uifanm4xhq2o7jairhvfgrroskqgorsyg.py
# Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_1 => convolution_default_11
# Graph fragment:
#   %_frozen_param12 : Tensor "f32[128, 256, 1][1, 128, 32768]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %convolution_default_11 : Tensor "f32[1, 128, 48][6144, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution, %arg12_1, %add_tensor_11, [1], [0], [1], False, [0], 1), kwargs = {})
#   return %buf15
triton_poi_fused_convolution_4 = async_compile.triton('triton_poi_fused_convolution_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 131072, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_4(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 128
    xnumel = 256
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 128*x1), xmask & ymask)
    tl.store(out_ptr0 + (x1 + 256*y0), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/u6/cu6aqedfh2gk7ye7h5554qeiei4mizcsj6qmeaz5pt3h3fdkp6v2.py
# Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
# Source node to ATen node mapping:
#   conv_attn_layer => mul_2, permute_9
#   mixed_query_layer => view_7
#   x_1 => convolution_default_11
# Graph fragment:
#   %buf16 : Tensor "f32[1, 128, 48][6144, 48, 1]cuda:0" = PlaceHolder[target=buf16]
#   %_frozen_param384 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param384]
#   %addmm_3 : Tensor "f32[48, 128][128, 1]cuda:0" = PlaceHolder[target=addmm_3]
#   %view_7 : Tensor "f32[1, 48, 128][6144, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_3, [1, 48, 128]), kwargs = {})
#   %convolution_default_11 : Tensor "f32[1, 128, 48][6144, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution, %arg12_1, %add_tensor_11, [1], [0], [1], False, [0], 1), kwargs = {})
#   %permute_9 : Tensor "f32[1, 48, 128][6144, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_default_11, [0, 2, 1]), kwargs = {})
#   %mul_2 : Tensor "f32[1, 48, 128][6144, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_9, %view_7), kwargs = {})
#   return %mul_2
triton_poi_fused__unsafe_view_convolution_mul_transpose_5 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_mul_transpose_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_mul_transpose_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 24576, 'x': 74240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_mul_transpose_5(in_out_ptr0, in_ptr0, in_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 48
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 48*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x1 + 128*y0), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tl.store(in_out_ptr0 + (x1 + 128*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qt/cqtdw4upagabsuidtxjil5wtvbgbik5hkzsgkjon6bnn36dut4hb.py
# Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   conv_kernel_layer => add_7, view_12
#   conv_kernel_layer_1 => view_13
#   conv_kernel_layer_2 => div, exp_default_22, sub_tensor_22
# Graph fragment:
#   %mm : Tensor "f32[48, 18][18, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param17 : Tensor "f32[18][1]cuda:0" = PlaceHolder[target=_frozen_param17]
#   %getitem_130 : Tensor "f32[96, 1, 1][1, 96, 96]cuda:0" = PlaceHolder[target=getitem_130]
#   %getitem_131 : Tensor "f32[96, 1, 1][1, 96, 96]cuda:0" = PlaceHolder[target=getitem_131]
#   %view_12 : Tensor "f32[1, 48, 18][864, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 48, 18]), kwargs = {})
#   %add_7 : Tensor "f32[1, 48, 18][864, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %arg17_1), kwargs = {})
#   %view_13 : Tensor "f32[96, 9, 1][9, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_7, [-1, 9, 1]), kwargs = {})
#   %prepare_softmax_online_default_22 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_13, 1), kwargs = {})
#   %sub_tensor_22 : Tensor "f32[96, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_13, %getitem_130), kwargs = {})
#   %exp_default_22 : Tensor "f32[96, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_22,), kwargs = {})
#   %div : Tensor "f32[96, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_22, %getitem_131), kwargs = {})
#   return %getitem_130,%getitem_131,%expand_3
triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 10440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (((r0_1 + 9*x0) % 18)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, float("-inf"))
    tmp8 = triton_helpers.fmax2(tmp7, 1)[:, None].to(tl.float32)
    tmp9 = tmp3 - tmp8
    tmp10 = libdevice.exp(tmp9)
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, 0)
    tmp14 = tl.sum(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp2 - tmp8
    tmp16 = libdevice.exp(tmp15)
    tmp17 = (tmp16 / tmp14)
    tl.store(in_out_ptr0 + (r0_1 + 9*x0), tmp17, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3v/c3vuyqxwumlnuy2rhomgryj3momcnbsn7jvgpjonjzuqycqpokwq.py
# Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5], Original ATen: [aten.split_with_sizes, aten.add, aten.unsqueeze, aten.arange, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view]
# Source node to ATen node mapping:
#   batch_arange => iota
#   contiguous => clone
#   conv_out_layer => view_15
#   conv_out_layer_2 => unsqueeze_9
#   conv_out_layer_3 => add_8, add_9, constant_pad_nd, index_1, iota_5, permute_13, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, view_17
#   conv_out_layer_4 => view_18
#   conv_out_layer_5 => clone_1
#   q_arange => iota_2
#   q_indices => unsqueeze_3
#   transpose_5 => permute_12
#   transpose_6 => permute_14
# Graph fragment:
#   %addmm_default_11 : Tensor "f32[48, 384][384, 1]cuda:0" = PlaceHolder[target=addmm_default_11]
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_11, [128, 128, 128], 1), kwargs = {})
#   %iota_2 : Tensor "i64[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (48,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 48][48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %iota : Tensor "i64[1][1]cuda:0"[num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %view_15 : Tensor "f32[1, 48, 128][18432, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_83, [1, 48, 128]), kwargs = {})
#   %permute_12 : Tensor "f32[1, 128, 48][18432, 1, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 2, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 128, 48][6144, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_12,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_9 : Tensor "f32[1, 128, 48, 1][6144, 48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone, -1), kwargs = {})
#   %constant_pad_nd : Tensor "f32[1, 128, 56, 1][7168, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%unsqueeze_9, [0, 0, 4, 4], 0.0), kwargs = {})
#   %iota_5 : Tensor "i64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (9,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_11 : Tensor "i64[9, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_5, -1), kwargs = {})
#   %add_8 : Tensor "i64[9, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_3, %unsqueeze_11), kwargs = {})
#   %unsqueeze_14 : Tensor "i64[9, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "i64[9, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %unsqueeze_12 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_13 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %add_9 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_12, %unsqueeze_13), kwargs = {})
#   %index_1 : Tensor "f32[1, 128, 9, 48, 1, 1][55296, 432, 48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%constant_pad_nd, [None, None, %unsqueeze_15, %add_9]), kwargs = {})
#   %permute_13 : Tensor "f32[1, 128, 9, 1, 48, 1][55296, 432, 48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%index_1, [0, 1, 2, 4, 3, 5]), kwargs = {})
#   %view_17 : Tensor "f32[1, 1152, 48][55296, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_13, [1, 1152, 48]), kwargs = {})
#   %permute_14 : Tensor "f32[1, 48, 1152][55296, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_17, [0, 2, 1]), kwargs = {})
#   %view_18 : Tensor "f32[1, 48, 128, 9][55296, 1, 432, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_14, [1, 48, 128, 9]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 48, 128, 9][55296, 1152, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_18,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8192, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 73728, 'x': 442368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 6144
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y1 = yindex // 128
    y0 = (yindex % 128)
    y3 = yindex
    tmp0 = ((-4) + x2 + y1).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1, 1], 48, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = tl.load(in_ptr0 + ((-1536) + y0 + 384*x2 + 384*y1), tmp5 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2 + 9*y3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/g7/cg7myzz2xqiogt4lovm6ksysbh2xop6dzpynb4tkwwwoylfebsvs.py
# Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
# Source node to ATen node mapping:
#   context_layer => view_29
#   context_layer_1 => clone_2
#   context_layer_2 => cat
#   conv_out => view_30
#   conv_out_layer_7 => view_23
#   permute => permute_16
# Graph fragment:
#   %bmm_2 : Tensor "f32[2, 48, 64][3072, 64, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %bmm : Tensor "f32[96, 64, 1][64, 1, 1]cuda:0" = PlaceHolder[target=bmm]
#   %view_29 : Tensor "f32[1, 2, 48, 64][6144, 3072, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 2, 48, 64]), kwargs = {})
#   %permute_16 : Tensor "f32[1, 48, 2, 64][6144, 64, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_29, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 48, 2, 64][6144, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_16,), kwargs = {memory_format: torch.contiguous_format})
#   %view_23 : Tensor "f32[48, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [-1, 128]), kwargs = {})
#   %view_30 : Tensor "f32[1, 48, 2, 64][6144, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_23, [1, -1, 2, 64]), kwargs = {})
#   %cat : Tensor "f32[1, 48, 4, 64][12288, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%clone_2, %view_30], 2), kwargs = {})
#   return %cat
triton_poi_fused_cat_clone_permute_view_8 = async_compile.triton('triton_poi_fused_cat_clone_permute_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_clone_permute_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 147456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_permute_view_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 64) % 4)
    x0 = (xindex % 64)
    x2 = xindex // 256
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 64*x2 + 3072*(x1)), tmp6, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 4, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (x0 + 64*((-2) + x1) + 128*x2), tmp8, other=0.0)
    tmp12 = tl.where(tmp6, tmp7, tmp11)
    tl.store(out_ptr0 + (x3), tmp12, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/f7/cf72yzayfgxdzn34dlrumt7p3nsvhyuj5c43l5dme6kn2iz7x3fi.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_5 => add_11
#   hidden_states => view_1
#   hidden_states_1 => add_tensor_47, view_33
#   hidden_states_3 => add_12, add_13, mul_3, mul_4, rsqrt_1, sub_3, var_mean_1
# Graph fragment:
#   %_frozen_param21 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param21]
#   %mm_default_35 : Tensor "f32[48, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %addmm : Tensor "f32[48, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %getitem_3 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf27 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=buf27]
#   %_frozen_param22 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param22]
#   %_frozen_param23 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param23]
#   %view_1 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 48, 256]), kwargs = {})
#   %add_tensor_47 : Tensor "f32[48, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_35), kwargs = {})
#   %view_33 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_47, [1, 48, 256]), kwargs = {})
#   %add_11 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_33, %view_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_11, %getitem_3), kwargs = {})
#   %add_12 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_3 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg22_1), kwargs = {})
#   %add_13 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg23_1), kwargs = {})
#   return %getitem_3,%buf27,%add_13
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 199680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 256.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-12, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x4/cx4d3fhpdw6ldld2wlq2domyxch57nm24aukvtj7zvdhdpv6q6g4.py
# Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_4 => add_tensor_46, view_35
#   hidden_states_5 => add_14, erf, mul_5, mul_6, mul_7
# Graph fragment:
#   %_frozen_param25 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=_frozen_param25]
#   %mm_default_34 : Tensor "f32[48, 1024][1024, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_tensor_46 : Tensor "f32[48, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg25_1, %mm_default_34), kwargs = {})
#   %view_35 : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_46, [1, 48, 1024]), kwargs = {})
#   %mul_5 : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_35, 0.5), kwargs = {})
#   %mul_6 : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_35, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_6,), kwargs = {})
#   %add_14 : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 48, 1024][49152, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %add_14), kwargs = {})
#   return %mul_7
triton_poi_fused__unsafe_view_addmm_gelu_10 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 593920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 1024)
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


# kernel path: /workspace/work/survey/cache/xs/cxsm4y6ebbxd4amzcd223ydwq6ett33ase37l7td244golw5fvff.py
# Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_8, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   add_6 => add_15
#   hidden_states_6 => add_tensor_45, view_37
#   hidden_states_8 => add_16, add_17, mul_8, mul_9, rsqrt_2, sub_4, var_mean_2
#   transpose_8 => permute_22
#   x_3 => convolution_2
# Graph fragment:
#   %_frozen_param27 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param27]
#   %mm_default_33 : Tensor "f32[48, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_33]
#   %add_13 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0" = PlaceHolder[target=add_13]
#   %getitem_5 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf34 : Tensor "f32[1, 48, 1][48, 1, 48]cuda:0" = PlaceHolder[target=buf34]
#   %_frozen_param28 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param28]
#   %_frozen_param29 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param29]
#   %add_17 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0" = PlaceHolder[target=add_17]
#   %add_tensor_45 : Tensor "f32[48, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, %mm_default_33), kwargs = {})
#   %view_37 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_45, [1, 48, 256]), kwargs = {})
#   %add_15 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_37, %add_13), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_15, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_15, %getitem_5), kwargs = {})
#   %add_16 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-12), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_8 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg28_1), kwargs = {})
#   %add_17 : Tensor "f32[1, 48, 256][12288, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg29_1), kwargs = {})
#   %permute_22 : Tensor "f32[1, 256, 48][12288, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_17, [0, 2, 1]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 48][12288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_22, %arg34_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %getitem_5,%buf34,%add_17,%buf44
triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 98304, 'r0_': 248832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 256.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-12, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp30, xmask)
    tl.store(out_ptr2 + (x0 + 48*r0_1), tmp30, xmask)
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
        arg285_1, = args
        args.clear()
        assert_size_stride(arg285_1, (1, 48), (48, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg285_1 = copy_if_misaligned(arg285_1)
            buf3 = empty_strided_cuda((1, 48, 128), (6144, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_native_layer_norm_0.run(arg285_1, _frozen_param0, _frozen_param285, _frozen_param286, _frozen_param3, _frozen_param4, buf3, 48, 128, stream=raw_stream0)
            del arg285_1
            buf4 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1, hidden_states], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param6, reinterpret_tensor(buf3, (48, 128), (128, 1), 0), _frozen_param287, alpha=1, beta=1, out=buf4)
            buf5 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, mixed_key_layer], Original ATen: [aten._unsafe_view, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param396, buf4, _frozen_param397, alpha=1, beta=1, out=buf5)
            buf6 = reinterpret_tensor(buf3, (48, 128), (128, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, mixed_key_layer, mixed_query_layer], Original ATen: [aten._unsafe_view, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param15, buf4, _frozen_param290, alpha=1, beta=1, out=buf6)
            buf7 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores, mixed_key_layer, view_1, key_layer, transpose_7], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf6, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf5, (2, 64, 48), (64, 1, 384), 128), out=buf7)
            buf10 = reinterpret_tensor(buf7, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf10, 96, 48, stream=raw_stream0)
            buf11 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs, context_layer, mixed_value_layer, view_2, value_layer], Original ATen: [aten.split_with_sizes, aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf10, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf5, (2, 48, 64), (64, 384, 1), 256), out=buf11)
            del buf10
            buf12 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_2.run(buf4, buf12, 256, 48, stream=raw_stream0)
            buf13 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param11, buf13, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            buf14 = extern_kernels.convolution(buf12, buf13, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf14, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf12
            del buf13
            buf15 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param12, buf15, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            buf16 = extern_kernels.convolution(buf14, buf15, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf16, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf14
            del buf15
            buf17 = reinterpret_tensor(buf6, (1, 48, 128), (6144, 128, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf17, buf16, _frozen_param384, 48, 128, stream=raw_stream0)
            del buf16
            buf18 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer, conv_kernel_layer], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf17, (48, 128), (128, 1), 0), _frozen_param291, out=buf18)
            buf22 = reinterpret_tensor(buf18, (96, 9, 1), (9, 1, 864), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf22, _frozen_param17, 96, 9, stream=raw_stream0)
            buf21 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5], Original ATen: [aten.split_with_sizes, aten.add, aten.unsqueeze, aten.arange, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf5, buf21, 6144, 9, stream=raw_stream0)
            del buf5
            buf23 = reinterpret_tensor(buf17, (96, 64, 1), (64, 1, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5, conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2, conv_out_layer_6], Original ATen: [aten.split_with_sizes, aten.add, aten.unsqueeze, aten.arange, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf21, (96, 64, 9), (576, 9, 1), 0), buf22, out=buf23)
            del buf21
            del buf22
            buf24 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf11, buf23, buf24, 12288, stream=raw_stream0)
            del buf11
            del buf23
            buf25 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2, context_layer_3, hidden_states_1], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf24, (48, 256), (256, 1), 0), _frozen_param293, out=buf25)
            del buf24
            buf29 = reinterpret_tensor(buf25, (1, 48, 256), (12288, 256, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf29, _frozen_param21, buf4, _frozen_param22, _frozen_param23, 48, 256, stream=raw_stream0)
            del buf4
            buf30 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf29, (48, 256), (256, 1), 0), _frozen_param294, out=buf30)
            buf31 = reinterpret_tensor(buf30, (1, 48, 1024), (49152, 1024, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf31, _frozen_param25, 49152, stream=raw_stream0)
            buf32 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf31, (48, 1024), (1024, 1), 0), _frozen_param295, out=buf32)
            del buf31
            buf36 = reinterpret_tensor(buf32, (1, 48, 256), (12288, 256, 1), 0); del buf32  # reuse
            buf44 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_8, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf36, _frozen_param27, buf29, _frozen_param28, _frozen_param29, buf44, 48, 256, stream=raw_stream0)
            del buf29
            buf37 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param398, reinterpret_tensor(buf36, (48, 256), (256, 1), 0), _frozen_param399, alpha=1, beta=1, out=buf37)
            buf38 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1, mixed_query_layer_1], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param38, reinterpret_tensor(buf36, (48, 256), (256, 1), 0), _frozen_param298, alpha=1, beta=1, out=buf38)
            buf39 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, view_4, query_layer_1, attention_scores_3, mixed_key_layer_1, view_5, key_layer_1, transpose_15], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf38, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf37, (2, 64, 48), (64, 1, 384), 128), out=buf39)
            buf42 = reinterpret_tensor(buf39, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf42, 96, 48, stream=raw_stream0)
            buf43 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2, context_layer_4, mixed_value_layer_1, view_6, value_layer_1], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf42, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf37, (2, 48, 64), (64, 384, 1), 256), out=buf43)
            del buf42
            buf45 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_8, x_3], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param34, buf45, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_8, x_3], Original ATen: [aten.transpose, aten.convolution]
            buf46 = extern_kernels.convolution(buf44, buf45, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf46, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf44
            del buf45
            buf47 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param35, buf47, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            buf48 = extern_kernels.convolution(buf46, buf47, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf48, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf46
            del buf47
            buf49 = reinterpret_tensor(buf38, (1, 48, 128), (6144, 128, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_4, conv_attn_layer_1], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf49, buf48, _frozen_param385, 48, 128, stream=raw_stream0)
            del buf48
            buf50 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_4, conv_attn_layer_1, conv_kernel_layer_3], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf49, (48, 128), (128, 1), 0), _frozen_param299, out=buf50)
            buf54 = reinterpret_tensor(buf50, (96, 9, 1), (9, 1, 864), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_3, conv_kernel_layer_4, conv_kernel_layer_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf54, _frozen_param40, 96, 9, stream=raw_stream0)
            buf53 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_8, transpose_13, contiguous_2, conv_out_layer_10, conv_out_layer_11, transpose_14, conv_out_layer_12, conv_out_layer_13], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf37, buf53, 6144, 9, stream=raw_stream0)
            del buf37
            buf55 = reinterpret_tensor(buf49, (96, 64, 1), (64, 1, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_8, transpose_13, contiguous_2, conv_out_layer_10, conv_out_layer_11, transpose_14, conv_out_layer_12, conv_out_layer_13, conv_kernel_layer_3, conv_kernel_layer_4, conv_kernel_layer_5, conv_out_layer_14], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf53, (96, 64, 9), (576, 9, 1), 0), buf54, out=buf55)
            del buf53
            del buf54
            buf56 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_4, permute_1, context_layer_5, conv_out_layer_15, conv_out_1, context_layer_6], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf43, buf55, buf56, 12288, stream=raw_stream0)
            del buf43
            del buf55
            buf57 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_4, permute_1, context_layer_5, conv_out_layer_15, conv_out_1, context_layer_6, context_layer_7, hidden_states_9], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf56, (48, 256), (256, 1), 0), _frozen_param301, out=buf57)
            del buf56
            buf61 = reinterpret_tensor(buf57, (1, 48, 256), (12288, 256, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, add_8, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf61, _frozen_param44, buf36, _frozen_param45, _frozen_param46, 48, 256, stream=raw_stream0)
            del buf36
            buf62 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf61, (48, 256), (256, 1), 0), _frozen_param302, out=buf62)
            buf63 = reinterpret_tensor(buf62, (1, 48, 1024), (49152, 1024, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf63, _frozen_param48, 49152, stream=raw_stream0)
            buf64 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf63, (48, 1024), (1024, 1), 0), _frozen_param303, out=buf64)
            del buf63
            buf68 = reinterpret_tensor(buf64, (1, 48, 256), (12288, 256, 1), 0); del buf64  # reuse
            buf76 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_14, add_9, hidden_states_16, transpose_16, x_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf68, _frozen_param50, buf61, _frozen_param51, _frozen_param52, buf76, 48, 256, stream=raw_stream0)
            del buf61
            buf69 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param400, reinterpret_tensor(buf68, (48, 256), (256, 1), 0), _frozen_param401, alpha=1, beta=1, out=buf69)
            buf70 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2, mixed_query_layer_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param61, reinterpret_tensor(buf68, (48, 256), (256, 1), 0), _frozen_param306, alpha=1, beta=1, out=buf70)
            buf71 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, view_8, query_layer_2, attention_scores_6, mixed_key_layer_2, view_9, key_layer_2, transpose_23], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf70, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf69, (2, 64, 48), (64, 1, 384), 128), out=buf71)
            buf74 = reinterpret_tensor(buf71, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf71  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf74, 96, 48, stream=raw_stream0)
            buf75 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4, context_layer_8, mixed_value_layer_2, view_10, value_layer_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf74, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf69, (2, 48, 64), (64, 384, 1), 256), out=buf75)
            del buf74
            buf77 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_16, x_6], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param57, buf77, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_16, x_6], Original ATen: [aten.transpose, aten.convolution]
            buf78 = extern_kernels.convolution(buf76, buf77, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf78, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf76
            del buf77
            buf79 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param58, buf79, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            buf80 = extern_kernels.convolution(buf78, buf79, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf80, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf78
            del buf79
            buf81 = reinterpret_tensor(buf70, (1, 48, 128), (6144, 128, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_7, conv_attn_layer_2], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf81, buf80, _frozen_param386, 48, 128, stream=raw_stream0)
            del buf80
            buf82 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_7, conv_attn_layer_2, conv_kernel_layer_6], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf81, (48, 128), (128, 1), 0), _frozen_param307, out=buf82)
            buf86 = reinterpret_tensor(buf82, (96, 9, 1), (9, 1, 864), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_6, conv_kernel_layer_7, conv_kernel_layer_8], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf86, _frozen_param63, 96, 9, stream=raw_stream0)
            buf85 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_16, transpose_21, contiguous_4, conv_out_layer_18, conv_out_layer_19, transpose_22, conv_out_layer_20, conv_out_layer_21], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf69, buf85, 6144, 9, stream=raw_stream0)
            del buf69
            buf87 = reinterpret_tensor(buf81, (96, 64, 1), (64, 1, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_16, transpose_21, contiguous_4, conv_out_layer_18, conv_out_layer_19, transpose_22, conv_out_layer_20, conv_out_layer_21, conv_kernel_layer_6, conv_kernel_layer_7, conv_kernel_layer_8, conv_out_layer_22], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf85, (96, 64, 9), (576, 9, 1), 0), buf86, out=buf87)
            del buf85
            del buf86
            buf88 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_8, permute_2, context_layer_9, conv_out_layer_23, conv_out_2, context_layer_10], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf75, buf87, buf88, 12288, stream=raw_stream0)
            del buf75
            del buf87
            buf89 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_8, permute_2, context_layer_9, conv_out_layer_23, conv_out_2, context_layer_10, context_layer_11, hidden_states_17], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf88, (48, 256), (256, 1), 0), _frozen_param309, out=buf89)
            del buf88
            buf93 = reinterpret_tensor(buf89, (1, 48, 256), (12288, 256, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, add_11, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf93, _frozen_param67, buf68, _frozen_param68, _frozen_param69, 48, 256, stream=raw_stream0)
            del buf68
            buf94 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf93, (48, 256), (256, 1), 0), _frozen_param310, out=buf94)
            buf95 = reinterpret_tensor(buf94, (1, 48, 1024), (49152, 1024, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf95, _frozen_param71, 49152, stream=raw_stream0)
            buf96 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf95, (48, 1024), (1024, 1), 0), _frozen_param311, out=buf96)
            del buf95
            buf100 = reinterpret_tensor(buf96, (1, 48, 256), (12288, 256, 1), 0); del buf96  # reuse
            buf108 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_22, add_12, hidden_states_24, transpose_24, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf100, _frozen_param73, buf93, _frozen_param74, _frozen_param75, buf108, 48, 256, stream=raw_stream0)
            del buf93
            buf101 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param402, reinterpret_tensor(buf100, (48, 256), (256, 1), 0), _frozen_param403, alpha=1, beta=1, out=buf101)
            buf102 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3, mixed_query_layer_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param84, reinterpret_tensor(buf100, (48, 256), (256, 1), 0), _frozen_param314, alpha=1, beta=1, out=buf102)
            buf103 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, view_12, query_layer_3, attention_scores_9, mixed_key_layer_3, view_13, key_layer_3, transpose_31], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf102, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf101, (2, 64, 48), (64, 1, 384), 128), out=buf103)
            buf106 = reinterpret_tensor(buf103, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf106, 96, 48, stream=raw_stream0)
            buf107 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6, context_layer_12, mixed_value_layer_3, view_14, value_layer_3], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf106, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf101, (2, 48, 64), (64, 384, 1), 256), out=buf107)
            del buf106
            buf109 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_24, x_9], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param80, buf109, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_24, x_9], Original ATen: [aten.transpose, aten.convolution]
            buf110 = extern_kernels.convolution(buf108, buf109, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf110, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf108
            del buf109
            buf111 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param81, buf111, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            buf112 = extern_kernels.convolution(buf110, buf111, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf112, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf110
            del buf111
            buf113 = reinterpret_tensor(buf102, (1, 48, 128), (6144, 128, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_10, conv_attn_layer_3], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf113, buf112, _frozen_param387, 48, 128, stream=raw_stream0)
            del buf112
            buf114 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_10, conv_attn_layer_3, conv_kernel_layer_9], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf113, (48, 128), (128, 1), 0), _frozen_param315, out=buf114)
            buf118 = reinterpret_tensor(buf114, (96, 9, 1), (9, 1, 864), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_9, conv_kernel_layer_10, conv_kernel_layer_11], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf118, _frozen_param86, 96, 9, stream=raw_stream0)
            buf117 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_24, transpose_29, contiguous_6, conv_out_layer_26, conv_out_layer_27, transpose_30, conv_out_layer_28, conv_out_layer_29], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf101, buf117, 6144, 9, stream=raw_stream0)
            del buf101
            buf119 = reinterpret_tensor(buf113, (96, 64, 1), (64, 1, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_24, transpose_29, contiguous_6, conv_out_layer_26, conv_out_layer_27, transpose_30, conv_out_layer_28, conv_out_layer_29, conv_kernel_layer_9, conv_kernel_layer_10, conv_kernel_layer_11, conv_out_layer_30], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf117, (96, 64, 9), (576, 9, 1), 0), buf118, out=buf119)
            del buf117
            del buf118
            buf120 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_12, permute_3, context_layer_13, conv_out_layer_31, conv_out_3, context_layer_14], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf107, buf119, buf120, 12288, stream=raw_stream0)
            del buf107
            del buf119
            buf121 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_12, permute_3, context_layer_13, conv_out_layer_31, conv_out_3, context_layer_14, context_layer_15, hidden_states_25], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf120, (48, 256), (256, 1), 0), _frozen_param317, out=buf121)
            del buf120
            buf125 = reinterpret_tensor(buf121, (1, 48, 256), (12288, 256, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, add_14, hidden_states_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf125, _frozen_param90, buf100, _frozen_param91, _frozen_param92, 48, 256, stream=raw_stream0)
            del buf100
            buf126 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf125, (48, 256), (256, 1), 0), _frozen_param318, out=buf126)
            buf127 = reinterpret_tensor(buf126, (1, 48, 1024), (49152, 1024, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf127, _frozen_param94, 49152, stream=raw_stream0)
            buf128 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29, hidden_states_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf127, (48, 1024), (1024, 1), 0), _frozen_param319, out=buf128)
            del buf127
            buf132 = reinterpret_tensor(buf128, (1, 48, 256), (12288, 256, 1), 0); del buf128  # reuse
            buf140 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_30, add_15, hidden_states_32, transpose_32, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf132, _frozen_param96, buf125, _frozen_param97, _frozen_param98, buf140, 48, 256, stream=raw_stream0)
            del buf125
            buf133 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param404, reinterpret_tensor(buf132, (48, 256), (256, 1), 0), _frozen_param405, alpha=1, beta=1, out=buf133)
            buf134 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4, mixed_query_layer_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param107, reinterpret_tensor(buf132, (48, 256), (256, 1), 0), _frozen_param322, alpha=1, beta=1, out=buf134)
            buf135 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, view_16, query_layer_4, attention_scores_12, mixed_key_layer_4, view_17, key_layer_4, transpose_39], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf134, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf133, (2, 64, 48), (64, 1, 384), 128), out=buf135)
            buf138 = reinterpret_tensor(buf135, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf138, 96, 48, stream=raw_stream0)
            buf139 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8, context_layer_16, mixed_value_layer_4, view_18, value_layer_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf138, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf133, (2, 48, 64), (64, 384, 1), 256), out=buf139)
            del buf138
            buf141 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_32, x_12], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param103, buf141, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_32, x_12], Original ATen: [aten.transpose, aten.convolution]
            buf142 = extern_kernels.convolution(buf140, buf141, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf142, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf140
            del buf141
            buf143 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param104, buf143, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            buf144 = extern_kernels.convolution(buf142, buf143, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf144, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf142
            del buf143
            buf145 = reinterpret_tensor(buf134, (1, 48, 128), (6144, 128, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_13, conv_attn_layer_4], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf145, buf144, _frozen_param388, 48, 128, stream=raw_stream0)
            del buf144
            buf146 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_13, conv_attn_layer_4, conv_kernel_layer_12], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf145, (48, 128), (128, 1), 0), _frozen_param323, out=buf146)
            buf150 = reinterpret_tensor(buf146, (96, 9, 1), (9, 1, 864), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_12, conv_kernel_layer_13, conv_kernel_layer_14], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf150, _frozen_param109, 96, 9, stream=raw_stream0)
            buf149 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_32, transpose_37, contiguous_8, conv_out_layer_34, conv_out_layer_35, transpose_38, conv_out_layer_36, conv_out_layer_37], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf133, buf149, 6144, 9, stream=raw_stream0)
            del buf133
            buf151 = reinterpret_tensor(buf145, (96, 64, 1), (64, 1, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_32, transpose_37, contiguous_8, conv_out_layer_34, conv_out_layer_35, transpose_38, conv_out_layer_36, conv_out_layer_37, conv_kernel_layer_12, conv_kernel_layer_13, conv_kernel_layer_14, conv_out_layer_38], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf149, (96, 64, 9), (576, 9, 1), 0), buf150, out=buf151)
            del buf149
            del buf150
            buf152 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_16, permute_4, context_layer_17, conv_out_layer_39, conv_out_4, context_layer_18], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf139, buf151, buf152, 12288, stream=raw_stream0)
            del buf139
            del buf151
            buf153 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_16, permute_4, context_layer_17, conv_out_layer_39, conv_out_4, context_layer_18, context_layer_19, hidden_states_33], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf152, (48, 256), (256, 1), 0), _frozen_param325, out=buf153)
            del buf152
            buf157 = reinterpret_tensor(buf153, (1, 48, 256), (12288, 256, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, add_17, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf157, _frozen_param113, buf132, _frozen_param114, _frozen_param115, 48, 256, stream=raw_stream0)
            del buf132
            buf158 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf157, (48, 256), (256, 1), 0), _frozen_param326, out=buf158)
            buf159 = reinterpret_tensor(buf158, (1, 48, 1024), (49152, 1024, 1), 0); del buf158  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf159, _frozen_param117, 49152, stream=raw_stream0)
            buf160 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf159, (48, 1024), (1024, 1), 0), _frozen_param327, out=buf160)
            del buf159
            buf164 = reinterpret_tensor(buf160, (1, 48, 256), (12288, 256, 1), 0); del buf160  # reuse
            buf172 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_38, add_18, hidden_states_40, transpose_40, x_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf164, _frozen_param119, buf157, _frozen_param120, _frozen_param121, buf172, 48, 256, stream=raw_stream0)
            del buf157
            buf165 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param406, reinterpret_tensor(buf164, (48, 256), (256, 1), 0), _frozen_param407, alpha=1, beta=1, out=buf165)
            buf166 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5, mixed_query_layer_5], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param130, reinterpret_tensor(buf164, (48, 256), (256, 1), 0), _frozen_param330, alpha=1, beta=1, out=buf166)
            buf167 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, view_20, query_layer_5, attention_scores_15, mixed_key_layer_5, view_21, key_layer_5, transpose_47], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf166, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf165, (2, 64, 48), (64, 1, 384), 128), out=buf167)
            buf170 = reinterpret_tensor(buf167, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf170, 96, 48, stream=raw_stream0)
            buf171 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10, context_layer_20, mixed_value_layer_5, view_22, value_layer_5], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf170, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf165, (2, 48, 64), (64, 384, 1), 256), out=buf171)
            del buf170
            buf173 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_40, x_15], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param126, buf173, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_40, x_15], Original ATen: [aten.transpose, aten.convolution]
            buf174 = extern_kernels.convolution(buf172, buf173, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf174, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf172
            del buf173
            buf175 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param127, buf175, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            buf176 = extern_kernels.convolution(buf174, buf175, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf176, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf174
            del buf175
            buf177 = reinterpret_tensor(buf166, (1, 48, 128), (6144, 128, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_16, conv_attn_layer_5], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf177, buf176, _frozen_param389, 48, 128, stream=raw_stream0)
            del buf176
            buf178 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_16, conv_attn_layer_5, conv_kernel_layer_15], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf177, (48, 128), (128, 1), 0), _frozen_param331, out=buf178)
            buf182 = reinterpret_tensor(buf178, (96, 9, 1), (9, 1, 864), 0); del buf178  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_15, conv_kernel_layer_16, conv_kernel_layer_17], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf182, _frozen_param132, 96, 9, stream=raw_stream0)
            buf181 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_40, transpose_45, contiguous_10, conv_out_layer_42, conv_out_layer_43, transpose_46, conv_out_layer_44, conv_out_layer_45], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf165, buf181, 6144, 9, stream=raw_stream0)
            del buf165
            buf183 = reinterpret_tensor(buf177, (96, 64, 1), (64, 1, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_40, transpose_45, contiguous_10, conv_out_layer_42, conv_out_layer_43, transpose_46, conv_out_layer_44, conv_out_layer_45, conv_kernel_layer_15, conv_kernel_layer_16, conv_kernel_layer_17, conv_out_layer_46], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf181, (96, 64, 9), (576, 9, 1), 0), buf182, out=buf183)
            del buf181
            del buf182
            buf184 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_20, permute_5, context_layer_21, conv_out_layer_47, conv_out_5, context_layer_22], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf171, buf183, buf184, 12288, stream=raw_stream0)
            del buf171
            del buf183
            buf185 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_20, permute_5, context_layer_21, conv_out_layer_47, conv_out_5, context_layer_22, context_layer_23, hidden_states_41], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf184, (48, 256), (256, 1), 0), _frozen_param333, out=buf185)
            del buf184
            buf189 = reinterpret_tensor(buf185, (1, 48, 256), (12288, 256, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, add_20, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf189, _frozen_param136, buf164, _frozen_param137, _frozen_param138, 48, 256, stream=raw_stream0)
            del buf164
            buf190 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf189, (48, 256), (256, 1), 0), _frozen_param334, out=buf190)
            buf191 = reinterpret_tensor(buf190, (1, 48, 1024), (49152, 1024, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf191, _frozen_param140, 49152, stream=raw_stream0)
            buf192 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45, hidden_states_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf191, (48, 1024), (1024, 1), 0), _frozen_param335, out=buf192)
            del buf191
            buf196 = reinterpret_tensor(buf192, (1, 48, 256), (12288, 256, 1), 0); del buf192  # reuse
            buf204 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_46, add_21, hidden_states_48, transpose_48, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf196, _frozen_param142, buf189, _frozen_param143, _frozen_param144, buf204, 48, 256, stream=raw_stream0)
            del buf189
            buf197 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param408, reinterpret_tensor(buf196, (48, 256), (256, 1), 0), _frozen_param409, alpha=1, beta=1, out=buf197)
            buf198 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6, mixed_query_layer_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param153, reinterpret_tensor(buf196, (48, 256), (256, 1), 0), _frozen_param338, alpha=1, beta=1, out=buf198)
            buf199 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, view_24, query_layer_6, attention_scores_18, mixed_key_layer_6, view_25, key_layer_6, transpose_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf198, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf197, (2, 64, 48), (64, 1, 384), 128), out=buf199)
            buf202 = reinterpret_tensor(buf199, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf202, 96, 48, stream=raw_stream0)
            buf203 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12, context_layer_24, mixed_value_layer_6, view_26, value_layer_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf202, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf197, (2, 48, 64), (64, 384, 1), 256), out=buf203)
            del buf202
            buf205 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_48, x_18], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param149, buf205, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_48, x_18], Original ATen: [aten.transpose, aten.convolution]
            buf206 = extern_kernels.convolution(buf204, buf205, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf206, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf204
            del buf205
            buf207 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param150, buf207, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            buf208 = extern_kernels.convolution(buf206, buf207, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf208, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf206
            del buf207
            buf209 = reinterpret_tensor(buf198, (1, 48, 128), (6144, 128, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_19, conv_attn_layer_6], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf209, buf208, _frozen_param390, 48, 128, stream=raw_stream0)
            del buf208
            buf210 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_19, conv_attn_layer_6, conv_kernel_layer_18], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf209, (48, 128), (128, 1), 0), _frozen_param339, out=buf210)
            buf214 = reinterpret_tensor(buf210, (96, 9, 1), (9, 1, 864), 0); del buf210  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_18, conv_kernel_layer_19, conv_kernel_layer_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf214, _frozen_param155, 96, 9, stream=raw_stream0)
            buf213 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_48, transpose_53, contiguous_12, conv_out_layer_50, conv_out_layer_51, transpose_54, conv_out_layer_52, conv_out_layer_53], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf197, buf213, 6144, 9, stream=raw_stream0)
            del buf197
            buf215 = reinterpret_tensor(buf209, (96, 64, 1), (64, 1, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_48, transpose_53, contiguous_12, conv_out_layer_50, conv_out_layer_51, transpose_54, conv_out_layer_52, conv_out_layer_53, conv_kernel_layer_18, conv_kernel_layer_19, conv_kernel_layer_20, conv_out_layer_54], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf213, (96, 64, 9), (576, 9, 1), 0), buf214, out=buf215)
            del buf213
            del buf214
            buf216 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_24, permute_6, context_layer_25, conv_out_layer_55, conv_out_6, context_layer_26], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf203, buf215, buf216, 12288, stream=raw_stream0)
            del buf203
            del buf215
            buf217 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_24, permute_6, context_layer_25, conv_out_layer_55, conv_out_6, context_layer_26, context_layer_27, hidden_states_49], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf216, (48, 256), (256, 1), 0), _frozen_param341, out=buf217)
            del buf216
            buf221 = reinterpret_tensor(buf217, (1, 48, 256), (12288, 256, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, add_23, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf221, _frozen_param159, buf196, _frozen_param160, _frozen_param161, 48, 256, stream=raw_stream0)
            del buf196
            buf222 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf221, (48, 256), (256, 1), 0), _frozen_param342, out=buf222)
            buf223 = reinterpret_tensor(buf222, (1, 48, 1024), (49152, 1024, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf223, _frozen_param163, 49152, stream=raw_stream0)
            buf224 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53, hidden_states_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf223, (48, 1024), (1024, 1), 0), _frozen_param343, out=buf224)
            del buf223
            buf228 = reinterpret_tensor(buf224, (1, 48, 256), (12288, 256, 1), 0); del buf224  # reuse
            buf236 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_54, add_24, hidden_states_56, transpose_56, x_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf228, _frozen_param165, buf221, _frozen_param166, _frozen_param167, buf236, 48, 256, stream=raw_stream0)
            del buf221
            buf229 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param410, reinterpret_tensor(buf228, (48, 256), (256, 1), 0), _frozen_param411, alpha=1, beta=1, out=buf229)
            buf230 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7, mixed_query_layer_7], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param176, reinterpret_tensor(buf228, (48, 256), (256, 1), 0), _frozen_param346, alpha=1, beta=1, out=buf230)
            buf231 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, view_28, query_layer_7, attention_scores_21, mixed_key_layer_7, view_29, key_layer_7, transpose_63], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf230, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf229, (2, 64, 48), (64, 1, 384), 128), out=buf231)
            buf234 = reinterpret_tensor(buf231, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf234, 96, 48, stream=raw_stream0)
            buf235 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14, context_layer_28, mixed_value_layer_7, view_30, value_layer_7], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf234, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf229, (2, 48, 64), (64, 384, 1), 256), out=buf235)
            del buf234
            buf237 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_56, x_21], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param172, buf237, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_56, x_21], Original ATen: [aten.transpose, aten.convolution]
            buf238 = extern_kernels.convolution(buf236, buf237, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf238, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf236
            del buf237
            buf239 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param173, buf239, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            buf240 = extern_kernels.convolution(buf238, buf239, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf240, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf238
            del buf239
            buf241 = reinterpret_tensor(buf230, (1, 48, 128), (6144, 128, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_22, conv_attn_layer_7], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf241, buf240, _frozen_param391, 48, 128, stream=raw_stream0)
            del buf240
            buf242 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_22, conv_attn_layer_7, conv_kernel_layer_21], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf241, (48, 128), (128, 1), 0), _frozen_param347, out=buf242)
            buf246 = reinterpret_tensor(buf242, (96, 9, 1), (9, 1, 864), 0); del buf242  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_21, conv_kernel_layer_22, conv_kernel_layer_23], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf246, _frozen_param178, 96, 9, stream=raw_stream0)
            buf245 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_56, transpose_61, contiguous_14, conv_out_layer_58, conv_out_layer_59, transpose_62, conv_out_layer_60, conv_out_layer_61], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf229, buf245, 6144, 9, stream=raw_stream0)
            del buf229
            buf247 = reinterpret_tensor(buf241, (96, 64, 1), (64, 1, 1), 0); del buf241  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_56, transpose_61, contiguous_14, conv_out_layer_58, conv_out_layer_59, transpose_62, conv_out_layer_60, conv_out_layer_61, conv_kernel_layer_21, conv_kernel_layer_22, conv_kernel_layer_23, conv_out_layer_62], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf245, (96, 64, 9), (576, 9, 1), 0), buf246, out=buf247)
            del buf245
            del buf246
            buf248 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_28, permute_7, context_layer_29, conv_out_layer_63, conv_out_7, context_layer_30], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf235, buf247, buf248, 12288, stream=raw_stream0)
            del buf235
            del buf247
            buf249 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_28, permute_7, context_layer_29, conv_out_layer_63, conv_out_7, context_layer_30, context_layer_31, hidden_states_57], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf248, (48, 256), (256, 1), 0), _frozen_param349, out=buf249)
            del buf248
            buf253 = reinterpret_tensor(buf249, (1, 48, 256), (12288, 256, 1), 0); del buf249  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, add_26, hidden_states_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf253, _frozen_param182, buf228, _frozen_param183, _frozen_param184, 48, 256, stream=raw_stream0)
            del buf228
            buf254 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf253, (48, 256), (256, 1), 0), _frozen_param350, out=buf254)
            buf255 = reinterpret_tensor(buf254, (1, 48, 1024), (49152, 1024, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf255, _frozen_param186, 49152, stream=raw_stream0)
            buf256 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61, hidden_states_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf255, (48, 1024), (1024, 1), 0), _frozen_param351, out=buf256)
            del buf255
            buf260 = reinterpret_tensor(buf256, (1, 48, 256), (12288, 256, 1), 0); del buf256  # reuse
            buf268 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_62, add_27, hidden_states_64, transpose_64, x_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf260, _frozen_param188, buf253, _frozen_param189, _frozen_param190, buf268, 48, 256, stream=raw_stream0)
            del buf253
            buf261 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param412, reinterpret_tensor(buf260, (48, 256), (256, 1), 0), _frozen_param413, alpha=1, beta=1, out=buf261)
            buf262 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8, mixed_query_layer_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param199, reinterpret_tensor(buf260, (48, 256), (256, 1), 0), _frozen_param354, alpha=1, beta=1, out=buf262)
            buf263 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, view_32, query_layer_8, attention_scores_24, mixed_key_layer_8, view_33, key_layer_8, transpose_71], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf262, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf261, (2, 64, 48), (64, 1, 384), 128), out=buf263)
            buf266 = reinterpret_tensor(buf263, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf263  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf266, 96, 48, stream=raw_stream0)
            buf267 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16, context_layer_32, mixed_value_layer_8, view_34, value_layer_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf266, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf261, (2, 48, 64), (64, 384, 1), 256), out=buf267)
            del buf266
            buf269 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_64, x_24], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param195, buf269, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_64, x_24], Original ATen: [aten.transpose, aten.convolution]
            buf270 = extern_kernels.convolution(buf268, buf269, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf270, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf268
            del buf269
            buf271 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param196, buf271, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            buf272 = extern_kernels.convolution(buf270, buf271, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf272, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf270
            del buf271
            buf273 = reinterpret_tensor(buf262, (1, 48, 128), (6144, 128, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_25, conv_attn_layer_8], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf273, buf272, _frozen_param392, 48, 128, stream=raw_stream0)
            del buf272
            buf274 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_25, conv_attn_layer_8, conv_kernel_layer_24], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf273, (48, 128), (128, 1), 0), _frozen_param355, out=buf274)
            buf278 = reinterpret_tensor(buf274, (96, 9, 1), (9, 1, 864), 0); del buf274  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_24, conv_kernel_layer_25, conv_kernel_layer_26], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf278, _frozen_param201, 96, 9, stream=raw_stream0)
            buf277 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_64, transpose_69, contiguous_16, conv_out_layer_66, conv_out_layer_67, transpose_70, conv_out_layer_68, conv_out_layer_69], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf261, buf277, 6144, 9, stream=raw_stream0)
            del buf261
            buf279 = reinterpret_tensor(buf273, (96, 64, 1), (64, 1, 1), 0); del buf273  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_64, transpose_69, contiguous_16, conv_out_layer_66, conv_out_layer_67, transpose_70, conv_out_layer_68, conv_out_layer_69, conv_kernel_layer_24, conv_kernel_layer_25, conv_kernel_layer_26, conv_out_layer_70], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf277, (96, 64, 9), (576, 9, 1), 0), buf278, out=buf279)
            del buf277
            del buf278
            buf280 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_32, permute_8, context_layer_33, conv_out_layer_71, conv_out_8, context_layer_34], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf267, buf279, buf280, 12288, stream=raw_stream0)
            del buf267
            del buf279
            buf281 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_32, permute_8, context_layer_33, conv_out_layer_71, conv_out_8, context_layer_34, context_layer_35, hidden_states_65], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf280, (48, 256), (256, 1), 0), _frozen_param357, out=buf281)
            del buf280
            buf285 = reinterpret_tensor(buf281, (1, 48, 256), (12288, 256, 1), 0); del buf281  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, add_29, hidden_states_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf285, _frozen_param205, buf260, _frozen_param206, _frozen_param207, 48, 256, stream=raw_stream0)
            del buf260
            buf286 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf285, (48, 256), (256, 1), 0), _frozen_param358, out=buf286)
            buf287 = reinterpret_tensor(buf286, (1, 48, 1024), (49152, 1024, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf287, _frozen_param209, 49152, stream=raw_stream0)
            buf288 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69, hidden_states_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf287, (48, 1024), (1024, 1), 0), _frozen_param359, out=buf288)
            del buf287
            buf292 = reinterpret_tensor(buf288, (1, 48, 256), (12288, 256, 1), 0); del buf288  # reuse
            buf300 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_70, add_30, hidden_states_72, transpose_72, x_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf292, _frozen_param211, buf285, _frozen_param212, _frozen_param213, buf300, 48, 256, stream=raw_stream0)
            del buf285
            buf293 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param414, reinterpret_tensor(buf292, (48, 256), (256, 1), 0), _frozen_param415, alpha=1, beta=1, out=buf293)
            buf294 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9, mixed_query_layer_9], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param222, reinterpret_tensor(buf292, (48, 256), (256, 1), 0), _frozen_param362, alpha=1, beta=1, out=buf294)
            buf295 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, view_36, query_layer_9, attention_scores_27, mixed_key_layer_9, view_37, key_layer_9, transpose_79], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf294, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf293, (2, 64, 48), (64, 1, 384), 128), out=buf295)
            buf298 = reinterpret_tensor(buf295, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf295  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf298, 96, 48, stream=raw_stream0)
            buf299 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18, context_layer_36, mixed_value_layer_9, view_38, value_layer_9], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf298, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf293, (2, 48, 64), (64, 384, 1), 256), out=buf299)
            del buf298
            buf301 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_72, x_27], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param218, buf301, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_72, x_27], Original ATen: [aten.transpose, aten.convolution]
            buf302 = extern_kernels.convolution(buf300, buf301, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf302, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf300
            del buf301
            buf303 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param219, buf303, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            buf304 = extern_kernels.convolution(buf302, buf303, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf304, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf302
            del buf303
            buf305 = reinterpret_tensor(buf294, (1, 48, 128), (6144, 128, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_28, conv_attn_layer_9], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf305, buf304, _frozen_param393, 48, 128, stream=raw_stream0)
            del buf304
            buf306 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_28, conv_attn_layer_9, conv_kernel_layer_27], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf305, (48, 128), (128, 1), 0), _frozen_param363, out=buf306)
            buf310 = reinterpret_tensor(buf306, (96, 9, 1), (9, 1, 864), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_27, conv_kernel_layer_28, conv_kernel_layer_29], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf310, _frozen_param224, 96, 9, stream=raw_stream0)
            buf309 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_72, transpose_77, contiguous_18, conv_out_layer_74, conv_out_layer_75, transpose_78, conv_out_layer_76, conv_out_layer_77], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf293, buf309, 6144, 9, stream=raw_stream0)
            del buf293
            buf311 = reinterpret_tensor(buf305, (96, 64, 1), (64, 1, 1), 0); del buf305  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_72, transpose_77, contiguous_18, conv_out_layer_74, conv_out_layer_75, transpose_78, conv_out_layer_76, conv_out_layer_77, conv_kernel_layer_27, conv_kernel_layer_28, conv_kernel_layer_29, conv_out_layer_78], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf309, (96, 64, 9), (576, 9, 1), 0), buf310, out=buf311)
            del buf309
            del buf310
            buf312 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_36, permute_9, context_layer_37, conv_out_layer_79, conv_out_9, context_layer_38], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf299, buf311, buf312, 12288, stream=raw_stream0)
            del buf299
            del buf311
            buf313 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_36, permute_9, context_layer_37, conv_out_layer_79, conv_out_9, context_layer_38, context_layer_39, hidden_states_73], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf312, (48, 256), (256, 1), 0), _frozen_param365, out=buf313)
            del buf312
            buf317 = reinterpret_tensor(buf313, (1, 48, 256), (12288, 256, 1), 0); del buf313  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, add_32, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf317, _frozen_param228, buf292, _frozen_param229, _frozen_param230, 48, 256, stream=raw_stream0)
            del buf292
            buf318 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf317, (48, 256), (256, 1), 0), _frozen_param366, out=buf318)
            buf319 = reinterpret_tensor(buf318, (1, 48, 1024), (49152, 1024, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf319, _frozen_param232, 49152, stream=raw_stream0)
            buf320 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77, hidden_states_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf319, (48, 1024), (1024, 1), 0), _frozen_param367, out=buf320)
            del buf319
            buf324 = reinterpret_tensor(buf320, (1, 48, 256), (12288, 256, 1), 0); del buf320  # reuse
            buf332 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_78, add_33, hidden_states_80, transpose_80, x_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf324, _frozen_param234, buf317, _frozen_param235, _frozen_param236, buf332, 48, 256, stream=raw_stream0)
            del buf317
            buf325 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param416, reinterpret_tensor(buf324, (48, 256), (256, 1), 0), _frozen_param417, alpha=1, beta=1, out=buf325)
            buf326 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10, mixed_query_layer_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param245, reinterpret_tensor(buf324, (48, 256), (256, 1), 0), _frozen_param370, alpha=1, beta=1, out=buf326)
            buf327 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, view_40, query_layer_10, attention_scores_30, mixed_key_layer_10, view_41, key_layer_10, transpose_87], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf326, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf325, (2, 64, 48), (64, 1, 384), 128), out=buf327)
            buf330 = reinterpret_tensor(buf327, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf327  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf330, 96, 48, stream=raw_stream0)
            buf331 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20, context_layer_40, mixed_value_layer_10, view_42, value_layer_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf330, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf325, (2, 48, 64), (64, 384, 1), 256), out=buf331)
            del buf330
            buf333 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_80, x_30], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param241, buf333, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_80, x_30], Original ATen: [aten.transpose, aten.convolution]
            buf334 = extern_kernels.convolution(buf332, buf333, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf334, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf332
            del buf333
            buf335 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param242, buf335, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            buf336 = extern_kernels.convolution(buf334, buf335, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf336, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf334
            del buf335
            buf337 = reinterpret_tensor(buf326, (1, 48, 128), (6144, 128, 1), 0); del buf326  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_31, conv_attn_layer_10], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf337, buf336, _frozen_param394, 48, 128, stream=raw_stream0)
            del buf336
            buf338 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_31, conv_attn_layer_10, conv_kernel_layer_30], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf337, (48, 128), (128, 1), 0), _frozen_param371, out=buf338)
            buf342 = reinterpret_tensor(buf338, (96, 9, 1), (9, 1, 864), 0); del buf338  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_30, conv_kernel_layer_31, conv_kernel_layer_32], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf342, _frozen_param247, 96, 9, stream=raw_stream0)
            buf341 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_80, transpose_85, contiguous_20, conv_out_layer_82, conv_out_layer_83, transpose_86, conv_out_layer_84, conv_out_layer_85], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf325, buf341, 6144, 9, stream=raw_stream0)
            del buf325
            buf343 = reinterpret_tensor(buf337, (96, 64, 1), (64, 1, 1), 0); del buf337  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_80, transpose_85, contiguous_20, conv_out_layer_82, conv_out_layer_83, transpose_86, conv_out_layer_84, conv_out_layer_85, conv_kernel_layer_30, conv_kernel_layer_31, conv_kernel_layer_32, conv_out_layer_86], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf341, (96, 64, 9), (576, 9, 1), 0), buf342, out=buf343)
            del buf341
            del buf342
            buf344 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_40, permute_10, context_layer_41, conv_out_layer_87, conv_out_10, context_layer_42], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf331, buf343, buf344, 12288, stream=raw_stream0)
            del buf331
            del buf343
            buf345 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_40, permute_10, context_layer_41, conv_out_layer_87, conv_out_10, context_layer_42, context_layer_43, hidden_states_81], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf344, (48, 256), (256, 1), 0), _frozen_param373, out=buf345)
            del buf344
            buf349 = reinterpret_tensor(buf345, (1, 48, 256), (12288, 256, 1), 0); del buf345  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, add_35, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf349, _frozen_param251, buf324, _frozen_param252, _frozen_param253, 48, 256, stream=raw_stream0)
            del buf324
            buf350 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf349, (48, 256), (256, 1), 0), _frozen_param374, out=buf350)
            buf351 = reinterpret_tensor(buf350, (1, 48, 1024), (49152, 1024, 1), 0); del buf350  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf351, _frozen_param255, 49152, stream=raw_stream0)
            buf352 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85, hidden_states_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf351, (48, 1024), (1024, 1), 0), _frozen_param375, out=buf352)
            del buf351
            buf356 = reinterpret_tensor(buf352, (1, 48, 256), (12288, 256, 1), 0); del buf352  # reuse
            buf364 = empty_strided_cuda((1, 256, 48), (12288, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_86, add_36, hidden_states_88, transpose_88, x_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_11.run(buf356, _frozen_param257, buf349, _frozen_param258, _frozen_param259, buf364, 48, 256, stream=raw_stream0)
            del buf349
            buf357 = empty_strided_cuda((48, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param418, reinterpret_tensor(buf356, (48, 256), (256, 1), 0), _frozen_param419, alpha=1, beta=1, out=buf357)
            buf358 = empty_strided_cuda((48, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11, mixed_query_layer_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param268, reinterpret_tensor(buf356, (48, 256), (256, 1), 0), _frozen_param378, alpha=1, beta=1, out=buf358)
            buf359 = empty_strided_cuda((2, 48, 48), (2304, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, view_44, query_layer_11, attention_scores_33, mixed_key_layer_11, view_45, key_layer_11, transpose_95], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf358, (2, 48, 64), (64, 128, 1), 0), reinterpret_tensor(buf357, (2, 64, 48), (64, 1, 384), 128), out=buf359)
            buf362 = reinterpret_tensor(buf359, (1, 2, 48, 48), (4608, 2304, 48, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_1.run(buf362, 96, 48, stream=raw_stream0)
            buf363 = empty_strided_cuda((2, 48, 64), (3072, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22, context_layer_44, mixed_value_layer_11, view_46, value_layer_11], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf362, (2, 48, 48), (2304, 48, 1), 0), reinterpret_tensor(buf357, (2, 48, 64), (64, 384, 1), 256), out=buf363)
            del buf362
            buf365 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_88, x_33], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_3.run(_frozen_param264, buf365, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_88, x_33], Original ATen: [aten.transpose, aten.convolution]
            buf366 = extern_kernels.convolution(buf364, buf365, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf366, (1, 256, 48), (12288, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf364
            del buf365
            buf367 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(_frozen_param265, buf367, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            buf368 = extern_kernels.convolution(buf366, buf367, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf368, (1, 128, 48), (6144, 48, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf366
            del buf367
            buf369 = reinterpret_tensor(buf358, (1, 48, 128), (6144, 128, 1), 0); del buf358  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_34, conv_attn_layer_11], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_mul_transpose_5.run(buf369, buf368, _frozen_param395, 48, 128, stream=raw_stream0)
            del buf368
            buf370 = empty_strided_cuda((48, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_34, conv_attn_layer_11, conv_kernel_layer_33], Original ATen: [aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf369, (48, 128), (128, 1), 0), _frozen_param379, out=buf370)
            buf374 = reinterpret_tensor(buf370, (96, 9, 1), (9, 1, 864), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_33, conv_kernel_layer_34, conv_kernel_layer_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_6.run(buf374, _frozen_param270, 96, 9, stream=raw_stream0)
            buf373 = empty_strided_cuda((1, 48, 128, 9), (55296, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_88, transpose_93, contiguous_22, conv_out_layer_90, conv_out_layer_91, transpose_94, conv_out_layer_92, conv_out_layer_93], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_arange_clone_im2col_split_with_sizes_transpose_unsqueeze_view_7.run(buf357, buf373, 6144, 9, stream=raw_stream0)
            del buf357
            buf375 = reinterpret_tensor(buf369, (96, 64, 1), (64, 1, 1), 0); del buf369  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, batch_arange, conv_out_layer_3, conv_out_layer_88, transpose_93, contiguous_22, conv_out_layer_90, conv_out_layer_91, transpose_94, conv_out_layer_92, conv_out_layer_93, conv_kernel_layer_33, conv_kernel_layer_34, conv_kernel_layer_35, conv_out_layer_94], Original ATen: [aten.add, aten.unsqueeze, aten.arange, aten.im2col, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf373, (96, 64, 9), (576, 9, 1), 0), buf374, out=buf375)
            del buf373
            del buf374
            buf376 = empty_strided_cuda((1, 48, 4, 64), (12288, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_44, permute_11, context_layer_45, conv_out_layer_95, conv_out_11, context_layer_46], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_8.run(buf363, buf375, buf376, 12288, stream=raw_stream0)
            del buf363
            del buf375
            buf377 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_44, permute_11, context_layer_45, conv_out_layer_95, conv_out_11, context_layer_46, context_layer_47, hidden_states_89], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf376, (48, 256), (256, 1), 0), _frozen_param381, out=buf377)
            del buf376
            buf381 = reinterpret_tensor(buf377, (1, 48, 256), (12288, 256, 1), 0); del buf377  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, add_38, hidden_states_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf381, _frozen_param274, buf356, _frozen_param275, _frozen_param276, 48, 256, stream=raw_stream0)
            del buf356
            buf382 = empty_strided_cuda((48, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf381, (48, 256), (256, 1), 0), _frozen_param382, out=buf382)
            buf383 = reinterpret_tensor(buf382, (1, 48, 1024), (49152, 1024, 1), 0); del buf382  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf383, _frozen_param278, 49152, stream=raw_stream0)
            buf384 = empty_strided_cuda((48, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93, hidden_states_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf383, (48, 1024), (1024, 1), 0), _frozen_param383, out=buf384)
            del buf383
            buf388 = reinterpret_tensor(buf384, (1, 48, 256), (12288, 256, 1), 0); del buf384  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, add_39, hidden_states_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_9.run(buf388, _frozen_param280, buf381, _frozen_param281, _frozen_param282, 48, 256, stream=raw_stream0)
            del buf381
        return (buf388, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((30522, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param3
    _frozen_param3 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param11
    _frozen_param11 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param17
    _frozen_param17 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param21
    _frozen_param21 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param23
    _frozen_param23 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param25
    _frozen_param25 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param27
    _frozen_param27 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param40
    _frozen_param40 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param57
    _frozen_param57 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param58
    _frozen_param58 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param71
    _frozen_param71 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param86
    _frozen_param86 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param90
    _frozen_param90 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param103
    _frozen_param103 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param104
    _frozen_param104 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param107
    _frozen_param107 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param113
    _frozen_param113 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param115
    _frozen_param115 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param117
    _frozen_param117 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param119
    _frozen_param119 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param120
    _frozen_param120 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param121
    _frozen_param121 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param137
    _frozen_param137 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param138
    _frozen_param138 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param143
    _frozen_param143 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param149
    _frozen_param149 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param153
    _frozen_param153 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param155
    _frozen_param155 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param161
    _frozen_param161 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param165
    _frozen_param165 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param167
    _frozen_param167 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param173
    _frozen_param173 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param182
    _frozen_param182 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param183
    _frozen_param183 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param184
    _frozen_param184 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param189
    _frozen_param189 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param199
    _frozen_param199 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param201
    _frozen_param201 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param205
    _frozen_param205 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param207
    _frozen_param207 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param209
    _frozen_param209 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param211
    _frozen_param211 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param212
    _frozen_param212 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param213
    _frozen_param213 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param219
    _frozen_param219 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param222
    _frozen_param222 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param229
    _frozen_param229 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param234
    _frozen_param234 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param235
    _frozen_param235 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param241
    _frozen_param241 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param245
    _frozen_param245 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param247
    _frozen_param247 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param251
    _frozen_param251 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param255
    _frozen_param255 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param257
    _frozen_param257 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param259
    _frozen_param259 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    global _frozen_param265
    _frozen_param265 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param270
    _frozen_param270 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param275
    _frozen_param275 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param281
    _frozen_param281 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param285
    _frozen_param285 = rand_strided((1, 48, 128), (6144, 128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((1, 48, 128), (6144, 128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param287
    _frozen_param287 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param396
    _frozen_param396 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param384
    _frozen_param384 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param291
    _frozen_param291 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param397
    _frozen_param397 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param398
    _frozen_param398 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param385
    _frozen_param385 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param399
    _frozen_param399 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param301
    _frozen_param301 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param302
    _frozen_param302 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param303
    _frozen_param303 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param400
    _frozen_param400 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param386
    _frozen_param386 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param306
    _frozen_param306 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param307
    _frozen_param307 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param401
    _frozen_param401 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param309
    _frozen_param309 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param310
    _frozen_param310 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param311
    _frozen_param311 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param402
    _frozen_param402 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param387
    _frozen_param387 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param315
    _frozen_param315 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param403
    _frozen_param403 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param317
    _frozen_param317 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param319
    _frozen_param319 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param404
    _frozen_param404 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param388
    _frozen_param388 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param322
    _frozen_param322 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param323
    _frozen_param323 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param405
    _frozen_param405 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param325
    _frozen_param325 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param326
    _frozen_param326 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param327
    _frozen_param327 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param406
    _frozen_param406 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param389
    _frozen_param389 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param330
    _frozen_param330 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param331
    _frozen_param331 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param407
    _frozen_param407 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param333
    _frozen_param333 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param334
    _frozen_param334 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param408
    _frozen_param408 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param390
    _frozen_param390 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param409
    _frozen_param409 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param341
    _frozen_param341 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param342
    _frozen_param342 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param343
    _frozen_param343 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param410
    _frozen_param410 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param391
    _frozen_param391 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param346
    _frozen_param346 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param347
    _frozen_param347 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param411
    _frozen_param411 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param350
    _frozen_param350 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param351
    _frozen_param351 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param412
    _frozen_param412 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param392
    _frozen_param392 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param355
    _frozen_param355 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param413
    _frozen_param413 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param357
    _frozen_param357 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param358
    _frozen_param358 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param359
    _frozen_param359 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param414
    _frozen_param414 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param393
    _frozen_param393 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param362
    _frozen_param362 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param415
    _frozen_param415 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param365
    _frozen_param365 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param366
    _frozen_param366 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param367
    _frozen_param367 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param416
    _frozen_param416 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param394
    _frozen_param394 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param371
    _frozen_param371 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param417
    _frozen_param417 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param373
    _frozen_param373 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param375
    _frozen_param375 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param418
    _frozen_param418 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param395
    _frozen_param395 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param378
    _frozen_param378 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param379
    _frozen_param379 = rand_strided((128, 18), (18, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param419
    _frozen_param419 = rand_strided((256, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param382
    _frozen_param382 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param383
    _frozen_param383 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((1, 48), (48, 1), device='cuda:0', dtype=torch.int64)
    return [arg285_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

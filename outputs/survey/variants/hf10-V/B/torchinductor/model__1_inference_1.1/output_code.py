# AOT ID: ['1_inference']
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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (49152, 576) (576, 1) 73cb85b4ef30
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4f710
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4f4d0
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4ee70
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4f050
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4edb0
_frozen_param24 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4ea50
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4e750
_frozen_param33 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb86643710
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb99ad1c10
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb86643a70
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb86643950
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb86643dd0
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb86643cb0
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb9991c3b0
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18050
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18470
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18350
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18770
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18650
_frozen_param87 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d18ad0
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d189b0
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85b4fcb0
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc0110
_frozen_param105 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc0530
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc06b0
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc0dd0
_frozen_param118 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc0ad0
_frozen_param123 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1010
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc10d0
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1910
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1850
_frozen_param141 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1f70
_frozen_param145 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1eb0
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc2750
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb873df650
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb99a23050
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb8675aab0
_frozen_param168 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865bbbf0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865ba210
_frozen_param177 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865c2870
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865c1550
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865c3b90
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb865cc3b0
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb99a127b0
_frozen_param199 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb99a12db0
_frozen_param204 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc3cb0
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb99a12330
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc3dd0
_frozen_param217 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc3650
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc3770
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc2e70
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc3110
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc2810
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc2ab0
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc21b0
_frozen_param249 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85bc1d90
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d1aed0
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d1b470
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d1b230
_frozen_param267 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d1b710
_frozen_param271 = None  # device(type='cuda', index=0) torch.float32 (576,) (1,) 73cb85d1b590
_frozen_param272 = None  # device(type='cuda', index=0) torch.float32 (32,) (1,) 73cb85b15e50
_frozen_param484 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccfddfd0
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cdf9e4d0
_frozen_param485 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd064ed0
_frozen_param279 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd835fd0
_frozen_param486 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd08b3d0
_frozen_param283 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cdf9c0d0
_frozen_param487 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd0892d0
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd8360d0
_frozen_param488 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd08b4d0
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd835ed0
_frozen_param489 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd089250
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd836450
_frozen_param490 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cdf9d7d0
_frozen_param297 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd8362d0
_frozen_param491 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd08b550
_frozen_param300 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd8367d0
_frozen_param492 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd0ff2d0
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd836650
_frozen_param493 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd28c2d0
_frozen_param307 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd836b50
_frozen_param494 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd021150
_frozen_param311 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd8369d0
_frozen_param495 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd0207d0
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd836ed0
_frozen_param496 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd040a50
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd836d50
_frozen_param497 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd147850
_frozen_param321 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd837250
_frozen_param498 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8cd042c50
_frozen_param325 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd8370d0
_frozen_param499 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8cd0429d0
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd8375d0
_frozen_param500 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf2fdd0
_frozen_param332 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd837450
_frozen_param501 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf2fbd0
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd837950
_frozen_param502 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf2fed0
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd8377d0
_frozen_param503 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf2fe50
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd837cd0
_frozen_param504 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90050
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd837b50
_frozen_param505 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf2ff50
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd6480d0
_frozen_param506 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90150
_frozen_param353 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd837ed0
_frozen_param507 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf900d0
_frozen_param356 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd648450
_frozen_param508 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90250
_frozen_param360 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd6482d0
_frozen_param509 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf901d0
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd6487d0
_frozen_param510 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90350
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd648650
_frozen_param511 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf902d0
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd648b50
_frozen_param512 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90450
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd6489d0
_frozen_param513 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf903d0
_frozen_param377 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd648ed0
_frozen_param514 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90550
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd648d50
_frozen_param515 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf904d0
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd649250
_frozen_param516 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90650
_frozen_param388 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd6490d0
_frozen_param517 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf905d0
_frozen_param391 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd6495d0
_frozen_param518 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90750
_frozen_param395 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd649450
_frozen_param519 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf906d0
_frozen_param398 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd649950
_frozen_param520 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90850
_frozen_param402 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd6497d0
_frozen_param521 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf907d0
_frozen_param405 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd649cd0
_frozen_param522 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90950
_frozen_param409 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd649b50
_frozen_param523 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf908d0
_frozen_param412 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64a050
_frozen_param524 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90a50
_frozen_param416 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd649ed0
_frozen_param525 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf909d0
_frozen_param419 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64a3d0
_frozen_param526 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90b50
_frozen_param423 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64a250
_frozen_param527 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90ad0
_frozen_param426 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64a750
_frozen_param528 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90c50
_frozen_param430 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64a5d0
_frozen_param529 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90bd0
_frozen_param433 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64aad0
_frozen_param530 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90d50
_frozen_param437 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64a950
_frozen_param531 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90cd0
_frozen_param440 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64ae50
_frozen_param532 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90e50
_frozen_param444 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64acd0
_frozen_param533 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90dd0
_frozen_param447 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64b1d0
_frozen_param534 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf90f50
_frozen_param451 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64b050
_frozen_param535 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90ed0
_frozen_param454 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64b550
_frozen_param536 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf91050
_frozen_param458 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64b3d0
_frozen_param537 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf90fd0
_frozen_param461 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64b8d0
_frozen_param538 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf91150
_frozen_param465 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64b750
_frozen_param539 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf910d0
_frozen_param468 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64bc50
_frozen_param540 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf91250
_frozen_param472 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64bad0
_frozen_param541 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf911d0
_frozen_param475 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64c050
_frozen_param542 = None  # device(type='cuda', index=0) torch.float32 (576, 960) (960, 1) 73c8ccf91350
_frozen_param479 = None  # device(type='cuda', index=0) torch.float32 (576, 576) (1, 576) 73c8cd64be50
_frozen_param543 = None  # device(type='cuda', index=0) torch.float32 (576, 3072) (3072, 1) 73c8ccf912d0
_frozen_param482 = None  # device(type='cuda', index=0) torch.float32 (1536, 576) (1, 1536) 73c8cd64c3d0
_frozen_param483 = None  # device(type='cuda', index=0) torch.float32 (576, 49152) (1, 576) 73c8cd64c450


# kernel path: /workspace/work/survey/cache/gt/cgtxve525k5qb6syo27nn2ne572thz72ir2aye5hka5dknvab5bw.py
# Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add_3, rsqrt, hidden_states_1, hidden_states_2], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_3 => add_3
#   hidden_states_1 => mul_3
#   hidden_states_2 => mul_4
#   inputs_embeds => embedding
#   pow_1 => pow_1
#   rsqrt => rsqrt
#   variance => mean
# Graph fragment:
#   %arg273_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg273_1]
#   %_frozen_param0 : Tensor "f32[49152, 576][576, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %buf0 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf0]
#   %embedding : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg273_1), kwargs = {})
#   %pow_1 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding, 2), kwargs = {})
#   %mean : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %mul_3), kwargs = {})
#   return %buf0,%mul_4,%embedding
triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0 = async_compile.triton('triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 592128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 576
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 49152)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 49152")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 576*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp9 = tl.full([1, 1], 576.0, tl.float32)
    tmp10 = (tmp7 / tmp9)
    tmp11 = tl.full([1, 1], 1e-05, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp2 * tmp13
    tmp15 = tmp8 * tmp14
    tl.store(out_ptr1 + (r0_1 + 576*x0), tmp15, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 576*x0), tmp2, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uk/cuk25oczu3sakl4h46bx2h6bpjuiqstd7u7nzdhh42kkqmincu2z.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
# Source node to ATen node mapping:
#   first_dummy_value => sub
#   getitem => slice_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
# Graph fragment:
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   return %sub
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
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
# Source node to ATen node mapping:
#   first_dummy_value => sub
#   getitem => slice_1
#   position_diff => cat
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
# Graph fragment:
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub, %expand], -1), kwargs = {})
#   return %buf4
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
#   packed_sequence_mask => cumsum
#   position_diff => slice_2, slice_3, sub_1
# Graph fragment:
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0" = PlaceHolder[target=cat]
#   %slice_3 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 1, 33), kwargs = {})
#   %slice_2 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 0, 32), kwargs = {})
#   %sub_1 : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_3, %slice_2), kwargs = {})
#   %ne : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_1, 1), kwargs = {})
#   %cumsum : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cumsum.default](args = (%ne, -1), kwargs = {})
#   return %cumsum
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


# kernel path: /workspace/work/survey/cache/vk/cvkfgl6eea4e2np56t3kdtc5xpwy5gxeeo44uov2hjohj4fujype.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   attention_mask => expand_2
#   attn_output => full_default_1, full_default_2, where
#   batch_arange => iota_1
#   batch_indices => unsqueeze_1, unsqueeze_2, unsqueeze_3
#   eq => eq
#   getitem_5 => index
#   getitem_6 => index_1
#   getitem_7 => index_2
#   getitem_8 => index_3
#   kv_indices => unsqueeze_9
#   le => le
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
#   q_indices => unsqueeze_5, unsqueeze_6
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
# Graph fragment:
#   %cumsum : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=cumsum]
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   return %where
triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4 = async_compile.triton('triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 32)
    x3 = xindex // 32
    x2 = xindex // 1024
    x4 = xindex
    tmp7 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (x0 + 32*x2), xmask, eviction_policy='evict_last')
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
    tmp12 = tl.full([1], float("-inf"), tl.float32)
    tmp13 = tl.where(tmp10, tmp11, tmp12)
    tl.store(out_ptr0 + (x4), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4c/c4cogvpgex2jzzneigwbmyhrq2wmtbvowaf765lu7flva7oi53uk.py
# Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => expand_2
#   attn_output => _scaled_dot_product_efficient_attention, expand_6, full_default_1, full_default_2, where
#   batch_arange => iota_1
#   batch_indices => unsqueeze_1, unsqueeze_2, unsqueeze_3
#   cat_1 => cat_1
#   cat_2 => cat_2
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   eq => eq
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_14 => unsqueeze_14
#   getitem_15 => unsqueeze_15
#   getitem_5 => index
#   getitem_6 => index_1
#   getitem_7 => index_2
#   getitem_8 => index_3
#   getitem_9 => unsqueeze_10
#   hidden_states_3 => expand_4
#   hidden_states_4 => expand_5
#   k_embed => add_5
#   key => clone_2, view_10
#   key_states => permute_3
#   kv_indices => unsqueeze_9
#   le => le
#   linear => view_2
#   linear_1 => view_5
#   linear_2 => view_8
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   neg => neg
#   neg_1 => neg_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
#   q_embed => add_4
#   q_indices => unsqueeze_5, unsqueeze_6
#   query_states => permute_1
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   value => clone_3, view_11
#   value_states => permute_5
#   view => view_3
#   view_1 => view_6
#   view_2 => view_9
#   x1 => slice_4
#   x1_1 => slice_6
#   x2 => slice_5
#   x2_1 => slice_7
# Graph fragment:
#   %mm_default_59 : Tensor "f32[64, 960][960, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %_frozen_param272 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=_frozen_param272]
#   %split_with_sizes_default_59 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_59, [192, 576, 192], 1), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 576][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_265, [2, 32, 576]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 9, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 64]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 9, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %arg272_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 32][1024, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 32][1024, 32, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 32]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 32][2048, 64, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 64]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_1, %unsqueeze_12), kwargs = {})
#   %slice_5 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 32, 9223372036854775807), kwargs = {})
#   %neg : Tensor "f32[2, 9, 32, 32][9216, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_5,), kwargs = {})
#   %slice_4 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 0, 32), kwargs = {})
#   %cat_1 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_4], -1), kwargs = {})
#   %sin : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_4 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_266, [2, 32, 192]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, -1, 64]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 1, 3]), kwargs = {})
#   %mul_7 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_3, %unsqueeze_12), kwargs = {})
#   %slice_7 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 32, 9223372036854775807), kwargs = {})
#   %neg_1 : Tensor "f32[2, 3, 32, 32][3072, 32, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_7,), kwargs = {})
#   %slice_6 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 0, 32), kwargs = {})
#   %cat_2 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_6], -1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_2, %unsqueeze_13), kwargs = {})
#   %add_5 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[2, 3, 1, 32, 64][6144, 64, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 2), kwargs = {})
#   %expand_4 : Tensor "f32[2, 3, 3, 32, 64][6144, 64, 0, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_14, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_10 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [2, 9, 32, 64]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_264, [2, 32, 192]), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [2, 32, -1, 64]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[2, 3, 1, 32, 64][30720, 64, 30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_5, 2), kwargs = {})
#   %expand_5 : Tensor "f32[2, 3, 3, 32, 64][30720, 64, 0, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_15, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_3 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_11 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [2, 9, 32, 64]), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   %expand_6 : Tensor "f32[2, 9, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 9, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%add_4, %view_10, %view_11, %expand_6, False), kwargs = {scale: 0.125})
#   return %buf8
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 737408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x4 = (xindex % 576)
    x5 = xindex // 576
    x7 = xindex
    x2 = ((xindex // 576) % 32)
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 9)
    tmp0 = tl.load(in_ptr0 + (192 + x4 + 960*x5), None)
    tmp1 = tl.load(in_ptr1 + ((x7 % 32)), None, eviction_policy='evict_last')
    tmp2 = (x2).to(tl.float32)
    tmp3 = (tmp2).to(tl.float32)
    tmp4 = tmp3 * tmp1
    tmp5 = tl_math.cos(tmp4)
    tmp6 = tmp0 * tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 32, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr0 + (224 + 64*x1 + 960*x5 + (x0)), tmp13, eviction_policy='evict_last', other=0.0)
    tmp15 = -tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp7 >= tmp12
    tmp19 = tl.full([1], 64, tl.int64)
    tmp20 = tmp7 < tmp19
    tmp21 = tl.load(in_ptr0 + (192 + 64*x1 + 960*x5 + ((-32) + x0)), tmp18, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp13, tmp17, tmp21)
    tmp23 = tl_math.sin(tmp4)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x7), tmp25, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zy/czyvr4yuq5fvnoahpjmw6kbv4oeqdodqmjl6q3vjh33d2wiagjgg.py
# Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => expand_2
#   attn_output => _scaled_dot_product_efficient_attention, expand_6, full_default_1, full_default_2, where
#   batch_arange => iota_1
#   batch_indices => unsqueeze_1, unsqueeze_2, unsqueeze_3
#   cat_1 => cat_1
#   cat_2 => cat_2
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   eq => eq
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_14 => unsqueeze_14
#   getitem_15 => unsqueeze_15
#   getitem_5 => index
#   getitem_6 => index_1
#   getitem_7 => index_2
#   getitem_8 => index_3
#   getitem_9 => unsqueeze_10
#   hidden_states_3 => expand_4
#   hidden_states_4 => expand_5
#   k_embed => add_5
#   key => clone_2, view_10
#   key_states => permute_3
#   kv_indices => unsqueeze_9
#   le => le
#   linear => view_2
#   linear_1 => view_5
#   linear_2 => view_8
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   neg => neg
#   neg_1 => neg_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
#   q_embed => add_4
#   q_indices => unsqueeze_5, unsqueeze_6
#   query_states => permute_1
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   value => clone_3, view_11
#   value_states => permute_5
#   view => view_3
#   view_1 => view_6
#   view_2 => view_9
#   x1 => slice_4
#   x1_1 => slice_6
#   x2 => slice_5
#   x2_1 => slice_7
# Graph fragment:
#   %mm_default_59 : Tensor "f32[64, 960][960, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %_frozen_param272 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=_frozen_param272]
#   %split_with_sizes_default_59 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_59, [192, 576, 192], 1), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 576][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_265, [2, 32, 576]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 9, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 64]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 9, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %arg272_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 32][1024, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 32][1024, 32, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 32]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 32][2048, 64, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 64]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_1, %unsqueeze_12), kwargs = {})
#   %slice_5 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 32, 9223372036854775807), kwargs = {})
#   %neg : Tensor "f32[2, 9, 32, 32][9216, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_5,), kwargs = {})
#   %slice_4 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 0, 32), kwargs = {})
#   %cat_1 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_4], -1), kwargs = {})
#   %sin : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_4 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_266, [2, 32, 192]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, -1, 64]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 1, 3]), kwargs = {})
#   %mul_7 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_3, %unsqueeze_12), kwargs = {})
#   %slice_7 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 32, 9223372036854775807), kwargs = {})
#   %neg_1 : Tensor "f32[2, 3, 32, 32][3072, 32, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_7,), kwargs = {})
#   %slice_6 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 0, 32), kwargs = {})
#   %cat_2 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_6], -1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_2, %unsqueeze_13), kwargs = {})
#   %add_5 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[2, 3, 1, 32, 64][6144, 64, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 2), kwargs = {})
#   %expand_4 : Tensor "f32[2, 3, 3, 32, 64][6144, 64, 0, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_14, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_10 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [2, 9, 32, 64]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_264, [2, 32, 192]), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [2, 32, -1, 64]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[2, 3, 1, 32, 64][30720, 64, 30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_5, 2), kwargs = {})
#   %expand_5 : Tensor "f32[2, 3, 3, 32, 64][30720, 64, 0, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_15, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_3 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_11 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [2, 9, 32, 64]), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   %expand_6 : Tensor "f32[2, 9, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 9, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%add_4, %view_10, %view_11, %expand_6, False), kwargs = {scale: 0.125})
#   return %buf9
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 737408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 32)
    x2 = ((xindex // 2048) % 9)
    x3 = xindex // 18432
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (768 + x0 + 64*(x2 // 3) + 960*x1 + 30720*x3), None)
    tmp1 = tl.load(in_ptr1 + ((x5 % 32)), None, eviction_policy='evict_last')
    tmp2 = (x1).to(tl.float32)
    tmp3 = (tmp2).to(tl.float32)
    tmp4 = tmp3 * tmp1
    tmp5 = tl_math.cos(tmp4)
    tmp6 = tmp0 * tmp5
    tmp7 = (x0).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x0).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 32, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr0 + (800 + 64*(x2 // 3) + 960*x1 + 30720*x3 + (x0)), tmp13, eviction_policy='evict_last', other=0.0)
    tmp15 = -tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tmp7 >= tmp12
    tmp19 = tl.full([1], 64, tl.int64)
    tmp20 = tmp7 < tmp19
    tmp21 = tl.load(in_ptr0 + (768 + 64*(x2 // 3) + 960*x1 + 30720*x3 + ((-32) + x0)), tmp18, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp13, tmp17, tmp21)
    tmp23 = tl_math.sin(tmp4)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x5), tmp25, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pi/cpiu35kn3wsscdt4ywrs7blkarhhdwxmxp3gwgdkb5qhseqr6m7t.py
# Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => expand_2
#   attn_output => _scaled_dot_product_efficient_attention, expand_6, full_default_1, full_default_2, where
#   batch_arange => iota_1
#   batch_indices => unsqueeze_1, unsqueeze_2, unsqueeze_3
#   cat_1 => cat_1
#   cat_2 => cat_2
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   eq => eq
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_14 => unsqueeze_14
#   getitem_15 => unsqueeze_15
#   getitem_5 => index
#   getitem_6 => index_1
#   getitem_7 => index_2
#   getitem_8 => index_3
#   getitem_9 => unsqueeze_10
#   hidden_states_3 => expand_4
#   hidden_states_4 => expand_5
#   k_embed => add_5
#   key => clone_2, view_10
#   key_states => permute_3
#   kv_indices => unsqueeze_9
#   le => le
#   linear => view_2
#   linear_1 => view_5
#   linear_2 => view_8
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   neg => neg
#   neg_1 => neg_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
#   q_embed => add_4
#   q_indices => unsqueeze_5, unsqueeze_6
#   query_states => permute_1
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   value => clone_3, view_11
#   value_states => permute_5
#   view => view_3
#   view_1 => view_6
#   view_2 => view_9
#   x1 => slice_4
#   x1_1 => slice_6
#   x2 => slice_5
#   x2_1 => slice_7
# Graph fragment:
#   %mm_default_59 : Tensor "f32[64, 960][960, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %split_with_sizes_default_59 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_59, [192, 576, 192], 1), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 576][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_265, [2, 32, 576]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 9, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 64]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 9, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %arg272_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 32][1024, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 32][1024, 32, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 32]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 32][2048, 64, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 64]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_1, %unsqueeze_12), kwargs = {})
#   %slice_5 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 32, 9223372036854775807), kwargs = {})
#   %neg : Tensor "f32[2, 9, 32, 32][9216, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_5,), kwargs = {})
#   %slice_4 : Tensor "f32[2, 9, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_1, 3, 0, 32), kwargs = {})
#   %cat_1 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_4], -1), kwargs = {})
#   %sin : Tensor "f32[1, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 64][2048, 2048, 64, 1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_4 : Tensor "f32[2, 9, 32, 64][18432, 64, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_266, [2, 32, 192]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, -1, 64]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 1, 3]), kwargs = {})
#   %mul_7 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_3, %unsqueeze_12), kwargs = {})
#   %slice_7 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 32, 9223372036854775807), kwargs = {})
#   %neg_1 : Tensor "f32[2, 3, 32, 32][3072, 32, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_7,), kwargs = {})
#   %slice_6 : Tensor "f32[2, 3, 32, 32][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%permute_3, 3, 0, 32), kwargs = {})
#   %cat_2 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_6], -1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 3, 32, 64][6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_2, %unsqueeze_13), kwargs = {})
#   %add_5 : Tensor "f32[2, 3, 32, 64][6144, 64, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[2, 3, 1, 32, 64][6144, 64, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_5, 2), kwargs = {})
#   %expand_4 : Tensor "f32[2, 3, 3, 32, 64][6144, 64, 0, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_14, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_10 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [2, 9, 32, 64]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 192][30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_264, [2, 32, 192]), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 3, 64][30720, 960, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [2, 32, -1, 64]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 3, 32, 64][30720, 64, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[2, 3, 1, 32, 64][30720, 64, 30720, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_5, 2), kwargs = {})
#   %expand_5 : Tensor "f32[2, 3, 3, 32, 64][30720, 64, 0, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_15, [2, 3, 3, 32, 64]), kwargs = {})
#   %clone_3 : Tensor "f32[2, 3, 3, 32, 64][18432, 6144, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_11 : Tensor "f32[2, 9, 32, 64][18432, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [2, 9, 32, 64]), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   %expand_6 : Tensor "f32[2, 9, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 9, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%add_4, %view_10, %view_11, %expand_6, False), kwargs = {scale: 0.125})
#   return %buf10
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 442368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 32)
    x2 = ((xindex // 2048) % 9)
    x3 = xindex // 18432
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*(x2 // 3) + 960*x1 + 30720*x3), None)
    tl.store(out_ptr0 + (x4), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4z/c4zehrexbudgkmdoolxc3mjrc5k5xbmcn7nu2onas3xv6gglzksm.py
# Topologically Sorted Source Nodes: [hidden_states_5, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, hidden_states_8], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_7 => add_7
#   hidden_states_5 => view_18
#   hidden_states_7 => mul_9
#   hidden_states_8 => mul_10
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   variance_1 => mean_1
# Graph fragment:
#   %addmm_default_59 : Tensor "f32[64, 576][576, 1]cuda:0" = PlaceHolder[target=addmm_default_59]
#   %_frozen_param6 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %buf18 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf18]
#   %view_18 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default_59, [2, 32, 576]), kwargs = {})
#   %pow_2 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_18, 2), kwargs = {})
#   %mean_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_18, %rsqrt_1), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg6_1, %mul_9), kwargs = {})
#   return %buf18,%mul_10
triton_per_fused_add_mean_mul_pow_rsqrt_view_8 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 444672}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_8(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 576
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 576*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(r0_mask & xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 576.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-05, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(out_ptr1 + (r0_1 + 576*x0), tmp13, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tw/ctw36myhfkldqvjsdwtyygiieapp7xlcypkzynb3v7ldulomdyem.py
# Topologically Sorted Source Nodes: [linear_4, silu, linear_5, mul_11], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
# Source node to ATen node mapping:
#   linear_4 => view_20
#   linear_5 => view_22
#   mul_11 => mul_11
#   silu => add_8, div, exp, neg_2
# Graph fragment:
#   %mm_default_58 : Tensor "f32[64, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_58]
#   %split_with_sizes_default_58 : [num_users=2] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_58, [1536, 1536], 1), kwargs = {})
#   %view_20 : Tensor "f32[2, 32, 1536][98304, 3072, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_263, [2, 32, 1536]), kwargs = {})
#   %neg_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_20,), kwargs = {})
#   %exp : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_20, %add_8), kwargs = {})
#   %view_22 : Tensor "f32[2, 32, 1536][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_262, [2, 32, 1536]), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %view_22), kwargs = {})
#   return %mul_11
triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9 = async_compile.triton('triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 1536)
    x1 = xindex // 1536
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (1536 + x0 + 3072*x1), None)
    tmp6 = tl.load(in_ptr0 + (x0 + 3072*x1), None)
    tmp1 = -tmp0
    tmp2 = libdevice.exp(tmp1)
    tmp3 = tl.full([1], 1.0, tl.float32)
    tmp4 = tmp2 + tmp3
    tmp5 = (tmp0 / tmp4)
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wg/cwgpf72hlqk2dsmrjmaeya7jjowa55jmisrz43onfzyrdis2il2o.py
# Topologically Sorted Source Nodes: [hidden_states_299, pow_61, variance_60, add_183, rsqrt_60, hidden_states_301, hidden_states_302], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_183 => add_213
#   hidden_states_299 => view_810
#   hidden_states_301 => mul_273
#   hidden_states_302 => mul_274
#   pow_61 => pow_61
#   rsqrt_60 => rsqrt_60
#   variance_60 => mean_60
# Graph fragment:
#   %addmm_default : Tensor "f32[64, 576][576, 1]cuda:0" = PlaceHolder[target=addmm_default]
#   %_frozen_param271 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=_frozen_param271]
#   %buf516 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf516]
#   %view_810 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default, [2, 32, 576]), kwargs = {})
#   %pow_61 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_810, 2), kwargs = {})
#   %mean_60 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_61, [-1], True), kwargs = {})
#   %add_213 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_60, 1e-05), kwargs = {})
#   %rsqrt_60 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_213,), kwargs = {})
#   %mul_273 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_810, %rsqrt_60), kwargs = {})
#   %mul_274 : Tensor "f32[2, 32, 576][18432, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg271_1, %mul_273), kwargs = {})
#   return %buf516,%mul_274
triton_per_fused_add_mean_mul_pow_rsqrt_view_10 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_10', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 444672}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_10(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 576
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 576*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(r0_mask & xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 576.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-05, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(in_out_ptr0 + (r0_1 + 576*x0), tmp13, r0_mask & xmask)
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
        arg273_1, = args
        args.clear()
        assert_size_stride(arg273_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg273_1 = copy_if_misaligned(arg273_1)
            buf1 = empty_strided_cuda((2, 32, 576), (18432, 576, 1), torch.float32)
            buf16 = empty_strided_cuda((2, 32, 576), (18432, 576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add_3, rsqrt, hidden_states_1, hidden_states_2], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0.run(arg273_1, _frozen_param0, _frozen_param1, buf1, buf16, 64, 576, stream=raw_stream0)
            del arg273_1
            buf2 = empty_strided_cuda((64, 960), (960, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add_3, rsqrt, hidden_states_1, hidden_states_2, linear], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf1, (64, 576), (576, 1), 0), _frozen_param484, out=buf2)
            buf5 = empty_strided_cuda((2, 33), (33, 1), torch.int64)
            buf3 = reinterpret_tensor(buf5, (2, 1), (33, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_slice_sub_unsqueeze_1.run(buf3, 2, stream=raw_stream0)
            buf4 = reinterpret_tensor(buf5, (2, 32), (33, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2.run(buf4, 64, stream=raw_stream0)
            buf6 = empty_strided_cuda((2, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cumsum_ne_slice_sub_3.run(buf5, buf6, 2, 32, stream=raw_stream0)
            del buf3
            del buf4
            del buf5
            buf7 = empty_strided_cuda((2, 1, 32, 32), (1024, 1, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4.run(buf6, buf7, 2048, stream=raw_stream0)
            del buf6
            buf8 = reinterpret_tensor(buf1, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf2, _frozen_param272, buf8, 36864, stream=raw_stream0)
            buf9 = empty_strided_cuda((2, 9, 32, 64), (18432, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf2, _frozen_param272, buf9, 36864, stream=raw_stream0)
            buf10 = empty_strided_cuda((2, 9, 32, 64), (18432, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf2, buf10, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [linear, view, query_states, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_5, x2, neg, x1, cat_1, sin_1, sin_3, mul_6, q_embed, linear_1, view_1, key_states, mul_7, x2_1, neg_1, x1_1, cat_2, mul_8, k_embed, getitem_14, hidden_states_3, key, linear_2, view_2, value_states, getitem_15, hidden_states_4, value, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg, aten.expand, aten.clone, aten.new_ones, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf8, buf9, buf10, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf10
            buf12 = buf11[0]
            assert_tensor_metadata(buf12, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf12, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf11
            buf17 = reinterpret_tensor(buf9, (64, 576), (576, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, flatten, transpose_3, reshape_3, attn_output_4, add_6], Original ATen: [aten.embedding, aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(reinterpret_tensor(buf16, (64, 576), (576, 1), 0), reinterpret_tensor(buf12, (64, 576), (576, 1), 0), _frozen_param276, alpha=1, beta=1, out=buf17)
            buf19 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, hidden_states_8], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf17, _frozen_param6, buf19, 64, 576, stream=raw_stream0)
            buf20 = empty_strided_cuda((64, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_5, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, hidden_states_8, linear_4], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf19, (64, 576), (576, 1), 0), _frozen_param485, out=buf20)
            buf21 = empty_strided_cuda((2, 32, 1536), (49152, 1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_4, silu, linear_5, mul_11], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf20, buf21, 98304, stream=raw_stream0)
            buf22 = reinterpret_tensor(buf19, (64, 576), (576, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, flatten_2, linear_4, silu, linear_5, mul_11, down_proj, add_8], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf17, reinterpret_tensor(buf21, (64, 1536), (1536, 1), 0), _frozen_param279, alpha=1, beta=1, out=buf22)
            buf24 = reinterpret_tensor(buf17, (2, 32, 576), (18432, 576, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, pow_3, variance_2, add_9, rsqrt_2, hidden_states_11, hidden_states_12], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf22, _frozen_param10, buf24, 64, 576, stream=raw_stream0)
            buf25 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, pow_3, variance_2, add_9, rsqrt_2, hidden_states_11, hidden_states_12, linear_7], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf24, (64, 576), (576, 1), 0), _frozen_param486, out=buf25)
            buf26 = reinterpret_tensor(buf24, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_7, view_3, query_states_1, mul_14, x2_2, neg_2, x1_2, cat_3, mul_15, q_embed_1, linear_8, view_4, key_states_1, mul_16, x2_3, neg_3, x1_3, cat_4, mul_17, k_embed_1, getitem_20, hidden_states_13, key_1, linear_9, view_5, value_states_1, getitem_21, hidden_states_14, value_1, attn_output_5], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf25, _frozen_param272, buf26, 36864, stream=raw_stream0)
            buf27 = reinterpret_tensor(buf12, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_7, view_3, query_states_1, mul_14, x2_2, neg_2, x1_2, cat_3, mul_15, q_embed_1, linear_8, view_4, key_states_1, mul_16, x2_3, neg_3, x1_3, cat_4, mul_17, k_embed_1, getitem_20, hidden_states_13, key_1, linear_9, view_5, value_states_1, getitem_21, hidden_states_14, value_1, attn_output_5], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf25, _frozen_param272, buf27, 36864, stream=raw_stream0)
            buf28 = reinterpret_tensor(buf8, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_7, view_3, query_states_1, mul_14, x2_2, neg_2, x1_2, cat_3, mul_15, q_embed_1, linear_8, view_4, key_states_1, mul_16, x2_3, neg_3, x1_3, cat_4, mul_17, k_embed_1, getitem_20, hidden_states_13, key_1, linear_9, view_5, value_states_1, getitem_21, hidden_states_14, value_1, attn_output_5], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf25, buf28, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_7, view_3, query_states_1, mul_14, x2_2, neg_2, x1_2, cat_3, mul_15, q_embed_1, linear_8, view_4, key_states_1, mul_16, x2_3, neg_3, x1_3, cat_4, mul_17, k_embed_1, getitem_20, hidden_states_13, key_1, linear_9, view_5, value_states_1, getitem_21, hidden_states_14, value_1, attn_output_5], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf29 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf26, buf27, buf28, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf26
            buf30 = buf29[0]
            assert_tensor_metadata(buf30, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf30, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf29
            buf34 = reinterpret_tensor(buf28, (64, 576), (576, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, flatten_4, transpose_7, reshape_7, attn_output_9, add_12], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf22, reinterpret_tensor(buf30, (64, 576), (576, 1), 0), _frozen_param283, alpha=1, beta=1, out=buf34)
            buf36 = reinterpret_tensor(buf30, (2, 32, 576), (18432, 576, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_15, pow_4, variance_3, add_13, rsqrt_3, hidden_states_17, hidden_states_18], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf34, _frozen_param15, buf36, 64, 576, stream=raw_stream0)
            buf37 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_15, pow_4, variance_3, add_13, rsqrt_3, hidden_states_17, hidden_states_18, linear_11], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf36, (64, 576), (576, 1), 0), _frozen_param487, out=buf37)
            buf38 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [linear_11, silu_1, linear_12, mul_20], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf37, buf38, 98304, stream=raw_stream0)
            buf39 = reinterpret_tensor(buf36, (64, 576), (576, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_15, flatten_6, linear_11, silu_1, linear_12, mul_20, down_proj_1, add_14], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf34, reinterpret_tensor(buf38, (64, 1536), (1536, 1), 0), _frozen_param286, alpha=1, beta=1, out=buf39)
            buf41 = reinterpret_tensor(buf34, (2, 32, 576), (18432, 576, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, pow_5, variance_4, add_15, rsqrt_4, hidden_states_21, hidden_states_22], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf39, _frozen_param19, buf41, 64, 576, stream=raw_stream0)
            buf42 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, pow_5, variance_4, add_15, rsqrt_4, hidden_states_21, hidden_states_22, linear_14], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf41, (64, 576), (576, 1), 0), _frozen_param488, out=buf42)
            buf43 = reinterpret_tensor(buf41, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_14, view_6, query_states_2, mul_23, x2_4, neg_4, x1_4, cat_5, mul_24, q_embed_2, linear_15, view_7, key_states_2, mul_25, x2_5, neg_5, x1_5, cat_6, mul_26, k_embed_2, getitem_26, hidden_states_23, key_2, linear_16, view_8, value_states_2, getitem_27, hidden_states_24, value_2, attn_output_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf42, _frozen_param272, buf43, 36864, stream=raw_stream0)
            buf44 = reinterpret_tensor(buf22, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_14, view_6, query_states_2, mul_23, x2_4, neg_4, x1_4, cat_5, mul_24, q_embed_2, linear_15, view_7, key_states_2, mul_25, x2_5, neg_5, x1_5, cat_6, mul_26, k_embed_2, getitem_26, hidden_states_23, key_2, linear_16, view_8, value_states_2, getitem_27, hidden_states_24, value_2, attn_output_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf42, _frozen_param272, buf44, 36864, stream=raw_stream0)
            buf45 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_14, view_6, query_states_2, mul_23, x2_4, neg_4, x1_4, cat_5, mul_24, q_embed_2, linear_15, view_7, key_states_2, mul_25, x2_5, neg_5, x1_5, cat_6, mul_26, k_embed_2, getitem_26, hidden_states_23, key_2, linear_16, view_8, value_states_2, getitem_27, hidden_states_24, value_2, attn_output_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf42, buf45, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_14, view_6, query_states_2, mul_23, x2_4, neg_4, x1_4, cat_5, mul_24, q_embed_2, linear_15, view_7, key_states_2, mul_25, x2_5, neg_5, x1_5, cat_6, mul_26, k_embed_2, getitem_26, hidden_states_23, key_2, linear_16, view_8, value_states_2, getitem_27, hidden_states_24, value_2, attn_output_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf46 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf43, buf44, buf45, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf43
            buf47 = buf46[0]
            assert_tensor_metadata(buf47, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf47, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf46
            buf51 = reinterpret_tensor(buf45, (64, 576), (576, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, flatten_8, transpose_11, reshape_11, attn_output_14, add_18], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf39, reinterpret_tensor(buf47, (64, 576), (576, 1), 0), _frozen_param290, alpha=1, beta=1, out=buf51)
            buf53 = reinterpret_tensor(buf47, (2, 32, 576), (18432, 576, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, pow_6, variance_5, add_19, rsqrt_5, hidden_states_27, hidden_states_28], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf51, _frozen_param24, buf53, 64, 576, stream=raw_stream0)
            buf54 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, pow_6, variance_5, add_19, rsqrt_5, hidden_states_27, hidden_states_28, linear_18], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf53, (64, 576), (576, 1), 0), _frozen_param489, out=buf54)
            buf55 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [linear_18, silu_2, linear_19, mul_29], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf54, buf55, 98304, stream=raw_stream0)
            buf56 = reinterpret_tensor(buf53, (64, 576), (576, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, flatten_10, linear_18, silu_2, linear_19, mul_29, down_proj_2, add_20], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf51, reinterpret_tensor(buf55, (64, 1536), (1536, 1), 0), _frozen_param293, alpha=1, beta=1, out=buf56)
            buf58 = reinterpret_tensor(buf51, (2, 32, 576), (18432, 576, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, pow_7, variance_6, add_21, rsqrt_6, hidden_states_31, hidden_states_32], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf56, _frozen_param28, buf58, 64, 576, stream=raw_stream0)
            buf59 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, pow_7, variance_6, add_21, rsqrt_6, hidden_states_31, hidden_states_32, linear_21], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf58, (64, 576), (576, 1), 0), _frozen_param490, out=buf59)
            buf60 = reinterpret_tensor(buf58, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_21, view_9, query_states_3, mul_32, x2_6, neg_6, x1_6, cat_7, mul_33, q_embed_3, linear_22, view_10, key_states_3, mul_34, x2_7, neg_7, x1_7, cat_8, mul_35, k_embed_3, getitem_32, hidden_states_33, key_3, linear_23, view_11, value_states_3, getitem_33, hidden_states_34, value_3, attn_output_15], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf59, _frozen_param272, buf60, 36864, stream=raw_stream0)
            buf61 = reinterpret_tensor(buf39, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_21, view_9, query_states_3, mul_32, x2_6, neg_6, x1_6, cat_7, mul_33, q_embed_3, linear_22, view_10, key_states_3, mul_34, x2_7, neg_7, x1_7, cat_8, mul_35, k_embed_3, getitem_32, hidden_states_33, key_3, linear_23, view_11, value_states_3, getitem_33, hidden_states_34, value_3, attn_output_15], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf59, _frozen_param272, buf61, 36864, stream=raw_stream0)
            buf62 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_21, view_9, query_states_3, mul_32, x2_6, neg_6, x1_6, cat_7, mul_33, q_embed_3, linear_22, view_10, key_states_3, mul_34, x2_7, neg_7, x1_7, cat_8, mul_35, k_embed_3, getitem_32, hidden_states_33, key_3, linear_23, view_11, value_states_3, getitem_33, hidden_states_34, value_3, attn_output_15], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf59, buf62, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_21, view_9, query_states_3, mul_32, x2_6, neg_6, x1_6, cat_7, mul_33, q_embed_3, linear_22, view_10, key_states_3, mul_34, x2_7, neg_7, x1_7, cat_8, mul_35, k_embed_3, getitem_32, hidden_states_33, key_3, linear_23, view_11, value_states_3, getitem_33, hidden_states_34, value_3, attn_output_15], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf63 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf60, buf61, buf62, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf60
            buf64 = buf63[0]
            assert_tensor_metadata(buf64, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf64, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf63
            buf68 = reinterpret_tensor(buf62, (64, 576), (576, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, flatten_12, transpose_15, reshape_15, attn_output_19, add_24], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf56, reinterpret_tensor(buf64, (64, 576), (576, 1), 0), _frozen_param297, alpha=1, beta=1, out=buf68)
            buf70 = reinterpret_tensor(buf64, (2, 32, 576), (18432, 576, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, pow_8, variance_7, add_25, rsqrt_7, hidden_states_37, hidden_states_38], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf68, _frozen_param33, buf70, 64, 576, stream=raw_stream0)
            buf71 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, pow_8, variance_7, add_25, rsqrt_7, hidden_states_37, hidden_states_38, linear_25], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf70, (64, 576), (576, 1), 0), _frozen_param491, out=buf71)
            buf72 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [linear_25, silu_3, linear_26, mul_38], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf71, buf72, 98304, stream=raw_stream0)
            buf73 = reinterpret_tensor(buf70, (64, 576), (576, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, flatten_14, linear_25, silu_3, linear_26, mul_38, down_proj_3, add_26], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf68, reinterpret_tensor(buf72, (64, 1536), (1536, 1), 0), _frozen_param300, alpha=1, beta=1, out=buf73)
            buf75 = reinterpret_tensor(buf68, (2, 32, 576), (18432, 576, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_39, pow_9, variance_8, add_27, rsqrt_8, hidden_states_41, hidden_states_42], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf73, _frozen_param37, buf75, 64, 576, stream=raw_stream0)
            buf76 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_39, pow_9, variance_8, add_27, rsqrt_8, hidden_states_41, hidden_states_42, linear_28], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf75, (64, 576), (576, 1), 0), _frozen_param492, out=buf76)
            buf77 = reinterpret_tensor(buf75, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_28, view_12, query_states_4, mul_41, x2_8, neg_8, x1_8, cat_9, mul_42, q_embed_4, linear_29, view_13, key_states_4, mul_43, x2_9, neg_9, x1_9, cat_10, mul_44, k_embed_4, getitem_38, hidden_states_43, key_4, linear_30, view_14, value_states_4, getitem_39, hidden_states_44, value_4, attn_output_20], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf76, _frozen_param272, buf77, 36864, stream=raw_stream0)
            buf78 = reinterpret_tensor(buf56, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_28, view_12, query_states_4, mul_41, x2_8, neg_8, x1_8, cat_9, mul_42, q_embed_4, linear_29, view_13, key_states_4, mul_43, x2_9, neg_9, x1_9, cat_10, mul_44, k_embed_4, getitem_38, hidden_states_43, key_4, linear_30, view_14, value_states_4, getitem_39, hidden_states_44, value_4, attn_output_20], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf76, _frozen_param272, buf78, 36864, stream=raw_stream0)
            buf79 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_28, view_12, query_states_4, mul_41, x2_8, neg_8, x1_8, cat_9, mul_42, q_embed_4, linear_29, view_13, key_states_4, mul_43, x2_9, neg_9, x1_9, cat_10, mul_44, k_embed_4, getitem_38, hidden_states_43, key_4, linear_30, view_14, value_states_4, getitem_39, hidden_states_44, value_4, attn_output_20], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf76, buf79, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_28, view_12, query_states_4, mul_41, x2_8, neg_8, x1_8, cat_9, mul_42, q_embed_4, linear_29, view_13, key_states_4, mul_43, x2_9, neg_9, x1_9, cat_10, mul_44, k_embed_4, getitem_38, hidden_states_43, key_4, linear_30, view_14, value_states_4, getitem_39, hidden_states_44, value_4, attn_output_20], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf80 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf77, buf78, buf79, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf77
            buf81 = buf80[0]
            assert_tensor_metadata(buf81, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf81, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf80
            buf85 = reinterpret_tensor(buf79, (64, 576), (576, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_39, flatten_16, transpose_19, reshape_19, attn_output_24, add_30], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf73, reinterpret_tensor(buf81, (64, 576), (576, 1), 0), _frozen_param304, alpha=1, beta=1, out=buf85)
            buf87 = reinterpret_tensor(buf81, (2, 32, 576), (18432, 576, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, pow_10, variance_9, add_31, rsqrt_9, hidden_states_47, hidden_states_48], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf85, _frozen_param42, buf87, 64, 576, stream=raw_stream0)
            buf88 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, pow_10, variance_9, add_31, rsqrt_9, hidden_states_47, hidden_states_48, linear_32], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf87, (64, 576), (576, 1), 0), _frozen_param493, out=buf88)
            buf89 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [linear_32, silu_4, linear_33, mul_47], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf88, buf89, 98304, stream=raw_stream0)
            buf90 = reinterpret_tensor(buf87, (64, 576), (576, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, flatten_18, linear_32, silu_4, linear_33, mul_47, down_proj_4, add_32], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf85, reinterpret_tensor(buf89, (64, 1536), (1536, 1), 0), _frozen_param307, alpha=1, beta=1, out=buf90)
            buf92 = reinterpret_tensor(buf85, (2, 32, 576), (18432, 576, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, pow_11, variance_10, add_33, rsqrt_10, hidden_states_51, hidden_states_52], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf90, _frozen_param46, buf92, 64, 576, stream=raw_stream0)
            buf93 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, pow_11, variance_10, add_33, rsqrt_10, hidden_states_51, hidden_states_52, linear_35], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf92, (64, 576), (576, 1), 0), _frozen_param494, out=buf93)
            buf94 = reinterpret_tensor(buf92, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_35, view_15, query_states_5, mul_50, x2_10, neg_10, x1_10, cat_11, mul_51, q_embed_5, linear_36, view_16, key_states_5, mul_52, x2_11, neg_11, x1_11, cat_12, mul_53, k_embed_5, getitem_44, hidden_states_53, key_5, linear_37, view_17, value_states_5, getitem_45, hidden_states_54, value_5, attn_output_25], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf93, _frozen_param272, buf94, 36864, stream=raw_stream0)
            buf95 = reinterpret_tensor(buf73, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_35, view_15, query_states_5, mul_50, x2_10, neg_10, x1_10, cat_11, mul_51, q_embed_5, linear_36, view_16, key_states_5, mul_52, x2_11, neg_11, x1_11, cat_12, mul_53, k_embed_5, getitem_44, hidden_states_53, key_5, linear_37, view_17, value_states_5, getitem_45, hidden_states_54, value_5, attn_output_25], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf93, _frozen_param272, buf95, 36864, stream=raw_stream0)
            buf96 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_35, view_15, query_states_5, mul_50, x2_10, neg_10, x1_10, cat_11, mul_51, q_embed_5, linear_36, view_16, key_states_5, mul_52, x2_11, neg_11, x1_11, cat_12, mul_53, k_embed_5, getitem_44, hidden_states_53, key_5, linear_37, view_17, value_states_5, getitem_45, hidden_states_54, value_5, attn_output_25], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf93, buf96, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_35, view_15, query_states_5, mul_50, x2_10, neg_10, x1_10, cat_11, mul_51, q_embed_5, linear_36, view_16, key_states_5, mul_52, x2_11, neg_11, x1_11, cat_12, mul_53, k_embed_5, getitem_44, hidden_states_53, key_5, linear_37, view_17, value_states_5, getitem_45, hidden_states_54, value_5, attn_output_25], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf97 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf94, buf95, buf96, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf94
            buf98 = buf97[0]
            assert_tensor_metadata(buf98, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf98, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf97
            buf102 = reinterpret_tensor(buf96, (64, 576), (576, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, flatten_20, transpose_23, reshape_23, attn_output_29, add_36], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf90, reinterpret_tensor(buf98, (64, 576), (576, 1), 0), _frozen_param311, alpha=1, beta=1, out=buf102)
            buf104 = reinterpret_tensor(buf98, (2, 32, 576), (18432, 576, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_55, pow_12, variance_11, add_37, rsqrt_11, hidden_states_57, hidden_states_58], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf102, _frozen_param51, buf104, 64, 576, stream=raw_stream0)
            buf105 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_55, pow_12, variance_11, add_37, rsqrt_11, hidden_states_57, hidden_states_58, linear_39], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf104, (64, 576), (576, 1), 0), _frozen_param495, out=buf105)
            buf106 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [linear_39, silu_5, linear_40, mul_56], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf105, buf106, 98304, stream=raw_stream0)
            buf107 = reinterpret_tensor(buf104, (64, 576), (576, 1), 0); del buf104  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_55, flatten_22, linear_39, silu_5, linear_40, mul_56, down_proj_5, add_38], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf102, reinterpret_tensor(buf106, (64, 1536), (1536, 1), 0), _frozen_param314, alpha=1, beta=1, out=buf107)
            buf109 = reinterpret_tensor(buf102, (2, 32, 576), (18432, 576, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, pow_13, variance_12, add_39, rsqrt_12, hidden_states_61, hidden_states_62], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf107, _frozen_param55, buf109, 64, 576, stream=raw_stream0)
            buf110 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, pow_13, variance_12, add_39, rsqrt_12, hidden_states_61, hidden_states_62, linear_42], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf109, (64, 576), (576, 1), 0), _frozen_param496, out=buf110)
            buf111 = reinterpret_tensor(buf109, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf109  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_42, view_18, query_states_6, mul_59, x2_12, neg_12, x1_12, cat_13, mul_60, q_embed_6, linear_43, view_19, key_states_6, mul_61, x2_13, neg_13, x1_13, cat_14, mul_62, k_embed_6, getitem_50, hidden_states_63, key_6, linear_44, view_20, value_states_6, getitem_51, hidden_states_64, value_6, attn_output_30], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf110, _frozen_param272, buf111, 36864, stream=raw_stream0)
            buf112 = reinterpret_tensor(buf90, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_42, view_18, query_states_6, mul_59, x2_12, neg_12, x1_12, cat_13, mul_60, q_embed_6, linear_43, view_19, key_states_6, mul_61, x2_13, neg_13, x1_13, cat_14, mul_62, k_embed_6, getitem_50, hidden_states_63, key_6, linear_44, view_20, value_states_6, getitem_51, hidden_states_64, value_6, attn_output_30], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf110, _frozen_param272, buf112, 36864, stream=raw_stream0)
            buf113 = buf95; del buf95  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_42, view_18, query_states_6, mul_59, x2_12, neg_12, x1_12, cat_13, mul_60, q_embed_6, linear_43, view_19, key_states_6, mul_61, x2_13, neg_13, x1_13, cat_14, mul_62, k_embed_6, getitem_50, hidden_states_63, key_6, linear_44, view_20, value_states_6, getitem_51, hidden_states_64, value_6, attn_output_30], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf110, buf113, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_42, view_18, query_states_6, mul_59, x2_12, neg_12, x1_12, cat_13, mul_60, q_embed_6, linear_43, view_19, key_states_6, mul_61, x2_13, neg_13, x1_13, cat_14, mul_62, k_embed_6, getitem_50, hidden_states_63, key_6, linear_44, view_20, value_states_6, getitem_51, hidden_states_64, value_6, attn_output_30], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf114 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf111, buf112, buf113, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf111
            buf115 = buf114[0]
            assert_tensor_metadata(buf115, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf115, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf114
            buf119 = reinterpret_tensor(buf113, (64, 576), (576, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, flatten_24, transpose_27, reshape_27, attn_output_34, add_42], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf107, reinterpret_tensor(buf115, (64, 576), (576, 1), 0), _frozen_param318, alpha=1, beta=1, out=buf119)
            buf121 = reinterpret_tensor(buf115, (2, 32, 576), (18432, 576, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, pow_14, variance_13, add_43, rsqrt_13, hidden_states_67, hidden_states_68], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf119, _frozen_param60, buf121, 64, 576, stream=raw_stream0)
            buf122 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, pow_14, variance_13, add_43, rsqrt_13, hidden_states_67, hidden_states_68, linear_46], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf121, (64, 576), (576, 1), 0), _frozen_param497, out=buf122)
            buf123 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [linear_46, silu_6, linear_47, mul_65], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf122, buf123, 98304, stream=raw_stream0)
            buf124 = reinterpret_tensor(buf121, (64, 576), (576, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, flatten_26, linear_46, silu_6, linear_47, mul_65, down_proj_6, add_44], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf119, reinterpret_tensor(buf123, (64, 1536), (1536, 1), 0), _frozen_param321, alpha=1, beta=1, out=buf124)
            buf126 = reinterpret_tensor(buf119, (2, 32, 576), (18432, 576, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, pow_15, variance_14, add_45, rsqrt_14, hidden_states_71, hidden_states_72], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf124, _frozen_param64, buf126, 64, 576, stream=raw_stream0)
            buf127 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, pow_15, variance_14, add_45, rsqrt_14, hidden_states_71, hidden_states_72, linear_49], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf126, (64, 576), (576, 1), 0), _frozen_param498, out=buf127)
            buf128 = reinterpret_tensor(buf126, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_49, view_21, query_states_7, mul_68, x2_14, neg_14, x1_14, cat_15, mul_69, q_embed_7, linear_50, view_22, key_states_7, mul_70, x2_15, neg_15, x1_15, cat_16, mul_71, k_embed_7, getitem_56, hidden_states_73, key_7, linear_51, view_23, value_states_7, getitem_57, hidden_states_74, value_7, attn_output_35], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf127, _frozen_param272, buf128, 36864, stream=raw_stream0)
            buf129 = reinterpret_tensor(buf107, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_49, view_21, query_states_7, mul_68, x2_14, neg_14, x1_14, cat_15, mul_69, q_embed_7, linear_50, view_22, key_states_7, mul_70, x2_15, neg_15, x1_15, cat_16, mul_71, k_embed_7, getitem_56, hidden_states_73, key_7, linear_51, view_23, value_states_7, getitem_57, hidden_states_74, value_7, attn_output_35], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf127, _frozen_param272, buf129, 36864, stream=raw_stream0)
            buf130 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_49, view_21, query_states_7, mul_68, x2_14, neg_14, x1_14, cat_15, mul_69, q_embed_7, linear_50, view_22, key_states_7, mul_70, x2_15, neg_15, x1_15, cat_16, mul_71, k_embed_7, getitem_56, hidden_states_73, key_7, linear_51, view_23, value_states_7, getitem_57, hidden_states_74, value_7, attn_output_35], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf127, buf130, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_49, view_21, query_states_7, mul_68, x2_14, neg_14, x1_14, cat_15, mul_69, q_embed_7, linear_50, view_22, key_states_7, mul_70, x2_15, neg_15, x1_15, cat_16, mul_71, k_embed_7, getitem_56, hidden_states_73, key_7, linear_51, view_23, value_states_7, getitem_57, hidden_states_74, value_7, attn_output_35], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf131 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf128, buf129, buf130, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf128
            buf132 = buf131[0]
            assert_tensor_metadata(buf132, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf132, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf131
            buf136 = reinterpret_tensor(buf130, (64, 576), (576, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, flatten_28, transpose_31, reshape_31, attn_output_39, add_48], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf124, reinterpret_tensor(buf132, (64, 576), (576, 1), 0), _frozen_param325, alpha=1, beta=1, out=buf136)
            buf138 = reinterpret_tensor(buf132, (2, 32, 576), (18432, 576, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, pow_16, variance_15, add_49, rsqrt_15, hidden_states_77, hidden_states_78], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf136, _frozen_param69, buf138, 64, 576, stream=raw_stream0)
            buf139 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, pow_16, variance_15, add_49, rsqrt_15, hidden_states_77, hidden_states_78, linear_53], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf138, (64, 576), (576, 1), 0), _frozen_param499, out=buf139)
            buf140 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [linear_53, silu_7, linear_54, mul_74], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf139, buf140, 98304, stream=raw_stream0)
            buf141 = reinterpret_tensor(buf138, (64, 576), (576, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, flatten_30, linear_53, silu_7, linear_54, mul_74, down_proj_7, add_50], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf136, reinterpret_tensor(buf140, (64, 1536), (1536, 1), 0), _frozen_param328, alpha=1, beta=1, out=buf141)
            buf143 = reinterpret_tensor(buf136, (2, 32, 576), (18432, 576, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_79, pow_17, variance_16, add_51, rsqrt_16, hidden_states_81, hidden_states_82], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf141, _frozen_param73, buf143, 64, 576, stream=raw_stream0)
            buf144 = buf127; del buf127  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_79, pow_17, variance_16, add_51, rsqrt_16, hidden_states_81, hidden_states_82, linear_56], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf143, (64, 576), (576, 1), 0), _frozen_param500, out=buf144)
            buf145 = reinterpret_tensor(buf143, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_56, view_24, query_states_8, mul_77, x2_16, neg_16, x1_16, cat_17, mul_78, q_embed_8, linear_57, view_25, key_states_8, mul_79, x2_17, neg_17, x1_17, cat_18, mul_80, k_embed_8, getitem_62, hidden_states_83, key_8, linear_58, view_26, value_states_8, getitem_63, hidden_states_84, value_8, attn_output_40], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf144, _frozen_param272, buf145, 36864, stream=raw_stream0)
            buf146 = reinterpret_tensor(buf124, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_56, view_24, query_states_8, mul_77, x2_16, neg_16, x1_16, cat_17, mul_78, q_embed_8, linear_57, view_25, key_states_8, mul_79, x2_17, neg_17, x1_17, cat_18, mul_80, k_embed_8, getitem_62, hidden_states_83, key_8, linear_58, view_26, value_states_8, getitem_63, hidden_states_84, value_8, attn_output_40], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf144, _frozen_param272, buf146, 36864, stream=raw_stream0)
            buf147 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_56, view_24, query_states_8, mul_77, x2_16, neg_16, x1_16, cat_17, mul_78, q_embed_8, linear_57, view_25, key_states_8, mul_79, x2_17, neg_17, x1_17, cat_18, mul_80, k_embed_8, getitem_62, hidden_states_83, key_8, linear_58, view_26, value_states_8, getitem_63, hidden_states_84, value_8, attn_output_40], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf144, buf147, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_56, view_24, query_states_8, mul_77, x2_16, neg_16, x1_16, cat_17, mul_78, q_embed_8, linear_57, view_25, key_states_8, mul_79, x2_17, neg_17, x1_17, cat_18, mul_80, k_embed_8, getitem_62, hidden_states_83, key_8, linear_58, view_26, value_states_8, getitem_63, hidden_states_84, value_8, attn_output_40], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf148 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf145, buf146, buf147, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf145
            buf149 = buf148[0]
            assert_tensor_metadata(buf149, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf149, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf148
            buf153 = reinterpret_tensor(buf147, (64, 576), (576, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_79, flatten_32, transpose_35, reshape_35, attn_output_44, add_54], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf141, reinterpret_tensor(buf149, (64, 576), (576, 1), 0), _frozen_param332, alpha=1, beta=1, out=buf153)
            buf155 = reinterpret_tensor(buf149, (2, 32, 576), (18432, 576, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, pow_18, variance_17, add_55, rsqrt_17, hidden_states_87, hidden_states_88], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf153, _frozen_param78, buf155, 64, 576, stream=raw_stream0)
            buf156 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, pow_18, variance_17, add_55, rsqrt_17, hidden_states_87, hidden_states_88, linear_60], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf155, (64, 576), (576, 1), 0), _frozen_param501, out=buf156)
            buf157 = buf140; del buf140  # reuse
            # Topologically Sorted Source Nodes: [linear_60, silu_8, linear_61, mul_83], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf156, buf157, 98304, stream=raw_stream0)
            buf158 = reinterpret_tensor(buf155, (64, 576), (576, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, flatten_34, linear_60, silu_8, linear_61, mul_83, down_proj_8, add_56], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf153, reinterpret_tensor(buf157, (64, 1536), (1536, 1), 0), _frozen_param335, alpha=1, beta=1, out=buf158)
            buf160 = reinterpret_tensor(buf153, (2, 32, 576), (18432, 576, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, pow_19, variance_18, add_57, rsqrt_18, hidden_states_91, hidden_states_92], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf158, _frozen_param82, buf160, 64, 576, stream=raw_stream0)
            buf161 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, pow_19, variance_18, add_57, rsqrt_18, hidden_states_91, hidden_states_92, linear_63], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf160, (64, 576), (576, 1), 0), _frozen_param502, out=buf161)
            buf162 = reinterpret_tensor(buf160, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_63, view_27, query_states_9, mul_86, x2_18, neg_18, x1_18, cat_19, mul_87, q_embed_9, linear_64, view_28, key_states_9, mul_88, x2_19, neg_19, x1_19, cat_20, mul_89, k_embed_9, getitem_68, hidden_states_93, key_9, linear_65, view_29, value_states_9, getitem_69, hidden_states_94, value_9, attn_output_45], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf161, _frozen_param272, buf162, 36864, stream=raw_stream0)
            buf163 = reinterpret_tensor(buf141, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_63, view_27, query_states_9, mul_86, x2_18, neg_18, x1_18, cat_19, mul_87, q_embed_9, linear_64, view_28, key_states_9, mul_88, x2_19, neg_19, x1_19, cat_20, mul_89, k_embed_9, getitem_68, hidden_states_93, key_9, linear_65, view_29, value_states_9, getitem_69, hidden_states_94, value_9, attn_output_45], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf161, _frozen_param272, buf163, 36864, stream=raw_stream0)
            buf164 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_63, view_27, query_states_9, mul_86, x2_18, neg_18, x1_18, cat_19, mul_87, q_embed_9, linear_64, view_28, key_states_9, mul_88, x2_19, neg_19, x1_19, cat_20, mul_89, k_embed_9, getitem_68, hidden_states_93, key_9, linear_65, view_29, value_states_9, getitem_69, hidden_states_94, value_9, attn_output_45], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf161, buf164, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_63, view_27, query_states_9, mul_86, x2_18, neg_18, x1_18, cat_19, mul_87, q_embed_9, linear_64, view_28, key_states_9, mul_88, x2_19, neg_19, x1_19, cat_20, mul_89, k_embed_9, getitem_68, hidden_states_93, key_9, linear_65, view_29, value_states_9, getitem_69, hidden_states_94, value_9, attn_output_45], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf165 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf162, buf163, buf164, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf162
            buf166 = buf165[0]
            assert_tensor_metadata(buf166, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf166, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf165
            buf170 = reinterpret_tensor(buf164, (64, 576), (576, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, flatten_36, transpose_39, reshape_39, attn_output_49, add_60], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf158, reinterpret_tensor(buf166, (64, 576), (576, 1), 0), _frozen_param339, alpha=1, beta=1, out=buf170)
            buf172 = reinterpret_tensor(buf166, (2, 32, 576), (18432, 576, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_95, pow_20, variance_19, add_61, rsqrt_19, hidden_states_97, hidden_states_98], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf170, _frozen_param87, buf172, 64, 576, stream=raw_stream0)
            buf173 = buf156; del buf156  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_95, pow_20, variance_19, add_61, rsqrt_19, hidden_states_97, hidden_states_98, linear_67], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf172, (64, 576), (576, 1), 0), _frozen_param503, out=buf173)
            buf174 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [linear_67, silu_9, linear_68, mul_92], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf173, buf174, 98304, stream=raw_stream0)
            buf175 = reinterpret_tensor(buf172, (64, 576), (576, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_95, flatten_38, linear_67, silu_9, linear_68, mul_92, down_proj_9, add_62], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf170, reinterpret_tensor(buf174, (64, 1536), (1536, 1), 0), _frozen_param342, alpha=1, beta=1, out=buf175)
            buf177 = reinterpret_tensor(buf170, (2, 32, 576), (18432, 576, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_99, pow_21, variance_20, add_63, rsqrt_20, hidden_states_101, hidden_states_102], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf175, _frozen_param91, buf177, 64, 576, stream=raw_stream0)
            buf178 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_99, pow_21, variance_20, add_63, rsqrt_20, hidden_states_101, hidden_states_102, linear_70], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf177, (64, 576), (576, 1), 0), _frozen_param504, out=buf178)
            buf179 = reinterpret_tensor(buf177, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_70, view_30, query_states_10, mul_95, x2_20, neg_20, x1_20, cat_21, mul_96, q_embed_10, linear_71, view_31, key_states_10, mul_97, x2_21, neg_21, x1_21, cat_22, mul_98, k_embed_10, getitem_74, hidden_states_103, key_10, linear_72, view_32, value_states_10, getitem_75, hidden_states_104, value_10, attn_output_50], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf178, _frozen_param272, buf179, 36864, stream=raw_stream0)
            buf180 = reinterpret_tensor(buf158, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf158  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_70, view_30, query_states_10, mul_95, x2_20, neg_20, x1_20, cat_21, mul_96, q_embed_10, linear_71, view_31, key_states_10, mul_97, x2_21, neg_21, x1_21, cat_22, mul_98, k_embed_10, getitem_74, hidden_states_103, key_10, linear_72, view_32, value_states_10, getitem_75, hidden_states_104, value_10, attn_output_50], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf178, _frozen_param272, buf180, 36864, stream=raw_stream0)
            buf181 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_70, view_30, query_states_10, mul_95, x2_20, neg_20, x1_20, cat_21, mul_96, q_embed_10, linear_71, view_31, key_states_10, mul_97, x2_21, neg_21, x1_21, cat_22, mul_98, k_embed_10, getitem_74, hidden_states_103, key_10, linear_72, view_32, value_states_10, getitem_75, hidden_states_104, value_10, attn_output_50], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf178, buf181, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_70, view_30, query_states_10, mul_95, x2_20, neg_20, x1_20, cat_21, mul_96, q_embed_10, linear_71, view_31, key_states_10, mul_97, x2_21, neg_21, x1_21, cat_22, mul_98, k_embed_10, getitem_74, hidden_states_103, key_10, linear_72, view_32, value_states_10, getitem_75, hidden_states_104, value_10, attn_output_50], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf182 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf179, buf180, buf181, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf179
            buf183 = buf182[0]
            assert_tensor_metadata(buf183, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf183, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf182
            buf187 = reinterpret_tensor(buf181, (64, 576), (576, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_99, flatten_40, transpose_43, reshape_43, attn_output_54, add_66], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf175, reinterpret_tensor(buf183, (64, 576), (576, 1), 0), _frozen_param346, alpha=1, beta=1, out=buf187)
            buf189 = reinterpret_tensor(buf183, (2, 32, 576), (18432, 576, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_105, pow_22, variance_21, add_67, rsqrt_21, hidden_states_107, hidden_states_108], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf187, _frozen_param96, buf189, 64, 576, stream=raw_stream0)
            buf190 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_105, pow_22, variance_21, add_67, rsqrt_21, hidden_states_107, hidden_states_108, linear_74], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf189, (64, 576), (576, 1), 0), _frozen_param505, out=buf190)
            buf191 = buf174; del buf174  # reuse
            # Topologically Sorted Source Nodes: [linear_74, silu_10, linear_75, mul_101], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf190, buf191, 98304, stream=raw_stream0)
            buf192 = reinterpret_tensor(buf189, (64, 576), (576, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_105, flatten_42, linear_74, silu_10, linear_75, mul_101, down_proj_10, add_68], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf187, reinterpret_tensor(buf191, (64, 1536), (1536, 1), 0), _frozen_param349, alpha=1, beta=1, out=buf192)
            buf194 = reinterpret_tensor(buf187, (2, 32, 576), (18432, 576, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_109, pow_23, variance_22, add_69, rsqrt_22, hidden_states_111, hidden_states_112], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf192, _frozen_param100, buf194, 64, 576, stream=raw_stream0)
            buf195 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_109, pow_23, variance_22, add_69, rsqrt_22, hidden_states_111, hidden_states_112, linear_77], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf194, (64, 576), (576, 1), 0), _frozen_param506, out=buf195)
            buf196 = reinterpret_tensor(buf194, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_77, view_33, query_states_11, mul_104, x2_22, neg_22, x1_22, cat_23, mul_105, q_embed_11, linear_78, view_34, key_states_11, mul_106, x2_23, neg_23, x1_23, cat_24, mul_107, k_embed_11, getitem_80, hidden_states_113, key_11, linear_79, view_35, value_states_11, getitem_81, hidden_states_114, value_11, attn_output_55], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf195, _frozen_param272, buf196, 36864, stream=raw_stream0)
            buf197 = reinterpret_tensor(buf175, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_77, view_33, query_states_11, mul_104, x2_22, neg_22, x1_22, cat_23, mul_105, q_embed_11, linear_78, view_34, key_states_11, mul_106, x2_23, neg_23, x1_23, cat_24, mul_107, k_embed_11, getitem_80, hidden_states_113, key_11, linear_79, view_35, value_states_11, getitem_81, hidden_states_114, value_11, attn_output_55], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf195, _frozen_param272, buf197, 36864, stream=raw_stream0)
            buf198 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_77, view_33, query_states_11, mul_104, x2_22, neg_22, x1_22, cat_23, mul_105, q_embed_11, linear_78, view_34, key_states_11, mul_106, x2_23, neg_23, x1_23, cat_24, mul_107, k_embed_11, getitem_80, hidden_states_113, key_11, linear_79, view_35, value_states_11, getitem_81, hidden_states_114, value_11, attn_output_55], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf195, buf198, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_77, view_33, query_states_11, mul_104, x2_22, neg_22, x1_22, cat_23, mul_105, q_embed_11, linear_78, view_34, key_states_11, mul_106, x2_23, neg_23, x1_23, cat_24, mul_107, k_embed_11, getitem_80, hidden_states_113, key_11, linear_79, view_35, value_states_11, getitem_81, hidden_states_114, value_11, attn_output_55], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf199 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf196, buf197, buf198, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf196
            buf200 = buf199[0]
            assert_tensor_metadata(buf200, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf200, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf199
            buf204 = reinterpret_tensor(buf198, (64, 576), (576, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_109, flatten_44, transpose_47, reshape_47, attn_output_59, add_72], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf192, reinterpret_tensor(buf200, (64, 576), (576, 1), 0), _frozen_param353, alpha=1, beta=1, out=buf204)
            buf206 = reinterpret_tensor(buf200, (2, 32, 576), (18432, 576, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_115, pow_24, variance_23, add_73, rsqrt_23, hidden_states_117, hidden_states_118], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf204, _frozen_param105, buf206, 64, 576, stream=raw_stream0)
            buf207 = buf190; del buf190  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_115, pow_24, variance_23, add_73, rsqrt_23, hidden_states_117, hidden_states_118, linear_81], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf206, (64, 576), (576, 1), 0), _frozen_param507, out=buf207)
            buf208 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [linear_81, silu_11, linear_82, mul_110], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf207, buf208, 98304, stream=raw_stream0)
            buf209 = reinterpret_tensor(buf206, (64, 576), (576, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_115, flatten_46, linear_81, silu_11, linear_82, mul_110, down_proj_11, add_74], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf204, reinterpret_tensor(buf208, (64, 1536), (1536, 1), 0), _frozen_param356, alpha=1, beta=1, out=buf209)
            buf211 = reinterpret_tensor(buf204, (2, 32, 576), (18432, 576, 1), 0); del buf204  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_119, pow_25, variance_24, add_75, rsqrt_24, hidden_states_121, hidden_states_122], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf209, _frozen_param109, buf211, 64, 576, stream=raw_stream0)
            buf212 = buf195; del buf195  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_119, pow_25, variance_24, add_75, rsqrt_24, hidden_states_121, hidden_states_122, linear_84], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf211, (64, 576), (576, 1), 0), _frozen_param508, out=buf212)
            buf213 = reinterpret_tensor(buf211, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf211  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_84, view_36, query_states_12, mul_113, x2_24, neg_24, x1_24, cat_25, mul_114, q_embed_12, linear_85, view_37, key_states_12, mul_115, x2_25, neg_25, x1_25, cat_26, mul_116, k_embed_12, getitem_86, hidden_states_123, key_12, linear_86, view_38, value_states_12, getitem_87, hidden_states_124, value_12, attn_output_60], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf212, _frozen_param272, buf213, 36864, stream=raw_stream0)
            buf214 = reinterpret_tensor(buf192, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_84, view_36, query_states_12, mul_113, x2_24, neg_24, x1_24, cat_25, mul_114, q_embed_12, linear_85, view_37, key_states_12, mul_115, x2_25, neg_25, x1_25, cat_26, mul_116, k_embed_12, getitem_86, hidden_states_123, key_12, linear_86, view_38, value_states_12, getitem_87, hidden_states_124, value_12, attn_output_60], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf212, _frozen_param272, buf214, 36864, stream=raw_stream0)
            buf215 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_84, view_36, query_states_12, mul_113, x2_24, neg_24, x1_24, cat_25, mul_114, q_embed_12, linear_85, view_37, key_states_12, mul_115, x2_25, neg_25, x1_25, cat_26, mul_116, k_embed_12, getitem_86, hidden_states_123, key_12, linear_86, view_38, value_states_12, getitem_87, hidden_states_124, value_12, attn_output_60], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf212, buf215, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_84, view_36, query_states_12, mul_113, x2_24, neg_24, x1_24, cat_25, mul_114, q_embed_12, linear_85, view_37, key_states_12, mul_115, x2_25, neg_25, x1_25, cat_26, mul_116, k_embed_12, getitem_86, hidden_states_123, key_12, linear_86, view_38, value_states_12, getitem_87, hidden_states_124, value_12, attn_output_60], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf216 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf213, buf214, buf215, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf213
            buf217 = buf216[0]
            assert_tensor_metadata(buf217, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf217, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf216
            buf221 = reinterpret_tensor(buf215, (64, 576), (576, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_119, flatten_48, transpose_51, reshape_51, attn_output_64, add_78], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf209, reinterpret_tensor(buf217, (64, 576), (576, 1), 0), _frozen_param360, alpha=1, beta=1, out=buf221)
            buf223 = reinterpret_tensor(buf217, (2, 32, 576), (18432, 576, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_125, pow_26, variance_25, add_79, rsqrt_25, hidden_states_127, hidden_states_128], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf221, _frozen_param114, buf223, 64, 576, stream=raw_stream0)
            buf224 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_125, pow_26, variance_25, add_79, rsqrt_25, hidden_states_127, hidden_states_128, linear_88], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf223, (64, 576), (576, 1), 0), _frozen_param509, out=buf224)
            buf225 = buf208; del buf208  # reuse
            # Topologically Sorted Source Nodes: [linear_88, silu_12, linear_89, mul_119], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf224, buf225, 98304, stream=raw_stream0)
            buf226 = reinterpret_tensor(buf223, (64, 576), (576, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_125, flatten_50, linear_88, silu_12, linear_89, mul_119, down_proj_12, add_80], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf221, reinterpret_tensor(buf225, (64, 1536), (1536, 1), 0), _frozen_param363, alpha=1, beta=1, out=buf226)
            buf228 = reinterpret_tensor(buf221, (2, 32, 576), (18432, 576, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_129, pow_27, variance_26, add_81, rsqrt_26, hidden_states_131, hidden_states_132], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf226, _frozen_param118, buf228, 64, 576, stream=raw_stream0)
            buf229 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_129, pow_27, variance_26, add_81, rsqrt_26, hidden_states_131, hidden_states_132, linear_91], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf228, (64, 576), (576, 1), 0), _frozen_param510, out=buf229)
            buf230 = reinterpret_tensor(buf228, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_91, view_39, query_states_13, mul_122, x2_26, neg_26, x1_26, cat_27, mul_123, q_embed_13, linear_92, view_40, key_states_13, mul_124, x2_27, neg_27, x1_27, cat_28, mul_125, k_embed_13, getitem_92, hidden_states_133, key_13, linear_93, view_41, value_states_13, getitem_93, hidden_states_134, value_13, attn_output_65], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf229, _frozen_param272, buf230, 36864, stream=raw_stream0)
            buf231 = reinterpret_tensor(buf209, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_91, view_39, query_states_13, mul_122, x2_26, neg_26, x1_26, cat_27, mul_123, q_embed_13, linear_92, view_40, key_states_13, mul_124, x2_27, neg_27, x1_27, cat_28, mul_125, k_embed_13, getitem_92, hidden_states_133, key_13, linear_93, view_41, value_states_13, getitem_93, hidden_states_134, value_13, attn_output_65], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf229, _frozen_param272, buf231, 36864, stream=raw_stream0)
            buf232 = buf214; del buf214  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_91, view_39, query_states_13, mul_122, x2_26, neg_26, x1_26, cat_27, mul_123, q_embed_13, linear_92, view_40, key_states_13, mul_124, x2_27, neg_27, x1_27, cat_28, mul_125, k_embed_13, getitem_92, hidden_states_133, key_13, linear_93, view_41, value_states_13, getitem_93, hidden_states_134, value_13, attn_output_65], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf229, buf232, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_91, view_39, query_states_13, mul_122, x2_26, neg_26, x1_26, cat_27, mul_123, q_embed_13, linear_92, view_40, key_states_13, mul_124, x2_27, neg_27, x1_27, cat_28, mul_125, k_embed_13, getitem_92, hidden_states_133, key_13, linear_93, view_41, value_states_13, getitem_93, hidden_states_134, value_13, attn_output_65], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf233 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf230, buf231, buf232, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf230
            buf234 = buf233[0]
            assert_tensor_metadata(buf234, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf234, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf233
            buf238 = reinterpret_tensor(buf232, (64, 576), (576, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_129, flatten_52, transpose_55, reshape_55, attn_output_69, add_84], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf226, reinterpret_tensor(buf234, (64, 576), (576, 1), 0), _frozen_param367, alpha=1, beta=1, out=buf238)
            buf240 = reinterpret_tensor(buf234, (2, 32, 576), (18432, 576, 1), 0); del buf234  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_135, pow_28, variance_27, add_85, rsqrt_27, hidden_states_137, hidden_states_138], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf238, _frozen_param123, buf240, 64, 576, stream=raw_stream0)
            buf241 = buf224; del buf224  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_135, pow_28, variance_27, add_85, rsqrt_27, hidden_states_137, hidden_states_138, linear_95], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf240, (64, 576), (576, 1), 0), _frozen_param511, out=buf241)
            buf242 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [linear_95, silu_13, linear_96, mul_128], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf241, buf242, 98304, stream=raw_stream0)
            buf243 = reinterpret_tensor(buf240, (64, 576), (576, 1), 0); del buf240  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_135, flatten_54, linear_95, silu_13, linear_96, mul_128, down_proj_13, add_86], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf238, reinterpret_tensor(buf242, (64, 1536), (1536, 1), 0), _frozen_param370, alpha=1, beta=1, out=buf243)
            buf245 = reinterpret_tensor(buf238, (2, 32, 576), (18432, 576, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_139, pow_29, variance_28, add_87, rsqrt_28, hidden_states_141, hidden_states_142], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf243, _frozen_param127, buf245, 64, 576, stream=raw_stream0)
            buf246 = buf229; del buf229  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_139, pow_29, variance_28, add_87, rsqrt_28, hidden_states_141, hidden_states_142, linear_98], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf245, (64, 576), (576, 1), 0), _frozen_param512, out=buf246)
            buf247 = reinterpret_tensor(buf245, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf245  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_98, view_42, query_states_14, mul_131, x2_28, neg_28, x1_28, cat_29, mul_132, q_embed_14, linear_99, view_43, key_states_14, mul_133, x2_29, neg_29, x1_29, cat_30, mul_134, k_embed_14, getitem_98, hidden_states_143, key_14, linear_100, view_44, value_states_14, getitem_99, hidden_states_144, value_14, attn_output_70], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf246, _frozen_param272, buf247, 36864, stream=raw_stream0)
            buf248 = reinterpret_tensor(buf226, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_98, view_42, query_states_14, mul_131, x2_28, neg_28, x1_28, cat_29, mul_132, q_embed_14, linear_99, view_43, key_states_14, mul_133, x2_29, neg_29, x1_29, cat_30, mul_134, k_embed_14, getitem_98, hidden_states_143, key_14, linear_100, view_44, value_states_14, getitem_99, hidden_states_144, value_14, attn_output_70], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf246, _frozen_param272, buf248, 36864, stream=raw_stream0)
            buf249 = buf231; del buf231  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_98, view_42, query_states_14, mul_131, x2_28, neg_28, x1_28, cat_29, mul_132, q_embed_14, linear_99, view_43, key_states_14, mul_133, x2_29, neg_29, x1_29, cat_30, mul_134, k_embed_14, getitem_98, hidden_states_143, key_14, linear_100, view_44, value_states_14, getitem_99, hidden_states_144, value_14, attn_output_70], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf246, buf249, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_98, view_42, query_states_14, mul_131, x2_28, neg_28, x1_28, cat_29, mul_132, q_embed_14, linear_99, view_43, key_states_14, mul_133, x2_29, neg_29, x1_29, cat_30, mul_134, k_embed_14, getitem_98, hidden_states_143, key_14, linear_100, view_44, value_states_14, getitem_99, hidden_states_144, value_14, attn_output_70], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf250 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf247, buf248, buf249, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf247
            buf251 = buf250[0]
            assert_tensor_metadata(buf251, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf251, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf250
            buf255 = reinterpret_tensor(buf249, (64, 576), (576, 1), 0); del buf249  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_139, flatten_56, transpose_59, reshape_59, attn_output_74, add_90], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf243, reinterpret_tensor(buf251, (64, 576), (576, 1), 0), _frozen_param374, alpha=1, beta=1, out=buf255)
            buf257 = reinterpret_tensor(buf251, (2, 32, 576), (18432, 576, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_145, pow_30, variance_29, add_91, rsqrt_29, hidden_states_147, hidden_states_148], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf255, _frozen_param132, buf257, 64, 576, stream=raw_stream0)
            buf258 = buf241; del buf241  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_145, pow_30, variance_29, add_91, rsqrt_29, hidden_states_147, hidden_states_148, linear_102], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf257, (64, 576), (576, 1), 0), _frozen_param513, out=buf258)
            buf259 = buf242; del buf242  # reuse
            # Topologically Sorted Source Nodes: [linear_102, silu_14, linear_103, mul_137], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf258, buf259, 98304, stream=raw_stream0)
            buf260 = reinterpret_tensor(buf257, (64, 576), (576, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_145, flatten_58, linear_102, silu_14, linear_103, mul_137, down_proj_14, add_92], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf255, reinterpret_tensor(buf259, (64, 1536), (1536, 1), 0), _frozen_param377, alpha=1, beta=1, out=buf260)
            buf262 = reinterpret_tensor(buf255, (2, 32, 576), (18432, 576, 1), 0); del buf255  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_149, pow_31, variance_30, add_93, rsqrt_30, hidden_states_151, hidden_states_152], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf260, _frozen_param136, buf262, 64, 576, stream=raw_stream0)
            buf263 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_149, pow_31, variance_30, add_93, rsqrt_30, hidden_states_151, hidden_states_152, linear_105], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf262, (64, 576), (576, 1), 0), _frozen_param514, out=buf263)
            buf264 = reinterpret_tensor(buf262, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_105, view_45, query_states_15, mul_140, x2_30, neg_30, x1_30, cat_31, mul_141, q_embed_15, linear_106, view_46, key_states_15, mul_142, x2_31, neg_31, x1_31, cat_32, mul_143, k_embed_15, getitem_104, hidden_states_153, key_15, linear_107, view_47, value_states_15, getitem_105, hidden_states_154, value_15, attn_output_75], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf263, _frozen_param272, buf264, 36864, stream=raw_stream0)
            buf265 = reinterpret_tensor(buf243, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_105, view_45, query_states_15, mul_140, x2_30, neg_30, x1_30, cat_31, mul_141, q_embed_15, linear_106, view_46, key_states_15, mul_142, x2_31, neg_31, x1_31, cat_32, mul_143, k_embed_15, getitem_104, hidden_states_153, key_15, linear_107, view_47, value_states_15, getitem_105, hidden_states_154, value_15, attn_output_75], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf263, _frozen_param272, buf265, 36864, stream=raw_stream0)
            buf266 = buf248; del buf248  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_105, view_45, query_states_15, mul_140, x2_30, neg_30, x1_30, cat_31, mul_141, q_embed_15, linear_106, view_46, key_states_15, mul_142, x2_31, neg_31, x1_31, cat_32, mul_143, k_embed_15, getitem_104, hidden_states_153, key_15, linear_107, view_47, value_states_15, getitem_105, hidden_states_154, value_15, attn_output_75], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf263, buf266, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_105, view_45, query_states_15, mul_140, x2_30, neg_30, x1_30, cat_31, mul_141, q_embed_15, linear_106, view_46, key_states_15, mul_142, x2_31, neg_31, x1_31, cat_32, mul_143, k_embed_15, getitem_104, hidden_states_153, key_15, linear_107, view_47, value_states_15, getitem_105, hidden_states_154, value_15, attn_output_75], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf267 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf264, buf265, buf266, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf264
            buf268 = buf267[0]
            assert_tensor_metadata(buf268, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf268, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf267
            buf272 = reinterpret_tensor(buf266, (64, 576), (576, 1), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_149, flatten_60, transpose_63, reshape_63, attn_output_79, add_96], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf260, reinterpret_tensor(buf268, (64, 576), (576, 1), 0), _frozen_param381, alpha=1, beta=1, out=buf272)
            buf274 = reinterpret_tensor(buf268, (2, 32, 576), (18432, 576, 1), 0); del buf268  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_155, pow_32, variance_31, add_97, rsqrt_31, hidden_states_157, hidden_states_158], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf272, _frozen_param141, buf274, 64, 576, stream=raw_stream0)
            buf275 = buf258; del buf258  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_155, pow_32, variance_31, add_97, rsqrt_31, hidden_states_157, hidden_states_158, linear_109], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf274, (64, 576), (576, 1), 0), _frozen_param515, out=buf275)
            buf276 = buf259; del buf259  # reuse
            # Topologically Sorted Source Nodes: [linear_109, silu_15, linear_110, mul_146], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf275, buf276, 98304, stream=raw_stream0)
            buf277 = reinterpret_tensor(buf274, (64, 576), (576, 1), 0); del buf274  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_155, flatten_62, linear_109, silu_15, linear_110, mul_146, down_proj_15, add_98], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf272, reinterpret_tensor(buf276, (64, 1536), (1536, 1), 0), _frozen_param384, alpha=1, beta=1, out=buf277)
            buf279 = reinterpret_tensor(buf272, (2, 32, 576), (18432, 576, 1), 0); del buf272  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_159, pow_33, variance_32, add_99, rsqrt_32, hidden_states_161, hidden_states_162], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf277, _frozen_param145, buf279, 64, 576, stream=raw_stream0)
            buf280 = buf263; del buf263  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_159, pow_33, variance_32, add_99, rsqrt_32, hidden_states_161, hidden_states_162, linear_112], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf279, (64, 576), (576, 1), 0), _frozen_param516, out=buf280)
            buf281 = reinterpret_tensor(buf279, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf279  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_112, view_48, query_states_16, mul_149, x2_32, neg_32, x1_32, cat_33, mul_150, q_embed_16, linear_113, view_49, key_states_16, mul_151, x2_33, neg_33, x1_33, cat_34, mul_152, k_embed_16, getitem_110, hidden_states_163, key_16, linear_114, view_50, value_states_16, getitem_111, hidden_states_164, value_16, attn_output_80], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf280, _frozen_param272, buf281, 36864, stream=raw_stream0)
            buf282 = reinterpret_tensor(buf260, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf260  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_112, view_48, query_states_16, mul_149, x2_32, neg_32, x1_32, cat_33, mul_150, q_embed_16, linear_113, view_49, key_states_16, mul_151, x2_33, neg_33, x1_33, cat_34, mul_152, k_embed_16, getitem_110, hidden_states_163, key_16, linear_114, view_50, value_states_16, getitem_111, hidden_states_164, value_16, attn_output_80], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf280, _frozen_param272, buf282, 36864, stream=raw_stream0)
            buf283 = buf265; del buf265  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_112, view_48, query_states_16, mul_149, x2_32, neg_32, x1_32, cat_33, mul_150, q_embed_16, linear_113, view_49, key_states_16, mul_151, x2_33, neg_33, x1_33, cat_34, mul_152, k_embed_16, getitem_110, hidden_states_163, key_16, linear_114, view_50, value_states_16, getitem_111, hidden_states_164, value_16, attn_output_80], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf280, buf283, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_112, view_48, query_states_16, mul_149, x2_32, neg_32, x1_32, cat_33, mul_150, q_embed_16, linear_113, view_49, key_states_16, mul_151, x2_33, neg_33, x1_33, cat_34, mul_152, k_embed_16, getitem_110, hidden_states_163, key_16, linear_114, view_50, value_states_16, getitem_111, hidden_states_164, value_16, attn_output_80], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf284 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf281, buf282, buf283, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf281
            buf285 = buf284[0]
            assert_tensor_metadata(buf285, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf285, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf284
            buf289 = reinterpret_tensor(buf283, (64, 576), (576, 1), 0); del buf283  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_159, flatten_64, transpose_67, reshape_67, attn_output_84, add_102], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf277, reinterpret_tensor(buf285, (64, 576), (576, 1), 0), _frozen_param388, alpha=1, beta=1, out=buf289)
            buf291 = reinterpret_tensor(buf285, (2, 32, 576), (18432, 576, 1), 0); del buf285  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_165, pow_34, variance_33, add_103, rsqrt_33, hidden_states_167, hidden_states_168], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf289, _frozen_param150, buf291, 64, 576, stream=raw_stream0)
            buf292 = buf275; del buf275  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_165, pow_34, variance_33, add_103, rsqrt_33, hidden_states_167, hidden_states_168, linear_116], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf291, (64, 576), (576, 1), 0), _frozen_param517, out=buf292)
            buf293 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [linear_116, silu_16, linear_117, mul_155], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf292, buf293, 98304, stream=raw_stream0)
            buf294 = reinterpret_tensor(buf291, (64, 576), (576, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_165, flatten_66, linear_116, silu_16, linear_117, mul_155, down_proj_16, add_104], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf289, reinterpret_tensor(buf293, (64, 1536), (1536, 1), 0), _frozen_param391, alpha=1, beta=1, out=buf294)
            buf296 = reinterpret_tensor(buf289, (2, 32, 576), (18432, 576, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_169, pow_35, variance_34, add_105, rsqrt_34, hidden_states_171, hidden_states_172], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf294, _frozen_param154, buf296, 64, 576, stream=raw_stream0)
            buf297 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_169, pow_35, variance_34, add_105, rsqrt_34, hidden_states_171, hidden_states_172, linear_119], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf296, (64, 576), (576, 1), 0), _frozen_param518, out=buf297)
            buf298 = reinterpret_tensor(buf296, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf296  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_119, view_51, query_states_17, mul_158, x2_34, neg_34, x1_34, cat_35, mul_159, q_embed_17, linear_120, view_52, key_states_17, mul_160, x2_35, neg_35, x1_35, cat_36, mul_161, k_embed_17, getitem_116, hidden_states_173, key_17, linear_121, view_53, value_states_17, getitem_117, hidden_states_174, value_17, attn_output_85], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf297, _frozen_param272, buf298, 36864, stream=raw_stream0)
            buf299 = reinterpret_tensor(buf277, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf277  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_119, view_51, query_states_17, mul_158, x2_34, neg_34, x1_34, cat_35, mul_159, q_embed_17, linear_120, view_52, key_states_17, mul_160, x2_35, neg_35, x1_35, cat_36, mul_161, k_embed_17, getitem_116, hidden_states_173, key_17, linear_121, view_53, value_states_17, getitem_117, hidden_states_174, value_17, attn_output_85], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf297, _frozen_param272, buf299, 36864, stream=raw_stream0)
            buf300 = buf282; del buf282  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_119, view_51, query_states_17, mul_158, x2_34, neg_34, x1_34, cat_35, mul_159, q_embed_17, linear_120, view_52, key_states_17, mul_160, x2_35, neg_35, x1_35, cat_36, mul_161, k_embed_17, getitem_116, hidden_states_173, key_17, linear_121, view_53, value_states_17, getitem_117, hidden_states_174, value_17, attn_output_85], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf297, buf300, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_119, view_51, query_states_17, mul_158, x2_34, neg_34, x1_34, cat_35, mul_159, q_embed_17, linear_120, view_52, key_states_17, mul_160, x2_35, neg_35, x1_35, cat_36, mul_161, k_embed_17, getitem_116, hidden_states_173, key_17, linear_121, view_53, value_states_17, getitem_117, hidden_states_174, value_17, attn_output_85], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf301 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf298, buf299, buf300, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf298
            buf302 = buf301[0]
            assert_tensor_metadata(buf302, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf302, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf301
            buf306 = reinterpret_tensor(buf300, (64, 576), (576, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_169, flatten_68, transpose_71, reshape_71, attn_output_89, add_108], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf294, reinterpret_tensor(buf302, (64, 576), (576, 1), 0), _frozen_param395, alpha=1, beta=1, out=buf306)
            buf308 = reinterpret_tensor(buf302, (2, 32, 576), (18432, 576, 1), 0); del buf302  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_175, pow_36, variance_35, add_109, rsqrt_35, hidden_states_177, hidden_states_178], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf306, _frozen_param159, buf308, 64, 576, stream=raw_stream0)
            buf309 = buf292; del buf292  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_175, pow_36, variance_35, add_109, rsqrt_35, hidden_states_177, hidden_states_178, linear_123], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf308, (64, 576), (576, 1), 0), _frozen_param519, out=buf309)
            buf310 = buf293; del buf293  # reuse
            # Topologically Sorted Source Nodes: [linear_123, silu_17, linear_124, mul_164], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf309, buf310, 98304, stream=raw_stream0)
            buf311 = reinterpret_tensor(buf308, (64, 576), (576, 1), 0); del buf308  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_175, flatten_70, linear_123, silu_17, linear_124, mul_164, down_proj_17, add_110], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf306, reinterpret_tensor(buf310, (64, 1536), (1536, 1), 0), _frozen_param398, alpha=1, beta=1, out=buf311)
            buf313 = reinterpret_tensor(buf306, (2, 32, 576), (18432, 576, 1), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_179, pow_37, variance_36, add_111, rsqrt_36, hidden_states_181, hidden_states_182], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf311, _frozen_param163, buf313, 64, 576, stream=raw_stream0)
            buf314 = buf297; del buf297  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_179, pow_37, variance_36, add_111, rsqrt_36, hidden_states_181, hidden_states_182, linear_126], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf313, (64, 576), (576, 1), 0), _frozen_param520, out=buf314)
            buf315 = reinterpret_tensor(buf313, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf313  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_126, view_54, query_states_18, mul_167, x2_36, neg_36, x1_36, cat_37, mul_168, q_embed_18, linear_127, view_55, key_states_18, mul_169, x2_37, neg_37, x1_37, cat_38, mul_170, k_embed_18, getitem_122, hidden_states_183, key_18, linear_128, view_56, value_states_18, getitem_123, hidden_states_184, value_18, attn_output_90], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf314, _frozen_param272, buf315, 36864, stream=raw_stream0)
            buf316 = reinterpret_tensor(buf294, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_126, view_54, query_states_18, mul_167, x2_36, neg_36, x1_36, cat_37, mul_168, q_embed_18, linear_127, view_55, key_states_18, mul_169, x2_37, neg_37, x1_37, cat_38, mul_170, k_embed_18, getitem_122, hidden_states_183, key_18, linear_128, view_56, value_states_18, getitem_123, hidden_states_184, value_18, attn_output_90], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf314, _frozen_param272, buf316, 36864, stream=raw_stream0)
            buf317 = buf299; del buf299  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_126, view_54, query_states_18, mul_167, x2_36, neg_36, x1_36, cat_37, mul_168, q_embed_18, linear_127, view_55, key_states_18, mul_169, x2_37, neg_37, x1_37, cat_38, mul_170, k_embed_18, getitem_122, hidden_states_183, key_18, linear_128, view_56, value_states_18, getitem_123, hidden_states_184, value_18, attn_output_90], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf314, buf317, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_126, view_54, query_states_18, mul_167, x2_36, neg_36, x1_36, cat_37, mul_168, q_embed_18, linear_127, view_55, key_states_18, mul_169, x2_37, neg_37, x1_37, cat_38, mul_170, k_embed_18, getitem_122, hidden_states_183, key_18, linear_128, view_56, value_states_18, getitem_123, hidden_states_184, value_18, attn_output_90], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf318 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf315, buf316, buf317, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf315
            buf319 = buf318[0]
            assert_tensor_metadata(buf319, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf319, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf318
            buf323 = reinterpret_tensor(buf317, (64, 576), (576, 1), 0); del buf317  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_179, flatten_72, transpose_75, reshape_75, attn_output_94, add_114], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf311, reinterpret_tensor(buf319, (64, 576), (576, 1), 0), _frozen_param402, alpha=1, beta=1, out=buf323)
            buf325 = reinterpret_tensor(buf319, (2, 32, 576), (18432, 576, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_185, pow_38, variance_37, add_115, rsqrt_37, hidden_states_187, hidden_states_188], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf323, _frozen_param168, buf325, 64, 576, stream=raw_stream0)
            buf326 = buf309; del buf309  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_185, pow_38, variance_37, add_115, rsqrt_37, hidden_states_187, hidden_states_188, linear_130], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf325, (64, 576), (576, 1), 0), _frozen_param521, out=buf326)
            buf327 = buf310; del buf310  # reuse
            # Topologically Sorted Source Nodes: [linear_130, silu_18, linear_131, mul_173], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf326, buf327, 98304, stream=raw_stream0)
            buf328 = reinterpret_tensor(buf325, (64, 576), (576, 1), 0); del buf325  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_185, flatten_74, linear_130, silu_18, linear_131, mul_173, down_proj_18, add_116], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf323, reinterpret_tensor(buf327, (64, 1536), (1536, 1), 0), _frozen_param405, alpha=1, beta=1, out=buf328)
            buf330 = reinterpret_tensor(buf323, (2, 32, 576), (18432, 576, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_189, pow_39, variance_38, add_117, rsqrt_38, hidden_states_191, hidden_states_192], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf328, _frozen_param172, buf330, 64, 576, stream=raw_stream0)
            buf331 = buf314; del buf314  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_189, pow_39, variance_38, add_117, rsqrt_38, hidden_states_191, hidden_states_192, linear_133], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf330, (64, 576), (576, 1), 0), _frozen_param522, out=buf331)
            buf332 = reinterpret_tensor(buf330, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_133, view_57, query_states_19, mul_176, x2_38, neg_38, x1_38, cat_39, mul_177, q_embed_19, linear_134, view_58, key_states_19, mul_178, x2_39, neg_39, x1_39, cat_40, mul_179, k_embed_19, getitem_128, hidden_states_193, key_19, linear_135, view_59, value_states_19, getitem_129, hidden_states_194, value_19, attn_output_95], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf331, _frozen_param272, buf332, 36864, stream=raw_stream0)
            buf333 = reinterpret_tensor(buf311, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf311  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_133, view_57, query_states_19, mul_176, x2_38, neg_38, x1_38, cat_39, mul_177, q_embed_19, linear_134, view_58, key_states_19, mul_178, x2_39, neg_39, x1_39, cat_40, mul_179, k_embed_19, getitem_128, hidden_states_193, key_19, linear_135, view_59, value_states_19, getitem_129, hidden_states_194, value_19, attn_output_95], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf331, _frozen_param272, buf333, 36864, stream=raw_stream0)
            buf334 = buf316; del buf316  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_133, view_57, query_states_19, mul_176, x2_38, neg_38, x1_38, cat_39, mul_177, q_embed_19, linear_134, view_58, key_states_19, mul_178, x2_39, neg_39, x1_39, cat_40, mul_179, k_embed_19, getitem_128, hidden_states_193, key_19, linear_135, view_59, value_states_19, getitem_129, hidden_states_194, value_19, attn_output_95], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf331, buf334, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_133, view_57, query_states_19, mul_176, x2_38, neg_38, x1_38, cat_39, mul_177, q_embed_19, linear_134, view_58, key_states_19, mul_178, x2_39, neg_39, x1_39, cat_40, mul_179, k_embed_19, getitem_128, hidden_states_193, key_19, linear_135, view_59, value_states_19, getitem_129, hidden_states_194, value_19, attn_output_95], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf335 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf332, buf333, buf334, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf332
            buf336 = buf335[0]
            assert_tensor_metadata(buf336, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf336, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf335
            buf340 = reinterpret_tensor(buf334, (64, 576), (576, 1), 0); del buf334  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_189, flatten_76, transpose_79, reshape_79, attn_output_99, add_120], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf328, reinterpret_tensor(buf336, (64, 576), (576, 1), 0), _frozen_param409, alpha=1, beta=1, out=buf340)
            buf342 = reinterpret_tensor(buf336, (2, 32, 576), (18432, 576, 1), 0); del buf336  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_195, pow_40, variance_39, add_121, rsqrt_39, hidden_states_197, hidden_states_198], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf340, _frozen_param177, buf342, 64, 576, stream=raw_stream0)
            buf343 = buf326; del buf326  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_195, pow_40, variance_39, add_121, rsqrt_39, hidden_states_197, hidden_states_198, linear_137], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf342, (64, 576), (576, 1), 0), _frozen_param523, out=buf343)
            buf344 = buf327; del buf327  # reuse
            # Topologically Sorted Source Nodes: [linear_137, silu_19, linear_138, mul_182], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf343, buf344, 98304, stream=raw_stream0)
            buf345 = reinterpret_tensor(buf342, (64, 576), (576, 1), 0); del buf342  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_195, flatten_78, linear_137, silu_19, linear_138, mul_182, down_proj_19, add_122], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf340, reinterpret_tensor(buf344, (64, 1536), (1536, 1), 0), _frozen_param412, alpha=1, beta=1, out=buf345)
            buf347 = reinterpret_tensor(buf340, (2, 32, 576), (18432, 576, 1), 0); del buf340  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_199, pow_41, variance_40, add_123, rsqrt_40, hidden_states_201, hidden_states_202], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf345, _frozen_param181, buf347, 64, 576, stream=raw_stream0)
            buf348 = buf331; del buf331  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_199, pow_41, variance_40, add_123, rsqrt_40, hidden_states_201, hidden_states_202, linear_140], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf347, (64, 576), (576, 1), 0), _frozen_param524, out=buf348)
            buf349 = reinterpret_tensor(buf347, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf347  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_140, view_60, query_states_20, mul_185, x2_40, neg_40, x1_40, cat_41, mul_186, q_embed_20, linear_141, view_61, key_states_20, mul_187, x2_41, neg_41, x1_41, cat_42, mul_188, k_embed_20, getitem_134, hidden_states_203, key_20, linear_142, view_62, value_states_20, getitem_135, hidden_states_204, value_20, attn_output_100], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf348, _frozen_param272, buf349, 36864, stream=raw_stream0)
            buf350 = reinterpret_tensor(buf328, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf328  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_140, view_60, query_states_20, mul_185, x2_40, neg_40, x1_40, cat_41, mul_186, q_embed_20, linear_141, view_61, key_states_20, mul_187, x2_41, neg_41, x1_41, cat_42, mul_188, k_embed_20, getitem_134, hidden_states_203, key_20, linear_142, view_62, value_states_20, getitem_135, hidden_states_204, value_20, attn_output_100], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf348, _frozen_param272, buf350, 36864, stream=raw_stream0)
            buf351 = buf333; del buf333  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_140, view_60, query_states_20, mul_185, x2_40, neg_40, x1_40, cat_41, mul_186, q_embed_20, linear_141, view_61, key_states_20, mul_187, x2_41, neg_41, x1_41, cat_42, mul_188, k_embed_20, getitem_134, hidden_states_203, key_20, linear_142, view_62, value_states_20, getitem_135, hidden_states_204, value_20, attn_output_100], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf348, buf351, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_140, view_60, query_states_20, mul_185, x2_40, neg_40, x1_40, cat_41, mul_186, q_embed_20, linear_141, view_61, key_states_20, mul_187, x2_41, neg_41, x1_41, cat_42, mul_188, k_embed_20, getitem_134, hidden_states_203, key_20, linear_142, view_62, value_states_20, getitem_135, hidden_states_204, value_20, attn_output_100], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf352 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf349, buf350, buf351, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf349
            buf353 = buf352[0]
            assert_tensor_metadata(buf353, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf353, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf352
            buf357 = reinterpret_tensor(buf351, (64, 576), (576, 1), 0); del buf351  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_199, flatten_80, transpose_83, reshape_83, attn_output_104, add_126], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf345, reinterpret_tensor(buf353, (64, 576), (576, 1), 0), _frozen_param416, alpha=1, beta=1, out=buf357)
            buf359 = reinterpret_tensor(buf353, (2, 32, 576), (18432, 576, 1), 0); del buf353  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_205, pow_42, variance_41, add_127, rsqrt_41, hidden_states_207, hidden_states_208], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf357, _frozen_param186, buf359, 64, 576, stream=raw_stream0)
            buf360 = buf343; del buf343  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_205, pow_42, variance_41, add_127, rsqrt_41, hidden_states_207, hidden_states_208, linear_144], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf359, (64, 576), (576, 1), 0), _frozen_param525, out=buf360)
            buf361 = buf344; del buf344  # reuse
            # Topologically Sorted Source Nodes: [linear_144, silu_20, linear_145, mul_191], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf360, buf361, 98304, stream=raw_stream0)
            buf362 = reinterpret_tensor(buf359, (64, 576), (576, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_205, flatten_82, linear_144, silu_20, linear_145, mul_191, down_proj_20, add_128], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf357, reinterpret_tensor(buf361, (64, 1536), (1536, 1), 0), _frozen_param419, alpha=1, beta=1, out=buf362)
            buf364 = reinterpret_tensor(buf357, (2, 32, 576), (18432, 576, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_209, pow_43, variance_42, add_129, rsqrt_42, hidden_states_211, hidden_states_212], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf362, _frozen_param190, buf364, 64, 576, stream=raw_stream0)
            buf365 = buf348; del buf348  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_209, pow_43, variance_42, add_129, rsqrt_42, hidden_states_211, hidden_states_212, linear_147], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf364, (64, 576), (576, 1), 0), _frozen_param526, out=buf365)
            buf366 = reinterpret_tensor(buf364, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf364  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_147, view_63, query_states_21, mul_194, x2_42, neg_42, x1_42, cat_43, mul_195, q_embed_21, linear_148, view_64, key_states_21, mul_196, x2_43, neg_43, x1_43, cat_44, mul_197, k_embed_21, getitem_140, hidden_states_213, key_21, linear_149, view_65, value_states_21, getitem_141, hidden_states_214, value_21, attn_output_105], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf365, _frozen_param272, buf366, 36864, stream=raw_stream0)
            buf367 = reinterpret_tensor(buf345, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf345  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_147, view_63, query_states_21, mul_194, x2_42, neg_42, x1_42, cat_43, mul_195, q_embed_21, linear_148, view_64, key_states_21, mul_196, x2_43, neg_43, x1_43, cat_44, mul_197, k_embed_21, getitem_140, hidden_states_213, key_21, linear_149, view_65, value_states_21, getitem_141, hidden_states_214, value_21, attn_output_105], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf365, _frozen_param272, buf367, 36864, stream=raw_stream0)
            buf368 = buf350; del buf350  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_147, view_63, query_states_21, mul_194, x2_42, neg_42, x1_42, cat_43, mul_195, q_embed_21, linear_148, view_64, key_states_21, mul_196, x2_43, neg_43, x1_43, cat_44, mul_197, k_embed_21, getitem_140, hidden_states_213, key_21, linear_149, view_65, value_states_21, getitem_141, hidden_states_214, value_21, attn_output_105], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf365, buf368, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_147, view_63, query_states_21, mul_194, x2_42, neg_42, x1_42, cat_43, mul_195, q_embed_21, linear_148, view_64, key_states_21, mul_196, x2_43, neg_43, x1_43, cat_44, mul_197, k_embed_21, getitem_140, hidden_states_213, key_21, linear_149, view_65, value_states_21, getitem_141, hidden_states_214, value_21, attn_output_105], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf369 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf366, buf367, buf368, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf366
            buf370 = buf369[0]
            assert_tensor_metadata(buf370, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf370, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf369
            buf374 = reinterpret_tensor(buf368, (64, 576), (576, 1), 0); del buf368  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_209, flatten_84, transpose_87, reshape_87, attn_output_109, add_132], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf362, reinterpret_tensor(buf370, (64, 576), (576, 1), 0), _frozen_param423, alpha=1, beta=1, out=buf374)
            buf376 = reinterpret_tensor(buf370, (2, 32, 576), (18432, 576, 1), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_215, pow_44, variance_43, add_133, rsqrt_43, hidden_states_217, hidden_states_218], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf374, _frozen_param195, buf376, 64, 576, stream=raw_stream0)
            buf377 = buf360; del buf360  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_215, pow_44, variance_43, add_133, rsqrt_43, hidden_states_217, hidden_states_218, linear_151], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf376, (64, 576), (576, 1), 0), _frozen_param527, out=buf377)
            buf378 = buf361; del buf361  # reuse
            # Topologically Sorted Source Nodes: [linear_151, silu_21, linear_152, mul_200], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf377, buf378, 98304, stream=raw_stream0)
            buf379 = reinterpret_tensor(buf376, (64, 576), (576, 1), 0); del buf376  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_215, flatten_86, linear_151, silu_21, linear_152, mul_200, down_proj_21, add_134], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf374, reinterpret_tensor(buf378, (64, 1536), (1536, 1), 0), _frozen_param426, alpha=1, beta=1, out=buf379)
            buf381 = reinterpret_tensor(buf374, (2, 32, 576), (18432, 576, 1), 0); del buf374  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_219, pow_45, variance_44, add_135, rsqrt_44, hidden_states_221, hidden_states_222], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf379, _frozen_param199, buf381, 64, 576, stream=raw_stream0)
            buf382 = buf365; del buf365  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_219, pow_45, variance_44, add_135, rsqrt_44, hidden_states_221, hidden_states_222, linear_154], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf381, (64, 576), (576, 1), 0), _frozen_param528, out=buf382)
            buf383 = reinterpret_tensor(buf381, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf381  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_154, view_66, query_states_22, mul_203, x2_44, neg_44, x1_44, cat_45, mul_204, q_embed_22, linear_155, view_67, key_states_22, mul_205, x2_45, neg_45, x1_45, cat_46, mul_206, k_embed_22, getitem_146, hidden_states_223, key_22, linear_156, view_68, value_states_22, getitem_147, hidden_states_224, value_22, attn_output_110], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf382, _frozen_param272, buf383, 36864, stream=raw_stream0)
            buf384 = reinterpret_tensor(buf362, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf362  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_154, view_66, query_states_22, mul_203, x2_44, neg_44, x1_44, cat_45, mul_204, q_embed_22, linear_155, view_67, key_states_22, mul_205, x2_45, neg_45, x1_45, cat_46, mul_206, k_embed_22, getitem_146, hidden_states_223, key_22, linear_156, view_68, value_states_22, getitem_147, hidden_states_224, value_22, attn_output_110], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf382, _frozen_param272, buf384, 36864, stream=raw_stream0)
            buf385 = buf367; del buf367  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_154, view_66, query_states_22, mul_203, x2_44, neg_44, x1_44, cat_45, mul_204, q_embed_22, linear_155, view_67, key_states_22, mul_205, x2_45, neg_45, x1_45, cat_46, mul_206, k_embed_22, getitem_146, hidden_states_223, key_22, linear_156, view_68, value_states_22, getitem_147, hidden_states_224, value_22, attn_output_110], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf382, buf385, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_154, view_66, query_states_22, mul_203, x2_44, neg_44, x1_44, cat_45, mul_204, q_embed_22, linear_155, view_67, key_states_22, mul_205, x2_45, neg_45, x1_45, cat_46, mul_206, k_embed_22, getitem_146, hidden_states_223, key_22, linear_156, view_68, value_states_22, getitem_147, hidden_states_224, value_22, attn_output_110], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf386 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf383, buf384, buf385, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf383
            buf387 = buf386[0]
            assert_tensor_metadata(buf387, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf387, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf386
            buf391 = reinterpret_tensor(buf385, (64, 576), (576, 1), 0); del buf385  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_219, flatten_88, transpose_91, reshape_91, attn_output_114, add_138], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf379, reinterpret_tensor(buf387, (64, 576), (576, 1), 0), _frozen_param430, alpha=1, beta=1, out=buf391)
            buf393 = reinterpret_tensor(buf387, (2, 32, 576), (18432, 576, 1), 0); del buf387  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_225, pow_46, variance_45, add_139, rsqrt_45, hidden_states_227, hidden_states_228], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf391, _frozen_param204, buf393, 64, 576, stream=raw_stream0)
            buf394 = buf377; del buf377  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_225, pow_46, variance_45, add_139, rsqrt_45, hidden_states_227, hidden_states_228, linear_158], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf393, (64, 576), (576, 1), 0), _frozen_param529, out=buf394)
            buf395 = buf378; del buf378  # reuse
            # Topologically Sorted Source Nodes: [linear_158, silu_22, linear_159, mul_209], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf394, buf395, 98304, stream=raw_stream0)
            buf396 = reinterpret_tensor(buf393, (64, 576), (576, 1), 0); del buf393  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_225, flatten_90, linear_158, silu_22, linear_159, mul_209, down_proj_22, add_140], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf391, reinterpret_tensor(buf395, (64, 1536), (1536, 1), 0), _frozen_param433, alpha=1, beta=1, out=buf396)
            buf398 = reinterpret_tensor(buf391, (2, 32, 576), (18432, 576, 1), 0); del buf391  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_229, pow_47, variance_46, add_141, rsqrt_46, hidden_states_231, hidden_states_232], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf396, _frozen_param208, buf398, 64, 576, stream=raw_stream0)
            buf399 = buf382; del buf382  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_229, pow_47, variance_46, add_141, rsqrt_46, hidden_states_231, hidden_states_232, linear_161], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf398, (64, 576), (576, 1), 0), _frozen_param530, out=buf399)
            buf400 = reinterpret_tensor(buf398, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf398  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_161, view_69, query_states_23, mul_212, x2_46, neg_46, x1_46, cat_47, mul_213, q_embed_23, linear_162, view_70, key_states_23, mul_214, x2_47, neg_47, x1_47, cat_48, mul_215, k_embed_23, getitem_152, hidden_states_233, key_23, linear_163, view_71, value_states_23, getitem_153, hidden_states_234, value_23, attn_output_115], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf399, _frozen_param272, buf400, 36864, stream=raw_stream0)
            buf401 = reinterpret_tensor(buf379, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf379  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_161, view_69, query_states_23, mul_212, x2_46, neg_46, x1_46, cat_47, mul_213, q_embed_23, linear_162, view_70, key_states_23, mul_214, x2_47, neg_47, x1_47, cat_48, mul_215, k_embed_23, getitem_152, hidden_states_233, key_23, linear_163, view_71, value_states_23, getitem_153, hidden_states_234, value_23, attn_output_115], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf399, _frozen_param272, buf401, 36864, stream=raw_stream0)
            buf402 = buf384; del buf384  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_161, view_69, query_states_23, mul_212, x2_46, neg_46, x1_46, cat_47, mul_213, q_embed_23, linear_162, view_70, key_states_23, mul_214, x2_47, neg_47, x1_47, cat_48, mul_215, k_embed_23, getitem_152, hidden_states_233, key_23, linear_163, view_71, value_states_23, getitem_153, hidden_states_234, value_23, attn_output_115], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf399, buf402, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_161, view_69, query_states_23, mul_212, x2_46, neg_46, x1_46, cat_47, mul_213, q_embed_23, linear_162, view_70, key_states_23, mul_214, x2_47, neg_47, x1_47, cat_48, mul_215, k_embed_23, getitem_152, hidden_states_233, key_23, linear_163, view_71, value_states_23, getitem_153, hidden_states_234, value_23, attn_output_115], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf403 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf400, buf401, buf402, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf400
            buf404 = buf403[0]
            assert_tensor_metadata(buf404, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf404, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf403
            buf408 = reinterpret_tensor(buf402, (64, 576), (576, 1), 0); del buf402  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_229, flatten_92, transpose_95, reshape_95, attn_output_119, add_144], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf396, reinterpret_tensor(buf404, (64, 576), (576, 1), 0), _frozen_param437, alpha=1, beta=1, out=buf408)
            buf410 = reinterpret_tensor(buf404, (2, 32, 576), (18432, 576, 1), 0); del buf404  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_235, pow_48, variance_47, add_145, rsqrt_47, hidden_states_237, hidden_states_238], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf408, _frozen_param213, buf410, 64, 576, stream=raw_stream0)
            buf411 = buf394; del buf394  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_235, pow_48, variance_47, add_145, rsqrt_47, hidden_states_237, hidden_states_238, linear_165], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf410, (64, 576), (576, 1), 0), _frozen_param531, out=buf411)
            buf412 = buf395; del buf395  # reuse
            # Topologically Sorted Source Nodes: [linear_165, silu_23, linear_166, mul_218], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf411, buf412, 98304, stream=raw_stream0)
            buf413 = reinterpret_tensor(buf410, (64, 576), (576, 1), 0); del buf410  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_235, flatten_94, linear_165, silu_23, linear_166, mul_218, down_proj_23, add_146], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf408, reinterpret_tensor(buf412, (64, 1536), (1536, 1), 0), _frozen_param440, alpha=1, beta=1, out=buf413)
            buf415 = reinterpret_tensor(buf408, (2, 32, 576), (18432, 576, 1), 0); del buf408  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_239, pow_49, variance_48, add_147, rsqrt_48, hidden_states_241, hidden_states_242], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf413, _frozen_param217, buf415, 64, 576, stream=raw_stream0)
            buf416 = buf399; del buf399  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_239, pow_49, variance_48, add_147, rsqrt_48, hidden_states_241, hidden_states_242, linear_168], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf415, (64, 576), (576, 1), 0), _frozen_param532, out=buf416)
            buf417 = reinterpret_tensor(buf415, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf415  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_168, view_72, query_states_24, mul_221, x2_48, neg_48, x1_48, cat_49, mul_222, q_embed_24, linear_169, view_73, key_states_24, mul_223, x2_49, neg_49, x1_49, cat_50, mul_224, k_embed_24, getitem_158, hidden_states_243, key_24, linear_170, view_74, value_states_24, getitem_159, hidden_states_244, value_24, attn_output_120], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf416, _frozen_param272, buf417, 36864, stream=raw_stream0)
            buf418 = reinterpret_tensor(buf396, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf396  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_168, view_72, query_states_24, mul_221, x2_48, neg_48, x1_48, cat_49, mul_222, q_embed_24, linear_169, view_73, key_states_24, mul_223, x2_49, neg_49, x1_49, cat_50, mul_224, k_embed_24, getitem_158, hidden_states_243, key_24, linear_170, view_74, value_states_24, getitem_159, hidden_states_244, value_24, attn_output_120], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf416, _frozen_param272, buf418, 36864, stream=raw_stream0)
            buf419 = buf401; del buf401  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_168, view_72, query_states_24, mul_221, x2_48, neg_48, x1_48, cat_49, mul_222, q_embed_24, linear_169, view_73, key_states_24, mul_223, x2_49, neg_49, x1_49, cat_50, mul_224, k_embed_24, getitem_158, hidden_states_243, key_24, linear_170, view_74, value_states_24, getitem_159, hidden_states_244, value_24, attn_output_120], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf416, buf419, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_168, view_72, query_states_24, mul_221, x2_48, neg_48, x1_48, cat_49, mul_222, q_embed_24, linear_169, view_73, key_states_24, mul_223, x2_49, neg_49, x1_49, cat_50, mul_224, k_embed_24, getitem_158, hidden_states_243, key_24, linear_170, view_74, value_states_24, getitem_159, hidden_states_244, value_24, attn_output_120], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf420 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf417, buf418, buf419, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf417
            buf421 = buf420[0]
            assert_tensor_metadata(buf421, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf421, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf420
            buf425 = reinterpret_tensor(buf419, (64, 576), (576, 1), 0); del buf419  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_239, flatten_96, transpose_99, reshape_99, attn_output_124, add_150], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf413, reinterpret_tensor(buf421, (64, 576), (576, 1), 0), _frozen_param444, alpha=1, beta=1, out=buf425)
            buf427 = reinterpret_tensor(buf421, (2, 32, 576), (18432, 576, 1), 0); del buf421  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_245, pow_50, variance_49, add_151, rsqrt_49, hidden_states_247, hidden_states_248], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf425, _frozen_param222, buf427, 64, 576, stream=raw_stream0)
            buf428 = buf411; del buf411  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_245, pow_50, variance_49, add_151, rsqrt_49, hidden_states_247, hidden_states_248, linear_172], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf427, (64, 576), (576, 1), 0), _frozen_param533, out=buf428)
            buf429 = buf412; del buf412  # reuse
            # Topologically Sorted Source Nodes: [linear_172, silu_24, linear_173, mul_227], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf428, buf429, 98304, stream=raw_stream0)
            buf430 = reinterpret_tensor(buf427, (64, 576), (576, 1), 0); del buf427  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_245, flatten_98, linear_172, silu_24, linear_173, mul_227, down_proj_24, add_152], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf425, reinterpret_tensor(buf429, (64, 1536), (1536, 1), 0), _frozen_param447, alpha=1, beta=1, out=buf430)
            buf432 = reinterpret_tensor(buf425, (2, 32, 576), (18432, 576, 1), 0); del buf425  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_249, pow_51, variance_50, add_153, rsqrt_50, hidden_states_251, hidden_states_252], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf430, _frozen_param226, buf432, 64, 576, stream=raw_stream0)
            buf433 = buf416; del buf416  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_249, pow_51, variance_50, add_153, rsqrt_50, hidden_states_251, hidden_states_252, linear_175], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf432, (64, 576), (576, 1), 0), _frozen_param534, out=buf433)
            buf434 = reinterpret_tensor(buf432, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf432  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_175, view_75, query_states_25, mul_230, x2_50, neg_50, x1_50, cat_51, mul_231, q_embed_25, linear_176, view_76, key_states_25, mul_232, x2_51, neg_51, x1_51, cat_52, mul_233, k_embed_25, getitem_164, hidden_states_253, key_25, linear_177, view_77, value_states_25, getitem_165, hidden_states_254, value_25, attn_output_125], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf433, _frozen_param272, buf434, 36864, stream=raw_stream0)
            buf435 = reinterpret_tensor(buf413, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf413  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_175, view_75, query_states_25, mul_230, x2_50, neg_50, x1_50, cat_51, mul_231, q_embed_25, linear_176, view_76, key_states_25, mul_232, x2_51, neg_51, x1_51, cat_52, mul_233, k_embed_25, getitem_164, hidden_states_253, key_25, linear_177, view_77, value_states_25, getitem_165, hidden_states_254, value_25, attn_output_125], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf433, _frozen_param272, buf435, 36864, stream=raw_stream0)
            buf436 = buf418; del buf418  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_175, view_75, query_states_25, mul_230, x2_50, neg_50, x1_50, cat_51, mul_231, q_embed_25, linear_176, view_76, key_states_25, mul_232, x2_51, neg_51, x1_51, cat_52, mul_233, k_embed_25, getitem_164, hidden_states_253, key_25, linear_177, view_77, value_states_25, getitem_165, hidden_states_254, value_25, attn_output_125], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf433, buf436, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_175, view_75, query_states_25, mul_230, x2_50, neg_50, x1_50, cat_51, mul_231, q_embed_25, linear_176, view_76, key_states_25, mul_232, x2_51, neg_51, x1_51, cat_52, mul_233, k_embed_25, getitem_164, hidden_states_253, key_25, linear_177, view_77, value_states_25, getitem_165, hidden_states_254, value_25, attn_output_125], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf437 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf434, buf435, buf436, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf434
            buf438 = buf437[0]
            assert_tensor_metadata(buf438, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf438, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf437
            buf442 = reinterpret_tensor(buf436, (64, 576), (576, 1), 0); del buf436  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_249, flatten_100, transpose_103, reshape_103, attn_output_129, add_156], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf430, reinterpret_tensor(buf438, (64, 576), (576, 1), 0), _frozen_param451, alpha=1, beta=1, out=buf442)
            buf444 = reinterpret_tensor(buf438, (2, 32, 576), (18432, 576, 1), 0); del buf438  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_255, pow_52, variance_51, add_157, rsqrt_51, hidden_states_257, hidden_states_258], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf442, _frozen_param231, buf444, 64, 576, stream=raw_stream0)
            buf445 = buf428; del buf428  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_255, pow_52, variance_51, add_157, rsqrt_51, hidden_states_257, hidden_states_258, linear_179], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf444, (64, 576), (576, 1), 0), _frozen_param535, out=buf445)
            buf446 = buf429; del buf429  # reuse
            # Topologically Sorted Source Nodes: [linear_179, silu_25, linear_180, mul_236], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf445, buf446, 98304, stream=raw_stream0)
            buf447 = reinterpret_tensor(buf444, (64, 576), (576, 1), 0); del buf444  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_255, flatten_102, linear_179, silu_25, linear_180, mul_236, down_proj_25, add_158], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf442, reinterpret_tensor(buf446, (64, 1536), (1536, 1), 0), _frozen_param454, alpha=1, beta=1, out=buf447)
            buf449 = reinterpret_tensor(buf442, (2, 32, 576), (18432, 576, 1), 0); del buf442  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_259, pow_53, variance_52, add_159, rsqrt_52, hidden_states_261, hidden_states_262], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf447, _frozen_param235, buf449, 64, 576, stream=raw_stream0)
            buf450 = buf433; del buf433  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_259, pow_53, variance_52, add_159, rsqrt_52, hidden_states_261, hidden_states_262, linear_182], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf449, (64, 576), (576, 1), 0), _frozen_param536, out=buf450)
            buf451 = reinterpret_tensor(buf449, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf449  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_182, view_78, query_states_26, mul_239, x2_52, neg_52, x1_52, cat_53, mul_240, q_embed_26, linear_183, view_79, key_states_26, mul_241, x2_53, neg_53, x1_53, cat_54, mul_242, k_embed_26, getitem_170, hidden_states_263, key_26, linear_184, view_80, value_states_26, getitem_171, hidden_states_264, value_26, attn_output_130], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf450, _frozen_param272, buf451, 36864, stream=raw_stream0)
            buf452 = reinterpret_tensor(buf430, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf430  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_182, view_78, query_states_26, mul_239, x2_52, neg_52, x1_52, cat_53, mul_240, q_embed_26, linear_183, view_79, key_states_26, mul_241, x2_53, neg_53, x1_53, cat_54, mul_242, k_embed_26, getitem_170, hidden_states_263, key_26, linear_184, view_80, value_states_26, getitem_171, hidden_states_264, value_26, attn_output_130], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf450, _frozen_param272, buf452, 36864, stream=raw_stream0)
            buf453 = buf435; del buf435  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_182, view_78, query_states_26, mul_239, x2_52, neg_52, x1_52, cat_53, mul_240, q_embed_26, linear_183, view_79, key_states_26, mul_241, x2_53, neg_53, x1_53, cat_54, mul_242, k_embed_26, getitem_170, hidden_states_263, key_26, linear_184, view_80, value_states_26, getitem_171, hidden_states_264, value_26, attn_output_130], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf450, buf453, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_182, view_78, query_states_26, mul_239, x2_52, neg_52, x1_52, cat_53, mul_240, q_embed_26, linear_183, view_79, key_states_26, mul_241, x2_53, neg_53, x1_53, cat_54, mul_242, k_embed_26, getitem_170, hidden_states_263, key_26, linear_184, view_80, value_states_26, getitem_171, hidden_states_264, value_26, attn_output_130], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf454 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf451, buf452, buf453, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf451
            buf455 = buf454[0]
            assert_tensor_metadata(buf455, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf455, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf454
            buf459 = reinterpret_tensor(buf453, (64, 576), (576, 1), 0); del buf453  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_259, flatten_104, transpose_107, reshape_107, attn_output_134, add_162], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf447, reinterpret_tensor(buf455, (64, 576), (576, 1), 0), _frozen_param458, alpha=1, beta=1, out=buf459)
            buf461 = reinterpret_tensor(buf455, (2, 32, 576), (18432, 576, 1), 0); del buf455  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_265, pow_54, variance_53, add_163, rsqrt_53, hidden_states_267, hidden_states_268], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf459, _frozen_param240, buf461, 64, 576, stream=raw_stream0)
            buf462 = buf445; del buf445  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_265, pow_54, variance_53, add_163, rsqrt_53, hidden_states_267, hidden_states_268, linear_186], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf461, (64, 576), (576, 1), 0), _frozen_param537, out=buf462)
            buf463 = buf446; del buf446  # reuse
            # Topologically Sorted Source Nodes: [linear_186, silu_26, linear_187, mul_245], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf462, buf463, 98304, stream=raw_stream0)
            buf464 = reinterpret_tensor(buf461, (64, 576), (576, 1), 0); del buf461  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_265, flatten_106, linear_186, silu_26, linear_187, mul_245, down_proj_26, add_164], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf459, reinterpret_tensor(buf463, (64, 1536), (1536, 1), 0), _frozen_param461, alpha=1, beta=1, out=buf464)
            buf466 = reinterpret_tensor(buf459, (2, 32, 576), (18432, 576, 1), 0); del buf459  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_269, pow_55, variance_54, add_165, rsqrt_54, hidden_states_271, hidden_states_272], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf464, _frozen_param244, buf466, 64, 576, stream=raw_stream0)
            buf467 = buf450; del buf450  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_269, pow_55, variance_54, add_165, rsqrt_54, hidden_states_271, hidden_states_272, linear_189], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf466, (64, 576), (576, 1), 0), _frozen_param538, out=buf467)
            buf468 = reinterpret_tensor(buf466, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf466  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_189, view_81, query_states_27, mul_248, x2_54, neg_54, x1_54, cat_55, mul_249, q_embed_27, linear_190, view_82, key_states_27, mul_250, x2_55, neg_55, x1_55, cat_56, mul_251, k_embed_27, getitem_176, hidden_states_273, key_27, linear_191, view_83, value_states_27, getitem_177, hidden_states_274, value_27, attn_output_135], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf467, _frozen_param272, buf468, 36864, stream=raw_stream0)
            buf469 = reinterpret_tensor(buf447, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf447  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_189, view_81, query_states_27, mul_248, x2_54, neg_54, x1_54, cat_55, mul_249, q_embed_27, linear_190, view_82, key_states_27, mul_250, x2_55, neg_55, x1_55, cat_56, mul_251, k_embed_27, getitem_176, hidden_states_273, key_27, linear_191, view_83, value_states_27, getitem_177, hidden_states_274, value_27, attn_output_135], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf467, _frozen_param272, buf469, 36864, stream=raw_stream0)
            buf470 = buf452; del buf452  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_189, view_81, query_states_27, mul_248, x2_54, neg_54, x1_54, cat_55, mul_249, q_embed_27, linear_190, view_82, key_states_27, mul_250, x2_55, neg_55, x1_55, cat_56, mul_251, k_embed_27, getitem_176, hidden_states_273, key_27, linear_191, view_83, value_states_27, getitem_177, hidden_states_274, value_27, attn_output_135], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf467, buf470, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_189, view_81, query_states_27, mul_248, x2_54, neg_54, x1_54, cat_55, mul_249, q_embed_27, linear_190, view_82, key_states_27, mul_250, x2_55, neg_55, x1_55, cat_56, mul_251, k_embed_27, getitem_176, hidden_states_273, key_27, linear_191, view_83, value_states_27, getitem_177, hidden_states_274, value_27, attn_output_135], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf471 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf468, buf469, buf470, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf468
            buf472 = buf471[0]
            assert_tensor_metadata(buf472, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf472, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf471
            buf476 = reinterpret_tensor(buf470, (64, 576), (576, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_269, flatten_108, transpose_111, reshape_111, attn_output_139, add_168], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf464, reinterpret_tensor(buf472, (64, 576), (576, 1), 0), _frozen_param465, alpha=1, beta=1, out=buf476)
            buf478 = reinterpret_tensor(buf472, (2, 32, 576), (18432, 576, 1), 0); del buf472  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_275, pow_56, variance_55, add_169, rsqrt_55, hidden_states_277, hidden_states_278], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf476, _frozen_param249, buf478, 64, 576, stream=raw_stream0)
            buf479 = buf462; del buf462  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_275, pow_56, variance_55, add_169, rsqrt_55, hidden_states_277, hidden_states_278, linear_193], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf478, (64, 576), (576, 1), 0), _frozen_param539, out=buf479)
            buf480 = buf463; del buf463  # reuse
            # Topologically Sorted Source Nodes: [linear_193, silu_27, linear_194, mul_254], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf479, buf480, 98304, stream=raw_stream0)
            buf481 = reinterpret_tensor(buf478, (64, 576), (576, 1), 0); del buf478  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_275, flatten_110, linear_193, silu_27, linear_194, mul_254, down_proj_27, add_170], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf476, reinterpret_tensor(buf480, (64, 1536), (1536, 1), 0), _frozen_param468, alpha=1, beta=1, out=buf481)
            buf483 = reinterpret_tensor(buf476, (2, 32, 576), (18432, 576, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_279, pow_57, variance_56, add_171, rsqrt_56, hidden_states_281, hidden_states_282], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf481, _frozen_param253, buf483, 64, 576, stream=raw_stream0)
            buf484 = buf467; del buf467  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_279, pow_57, variance_56, add_171, rsqrt_56, hidden_states_281, hidden_states_282, linear_196], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf483, (64, 576), (576, 1), 0), _frozen_param540, out=buf484)
            buf485 = reinterpret_tensor(buf483, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf483  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_196, view_84, query_states_28, mul_257, x2_56, neg_56, x1_56, cat_57, mul_258, q_embed_28, linear_197, view_85, key_states_28, mul_259, x2_57, neg_57, x1_57, cat_58, mul_260, k_embed_28, getitem_182, hidden_states_283, key_28, linear_198, view_86, value_states_28, getitem_183, hidden_states_284, value_28, attn_output_140], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf484, _frozen_param272, buf485, 36864, stream=raw_stream0)
            buf486 = reinterpret_tensor(buf464, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf464  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_196, view_84, query_states_28, mul_257, x2_56, neg_56, x1_56, cat_57, mul_258, q_embed_28, linear_197, view_85, key_states_28, mul_259, x2_57, neg_57, x1_57, cat_58, mul_260, k_embed_28, getitem_182, hidden_states_283, key_28, linear_198, view_86, value_states_28, getitem_183, hidden_states_284, value_28, attn_output_140], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf484, _frozen_param272, buf486, 36864, stream=raw_stream0)
            buf487 = buf469; del buf469  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_196, view_84, query_states_28, mul_257, x2_56, neg_56, x1_56, cat_57, mul_258, q_embed_28, linear_197, view_85, key_states_28, mul_259, x2_57, neg_57, x1_57, cat_58, mul_260, k_embed_28, getitem_182, hidden_states_283, key_28, linear_198, view_86, value_states_28, getitem_183, hidden_states_284, value_28, attn_output_140], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf484, buf487, 36864, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_196, view_84, query_states_28, mul_257, x2_56, neg_56, x1_56, cat_57, mul_258, q_embed_28, linear_197, view_85, key_states_28, mul_259, x2_57, neg_57, x1_57, cat_58, mul_260, k_embed_28, getitem_182, hidden_states_283, key_28, linear_198, view_86, value_states_28, getitem_183, hidden_states_284, value_28, attn_output_140], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf488 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf485, buf486, buf487, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf485
            buf489 = buf488[0]
            assert_tensor_metadata(buf489, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf489, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf488
            buf493 = reinterpret_tensor(buf487, (64, 576), (576, 1), 0); del buf487  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_279, flatten_112, transpose_115, reshape_115, attn_output_144, add_174], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf481, reinterpret_tensor(buf489, (64, 576), (576, 1), 0), _frozen_param472, alpha=1, beta=1, out=buf493)
            buf495 = reinterpret_tensor(buf489, (2, 32, 576), (18432, 576, 1), 0); del buf489  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_285, pow_58, variance_57, add_175, rsqrt_57, hidden_states_287, hidden_states_288], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf493, _frozen_param258, buf495, 64, 576, stream=raw_stream0)
            buf496 = buf479; del buf479  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_285, pow_58, variance_57, add_175, rsqrt_57, hidden_states_287, hidden_states_288, linear_200], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf495, (64, 576), (576, 1), 0), _frozen_param541, out=buf496)
            buf497 = buf480; del buf480  # reuse
            # Topologically Sorted Source Nodes: [linear_200, silu_28, linear_201, mul_263], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf496, buf497, 98304, stream=raw_stream0)
            buf498 = reinterpret_tensor(buf495, (64, 576), (576, 1), 0); del buf495  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_285, flatten_114, linear_200, silu_28, linear_201, mul_263, down_proj_28, add_176], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf493, reinterpret_tensor(buf497, (64, 1536), (1536, 1), 0), _frozen_param475, alpha=1, beta=1, out=buf498)
            buf500 = reinterpret_tensor(buf493, (2, 32, 576), (18432, 576, 1), 0); del buf493  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_289, pow_59, variance_58, add_177, rsqrt_58, hidden_states_291, hidden_states_292], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf498, _frozen_param262, buf500, 64, 576, stream=raw_stream0)
            buf501 = buf484; del buf484  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_289, pow_59, variance_58, add_177, rsqrt_58, hidden_states_291, hidden_states_292, linear_203], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf500, (64, 576), (576, 1), 0), _frozen_param542, out=buf501)
            buf502 = reinterpret_tensor(buf500, (2, 9, 32, 64), (18432, 64, 576, 1), 0); del buf500  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_203, view_87, query_states_29, mul_266, x2_58, neg_58, x1_58, cat_59, mul_267, q_embed_29, linear_204, view_88, key_states_29, mul_268, x2_59, neg_59, x1_59, cat_60, mul_269, k_embed_29, getitem_188, hidden_states_293, key_29, linear_205, view_89, value_states_29, getitem_189, hidden_states_294, value_29, attn_output_145], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_5.run(buf501, _frozen_param272, buf502, 36864, stream=raw_stream0)
            buf503 = reinterpret_tensor(buf481, (2, 9, 32, 64), (18432, 2048, 64, 1), 0); del buf481  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_203, view_87, query_states_29, mul_266, x2_58, neg_58, x1_58, cat_59, mul_267, q_embed_29, linear_204, view_88, key_states_29, mul_268, x2_59, neg_59, x1_59, cat_60, mul_269, k_embed_29, getitem_188, hidden_states_293, key_29, linear_205, view_89, value_states_29, getitem_189, hidden_states_294, value_29, attn_output_145], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_6.run(buf501, _frozen_param272, buf503, 36864, stream=raw_stream0)
            buf504 = buf486; del buf486  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_203, view_87, query_states_29, mul_266, x2_58, neg_58, x1_58, cat_59, mul_267, q_embed_29, linear_204, view_88, key_states_29, mul_268, x2_59, neg_59, x1_59, cat_60, mul_269, k_embed_29, getitem_188, hidden_states_293, key_29, linear_205, view_89, value_states_29, getitem_189, hidden_states_294, value_29, attn_output_145], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_cat_clone_eq_expand_index_le_mul_neg_new_ones_scalar_tensor_slice_split_with_sizes_transpose_unsqueeze_view_where_7.run(buf501, buf504, 36864, stream=raw_stream0)
            del buf501
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_203, view_87, query_states_29, mul_266, x2_58, neg_58, x1_58, cat_59, mul_267, q_embed_29, linear_204, view_88, key_states_29, mul_268, x2_59, neg_59, x1_59, cat_60, mul_269, k_embed_29, getitem_188, hidden_states_293, key_29, linear_205, view_89, value_states_29, getitem_189, hidden_states_294, value_29, attn_output_145], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.slice, aten.neg, aten.clone, aten._scaled_dot_product_efficient_attention]
            buf505 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf502, buf503, buf504, reinterpret_tensor(buf7, (2, 9, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf502
            del buf503
            del buf7
            buf506 = buf505[0]
            assert_tensor_metadata(buf506, (2, 9, 32, 64), (18432, 64, 576, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf506, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf505
            buf510 = reinterpret_tensor(buf504, (64, 576), (576, 1), 0); del buf504  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_289, flatten_116, transpose_119, reshape_119, attn_output_149, add_180], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf498, reinterpret_tensor(buf506, (64, 576), (576, 1), 0), _frozen_param479, alpha=1, beta=1, out=buf510)
            del buf498
            buf512 = reinterpret_tensor(buf506, (2, 32, 576), (18432, 576, 1), 0); del buf506  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_295, pow_60, variance_59, add_181, rsqrt_59, hidden_states_297, hidden_states_298], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_8.run(buf510, _frozen_param267, buf512, 64, 576, stream=raw_stream0)
            buf513 = buf496; del buf496  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_295, pow_60, variance_59, add_181, rsqrt_59, hidden_states_297, hidden_states_298, linear_207], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf512, (64, 576), (576, 1), 0), _frozen_param543, out=buf513)
            buf514 = buf497; del buf497  # reuse
            # Topologically Sorted Source Nodes: [linear_207, silu_29, linear_208, mul_272], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_split_with_sizes_9.run(buf513, buf514, 98304, stream=raw_stream0)
            del buf513
            buf515 = reinterpret_tensor(buf512, (64, 576), (576, 1), 0); del buf512  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_295, flatten_118, linear_207, silu_29, linear_208, mul_272, down_proj_29, add_182], Original ATen: [aten.view, aten.split_with_sizes, aten._unsafe_view, aten.silu, aten.mul, aten.add]
            extern_kernels.addmm(buf510, reinterpret_tensor(buf514, (64, 1536), (1536, 1), 0), _frozen_param482, alpha=1, beta=1, out=buf515)
            del buf510
            del buf514
            buf517 = reinterpret_tensor(buf515, (2, 32, 576), (18432, 576, 1), 0); del buf515  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_299, pow_61, variance_60, add_183, rsqrt_60, hidden_states_301, hidden_states_302], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_10.run(buf517, _frozen_param271, 64, 576, stream=raw_stream0)
            buf518 = empty_strided_cuda((64, 49152), (49152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_299, pow_61, variance_60, add_183, rsqrt_60, hidden_states_301, hidden_states_302, logits], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf517, (64, 576), (576, 1), 0), _frozen_param483, out=buf518)
            del buf517
        return (reinterpret_tensor(buf518, (2, 32, 49152), (1572864, 49152, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((49152, 576), (576, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param24
    _frozen_param24 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param33
    _frozen_param33 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param87
    _frozen_param87 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param105
    _frozen_param105 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param118
    _frozen_param118 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param123
    _frozen_param123 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param141
    _frozen_param141 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param145
    _frozen_param145 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param154
    _frozen_param154 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param168
    _frozen_param168 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param177
    _frozen_param177 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param181
    _frozen_param181 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param199
    _frozen_param199 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param204
    _frozen_param204 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param213
    _frozen_param213 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param217
    _frozen_param217 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param222
    _frozen_param222 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param235
    _frozen_param235 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param249
    _frozen_param249 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param267
    _frozen_param267 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param271
    _frozen_param271 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param272
    _frozen_param272 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param484
    _frozen_param484 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param485
    _frozen_param485 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param279
    _frozen_param279 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param486
    _frozen_param486 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param283
    _frozen_param283 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param487
    _frozen_param487 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param488
    _frozen_param488 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param489
    _frozen_param489 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param490
    _frozen_param490 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param297
    _frozen_param297 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param491
    _frozen_param491 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param300
    _frozen_param300 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param492
    _frozen_param492 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param493
    _frozen_param493 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param307
    _frozen_param307 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param494
    _frozen_param494 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param311
    _frozen_param311 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param495
    _frozen_param495 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param496
    _frozen_param496 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param497
    _frozen_param497 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param321
    _frozen_param321 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param498
    _frozen_param498 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param325
    _frozen_param325 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param499
    _frozen_param499 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param500
    _frozen_param500 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param332
    _frozen_param332 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param501
    _frozen_param501 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param502
    _frozen_param502 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param503
    _frozen_param503 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param342
    _frozen_param342 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param504
    _frozen_param504 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param346
    _frozen_param346 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param505
    _frozen_param505 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param506
    _frozen_param506 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param353
    _frozen_param353 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param507
    _frozen_param507 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param356
    _frozen_param356 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param508
    _frozen_param508 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param360
    _frozen_param360 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param509
    _frozen_param509 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param510
    _frozen_param510 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param367
    _frozen_param367 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param511
    _frozen_param511 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param512
    _frozen_param512 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param513
    _frozen_param513 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param377
    _frozen_param377 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param514
    _frozen_param514 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param515
    _frozen_param515 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param384
    _frozen_param384 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param516
    _frozen_param516 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param388
    _frozen_param388 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param517
    _frozen_param517 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param391
    _frozen_param391 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param518
    _frozen_param518 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param395
    _frozen_param395 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param519
    _frozen_param519 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param398
    _frozen_param398 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param520
    _frozen_param520 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param402
    _frozen_param402 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param521
    _frozen_param521 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param405
    _frozen_param405 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param522
    _frozen_param522 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param409
    _frozen_param409 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param523
    _frozen_param523 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param412
    _frozen_param412 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param524
    _frozen_param524 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param416
    _frozen_param416 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param525
    _frozen_param525 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param419
    _frozen_param419 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param526
    _frozen_param526 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param423
    _frozen_param423 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param527
    _frozen_param527 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param426
    _frozen_param426 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param528
    _frozen_param528 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param430
    _frozen_param430 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param529
    _frozen_param529 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param433
    _frozen_param433 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param530
    _frozen_param530 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param437
    _frozen_param437 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param531
    _frozen_param531 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param440
    _frozen_param440 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param532
    _frozen_param532 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param444
    _frozen_param444 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param533
    _frozen_param533 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param447
    _frozen_param447 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param534
    _frozen_param534 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param451
    _frozen_param451 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param535
    _frozen_param535 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param454
    _frozen_param454 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param536
    _frozen_param536 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param458
    _frozen_param458 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param537
    _frozen_param537 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param461
    _frozen_param461 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param538
    _frozen_param538 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param465
    _frozen_param465 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param539
    _frozen_param539 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param468
    _frozen_param468 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param540
    _frozen_param540 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param472
    _frozen_param472 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param541
    _frozen_param541 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param475
    _frozen_param475 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param542
    _frozen_param542 = rand_strided((576, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param479
    _frozen_param479 = rand_strided((576, 576), (1, 576), device='cuda:0', dtype=torch.float32)
    global _frozen_param543
    _frozen_param543 = rand_strided((576, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param482
    _frozen_param482 = rand_strided((1536, 576), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param483
    _frozen_param483 = rand_strided((576, 49152), (1, 576), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg273_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

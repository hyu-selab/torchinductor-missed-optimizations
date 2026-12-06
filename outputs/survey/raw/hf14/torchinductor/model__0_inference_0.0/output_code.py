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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (128100, 384) (384, 1) 796d710b3fb0
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710fd910
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710fd8b0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d84ea3dd0
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3ef0
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3e90
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d710b3c50
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3650
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b2c90
_frozen_param21 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b37d0
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3590
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3470
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b3410
_frozen_param33 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d710b31d0
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f4d70
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f4dd0
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d84ffb590
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d74e05130
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f50d0
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d710b2e10
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f4ef0
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f52b0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5310
_frozen_param53 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5130
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f51f0
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f56d0
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f4fb0
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f5430
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f58b0
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5970
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5730
_frozen_param77 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f57f0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5d30
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f54f0
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f5a90
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5f10
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5f70
_frozen_param85 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5d90
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5e50
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6330
_frozen_param95 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f5b50
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f6090
_frozen_param99 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6510
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6570
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6390
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6450
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f68d0
_frozen_param111 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6150
_frozen_param113 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f6690
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6ab0
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6b10
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6930
_frozen_param125 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f69f0
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6e10
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6750
_frozen_param129 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f6c30
_frozen_param131 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6ff0
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7050
_frozen_param133 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6e70
_frozen_param141 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f6f30
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7410
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d84ffb110
_frozen_param145 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f7170
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f75f0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7650
_frozen_param149 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7470
_frozen_param157 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7530
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7a10
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7230
_frozen_param161 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f7770
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d84e43d10
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7bf0
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7a70
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7b30
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7fb0
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7830
_frozen_param177 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d719f7e90
_frozen_param179 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c1d0
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c230
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c050
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c110
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c5f0
_frozen_param191 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d719f7dd0
_frozen_param193 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 796d71a7c4d0
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c7d0
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c830
_frozen_param197 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 796d71a7c650
_frozen_param332 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af763a720
_frozen_param333 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af763a9f0
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763b020
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763af00
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af763ade0
_frozen_param209 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af763ad50
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af763acc0
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af763ae70
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af763af90
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763a8d0
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763a7b0
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af763a690
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af763a600
_frozen_param221 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af763a570
_frozen_param336 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af763b1d0
_frozen_param337 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af763b530
_frozen_param227 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af76399a0
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af7639b50
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af763b650
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af763b6e0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af763b770
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af763b5c0
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64fb6e0
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763bb60
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763bc80
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af763bda0
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af763be30
_frozen_param243 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af763bec0
_frozen_param340 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64fb530
_frozen_param341 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64fb0b0
_frozen_param249 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f8320
_frozen_param251 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f8440
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64f8560
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64f85f0
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64f8680
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64faf90
_frozen_param343 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64fade0
_frozen_param260 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f8a70
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f8b90
_frozen_param263 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64f8cb0
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64f8d40
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64f8dd0
_frozen_param344 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64fa960
_frozen_param345 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64fa840
_frozen_param271 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f91c0
_frozen_param273 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f92e0
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64f9400
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64f9490
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64f9520
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64fa690
_frozen_param347 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64fa210
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f9910
_frozen_param284 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64f9a30
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64f9b50
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64f9be0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64f9c70
_frozen_param348 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64fa0f0
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64f9f40
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fa060
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fa180
_frozen_param296 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64fa2a0
_frozen_param297 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64fa330
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64fa3c0
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64f9ac0
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64f99a0
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fa7b0
_frozen_param306 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fa8d0
_frozen_param307 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64fa9f0
_frozen_param308 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64faa80
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64fab10
_frozen_param352 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64f97f0
_frozen_param353 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64f9370
_frozen_param315 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64faf00
_frozen_param317 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fb020
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64fb140
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64fb1d0
_frozen_param320 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64fb260
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 796af64f9250
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 796af64f90a0
_frozen_param326 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af763b140
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (12, 64, 512) (32768, 1, 64) 796af64fb650
_frozen_param329 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 796af64fb770
_frozen_param330 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 796af64fb800
_frozen_param331 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 796af64fb890


# kernel path: /workspace/work/survey/cache/la/claepw5l6kc3y6caroqgkkjalhnddrqq65w62b6rhkxo6pcypifo.py
# Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.native_layer_norm, aten.mul]
# Source node to ATen node mapping:
#   embeddings => add, mul, mul_1, rsqrt, sub, var_mean
#   embeddings_1 => add_1
#   inputs_embeds => embedding
# Graph fragment:
#   %arg198_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg198_1]
#   %_frozen_param0 : Tensor "f32[128100, 384][384, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %_frozen_param2 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %embedding : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg198_1, 0), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%embedding, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %add : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-07), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg1_1), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg2_1), kwargs = {})
#   return %getitem_1,%buf1,%add_1
triton_per_fused_embedding_mul_native_layer_norm_0 = async_compile.triton('triton_per_fused_embedding_mul_native_layer_norm_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_embedding_mul_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 199680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_embedding_mul_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 384
    R0_BLOCK: tl.constexpr = 512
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
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 128100)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 128100")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 384*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 384.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-07, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(out_ptr2 + (r0_1 + 384*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uw/cuwrtkrrgm6f6pjexxj3hokezgiryks73icaz36yugjbhn2nqdi5.py
# Topologically Sorted Source Nodes: [linear, x, permute, contiguous], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   contiguous => clone
#   linear => view_1
#   permute => permute_1
#   x => view_2
# Graph fragment:
#   %_frozen_param332 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=_frozen_param332]
#   %mm_default_47 : Tensor "f32[64, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_47]
#   %add_tensor_47 : Tensor "f32[64, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_47), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_47, [384, 384, 384], 1), kwargs = {})
#   %view_1 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_86, [2, 32, 384]), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 6, 64][36864, 1152, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [2, 32, 6, -1]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 6, 32, 64][36864, 64, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_2, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "f32[2, 6, 32, 64][12288, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 296448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 2048) % 6)
    x1 = ((xindex // 64) % 32)
    x3 = xindex // 12288
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (384 + x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (384 + x0 + 64*x2 + 1152*x1 + 36864*x3), None)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rm/crmanjf77fyer3ncewxetvpsejowyuuvf35fp6hlwkfurkfxwjtn.py
# Topologically Sorted Source Nodes: [linear_2, x_2, permute_2, contiguous_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   contiguous_2 => clone_2
#   linear_2 => view_9
#   permute_2 => permute_5
#   x_2 => view_10
# Graph fragment:
#   %_frozen_param332 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=_frozen_param332]
#   %mm_default_47 : Tensor "f32[64, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_47]
#   %add_tensor_47 : Tensor "f32[64, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_47), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_47, [384, 384, 384], 1), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_85, [2, 32, 384]), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 6, 64][36864, 1152, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_9, [2, 32, 6, -1]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 6, 32, 64][36864, 64, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 6, 32, 64][12288, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_5,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 296448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 2048) % 6)
    x1 = ((xindex // 64) % 32)
    x3 = xindex // 12288
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 64*x2 + 1152*x1 + 36864*x3), None)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iu/ciu7gtjrfaenl76ywzmmqq6nuyj3okmkq4zasujb2unmugnreyjd.py
# Topologically Sorted Source Nodes: [linear_1, x_1, permute_1, contiguous_1, key_layer, transpose, scale, truediv_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.sqrt, aten.div]
# Source node to ATen node mapping:
#   contiguous_1 => clone_1
#   key_layer => view_7
#   linear_1 => view_5
#   permute_1 => permute_3
#   scale => full_default_3
#   transpose => permute_6
#   truediv_2 => div_2
#   x_1 => view_6
# Graph fragment:
#   %_frozen_param332 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=_frozen_param332]
#   %mm_default_47 : Tensor "f32[64, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_47]
#   %clone_1 : Tensor "f32[2, 6, 32, 64][12288, 2048, 64, 1]cuda:0" = PlaceHolder[target=clone_1]
#   %add_tensor_47 : Tensor "f32[64, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_47), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_47, [384, 384, 384], 1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_87, [2, 32, 384]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 6, 64][36864, 1152, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, 6, -1]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 6, 32, 64][36864, 64, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "f32[2, 6, 32, 64][12288, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view_7 : Tensor "f32[12, 32, 64][2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [-1, 32, 64]), kwargs = {})
#   %permute_6 : Tensor "f32[12, 64, 32][2048, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_7, [0, 2, 1]), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cpu"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([], 13.856406211853027), kwargs = {dtype: torch.float32, layout: torch.strided, device: cpu, pin_memory: False})
#   %div_2 : Tensor "f32[12, 64, 32][2048, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%permute_6, %full_default_3), kwargs = {})
#   return %clone_1,%div_2
triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 592896}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 2048) % 6)
    x1 = ((xindex // 64) % 32)
    x3 = xindex // 12288
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (768 + x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (768 + x0 + 64*x2 + 1152*x1 + 36864*x3), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.07216878494400528, tl.float32)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x4), tmp2, None)
    tl.store(out_ptr1 + (x4), tmp4, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zz/czz4rttmrabyjuar7lsxpya65blv3xujeav7rxzezw6d4koqd5xd.py
# Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, c2p_att_1, score, neg, add_3, p2c_pos, squeeze_2, expand_1, gather_1, p2c_att_1, truediv_4, score_1, attention_scores_1, attention_scores_2, attention_probs], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.gather, aten.neg, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_pos => where
#   add_1 => add_5
#   add_3 => add_7
#   and_ => bitwise_and
#   attention_probs => div_5, exp_default_11, sub_tensor_11
#   attention_scores_1 => add_9
#   attention_scores_2 => view_20
#   attention_scores_3 => full_default_7, where_2
#   bucket_pos => where_1
#   c2p_att_1 => gather
#   c2p_pos => clamp_max, clamp_min
#   ceil => ceil
#   expand => expand
#   expand_1 => expand_1
#   gather_1 => gather_1
#   getitem_1 => unsqueeze_4
#   getitem_2 => unsqueeze_5
#   gt => gt
#   invert => full_default_6
#   le => le
#   log => log
#   log_1 => full_default_2
#   log_pos => add_2
#   lt => lt
#   mul_2 => mul_4
#   mul_3 => mul_5
#   neg => neg
#   p2c_att_1 => permute_13
#   p2c_pos => clamp_max_1, clamp_min_1
#   q_ids => iota
#   rel_pos_ids => sub_1
#   rel_pos_ids_1 => convert_element_type_3
#   rel_pos_ids_3 => unsqueeze_6
#   relative_pos => unsqueeze_7
#   scale => full_default_3
#   score => div_3
#   score_1 => add_8
#   sign => sign
#   squeeze_1 => squeeze_1
#   squeeze_2 => squeeze_2
#   truediv => div
#   truediv_1 => div_1
#   truediv_4 => div_4
#   type_as => full_default_1
#   type_as_1 => convert_element_type_2
# Graph fragment:
#   %bmm_1 : Tensor "f32[12, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %bmm_2 : Tensor "f32[12, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %bmm : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0" = PlaceHolder[target=bmm]
#   %add_8 : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0" = PlaceHolder[target=add_8]
#   %getitem_110 : Tensor "f32[2, 6, 32, 1][192, 32, 1, 384]cuda:0" = PlaceHolder[target=getitem_110]
#   %getitem_111 : Tensor "f32[2, 6, 32, 1][192, 32, 1, 384]cuda:0" = PlaceHolder[target=getitem_111]
#   %full_default_6 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.full.default](args = ([2, 1, 32, 32], False), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_7 : Tensor "f32[][]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_3 : Tensor "f32[][]cpu"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([], 13.856406211853027), kwargs = {dtype: torch.float32, layout: torch.strided, device: cpu, pin_memory: False})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_4 : Tensor "i64[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %sub_1 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_4, %unsqueeze_5), kwargs = {})
#   %lt : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sub_1, 128), kwargs = {})
#   %gt : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sub_1, -128), kwargs = {})
#   %bitwise_and : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt, %gt), kwargs = {})
#   %full_default_1 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 127), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %abs_1 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_1,), kwargs = {})
#   %where : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %full_default_1, %abs_1), kwargs = {})
#   %le : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%where, 128), kwargs = {})
#   %convert_element_type_2 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_1, torch.float32), kwargs = {})
#   %div : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where, 128), kwargs = {})
#   %log : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%div,), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cpu"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.3843393325805664), kwargs = {dtype: torch.float32, layout: torch.strided, device: cpu, pin_memory: False})
#   %div_1 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%log, %full_default_2), kwargs = {})
#   %mul_4 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, 127), kwargs = {})
#   %ceil : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ceil.default](args = (%mul_4,), kwargs = {})
#   %add_2 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%ceil, 128), kwargs = {})
#   %sign : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sub_1,), kwargs = {})
#   %mul_5 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_2, %sign), kwargs = {})
#   %where_1 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le, %convert_element_type_2, %mul_5), kwargs = {})
#   %convert_element_type_3 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%where_1, torch.int64), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%convert_element_type_3, 0), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 1), kwargs = {})
#   %add_5 : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_7, 256), kwargs = {})
#   %clamp_min : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_5, 0), kwargs = {})
#   %clamp_max : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 511), kwargs = {})
#   %squeeze_1 : Tensor "i64[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%clamp_max, 0), kwargs = {})
#   %expand : Tensor "i64[12, 32, 32][0, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.expand.default](args = (%squeeze_1, [12, 32, 32]), kwargs = {})
#   %gather : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%bmm_1, -1, %expand), kwargs = {})
#   %div_3 : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%gather, %full_default_3), kwargs = {})
#   %neg : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_7,), kwargs = {})
#   %add_7 : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%neg, 256), kwargs = {})
#   %clamp_min_1 : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_7, 0), kwargs = {})
#   %clamp_max_1 : Tensor "i64[1, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 511), kwargs = {})
#   %squeeze_2 : Tensor "i64[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%clamp_max_1, 0), kwargs = {})
#   %expand_1 : Tensor "i64[12, 32, 32][0, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.expand.default](args = (%squeeze_2, [12, 32, 32]), kwargs = {})
#   %gather_1 : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%bmm_2, -1, %expand_1), kwargs = {})
#   %permute_13 : Tensor "f32[12, 32, 32][1024, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%gather_1, [0, 2, 1]), kwargs = {})
#   %div_4 : Tensor "f32[12, 32, 32][1024, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%permute_13, %full_default_3), kwargs = {})
#   %add_8 : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_3, %div_4), kwargs = {})
#   %add_9 : Tensor "f32[12, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%bmm, %add_8), kwargs = {})
#   %view_20 : Tensor "f32[2, 6, 32, 32][6144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_9, [-1, 6, 32, 32]), kwargs = {})
#   %where_2 : Tensor "f32[2, 6, 32, 32][6144, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%full_default_6, %full_default_7, %view_20), kwargs = {})
#   %prepare_softmax_online_default_11 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%where_2, -1), kwargs = {})
#   %sub_tensor_11 : Tensor "f32[2, 6, 32, 32][6144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_2, %getitem_110), kwargs = {})
#   %exp_default_11 : Tensor "f32[2, 6, 32, 32][6144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_11,), kwargs = {})
#   %div_5 : Tensor "f32[2, 6, 32, 32][6144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_11, %getitem_111), kwargs = {})
#   return %add_8,%getitem_110,%getitem_111,%div_5
triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4 = async_compile.triton('triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 147456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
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
    r0_2 = r0_index
    x0 = (xindex % 32)
    x3 = xindex
    x1 = xindex // 32
    tmp73 = tl.load(in_out_ptr0 + (r0_2 + 32*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp0 = (x0 + ((-1)*r0_2)).to(tl.int32)
    tmp1 = tl.full([1, 1], 128, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.full([1, 1], -128, tl.int64)
    tmp4 = tmp0 > tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = tl.full([1, 1], 127, tl.int64)
    tmp7 = (tl_math.abs(r0_2 + ((-1)*x0))).to(tl.int32)
    tmp8 = tl.where(tmp5, tmp6, tmp7)
    tmp9 = tmp8 <= tmp1
    tmp10 = tmp8.to(tl.float32)
    tmp11 = tl.full([1, 1], 0.0078125, tl.float32)
    tmp12 = tmp10 * tmp11
    tmp13 = tl_math.log(tmp12)
    tmp14 = tl.full([1, 1], 0.7223662410399666, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1, 1], 127.0, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = libdevice.ceil(tmp17)
    tmp19 = tl.full([1, 1], 128.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tl.full([1, 1], 0, tl.int32)
    tmp22 = tmp21 < tmp0
    tmp23 = tmp22.to(tl.int8)
    tmp24 = tmp0 < tmp21
    tmp25 = tmp24.to(tl.int8)
    tmp26 = tmp23 - tmp25
    tmp27 = tmp26.to(tmp0.dtype)
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp20 * tmp28
    tmp30 = (x0 + ((-1)*r0_2)).to(tl.float32)
    tmp31 = tl.where(tmp9, tmp30, tmp29)
    tmp32 = tmp31.to(tl.int64)
    tmp33 = tl.full([1, 1], 256, tl.int64)
    tmp34 = tmp32 + tmp33
    tmp35 = tl.full([1, 1], 0, tl.int64)
    tmp36 = tl.maximum(tmp34, tmp35, tl.PropagateNan.ALL)
    tmp37 = tl.full([1, 1], 511, tl.int64)
    tmp38 = tl.minimum(tmp36, tmp37, tl.PropagateNan.ALL)
    tmp39 = tl.load(in_ptr0 + (tmp38 + 512*x3), xmask, eviction_policy='evict_last')
    tmp40 = tl.full([1, 1], 0.07216878494400528, tl.float32)
    tmp41 = tmp39 * tmp40
    tmp42 = (r0_2 + ((-1)*x0)).to(tl.int32)
    tmp43 = tmp42 < tmp1
    tmp44 = tmp42 > tmp3
    tmp45 = tmp43 & tmp44
    tmp46 = tl.where(tmp45, tmp6, tmp7)
    tmp47 = tmp46 <= tmp1
    tmp48 = tmp46.to(tl.float32)
    tmp49 = tmp48 * tmp11
    tmp50 = tl_math.log(tmp49)
    tmp51 = tmp50 * tmp14
    tmp52 = tmp51 * tmp16
    tmp53 = libdevice.ceil(tmp52)
    tmp54 = tmp53 + tmp19
    tmp55 = tmp21 < tmp42
    tmp56 = tmp55.to(tl.int8)
    tmp57 = tmp42 < tmp21
    tmp58 = tmp57.to(tl.int8)
    tmp59 = tmp56 - tmp58
    tmp60 = tmp59.to(tmp42.dtype)
    tmp61 = tmp60.to(tl.float32)
    tmp62 = tmp54 * tmp61
    tmp63 = (r0_2 + ((-1)*x0)).to(tl.float32)
    tmp64 = tl.where(tmp47, tmp63, tmp62)
    tmp65 = tmp64.to(tl.int64)
    tmp66 = -tmp65
    tmp67 = tmp66 + tmp33
    tmp68 = tl.maximum(tmp67, tmp35, tl.PropagateNan.ALL)
    tmp69 = tl.minimum(tmp68, tmp37, tl.PropagateNan.ALL)
    tmp70 = tl.load(in_ptr1 + (tmp69 + 512*r0_2 + 16384*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp71 = tmp70 * tmp40
    tmp72 = tmp41 + tmp71
    tmp74 = tmp73 + tmp72
    tmp75 = tl.full([1, 1], False, tl.int1)
    tmp76 = tl.full([1, 1], -3.4028234663852886e+38, tl.float32)
    tmp77 = tl.where(tmp75, tmp76, tmp74)
    tmp78 = tl.broadcast_to(tmp77, [XBLOCK, R0_BLOCK])
    tmp80 = tl.broadcast_to(tmp78, [XBLOCK, R0_BLOCK])
    tmp82 = tl.where(xmask, tmp80, float("-inf"))
    tmp83 = triton_helpers.fmax2(tmp82, 1)[:, None].to(tl.float32)
    tmp84 = tmp78 - tmp83
    tmp85 = libdevice.exp(tmp84)
    tmp86 = tl.broadcast_to(tmp85, [XBLOCK, R0_BLOCK])
    tmp88 = tl.where(xmask, tmp86, 0)
    tmp89 = tl.sum(tmp88, 1)[:, None].to(tl.float32)
    tmp90 = tmp77 - tmp83
    tmp91 = libdevice.exp(tmp90)
    tmp92 = (tmp91 / tmp89)
    tl.store(in_out_ptr0 + (r0_2 + 32*x3), tmp92, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fx/cfxtzsjn5dssotlpq7mzan2souji2gss55qfgwqbwv7tevbissbe.py
# Topologically Sorted Source Nodes: [view_12, permute_5, context_layer_1], Original ATen: [aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   context_layer_1 => clone_5
#   permute_5 => permute_14
#   view_12 => view_22
# Graph fragment:
#   %bmm_3 : Tensor "f32[12, 32, 64][2048, 64, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %view_22 : Tensor "f32[2, 6, 32, 64][12288, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [-1, 6, 32, 64]), kwargs = {})
#   %permute_14 : Tensor "f32[2, 32, 6, 64][12288, 64, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_22, [0, 2, 1, 3]), kwargs = {})
#   %clone_5 : Tensor "f32[2, 32, 6, 64][12288, 384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_14,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_5
triton_poi_fused_clone_permute_view_5 = async_compile.triton('triton_poi_fused_clone_permute_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_permute_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 294912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_permute_view_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 6)
    x2 = ((xindex // 384) % 32)
    x3 = xindex // 12288
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2 + 2048*x1 + 12288*x3), None)
    tl.store(out_ptr0 + (x4), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ur/curof6umoooec3tx4arzj4eu4zsayjmtonywsuslhfnywcbak5k3.py
# Topologically Sorted Source Nodes: [hidden_states, add_5, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_5 => add_10
#   hidden_states => add_tensor_46, view_25
#   hidden_states_2 => add_11, add_12, mul_11, mul_12, rsqrt_2, sub_4, var_mean_2
# Graph fragment:
#   %_frozen_param13 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %mm_default_46 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_46]
#   %add_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_5 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf22 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf22]
#   %_frozen_param14 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %_frozen_param15 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %add_tensor_46 : Tensor "f32[64, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, %mm_default_46), kwargs = {})
#   %view_25 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_46, [2, 32, 384]), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_25, %add_1), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_5), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-07), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %arg14_1), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %arg15_1), kwargs = {})
#   return %getitem_5,%buf22,%add_12
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 397824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 384
    R0_BLOCK: tl.constexpr = 512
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 384.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-07, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 384*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ds/cdskj6p3qgwaya7lmaxfpcmwcsxxnpmh2ic4yge3m2xcgppqiwyv.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_3 => add_tensor_45, view_27
#   hidden_states_4 => add_13, erf, mul_13, mul_14, mul_15
# Graph fragment:
#   %_frozen_param17 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=_frozen_param17]
#   %mm_default_45 : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=mm_default_45]
#   %add_tensor_45 : Tensor "f32[64, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg17_1, %mm_default_45), kwargs = {})
#   %view_27 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_45, [2, 32, 1536]), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_27, 0.5), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_27, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_14,), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_15 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %add_13), kwargs = {})
#   return %mul_15
triton_poi_fused__unsafe_view_addmm_gelu_7 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1185792}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 1536)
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
        arg198_1, = args
        args.clear()
        assert_size_stride(arg198_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg198_1 = copy_if_misaligned(arg198_1)
            buf3 = empty_strided_cuda((2, 32, 384), (12288, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.native_layer_norm, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_embedding_mul_native_layer_norm_0.run(arg198_1, _frozen_param0, _frozen_param1, _frozen_param2, buf3, 64, 384, stream=raw_stream0)
            del arg198_1
            buf4 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf3, (64, 384), (384, 1), 0), _frozen_param333, out=buf4)
            buf5 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, x, permute, contiguous], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param332, buf4, buf5, 24576, stream=raw_stream0)
            buf17 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_2, x_2, permute_2, contiguous_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param332, buf4, buf17, 24576, stream=raw_stream0)
            buf6 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf7 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [linear_1, x_1, permute_1, contiguous_1, key_layer, transpose, scale, truediv_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.sqrt, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param332, buf4, buf6, buf7, 24576, stream=raw_stream0)
            del buf4
            buf8 = empty_strided_cuda((12, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, x, permute, contiguous, query_layer, linear_1, x_1, permute_1, contiguous_1, key_layer, transpose, scale, truediv_2, attention_scores], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.sqrt, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf5, (12, 32, 64), (2048, 64, 1), 0), buf7, out=buf8)
            del buf7
            buf9 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, x, permute, contiguous, query_layer, c2p_att], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf5, (12, 32, 64), (2048, 64, 1), 0), _frozen_param205, out=buf9)
            del buf5
            buf11 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_1, x_1, permute_1, contiguous_1, key_layer, p2c_att], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf6, (12, 32, 64), (2048, 64, 1), 0), _frozen_param207, out=buf11)
            del buf6
            buf16 = reinterpret_tensor(buf8, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, c2p_att_1, score, neg, add_3, p2c_pos, squeeze_2, expand_1, gather_1, p2c_att_1, truediv_4, score_1, attention_scores_1, attention_scores_2, attention_probs], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.gather, aten.neg, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf16, buf9, buf11, 384, 32, stream=raw_stream0)
            del buf11
            buf18 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_1, attention_scores_2, attention_probs, view_11, linear_2, x_2, permute_2, contiguous_2, value_layer, context_layer], Original ATen: [aten.addmm, aten.split_with_sizes, aten.bitwise_not, aten.masked_fill, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf17, (12, 32, 64), (2048, 64, 1), 0), out=buf18)
            buf19 = reinterpret_tensor(buf17, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [view_12, permute_5, context_layer_1], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf18, buf19, 24576, stream=raw_stream0)
            buf20 = reinterpret_tensor(buf18, (64, 384), (384, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [view_12, permute_5, context_layer_1, context_layer_2, hidden_states], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (64, 384), (384, 1), 0), _frozen_param208, out=buf20)
            buf24 = reinterpret_tensor(buf20, (2, 32, 384), (12288, 384, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, add_5, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf24, _frozen_param13, buf3, _frozen_param14, _frozen_param15, 64, 384, stream=raw_stream0)
            buf25 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf24, (64, 384), (384, 1), 0), _frozen_param209, out=buf25)
            buf26 = reinterpret_tensor(buf25, (2, 32, 1536), (49152, 1536, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf26, _frozen_param17, 98304, stream=raw_stream0)
            buf27 = reinterpret_tensor(buf3, (64, 384), (384, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf26, (64, 1536), (1536, 1), 0), _frozen_param210, out=buf27)
            del buf26
            buf31 = reinterpret_tensor(buf27, (2, 32, 384), (12288, 384, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, add_6, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf31, _frozen_param19, buf24, _frozen_param20, _frozen_param21, 64, 384, stream=raw_stream0)
            buf32 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf31, (64, 384), (384, 1), 0), _frozen_param335, out=buf32)
            buf33 = reinterpret_tensor(buf24, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [linear_8, x_5, permute_6, contiguous_6], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param334, buf32, buf33, 24576, stream=raw_stream0)
            buf43 = reinterpret_tensor(buf19, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [linear_10, x_7, permute_8, contiguous_8], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param334, buf32, buf43, 24576, stream=raw_stream0)
            buf34 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf35 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_9, x_6, permute_7, contiguous_7, key_layer_1, transpose_4, truediv_5], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param334, buf32, buf34, buf35, 24576, stream=raw_stream0)
            del buf32
            buf36 = reinterpret_tensor(buf16, (12, 32, 32), (1024, 32, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_8, x_5, permute_6, contiguous_6, query_layer_1, linear_9, x_6, permute_7, contiguous_7, key_layer_1, transpose_4, truediv_5, attention_scores_4], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf33, (12, 32, 64), (2048, 64, 1), 0), buf35, out=buf36)
            del buf35
            buf37 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [linear_8, x_5, permute_6, contiguous_6, query_layer_1, c2p_att_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf33, (12, 32, 64), (2048, 64, 1), 0), _frozen_param216, out=buf37)
            del buf33
            buf38 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_9, x_6, permute_7, contiguous_7, key_layer_1, p2c_att_2], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf34, (12, 32, 64), (2048, 64, 1), 0), _frozen_param218, out=buf38)
            del buf34
            buf42 = reinterpret_tensor(buf36, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_3, score_2, gather_3, p2c_att_3, truediv_7, score_3, attention_scores_5, attention_scores_6, attention_scores_7, attention_probs_2], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf42, buf37, buf38, 384, 32, stream=raw_stream0)
            del buf37
            buf44 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_5, attention_scores_6, attention_scores_7, attention_probs_2, view_25, linear_10, x_7, permute_8, contiguous_8, value_layer_1, context_layer_3], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf42, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf43, (12, 32, 64), (2048, 64, 1), 0), out=buf44)
            buf45 = reinterpret_tensor(buf43, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [view_26, permute_11, context_layer_4], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf44, buf45, 24576, stream=raw_stream0)
            buf46 = reinterpret_tensor(buf44, (64, 384), (384, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [view_26, permute_11, context_layer_4, context_layer_5, hidden_states_8], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf45, (64, 384), (384, 1), 0), _frozen_param219, out=buf46)
            buf50 = reinterpret_tensor(buf46, (2, 32, 384), (12288, 384, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_11, hidden_states_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf50, _frozen_param29, buf31, _frozen_param30, _frozen_param31, 64, 384, stream=raw_stream0)
            buf51 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf50, (64, 384), (384, 1), 0), _frozen_param220, out=buf51)
            buf52 = reinterpret_tensor(buf51, (2, 32, 1536), (49152, 1536, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf52, _frozen_param33, 98304, stream=raw_stream0)
            buf53 = reinterpret_tensor(buf31, (64, 384), (384, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf52, (64, 1536), (1536, 1), 0), _frozen_param221, out=buf53)
            del buf52
            buf57 = reinterpret_tensor(buf53, (2, 32, 384), (12288, 384, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, add_12, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf57, _frozen_param35, buf50, _frozen_param36, _frozen_param37, 64, 384, stream=raw_stream0)
            buf58 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_16], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf57, (64, 384), (384, 1), 0), _frozen_param337, out=buf58)
            buf59 = reinterpret_tensor(buf50, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [linear_16, x_10, permute_12, contiguous_12], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param336, buf58, buf59, 24576, stream=raw_stream0)
            buf69 = reinterpret_tensor(buf45, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [linear_18, x_12, permute_14, contiguous_14], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param336, buf58, buf69, 24576, stream=raw_stream0)
            buf60 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf61 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_17, x_11, permute_13, contiguous_13, key_layer_2, transpose_8, truediv_8], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param336, buf58, buf60, buf61, 24576, stream=raw_stream0)
            del buf58
            buf62 = reinterpret_tensor(buf42, (12, 32, 32), (1024, 32, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_16, x_10, permute_12, contiguous_12, query_layer_2, linear_17, x_11, permute_13, contiguous_13, key_layer_2, transpose_8, truediv_8, attention_scores_8], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf59, (12, 32, 64), (2048, 64, 1), 0), buf61, out=buf62)
            del buf61
            buf63 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [linear_16, x_10, permute_12, contiguous_12, query_layer_2, c2p_att_4], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf59, (12, 32, 64), (2048, 64, 1), 0), _frozen_param227, out=buf63)
            del buf59
            buf64 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_17, x_11, permute_13, contiguous_13, key_layer_2, p2c_att_4], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf60, (12, 32, 64), (2048, 64, 1), 0), _frozen_param229, out=buf64)
            del buf60
            buf68 = reinterpret_tensor(buf62, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_5, score_4, gather_5, p2c_att_5, truediv_10, score_5, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_4], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf68, buf63, buf64, 384, 32, stream=raw_stream0)
            del buf63
            buf70 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_4, view_39, linear_18, x_12, permute_14, contiguous_14, value_layer_2, context_layer_6], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf68, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf69, (12, 32, 64), (2048, 64, 1), 0), out=buf70)
            buf71 = reinterpret_tensor(buf69, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [view_40, permute_17, context_layer_7], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf70, buf71, 24576, stream=raw_stream0)
            buf72 = reinterpret_tensor(buf70, (64, 384), (384, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [view_40, permute_17, context_layer_7, context_layer_8, hidden_states_16], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf71, (64, 384), (384, 1), 0), _frozen_param230, out=buf72)
            buf76 = reinterpret_tensor(buf72, (2, 32, 384), (12288, 384, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_17, hidden_states_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf76, _frozen_param45, buf57, _frozen_param46, _frozen_param47, 64, 384, stream=raw_stream0)
            buf77 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_19], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf76, (64, 384), (384, 1), 0), _frozen_param231, out=buf77)
            buf78 = reinterpret_tensor(buf77, (2, 32, 1536), (49152, 1536, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf78, _frozen_param49, 98304, stream=raw_stream0)
            buf79 = reinterpret_tensor(buf57, (64, 384), (384, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf78, (64, 1536), (1536, 1), 0), _frozen_param232, out=buf79)
            del buf78
            buf83 = reinterpret_tensor(buf79, (2, 32, 384), (12288, 384, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, add_18, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf83, _frozen_param51, buf76, _frozen_param52, _frozen_param53, 64, 384, stream=raw_stream0)
            buf84 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf83, (64, 384), (384, 1), 0), _frozen_param339, out=buf84)
            buf85 = reinterpret_tensor(buf76, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [linear_24, x_15, permute_18, contiguous_18], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param338, buf84, buf85, 24576, stream=raw_stream0)
            buf95 = reinterpret_tensor(buf71, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf71  # reuse
            # Topologically Sorted Source Nodes: [linear_26, x_17, permute_20, contiguous_20], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param338, buf84, buf95, 24576, stream=raw_stream0)
            buf86 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf87 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_25, x_16, permute_19, contiguous_19, key_layer_3, transpose_12, truediv_11], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param338, buf84, buf86, buf87, 24576, stream=raw_stream0)
            del buf84
            buf88 = reinterpret_tensor(buf68, (12, 32, 32), (1024, 32, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_24, x_15, permute_18, contiguous_18, query_layer_3, linear_25, x_16, permute_19, contiguous_19, key_layer_3, transpose_12, truediv_11, attention_scores_12], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf85, (12, 32, 64), (2048, 64, 1), 0), buf87, out=buf88)
            del buf87
            buf89 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [linear_24, x_15, permute_18, contiguous_18, query_layer_3, c2p_att_6], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf85, (12, 32, 64), (2048, 64, 1), 0), _frozen_param238, out=buf89)
            del buf85
            buf90 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_25, x_16, permute_19, contiguous_19, key_layer_3, p2c_att_6], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf86, (12, 32, 64), (2048, 64, 1), 0), _frozen_param240, out=buf90)
            del buf86
            buf94 = reinterpret_tensor(buf88, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_7, score_6, gather_7, p2c_att_7, truediv_13, score_7, attention_scores_13, attention_scores_14, attention_scores_15, attention_probs_6], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf94, buf89, buf90, 384, 32, stream=raw_stream0)
            del buf89
            buf96 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_13, attention_scores_14, attention_scores_15, attention_probs_6, view_53, linear_26, x_17, permute_20, contiguous_20, value_layer_3, context_layer_9], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf94, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf95, (12, 32, 64), (2048, 64, 1), 0), out=buf96)
            buf97 = reinterpret_tensor(buf95, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [view_54, permute_23, context_layer_10], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf96, buf97, 24576, stream=raw_stream0)
            buf98 = reinterpret_tensor(buf96, (64, 384), (384, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [view_54, permute_23, context_layer_10, context_layer_11, hidden_states_24], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf97, (64, 384), (384, 1), 0), _frozen_param241, out=buf98)
            buf102 = reinterpret_tensor(buf98, (2, 32, 384), (12288, 384, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_23, hidden_states_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf102, _frozen_param61, buf83, _frozen_param62, _frozen_param63, 64, 384, stream=raw_stream0)
            buf103 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_27], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf102, (64, 384), (384, 1), 0), _frozen_param242, out=buf103)
            buf104 = reinterpret_tensor(buf103, (2, 32, 1536), (49152, 1536, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf104, _frozen_param65, 98304, stream=raw_stream0)
            buf105 = reinterpret_tensor(buf83, (64, 384), (384, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf104, (64, 1536), (1536, 1), 0), _frozen_param243, out=buf105)
            del buf104
            buf109 = reinterpret_tensor(buf105, (2, 32, 384), (12288, 384, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, add_24, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf109, _frozen_param67, buf102, _frozen_param68, _frozen_param69, 64, 384, stream=raw_stream0)
            buf110 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf109, (64, 384), (384, 1), 0), _frozen_param341, out=buf110)
            buf111 = reinterpret_tensor(buf102, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [linear_32, x_20, permute_24, contiguous_24], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param340, buf110, buf111, 24576, stream=raw_stream0)
            buf121 = reinterpret_tensor(buf97, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [linear_34, x_22, permute_26, contiguous_26], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param340, buf110, buf121, 24576, stream=raw_stream0)
            buf112 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf113 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_33, x_21, permute_25, contiguous_25, key_layer_4, transpose_16, truediv_14], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param340, buf110, buf112, buf113, 24576, stream=raw_stream0)
            del buf110
            buf114 = reinterpret_tensor(buf94, (12, 32, 32), (1024, 32, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_32, x_20, permute_24, contiguous_24, query_layer_4, linear_33, x_21, permute_25, contiguous_25, key_layer_4, transpose_16, truediv_14, attention_scores_16], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf111, (12, 32, 64), (2048, 64, 1), 0), buf113, out=buf114)
            del buf113
            buf115 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [linear_32, x_20, permute_24, contiguous_24, query_layer_4, c2p_att_8], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf111, (12, 32, 64), (2048, 64, 1), 0), _frozen_param249, out=buf115)
            del buf111
            buf116 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_33, x_21, permute_25, contiguous_25, key_layer_4, p2c_att_8], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf112, (12, 32, 64), (2048, 64, 1), 0), _frozen_param251, out=buf116)
            del buf112
            buf120 = reinterpret_tensor(buf114, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_9, score_8, gather_9, p2c_att_9, truediv_16, score_9, attention_scores_17, attention_scores_18, attention_scores_19, attention_probs_8], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf120, buf115, buf116, 384, 32, stream=raw_stream0)
            del buf115
            buf122 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_17, attention_scores_18, attention_scores_19, attention_probs_8, view_67, linear_34, x_22, permute_26, contiguous_26, value_layer_4, context_layer_12], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf120, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf121, (12, 32, 64), (2048, 64, 1), 0), out=buf122)
            buf123 = reinterpret_tensor(buf121, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [view_68, permute_29, context_layer_13], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf122, buf123, 24576, stream=raw_stream0)
            buf124 = reinterpret_tensor(buf122, (64, 384), (384, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [view_68, permute_29, context_layer_13, context_layer_14, hidden_states_32], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf123, (64, 384), (384, 1), 0), _frozen_param252, out=buf124)
            buf128 = reinterpret_tensor(buf124, (2, 32, 384), (12288, 384, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_29, hidden_states_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf128, _frozen_param77, buf109, _frozen_param78, _frozen_param79, 64, 384, stream=raw_stream0)
            buf129 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_35], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf128, (64, 384), (384, 1), 0), _frozen_param253, out=buf129)
            buf130 = reinterpret_tensor(buf129, (2, 32, 1536), (49152, 1536, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf130, _frozen_param81, 98304, stream=raw_stream0)
            buf131 = reinterpret_tensor(buf109, (64, 384), (384, 1), 0); del buf109  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf130, (64, 1536), (1536, 1), 0), _frozen_param254, out=buf131)
            del buf130
            buf135 = reinterpret_tensor(buf131, (2, 32, 384), (12288, 384, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, add_30, hidden_states_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf135, _frozen_param83, buf128, _frozen_param84, _frozen_param85, 64, 384, stream=raw_stream0)
            buf136 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf135, (64, 384), (384, 1), 0), _frozen_param343, out=buf136)
            buf137 = reinterpret_tensor(buf128, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [linear_40, x_25, permute_30, contiguous_30], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param342, buf136, buf137, 24576, stream=raw_stream0)
            buf147 = reinterpret_tensor(buf123, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [linear_42, x_27, permute_32, contiguous_32], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param342, buf136, buf147, 24576, stream=raw_stream0)
            buf138 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf139 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_41, x_26, permute_31, contiguous_31, key_layer_5, transpose_20, truediv_17], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param342, buf136, buf138, buf139, 24576, stream=raw_stream0)
            del buf136
            buf140 = reinterpret_tensor(buf120, (12, 32, 32), (1024, 32, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_40, x_25, permute_30, contiguous_30, query_layer_5, linear_41, x_26, permute_31, contiguous_31, key_layer_5, transpose_20, truediv_17, attention_scores_20], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf137, (12, 32, 64), (2048, 64, 1), 0), buf139, out=buf140)
            del buf139
            buf141 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [linear_40, x_25, permute_30, contiguous_30, query_layer_5, c2p_att_10], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf137, (12, 32, 64), (2048, 64, 1), 0), _frozen_param260, out=buf141)
            del buf137
            buf142 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_41, x_26, permute_31, contiguous_31, key_layer_5, p2c_att_10], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf138, (12, 32, 64), (2048, 64, 1), 0), _frozen_param262, out=buf142)
            del buf138
            buf146 = reinterpret_tensor(buf140, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_11, score_10, gather_11, p2c_att_11, truediv_19, score_11, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_10], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf146, buf141, buf142, 384, 32, stream=raw_stream0)
            del buf141
            buf148 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_10, view_81, linear_42, x_27, permute_32, contiguous_32, value_layer_5, context_layer_15], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf146, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf147, (12, 32, 64), (2048, 64, 1), 0), out=buf148)
            buf149 = reinterpret_tensor(buf147, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [view_82, permute_35, context_layer_16], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf148, buf149, 24576, stream=raw_stream0)
            buf150 = reinterpret_tensor(buf148, (64, 384), (384, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [view_82, permute_35, context_layer_16, context_layer_17, hidden_states_40], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (64, 384), (384, 1), 0), _frozen_param263, out=buf150)
            buf154 = reinterpret_tensor(buf150, (2, 32, 384), (12288, 384, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_35, hidden_states_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf154, _frozen_param93, buf135, _frozen_param94, _frozen_param95, 64, 384, stream=raw_stream0)
            buf155 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_43], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf154, (64, 384), (384, 1), 0), _frozen_param264, out=buf155)
            buf156 = reinterpret_tensor(buf155, (2, 32, 1536), (49152, 1536, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf156, _frozen_param97, 98304, stream=raw_stream0)
            buf157 = reinterpret_tensor(buf135, (64, 384), (384, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf156, (64, 1536), (1536, 1), 0), _frozen_param265, out=buf157)
            del buf156
            buf161 = reinterpret_tensor(buf157, (2, 32, 384), (12288, 384, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, add_36, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf161, _frozen_param99, buf154, _frozen_param100, _frozen_param101, 64, 384, stream=raw_stream0)
            buf162 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_48], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf161, (64, 384), (384, 1), 0), _frozen_param345, out=buf162)
            buf163 = reinterpret_tensor(buf154, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [linear_48, x_30, permute_36, contiguous_36], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param344, buf162, buf163, 24576, stream=raw_stream0)
            buf173 = reinterpret_tensor(buf149, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [linear_50, x_32, permute_38, contiguous_38], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param344, buf162, buf173, 24576, stream=raw_stream0)
            buf164 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf165 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_49, x_31, permute_37, contiguous_37, key_layer_6, transpose_24, truediv_20], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param344, buf162, buf164, buf165, 24576, stream=raw_stream0)
            del buf162
            buf166 = reinterpret_tensor(buf146, (12, 32, 32), (1024, 32, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_48, x_30, permute_36, contiguous_36, query_layer_6, linear_49, x_31, permute_37, contiguous_37, key_layer_6, transpose_24, truediv_20, attention_scores_24], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf163, (12, 32, 64), (2048, 64, 1), 0), buf165, out=buf166)
            del buf165
            buf167 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [linear_48, x_30, permute_36, contiguous_36, query_layer_6, c2p_att_12], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf163, (12, 32, 64), (2048, 64, 1), 0), _frozen_param271, out=buf167)
            del buf163
            buf168 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_49, x_31, permute_37, contiguous_37, key_layer_6, p2c_att_12], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf164, (12, 32, 64), (2048, 64, 1), 0), _frozen_param273, out=buf168)
            del buf164
            buf172 = reinterpret_tensor(buf166, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_13, score_12, gather_13, p2c_att_13, truediv_22, score_13, attention_scores_25, attention_scores_26, attention_scores_27, attention_probs_12], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf172, buf167, buf168, 384, 32, stream=raw_stream0)
            del buf167
            buf174 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_25, attention_scores_26, attention_scores_27, attention_probs_12, view_95, linear_50, x_32, permute_38, contiguous_38, value_layer_6, context_layer_18], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf172, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf173, (12, 32, 64), (2048, 64, 1), 0), out=buf174)
            buf175 = reinterpret_tensor(buf173, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [view_96, permute_41, context_layer_19], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf174, buf175, 24576, stream=raw_stream0)
            buf176 = reinterpret_tensor(buf174, (64, 384), (384, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [view_96, permute_41, context_layer_19, context_layer_20, hidden_states_48], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf175, (64, 384), (384, 1), 0), _frozen_param274, out=buf176)
            buf180 = reinterpret_tensor(buf176, (2, 32, 384), (12288, 384, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_41, hidden_states_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf180, _frozen_param109, buf161, _frozen_param110, _frozen_param111, 64, 384, stream=raw_stream0)
            buf181 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_51], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf180, (64, 384), (384, 1), 0), _frozen_param275, out=buf181)
            buf182 = reinterpret_tensor(buf181, (2, 32, 1536), (49152, 1536, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf182, _frozen_param113, 98304, stream=raw_stream0)
            buf183 = reinterpret_tensor(buf161, (64, 384), (384, 1), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf182, (64, 1536), (1536, 1), 0), _frozen_param276, out=buf183)
            del buf182
            buf187 = reinterpret_tensor(buf183, (2, 32, 384), (12288, 384, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, add_42, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf187, _frozen_param115, buf180, _frozen_param116, _frozen_param117, 64, 384, stream=raw_stream0)
            buf188 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_56], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf187, (64, 384), (384, 1), 0), _frozen_param347, out=buf188)
            buf189 = reinterpret_tensor(buf180, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf180  # reuse
            # Topologically Sorted Source Nodes: [linear_56, x_35, permute_42, contiguous_42], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param346, buf188, buf189, 24576, stream=raw_stream0)
            buf199 = reinterpret_tensor(buf175, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [linear_58, x_37, permute_44, contiguous_44], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param346, buf188, buf199, 24576, stream=raw_stream0)
            buf190 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf191 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_57, x_36, permute_43, contiguous_43, key_layer_7, transpose_28, truediv_23], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param346, buf188, buf190, buf191, 24576, stream=raw_stream0)
            del buf188
            buf192 = reinterpret_tensor(buf172, (12, 32, 32), (1024, 32, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_56, x_35, permute_42, contiguous_42, query_layer_7, linear_57, x_36, permute_43, contiguous_43, key_layer_7, transpose_28, truediv_23, attention_scores_28], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf189, (12, 32, 64), (2048, 64, 1), 0), buf191, out=buf192)
            del buf191
            buf193 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [linear_56, x_35, permute_42, contiguous_42, query_layer_7, c2p_att_14], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf189, (12, 32, 64), (2048, 64, 1), 0), _frozen_param282, out=buf193)
            del buf189
            buf194 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_57, x_36, permute_43, contiguous_43, key_layer_7, p2c_att_14], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf190, (12, 32, 64), (2048, 64, 1), 0), _frozen_param284, out=buf194)
            del buf190
            buf198 = reinterpret_tensor(buf192, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_15, score_14, gather_15, p2c_att_15, truediv_25, score_15, attention_scores_29, attention_scores_30, attention_scores_31, attention_probs_14], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf198, buf193, buf194, 384, 32, stream=raw_stream0)
            del buf193
            buf200 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_29, attention_scores_30, attention_scores_31, attention_probs_14, view_109, linear_58, x_37, permute_44, contiguous_44, value_layer_7, context_layer_21], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf198, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf199, (12, 32, 64), (2048, 64, 1), 0), out=buf200)
            buf201 = reinterpret_tensor(buf199, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [view_110, permute_47, context_layer_22], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf200, buf201, 24576, stream=raw_stream0)
            buf202 = reinterpret_tensor(buf200, (64, 384), (384, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [view_110, permute_47, context_layer_22, context_layer_23, hidden_states_56], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf201, (64, 384), (384, 1), 0), _frozen_param285, out=buf202)
            buf206 = reinterpret_tensor(buf202, (2, 32, 384), (12288, 384, 1), 0); del buf202  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_47, hidden_states_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf206, _frozen_param125, buf187, _frozen_param126, _frozen_param127, 64, 384, stream=raw_stream0)
            buf207 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_59], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf206, (64, 384), (384, 1), 0), _frozen_param286, out=buf207)
            buf208 = reinterpret_tensor(buf207, (2, 32, 1536), (49152, 1536, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf208, _frozen_param129, 98304, stream=raw_stream0)
            buf209 = reinterpret_tensor(buf187, (64, 384), (384, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf208, (64, 1536), (1536, 1), 0), _frozen_param287, out=buf209)
            del buf208
            buf213 = reinterpret_tensor(buf209, (2, 32, 384), (12288, 384, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, add_48, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf213, _frozen_param131, buf206, _frozen_param132, _frozen_param133, 64, 384, stream=raw_stream0)
            buf214 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf213, (64, 384), (384, 1), 0), _frozen_param349, out=buf214)
            buf215 = reinterpret_tensor(buf206, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [linear_64, x_40, permute_48, contiguous_48], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param348, buf214, buf215, 24576, stream=raw_stream0)
            buf225 = reinterpret_tensor(buf201, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [linear_66, x_42, permute_50, contiguous_50], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param348, buf214, buf225, 24576, stream=raw_stream0)
            buf216 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf217 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_65, x_41, permute_49, contiguous_49, key_layer_8, transpose_32, truediv_26], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param348, buf214, buf216, buf217, 24576, stream=raw_stream0)
            del buf214
            buf218 = reinterpret_tensor(buf198, (12, 32, 32), (1024, 32, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_64, x_40, permute_48, contiguous_48, query_layer_8, linear_65, x_41, permute_49, contiguous_49, key_layer_8, transpose_32, truediv_26, attention_scores_32], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf215, (12, 32, 64), (2048, 64, 1), 0), buf217, out=buf218)
            del buf217
            buf219 = buf194; del buf194  # reuse
            # Topologically Sorted Source Nodes: [linear_64, x_40, permute_48, contiguous_48, query_layer_8, c2p_att_16], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf215, (12, 32, 64), (2048, 64, 1), 0), _frozen_param293, out=buf219)
            del buf215
            buf220 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_65, x_41, permute_49, contiguous_49, key_layer_8, p2c_att_16], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf216, (12, 32, 64), (2048, 64, 1), 0), _frozen_param295, out=buf220)
            del buf216
            buf224 = reinterpret_tensor(buf218, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_17, score_16, gather_17, p2c_att_17, truediv_28, score_17, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_16], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf224, buf219, buf220, 384, 32, stream=raw_stream0)
            del buf219
            buf226 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_16, view_123, linear_66, x_42, permute_50, contiguous_50, value_layer_8, context_layer_24], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf224, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf225, (12, 32, 64), (2048, 64, 1), 0), out=buf226)
            buf227 = reinterpret_tensor(buf225, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [view_124, permute_53, context_layer_25], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf226, buf227, 24576, stream=raw_stream0)
            buf228 = reinterpret_tensor(buf226, (64, 384), (384, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [view_124, permute_53, context_layer_25, context_layer_26, hidden_states_64], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf227, (64, 384), (384, 1), 0), _frozen_param296, out=buf228)
            buf232 = reinterpret_tensor(buf228, (2, 32, 384), (12288, 384, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_53, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf232, _frozen_param141, buf213, _frozen_param142, _frozen_param143, 64, 384, stream=raw_stream0)
            buf233 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_67], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf232, (64, 384), (384, 1), 0), _frozen_param297, out=buf233)
            buf234 = reinterpret_tensor(buf233, (2, 32, 1536), (49152, 1536, 1), 0); del buf233  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf234, _frozen_param145, 98304, stream=raw_stream0)
            buf235 = reinterpret_tensor(buf213, (64, 384), (384, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf234, (64, 1536), (1536, 1), 0), _frozen_param298, out=buf235)
            del buf234
            buf239 = reinterpret_tensor(buf235, (2, 32, 384), (12288, 384, 1), 0); del buf235  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, add_54, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf239, _frozen_param147, buf232, _frozen_param148, _frozen_param149, 64, 384, stream=raw_stream0)
            buf240 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_72], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf239, (64, 384), (384, 1), 0), _frozen_param351, out=buf240)
            buf241 = reinterpret_tensor(buf232, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [linear_72, x_45, permute_54, contiguous_54], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param350, buf240, buf241, 24576, stream=raw_stream0)
            buf251 = reinterpret_tensor(buf227, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [linear_74, x_47, permute_56, contiguous_56], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param350, buf240, buf251, 24576, stream=raw_stream0)
            buf242 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf243 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_73, x_46, permute_55, contiguous_55, key_layer_9, transpose_36, truediv_29], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param350, buf240, buf242, buf243, 24576, stream=raw_stream0)
            del buf240
            buf244 = reinterpret_tensor(buf224, (12, 32, 32), (1024, 32, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_72, x_45, permute_54, contiguous_54, query_layer_9, linear_73, x_46, permute_55, contiguous_55, key_layer_9, transpose_36, truediv_29, attention_scores_36], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf241, (12, 32, 64), (2048, 64, 1), 0), buf243, out=buf244)
            del buf243
            buf245 = buf220; del buf220  # reuse
            # Topologically Sorted Source Nodes: [linear_72, x_45, permute_54, contiguous_54, query_layer_9, c2p_att_18], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf241, (12, 32, 64), (2048, 64, 1), 0), _frozen_param304, out=buf245)
            del buf241
            buf246 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_73, x_46, permute_55, contiguous_55, key_layer_9, p2c_att_18], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf242, (12, 32, 64), (2048, 64, 1), 0), _frozen_param306, out=buf246)
            del buf242
            buf250 = reinterpret_tensor(buf244, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_19, score_18, gather_19, p2c_att_19, truediv_31, score_19, attention_scores_37, attention_scores_38, attention_scores_39, attention_probs_18], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf250, buf245, buf246, 384, 32, stream=raw_stream0)
            del buf245
            buf252 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_37, attention_scores_38, attention_scores_39, attention_probs_18, view_137, linear_74, x_47, permute_56, contiguous_56, value_layer_9, context_layer_27], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf250, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf251, (12, 32, 64), (2048, 64, 1), 0), out=buf252)
            buf253 = reinterpret_tensor(buf251, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [view_138, permute_59, context_layer_28], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf252, buf253, 24576, stream=raw_stream0)
            buf254 = reinterpret_tensor(buf252, (64, 384), (384, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [view_138, permute_59, context_layer_28, context_layer_29, hidden_states_72], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf253, (64, 384), (384, 1), 0), _frozen_param307, out=buf254)
            buf258 = reinterpret_tensor(buf254, (2, 32, 384), (12288, 384, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_59, hidden_states_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf258, _frozen_param157, buf239, _frozen_param158, _frozen_param159, 64, 384, stream=raw_stream0)
            buf259 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_75], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf258, (64, 384), (384, 1), 0), _frozen_param308, out=buf259)
            buf260 = reinterpret_tensor(buf259, (2, 32, 1536), (49152, 1536, 1), 0); del buf259  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf260, _frozen_param161, 98304, stream=raw_stream0)
            buf261 = reinterpret_tensor(buf239, (64, 384), (384, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf260, (64, 1536), (1536, 1), 0), _frozen_param309, out=buf261)
            del buf260
            buf265 = reinterpret_tensor(buf261, (2, 32, 384), (12288, 384, 1), 0); del buf261  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, add_60, hidden_states_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf265, _frozen_param163, buf258, _frozen_param164, _frozen_param165, 64, 384, stream=raw_stream0)
            buf266 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf265, (64, 384), (384, 1), 0), _frozen_param353, out=buf266)
            buf267 = reinterpret_tensor(buf258, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [linear_80, x_50, permute_60, contiguous_60], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param352, buf266, buf267, 24576, stream=raw_stream0)
            buf277 = reinterpret_tensor(buf253, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf253  # reuse
            # Topologically Sorted Source Nodes: [linear_82, x_52, permute_62, contiguous_62], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param352, buf266, buf277, 24576, stream=raw_stream0)
            buf268 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf269 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_81, x_51, permute_61, contiguous_61, key_layer_10, transpose_40, truediv_32], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param352, buf266, buf268, buf269, 24576, stream=raw_stream0)
            del buf266
            buf270 = reinterpret_tensor(buf250, (12, 32, 32), (1024, 32, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_80, x_50, permute_60, contiguous_60, query_layer_10, linear_81, x_51, permute_61, contiguous_61, key_layer_10, transpose_40, truediv_32, attention_scores_40], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf267, (12, 32, 64), (2048, 64, 1), 0), buf269, out=buf270)
            del buf269
            buf271 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [linear_80, x_50, permute_60, contiguous_60, query_layer_10, c2p_att_20], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf267, (12, 32, 64), (2048, 64, 1), 0), _frozen_param315, out=buf271)
            del buf267
            buf272 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_81, x_51, permute_61, contiguous_61, key_layer_10, p2c_att_20], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf268, (12, 32, 64), (2048, 64, 1), 0), _frozen_param317, out=buf272)
            del buf268
            buf276 = reinterpret_tensor(buf270, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_21, score_20, gather_21, p2c_att_21, truediv_34, score_21, attention_scores_41, attention_scores_42, attention_scores_43, attention_probs_20], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf276, buf271, buf272, 384, 32, stream=raw_stream0)
            del buf271
            buf278 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_41, attention_scores_42, attention_scores_43, attention_probs_20, view_151, linear_82, x_52, permute_62, contiguous_62, value_layer_10, context_layer_30], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf276, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf277, (12, 32, 64), (2048, 64, 1), 0), out=buf278)
            buf279 = reinterpret_tensor(buf277, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf277  # reuse
            # Topologically Sorted Source Nodes: [view_152, permute_65, context_layer_31], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf278, buf279, 24576, stream=raw_stream0)
            buf280 = reinterpret_tensor(buf278, (64, 384), (384, 1), 0); del buf278  # reuse
            # Topologically Sorted Source Nodes: [view_152, permute_65, context_layer_31, context_layer_32, hidden_states_80], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf279, (64, 384), (384, 1), 0), _frozen_param318, out=buf280)
            buf284 = reinterpret_tensor(buf280, (2, 32, 384), (12288, 384, 1), 0); del buf280  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_65, hidden_states_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf284, _frozen_param173, buf265, _frozen_param174, _frozen_param175, 64, 384, stream=raw_stream0)
            buf285 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_83], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf284, (64, 384), (384, 1), 0), _frozen_param319, out=buf285)
            buf286 = reinterpret_tensor(buf285, (2, 32, 1536), (49152, 1536, 1), 0); del buf285  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf286, _frozen_param177, 98304, stream=raw_stream0)
            buf287 = reinterpret_tensor(buf265, (64, 384), (384, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf286, (64, 1536), (1536, 1), 0), _frozen_param320, out=buf287)
            del buf286
            buf291 = reinterpret_tensor(buf287, (2, 32, 384), (12288, 384, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, add_66, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf291, _frozen_param179, buf284, _frozen_param180, _frozen_param181, 64, 384, stream=raw_stream0)
            buf292 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf291, (64, 384), (384, 1), 0), _frozen_param355, out=buf292)
            buf293 = reinterpret_tensor(buf284, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf284  # reuse
            # Topologically Sorted Source Nodes: [linear_88, x_55, permute_66, contiguous_66], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_1.run(_frozen_param354, buf292, buf293, 24576, stream=raw_stream0)
            buf303 = reinterpret_tensor(buf279, (2, 6, 32, 64), (12288, 2048, 64, 1), 0); del buf279  # reuse
            # Topologically Sorted Source Nodes: [linear_90, x_57, permute_68, contiguous_68], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_split_with_sizes_view_2.run(_frozen_param354, buf292, buf303, 24576, stream=raw_stream0)
            buf294 = empty_strided_cuda((2, 6, 32, 64), (12288, 2048, 64, 1), torch.float32)
            buf295 = empty_strided_cuda((12, 64, 32), (2048, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [scale, linear_89, x_56, permute_67, contiguous_67, key_layer_11, transpose_44, truediv_35], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_div_permute_split_with_sizes_sqrt_transpose_view_3.run(_frozen_param354, buf292, buf294, buf295, 24576, stream=raw_stream0)
            del buf292
            buf296 = reinterpret_tensor(buf276, (12, 32, 32), (1024, 32, 1), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [scale, linear_88, x_55, permute_66, contiguous_66, query_layer_11, linear_89, x_56, permute_67, contiguous_67, key_layer_11, transpose_44, truediv_35, attention_scores_44], Original ATen: [aten.sqrt, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.transpose, aten.div, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf293, (12, 32, 64), (2048, 64, 1), 0), buf295, out=buf296)
            del buf295
            buf297 = buf272; del buf272  # reuse
            # Topologically Sorted Source Nodes: [linear_88, x_55, permute_66, contiguous_66, query_layer_11, c2p_att_22], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf293, (12, 32, 64), (2048, 64, 1), 0), _frozen_param326, out=buf297)
            del buf293
            buf298 = empty_strided_cuda((12, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_89, x_56, permute_67, contiguous_67, key_layer_11, p2c_att_22], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf294, (12, 32, 64), (2048, 64, 1), 0), _frozen_param328, out=buf298)
            del buf294
            buf302 = reinterpret_tensor(buf296, (2, 6, 32, 32), (6144, 1024, 32, 1), 0); del buf296  # reuse
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, scale, q_ids, getitem_1, getitem_2, rel_pos_ids, lt, gt, and_, type_as, abs_1, abs_pos, le, type_as_1, truediv, log, log_1, truediv_1, mul_2, ceil, log_pos, sign, mul_3, bucket_pos, rel_pos_ids_1, rel_pos_ids_3, relative_pos, add_1, c2p_pos, squeeze_1, expand, neg, add_3, p2c_pos, squeeze_2, expand_1, c2p_att_23, score_22, gather_23, p2c_att_23, truediv_37, score_23, attention_scores_45, attention_scores_46, attention_scores_47, attention_probs_22], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.sqrt, aten.arange, aten.unsqueeze, aten.sub, aten.lt, aten.gt, aten.bitwise_and, aten._to_copy, aten.abs, aten.where, aten.le, aten.div, aten.log, aten.mul, aten.ceil, aten.add, aten.sign, aten.clamp, aten.squeeze, aten.expand, aten.neg, aten.gather, aten.transpose, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_abs_add_arange_bitwise_and_bitwise_not_ceil_clamp_div_expand_gather_gt_le_log_lt_masked_fill_mul_neg_prepare_softmax_online_sign_sqrt_squeeze_sub_transpose_unsqueeze_view_where_4.run(buf302, buf297, buf298, 384, 32, stream=raw_stream0)
            del buf297
            del buf298
            buf304 = empty_strided_cuda((12, 32, 64), (2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [invert, attention_scores_3, attention_scores_45, attention_scores_46, attention_scores_47, attention_probs_22, view_165, linear_90, x_57, permute_68, contiguous_68, value_layer_11, context_layer_33], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.addmm, aten.split_with_sizes, aten.add, aten.view, aten._softmax, aten._unsafe_view, aten.permute, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf302, (12, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf303, (12, 32, 64), (2048, 64, 1), 0), out=buf304)
            del buf302
            buf305 = reinterpret_tensor(buf303, (2, 32, 6, 64), (12288, 384, 64, 1), 0); del buf303  # reuse
            # Topologically Sorted Source Nodes: [view_166, permute_71, context_layer_34], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_5.run(buf304, buf305, 24576, stream=raw_stream0)
            buf306 = reinterpret_tensor(buf304, (64, 384), (384, 1), 0); del buf304  # reuse
            # Topologically Sorted Source Nodes: [view_166, permute_71, context_layer_34, context_layer_35, hidden_states_88], Original ATen: [aten.view, aten.permute, aten.clone, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf305, (64, 384), (384, 1), 0), _frozen_param329, out=buf306)
            del buf305
            buf310 = reinterpret_tensor(buf306, (2, 32, 384), (12288, 384, 1), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_71, hidden_states_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf310, _frozen_param189, buf291, _frozen_param190, _frozen_param191, 64, 384, stream=raw_stream0)
            buf311 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_91], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf310, (64, 384), (384, 1), 0), _frozen_param330, out=buf311)
            buf312 = reinterpret_tensor(buf311, (2, 32, 1536), (49152, 1536, 1), 0); del buf311  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_7.run(buf312, _frozen_param193, 98304, stream=raw_stream0)
            buf313 = reinterpret_tensor(buf291, (64, 384), (384, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf312, (64, 1536), (1536, 1), 0), _frozen_param331, out=buf313)
            del buf312
            buf317 = reinterpret_tensor(buf313, (2, 32, 384), (12288, 384, 1), 0); del buf313  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, add_72, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf317, _frozen_param195, buf310, _frozen_param196, _frozen_param197, 64, 384, stream=raw_stream0)
            del buf310
        return (buf317, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((128100, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param17
    _frozen_param17 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param21
    _frozen_param21 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param33
    _frozen_param33 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param53
    _frozen_param53 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param65
    _frozen_param65 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param77
    _frozen_param77 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param83
    _frozen_param83 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param85
    _frozen_param85 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param95
    _frozen_param95 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param99
    _frozen_param99 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param111
    _frozen_param111 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param113
    _frozen_param113 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param115
    _frozen_param115 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param117
    _frozen_param117 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param125
    _frozen_param125 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param129
    _frozen_param129 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param131
    _frozen_param131 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param133
    _frozen_param133 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param141
    _frozen_param141 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param143
    _frozen_param143 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param145
    _frozen_param145 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param147
    _frozen_param147 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param149
    _frozen_param149 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param157
    _frozen_param157 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param161
    _frozen_param161 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param165
    _frozen_param165 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param173
    _frozen_param173 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param175
    _frozen_param175 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param177
    _frozen_param177 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param179
    _frozen_param179 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param181
    _frozen_param181 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param189
    _frozen_param189 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param191
    _frozen_param191 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param193
    _frozen_param193 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param197
    _frozen_param197 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param332
    _frozen_param332 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param333
    _frozen_param333 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param205
    _frozen_param205 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param207
    _frozen_param207 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param209
    _frozen_param209 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param210
    _frozen_param210 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param334
    _frozen_param334 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param216
    _frozen_param216 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param219
    _frozen_param219 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param221
    _frozen_param221 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param336
    _frozen_param336 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param337
    _frozen_param337 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param227
    _frozen_param227 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param229
    _frozen_param229 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param241
    _frozen_param241 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param243
    _frozen_param243 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param340
    _frozen_param340 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param341
    _frozen_param341 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param249
    _frozen_param249 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param251
    _frozen_param251 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param342
    _frozen_param342 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param343
    _frozen_param343 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param260
    _frozen_param260 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param263
    _frozen_param263 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param265
    _frozen_param265 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param344
    _frozen_param344 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param345
    _frozen_param345 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param271
    _frozen_param271 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param273
    _frozen_param273 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param275
    _frozen_param275 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param346
    _frozen_param346 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param347
    _frozen_param347 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param284
    _frozen_param284 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param285
    _frozen_param285 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param287
    _frozen_param287 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param348
    _frozen_param348 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param296
    _frozen_param296 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param297
    _frozen_param297 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param350
    _frozen_param350 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param351
    _frozen_param351 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param306
    _frozen_param306 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param307
    _frozen_param307 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param308
    _frozen_param308 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param309
    _frozen_param309 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param352
    _frozen_param352 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param353
    _frozen_param353 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param315
    _frozen_param315 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param317
    _frozen_param317 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param319
    _frozen_param319 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param320
    _frozen_param320 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param355
    _frozen_param355 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param326
    _frozen_param326 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((12, 64, 512), (32768, 1, 64), device='cuda:0', dtype=torch.float32)
    global _frozen_param329
    _frozen_param329 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param330
    _frozen_param330 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param331
    _frozen_param331 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg198_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

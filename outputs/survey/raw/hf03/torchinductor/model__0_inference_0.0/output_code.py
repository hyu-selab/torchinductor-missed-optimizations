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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (30522, 128) (128, 1) 70635548ce90
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355335130
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7063553351f0
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355336030
_frozen_param11 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 70635548d670
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 70635548daf0
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 70635548d910
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 70635548dfd0
_frozen_param21 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548de50
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548dd30
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548ef90
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 70635548d430
_frozen_param27 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548ee70
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706369376750
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548c230
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 70635926d130
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355dedc10
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355dedc70
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355dedf10
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dedf70
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548f350
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 70635548f4d0
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355dedb50
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee150
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee1b0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dedfd0
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355dee2d0
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355dee450
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355dee4b0
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355dee810
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee090
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee870
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dedcd0
_frozen_param71 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355dee390
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355deea50
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355deeab0
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee8d0
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355deebd0
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355deed50
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355deedb0
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355def0b0
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee990
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def110
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355dee510
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355deec90
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def2f0
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def350
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def170
_frozen_param103 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355def470
_frozen_param104 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355def5f0
_frozen_param107 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355def650
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355def8f0
_frozen_param113 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def230
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def950
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355deee10
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355def530
_frozen_param119 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355defad0
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355defb30
_frozen_param121 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def9b0
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355defc50
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355defdd0
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355defe30
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e60170
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 7063692bb710
_frozen_param137 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e601d0
_frozen_param138 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355def6b0
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355defd10
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e603b0
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60410
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60230
_frozen_param149 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e60530
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e606b0
_frozen_param153 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e60710
_frozen_param155 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e60a10
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e602f0
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60a70
_frozen_param161 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355defe90
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e605f0
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60c50
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60cb0
_frozen_param167 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60ad0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e60dd0
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e60f50
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e60fb0
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e612b0
_frozen_param182 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60b90
_frozen_param183 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61310
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e60770
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e60e90
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e614f0
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61550
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61370
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e61670
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e617f0
_frozen_param199 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e61850
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e61b50
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61430
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61bb0
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61010
_frozen_param209 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e61730
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61d90
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61df0
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61c10
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e61f10
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e62090
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e620f0
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e623f0
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e61cd0
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62450
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e618b0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e61fd0
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62630
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62690
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e624b0
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e627b0
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e62930
_frozen_param245 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e62990
_frozen_param247 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e62c90
_frozen_param251 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62570
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62cf0
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62150
_frozen_param255 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e62870
_frozen_param257 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62ed0
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62f30
_frozen_param259 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62d50
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (256, 1, 9) (1, 1, 256) 706355e63050
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (128, 256, 1) (1, 128, 32768) 706355e631d0
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 706355e63230
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (18,) (1,) 706355e63530
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e62e10
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e63590
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e629f0
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 706355e63110
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e63770
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e637d0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 706355e635f0
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (1, 32, 128) (4096, 128, 1) 7060ca26bb50
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (2, 32, 128) (4096, 128, 1) 7060c96c11d0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (128, 256) (256, 1) 7060c96776d0
_frozen_param396 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe13b50
_frozen_param384 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549350
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88de2d0
_frozen_param291 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88ddcd0
_frozen_param397 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe13750
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c88ddad0
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c88dec50
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c88decd0
_frozen_param398 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe13dd0
_frozen_param385 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549b50
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88deed0
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88def50
_frozen_param399 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe13cd0
_frozen_param301 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c88df050
_frozen_param302 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c88defd0
_frozen_param303 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c88df150
_frozen_param400 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe13ed0
_frozen_param386 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549a50
_frozen_param306 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88df2d0
_frozen_param307 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88df350
_frozen_param401 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe13e50
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c88df450
_frozen_param310 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c88df3d0
_frozen_param311 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c88df550
_frozen_param402 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54050
_frozen_param387 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549d50
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88df6d0
_frozen_param315 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88df750
_frozen_param403 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe13f50
_frozen_param317 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c88df850
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c88df7d0
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c88df950
_frozen_param404 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54150
_frozen_param388 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549dd0
_frozen_param322 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88dfad0
_frozen_param323 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88dfb50
_frozen_param405 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe540d0
_frozen_param325 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c88dfc50
_frozen_param326 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c88dfbd0
_frozen_param327 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c88dfd50
_frozen_param406 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54250
_frozen_param389 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549e50
_frozen_param330 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c88dfed0
_frozen_param331 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c88dff50
_frozen_param407 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe541d0
_frozen_param333 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85380d0
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8538050
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85381d0
_frozen_param408 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54350
_frozen_param390 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549ed0
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8538350
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c85383d0
_frozen_param409 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe542d0
_frozen_param341 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85384d0
_frozen_param342 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8538450
_frozen_param343 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85385d0
_frozen_param410 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54450
_frozen_param391 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549f50
_frozen_param346 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8538750
_frozen_param347 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c85387d0
_frozen_param411 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe543d0
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85388d0
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8538850
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85389d0
_frozen_param412 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54550
_frozen_param392 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c8549fd0
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8538b50
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c8538bd0
_frozen_param413 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe544d0
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c8538cd0
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8538c50
_frozen_param359 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c8538dd0
_frozen_param414 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54650
_frozen_param393 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c854a050
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8538f50
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c8538fd0
_frozen_param415 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe545d0
_frozen_param365 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85390d0
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8539050
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85391d0
_frozen_param416 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54750
_frozen_param394 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c854a0d0
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8539350
_frozen_param371 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c85393d0
_frozen_param417 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe546d0
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85394d0
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8539450
_frozen_param375 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85395d0
_frozen_param418 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7060bbe54850
_frozen_param395 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 7060c854a150
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (256, 128) (128, 1) 7060c8539750
_frozen_param379 = None  # device(type='cuda', index=0) torch.float32 (128, 18) (18, 1) 7060c85397d0
_frozen_param419 = None  # device(type='cuda', index=0) torch.float32 (256, 384) (384, 1) 7060bbe547d0
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 7060c85398d0
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 7060c8539850
_frozen_param383 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 7060c85399d0


# kernel path: /workspace/work/survey/cache/q5/cq5oialyf33l44mfvrhwbf4kk7iafm5bzi4uk6dk64csd2hhzdr4.py
# Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   embeddings => add_1
#   embeddings_1 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   inputs_embeds => embedding
# Graph fragment:
#   %arg285_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg285_1]
#   %_frozen_param0 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param285 : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param285]
#   %_frozen_param286 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param286]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param3 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %_frozen_param4 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %embedding : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg285_1, 0), kwargs = {})
#   %add : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 115712}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    x3 = xindex
    r0_2 = r0_index
    x0 = (xindex % 32)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (r0_2 + 128*x0), xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_2 + 128*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr5 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 30522")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 128*tmp0), xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr2 + (r0_2 + 128*x3), tmp32, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pg/cpgworxzkziet5ylnqcfci4oqm6l7ishggofpvd3rknvdlvlhaqp.py
# Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attention_scores => clone_3
#   mixed_query_layer => add_tensor_70, view_7
#   query_layer => permute_6
#   view => view_8
# Graph fragment:
#   %_frozen_param15 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %mm_default_58 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_58]
#   %add_tensor_70 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg15_1, %mm_default_58), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_70, [2, 32, 128]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 2, 64][4096, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 32, -1, 64]), kwargs = {})
#   %permute_6 : Tensor "f32[2, 2, 32, 64][4096, 64, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %clone_3 : Tensor "f32[2, 2, 32, 64][4096, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_3
triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 98816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 2048) % 2)
    x1 = ((xindex // 64) % 32)
    x3 = xindex // 4096
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 64*x2 + 128*x1 + 4096*x3), None)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m6/cm6xwcu6kcqtctl6ya4exypt6fwy7nr5z3vvlavs3ozwl2ykinn5.py
# Topologically Sorted Source Nodes: [mixed_key_layer, view_1, key_layer, transpose_7, attention_scores], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attention_scores => clone_4
#   key_layer => permute_7
#   mixed_key_layer => view_3
#   transpose_7 => permute_15
#   view_1 => view_9
# Graph fragment:
#   %_frozen_param396 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param396]
#   %mm_default_59 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %add_tensor_71 : Tensor "f32[64, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_59), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_71, [128, 128, 128], 1), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_84, [2, 32, 128]), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 2, 64][12288, 384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_3, [2, 32, -1, 64]), kwargs = {})
#   %permute_7 : Tensor "f32[2, 2, 32, 64][12288, 64, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %permute_15 : Tensor "f32[2, 2, 64, 32][12288, 64, 1, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_7, [0, 1, 3, 2]), kwargs = {})
#   %clone_4 : Tensor "f32[2, 2, 64, 32][4096, 2048, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_5,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_4
triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 32}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 32768, 'x': 66048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 32
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = (yindex % 128)
    x2 = xindex
    y1 = yindex // 128
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (128 + y0), ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (128 + y0 + 384*x2 + 12288*y1), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x2 + 32*y3), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gh/cghwlrzwtjcuxm7rk3phgux5cfqnfya5aa5r3xkoxhjncwgddqin.py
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
#   %bmm_1 : Tensor "f32[4, 32, 32][1024, 32, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %getitem_132 : Tensor "f32[2, 2, 32, 1][64, 32, 1, 128]cuda:0" = PlaceHolder[target=getitem_132]
#   %getitem_133 : Tensor "f32[2, 2, 32, 1][64, 32, 1, 128]cuda:0" = PlaceHolder[target=getitem_133]
#   %view_26 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [2, 2, 32, 32]), kwargs = {})
#   %div_1 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_26, 8.0), kwargs = {})
#   %full_default_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %ge : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_1, %ge), kwargs = {})
#   %full_default : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 32], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %index : Tensor "b8[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%full_default, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.where.self](args = (%expand_1, %full_default_2, %full_default_3), kwargs = {})
#   %add_10 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_1, %where), kwargs = {})
#   %prepare_softmax_online_default_23 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_10, -1), kwargs = {})
#   %sub_tensor_23 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_132), kwargs = {})
#   %exp_default_23 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_23,), kwargs = {})
#   %div_2 : Tensor "f32[2, 2, 32, 32][2048, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_23, %getitem_133), kwargs = {})
#   return %getitem_132,%getitem_133,%expand_6
triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3 = async_compile.triton('triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 49152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3(in_out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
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
    r0_3 = r0_index
    x4 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (r0_3 + 32*x4), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp18 = tl.where(xmask, tmp16, float("-inf"))
    tmp19 = triton_helpers.fmax2(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp14 - tmp19
    tmp21 = libdevice.exp(tmp20)
    tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = tmp13 - tmp19
    tmp27 = libdevice.exp(tmp26)
    tmp28 = (tmp27 / tmp25)
    tl.store(in_out_ptr0 + (r0_3 + 32*x4), tmp28, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lk/clkkbdlrgk24uhvfl5obd5hzqj2sl74ly3ct5hlmzeonx5fuurxb.py
# Topologically Sorted Source Nodes: [mixed_value_layer, view_2, value_layer, context_layer], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   context_layer => clone_5
#   mixed_value_layer => view_5
#   value_layer => permute_8
#   view_2 => view_10
# Graph fragment:
#   %_frozen_param396 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param396]
#   %mm_default_59 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %add_tensor_71 : Tensor "f32[64, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_59), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_71, [128, 128, 128], 1), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_85, [2, 32, 128]), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 2, 64][12288, 384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 32, -1, 64]), kwargs = {})
#   %permute_8 : Tensor "f32[2, 2, 32, 64][12288, 64, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1, 3]), kwargs = {})
#   %clone_5 : Tensor "f32[2, 2, 32, 64][4096, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_7,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_5
triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 98816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 2048) % 2)
    x1 = ((xindex // 64) % 32)
    x3 = xindex // 4096
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (256 + x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (256 + x0 + 64*x2 + 384*x1 + 12288*x3), None)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o4/co4eoi5qungmy7igocllbvkcpsmnywnhmkwe5hlijpc4mrdv3s2s.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %addmm : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_1 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 256, 32][8192, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[2, 256, 32][8192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg11_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf15
triton_poi_fused__unsafe_view_convolution_transpose_5 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 32}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 65536, 'x': 131072}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_5(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 32
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = (yindex % 256)
    y1 = yindex // 256
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 256*x2 + 8192*y1), xmask & ymask)
    tl.store(out_ptr0 + (x2 + 32*y3), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nf/cnfczmchbkpjjp3llpokwrgy43pnj5gswknbfiabdzgrsezickjo.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %_frozen_param11 : Tensor "f32[256, 1, 9][1, 1, 256]cuda:0" = PlaceHolder[target=_frozen_param11]
#   %view_1 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 256, 32][8192, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[2, 256, 32][8192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg11_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf16
triton_poi_fused__unsafe_view_convolution_transpose_6 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_6', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 9216, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_6(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/op/cop7pemgm27qss6pyxv2bui7bo5c24poiqi2eeeh2rx7iw3izvfe.py
# Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_1 => convolution_default_11
# Graph fragment:
#   %_frozen_param12 : Tensor "f32[128, 256, 1][1, 128, 32768]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %convolution_default_11 : Tensor "f32[2, 128, 32][4096, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution, %arg12_1, %add_tensor_11, [1], [0], [1], False, [0], 1), kwargs = {})
#   return %buf18
triton_poi_fused_convolution_7 = async_compile.triton('triton_poi_fused_convolution_7', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 131072, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/us/cusovmmbabrbmmrmw7ekxv7k24l2okct7ceeqi7skwksag73wz7v.py
# Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
# Source node to ATen node mapping:
#   conv_attn_layer => mul_2, permute_9
#   conv_kernel_layer => clone
#   mixed_query_layer => add_tensor_70, view_7
#   x_1 => convolution_default_11
# Graph fragment:
#   %buf19 : Tensor "f32[2, 128, 32][4096, 32, 1]cuda:0" = PlaceHolder[target=buf19]
#   %_frozen_param384 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param384]
#   %_frozen_param15 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %mm_default_58 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_58]
#   %add_tensor_70 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg15_1, %mm_default_58), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_70, [2, 32, 128]), kwargs = {})
#   %convolution_default_11 : Tensor "f32[2, 128, 32][4096, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution, %arg12_1, %add_tensor_11, [1], [0], [1], False, [0], 1), kwargs = {})
#   %permute_9 : Tensor "f32[2, 32, 128][4096, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_default_11, [0, 2, 1]), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 128][4096, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_9, %view_7), kwargs = {})
#   %clone : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%mul_2,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 32768, 'x': 99328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = (yindex % 32)
    y1 = yindex // 32
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 32*x2 + 4096*y1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2 + 128*y3), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 * tmp5
    tl.store(in_out_ptr0 + (x2 + 128*y3), tmp6, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c6/cc6j4uxwtt4nlvv5hlqkiqquyxc7pd7q7vbfj3nvdid2gx2zwgxq.py
# Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   conv_kernel_layer => add_7, view_12
#   conv_kernel_layer_1 => view_13
#   conv_kernel_layer_2 => div, exp_default_22, sub_tensor_22
# Graph fragment:
#   %mm : Tensor "f32[64, 18][18, 1]cuda:0" = PlaceHolder[target=mm]
#   %_frozen_param17 : Tensor "f32[18][1]cuda:0" = PlaceHolder[target=_frozen_param17]
#   %getitem_130 : Tensor "f32[128, 1, 1][1, 128, 128]cuda:0" = PlaceHolder[target=getitem_130]
#   %getitem_131 : Tensor "f32[128, 1, 1][1, 128, 128]cuda:0" = PlaceHolder[target=getitem_131]
#   %view_12 : Tensor "f32[2, 32, 18][576, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 18]), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 18][576, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %arg17_1), kwargs = {})
#   %view_13 : Tensor "f32[128, 9, 1][9, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_7, [-1, 9, 1]), kwargs = {})
#   %prepare_softmax_online_default_22 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_13, 1), kwargs = {})
#   %sub_tensor_22 : Tensor "f32[128, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_13, %getitem_130), kwargs = {})
#   %exp_default_22 : Tensor "f32[128, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_22,), kwargs = {})
#   %div : Tensor "f32[128, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_22, %getitem_131), kwargs = {})
#   return %getitem_130,%getitem_131,%expand_3
triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 13896}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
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


# kernel path: /workspace/work/survey/cache/l3/cl3fva4czzrremg4vjhbylkyrzvoxkbb6w4lq45mj5zr54yu47f5.py
# Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5], Original ATen: [aten.addmm, aten.split_with_sizes, aten.add, aten.unsqueeze, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view]
# Source node to ATen node mapping:
#   contiguous => clone_1
#   conv_out_layer => view_15
#   conv_out_layer_2 => unsqueeze_9
#   conv_out_layer_3 => add_8, add_9, constant_pad_nd, index_1, iota_5, iota_6, permute_13, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, view_17
#   conv_out_layer_4 => view_18
#   conv_out_layer_5 => clone_2
#   q_arange => iota_2
#   q_indices => unsqueeze_3
#   transpose_5 => permute_12
#   transpose_6 => permute_14
# Graph fragment:
#   %_frozen_param396 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param396]
#   %mm_default_59 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_59]
#   %add_tensor_71 : Tensor "f32[64, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_default_23, %mm_default_59), kwargs = {})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%add_tensor_71, [128, 128, 128], 1), kwargs = {})
#   %iota_2 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %view_15 : Tensor "f32[2, 32, 128][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_83, [2, 32, 128]), kwargs = {})
#   %permute_12 : Tensor "f32[2, 128, 32][12288, 1, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 2, 1]), kwargs = {})
#   %clone_1 : Tensor "f32[2, 128, 32][4096, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_12,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_9 : Tensor "f32[2, 128, 32, 1][4096, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_1, -1), kwargs = {})
#   %constant_pad_nd : Tensor "f32[2, 128, 40, 1][5120, 40, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%unsqueeze_9, [0, 0, 4, 4], 0.0), kwargs = {})
#   %iota_5 : Tensor "i64[9][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (9,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_11 : Tensor "i64[9, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_5, -1), kwargs = {})
#   %add_8 : Tensor "i64[9, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_3, %unsqueeze_11), kwargs = {})
#   %unsqueeze_14 : Tensor "i64[9, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_8, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "i64[9, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %iota_6 : Tensor "i64[1][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (1,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_12 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_6, 0), kwargs = {})
#   %unsqueeze_13 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_6, -1), kwargs = {})
#   %add_9 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_12, %unsqueeze_13), kwargs = {})
#   %index_1 : Tensor "f32[2, 128, 9, 32, 1, 1][36864, 288, 32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%constant_pad_nd, [None, None, %unsqueeze_15, %add_9]), kwargs = {})
#   %permute_13 : Tensor "f32[2, 128, 9, 1, 32, 1][36864, 288, 32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%index_1, [0, 1, 2, 4, 3, 5]), kwargs = {})
#   %view_17 : Tensor "f32[2, 1152, 32][36864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_13, [2, 1152, 32]), kwargs = {})
#   %permute_14 : Tensor "f32[2, 32, 1152][36864, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_17, [0, 2, 1]), kwargs = {})
#   %view_18 : Tensor "f32[2, 32, 128, 9][36864, 1, 288, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_14, [2, 32, 128, 9]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 32, 128, 9][36864, 1152, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_18,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8192, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 98304, 'x': 590336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 8192
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y1 = ((yindex // 128) % 32)
    y0 = (yindex % 128)
    y4 = yindex // 128
    y5 = yindex
    tmp0 = ((-4) + x3 + y1).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1, 1], 32, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = tl.load(in_ptr0 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp5 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr1 + ((-1536) + y0 + 384*x3 + 384*y4), tmp5 & xmask, other=0.0)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp5, tmp8, tmp9)
    tl.store(out_ptr0 + (x3 + 9*y5), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gn/cgnbimogvcw2qzh24msfel5ssxeyt3n3aroxkqtt64ossz23yzsu.py
# Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
# Source node to ATen node mapping:
#   context_layer => view_29
#   context_layer_1 => clone_6
#   context_layer_2 => cat
#   conv_out => view_30
#   conv_out_layer_7 => view_23
#   permute => permute_16
# Graph fragment:
#   %bmm_2 : Tensor "f32[4, 32, 64][2048, 64, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %bmm : Tensor "f32[128, 64, 1][64, 1, 1]cuda:0" = PlaceHolder[target=bmm]
#   %view_29 : Tensor "f32[2, 2, 32, 64][4096, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [2, 2, 32, 64]), kwargs = {})
#   %permute_16 : Tensor "f32[2, 32, 2, 64][4096, 64, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_29, [0, 2, 1, 3]), kwargs = {})
#   %clone_6 : Tensor "f32[2, 32, 2, 64][4096, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_16,), kwargs = {memory_format: torch.contiguous_format})
#   %view_23 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [-1, 128]), kwargs = {})
#   %view_30 : Tensor "f32[2, 32, 2, 64][4096, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_23, [2, -1, 2, 64]), kwargs = {})
#   %cat : Tensor "f32[2, 32, 4, 64][8192, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%clone_6, %view_30], 2), kwargs = {})
#   return %cat
triton_poi_fused_cat_clone_permute_view_11 = async_compile.triton('triton_poi_fused_cat_clone_permute_view_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_clone_permute_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 196608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_permute_view_11(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 64) % 4)
    x0 = (xindex % 64)
    x2 = ((xindex // 256) % 32)
    x3 = xindex // 8192
    x4 = xindex // 256
    x5 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 64*x2 + 2048*(x1) + 4096*x3), tmp6, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 4, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (x0 + 64*((-2) + x1) + 128*x4), tmp8, other=0.0)
    tmp12 = tl.where(tmp6, tmp7, tmp11)
    tl.store(out_ptr0 + (x5), tmp12, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3h/c3hxecc3qyzgjtr4cpx2uweoxj3lwq22achzvr6lozpc6l7gng2q.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_5 => add_11
#   hidden_states => view_1
#   hidden_states_1 => add_tensor_69, view_33
#   hidden_states_3 => add_12, add_13, mul_3, mul_4, rsqrt_1, sub_3, var_mean_1
# Graph fragment:
#   %_frozen_param21 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param21]
#   %mm_default_57 : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_57]
#   %addmm : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %getitem_3 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf30 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf30]
#   %_frozen_param22 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param22]
#   %_frozen_param23 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param23]
#   %view_1 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 256]), kwargs = {})
#   %add_tensor_69 : Tensor "f32[64, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_57), kwargs = {})
#   %view_33 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_69, [2, 32, 256]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_33, %view_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_11, %getitem_3), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_1), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg22_1), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg23_1), kwargs = {})
#   return %getitem_3,%buf30,%add_13
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 265216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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


# kernel path: /workspace/work/survey/cache/dy/cdypw6e2nwbdkcretzexaf6ifzthgo3arnerwk63p2rslr4mh3fn.py
# Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_4 => add_tensor_68, view_35
#   hidden_states_5 => add_14, erf, mul_5, mul_6, mul_7
# Graph fragment:
#   %_frozen_param25 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=_frozen_param25]
#   %mm_default_56 : Tensor "f32[64, 1024][1024, 1]cuda:0" = PlaceHolder[target=mm_default_56]
#   %add_tensor_68 : Tensor "f32[64, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg25_1, %mm_default_56), kwargs = {})
#   %view_35 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_68, [2, 32, 1024]), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_35, 0.5), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_35, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_6,), kwargs = {})
#   %add_14 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %add_14), kwargs = {})
#   return %mul_7
triton_poi_fused__unsafe_view_addmm_gelu_13 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 790528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_13(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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


# kernel path: /workspace/work/survey/cache/vg/cvgxa6lbmenf5gwgwgz577ryvllvbitmjz4ryjqjiyujyotxj556.py
# Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_8, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   add_6 => add_15
#   hidden_states_6 => add_tensor_67, view_37
#   hidden_states_8 => add_16, add_17, mul_8, mul_9, rsqrt_2, sub_4, var_mean_2
#   transpose_8 => permute_22
#   x_3 => convolution_2
# Graph fragment:
#   %_frozen_param27 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param27]
#   %mm_default_55 : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_55]
#   %add_13 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0" = PlaceHolder[target=add_13]
#   %getitem_5 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf37 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf37]
#   %_frozen_param28 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param28]
#   %_frozen_param29 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param29]
#   %add_17 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0" = PlaceHolder[target=add_17]
#   %add_tensor_67 : Tensor "f32[64, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, %mm_default_55), kwargs = {})
#   %view_37 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_67, [2, 32, 256]), kwargs = {})
#   %add_15 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_37, %add_13), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_15, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_15, %getitem_5), kwargs = {})
#   %add_16 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-12), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg28_1), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg29_1), kwargs = {})
#   %permute_22 : Tensor "f32[2, 256, 32][8192, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_17, [0, 2, 1]), kwargs = {})
#   %convolution_2 : Tensor "f32[2, 256, 32][8192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_22, %arg34_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %getitem_5,%buf37,%add_17,%buf50
triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 131072, 'r0_': 330752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tl.store(out_ptr2 + (32*r0_1 + 8192*(x0 // 32) + ((x0 % 32))), tmp30, xmask)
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
        assert_size_stride(arg285_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg285_1 = copy_if_misaligned(arg285_1)
            buf3 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_native_layer_norm_0.run(arg285_1, _frozen_param0, _frozen_param285, _frozen_param286, _frozen_param3, _frozen_param4, buf3, 64, 128, stream=raw_stream0)
            del arg285_1
            buf4 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, add, embeddings, embeddings_1, hidden_states], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param6, reinterpret_tensor(buf3, (64, 128), (128, 1), 0), _frozen_param287, alpha=1, beta=1, out=buf4)
            buf5 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, mixed_key_layer], Original ATen: [aten._unsafe_view, aten.view, aten.addmm]
            extern_kernels.mm(buf4, _frozen_param397, out=buf5)
            buf6 = reinterpret_tensor(buf3, (64, 128), (128, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, mixed_key_layer, mixed_query_layer], Original ATen: [aten._unsafe_view, aten.view, aten.addmm]
            extern_kernels.mm(buf4, _frozen_param290, out=buf6)
            buf7 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param15, buf6, buf7, 8192, stream=raw_stream0)
            buf8 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer, view_1, key_layer, transpose_7, attention_scores], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param396, buf5, buf8, 256, 32, stream=raw_stream0)
            buf9 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores, mixed_key_layer, view_1, key_layer, transpose_7], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf7, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf8, (4, 64, 32), (2048, 32, 1), 0), out=buf9)
            buf12 = reinterpret_tensor(buf9, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf12, 128, 32, stream=raw_stream0)
            buf13 = reinterpret_tensor(buf8, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer, view_2, value_layer, context_layer], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param396, buf5, buf13, 8192, stream=raw_stream0)
            buf14 = reinterpret_tensor(buf7, (4, 32, 64), (2048, 64, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs, context_layer, mixed_value_layer, view_2, value_layer], Original ATen: [aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf12, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf13, (4, 32, 64), (2048, 64, 1), 0), out=buf14)
            del buf12
            del buf13
            buf15 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(buf4, buf15, 512, 32, stream=raw_stream0)
            buf16 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param11, buf16, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            buf17 = extern_kernels.convolution(buf15, buf16, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf17, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf15
            del buf16
            buf18 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param12, buf18, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            buf19 = extern_kernels.convolution(buf17, buf18, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf19, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf17
            del buf18
            buf20 = reinterpret_tensor(buf6, (2, 32, 128), (4096, 128, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf20, buf19, _frozen_param384, _frozen_param15, 64, 128, stream=raw_stream0)
            del buf19
            buf21 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_1, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf20, (64, 128), (128, 1), 0), _frozen_param291, out=buf21)
            buf25 = reinterpret_tensor(buf21, (128, 9, 1), (9, 1, 1152), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf25, _frozen_param17, 128, 9, stream=raw_stream0)
            buf24 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5], Original ATen: [aten.addmm, aten.split_with_sizes, aten.add, aten.unsqueeze, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param396, buf5, buf24, 8192, 9, stream=raw_stream0)
            del buf5
            buf26 = reinterpret_tensor(buf20, (128, 64, 1), (64, 1, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer, transpose_5, contiguous, conv_out_layer_2, conv_out_layer_3, transpose_6, conv_out_layer_4, conv_out_layer_5, conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2, conv_out_layer_6], Original ATen: [aten.addmm, aten.split_with_sizes, aten.add, aten.unsqueeze, aten._unsafe_view, aten.transpose, aten.clone, aten.im2col, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (128, 64, 9), (576, 9, 1), 0), buf25, out=buf26)
            del buf24
            del buf25
            buf27 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf14, buf26, buf27, 16384, stream=raw_stream0)
            del buf14
            del buf26
            buf28 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1, conv_out_layer_7, conv_out, context_layer_2, context_layer_3, hidden_states_1], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 256), (256, 1), 0), _frozen_param293, out=buf28)
            del buf27
            buf32 = reinterpret_tensor(buf28, (2, 32, 256), (8192, 256, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf32, _frozen_param21, buf4, _frozen_param22, _frozen_param23, 64, 256, stream=raw_stream0)
            del buf4
            buf33 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf32, (64, 256), (256, 1), 0), _frozen_param294, out=buf33)
            buf34 = reinterpret_tensor(buf33, (2, 32, 1024), (32768, 1024, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf34, _frozen_param25, 65536, stream=raw_stream0)
            buf35 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf34, (64, 1024), (1024, 1), 0), _frozen_param295, out=buf35)
            del buf34
            buf39 = reinterpret_tensor(buf35, (2, 32, 256), (8192, 256, 1), 0); del buf35  # reuse
            buf50 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_8, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf39, _frozen_param27, buf32, _frozen_param28, _frozen_param29, buf50, 64, 256, stream=raw_stream0)
            del buf32
            buf40 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf39, (64, 256), (256, 1), 0), _frozen_param399, out=buf40)
            buf41 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1, mixed_query_layer_1], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf39, (64, 256), (256, 1), 0), _frozen_param298, out=buf41)
            buf42 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, view_4, query_layer_1, attention_scores_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param38, buf41, buf42, 8192, stream=raw_stream0)
            buf43 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1, view_5, key_layer_1, transpose_15, attention_scores_3], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param398, buf40, buf43, 256, 32, stream=raw_stream0)
            buf44 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, view_4, query_layer_1, attention_scores_3, mixed_key_layer_1, view_5, key_layer_1, transpose_15], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf42, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf43, (4, 64, 32), (2048, 32, 1), 0), out=buf44)
            buf47 = reinterpret_tensor(buf44, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf47, 128, 32, stream=raw_stream0)
            buf48 = reinterpret_tensor(buf43, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_1, view_6, value_layer_1, context_layer_4], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param398, buf40, buf48, 8192, stream=raw_stream0)
            buf49 = reinterpret_tensor(buf42, (4, 32, 64), (2048, 64, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2, context_layer_4, mixed_value_layer_1, view_6, value_layer_1], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf47, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf48, (4, 32, 64), (2048, 64, 1), 0), out=buf49)
            del buf47
            del buf48
            buf51 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_8, x_3], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param34, buf51, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_8, x_3], Original ATen: [aten.transpose, aten.convolution]
            buf52 = extern_kernels.convolution(buf50, buf51, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf52, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf50
            del buf51
            buf53 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param35, buf53, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            buf54 = extern_kernels.convolution(buf52, buf53, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf54, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf52
            del buf53
            buf55 = reinterpret_tensor(buf41, (2, 32, 128), (4096, 128, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_4, conv_attn_layer_1, conv_kernel_layer_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf55, buf54, _frozen_param385, _frozen_param38, 64, 128, stream=raw_stream0)
            del buf54
            buf56 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_4, conv_attn_layer_1, conv_kernel_layer_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf55, (64, 128), (128, 1), 0), _frozen_param299, out=buf56)
            buf60 = reinterpret_tensor(buf56, (128, 9, 1), (9, 1, 1152), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_3, conv_kernel_layer_4, conv_kernel_layer_5], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf60, _frozen_param40, 128, 9, stream=raw_stream0)
            buf59 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_8, transpose_13, contiguous_2, conv_out_layer_10, conv_out_layer_11, transpose_14, conv_out_layer_12, conv_out_layer_13], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param398, buf40, buf59, 8192, 9, stream=raw_stream0)
            del buf40
            buf61 = reinterpret_tensor(buf55, (128, 64, 1), (64, 1, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_8, transpose_13, contiguous_2, conv_out_layer_10, conv_out_layer_11, transpose_14, conv_out_layer_12, conv_out_layer_13, conv_kernel_layer_3, conv_kernel_layer_4, conv_kernel_layer_5, conv_out_layer_14], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf59, (128, 64, 9), (576, 9, 1), 0), buf60, out=buf61)
            del buf59
            del buf60
            buf62 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_4, permute_1, context_layer_5, conv_out_layer_15, conv_out_1, context_layer_6], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf49, buf61, buf62, 16384, stream=raw_stream0)
            del buf49
            del buf61
            buf63 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_4, permute_1, context_layer_5, conv_out_layer_15, conv_out_1, context_layer_6, context_layer_7, hidden_states_9], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf62, (64, 256), (256, 1), 0), _frozen_param301, out=buf63)
            del buf62
            buf67 = reinterpret_tensor(buf63, (2, 32, 256), (8192, 256, 1), 0); del buf63  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, add_8, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf67, _frozen_param44, buf39, _frozen_param45, _frozen_param46, 64, 256, stream=raw_stream0)
            del buf39
            buf68 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf67, (64, 256), (256, 1), 0), _frozen_param302, out=buf68)
            buf69 = reinterpret_tensor(buf68, (2, 32, 1024), (32768, 1024, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf69, _frozen_param48, 65536, stream=raw_stream0)
            buf70 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf69, (64, 1024), (1024, 1), 0), _frozen_param303, out=buf70)
            del buf69
            buf74 = reinterpret_tensor(buf70, (2, 32, 256), (8192, 256, 1), 0); del buf70  # reuse
            buf85 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_14, add_9, hidden_states_16, transpose_16, x_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf74, _frozen_param50, buf67, _frozen_param51, _frozen_param52, buf85, 64, 256, stream=raw_stream0)
            del buf67
            buf75 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf74, (64, 256), (256, 1), 0), _frozen_param401, out=buf75)
            buf76 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2, mixed_query_layer_2], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf74, (64, 256), (256, 1), 0), _frozen_param306, out=buf76)
            buf77 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, view_8, query_layer_2, attention_scores_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param61, buf76, buf77, 8192, stream=raw_stream0)
            buf78 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2, view_9, key_layer_2, transpose_23, attention_scores_6], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param400, buf75, buf78, 256, 32, stream=raw_stream0)
            buf79 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, view_8, query_layer_2, attention_scores_6, mixed_key_layer_2, view_9, key_layer_2, transpose_23], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf77, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf78, (4, 64, 32), (2048, 32, 1), 0), out=buf79)
            buf82 = reinterpret_tensor(buf79, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf82, 128, 32, stream=raw_stream0)
            buf83 = reinterpret_tensor(buf78, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_2, view_10, value_layer_2, context_layer_8], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param400, buf75, buf83, 8192, stream=raw_stream0)
            buf84 = reinterpret_tensor(buf77, (4, 32, 64), (2048, 64, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4, context_layer_8, mixed_value_layer_2, view_10, value_layer_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf82, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf83, (4, 32, 64), (2048, 64, 1), 0), out=buf84)
            del buf82
            del buf83
            buf86 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_16, x_6], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param57, buf86, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_16, x_6], Original ATen: [aten.transpose, aten.convolution]
            buf87 = extern_kernels.convolution(buf85, buf86, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf87, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf85
            del buf86
            buf88 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param58, buf88, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            buf89 = extern_kernels.convolution(buf87, buf88, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf89, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf87
            del buf88
            buf90 = reinterpret_tensor(buf76, (2, 32, 128), (4096, 128, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_7, conv_attn_layer_2, conv_kernel_layer_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf90, buf89, _frozen_param386, _frozen_param61, 64, 128, stream=raw_stream0)
            del buf89
            buf91 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_7, conv_attn_layer_2, conv_kernel_layer_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf90, (64, 128), (128, 1), 0), _frozen_param307, out=buf91)
            buf95 = reinterpret_tensor(buf91, (128, 9, 1), (9, 1, 1152), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_6, conv_kernel_layer_7, conv_kernel_layer_8], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf95, _frozen_param63, 128, 9, stream=raw_stream0)
            buf94 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_16, transpose_21, contiguous_4, conv_out_layer_18, conv_out_layer_19, transpose_22, conv_out_layer_20, conv_out_layer_21], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param400, buf75, buf94, 8192, 9, stream=raw_stream0)
            del buf75
            buf96 = reinterpret_tensor(buf90, (128, 64, 1), (64, 1, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_16, transpose_21, contiguous_4, conv_out_layer_18, conv_out_layer_19, transpose_22, conv_out_layer_20, conv_out_layer_21, conv_kernel_layer_6, conv_kernel_layer_7, conv_kernel_layer_8, conv_out_layer_22], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf94, (128, 64, 9), (576, 9, 1), 0), buf95, out=buf96)
            del buf94
            del buf95
            buf97 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_8, permute_2, context_layer_9, conv_out_layer_23, conv_out_2, context_layer_10], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf84, buf96, buf97, 16384, stream=raw_stream0)
            del buf84
            del buf96
            buf98 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_8, permute_2, context_layer_9, conv_out_layer_23, conv_out_2, context_layer_10, context_layer_11, hidden_states_17], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf97, (64, 256), (256, 1), 0), _frozen_param309, out=buf98)
            del buf97
            buf102 = reinterpret_tensor(buf98, (2, 32, 256), (8192, 256, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, add_11, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf102, _frozen_param67, buf74, _frozen_param68, _frozen_param69, 64, 256, stream=raw_stream0)
            del buf74
            buf103 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf102, (64, 256), (256, 1), 0), _frozen_param310, out=buf103)
            buf104 = reinterpret_tensor(buf103, (2, 32, 1024), (32768, 1024, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf104, _frozen_param71, 65536, stream=raw_stream0)
            buf105 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf104, (64, 1024), (1024, 1), 0), _frozen_param311, out=buf105)
            del buf104
            buf109 = reinterpret_tensor(buf105, (2, 32, 256), (8192, 256, 1), 0); del buf105  # reuse
            buf120 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_22, add_12, hidden_states_24, transpose_24, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf109, _frozen_param73, buf102, _frozen_param74, _frozen_param75, buf120, 64, 256, stream=raw_stream0)
            del buf102
            buf110 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf109, (64, 256), (256, 1), 0), _frozen_param403, out=buf110)
            buf111 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3, mixed_query_layer_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf109, (64, 256), (256, 1), 0), _frozen_param314, out=buf111)
            buf112 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, view_12, query_layer_3, attention_scores_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param84, buf111, buf112, 8192, stream=raw_stream0)
            buf113 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3, view_13, key_layer_3, transpose_31, attention_scores_9], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param402, buf110, buf113, 256, 32, stream=raw_stream0)
            buf114 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, view_12, query_layer_3, attention_scores_9, mixed_key_layer_3, view_13, key_layer_3, transpose_31], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf112, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf113, (4, 64, 32), (2048, 32, 1), 0), out=buf114)
            buf117 = reinterpret_tensor(buf114, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf117, 128, 32, stream=raw_stream0)
            buf118 = reinterpret_tensor(buf113, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_3, view_14, value_layer_3, context_layer_12], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param402, buf110, buf118, 8192, stream=raw_stream0)
            buf119 = reinterpret_tensor(buf112, (4, 32, 64), (2048, 64, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6, context_layer_12, mixed_value_layer_3, view_14, value_layer_3], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf117, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf118, (4, 32, 64), (2048, 64, 1), 0), out=buf119)
            del buf117
            del buf118
            buf121 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_24, x_9], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param80, buf121, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_24, x_9], Original ATen: [aten.transpose, aten.convolution]
            buf122 = extern_kernels.convolution(buf120, buf121, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf122, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf120
            del buf121
            buf123 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param81, buf123, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            buf124 = extern_kernels.convolution(buf122, buf123, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf124, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf122
            del buf123
            buf125 = reinterpret_tensor(buf111, (2, 32, 128), (4096, 128, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_10, conv_attn_layer_3, conv_kernel_layer_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf125, buf124, _frozen_param387, _frozen_param84, 64, 128, stream=raw_stream0)
            del buf124
            buf126 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_10, conv_attn_layer_3, conv_kernel_layer_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf125, (64, 128), (128, 1), 0), _frozen_param315, out=buf126)
            buf130 = reinterpret_tensor(buf126, (128, 9, 1), (9, 1, 1152), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_9, conv_kernel_layer_10, conv_kernel_layer_11], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf130, _frozen_param86, 128, 9, stream=raw_stream0)
            buf129 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_24, transpose_29, contiguous_6, conv_out_layer_26, conv_out_layer_27, transpose_30, conv_out_layer_28, conv_out_layer_29], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param402, buf110, buf129, 8192, 9, stream=raw_stream0)
            del buf110
            buf131 = reinterpret_tensor(buf125, (128, 64, 1), (64, 1, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_24, transpose_29, contiguous_6, conv_out_layer_26, conv_out_layer_27, transpose_30, conv_out_layer_28, conv_out_layer_29, conv_kernel_layer_9, conv_kernel_layer_10, conv_kernel_layer_11, conv_out_layer_30], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf129, (128, 64, 9), (576, 9, 1), 0), buf130, out=buf131)
            del buf129
            del buf130
            buf132 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_12, permute_3, context_layer_13, conv_out_layer_31, conv_out_3, context_layer_14], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf119, buf131, buf132, 16384, stream=raw_stream0)
            del buf119
            del buf131
            buf133 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_12, permute_3, context_layer_13, conv_out_layer_31, conv_out_3, context_layer_14, context_layer_15, hidden_states_25], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf132, (64, 256), (256, 1), 0), _frozen_param317, out=buf133)
            del buf132
            buf137 = reinterpret_tensor(buf133, (2, 32, 256), (8192, 256, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, add_14, hidden_states_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf137, _frozen_param90, buf109, _frozen_param91, _frozen_param92, 64, 256, stream=raw_stream0)
            del buf109
            buf138 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf137, (64, 256), (256, 1), 0), _frozen_param318, out=buf138)
            buf139 = reinterpret_tensor(buf138, (2, 32, 1024), (32768, 1024, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf139, _frozen_param94, 65536, stream=raw_stream0)
            buf140 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29, hidden_states_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf139, (64, 1024), (1024, 1), 0), _frozen_param319, out=buf140)
            del buf139
            buf144 = reinterpret_tensor(buf140, (2, 32, 256), (8192, 256, 1), 0); del buf140  # reuse
            buf155 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_30, add_15, hidden_states_32, transpose_32, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf144, _frozen_param96, buf137, _frozen_param97, _frozen_param98, buf155, 64, 256, stream=raw_stream0)
            del buf137
            buf145 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf144, (64, 256), (256, 1), 0), _frozen_param405, out=buf145)
            buf146 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4, mixed_query_layer_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf144, (64, 256), (256, 1), 0), _frozen_param322, out=buf146)
            buf147 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, view_16, query_layer_4, attention_scores_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param107, buf146, buf147, 8192, stream=raw_stream0)
            buf148 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4, view_17, key_layer_4, transpose_39, attention_scores_12], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param404, buf145, buf148, 256, 32, stream=raw_stream0)
            buf149 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, view_16, query_layer_4, attention_scores_12, mixed_key_layer_4, view_17, key_layer_4, transpose_39], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf147, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf148, (4, 64, 32), (2048, 32, 1), 0), out=buf149)
            buf152 = reinterpret_tensor(buf149, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf152, 128, 32, stream=raw_stream0)
            buf153 = reinterpret_tensor(buf148, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_4, view_18, value_layer_4, context_layer_16], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param404, buf145, buf153, 8192, stream=raw_stream0)
            buf154 = reinterpret_tensor(buf147, (4, 32, 64), (2048, 64, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8, context_layer_16, mixed_value_layer_4, view_18, value_layer_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf152, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf153, (4, 32, 64), (2048, 64, 1), 0), out=buf154)
            del buf152
            del buf153
            buf156 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_32, x_12], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param103, buf156, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_32, x_12], Original ATen: [aten.transpose, aten.convolution]
            buf157 = extern_kernels.convolution(buf155, buf156, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf157, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf155
            del buf156
            buf158 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param104, buf158, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            buf159 = extern_kernels.convolution(buf157, buf158, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf159, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf157
            del buf158
            buf160 = reinterpret_tensor(buf146, (2, 32, 128), (4096, 128, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_13, conv_attn_layer_4, conv_kernel_layer_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf160, buf159, _frozen_param388, _frozen_param107, 64, 128, stream=raw_stream0)
            del buf159
            buf161 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_13, conv_attn_layer_4, conv_kernel_layer_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf160, (64, 128), (128, 1), 0), _frozen_param323, out=buf161)
            buf165 = reinterpret_tensor(buf161, (128, 9, 1), (9, 1, 1152), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_12, conv_kernel_layer_13, conv_kernel_layer_14], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf165, _frozen_param109, 128, 9, stream=raw_stream0)
            buf164 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_32, transpose_37, contiguous_8, conv_out_layer_34, conv_out_layer_35, transpose_38, conv_out_layer_36, conv_out_layer_37], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param404, buf145, buf164, 8192, 9, stream=raw_stream0)
            del buf145
            buf166 = reinterpret_tensor(buf160, (128, 64, 1), (64, 1, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_32, transpose_37, contiguous_8, conv_out_layer_34, conv_out_layer_35, transpose_38, conv_out_layer_36, conv_out_layer_37, conv_kernel_layer_12, conv_kernel_layer_13, conv_kernel_layer_14, conv_out_layer_38], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf164, (128, 64, 9), (576, 9, 1), 0), buf165, out=buf166)
            del buf164
            del buf165
            buf167 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_16, permute_4, context_layer_17, conv_out_layer_39, conv_out_4, context_layer_18], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf154, buf166, buf167, 16384, stream=raw_stream0)
            del buf154
            del buf166
            buf168 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_16, permute_4, context_layer_17, conv_out_layer_39, conv_out_4, context_layer_18, context_layer_19, hidden_states_33], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf167, (64, 256), (256, 1), 0), _frozen_param325, out=buf168)
            del buf167
            buf172 = reinterpret_tensor(buf168, (2, 32, 256), (8192, 256, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, add_17, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf172, _frozen_param113, buf144, _frozen_param114, _frozen_param115, 64, 256, stream=raw_stream0)
            del buf144
            buf173 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf172, (64, 256), (256, 1), 0), _frozen_param326, out=buf173)
            buf174 = reinterpret_tensor(buf173, (2, 32, 1024), (32768, 1024, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf174, _frozen_param117, 65536, stream=raw_stream0)
            buf175 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf174, (64, 1024), (1024, 1), 0), _frozen_param327, out=buf175)
            del buf174
            buf179 = reinterpret_tensor(buf175, (2, 32, 256), (8192, 256, 1), 0); del buf175  # reuse
            buf190 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_38, add_18, hidden_states_40, transpose_40, x_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf179, _frozen_param119, buf172, _frozen_param120, _frozen_param121, buf190, 64, 256, stream=raw_stream0)
            del buf172
            buf180 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf179, (64, 256), (256, 1), 0), _frozen_param407, out=buf180)
            buf181 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5, mixed_query_layer_5], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf179, (64, 256), (256, 1), 0), _frozen_param330, out=buf181)
            buf182 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, view_20, query_layer_5, attention_scores_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param130, buf181, buf182, 8192, stream=raw_stream0)
            buf183 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5, view_21, key_layer_5, transpose_47, attention_scores_15], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param406, buf180, buf183, 256, 32, stream=raw_stream0)
            buf184 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, view_20, query_layer_5, attention_scores_15, mixed_key_layer_5, view_21, key_layer_5, transpose_47], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf182, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf183, (4, 64, 32), (2048, 32, 1), 0), out=buf184)
            buf187 = reinterpret_tensor(buf184, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf187, 128, 32, stream=raw_stream0)
            buf188 = reinterpret_tensor(buf183, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_5, view_22, value_layer_5, context_layer_20], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param406, buf180, buf188, 8192, stream=raw_stream0)
            buf189 = reinterpret_tensor(buf182, (4, 32, 64), (2048, 64, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10, context_layer_20, mixed_value_layer_5, view_22, value_layer_5], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf187, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf188, (4, 32, 64), (2048, 64, 1), 0), out=buf189)
            del buf187
            del buf188
            buf191 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_40, x_15], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param126, buf191, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_40, x_15], Original ATen: [aten.transpose, aten.convolution]
            buf192 = extern_kernels.convolution(buf190, buf191, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf192, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf190
            del buf191
            buf193 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param127, buf193, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            buf194 = extern_kernels.convolution(buf192, buf193, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf194, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf192
            del buf193
            buf195 = reinterpret_tensor(buf181, (2, 32, 128), (4096, 128, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_16, conv_attn_layer_5, conv_kernel_layer_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf195, buf194, _frozen_param389, _frozen_param130, 64, 128, stream=raw_stream0)
            del buf194
            buf196 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_16, conv_attn_layer_5, conv_kernel_layer_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf195, (64, 128), (128, 1), 0), _frozen_param331, out=buf196)
            buf200 = reinterpret_tensor(buf196, (128, 9, 1), (9, 1, 1152), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_15, conv_kernel_layer_16, conv_kernel_layer_17], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf200, _frozen_param132, 128, 9, stream=raw_stream0)
            buf199 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_40, transpose_45, contiguous_10, conv_out_layer_42, conv_out_layer_43, transpose_46, conv_out_layer_44, conv_out_layer_45], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param406, buf180, buf199, 8192, 9, stream=raw_stream0)
            del buf180
            buf201 = reinterpret_tensor(buf195, (128, 64, 1), (64, 1, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_40, transpose_45, contiguous_10, conv_out_layer_42, conv_out_layer_43, transpose_46, conv_out_layer_44, conv_out_layer_45, conv_kernel_layer_15, conv_kernel_layer_16, conv_kernel_layer_17, conv_out_layer_46], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf199, (128, 64, 9), (576, 9, 1), 0), buf200, out=buf201)
            del buf199
            del buf200
            buf202 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_20, permute_5, context_layer_21, conv_out_layer_47, conv_out_5, context_layer_22], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf189, buf201, buf202, 16384, stream=raw_stream0)
            del buf189
            del buf201
            buf203 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_20, permute_5, context_layer_21, conv_out_layer_47, conv_out_5, context_layer_22, context_layer_23, hidden_states_41], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf202, (64, 256), (256, 1), 0), _frozen_param333, out=buf203)
            del buf202
            buf207 = reinterpret_tensor(buf203, (2, 32, 256), (8192, 256, 1), 0); del buf203  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, add_20, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf207, _frozen_param136, buf179, _frozen_param137, _frozen_param138, 64, 256, stream=raw_stream0)
            del buf179
            buf208 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf207, (64, 256), (256, 1), 0), _frozen_param334, out=buf208)
            buf209 = reinterpret_tensor(buf208, (2, 32, 1024), (32768, 1024, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf209, _frozen_param140, 65536, stream=raw_stream0)
            buf210 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45, hidden_states_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf209, (64, 1024), (1024, 1), 0), _frozen_param335, out=buf210)
            del buf209
            buf214 = reinterpret_tensor(buf210, (2, 32, 256), (8192, 256, 1), 0); del buf210  # reuse
            buf225 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_46, add_21, hidden_states_48, transpose_48, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf214, _frozen_param142, buf207, _frozen_param143, _frozen_param144, buf225, 64, 256, stream=raw_stream0)
            del buf207
            buf215 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf214, (64, 256), (256, 1), 0), _frozen_param409, out=buf215)
            buf216 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6, mixed_query_layer_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf214, (64, 256), (256, 1), 0), _frozen_param338, out=buf216)
            buf217 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, view_24, query_layer_6, attention_scores_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param153, buf216, buf217, 8192, stream=raw_stream0)
            buf218 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6, view_25, key_layer_6, transpose_55, attention_scores_18], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param408, buf215, buf218, 256, 32, stream=raw_stream0)
            buf219 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, view_24, query_layer_6, attention_scores_18, mixed_key_layer_6, view_25, key_layer_6, transpose_55], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf217, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf218, (4, 64, 32), (2048, 32, 1), 0), out=buf219)
            buf222 = reinterpret_tensor(buf219, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf222, 128, 32, stream=raw_stream0)
            buf223 = reinterpret_tensor(buf218, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_6, view_26, value_layer_6, context_layer_24], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param408, buf215, buf223, 8192, stream=raw_stream0)
            buf224 = reinterpret_tensor(buf217, (4, 32, 64), (2048, 64, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12, context_layer_24, mixed_value_layer_6, view_26, value_layer_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf222, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf223, (4, 32, 64), (2048, 64, 1), 0), out=buf224)
            del buf222
            del buf223
            buf226 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_48, x_18], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param149, buf226, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_48, x_18], Original ATen: [aten.transpose, aten.convolution]
            buf227 = extern_kernels.convolution(buf225, buf226, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf227, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf225
            del buf226
            buf228 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param150, buf228, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            buf229 = extern_kernels.convolution(buf227, buf228, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf229, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf227
            del buf228
            buf230 = reinterpret_tensor(buf216, (2, 32, 128), (4096, 128, 1), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_19, conv_attn_layer_6, conv_kernel_layer_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf230, buf229, _frozen_param390, _frozen_param153, 64, 128, stream=raw_stream0)
            del buf229
            buf231 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_19, conv_attn_layer_6, conv_kernel_layer_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf230, (64, 128), (128, 1), 0), _frozen_param339, out=buf231)
            buf235 = reinterpret_tensor(buf231, (128, 9, 1), (9, 1, 1152), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_18, conv_kernel_layer_19, conv_kernel_layer_20], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf235, _frozen_param155, 128, 9, stream=raw_stream0)
            buf234 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_48, transpose_53, contiguous_12, conv_out_layer_50, conv_out_layer_51, transpose_54, conv_out_layer_52, conv_out_layer_53], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param408, buf215, buf234, 8192, 9, stream=raw_stream0)
            del buf215
            buf236 = reinterpret_tensor(buf230, (128, 64, 1), (64, 1, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_48, transpose_53, contiguous_12, conv_out_layer_50, conv_out_layer_51, transpose_54, conv_out_layer_52, conv_out_layer_53, conv_kernel_layer_18, conv_kernel_layer_19, conv_kernel_layer_20, conv_out_layer_54], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf234, (128, 64, 9), (576, 9, 1), 0), buf235, out=buf236)
            del buf234
            del buf235
            buf237 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_24, permute_6, context_layer_25, conv_out_layer_55, conv_out_6, context_layer_26], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf224, buf236, buf237, 16384, stream=raw_stream0)
            del buf224
            del buf236
            buf238 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_24, permute_6, context_layer_25, conv_out_layer_55, conv_out_6, context_layer_26, context_layer_27, hidden_states_49], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf237, (64, 256), (256, 1), 0), _frozen_param341, out=buf238)
            del buf237
            buf242 = reinterpret_tensor(buf238, (2, 32, 256), (8192, 256, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, add_23, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf242, _frozen_param159, buf214, _frozen_param160, _frozen_param161, 64, 256, stream=raw_stream0)
            del buf214
            buf243 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf242, (64, 256), (256, 1), 0), _frozen_param342, out=buf243)
            buf244 = reinterpret_tensor(buf243, (2, 32, 1024), (32768, 1024, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf244, _frozen_param163, 65536, stream=raw_stream0)
            buf245 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53, hidden_states_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf244, (64, 1024), (1024, 1), 0), _frozen_param343, out=buf245)
            del buf244
            buf249 = reinterpret_tensor(buf245, (2, 32, 256), (8192, 256, 1), 0); del buf245  # reuse
            buf260 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_54, add_24, hidden_states_56, transpose_56, x_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf249, _frozen_param165, buf242, _frozen_param166, _frozen_param167, buf260, 64, 256, stream=raw_stream0)
            del buf242
            buf250 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf249, (64, 256), (256, 1), 0), _frozen_param411, out=buf250)
            buf251 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7, mixed_query_layer_7], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf249, (64, 256), (256, 1), 0), _frozen_param346, out=buf251)
            buf252 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, view_28, query_layer_7, attention_scores_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param176, buf251, buf252, 8192, stream=raw_stream0)
            buf253 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7, view_29, key_layer_7, transpose_63, attention_scores_21], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param410, buf250, buf253, 256, 32, stream=raw_stream0)
            buf254 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, view_28, query_layer_7, attention_scores_21, mixed_key_layer_7, view_29, key_layer_7, transpose_63], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf252, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf253, (4, 64, 32), (2048, 32, 1), 0), out=buf254)
            buf257 = reinterpret_tensor(buf254, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf257, 128, 32, stream=raw_stream0)
            buf258 = reinterpret_tensor(buf253, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf253  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_7, view_30, value_layer_7, context_layer_28], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param410, buf250, buf258, 8192, stream=raw_stream0)
            buf259 = reinterpret_tensor(buf252, (4, 32, 64), (2048, 64, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14, context_layer_28, mixed_value_layer_7, view_30, value_layer_7], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf257, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf258, (4, 32, 64), (2048, 64, 1), 0), out=buf259)
            del buf257
            del buf258
            buf261 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_56, x_21], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param172, buf261, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_56, x_21], Original ATen: [aten.transpose, aten.convolution]
            buf262 = extern_kernels.convolution(buf260, buf261, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf262, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf260
            del buf261
            buf263 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param173, buf263, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            buf264 = extern_kernels.convolution(buf262, buf263, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf264, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf262
            del buf263
            buf265 = reinterpret_tensor(buf251, (2, 32, 128), (4096, 128, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_22, conv_attn_layer_7, conv_kernel_layer_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf265, buf264, _frozen_param391, _frozen_param176, 64, 128, stream=raw_stream0)
            del buf264
            buf266 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_22, conv_attn_layer_7, conv_kernel_layer_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf265, (64, 128), (128, 1), 0), _frozen_param347, out=buf266)
            buf270 = reinterpret_tensor(buf266, (128, 9, 1), (9, 1, 1152), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_21, conv_kernel_layer_22, conv_kernel_layer_23], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf270, _frozen_param178, 128, 9, stream=raw_stream0)
            buf269 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_56, transpose_61, contiguous_14, conv_out_layer_58, conv_out_layer_59, transpose_62, conv_out_layer_60, conv_out_layer_61], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param410, buf250, buf269, 8192, 9, stream=raw_stream0)
            del buf250
            buf271 = reinterpret_tensor(buf265, (128, 64, 1), (64, 1, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_56, transpose_61, contiguous_14, conv_out_layer_58, conv_out_layer_59, transpose_62, conv_out_layer_60, conv_out_layer_61, conv_kernel_layer_21, conv_kernel_layer_22, conv_kernel_layer_23, conv_out_layer_62], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf269, (128, 64, 9), (576, 9, 1), 0), buf270, out=buf271)
            del buf269
            del buf270
            buf272 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_28, permute_7, context_layer_29, conv_out_layer_63, conv_out_7, context_layer_30], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf259, buf271, buf272, 16384, stream=raw_stream0)
            del buf259
            del buf271
            buf273 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_28, permute_7, context_layer_29, conv_out_layer_63, conv_out_7, context_layer_30, context_layer_31, hidden_states_57], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf272, (64, 256), (256, 1), 0), _frozen_param349, out=buf273)
            del buf272
            buf277 = reinterpret_tensor(buf273, (2, 32, 256), (8192, 256, 1), 0); del buf273  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, add_26, hidden_states_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf277, _frozen_param182, buf249, _frozen_param183, _frozen_param184, 64, 256, stream=raw_stream0)
            del buf249
            buf278 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf277, (64, 256), (256, 1), 0), _frozen_param350, out=buf278)
            buf279 = reinterpret_tensor(buf278, (2, 32, 1024), (32768, 1024, 1), 0); del buf278  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf279, _frozen_param186, 65536, stream=raw_stream0)
            buf280 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61, hidden_states_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf279, (64, 1024), (1024, 1), 0), _frozen_param351, out=buf280)
            del buf279
            buf284 = reinterpret_tensor(buf280, (2, 32, 256), (8192, 256, 1), 0); del buf280  # reuse
            buf295 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_62, add_27, hidden_states_64, transpose_64, x_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf284, _frozen_param188, buf277, _frozen_param189, _frozen_param190, buf295, 64, 256, stream=raw_stream0)
            del buf277
            buf285 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf284, (64, 256), (256, 1), 0), _frozen_param413, out=buf285)
            buf286 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8, mixed_query_layer_8], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf284, (64, 256), (256, 1), 0), _frozen_param354, out=buf286)
            buf287 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, view_32, query_layer_8, attention_scores_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param199, buf286, buf287, 8192, stream=raw_stream0)
            buf288 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8, view_33, key_layer_8, transpose_71, attention_scores_24], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param412, buf285, buf288, 256, 32, stream=raw_stream0)
            buf289 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, view_32, query_layer_8, attention_scores_24, mixed_key_layer_8, view_33, key_layer_8, transpose_71], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf287, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf288, (4, 64, 32), (2048, 32, 1), 0), out=buf289)
            buf292 = reinterpret_tensor(buf289, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf292, 128, 32, stream=raw_stream0)
            buf293 = reinterpret_tensor(buf288, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf288  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_8, view_34, value_layer_8, context_layer_32], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param412, buf285, buf293, 8192, stream=raw_stream0)
            buf294 = reinterpret_tensor(buf287, (4, 32, 64), (2048, 64, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16, context_layer_32, mixed_value_layer_8, view_34, value_layer_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf292, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf293, (4, 32, 64), (2048, 64, 1), 0), out=buf294)
            del buf292
            del buf293
            buf296 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_64, x_24], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param195, buf296, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_64, x_24], Original ATen: [aten.transpose, aten.convolution]
            buf297 = extern_kernels.convolution(buf295, buf296, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf297, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf295
            del buf296
            buf298 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param196, buf298, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            buf299 = extern_kernels.convolution(buf297, buf298, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf299, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf297
            del buf298
            buf300 = reinterpret_tensor(buf286, (2, 32, 128), (4096, 128, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_25, conv_attn_layer_8, conv_kernel_layer_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf300, buf299, _frozen_param392, _frozen_param199, 64, 128, stream=raw_stream0)
            del buf299
            buf301 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_25, conv_attn_layer_8, conv_kernel_layer_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf300, (64, 128), (128, 1), 0), _frozen_param355, out=buf301)
            buf305 = reinterpret_tensor(buf301, (128, 9, 1), (9, 1, 1152), 0); del buf301  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_24, conv_kernel_layer_25, conv_kernel_layer_26], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf305, _frozen_param201, 128, 9, stream=raw_stream0)
            buf304 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_64, transpose_69, contiguous_16, conv_out_layer_66, conv_out_layer_67, transpose_70, conv_out_layer_68, conv_out_layer_69], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param412, buf285, buf304, 8192, 9, stream=raw_stream0)
            del buf285
            buf306 = reinterpret_tensor(buf300, (128, 64, 1), (64, 1, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_64, transpose_69, contiguous_16, conv_out_layer_66, conv_out_layer_67, transpose_70, conv_out_layer_68, conv_out_layer_69, conv_kernel_layer_24, conv_kernel_layer_25, conv_kernel_layer_26, conv_out_layer_70], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf304, (128, 64, 9), (576, 9, 1), 0), buf305, out=buf306)
            del buf304
            del buf305
            buf307 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_32, permute_8, context_layer_33, conv_out_layer_71, conv_out_8, context_layer_34], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf294, buf306, buf307, 16384, stream=raw_stream0)
            del buf294
            del buf306
            buf308 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_32, permute_8, context_layer_33, conv_out_layer_71, conv_out_8, context_layer_34, context_layer_35, hidden_states_65], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf307, (64, 256), (256, 1), 0), _frozen_param357, out=buf308)
            del buf307
            buf312 = reinterpret_tensor(buf308, (2, 32, 256), (8192, 256, 1), 0); del buf308  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, add_29, hidden_states_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf312, _frozen_param205, buf284, _frozen_param206, _frozen_param207, 64, 256, stream=raw_stream0)
            del buf284
            buf313 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf312, (64, 256), (256, 1), 0), _frozen_param358, out=buf313)
            buf314 = reinterpret_tensor(buf313, (2, 32, 1024), (32768, 1024, 1), 0); del buf313  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf314, _frozen_param209, 65536, stream=raw_stream0)
            buf315 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69, hidden_states_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf314, (64, 1024), (1024, 1), 0), _frozen_param359, out=buf315)
            del buf314
            buf319 = reinterpret_tensor(buf315, (2, 32, 256), (8192, 256, 1), 0); del buf315  # reuse
            buf330 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_70, add_30, hidden_states_72, transpose_72, x_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf319, _frozen_param211, buf312, _frozen_param212, _frozen_param213, buf330, 64, 256, stream=raw_stream0)
            del buf312
            buf320 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf319, (64, 256), (256, 1), 0), _frozen_param415, out=buf320)
            buf321 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9, mixed_query_layer_9], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf319, (64, 256), (256, 1), 0), _frozen_param362, out=buf321)
            buf322 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, view_36, query_layer_9, attention_scores_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param222, buf321, buf322, 8192, stream=raw_stream0)
            buf323 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9, view_37, key_layer_9, transpose_79, attention_scores_27], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param414, buf320, buf323, 256, 32, stream=raw_stream0)
            buf324 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, view_36, query_layer_9, attention_scores_27, mixed_key_layer_9, view_37, key_layer_9, transpose_79], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf322, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf323, (4, 64, 32), (2048, 32, 1), 0), out=buf324)
            buf327 = reinterpret_tensor(buf324, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf324  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf327, 128, 32, stream=raw_stream0)
            buf328 = reinterpret_tensor(buf323, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_9, view_38, value_layer_9, context_layer_36], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param414, buf320, buf328, 8192, stream=raw_stream0)
            buf329 = reinterpret_tensor(buf322, (4, 32, 64), (2048, 64, 1), 0); del buf322  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18, context_layer_36, mixed_value_layer_9, view_38, value_layer_9], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf327, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf328, (4, 32, 64), (2048, 64, 1), 0), out=buf329)
            del buf327
            del buf328
            buf331 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_72, x_27], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param218, buf331, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_72, x_27], Original ATen: [aten.transpose, aten.convolution]
            buf332 = extern_kernels.convolution(buf330, buf331, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf332, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf330
            del buf331
            buf333 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param219, buf333, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            buf334 = extern_kernels.convolution(buf332, buf333, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf334, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf332
            del buf333
            buf335 = reinterpret_tensor(buf321, (2, 32, 128), (4096, 128, 1), 0); del buf321  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_28, conv_attn_layer_9, conv_kernel_layer_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf335, buf334, _frozen_param393, _frozen_param222, 64, 128, stream=raw_stream0)
            del buf334
            buf336 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_28, conv_attn_layer_9, conv_kernel_layer_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf335, (64, 128), (128, 1), 0), _frozen_param363, out=buf336)
            buf340 = reinterpret_tensor(buf336, (128, 9, 1), (9, 1, 1152), 0); del buf336  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_27, conv_kernel_layer_28, conv_kernel_layer_29], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf340, _frozen_param224, 128, 9, stream=raw_stream0)
            buf339 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_72, transpose_77, contiguous_18, conv_out_layer_74, conv_out_layer_75, transpose_78, conv_out_layer_76, conv_out_layer_77], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param414, buf320, buf339, 8192, 9, stream=raw_stream0)
            del buf320
            buf341 = reinterpret_tensor(buf335, (128, 64, 1), (64, 1, 1), 0); del buf335  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_72, transpose_77, contiguous_18, conv_out_layer_74, conv_out_layer_75, transpose_78, conv_out_layer_76, conv_out_layer_77, conv_kernel_layer_27, conv_kernel_layer_28, conv_kernel_layer_29, conv_out_layer_78], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf339, (128, 64, 9), (576, 9, 1), 0), buf340, out=buf341)
            del buf339
            del buf340
            buf342 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_36, permute_9, context_layer_37, conv_out_layer_79, conv_out_9, context_layer_38], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf329, buf341, buf342, 16384, stream=raw_stream0)
            del buf329
            del buf341
            buf343 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_36, permute_9, context_layer_37, conv_out_layer_79, conv_out_9, context_layer_38, context_layer_39, hidden_states_73], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf342, (64, 256), (256, 1), 0), _frozen_param365, out=buf343)
            del buf342
            buf347 = reinterpret_tensor(buf343, (2, 32, 256), (8192, 256, 1), 0); del buf343  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, add_32, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf347, _frozen_param228, buf319, _frozen_param229, _frozen_param230, 64, 256, stream=raw_stream0)
            del buf319
            buf348 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf347, (64, 256), (256, 1), 0), _frozen_param366, out=buf348)
            buf349 = reinterpret_tensor(buf348, (2, 32, 1024), (32768, 1024, 1), 0); del buf348  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf349, _frozen_param232, 65536, stream=raw_stream0)
            buf350 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77, hidden_states_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf349, (64, 1024), (1024, 1), 0), _frozen_param367, out=buf350)
            del buf349
            buf354 = reinterpret_tensor(buf350, (2, 32, 256), (8192, 256, 1), 0); del buf350  # reuse
            buf365 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_78, add_33, hidden_states_80, transpose_80, x_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf354, _frozen_param234, buf347, _frozen_param235, _frozen_param236, buf365, 64, 256, stream=raw_stream0)
            del buf347
            buf355 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf354, (64, 256), (256, 1), 0), _frozen_param417, out=buf355)
            buf356 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10, mixed_query_layer_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf354, (64, 256), (256, 1), 0), _frozen_param370, out=buf356)
            buf357 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, view_40, query_layer_10, attention_scores_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param245, buf356, buf357, 8192, stream=raw_stream0)
            buf358 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10, view_41, key_layer_10, transpose_87, attention_scores_30], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param416, buf355, buf358, 256, 32, stream=raw_stream0)
            buf359 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, view_40, query_layer_10, attention_scores_30, mixed_key_layer_10, view_41, key_layer_10, transpose_87], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf357, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf358, (4, 64, 32), (2048, 32, 1), 0), out=buf359)
            buf362 = reinterpret_tensor(buf359, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf362, 128, 32, stream=raw_stream0)
            buf363 = reinterpret_tensor(buf358, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf358  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_10, view_42, value_layer_10, context_layer_40], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param416, buf355, buf363, 8192, stream=raw_stream0)
            buf364 = reinterpret_tensor(buf357, (4, 32, 64), (2048, 64, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20, context_layer_40, mixed_value_layer_10, view_42, value_layer_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf362, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf363, (4, 32, 64), (2048, 64, 1), 0), out=buf364)
            del buf362
            del buf363
            buf366 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_80, x_30], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param241, buf366, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_80, x_30], Original ATen: [aten.transpose, aten.convolution]
            buf367 = extern_kernels.convolution(buf365, buf366, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf367, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf365
            del buf366
            buf368 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param242, buf368, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            buf369 = extern_kernels.convolution(buf367, buf368, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf369, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf367
            del buf368
            buf370 = reinterpret_tensor(buf356, (2, 32, 128), (4096, 128, 1), 0); del buf356  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_31, conv_attn_layer_10, conv_kernel_layer_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf370, buf369, _frozen_param394, _frozen_param245, 64, 128, stream=raw_stream0)
            del buf369
            buf371 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_31, conv_attn_layer_10, conv_kernel_layer_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf370, (64, 128), (128, 1), 0), _frozen_param371, out=buf371)
            buf375 = reinterpret_tensor(buf371, (128, 9, 1), (9, 1, 1152), 0); del buf371  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_30, conv_kernel_layer_31, conv_kernel_layer_32], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf375, _frozen_param247, 128, 9, stream=raw_stream0)
            buf374 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_80, transpose_85, contiguous_20, conv_out_layer_82, conv_out_layer_83, transpose_86, conv_out_layer_84, conv_out_layer_85], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param416, buf355, buf374, 8192, 9, stream=raw_stream0)
            del buf355
            buf376 = reinterpret_tensor(buf370, (128, 64, 1), (64, 1, 1), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_80, transpose_85, contiguous_20, conv_out_layer_82, conv_out_layer_83, transpose_86, conv_out_layer_84, conv_out_layer_85, conv_kernel_layer_30, conv_kernel_layer_31, conv_kernel_layer_32, conv_out_layer_86], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf374, (128, 64, 9), (576, 9, 1), 0), buf375, out=buf376)
            del buf374
            del buf375
            buf377 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_40, permute_10, context_layer_41, conv_out_layer_87, conv_out_10, context_layer_42], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf364, buf376, buf377, 16384, stream=raw_stream0)
            del buf364
            del buf376
            buf378 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_40, permute_10, context_layer_41, conv_out_layer_87, conv_out_10, context_layer_42, context_layer_43, hidden_states_81], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf377, (64, 256), (256, 1), 0), _frozen_param373, out=buf378)
            del buf377
            buf382 = reinterpret_tensor(buf378, (2, 32, 256), (8192, 256, 1), 0); del buf378  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, add_35, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf382, _frozen_param251, buf354, _frozen_param252, _frozen_param253, 64, 256, stream=raw_stream0)
            del buf354
            buf383 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf382, (64, 256), (256, 1), 0), _frozen_param374, out=buf383)
            buf384 = reinterpret_tensor(buf383, (2, 32, 1024), (32768, 1024, 1), 0); del buf383  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf384, _frozen_param255, 65536, stream=raw_stream0)
            buf385 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85, hidden_states_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf384, (64, 1024), (1024, 1), 0), _frozen_param375, out=buf385)
            del buf384
            buf389 = reinterpret_tensor(buf385, (2, 32, 256), (8192, 256, 1), 0); del buf385  # reuse
            buf400 = empty_strided_cuda((2, 256, 32), (8192, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_86, add_36, hidden_states_88, transpose_88, x_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_14.run(buf389, _frozen_param257, buf382, _frozen_param258, _frozen_param259, buf400, 64, 256, stream=raw_stream0)
            del buf382
            buf390 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (64, 256), (256, 1), 0), _frozen_param419, out=buf390)
            buf391 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11, mixed_query_layer_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (64, 256), (256, 1), 0), _frozen_param378, out=buf391)
            buf392 = empty_strided_cuda((2, 2, 32, 64), (4096, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, view_44, query_layer_11, attention_scores_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(_frozen_param268, buf391, buf392, 8192, stream=raw_stream0)
            buf393 = empty_strided_cuda((2, 2, 64, 32), (4096, 2048, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11, view_45, key_layer_11, transpose_95, attention_scores_33], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_2.run(_frozen_param418, buf390, buf393, 256, 32, stream=raw_stream0)
            buf394 = empty_strided_cuda((4, 32, 32), (1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, view_44, query_layer_11, attention_scores_33, mixed_key_layer_11, view_45, key_layer_11, transpose_95], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf392, (4, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(buf393, (4, 64, 32), (2048, 32, 1), 0), out=buf394)
            buf397 = reinterpret_tensor(buf394, (2, 2, 32, 32), (2048, 1024, 32, 1), 0); del buf394  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf397, 128, 32, stream=raw_stream0)
            buf398 = reinterpret_tensor(buf393, (2, 2, 32, 64), (4096, 2048, 64, 1), 0); del buf393  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_11, view_46, value_layer_11, context_layer_44], Original ATen: [aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_split_with_sizes_transpose_view_4.run(_frozen_param418, buf390, buf398, 8192, stream=raw_stream0)
            buf399 = reinterpret_tensor(buf392, (4, 32, 64), (2048, 64, 1), 0); del buf392  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22, context_layer_44, mixed_value_layer_11, view_46, value_layer_11], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.addmm, aten.split_with_sizes, aten.view, aten.div, aten._softmax, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf397, (4, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(buf398, (4, 32, 64), (2048, 64, 1), 0), out=buf399)
            del buf397
            del buf398
            buf401 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_88, x_33], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_6.run(_frozen_param264, buf401, 256, 9, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [transpose_88, x_33], Original ATen: [aten.transpose, aten.convolution]
            buf402 = extern_kernels.convolution(buf400, buf401, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf402, (2, 256, 32), (8192, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf400
            del buf401
            buf403 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(_frozen_param265, buf403, 128, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            buf404 = extern_kernels.convolution(buf402, buf403, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf404, (2, 128, 32), (4096, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf402
            del buf403
            buf405 = reinterpret_tensor(buf391, (2, 32, 128), (4096, 128, 1), 0); del buf391  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_34, conv_attn_layer_11, conv_kernel_layer_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_convolution_mul_transpose_8.run(buf405, buf404, _frozen_param395, _frozen_param268, 64, 128, stream=raw_stream0)
            del buf404
            buf406 = empty_strided_cuda((64, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_34, conv_attn_layer_11, conv_kernel_layer_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.convolution, aten.transpose, aten.mul, aten.clone, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf405, (64, 128), (128, 1), 0), _frozen_param379, out=buf406)
            buf410 = reinterpret_tensor(buf406, (128, 9, 1), (9, 1, 1152), 0); del buf406  # reuse
            # Topologically Sorted Source Nodes: [conv_kernel_layer_33, conv_kernel_layer_34, conv_kernel_layer_35], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_prepare_softmax_online_view_9.run(buf410, _frozen_param270, 128, 9, stream=raw_stream0)
            buf409 = empty_strided_cuda((2, 32, 128, 9), (36864, 1152, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_88, transpose_93, contiguous_22, conv_out_layer_90, conv_out_layer_91, transpose_94, conv_out_layer_92, conv_out_layer_93], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_im2col_split_with_sizes_transpose_unsqueeze_view_10.run(_frozen_param418, buf390, buf409, 8192, 9, stream=raw_stream0)
            del buf390
            buf411 = reinterpret_tensor(buf405, (128, 64, 1), (64, 1, 1), 0); del buf405  # reuse
            # Topologically Sorted Source Nodes: [q_arange, q_indices, conv_out_layer_3, conv_out_layer_88, transpose_93, contiguous_22, conv_out_layer_90, conv_out_layer_91, transpose_94, conv_out_layer_92, conv_out_layer_93, conv_kernel_layer_33, conv_kernel_layer_34, conv_kernel_layer_35, conv_out_layer_94], Original ATen: [aten.add, aten.unsqueeze, aten.im2col, aten.addmm, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten.clone, aten.view, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf409, (128, 64, 9), (576, 9, 1), 0), buf410, out=buf411)
            del buf409
            del buf410
            buf412 = empty_strided_cuda((2, 32, 4, 64), (8192, 256, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_44, permute_11, context_layer_45, conv_out_layer_95, conv_out_11, context_layer_46], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_permute_view_11.run(buf399, buf411, buf412, 16384, stream=raw_stream0)
            del buf399
            del buf411
            buf413 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [context_layer_44, permute_11, context_layer_45, conv_out_layer_95, conv_out_11, context_layer_46, context_layer_47, hidden_states_89], Original ATen: [aten.view, aten.permute, aten.clone, aten.cat, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf412, (64, 256), (256, 1), 0), _frozen_param381, out=buf413)
            del buf412
            buf417 = reinterpret_tensor(buf413, (2, 32, 256), (8192, 256, 1), 0); del buf413  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, add_38, hidden_states_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf417, _frozen_param274, buf389, _frozen_param275, _frozen_param276, 64, 256, stream=raw_stream0)
            del buf389
            buf418 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf417, (64, 256), (256, 1), 0), _frozen_param382, out=buf418)
            buf419 = reinterpret_tensor(buf418, (2, 32, 1024), (32768, 1024, 1), 0); del buf418  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_13.run(buf419, _frozen_param278, 65536, stream=raw_stream0)
            buf420 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93, hidden_states_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf419, (64, 1024), (1024, 1), 0), _frozen_param383, out=buf420)
            del buf419
            buf424 = reinterpret_tensor(buf420, (2, 32, 256), (8192, 256, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, add_39, hidden_states_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf424, _frozen_param280, buf417, _frozen_param281, _frozen_param282, 64, 256, stream=raw_stream0)
            del buf417
        return (buf424, )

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
    _frozen_param285 = rand_strided((1, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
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
    arg285_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg285_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

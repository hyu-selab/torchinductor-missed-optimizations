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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (30522, 128) (128, 1) 797f23040bf0
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 797f23043ef0
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (128,) (1,) 797f23043e90
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f24095d30
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f240a1eb0
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f240a1970
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f23043530
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f2409e750
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2409cf50
_frozen_param21 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2409d310
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2409d8b0
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f27e58bf0
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2409c9b0
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2409c5f0
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f24096db0
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b0c50
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b0cb0
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b16d0
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b0b90
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1070
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f24096630
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b0e90
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1250
_frozen_param53 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b12b0
_frozen_param54 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b10d0
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1190
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1610
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1010
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b1430
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1850
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b18b0
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1670
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1790
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1c70
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b15b0
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b1a90
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1e50
_frozen_param85 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1eb0
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1cd0
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1d90
_frozen_param95 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2270
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b1c10
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b2090
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2450
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b24b0
_frozen_param102 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b22d0
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2390
_frozen_param111 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2870
_frozen_param112 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2210
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b2690
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2a50
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2ab0
_frozen_param118 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b28d0
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2990
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2e70
_frozen_param128 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2810
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b2c90
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3050
_frozen_param133 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b30b0
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2ed0
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2f90
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b33b0
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b2e10
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b3230
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3590
_frozen_param149 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b35f0
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3410
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b34d0
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b39b0
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3350
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b37d0
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3b90
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3bf0
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3a10
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3ad0
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3fb0
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3950
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f242b3dd0
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c1d0
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c230
_frozen_param182 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c050
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c110
_frozen_param191 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c5f0
_frozen_param192 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f242b3f50
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (1024,) (1,) 797f2414c410
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c7d0
_frozen_param197 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c830
_frozen_param198 = None  # device(type='cuda', index=0) torch.float32 (256,) (1,) 797f2414c650
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (2, 32, 128) (4096, 128, 1) 797ccc5bb250
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (1, 32, 128) (4096, 128, 1) 797ccd351450
_frozen_param203 = None  # device(type='cuda', index=0) torch.float32 (128, 256) (256, 1) 797ccd4076d0
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797ccc3765d0
_frozen_param277 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1450
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccd353850
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc5bbcd0
_frozen_param209 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc5bbe50
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc08d0
_frozen_param279 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1550
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc5bbed0
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3740d0
_frozen_param215 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3741d0
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1650
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1750
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc374250
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3743d0
_frozen_param221 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3744d0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc16d0
_frozen_param283 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1850
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc374550
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3746d0
_frozen_param227 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3747d0
_frozen_param284 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc17d0
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1950
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc374850
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3749d0
_frozen_param233 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc374ad0
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc18d0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1a50
_frozen_param237 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc374b50
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc374cd0
_frozen_param239 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc374dd0
_frozen_param288 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc19d0
_frozen_param289 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1b50
_frozen_param243 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc374e50
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc374fd0
_frozen_param245 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3750d0
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1ad0
_frozen_param291 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1c50
_frozen_param249 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc375150
_frozen_param250 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3752d0
_frozen_param251 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3753d0
_frozen_param292 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1bd0
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1d50
_frozen_param255 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc375450
_frozen_param256 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3755d0
_frozen_param257 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3756d0
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1cd0
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1e50
_frozen_param261 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc375750
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc3758d0
_frozen_param263 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc3759d0
_frozen_param296 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1dd0
_frozen_param297 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc1f50
_frozen_param267 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc375a50
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc375bd0
_frozen_param269 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc375cd0
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 797cc7fc1ed0
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (256, 768) (768, 1) 797cc7fc2050
_frozen_param273 = None  # device(type='cuda', index=0) torch.float32 (256, 256) (256, 1) 797ccc375d50
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (256, 1024) (1024, 1) 797ccc375ed0
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (1024, 256) (256, 1) 797ccc375fd0


# kernel path: /workspace/work/survey/cache/hk/chkd3xt4wdx2vuefla3wjf3rhkr7ci3cbvl3zys22nfitzkrkq6i.py
# Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1, embeddings_2], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   embeddings => add
#   embeddings_1 => add_1
#   embeddings_2 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   inputs_embeds => embedding
# Graph fragment:
#   %arg201_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg201_1]
#   %_frozen_param0 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param201 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param201]
#   %_frozen_param202 : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=_frozen_param202]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param3 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %_frozen_param4 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %embedding : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg201_1, 0), kwargs = {})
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
    tmp3 = tl.load(in_ptr2 + (r0_2 + 128*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_2 + 128*x0), xmask, eviction_policy='evict_last', other=0.0)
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


# kernel path: /workspace/work/survey/cache/ls/clsunmfhbl5xigs6uwpzfh2yl5kqmaiqrvahvohxbzl3ppqn2kv7.py
# Topologically Sorted Source Nodes: [linear_1, view, query_layer, linear_2, view_1, key_layer, linear_3, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => full_default
#   attention_mask_1 => expand_2
#   attn_output => _scaled_dot_product_efficient_attention, expand_3, full_default_2, full_default_3, where
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_5 => index
#   key_layer => permute_4
#   kv_indices => unsqueeze_8
#   linear_1 => view_3
#   linear_2 => view_6
#   linear_3 => view_9
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   query_layer => permute_2
#   result => full_default_1
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   value_layer => permute_6
#   view => view_4
#   view_1 => view_7
#   view_2 => view_10
# Graph fragment:
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_11, [256, 256, 256], 1), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 256][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_132, [2, 32, 256]), kwargs = {})
#   %view_4 : Tensor "f32[2, 32, 4, 64][24576, 768, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_3, [2, 32, -1, 64]), kwargs = {})
#   %permute_2 : Tensor "f32[2, 4, 32, 64][24576, 64, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_4, [0, 2, 1, 3]), kwargs = {})
#   %view_6 : Tensor "f32[2, 32, 256][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_133, [2, 32, 256]), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 4, 64][24576, 768, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_6, [2, 32, -1, 64]), kwargs = {})
#   %permute_4 : Tensor "f32[2, 4, 32, 64][24576, 64, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_7, [0, 2, 1, 3]), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 256][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_131, [2, 32, 256]), kwargs = {})
#   %view_10 : Tensor "f32[2, 32, 4, 64][24576, 768, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_9, [2, 32, -1, 64]), kwargs = {})
#   %permute_6 : Tensor "f32[2, 4, 32, 64][24576, 64, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1, 3]), kwargs = {})
#   %full_default_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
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
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_3, %full_default_2), kwargs = {})
#   %expand_3 : Tensor "f32[2, 4, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 4, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_2, %permute_4, %permute_6, %expand_3, False), kwargs = {scale: 0.125})
#   return %buf6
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


# kernel path: /workspace/work/survey/cache/27/c27dtfx6dw7txodwd7tngdnblcz52emqtkfshnbafxcmve6b3x43.py
# Topologically Sorted Source Nodes: [embedding_output, hidden_states, add_4, hidden_states_2], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_4 => add_6
#   embedding_output => view_1
#   hidden_states => add_tensor_35, view_14
#   hidden_states_2 => add_7, add_8, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %_frozen_param14 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %mm_default_35 : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %addmm : Tensor "f32[64, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %getitem_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf14 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf14]
#   %_frozen_param15 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %_frozen_param16 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=_frozen_param16]
#   %view_1 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 256]), kwargs = {})
#   %add_tensor_35 : Tensor "f32[64, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, %mm_default_35), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [2, 32, 256]), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_14, %view_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_6, %getitem_7), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg15_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 256][8192, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg16_1), kwargs = {})
#   return %getitem_7,%buf14,%add_8
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 265216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/jh/cjh2tano3ovfitl4a3v3rnah3ygn4urbu3ocp5bpec3xgwmwcmei.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_3 => add_tensor_34, view_16
#   hidden_states_4 => add_9, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %_frozen_param18 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %mm_default_34 : Tensor "f32[64, 1024][1024, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_tensor_34 : Tensor "f32[64, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mm_default_34), kwargs = {})
#   %view_16 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [2, 32, 1024]), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_16, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_16, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 1024][32768, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_9), kwargs = {})
#   return %mul_6
triton_poi_fused__unsafe_view_addmm_gelu_3 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 790528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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
        arg201_1, = args
        args.clear()
        assert_size_stride(arg201_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg201_1 = copy_if_misaligned(arg201_1)
            buf3 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1, embeddings_2], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_native_layer_norm_0.run(arg201_1, _frozen_param0, _frozen_param201, _frozen_param202, _frozen_param3, _frozen_param4, buf3, 64, 128, stream=raw_stream0)
            del arg201_1
            buf4 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1, embeddings_2, embedding_output], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param6, reinterpret_tensor(buf3, (64, 128), (128, 1), 0), _frozen_param203, alpha=1, beta=1, out=buf4)
            del buf3
            buf5 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embedding_output, linear_1], Original ATen: [aten._unsafe_view, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param276, buf4, _frozen_param277, alpha=1, beta=1, out=buf5)
            buf6 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_1, view, query_layer, linear_2, view_1, key_layer, linear_3, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf6, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [linear_1, view, query_layer, linear_2, view_1, key_layer, linear_3, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf5, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf5, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf5, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf6, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf5
            del buf6
            buf8 = buf7[0]
            assert_tensor_metadata(buf8, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf8, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf7
            buf12 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, hidden_states], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf8, (64, 256), (256, 1), 0), _frozen_param207, out=buf12)
            del buf8
            buf16 = reinterpret_tensor(buf12, (2, 32, 256), (8192, 256, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [embedding_output, hidden_states, add_4, hidden_states_2], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf16, _frozen_param14, buf4, _frozen_param15, _frozen_param16, 64, 256, stream=raw_stream0)
            del buf4
            buf17 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf16, (64, 256), (256, 1), 0), _frozen_param208, out=buf17)
            buf18 = reinterpret_tensor(buf17, (2, 32, 1024), (32768, 1024, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf18, _frozen_param18, 65536, stream=raw_stream0)
            buf19 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf18, (64, 1024), (1024, 1), 0), _frozen_param209, out=buf19)
            del buf18
            buf23 = reinterpret_tensor(buf19, (2, 32, 256), (8192, 256, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, add_5, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf23, _frozen_param20, buf16, _frozen_param21, _frozen_param22, 64, 256, stream=raw_stream0)
            buf24 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_7], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param278, reinterpret_tensor(buf23, (64, 256), (256, 1), 0), _frozen_param279, alpha=1, beta=1, out=buf24)
            buf25 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_7, view_3, query_layer_1, linear_8, view_4, key_layer_1, linear_9, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf25, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_7, view_3, query_layer_1, linear_8, view_4, key_layer_1, linear_9, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf26 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf24, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf24, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf24, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf25, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf24
            del buf25
            buf27 = buf26[0]
            assert_tensor_metadata(buf27, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf27, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf26
            buf31 = reinterpret_tensor(buf16, (64, 256), (256, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, hidden_states_8], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 256), (256, 1), 0), _frozen_param213, out=buf31)
            del buf27
            buf35 = reinterpret_tensor(buf31, (2, 32, 256), (8192, 256, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_6, hidden_states_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf35, _frozen_param30, buf23, _frozen_param31, _frozen_param32, 64, 256, stream=raw_stream0)
            del buf23
            buf36 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf35, (64, 256), (256, 1), 0), _frozen_param214, out=buf36)
            buf37 = reinterpret_tensor(buf36, (2, 32, 1024), (32768, 1024, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf37, _frozen_param34, 65536, stream=raw_stream0)
            buf38 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf37, (64, 1024), (1024, 1), 0), _frozen_param215, out=buf38)
            del buf37
            buf42 = reinterpret_tensor(buf38, (2, 32, 256), (8192, 256, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, add_7, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf42, _frozen_param36, buf35, _frozen_param37, _frozen_param38, 64, 256, stream=raw_stream0)
            buf43 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_13], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param280, reinterpret_tensor(buf42, (64, 256), (256, 1), 0), _frozen_param281, alpha=1, beta=1, out=buf43)
            buf44 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_13, view_6, query_layer_2, linear_14, view_7, key_layer_2, linear_15, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf44, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_13, view_6, query_layer_2, linear_14, view_7, key_layer_2, linear_15, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf45 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf43, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf43, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf43, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf44, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf43
            del buf44
            buf46 = buf45[0]
            assert_tensor_metadata(buf46, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf46, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf45
            buf50 = reinterpret_tensor(buf35, (64, 256), (256, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, hidden_states_16], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf46, (64, 256), (256, 1), 0), _frozen_param219, out=buf50)
            del buf46
            buf54 = reinterpret_tensor(buf50, (2, 32, 256), (8192, 256, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_8, hidden_states_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf54, _frozen_param46, buf42, _frozen_param47, _frozen_param48, 64, 256, stream=raw_stream0)
            del buf42
            buf55 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_19], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf54, (64, 256), (256, 1), 0), _frozen_param220, out=buf55)
            buf56 = reinterpret_tensor(buf55, (2, 32, 1024), (32768, 1024, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf56, _frozen_param50, 65536, stream=raw_stream0)
            buf57 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf56, (64, 1024), (1024, 1), 0), _frozen_param221, out=buf57)
            del buf56
            buf61 = reinterpret_tensor(buf57, (2, 32, 256), (8192, 256, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, add_9, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf61, _frozen_param52, buf54, _frozen_param53, _frozen_param54, 64, 256, stream=raw_stream0)
            buf62 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_19], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param282, reinterpret_tensor(buf61, (64, 256), (256, 1), 0), _frozen_param283, alpha=1, beta=1, out=buf62)
            buf63 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_19, view_9, query_layer_3, linear_20, view_10, key_layer_3, linear_21, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf63, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_19, view_9, query_layer_3, linear_20, view_10, key_layer_3, linear_21, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf64 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf62, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf62, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf62, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf63, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf62
            del buf63
            buf65 = buf64[0]
            assert_tensor_metadata(buf65, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf65, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf64
            buf69 = reinterpret_tensor(buf54, (64, 256), (256, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, hidden_states_24], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf65, (64, 256), (256, 1), 0), _frozen_param225, out=buf69)
            del buf65
            buf73 = reinterpret_tensor(buf69, (2, 32, 256), (8192, 256, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_10, hidden_states_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf73, _frozen_param62, buf61, _frozen_param63, _frozen_param64, 64, 256, stream=raw_stream0)
            del buf61
            buf74 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_27], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf73, (64, 256), (256, 1), 0), _frozen_param226, out=buf74)
            buf75 = reinterpret_tensor(buf74, (2, 32, 1024), (32768, 1024, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf75, _frozen_param66, 65536, stream=raw_stream0)
            buf76 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf75, (64, 1024), (1024, 1), 0), _frozen_param227, out=buf76)
            del buf75
            buf80 = reinterpret_tensor(buf76, (2, 32, 256), (8192, 256, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, add_11, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf80, _frozen_param68, buf73, _frozen_param69, _frozen_param70, 64, 256, stream=raw_stream0)
            buf81 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param284, reinterpret_tensor(buf80, (64, 256), (256, 1), 0), _frozen_param285, alpha=1, beta=1, out=buf81)
            buf82 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_25, view_12, query_layer_4, linear_26, view_13, key_layer_4, linear_27, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf82, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_25, view_12, query_layer_4, linear_26, view_13, key_layer_4, linear_27, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf83 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf81, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf81, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf81, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf82, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf81
            del buf82
            buf84 = buf83[0]
            assert_tensor_metadata(buf84, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf84, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf83
            buf88 = reinterpret_tensor(buf73, (64, 256), (256, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, hidden_states_32], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf84, (64, 256), (256, 1), 0), _frozen_param231, out=buf88)
            del buf84
            buf92 = reinterpret_tensor(buf88, (2, 32, 256), (8192, 256, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_12, hidden_states_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf92, _frozen_param78, buf80, _frozen_param79, _frozen_param80, 64, 256, stream=raw_stream0)
            del buf80
            buf93 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_35], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf92, (64, 256), (256, 1), 0), _frozen_param232, out=buf93)
            buf94 = reinterpret_tensor(buf93, (2, 32, 1024), (32768, 1024, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf94, _frozen_param82, 65536, stream=raw_stream0)
            buf95 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf94, (64, 1024), (1024, 1), 0), _frozen_param233, out=buf95)
            del buf94
            buf99 = reinterpret_tensor(buf95, (2, 32, 256), (8192, 256, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, add_13, hidden_states_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf99, _frozen_param84, buf92, _frozen_param85, _frozen_param86, 64, 256, stream=raw_stream0)
            buf100 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_31], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param286, reinterpret_tensor(buf99, (64, 256), (256, 1), 0), _frozen_param287, alpha=1, beta=1, out=buf100)
            buf101 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_31, view_15, query_layer_5, linear_32, view_16, key_layer_5, linear_33, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf101, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_31, view_15, query_layer_5, linear_32, view_16, key_layer_5, linear_33, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf102 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf100, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf100, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf100, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf101, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf100
            del buf101
            buf103 = buf102[0]
            assert_tensor_metadata(buf103, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf103, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf102
            buf107 = reinterpret_tensor(buf92, (64, 256), (256, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, hidden_states_40], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 256), (256, 1), 0), _frozen_param237, out=buf107)
            del buf103
            buf111 = reinterpret_tensor(buf107, (2, 32, 256), (8192, 256, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_14, hidden_states_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf111, _frozen_param94, buf99, _frozen_param95, _frozen_param96, 64, 256, stream=raw_stream0)
            del buf99
            buf112 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_43], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf111, (64, 256), (256, 1), 0), _frozen_param238, out=buf112)
            buf113 = reinterpret_tensor(buf112, (2, 32, 1024), (32768, 1024, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf113, _frozen_param98, 65536, stream=raw_stream0)
            buf114 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf113, (64, 1024), (1024, 1), 0), _frozen_param239, out=buf114)
            del buf113
            buf118 = reinterpret_tensor(buf114, (2, 32, 256), (8192, 256, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, add_15, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf118, _frozen_param100, buf111, _frozen_param101, _frozen_param102, 64, 256, stream=raw_stream0)
            buf119 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_37], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param288, reinterpret_tensor(buf118, (64, 256), (256, 1), 0), _frozen_param289, alpha=1, beta=1, out=buf119)
            buf120 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_37, view_18, query_layer_6, linear_38, view_19, key_layer_6, linear_39, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf120, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_37, view_18, query_layer_6, linear_38, view_19, key_layer_6, linear_39, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf121 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf119, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf119, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf119, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf120, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf119
            del buf120
            buf122 = buf121[0]
            assert_tensor_metadata(buf122, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf122, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf121
            buf126 = reinterpret_tensor(buf111, (64, 256), (256, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, hidden_states_48], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf122, (64, 256), (256, 1), 0), _frozen_param243, out=buf126)
            del buf122
            buf130 = reinterpret_tensor(buf126, (2, 32, 256), (8192, 256, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_16, hidden_states_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf130, _frozen_param110, buf118, _frozen_param111, _frozen_param112, 64, 256, stream=raw_stream0)
            del buf118
            buf131 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_51], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf130, (64, 256), (256, 1), 0), _frozen_param244, out=buf131)
            buf132 = reinterpret_tensor(buf131, (2, 32, 1024), (32768, 1024, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf132, _frozen_param114, 65536, stream=raw_stream0)
            buf133 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf132, (64, 1024), (1024, 1), 0), _frozen_param245, out=buf133)
            del buf132
            buf137 = reinterpret_tensor(buf133, (2, 32, 256), (8192, 256, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, add_17, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf137, _frozen_param116, buf130, _frozen_param117, _frozen_param118, 64, 256, stream=raw_stream0)
            buf138 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_43], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param290, reinterpret_tensor(buf137, (64, 256), (256, 1), 0), _frozen_param291, alpha=1, beta=1, out=buf138)
            buf139 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_43, view_21, query_layer_7, linear_44, view_22, key_layer_7, linear_45, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf139, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_43, view_21, query_layer_7, linear_44, view_22, key_layer_7, linear_45, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf140 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf138, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf138, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf138, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf139, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf138
            del buf139
            buf141 = buf140[0]
            assert_tensor_metadata(buf141, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf141, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf140
            buf145 = reinterpret_tensor(buf130, (64, 256), (256, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, hidden_states_56], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf141, (64, 256), (256, 1), 0), _frozen_param249, out=buf145)
            del buf141
            buf149 = reinterpret_tensor(buf145, (2, 32, 256), (8192, 256, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_18, hidden_states_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf149, _frozen_param126, buf137, _frozen_param127, _frozen_param128, 64, 256, stream=raw_stream0)
            del buf137
            buf150 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_59], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (64, 256), (256, 1), 0), _frozen_param250, out=buf150)
            buf151 = reinterpret_tensor(buf150, (2, 32, 1024), (32768, 1024, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf151, _frozen_param130, 65536, stream=raw_stream0)
            buf152 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf151, (64, 1024), (1024, 1), 0), _frozen_param251, out=buf152)
            del buf151
            buf156 = reinterpret_tensor(buf152, (2, 32, 256), (8192, 256, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, add_19, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf156, _frozen_param132, buf149, _frozen_param133, _frozen_param134, 64, 256, stream=raw_stream0)
            buf157 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_49], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param292, reinterpret_tensor(buf156, (64, 256), (256, 1), 0), _frozen_param293, alpha=1, beta=1, out=buf157)
            buf158 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_49, view_24, query_layer_8, linear_50, view_25, key_layer_8, linear_51, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf158, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_49, view_24, query_layer_8, linear_50, view_25, key_layer_8, linear_51, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf159 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf157, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf157, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf157, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf158, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf157
            del buf158
            buf160 = buf159[0]
            assert_tensor_metadata(buf160, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf160, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf159
            buf164 = reinterpret_tensor(buf149, (64, 256), (256, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, hidden_states_64], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf160, (64, 256), (256, 1), 0), _frozen_param255, out=buf164)
            del buf160
            buf168 = reinterpret_tensor(buf164, (2, 32, 256), (8192, 256, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_20, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf168, _frozen_param142, buf156, _frozen_param143, _frozen_param144, 64, 256, stream=raw_stream0)
            del buf156
            buf169 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_67], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf168, (64, 256), (256, 1), 0), _frozen_param256, out=buf169)
            buf170 = reinterpret_tensor(buf169, (2, 32, 1024), (32768, 1024, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf170, _frozen_param146, 65536, stream=raw_stream0)
            buf171 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf170, (64, 1024), (1024, 1), 0), _frozen_param257, out=buf171)
            del buf170
            buf175 = reinterpret_tensor(buf171, (2, 32, 256), (8192, 256, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, add_21, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf175, _frozen_param148, buf168, _frozen_param149, _frozen_param150, 64, 256, stream=raw_stream0)
            buf176 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_55], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param294, reinterpret_tensor(buf175, (64, 256), (256, 1), 0), _frozen_param295, alpha=1, beta=1, out=buf176)
            buf177 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_55, view_27, query_layer_9, linear_56, view_28, key_layer_9, linear_57, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf177, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_55, view_27, query_layer_9, linear_56, view_28, key_layer_9, linear_57, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf178 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf176, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf176, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf176, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf177, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf176
            del buf177
            buf179 = buf178[0]
            assert_tensor_metadata(buf179, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf179, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf178
            buf183 = reinterpret_tensor(buf168, (64, 256), (256, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, hidden_states_72], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf179, (64, 256), (256, 1), 0), _frozen_param261, out=buf183)
            del buf179
            buf187 = reinterpret_tensor(buf183, (2, 32, 256), (8192, 256, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_22, hidden_states_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf187, _frozen_param158, buf175, _frozen_param159, _frozen_param160, 64, 256, stream=raw_stream0)
            del buf175
            buf188 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_75], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf187, (64, 256), (256, 1), 0), _frozen_param262, out=buf188)
            buf189 = reinterpret_tensor(buf188, (2, 32, 1024), (32768, 1024, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf189, _frozen_param162, 65536, stream=raw_stream0)
            buf190 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf189, (64, 1024), (1024, 1), 0), _frozen_param263, out=buf190)
            del buf189
            buf194 = reinterpret_tensor(buf190, (2, 32, 256), (8192, 256, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, add_23, hidden_states_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf194, _frozen_param164, buf187, _frozen_param165, _frozen_param166, 64, 256, stream=raw_stream0)
            buf195 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_61], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param296, reinterpret_tensor(buf194, (64, 256), (256, 1), 0), _frozen_param297, alpha=1, beta=1, out=buf195)
            buf196 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_61, view_30, query_layer_10, linear_62, view_31, key_layer_10, linear_63, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf196, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_61, view_30, query_layer_10, linear_62, view_31, key_layer_10, linear_63, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf197 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf195, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf195, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf195, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf196, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf195
            del buf196
            buf198 = buf197[0]
            assert_tensor_metadata(buf198, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf198, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf197
            buf202 = reinterpret_tensor(buf187, (64, 256), (256, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, hidden_states_80], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf198, (64, 256), (256, 1), 0), _frozen_param267, out=buf202)
            del buf198
            buf206 = reinterpret_tensor(buf202, (2, 32, 256), (8192, 256, 1), 0); del buf202  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_24, hidden_states_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf206, _frozen_param174, buf194, _frozen_param175, _frozen_param176, 64, 256, stream=raw_stream0)
            del buf194
            buf207 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_83], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf206, (64, 256), (256, 1), 0), _frozen_param268, out=buf207)
            buf208 = reinterpret_tensor(buf207, (2, 32, 1024), (32768, 1024, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf208, _frozen_param178, 65536, stream=raw_stream0)
            buf209 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf208, (64, 1024), (1024, 1), 0), _frozen_param269, out=buf209)
            del buf208
            buf213 = reinterpret_tensor(buf209, (2, 32, 256), (8192, 256, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, add_25, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf213, _frozen_param180, buf206, _frozen_param181, _frozen_param182, 64, 256, stream=raw_stream0)
            buf214 = empty_strided_cuda((64, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_67], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param298, reinterpret_tensor(buf213, (64, 256), (256, 1), 0), _frozen_param299, alpha=1, beta=1, out=buf214)
            buf215 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_67, view_33, query_layer_11, linear_68, view_34, key_layer_11, linear_69, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf215, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_67, view_33, query_layer_11, linear_68, view_34, key_layer_11, linear_69, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf216 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf214, (2, 4, 32, 64), (24576, 64, 768, 1), 256), reinterpret_tensor(buf214, (2, 4, 32, 64), (24576, 64, 768, 1), 512), reinterpret_tensor(buf214, (2, 4, 32, 64), (24576, 64, 768, 1), 0), reinterpret_tensor(buf215, (2, 4, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf214
            del buf215
            buf217 = buf216[0]
            assert_tensor_metadata(buf217, (2, 4, 32, 64), (8192, 64, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf217, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf216
            buf221 = reinterpret_tensor(buf206, (64, 256), (256, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, hidden_states_88], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf217, (64, 256), (256, 1), 0), _frozen_param273, out=buf221)
            del buf217
            buf225 = reinterpret_tensor(buf221, (2, 32, 256), (8192, 256, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_26, hidden_states_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf225, _frozen_param190, buf213, _frozen_param191, _frozen_param192, 64, 256, stream=raw_stream0)
            del buf213
            buf226 = empty_strided_cuda((64, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_91], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf225, (64, 256), (256, 1), 0), _frozen_param274, out=buf226)
            buf227 = reinterpret_tensor(buf226, (2, 32, 1024), (32768, 1024, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf227, _frozen_param194, 65536, stream=raw_stream0)
            buf228 = empty_strided_cuda((64, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf227, (64, 1024), (1024, 1), 0), _frozen_param275, out=buf228)
            del buf227
            buf232 = reinterpret_tensor(buf228, (2, 32, 256), (8192, 256, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, add_27, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf232, _frozen_param196, buf225, _frozen_param197, _frozen_param198, 64, 256, stream=raw_stream0)
            del buf225
        return (buf232, )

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
    global _frozen_param14
    _frozen_param14 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param21
    _frozen_param21 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param53
    _frozen_param53 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param54
    _frozen_param54 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param85
    _frozen_param85 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param86
    _frozen_param86 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param95
    _frozen_param95 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param102
    _frozen_param102 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param111
    _frozen_param111 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param112
    _frozen_param112 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param117
    _frozen_param117 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param118
    _frozen_param118 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param128
    _frozen_param128 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param133
    _frozen_param133 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param134
    _frozen_param134 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param143
    _frozen_param143 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param149
    _frozen_param149 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param165
    _frozen_param165 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param175
    _frozen_param175 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param181
    _frozen_param181 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param182
    _frozen_param182 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param191
    _frozen_param191 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param192
    _frozen_param192 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param197
    _frozen_param197 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param198
    _frozen_param198 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param201
    _frozen_param201 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((1, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param203
    _frozen_param203 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param277
    _frozen_param277 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param207
    _frozen_param207 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param209
    _frozen_param209 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param279
    _frozen_param279 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param213
    _frozen_param213 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param215
    _frozen_param215 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param281
    _frozen_param281 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param219
    _frozen_param219 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param221
    _frozen_param221 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param283
    _frozen_param283 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param225
    _frozen_param225 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param227
    _frozen_param227 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param284
    _frozen_param284 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param285
    _frozen_param285 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param233
    _frozen_param233 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param287
    _frozen_param287 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param237
    _frozen_param237 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param239
    _frozen_param239 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param288
    _frozen_param288 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param289
    _frozen_param289 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param243
    _frozen_param243 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param245
    _frozen_param245 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param291
    _frozen_param291 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param249
    _frozen_param249 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param250
    _frozen_param250 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param251
    _frozen_param251 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param292
    _frozen_param292 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param255
    _frozen_param255 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param256
    _frozen_param256 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param257
    _frozen_param257 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param261
    _frozen_param261 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param263
    _frozen_param263 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param296
    _frozen_param296 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param297
    _frozen_param297 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param267
    _frozen_param267 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param269
    _frozen_param269 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((256, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param273
    _frozen_param273 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param275
    _frozen_param275 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg201_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

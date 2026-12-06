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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (250037, 384) (384, 1) 7fa01ebdfdd0
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdecf0
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa007c1adb0
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdccb0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebddd90
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdfc50
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01ebdfd10
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdfa10
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdfad0
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdfb30
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa032943fb0
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdf890
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdf590
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01ebdd490
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc59d0
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc4e90
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa0329a3cb0
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa022951070
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5250
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ebdf7d0
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc5070
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5430
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5490
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc52b0
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5370
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5850
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc51f0
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc5670
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5a90
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5af0
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc58b0
_frozen_param76 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5970
_frozen_param77 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5eb0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc57f0
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc5cd0
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6090
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc60f0
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5f10
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5fd0
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc64b0
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc5e50
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc62d0
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6690
_frozen_param99 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc66f0
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6510
_frozen_param108 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc65d0
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6ab0
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6450
_frozen_param112 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc68d0
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6c90
_frozen_param115 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6cf0
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6b10
_frozen_param124 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6bd0
_frozen_param125 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc70b0
_frozen_param126 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc6a50
_frozen_param128 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc6ed0
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7290
_frozen_param131 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc72f0
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7110
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc71d0
_frozen_param141 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc76b0
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7050
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc74d0
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7890
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc78f0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7710
_frozen_param156 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc77d0
_frozen_param157 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7c50
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7650
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01edc7ad0
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7e30
_frozen_param163 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7e90
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7cb0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01edc7d70
_frozen_param173 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60290
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa032943d10
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01ec600b0
_frozen_param178 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60470
_frozen_param179 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec604d0
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec602f0
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec603b0
_frozen_param189 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60890
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60230
_frozen_param192 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7fa01ec606b0
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60a70
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec60ad0
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (384,) (1,) 7fa01ec608f0
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (2, 32, 384) (12288, 384, 1) 7f9da1705550
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (1, 32, 384) (12288, 384, 1) 7f9da17050d0
_frozen_param275 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11a4650
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d6cd0
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1704dd0
_frozen_param207 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17055d0
_frozen_param208 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17056d0
_frozen_param277 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d68d0
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d6ed0
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1705750
_frozen_param213 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17058d0
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17059d0
_frozen_param279 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d6f50
_frozen_param280 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7050
_frozen_param218 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1705a50
_frozen_param219 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da1705bd0
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da1705cd0
_frozen_param281 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d6fd0
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7150
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1705d50
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da1705ed0
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da1705fd0
_frozen_param283 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d70d0
_frozen_param284 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7250
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706050
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17061d0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17062d0
_frozen_param285 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d71d0
_frozen_param286 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7350
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706350
_frozen_param237 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17064d0
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17065d0
_frozen_param287 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d72d0
_frozen_param288 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7450
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706650
_frozen_param243 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17067d0
_frozen_param244 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17068d0
_frozen_param289 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d73d0
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7550
_frozen_param248 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706950
_frozen_param249 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da1706ad0
_frozen_param250 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da1706bd0
_frozen_param291 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d74d0
_frozen_param292 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7650
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706c50
_frozen_param255 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da1706dd0
_frozen_param256 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da1706ed0
_frozen_param293 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d75d0
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7750
_frozen_param260 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1706f50
_frozen_param261 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17070d0
_frozen_param262 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17071d0
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d76d0
_frozen_param296 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7850
_frozen_param266 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1707250
_frozen_param267 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17073d0
_frozen_param268 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17074d0
_frozen_param297 = None  # device(type='cuda', index=0) torch.float32 (1152,) (1,) 7f9da11d77d0
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (384, 1152) (1152, 1) 7f9da11d7950
_frozen_param272 = None  # device(type='cuda', index=0) torch.float32 (384, 384) (1, 384) 7f9da1707550
_frozen_param273 = None  # device(type='cuda', index=0) torch.float32 (384, 1536) (1, 384) 7f9da17076d0
_frozen_param274 = None  # device(type='cuda', index=0) torch.float32 (1536, 384) (1, 1536) 7f9da17077d0


# kernel path: /workspace/work/survey/cache/al/cal37huur2ieqlccqx2gmxcbb64vnpdsw56nxq5pqicfxby6bbth.py
# Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1, embeddings_2], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   embeddings => add
#   embeddings_1 => add_1
#   embeddings_2 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   inputs_embeds => embedding
# Graph fragment:
#   %arg201_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg201_1]
#   %_frozen_param0 : Tensor "f32[250037, 384][384, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param201 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0" = PlaceHolder[target=_frozen_param201]
#   %_frozen_param202 : Tensor "f32[1, 32, 384][12288, 384, 1]cuda:0" = PlaceHolder[target=_frozen_param202]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param3 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %_frozen_param4 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param4]
#   %embedding : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg201_1, 0), kwargs = {})
#   %add : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   return %getitem_1,%buf1,%add_3
triton_per_fused_add_embedding_native_layer_norm_0 = async_compile.triton('triton_per_fused_add_embedding_native_layer_norm_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 347136}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    x3 = xindex
    r0_2 = r0_index
    x0 = (xindex % 32)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_2 + 384*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr5 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 250037)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 250037")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 384*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 384.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-12, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr2 + (r0_2 + 384*x3), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ls/clsunmfhbl5xigs6uwpzfh2yl5kqmaiqrvahvohxbzl3ppqn2kv7.py
# Topologically Sorted Source Nodes: [linear, view, query_layer, linear_1, view_1, key_layer, linear_2, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => full_default
#   attention_mask_1 => expand_2
#   attn_output => _scaled_dot_product_efficient_attention, expand_3, full_default_2, full_default_3, where
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_5 => index
#   key_layer => permute_3
#   kv_indices => unsqueeze_8
#   linear => view_1
#   linear_1 => view_4
#   linear_2 => view_7
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   query_layer => permute_1
#   result => full_default_1
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   value_layer => permute_5
#   view => view_2
#   view_1 => view_5
#   view_2 => view_8
# Graph fragment:
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%addmm_default_11, [384, 384, 384], 1), kwargs = {})
#   %view_1 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_132, [2, 32, 384]), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 12, 32][36864, 1152, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [2, 32, -1, 32]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 12, 32, 32][36864, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_2, [0, 2, 1, 3]), kwargs = {})
#   %view_4 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_133, [2, 32, 384]), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 12, 32][36864, 1152, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [2, 32, -1, 32]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 12, 32, 32][36864, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 2, 1, 3]), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 384][36864, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_131, [2, 32, 384]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 12, 32][36864, 1152, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 32, -1, 32]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 12, 32, 32][36864, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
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
#   %expand_3 : Tensor "f32[2, 12, 32, 32][1024, 0, 32, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 12, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_1, %permute_3, %permute_5, %expand_3, False), kwargs = {scale: 0.1767766952966369})
#   return %buf5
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


# kernel path: /workspace/work/survey/cache/rk/crkrepaotjyw6ox7ugrjihwnvk5ffcro7jyv3uqswlyckcfy4vpr.py
# Topologically Sorted Source Nodes: [hidden_states, add_4, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_4 => add_6
#   hidden_states => add_tensor_35, view_12
#   hidden_states_2 => add_7, add_8, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %_frozen_param12 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %mm_default_35 : Tensor "f32[64, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %add_3 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0" = PlaceHolder[target=add_3]
#   %getitem_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf13 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf13]
#   %_frozen_param13 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %_frozen_param14 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %add_tensor_35 : Tensor "f32[64, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_35), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [2, 32, 384]), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %add_3), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_6, %getitem_7), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg13_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 384][12288, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg14_1), kwargs = {})
#   return %getitem_7,%buf13,%add_8
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 397824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp23 = tl.full([1, 1], 1e-12, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 384*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6s/c6s7lnmycuasguwccp2jrk6mgbvqkwuqyxcyukaxhr2h4iqnrb7d.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_3 => add_tensor_34, view_14
#   hidden_states_4 => add_9, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %_frozen_param16 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=_frozen_param16]
#   %mm_default_34 : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_tensor_34 : Tensor "f32[64, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_34), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [2, 32, 1536]), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_9), kwargs = {})
#   return %mul_6
triton_poi_fused__unsafe_view_addmm_gelu_3 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1185792}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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
        arg201_1, = args
        args.clear()
        assert_size_stride(arg201_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg201_1 = copy_if_misaligned(arg201_1)
            buf3 = empty_strided_cuda((2, 32, 384), (12288, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, embeddings, embeddings_1, embeddings_2], Original ATen: [aten.embedding, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_native_layer_norm_0.run(arg201_1, _frozen_param0, _frozen_param201, _frozen_param202, _frozen_param3, _frozen_param4, buf3, 64, 384, stream=raw_stream0)
            del arg201_1
            buf4 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param275, reinterpret_tensor(buf3, (64, 384), (384, 1), 0), _frozen_param276, alpha=1, beta=1, out=buf4)
            buf5 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, query_layer, linear_1, view_1, key_layer, linear_2, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf5, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [linear, view, query_layer, linear_1, view_1, key_layer, linear_2, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf4, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf4, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf4, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf5, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf4
            del buf5
            buf7 = buf6[0]
            assert_tensor_metadata(buf7, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf7, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf6
            buf11 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, hidden_states], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf7, (64, 384), (384, 1), 0), _frozen_param206, out=buf11)
            del buf7
            buf15 = reinterpret_tensor(buf11, (2, 32, 384), (12288, 384, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, add_4, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf15, _frozen_param12, buf3, _frozen_param13, _frozen_param14, 64, 384, stream=raw_stream0)
            del buf3
            buf16 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf15, (64, 384), (384, 1), 0), _frozen_param207, out=buf16)
            buf17 = reinterpret_tensor(buf16, (2, 32, 1536), (49152, 1536, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf17, _frozen_param16, 98304, stream=raw_stream0)
            buf18 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf17, (64, 1536), (1536, 1), 0), _frozen_param208, out=buf18)
            del buf17
            buf22 = reinterpret_tensor(buf18, (2, 32, 384), (12288, 384, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, add_5, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf22, _frozen_param18, buf15, _frozen_param19, _frozen_param20, 64, 384, stream=raw_stream0)
            buf23 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param277, reinterpret_tensor(buf22, (64, 384), (384, 1), 0), _frozen_param278, alpha=1, beta=1, out=buf23)
            buf24 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_6, view_3, query_layer_1, linear_7, view_4, key_layer_1, linear_8, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf24, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_6, view_3, query_layer_1, linear_7, view_4, key_layer_1, linear_8, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf25 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf23, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf23, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf23, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf24, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf23
            del buf24
            buf26 = buf25[0]
            assert_tensor_metadata(buf26, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf26, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf25
            buf30 = reinterpret_tensor(buf15, (64, 384), (384, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, hidden_states_8], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf26, (64, 384), (384, 1), 0), _frozen_param212, out=buf30)
            del buf26
            buf34 = reinterpret_tensor(buf30, (2, 32, 384), (12288, 384, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, add_6, hidden_states_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf34, _frozen_param28, buf22, _frozen_param29, _frozen_param30, 64, 384, stream=raw_stream0)
            del buf22
            buf35 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf34, (64, 384), (384, 1), 0), _frozen_param213, out=buf35)
            buf36 = reinterpret_tensor(buf35, (2, 32, 1536), (49152, 1536, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf36, _frozen_param32, 98304, stream=raw_stream0)
            buf37 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf36, (64, 1536), (1536, 1), 0), _frozen_param214, out=buf37)
            del buf36
            buf41 = reinterpret_tensor(buf37, (2, 32, 384), (12288, 384, 1), 0); del buf37  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, add_7, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf41, _frozen_param34, buf34, _frozen_param35, _frozen_param36, 64, 384, stream=raw_stream0)
            buf42 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param279, reinterpret_tensor(buf41, (64, 384), (384, 1), 0), _frozen_param280, alpha=1, beta=1, out=buf42)
            buf43 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_12, view_6, query_layer_2, linear_13, view_7, key_layer_2, linear_14, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf43, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_12, view_6, query_layer_2, linear_13, view_7, key_layer_2, linear_14, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf44 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf42, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf42, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf42, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf43, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf42
            del buf43
            buf45 = buf44[0]
            assert_tensor_metadata(buf45, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf45, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf44
            buf49 = reinterpret_tensor(buf34, (64, 384), (384, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, hidden_states_16], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf45, (64, 384), (384, 1), 0), _frozen_param218, out=buf49)
            del buf45
            buf53 = reinterpret_tensor(buf49, (2, 32, 384), (12288, 384, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, add_8, hidden_states_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf53, _frozen_param44, buf41, _frozen_param45, _frozen_param46, 64, 384, stream=raw_stream0)
            del buf41
            buf54 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_19], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf53, (64, 384), (384, 1), 0), _frozen_param219, out=buf54)
            buf55 = reinterpret_tensor(buf54, (2, 32, 1536), (49152, 1536, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf55, _frozen_param48, 98304, stream=raw_stream0)
            buf56 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf55, (64, 1536), (1536, 1), 0), _frozen_param220, out=buf56)
            del buf55
            buf60 = reinterpret_tensor(buf56, (2, 32, 384), (12288, 384, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, add_9, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf60, _frozen_param50, buf53, _frozen_param51, _frozen_param52, 64, 384, stream=raw_stream0)
            buf61 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param281, reinterpret_tensor(buf60, (64, 384), (384, 1), 0), _frozen_param282, alpha=1, beta=1, out=buf61)
            buf62 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_18, view_9, query_layer_3, linear_19, view_10, key_layer_3, linear_20, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf62, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_18, view_9, query_layer_3, linear_19, view_10, key_layer_3, linear_20, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf63 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf61, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf61, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf61, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf62, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf61
            del buf62
            buf64 = buf63[0]
            assert_tensor_metadata(buf64, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf64, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf63
            buf68 = reinterpret_tensor(buf53, (64, 384), (384, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, hidden_states_24], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf64, (64, 384), (384, 1), 0), _frozen_param224, out=buf68)
            del buf64
            buf72 = reinterpret_tensor(buf68, (2, 32, 384), (12288, 384, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, add_10, hidden_states_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf72, _frozen_param60, buf60, _frozen_param61, _frozen_param62, 64, 384, stream=raw_stream0)
            del buf60
            buf73 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_27], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf72, (64, 384), (384, 1), 0), _frozen_param225, out=buf73)
            buf74 = reinterpret_tensor(buf73, (2, 32, 1536), (49152, 1536, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf74, _frozen_param64, 98304, stream=raw_stream0)
            buf75 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf74, (64, 1536), (1536, 1), 0), _frozen_param226, out=buf75)
            del buf74
            buf79 = reinterpret_tensor(buf75, (2, 32, 384), (12288, 384, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_29, add_11, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf79, _frozen_param66, buf72, _frozen_param67, _frozen_param68, 64, 384, stream=raw_stream0)
            buf80 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param283, reinterpret_tensor(buf79, (64, 384), (384, 1), 0), _frozen_param284, alpha=1, beta=1, out=buf80)
            buf81 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_24, view_12, query_layer_4, linear_25, view_13, key_layer_4, linear_26, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf81, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_24, view_12, query_layer_4, linear_25, view_13, key_layer_4, linear_26, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf82 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf80, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf80, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf80, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf81, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf80
            del buf81
            buf83 = buf82[0]
            assert_tensor_metadata(buf83, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf83, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf82
            buf87 = reinterpret_tensor(buf72, (64, 384), (384, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, hidden_states_32], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf83, (64, 384), (384, 1), 0), _frozen_param230, out=buf87)
            del buf83
            buf91 = reinterpret_tensor(buf87, (2, 32, 384), (12288, 384, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, add_12, hidden_states_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf91, _frozen_param76, buf79, _frozen_param77, _frozen_param78, 64, 384, stream=raw_stream0)
            del buf79
            buf92 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_35], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf91, (64, 384), (384, 1), 0), _frozen_param231, out=buf92)
            buf93 = reinterpret_tensor(buf92, (2, 32, 1536), (49152, 1536, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf93, _frozen_param80, 98304, stream=raw_stream0)
            buf94 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_35, hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf93, (64, 1536), (1536, 1), 0), _frozen_param232, out=buf94)
            del buf93
            buf98 = reinterpret_tensor(buf94, (2, 32, 384), (12288, 384, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_37, add_13, hidden_states_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf98, _frozen_param82, buf91, _frozen_param83, _frozen_param84, 64, 384, stream=raw_stream0)
            buf99 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_30], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param285, reinterpret_tensor(buf98, (64, 384), (384, 1), 0), _frozen_param286, alpha=1, beta=1, out=buf99)
            buf100 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_30, view_15, query_layer_5, linear_31, view_16, key_layer_5, linear_32, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf100, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_30, view_15, query_layer_5, linear_31, view_16, key_layer_5, linear_32, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf101 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf99, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf99, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf99, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf100, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf100
            del buf99
            buf102 = buf101[0]
            assert_tensor_metadata(buf102, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf102, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf101
            buf106 = reinterpret_tensor(buf91, (64, 384), (384, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, hidden_states_40], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf102, (64, 384), (384, 1), 0), _frozen_param236, out=buf106)
            del buf102
            buf110 = reinterpret_tensor(buf106, (2, 32, 384), (12288, 384, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, add_14, hidden_states_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf110, _frozen_param92, buf98, _frozen_param93, _frozen_param94, 64, 384, stream=raw_stream0)
            del buf98
            buf111 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_43], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf110, (64, 384), (384, 1), 0), _frozen_param237, out=buf111)
            buf112 = reinterpret_tensor(buf111, (2, 32, 1536), (49152, 1536, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf112, _frozen_param96, 98304, stream=raw_stream0)
            buf113 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf112, (64, 1536), (1536, 1), 0), _frozen_param238, out=buf113)
            del buf112
            buf117 = reinterpret_tensor(buf113, (2, 32, 384), (12288, 384, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_45, add_15, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf117, _frozen_param98, buf110, _frozen_param99, _frozen_param100, 64, 384, stream=raw_stream0)
            buf118 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param287, reinterpret_tensor(buf117, (64, 384), (384, 1), 0), _frozen_param288, alpha=1, beta=1, out=buf118)
            buf119 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_36, view_18, query_layer_6, linear_37, view_19, key_layer_6, linear_38, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf119, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_36, view_18, query_layer_6, linear_37, view_19, key_layer_6, linear_38, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf120 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf118, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf118, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf118, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf119, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf118
            del buf119
            buf121 = buf120[0]
            assert_tensor_metadata(buf121, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf121, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf120
            buf125 = reinterpret_tensor(buf110, (64, 384), (384, 1), 0); del buf110  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, hidden_states_48], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf121, (64, 384), (384, 1), 0), _frozen_param242, out=buf125)
            del buf121
            buf129 = reinterpret_tensor(buf125, (2, 32, 384), (12288, 384, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, add_16, hidden_states_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf129, _frozen_param108, buf117, _frozen_param109, _frozen_param110, 64, 384, stream=raw_stream0)
            del buf117
            buf130 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_51], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf129, (64, 384), (384, 1), 0), _frozen_param243, out=buf130)
            buf131 = reinterpret_tensor(buf130, (2, 32, 1536), (49152, 1536, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf131, _frozen_param112, 98304, stream=raw_stream0)
            buf132 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_51, hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf131, (64, 1536), (1536, 1), 0), _frozen_param244, out=buf132)
            del buf131
            buf136 = reinterpret_tensor(buf132, (2, 32, 384), (12288, 384, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_53, add_17, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf136, _frozen_param114, buf129, _frozen_param115, _frozen_param116, 64, 384, stream=raw_stream0)
            buf137 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_42], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param289, reinterpret_tensor(buf136, (64, 384), (384, 1), 0), _frozen_param290, alpha=1, beta=1, out=buf137)
            buf138 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_42, view_21, query_layer_7, linear_43, view_22, key_layer_7, linear_44, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf138, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_42, view_21, query_layer_7, linear_43, view_22, key_layer_7, linear_44, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf139 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf137, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf137, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf137, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf138, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf137
            del buf138
            buf140 = buf139[0]
            assert_tensor_metadata(buf140, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf140, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf139
            buf144 = reinterpret_tensor(buf129, (64, 384), (384, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, hidden_states_56], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf140, (64, 384), (384, 1), 0), _frozen_param248, out=buf144)
            del buf140
            buf148 = reinterpret_tensor(buf144, (2, 32, 384), (12288, 384, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, add_18, hidden_states_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf148, _frozen_param124, buf136, _frozen_param125, _frozen_param126, 64, 384, stream=raw_stream0)
            del buf136
            buf149 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_59], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf148, (64, 384), (384, 1), 0), _frozen_param249, out=buf149)
            buf150 = reinterpret_tensor(buf149, (2, 32, 1536), (49152, 1536, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf150, _frozen_param128, 98304, stream=raw_stream0)
            buf151 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf150, (64, 1536), (1536, 1), 0), _frozen_param250, out=buf151)
            del buf150
            buf155 = reinterpret_tensor(buf151, (2, 32, 384), (12288, 384, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_61, add_19, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf155, _frozen_param130, buf148, _frozen_param131, _frozen_param132, 64, 384, stream=raw_stream0)
            buf156 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_48], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param291, reinterpret_tensor(buf155, (64, 384), (384, 1), 0), _frozen_param292, alpha=1, beta=1, out=buf156)
            buf157 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_48, view_24, query_layer_8, linear_49, view_25, key_layer_8, linear_50, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf157, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_48, view_24, query_layer_8, linear_49, view_25, key_layer_8, linear_50, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf158 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf156, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf156, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf156, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf157, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf156
            del buf157
            buf159 = buf158[0]
            assert_tensor_metadata(buf159, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf159, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf158
            buf163 = reinterpret_tensor(buf148, (64, 384), (384, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, hidden_states_64], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf159, (64, 384), (384, 1), 0), _frozen_param254, out=buf163)
            del buf159
            buf167 = reinterpret_tensor(buf163, (2, 32, 384), (12288, 384, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, add_20, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf167, _frozen_param140, buf155, _frozen_param141, _frozen_param142, 64, 384, stream=raw_stream0)
            del buf155
            buf168 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_67], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf167, (64, 384), (384, 1), 0), _frozen_param255, out=buf168)
            buf169 = reinterpret_tensor(buf168, (2, 32, 1536), (49152, 1536, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf169, _frozen_param144, 98304, stream=raw_stream0)
            buf170 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_67, hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf169, (64, 1536), (1536, 1), 0), _frozen_param256, out=buf170)
            del buf169
            buf174 = reinterpret_tensor(buf170, (2, 32, 384), (12288, 384, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_69, add_21, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf174, _frozen_param146, buf167, _frozen_param147, _frozen_param148, 64, 384, stream=raw_stream0)
            buf175 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param293, reinterpret_tensor(buf174, (64, 384), (384, 1), 0), _frozen_param294, alpha=1, beta=1, out=buf175)
            buf176 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_54, view_27, query_layer_9, linear_55, view_28, key_layer_9, linear_56, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf176, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_54, view_27, query_layer_9, linear_55, view_28, key_layer_9, linear_56, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf177 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf175, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf175, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf175, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf176, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf175
            del buf176
            buf178 = buf177[0]
            assert_tensor_metadata(buf178, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf178, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf177
            buf182 = reinterpret_tensor(buf167, (64, 384), (384, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, hidden_states_72], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf178, (64, 384), (384, 1), 0), _frozen_param260, out=buf182)
            del buf178
            buf186 = reinterpret_tensor(buf182, (2, 32, 384), (12288, 384, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, add_22, hidden_states_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf186, _frozen_param156, buf174, _frozen_param157, _frozen_param158, 64, 384, stream=raw_stream0)
            del buf174
            buf187 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_75], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf186, (64, 384), (384, 1), 0), _frozen_param261, out=buf187)
            buf188 = reinterpret_tensor(buf187, (2, 32, 1536), (49152, 1536, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf188, _frozen_param160, 98304, stream=raw_stream0)
            buf189 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_75, hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf188, (64, 1536), (1536, 1), 0), _frozen_param262, out=buf189)
            del buf188
            buf193 = reinterpret_tensor(buf189, (2, 32, 384), (12288, 384, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, add_23, hidden_states_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf193, _frozen_param162, buf186, _frozen_param163, _frozen_param164, 64, 384, stream=raw_stream0)
            buf194 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param295, reinterpret_tensor(buf193, (64, 384), (384, 1), 0), _frozen_param296, alpha=1, beta=1, out=buf194)
            buf195 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_60, view_30, query_layer_10, linear_61, view_31, key_layer_10, linear_62, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf195, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_60, view_30, query_layer_10, linear_61, view_31, key_layer_10, linear_62, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf196 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf194, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf194, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf194, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf195, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf194
            del buf195
            buf197 = buf196[0]
            assert_tensor_metadata(buf197, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf197, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf196
            buf201 = reinterpret_tensor(buf186, (64, 384), (384, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, hidden_states_80], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf197, (64, 384), (384, 1), 0), _frozen_param266, out=buf201)
            del buf197
            buf205 = reinterpret_tensor(buf201, (2, 32, 384), (12288, 384, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, add_24, hidden_states_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf205, _frozen_param172, buf193, _frozen_param173, _frozen_param174, 64, 384, stream=raw_stream0)
            del buf193
            buf206 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_83], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf205, (64, 384), (384, 1), 0), _frozen_param267, out=buf206)
            buf207 = reinterpret_tensor(buf206, (2, 32, 1536), (49152, 1536, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf207, _frozen_param176, 98304, stream=raw_stream0)
            buf208 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_83, hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf207, (64, 1536), (1536, 1), 0), _frozen_param268, out=buf208)
            del buf207
            buf212 = reinterpret_tensor(buf208, (2, 32, 384), (12288, 384, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_85, add_25, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf212, _frozen_param178, buf205, _frozen_param179, _frozen_param180, 64, 384, stream=raw_stream0)
            buf213 = empty_strided_cuda((64, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_66], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param297, reinterpret_tensor(buf212, (64, 384), (384, 1), 0), _frozen_param298, alpha=1, beta=1, out=buf213)
            buf214 = empty_strided_cuda((2, 1, 32, 32), (1024, 0, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_66, view_33, query_layer_11, linear_67, view_34, key_layer_11, linear_68, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_split_with_sizes_transpose_unsqueeze_view_where_1.run(buf214, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_indices, getitem_5, result_2, attention_mask_1, attn_output, linear_66, view_33, query_layer_11, linear_67, view_34, key_layer_11, linear_68, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf215 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf213, (2, 12, 32, 32), (36864, 32, 1152, 1), 384), reinterpret_tensor(buf213, (2, 12, 32, 32), (36864, 32, 1152, 1), 768), reinterpret_tensor(buf213, (2, 12, 32, 32), (36864, 32, 1152, 1), 0), reinterpret_tensor(buf214, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.1767766952966369)
            del buf213
            del buf214
            buf216 = buf215[0]
            assert_tensor_metadata(buf216, (2, 12, 32, 32), (12288, 32, 384, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf216, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf215
            buf220 = reinterpret_tensor(buf205, (64, 384), (384, 1), 0); del buf205  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, hidden_states_88], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf216, (64, 384), (384, 1), 0), _frozen_param272, out=buf220)
            del buf216
            buf224 = reinterpret_tensor(buf220, (2, 32, 384), (12288, 384, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, add_26, hidden_states_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf224, _frozen_param188, buf212, _frozen_param189, _frozen_param190, 64, 384, stream=raw_stream0)
            del buf212
            buf225 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_91], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf224, (64, 384), (384, 1), 0), _frozen_param273, out=buf225)
            buf226 = reinterpret_tensor(buf225, (2, 32, 1536), (49152, 1536, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf226, _frozen_param192, 98304, stream=raw_stream0)
            buf227 = empty_strided_cuda((64, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_91, hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf226, (64, 1536), (1536, 1), 0), _frozen_param274, out=buf227)
            del buf226
            buf231 = reinterpret_tensor(buf227, (2, 32, 384), (12288, 384, 1), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_93, add_27, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_2.run(buf231, _frozen_param194, buf224, _frozen_param195, _frozen_param196, 64, 384, stream=raw_stream0)
            del buf224
        return (buf231, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((250037, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param3
    _frozen_param3 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param76
    _frozen_param76 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param77
    _frozen_param77 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param83
    _frozen_param83 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param99
    _frozen_param99 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param108
    _frozen_param108 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param112
    _frozen_param112 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param115
    _frozen_param115 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param124
    _frozen_param124 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param125
    _frozen_param125 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param126
    _frozen_param126 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param128
    _frozen_param128 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param131
    _frozen_param131 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param141
    _frozen_param141 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param147
    _frozen_param147 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param156
    _frozen_param156 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param157
    _frozen_param157 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param163
    _frozen_param163 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param173
    _frozen_param173 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param178
    _frozen_param178 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param179
    _frozen_param179 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param189
    _frozen_param189 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param192
    _frozen_param192 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param201
    _frozen_param201 = rand_strided((2, 32, 384), (12288, 384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((1, 32, 384), (12288, 384, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param275
    _frozen_param275 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param207
    _frozen_param207 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param208
    _frozen_param208 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param277
    _frozen_param277 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param212
    _frozen_param212 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param213
    _frozen_param213 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param279
    _frozen_param279 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param280
    _frozen_param280 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param218
    _frozen_param218 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param219
    _frozen_param219 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param281
    _frozen_param281 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param225
    _frozen_param225 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param283
    _frozen_param283 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param284
    _frozen_param284 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param285
    _frozen_param285 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param286
    _frozen_param286 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param237
    _frozen_param237 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param287
    _frozen_param287 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param288
    _frozen_param288 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param243
    _frozen_param243 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param244
    _frozen_param244 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param289
    _frozen_param289 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param248
    _frozen_param248 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param249
    _frozen_param249 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param250
    _frozen_param250 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param291
    _frozen_param291 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param292
    _frozen_param292 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param255
    _frozen_param255 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param256
    _frozen_param256 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param293
    _frozen_param293 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param260
    _frozen_param260 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param261
    _frozen_param261 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param262
    _frozen_param262 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param296
    _frozen_param296 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param266
    _frozen_param266 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param267
    _frozen_param267 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param268
    _frozen_param268 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
    global _frozen_param297
    _frozen_param297 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((384, 1152), (1152, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param272
    _frozen_param272 = rand_strided((384, 384), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param273
    _frozen_param273 = rand_strided((384, 1536), (1, 384), device='cuda:0', dtype=torch.float32)
    global _frozen_param274
    _frozen_param274 = rand_strided((1536, 384), (1, 1536), device='cuda:0', dtype=torch.float32)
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

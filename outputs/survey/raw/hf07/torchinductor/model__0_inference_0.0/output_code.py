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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (50257, 768) (768, 1) 73265e722b70
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (1024, 768) (768, 1) 73265e9af590
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722e10
_frozen_param3 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722d50
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e722bd0
_frozen_param5 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73265e722c30
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722c90
_frozen_param7 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 73265e722cf0
_frozen_param8 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722ed0
_frozen_param9 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722db0
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 73265e722e70
_frozen_param11 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e722f30
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e722f90
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e722ff0
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e723290
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e723230
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e723050
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73265e7230b0
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e7231d0
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 73265e720b30
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e7232f0
_frozen_param21 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e723350
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 73265e7233b0
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e723410
_frozen_param24 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e720b90
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e723470
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e721250
_frozen_param27 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73267259d010
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e720d70
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73267259fa10
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e720fb0
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 7326625b92b0
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af1d0
_frozen_param33 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e720d10
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 7326625b8d70
_frozen_param35 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e9ae690
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9ae630
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e9ae750
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9ae810
_frozen_param39 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9ae930
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e9ae6f0
_frozen_param41 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73265e9ae8d0
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9ae870
_frozen_param43 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 73265e9ae990
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aea50
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9ae7b0
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 73265e9ae9f0
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e9aeb10
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aeab0
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e9aebd0
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aec90
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aedb0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e9aeb70
_frozen_param53 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73265e9aed50
_frozen_param54 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aecf0
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 73265e9aee10
_frozen_param56 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aeed0
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aec30
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 73265e9aee70
_frozen_param59 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e9aef90
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9aef30
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e9af050
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af110
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af290
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (2304,) (1,) 73265e9aeff0
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (768, 2304) (2304, 1) 73265e9af230
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af170
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (768, 768) (768, 1) 73265e9af2f0
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af3b0
_frozen_param69 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af0b0
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (3072,) (1,) 73265e9af350
_frozen_param71 = None  # device(type='cuda', index=0) torch.float32 (768, 3072) (3072, 1) 73265e9af470
_frozen_param72 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af410
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (3072, 768) (768, 1) 73265e9af530
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af5f0
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (768,) (1,) 73265e9af4d0
_frozen_param76 = None  # device(type='cuda', index=0) torch.float32 (768, 50257) (1, 768) 7323dacad8d0


# kernel path: /workspace/work/survey/cache/hh/chhemnkmbisyfyzpgj7khvepwfnwmiqtxvhzla5dflif3qxofqg4.py
# Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_ids_1, position_embeds, hidden_states, hidden_states_2], Original ATen: [aten.embedding, aten.add, aten.unsqueeze, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states => add_1
#   hidden_states_2 => add_4, add_5, mul, mul_1, rsqrt, sub_2, var_mean
#   inputs_embeds => embedding
#   position_embeds => embedding_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
# Graph fragment:
#   %arg76_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg76_1]
#   %_frozen_param0 : Tensor "f32[50257, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[1024, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param2 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %_frozen_param3 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param3]
#   %embedding : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg76_1), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %unsqueeze), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg2_1), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg3_1), kwargs = {})
#   return %getitem_1,%buf1,%add_5
triton_per_fused_add_embedding_native_layer_norm_unsqueeze_0 = async_compile.triton('triton_per_fused_add_embedding_native_layer_norm_unsqueeze_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_native_layer_norm_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 497664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_native_layer_norm_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr2 + (r0_2 + 768*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 50257)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50257")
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


# kernel path: /workspace/work/survey/cache/pb/cpbmdwspeadofs5hyscg6s7rvny2vtw4ksqrcjmow3tbkv422o44.py
# Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_ids_1, position_embeds, hidden_states, x_2, x_3, hidden_states_3, hidden_states_4], Original ATen: [aten.embedding, aten.add, aten.unsqueeze, aten.addmm, aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states => add_1
#   hidden_states_3 => add_6
#   hidden_states_4 => add_7, add_8, mul_2, mul_3, rsqrt_1, sub_3, var_mean_1
#   inputs_embeds => embedding
#   position_embeds => embedding_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   x_2 => add_tensor_17
#   x_3 => view_9
# Graph fragment:
#   %_frozen_param6 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %mm_default_17 : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_17]
#   %arg76_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg76_1]
#   %_frozen_param0 : Tensor "f32[50257, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[1024, 768][768, 1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %add_6 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_6]
#   %getitem_10 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf18 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf18]
#   %_frozen_param8 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param8]
#   %_frozen_param9 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param9]
#   %embedding : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg76_1), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %unsqueeze), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %add_tensor_17 : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg6_1, %mm_default_17), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_17, [2, 32, 768]), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_9, %add_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_6, %getitem_10), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg8_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg9_1), kwargs = {})
#   return %add_6,%getitem_10,%buf18,%add_8
triton_per_fused_add_addmm_embedding_native_layer_norm_unsqueeze_view_5 = async_compile.triton('triton_per_fused_add_addmm_embedding_native_layer_norm_unsqueeze_view_5', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_addmm_embedding_native_layer_norm_unsqueeze_view_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 1090560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_addmm_embedding_native_layer_norm_unsqueeze_view_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_out_ptr0 + (r0_2 + 768*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_2 + 768*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tl.device_assert(((0 <= tmp3) & (tmp3 < 50257)) | ~(xmask), "index out of bounds: 0 <= tmp3 < 50257")
    tmp5 = tl.load(in_ptr2 + (r0_2 + 768*tmp3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp2 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 768.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_2 + 768*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_2 + 768*x3), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c5/cc52e3tb66fos5xo6ffilqrzf6ssyo6htqtv7pgpvmn7dlrwpge3.py
# Topologically Sorted Source Nodes: [x_4, x_5, mul, pow_1, mul_1, add_5, mul_2, tanh, add_6, hidden_states_5], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
# Source node to ATen node mapping:
#   add_5 => add_9
#   add_6 => add_10
#   hidden_states_5 => mul_7
#   mul => mul_4
#   mul_1 => mul_5
#   mul_2 => mul_6
#   pow_1 => pow_1
#   tanh => tanh
#   x_4 => add_tensor_16
#   x_5 => view_11
# Graph fragment:
#   %_frozen_param10 : Tensor "f32[3072][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %mm_default_16 : Tensor "f32[64, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_16]
#   %add_tensor_16 : Tensor "f32[64, 3072][3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mm_default_16), kwargs = {})
#   %view_11 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_16, [2, 32, 3072]), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_11, 0.5), kwargs = {})
#   %pow_1 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_11, 3.0), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_1, 0.044715), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_11, %mul_5), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.7978845608028654), kwargs = {})
#   %tanh : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%mul_6,), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh, 1.0), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 3072][98304, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_10), kwargs = {})
#   return %mul_7
triton_poi_fused_add_addmm_mul_pow_tanh_view_6 = async_compile.triton('triton_poi_fused_add_addmm_mul_pow_tanh_view_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_addmm_mul_pow_tanh_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2371584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_addmm_mul_pow_tanh_view_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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
    tmp5 = tmp2 * tmp2
    tmp6 = tmp5 * tmp2
    tmp7 = tl.full([1], 0.044715, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp2 + tmp8
    tmp10 = tl.full([1], 0.7978845608028654, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = libdevice.tanh(tmp11)
    tmp13 = tl.full([1], 1.0, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = tmp4 * tmp14
    tl.store(in_out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ha/chaprubl2b2srmiygqwrvqgljfnrzg7s6mrusxr327cly25ryhj7.py
# Topologically Sorted Source Nodes: [x_6, x_7, hidden_states_7, hidden_states_8], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states_7 => add_11
#   hidden_states_8 => add_12, add_13, mul_8, mul_9, rsqrt_2, sub_4, var_mean_2
#   x_6 => add_tensor_15
#   x_7 => view_13
# Graph fragment:
#   %add_6 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_6]
#   %_frozen_param12 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %mm_default_15 : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %getitem_12 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf25 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf25]
#   %_frozen_param14 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %_frozen_param15 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %add_tensor_15 : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_15), kwargs = {})
#   %view_13 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [2, 32, 768]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %view_13), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_11, %getitem_12), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg14_1), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg15_1), kwargs = {})
#   return %getitem_12,%buf25,%add_13
triton_per_fused_add_addmm_native_layer_norm_view_7 = async_compile.triton('triton_per_fused_add_addmm_native_layer_norm_view_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_addmm_native_layer_norm_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 795648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_addmm_native_layer_norm_view_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tl.store(out_ptr2 + (r0_1 + 768*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oz/cozudu3p3tcjtgcygd2um4ftqj3uuu3z3cgz7z4arc4bl3742jne.py
# Topologically Sorted Source Nodes: [x_6, x_7, hidden_states_7, x_10, x_11, hidden_states_9, hidden_states_10], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states_10 => add_15, add_16, mul_10, mul_11, rsqrt_3, sub_5, var_mean_3
#   hidden_states_7 => add_11
#   hidden_states_9 => add_14
#   x_10 => add_tensor_14
#   x_11 => view_22
#   x_6 => add_tensor_15
#   x_7 => view_13
# Graph fragment:
#   %_frozen_param18 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %mm_default_14 : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_14]
#   %add_6 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_6]
#   %_frozen_param12 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %mm_default_15 : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %add_14 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_14]
#   %getitem_21 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf37 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf37]
#   %_frozen_param20 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param20]
#   %_frozen_param21 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param21]
#   %add_tensor_15 : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_15), kwargs = {})
#   %view_13 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [2, 32, 768]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %view_13), kwargs = {})
#   %add_tensor_14 : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mm_default_14), kwargs = {})
#   %view_22 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_14, [2, 32, 768]), kwargs = {})
#   %add_14 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %add_11), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_14, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_14, %getitem_21), kwargs = {})
#   %add_15 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_3), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %arg20_1), kwargs = {})
#   %add_16 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %arg21_1), kwargs = {})
#   return %add_14,%getitem_21,%buf37,%add_16
triton_per_fused_add_addmm_native_layer_norm_view_8 = async_compile.triton('triton_per_fused_add_addmm_native_layer_norm_view_8', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_addmm_native_layer_norm_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1388544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_addmm_native_layer_norm_view_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp6 = tmp4 + tmp5
    tmp7 = tmp3 + tmp6
    tmp8 = tmp2 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 768.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 768*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/42/c42btviyiftb4q4ndb4nofrgnncos2e5zeialao24iqfhvjauhv6.py
# Topologically Sorted Source Nodes: [x_46, x_47, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states_37 => add_51
#   hidden_states_38 => add_52, add_53, mul_48, mul_49, rsqrt_12, sub_14, var_mean_12
#   x_46 => add_tensor
#   x_47 => view_78
# Graph fragment:
#   %add_46 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0" = PlaceHolder[target=add_46]
#   %_frozen_param72 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param72]
#   %mm_default : Tensor "f32[64, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %getitem_67 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_67]
#   %buf120 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf120]
#   %_frozen_param74 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param74]
#   %_frozen_param75 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=_frozen_param75]
#   %add_tensor : Tensor "f32[64, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg72_1, %mm_default), kwargs = {})
#   %view_78 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 32, 768]), kwargs = {})
#   %add_51 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_46, %view_78), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_51, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_51, %getitem_67), kwargs = {})
#   %add_52 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_66, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %mul_48 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_12), kwargs = {})
#   %mul_49 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %arg74_1), kwargs = {})
#   %add_53 : Tensor "f32[2, 32, 768][24576, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %arg75_1), kwargs = {})
#   return %getitem_67,%buf120,%add_53
triton_per_fused_add_addmm_native_layer_norm_view_9 = async_compile.triton('triton_per_fused_add_addmm_native_layer_norm_view_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_addmm_native_layer_norm_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 795648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_addmm_native_layer_norm_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
        arg76_1, = args
        args.clear()
        assert_size_stride(arg76_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg76_1 = copy_if_misaligned(arg76_1)
            buf3 = empty_strided_cuda((2, 32, 768), (24576, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_ids_1, position_embeds, hidden_states, hidden_states_2], Original ATen: [aten.embedding, aten.add, aten.unsqueeze, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_native_layer_norm_unsqueeze_0.run(arg76_1, _frozen_param0, _frozen_param1, _frozen_param2, _frozen_param3, buf3, 64, 768, stream=raw_stream0)
            buf4 = empty_strided_cuda((64, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_ids_1, position_embeds, hidden_states, hidden_states_2, view_1, x], Original ATen: [aten.embedding, aten.add, aten.unsqueeze, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param4, reinterpret_tensor(buf3, (64, 768), (768, 1), 0), _frozen_param5, alpha=1, beta=1, out=buf4)
            buf7 = empty_strided_cuda((2, 33), (33, 1), torch.int64)
            buf5 = reinterpret_tensor(buf7, (2, 1), (33, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_slice_sub_unsqueeze_1.run(buf5, 2, stream=raw_stream0)
            buf6 = reinterpret_tensor(buf7, (2, 32), (33, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2.run(buf6, 64, stream=raw_stream0)
            buf8 = empty_strided_cuda((2, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cumsum_ne_slice_sub_3.run(buf7, buf8, 2, 32, stream=raw_stream0)
            del buf5
            del buf6
            del buf7
            buf9 = empty_strided_cuda((2, 1, 32, 32), (1024, 1, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_4.run(buf8, buf9, 2048, stream=raw_stream0)
            del buf8
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, x_1, split, view_5, query_states_1, view_3, key_states_1, view_4, value_states_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.view, aten.split, aten.transpose, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf4, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf11 = buf10[0]
            assert_tensor_metadata(buf11, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf11, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf10
            buf15 = reinterpret_tensor(buf3, (64, 768), (768, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, view_6, x_2], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf11, (64, 768), (768, 1), 0), _frozen_param7, out=buf15)
            buf16 = reinterpret_tensor(buf15, (2, 32, 768), (24576, 768, 1), 0); del buf15  # reuse
            buf20 = reinterpret_tensor(buf11, (2, 32, 768), (24576, 768, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_ids_1, position_embeds, hidden_states, x_2, x_3, hidden_states_3, hidden_states_4], Original ATen: [aten.embedding, aten.add, aten.unsqueeze, aten.addmm, aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_embedding_native_layer_norm_unsqueeze_view_5.run(buf16, _frozen_param6, arg76_1, _frozen_param0, _frozen_param1, _frozen_param8, _frozen_param9, buf20, 64, 768, stream=raw_stream0)
            del arg76_1
            buf21 = empty_strided_cuda((64, 3072), (3072, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4, view_8, x_4], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf20, (64, 768), (768, 1), 0), _frozen_param11, out=buf21)
            buf22 = reinterpret_tensor(buf21, (2, 32, 3072), (98304, 3072, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [x_4, x_5, mul, pow_1, mul_1, add_5, mul_2, tanh, add_6, hidden_states_5], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf22, _frozen_param10, 196608, stream=raw_stream0)
            buf23 = reinterpret_tensor(buf20, (64, 768), (768, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [x_4, x_5, mul, pow_1, mul_1, add_5, mul_2, tanh, add_6, hidden_states_5, view_10, x_6], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf22, (64, 3072), (3072, 1), 0), _frozen_param13, out=buf23)
            buf27 = empty_strided_cuda((2, 32, 768), (24576, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_6, x_7, hidden_states_7, hidden_states_8], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_7.run(buf16, _frozen_param12, buf23, _frozen_param14, _frozen_param15, buf27, 64, 768, stream=raw_stream0)
            buf28 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [x_6, x_7, hidden_states_7, hidden_states_8, view_12, x_8], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            extern_kernels.addmm(_frozen_param16, reinterpret_tensor(buf27, (64, 768), (768, 1), 0), _frozen_param17, alpha=1, beta=1, out=buf28)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, x_9, split_1, view_16, query_states_3, view_14, key_states_3, view_15, value_states_3, attn_output_5], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.view, aten.split, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf29 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf28, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf28, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf28, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf30 = buf29[0]
            assert_tensor_metadata(buf30, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf30, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf29
            buf34 = reinterpret_tensor(buf27, (64, 768), (768, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, view_17, x_10], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf30, (64, 768), (768, 1), 0), _frozen_param19, out=buf34)
            buf35 = reinterpret_tensor(buf34, (2, 32, 768), (24576, 768, 1), 0); del buf34  # reuse
            buf39 = reinterpret_tensor(buf30, (2, 32, 768), (24576, 768, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [x_6, x_7, hidden_states_7, x_10, x_11, hidden_states_9, hidden_states_10], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_8.run(buf35, _frozen_param18, buf16, _frozen_param12, buf23, _frozen_param20, _frozen_param21, buf39, 64, 768, stream=raw_stream0)
            del buf16
            buf40 = reinterpret_tensor(buf22, (64, 3072), (3072, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, view_19, x_12], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf39, (64, 768), (768, 1), 0), _frozen_param23, out=buf40)
            buf41 = reinterpret_tensor(buf40, (2, 32, 3072), (98304, 3072, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_13, mul_4, pow_2, mul_5, add_9, mul_6, tanh_1, add_10, hidden_states_11], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf41, _frozen_param22, 196608, stream=raw_stream0)
            buf42 = reinterpret_tensor(buf39, (64, 768), (768, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_13, mul_4, pow_2, mul_5, add_9, mul_6, tanh_1, add_10, hidden_states_11, view_21, x_14], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf41, (64, 3072), (3072, 1), 0), _frozen_param25, out=buf42)
            buf46 = reinterpret_tensor(buf23, (2, 32, 768), (24576, 768, 1), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_7.run(buf35, _frozen_param24, buf42, _frozen_param26, _frozen_param27, buf46, 64, 768, stream=raw_stream0)
            buf47 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, hidden_states_13, hidden_states_14, view_23, x_16], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            extern_kernels.addmm(_frozen_param28, reinterpret_tensor(buf46, (64, 768), (768, 1), 0), _frozen_param29, alpha=1, beta=1, out=buf47)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, x_17, split_2, view_27, query_states_5, view_25, key_states_5, view_26, value_states_5, attn_output_10], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.view, aten.split, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf48 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf47, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf47, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf47, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf49 = buf48[0]
            assert_tensor_metadata(buf49, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf49, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf48
            buf53 = reinterpret_tensor(buf46, (64, 768), (768, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, view_28, x_18], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf49, (64, 768), (768, 1), 0), _frozen_param31, out=buf53)
            buf54 = reinterpret_tensor(buf53, (2, 32, 768), (24576, 768, 1), 0); del buf53  # reuse
            buf58 = reinterpret_tensor(buf49, (2, 32, 768), (24576, 768, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, hidden_states_13, x_18, x_19, hidden_states_15, hidden_states_16], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_8.run(buf54, _frozen_param30, buf35, _frozen_param24, buf42, _frozen_param32, _frozen_param33, buf58, 64, 768, stream=raw_stream0)
            del buf35
            buf59 = reinterpret_tensor(buf41, (64, 3072), (3072, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, view_30, x_20], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf58, (64, 768), (768, 1), 0), _frozen_param35, out=buf59)
            buf60 = reinterpret_tensor(buf59, (2, 32, 3072), (98304, 3072, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_21, mul_8, pow_3, mul_9, add_13, mul_10, tanh_2, add_14, hidden_states_17], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf60, _frozen_param34, 196608, stream=raw_stream0)
            buf61 = reinterpret_tensor(buf58, (64, 768), (768, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_21, mul_8, pow_3, mul_9, add_13, mul_10, tanh_2, add_14, hidden_states_17, view_32, x_22], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf60, (64, 3072), (3072, 1), 0), _frozen_param37, out=buf61)
            buf65 = reinterpret_tensor(buf42, (2, 32, 768), (24576, 768, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_23, hidden_states_19, hidden_states_20], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_7.run(buf54, _frozen_param36, buf61, _frozen_param38, _frozen_param39, buf65, 64, 768, stream=raw_stream0)
            buf66 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_23, hidden_states_19, hidden_states_20, view_34, x_24], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            extern_kernels.addmm(_frozen_param40, reinterpret_tensor(buf65, (64, 768), (768, 1), 0), _frozen_param41, alpha=1, beta=1, out=buf66)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, x_25, split_3, view_38, query_states_7, view_36, key_states_7, view_37, value_states_7, attn_output_15], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.view, aten.split, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf67 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf66, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf66, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf66, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf68 = buf67[0]
            assert_tensor_metadata(buf68, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf68, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf67
            buf72 = reinterpret_tensor(buf65, (64, 768), (768, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, view_39, x_26], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf68, (64, 768), (768, 1), 0), _frozen_param43, out=buf72)
            buf73 = reinterpret_tensor(buf72, (2, 32, 768), (24576, 768, 1), 0); del buf72  # reuse
            buf77 = reinterpret_tensor(buf68, (2, 32, 768), (24576, 768, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_23, hidden_states_19, x_26, x_27, hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_8.run(buf73, _frozen_param42, buf54, _frozen_param36, buf61, _frozen_param44, _frozen_param45, buf77, 64, 768, stream=raw_stream0)
            del buf54
            buf78 = reinterpret_tensor(buf60, (64, 3072), (3072, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, view_41, x_28], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (64, 768), (768, 1), 0), _frozen_param47, out=buf78)
            buf79 = reinterpret_tensor(buf78, (2, 32, 3072), (98304, 3072, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, mul_12, pow_4, mul_13, add_17, mul_14, tanh_3, add_18, hidden_states_23], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf79, _frozen_param46, 196608, stream=raw_stream0)
            buf80 = reinterpret_tensor(buf77, (64, 768), (768, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, mul_12, pow_4, mul_13, add_17, mul_14, tanh_3, add_18, hidden_states_23, view_43, x_30], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf79, (64, 3072), (3072, 1), 0), _frozen_param49, out=buf80)
            buf84 = reinterpret_tensor(buf61, (2, 32, 768), (24576, 768, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [x_30, x_31, hidden_states_25, hidden_states_26], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_7.run(buf73, _frozen_param48, buf80, _frozen_param50, _frozen_param51, buf84, 64, 768, stream=raw_stream0)
            buf85 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [x_30, x_31, hidden_states_25, hidden_states_26, view_45, x_32], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            extern_kernels.addmm(_frozen_param52, reinterpret_tensor(buf84, (64, 768), (768, 1), 0), _frozen_param53, alpha=1, beta=1, out=buf85)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, x_33, split_4, view_49, query_states_9, view_47, key_states_9, view_48, value_states_9, attn_output_20], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.view, aten.split, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf86 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf85, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf85, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf85, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf87 = buf86[0]
            assert_tensor_metadata(buf87, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf87, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf86
            buf91 = reinterpret_tensor(buf84, (64, 768), (768, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, view_50, x_34], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf87, (64, 768), (768, 1), 0), _frozen_param55, out=buf91)
            buf92 = reinterpret_tensor(buf91, (2, 32, 768), (24576, 768, 1), 0); del buf91  # reuse
            buf96 = reinterpret_tensor(buf87, (2, 32, 768), (24576, 768, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [x_30, x_31, hidden_states_25, x_34, x_35, hidden_states_27, hidden_states_28], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_8.run(buf92, _frozen_param54, buf73, _frozen_param48, buf80, _frozen_param56, _frozen_param57, buf96, 64, 768, stream=raw_stream0)
            del buf73
            buf97 = reinterpret_tensor(buf79, (64, 3072), (3072, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, view_52, x_36], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf96, (64, 768), (768, 1), 0), _frozen_param59, out=buf97)
            buf98 = reinterpret_tensor(buf97, (2, 32, 3072), (98304, 3072, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [x_36, x_37, mul_16, pow_5, mul_17, add_21, mul_18, tanh_4, add_22, hidden_states_29], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf98, _frozen_param58, 196608, stream=raw_stream0)
            buf99 = reinterpret_tensor(buf96, (64, 768), (768, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [x_36, x_37, mul_16, pow_5, mul_17, add_21, mul_18, tanh_4, add_22, hidden_states_29, view_54, x_38], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf98, (64, 3072), (3072, 1), 0), _frozen_param61, out=buf99)
            buf103 = reinterpret_tensor(buf80, (2, 32, 768), (24576, 768, 1), 0); del buf80  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39, hidden_states_31, hidden_states_32], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_7.run(buf92, _frozen_param60, buf99, _frozen_param62, _frozen_param63, buf103, 64, 768, stream=raw_stream0)
            buf104 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39, hidden_states_31, hidden_states_32, view_56, x_40], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            extern_kernels.addmm(_frozen_param64, reinterpret_tensor(buf103, (64, 768), (768, 1), 0), _frozen_param65, alpha=1, beta=1, out=buf104)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, x_41, split_5, view_60, query_states_11, view_58, key_states_11, view_59, value_states_11, attn_output_25], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten.view, aten.split, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf105 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf104, (2, 12, 32, 64), (73728, 64, 2304, 1), 0), reinterpret_tensor(buf104, (2, 12, 32, 64), (73728, 64, 2304, 1), 768), reinterpret_tensor(buf104, (2, 12, 32, 64), (73728, 64, 2304, 1), 1536), reinterpret_tensor(buf9, (2, 12, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf104
            del buf9
            buf106 = buf105[0]
            assert_tensor_metadata(buf106, (2, 12, 32, 64), (24576, 64, 768, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf106, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf105
            buf110 = reinterpret_tensor(buf103, (64, 768), (768, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, view_61, x_42], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf106, (64, 768), (768, 1), 0), _frozen_param67, out=buf110)
            buf111 = reinterpret_tensor(buf110, (2, 32, 768), (24576, 768, 1), 0); del buf110  # reuse
            buf115 = reinterpret_tensor(buf106, (2, 32, 768), (24576, 768, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39, hidden_states_31, x_42, x_43, hidden_states_33, hidden_states_34], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_8.run(buf111, _frozen_param66, buf92, _frozen_param60, buf99, _frozen_param68, _frozen_param69, buf115, 64, 768, stream=raw_stream0)
            del buf92
            del buf99
            buf116 = reinterpret_tensor(buf98, (64, 3072), (3072, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, view_63, x_44], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf115, (64, 768), (768, 1), 0), _frozen_param71, out=buf116)
            buf117 = reinterpret_tensor(buf116, (2, 32, 3072), (98304, 3072, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [x_44, x_45, mul_20, pow_6, mul_21, add_25, mul_22, tanh_5, add_26, hidden_states_35], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_mul_pow_tanh_view_6.run(buf117, _frozen_param70, 196608, stream=raw_stream0)
            buf118 = reinterpret_tensor(buf115, (64, 768), (768, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [x_44, x_45, mul_20, pow_6, mul_21, add_25, mul_22, tanh_5, add_26, hidden_states_35, view_65, x_46], Original ATen: [aten.addmm, aten.view, aten.mul, aten.pow, aten.add, aten.tanh]
            extern_kernels.mm(reinterpret_tensor(buf117, (64, 3072), (3072, 1), 0), _frozen_param73, out=buf118)
            del buf117
            buf122 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [x_46, x_47, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_addmm_native_layer_norm_view_9.run(buf122, _frozen_param72, buf118, _frozen_param74, _frozen_param75, 64, 768, stream=raw_stream0)
            del buf118
            buf123 = empty_strided_cuda((64, 50257), (50257, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_46, x_47, hidden_states_37, hidden_states_38, logits], Original ATen: [aten.addmm, aten.view, aten.add, aten.native_layer_norm, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf122, (64, 768), (768, 1), 0), _frozen_param76, out=buf123)
            del buf122
        return (reinterpret_tensor(buf123, (2, 32, 50257), (1608224, 50257, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((50257, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((1024, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param3
    _frozen_param3 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param5
    _frozen_param5 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param7
    _frozen_param7 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param8
    _frozen_param8 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param9
    _frozen_param9 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param11
    _frozen_param11 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param17
    _frozen_param17 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param21
    _frozen_param21 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param23
    _frozen_param23 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param24
    _frozen_param24 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param25
    _frozen_param25 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param27
    _frozen_param27 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param33
    _frozen_param33 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param35
    _frozen_param35 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param39
    _frozen_param39 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param40
    _frozen_param40 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param41
    _frozen_param41 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param43
    _frozen_param43 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param53
    _frozen_param53 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param54
    _frozen_param54 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param56
    _frozen_param56 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param57
    _frozen_param57 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param58
    _frozen_param58 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param59
    _frozen_param59 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param65
    _frozen_param65 = rand_strided((768, 2304), (2304, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param69
    _frozen_param69 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param71
    _frozen_param71 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param72
    _frozen_param72 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param76
    _frozen_param76 = rand_strided((768, 50257), (1, 768), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg76_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

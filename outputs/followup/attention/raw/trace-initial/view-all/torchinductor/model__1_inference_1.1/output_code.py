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


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/nk/cnkxkqnu5u6znccfrklhfvzinhza5w7aeigqk2b5gct3ll2tmbte.py
# Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_embeddings, add, buffered_token_type_ids, buffered_token_type_ids_expanded, token_type_embeddings, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.slice, aten.add, aten.expand, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   buffered_token_type_ids => slice_1
#   buffered_token_type_ids_expanded => expand
#   embeddings => add_1
#   embeddings_1 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   inputs_embeds => embedding
#   position_embeddings => embedding_1
#   position_ids => slice_2
#   token_type_embeddings => embedding_2
# Graph fragment:
#   %arg0_1 : Tensor "i64[4, 128][128, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg4_1 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg3_1 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg5_1 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg2_1 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg6_1 : Tensor "f32[2, 128][128, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %add_1 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_1 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf2 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=buf2]
#   %arg7_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %embedding : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg4_1, %arg0_1, 0), kwargs = {})
#   %slice_2 : Tensor "i64[1, 128][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg3_1, 1, 0, 128), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg5_1, %slice_2), kwargs = {})
#   %add : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %slice_1 : Tensor "i64[1, 128][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg2_1, 1, 0, 128), kwargs = {})
#   %expand : Tensor "i64[4, 128][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%slice_1, [4, 128]), kwargs = {})
#   %embedding_2 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg6_1, %expand), kwargs = {})
#   %add_1 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %add_2 : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg7_1), kwargs = {})
#   %add_3 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg8_1), kwargs = {})
#   return %add_1,%getitem_1,%buf2,%add_3
triton_per_fused_add_embedding_expand_native_layer_norm_slice_0 = async_compile.triton('triton_per_fused_add_embedding_expand_native_layer_norm_slice_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*i64', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_expand_native_layer_norm_slice_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 6144, 'r0_': 525312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_expand_native_layer_norm_slice_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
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
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr6 + (r0_2), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr7 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 30522")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 128*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tl.device_assert(((0 <= tmp3) & (tmp3 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp3 < 512")
    tmp5 = tl.load(in_ptr3 + (r0_2 + 128*tmp3), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tmp2 + tmp5
    tl.device_assert(((0 <= tmp7) & (tmp7 < 2)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 2")
    tmp9 = tl.load(in_ptr5 + (r0_2 + 128*tmp7), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tmp6 + tmp9
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(xmask, tmp11, 0)
    tmp14 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp19 = (tmp17 / tmp18)
    tmp20 = tmp11 - tmp19
    tmp21 = tmp20 * tmp20
    tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = tmp10 - tmp19
    tmp27 = tl.full([1, 1], 128.0, tl.float32)
    tmp28 = (tmp25 / tmp27)
    tmp29 = tl.full([1, 1], 1e-12, tl.float32)
    tmp30 = tmp28 + tmp29
    tmp31 = libdevice.rsqrt(tmp30)
    tmp32 = tmp26 * tmp31
    tmp34 = tmp32 * tmp33
    tmp36 = tmp34 + tmp35
    tl.store(in_out_ptr0 + (r0_2 + 128*x3), tmp36, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/of/cofzhdnfv2yah3ztzbb7sue7yk66seo4izi7desubop2c3cqssal.py
# Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attention_scores => clone_1
#   mixed_query_layer => add_tensor_71, view_7
#   query_layer => permute_6
#   view => view_8
# Graph fragment:
#   %arg19_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %mm_default_71 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_71]
#   %add_tensor_71 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, %mm_default_71), kwargs = {})
#   %view_7 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_71, [4, 128, 128]), kwargs = {})
#   %view_8 : Tensor "f32[4, 128, 2, 64][16384, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [4, 128, -1, 64]), kwargs = {})
#   %permute_6 : Tensor "f32[4, 2, 128, 64][16384, 64, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "f32[4, 2, 128, 64][16384, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_2,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x2 = ((xindex // 8192) % 2)
    x1 = ((xindex // 64) % 128)
    x3 = xindex // 16384
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 64*x2 + 128*x1 + 16384*x3), None)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, None)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/fu/cfuwgf7mfp6tjsqcvqayro5r73qdgzk3fdowx5s7ylulkifm3bog.py
# Topologically Sorted Source Nodes: [mixed_key_layer, view_1, key_layer, transpose_5, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attention_scores => clone_2
#   key_layer => permute_7
#   mixed_key_layer => add_tensor_70, view_3
#   transpose_5 => permute_12
#   view_1 => view_9
# Graph fragment:
#   %arg12_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_default_70 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_70]
#   %add_tensor_70 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_70), kwargs = {})
#   %view_3 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_70, [4, 128, 128]), kwargs = {})
#   %view_9 : Tensor "f32[4, 128, 2, 64][16384, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_3, [4, 128, -1, 64]), kwargs = {})
#   %permute_7 : Tensor "f32[4, 2, 128, 64][16384, 64, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %permute_12 : Tensor "f32[4, 2, 64, 128][16384, 64, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_7, [0, 1, 3, 2]), kwargs = {})
#   %clone_2 : Tensor "f32[4, 2, 64, 128][16384, 8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 262144, 'x': 524800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 128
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
    tmp0 = tl.load(in_ptr0 + (y0), ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (y0 + 128*x2 + 16384*y1), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x2 + 128*y3), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/k5/ck577mtpah7boorchjsqsnckekutqj4vtgpr4qb6m22q5cstwwvb.py
# Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attention_mask => convert_element_type
#   attention_mask_1 => expand_1
#   attention_probs => div_2, exp_default_23, sub_tensor_23
#   attention_scores => view_21
#   attention_scores_1 => div_1
#   attention_scores_2 => add_8
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_6 => index
#   kv_arange => iota_3
#   kv_indices => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   mask => full_default_2, where
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   zeros => full_default_1
# Graph fragment:
#   %bmm : Tensor "f32[8, 128, 128][16384, 128, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg1_1 : Tensor "i64[4, 128][128, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_96 : Tensor "f32[4, 2, 128, 1][256, 128, 1, 1024]cuda:0" = PlaceHolder[target=getitem_96]
#   %getitem_97 : Tensor "f32[4, 2, 128, 1][256, 128, 1, 1024]cuda:0" = PlaceHolder[target=getitem_97]
#   %view_21 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [4, 2, 128, 128]), kwargs = {})
#   %div_1 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_21, 8.0), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (128,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 128, 1][128, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %ge : Tensor "b8[1, 1, 128, 1][128, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 128, 1][128, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %ge), kwargs = {})
#   %convert_element_type : Tensor "b8[4, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.bool), kwargs = {})
#   %iota : Tensor "i64[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (4,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[4, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %iota_3 : Tensor "i64[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (128,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_6 : Tensor "i64[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_3, 0), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 1), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 128][128, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 2), kwargs = {})
#   %index : Tensor "b8[4, 1, 1, 128][128, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%convert_element_type, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[4, 1, 128, 128][16384, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand_1 : Tensor "b8[4, 1, 128, 128][16384, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [4, -1, 128, 128]), kwargs = {})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[4, 1, 128, 128][16384, 16384, 128, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.where.self](args = (%expand_1, %full_default_1, %full_default_2), kwargs = {})
#   %add_8 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_1, %where), kwargs = {})
#   %prepare_softmax_online_default_23 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_8, -1), kwargs = {})
#   %sub_tensor_23 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_8, %getitem_96), kwargs = {})
#   %exp_default_23 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_23,), kwargs = {})
#   %div_2 : Tensor "f32[4, 2, 128, 128][32768, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_23, %getitem_97), kwargs = {})
#   return %getitem_96,%getitem_97,%expand_4
triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3 = async_compile.triton('triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1576960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    r0_3 = r0_index
    x4 = xindex
    x0 = (xindex % 128)
    x2 = xindex // 256
    tmp0 = tl.load(in_out_ptr0 + (r0_3 + 128*x4), xmask, eviction_policy='evict_first', other=0.0)
    tmp9 = tl.load(in_ptr0 + (r0_3 + 128*x2), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.full([1, 1], 0.125, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 0, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tl.full([1, 1], True, tl.int1)
    tmp8 = tmp7 & tmp6
    tmp10 = (tmp9 != 0)
    tmp11 = tmp8 & tmp10
    tmp12 = tl.full([1, 1], 0.0, tl.float32)
    tmp13 = tl.full([1, 1], -3.4028234663852886e+38, tl.float32)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = tmp2 + tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(xmask, tmp18, float("-inf"))
    tmp21 = triton_helpers.fmax2(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp16 - tmp21
    tmp23 = libdevice.exp(tmp22)
    tmp24 = tl.broadcast_to(tmp23, [XBLOCK, R0_BLOCK])
    tmp26 = tl.where(xmask, tmp24, 0)
    tmp27 = tl.sum(tmp26, 1)[:, None].to(tl.float32)
    tmp28 = tmp15 - tmp21
    tmp29 = libdevice.exp(tmp28)
    tmp30 = (tmp29 / tmp27)
    tl.store(in_out_ptr0 + (r0_3 + 128*x4), tmp30, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/ec/cecwj2ssyuc7k2wlkgzrymdamnz5tci32fpxcqwdmvciimmfau4f.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %addmm : Tensor "f32[512, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_1 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [4, 128, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[4, 256, 128][32768, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg15_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf18
triton_poi_fused__unsafe_view_convolution_transpose_4 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 128}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 1048576}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_4(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = (yindex % 256)
    y1 = yindex // 256
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 256*x2 + 32768*y1), xmask)
    tl.store(out_ptr0 + (x2 + 128*y3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/6g/c6grs3mto2k457oullk2rezv7mghbn773mhdp6vwmu453y34w6u3.py
# Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   hidden_states => view_1
#   transpose => permute_3
#   x => convolution
# Graph fragment:
#   %arg15_1 : Tensor "f32[256, 1, 9][1, 1, 256]cuda:0" = PlaceHolder[target=arg15_1]
#   %view_1 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [4, 128, 256]), kwargs = {})
#   %permute_3 : Tensor "f32[4, 256, 128][32768, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 2, 1]), kwargs = {})
#   %convolution : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg15_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %buf19
triton_poi_fused__unsafe_view_convolution_transpose_5 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_transpose_5', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_transpose_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 9216, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_transpose_5(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/ow/cowrg7pkdbwnamkmrhbe4x4v2wgvdzndtixa4wjdkag7udebigou.py
# Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_1 => convolution_1
# Graph fragment:
#   %arg16_1 : Tensor "f32[128, 256, 1][1, 128, 32768]cuda:0" = PlaceHolder[target=arg16_1]
#   %convolution_1 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution, %arg16_1, None, [1], [0], [1], False, [0], 1), kwargs = {})
#   return %buf21
triton_poi_fused_convolution_6 = async_compile.triton('triton_poi_fused_convolution_6', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 131072, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_6(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/nu/cnusqco23clcundmbmod6mpqeanm64qk7qyiekqnuyfc2y36go4o.py
# Topologically Sorted Source Nodes: [mixed_query_layer, x_2, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
# Source node to ATen node mapping:
#   conv_attn_layer => mul_2, permute_9
#   conv_kernel_layer => clone
#   mixed_query_layer => add_tensor_71, view_7
#   x_2 => add_6
# Graph fragment:
#   %convolution_1 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg17_1 : Tensor "f32[128, 1][1, 1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg19_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %mm_default_71 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_71]
#   %add_tensor_71 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, %mm_default_71), kwargs = {})
#   %view_7 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_71, [4, 128, 128]), kwargs = {})
#   %add_6 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_1, %arg17_1), kwargs = {})
#   %permute_9 : Tensor "f32[4, 128, 128][16384, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_6, [0, 2, 1]), kwargs = {})
#   %mul_2 : Tensor "f32[4, 128, 128][16384, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_9, %view_7), kwargs = {})
#   %clone : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%mul_2,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 262144, 'x': 787456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = (yindex % 128)
    y1 = yindex // 128
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 128*x2 + 16384*y1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2 + 128*y3), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 * tmp5
    tl.store(in_out_ptr0 + (x2 + 128*y3), tmp6, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/2i/c2icqioyknlaqqxyza7eojlsjarflfzloey3rnsycsmfd5erl4ij.py
# Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   conv_kernel_layer => add_7, view_12
#   conv_kernel_layer_1 => view_13
# Graph fragment:
#   %mm : Tensor "f32[512, 18][18, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg21_1 : Tensor "f32[18][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %view_12 : Tensor "f32[4, 128, 18][2304, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 128, 18]), kwargs = {})
#   %add_7 : Tensor "f32[4, 128, 18][2304, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %arg21_1), kwargs = {})
#   %view_13 : Tensor "f32[1024, 9, 1][9, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_7, [-1, 9, 1]), kwargs = {})
#   %prepare_softmax_online_default_22 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_13, 1), kwargs = {})
#   return %getitem_94,%getitem_95
triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8 = async_compile.triton('triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 16384, 'r0_': 36936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (((r0_1 + 9*x0) % 18)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/sj/csjwizgrvpmc5au2lspwai6nul2d5ndplgm2giadrasasq46tlff.py
# Topologically Sorted Source Nodes: [conv_out_layer, pad, windows, windows_1, conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2, weights, mul, conv_out_layer_1], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   conv_kernel_layer => add_7, view_12
#   conv_kernel_layer_1 => view_13
#   conv_kernel_layer_2 => div, exp_default_22, sub_tensor_22
#   conv_out_layer => view_15
#   conv_out_layer_1 => sum_2
#   mul => mul_3
#   pad => constant_pad_nd
#   weights => view_17
#   windows => unfold
#   windows_1 => view_16
# Graph fragment:
#   %addmm_4 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=addmm_4]
#   %mm : Tensor "f32[512, 18][18, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg21_1 : Tensor "f32[18][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %getitem_94 : Tensor "f32[1024, 1, 1][1, 1024, 1024]cuda:0" = PlaceHolder[target=getitem_94]
#   %getitem_95 : Tensor "f32[1024, 1, 1][1, 1024, 1024]cuda:0" = PlaceHolder[target=getitem_95]
#   %view_15 : Tensor "f32[4, 128, 128][16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_4, [4, 128, 128]), kwargs = {})
#   %constant_pad_nd : Tensor "f32[4, 136, 128][17408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_15, [0, 0, 4, 4], 0.0), kwargs = {})
#   %unfold : Tensor "f32[4, 128, 128, 9][17408, 128, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unfold.default](args = (%constant_pad_nd, 1, 9, 1), kwargs = {})
#   %view_16 : Tensor "f32[4, 128, 2, 64, 9][17408, 128, 64, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unfold, [4, 128, 2, 64, 9]), kwargs = {})
#   %view_12 : Tensor "f32[4, 128, 18][2304, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 128, 18]), kwargs = {})
#   %add_7 : Tensor "f32[4, 128, 18][2304, 18, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_12, %arg21_1), kwargs = {})
#   %view_13 : Tensor "f32[1024, 9, 1][9, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_7, [-1, 9, 1]), kwargs = {})
#   %sub_tensor_22 : Tensor "f32[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_13, %getitem_94), kwargs = {})
#   %exp_default_22 : Tensor "f32[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_22,), kwargs = {})
#   %div : Tensor "f32[1024, 9, 1][9, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_22, %getitem_95), kwargs = {})
#   %view_17 : Tensor "f32[4, 128, 2, 1, 9][2304, 18, 9, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%div, [4, 128, 2, 1, 9]), kwargs = {})
#   %mul_3 : Tensor "f32[4, 128, 2, 64, 9][147456, 1152, 64, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_16, %view_17), kwargs = {})
#   %sum_2 : Tensor "f32[4, 128, 2, 64][16384, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_3, [-1]), kwargs = {})
#   return %sum_2
triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'y': 1024, 'x': 64, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'y': 8192, 'x': 786432, 'r0_': 36936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 64
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_4 = r0_index
    y1 = ((yindex // 2) % 128)
    x3 = xindex
    y5 = yindex
    y0 = (yindex % 2)
    y6 = yindex // 2
    tmp7 = tl.load(in_ptr1 + (r0_4 + 9*y5), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr2 + (r0_4 + 9*y0), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (y5), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr4 + (y5), None, eviction_policy='evict_last')
    tmp0 = ((-4) + r0_4 + y1).to(tl.int32)
    tmp1 = tl.full([1, 1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1, 1, 1], 128, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = tl.load(in_ptr0 + ((-512) + x3 + 64*y5 + 128*r0_4), r0_mask & tmp5 & xmask, eviction_policy='evict_first', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp11 = tmp9 - tmp10
    tmp12 = libdevice.exp(tmp11)
    tmp14 = (tmp12 / tmp13)
    tmp15 = tmp6 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [YBLOCK, XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 2)[:, :, None].to(tl.float32)
    tl.store(out_ptr0 + (x3 + 64*y0 + 256*y6), tmp19, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/ct/ccteylayyeizd5nhb3cxrvahxloagdmujhoy2hnijr77x6mut2cn.py
# Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1], Original ATen: [aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   context_layer => view_24
#   context_layer_1 => clone_4
#   permute => permute_13
# Graph fragment:
#   %bmm_1 : Tensor "f32[8, 128, 64][8192, 64, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_24 : Tensor "f32[4, 2, 128, 64][16384, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [4, 2, 128, 64]), kwargs = {})
#   %permute_13 : Tensor "f32[4, 128, 2, 64][16384, 64, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 2, 1, 3]), kwargs = {})
#   %clone_4 : Tensor "f32[4, 128, 2, 64][16384, 128, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_13,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_4
triton_poi_fused_clone_permute_view_10 = async_compile.triton('triton_poi_fused_clone_permute_view_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_permute_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_permute_view_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 2)
    x2 = ((xindex // 128) % 128)
    x3 = xindex // 16384
    x4 = (xindex % 128)
    x5 = xindex // 128
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2 + 8192*x1 + 16384*x3), None)
    tl.store(out_ptr0 + (x4 + 256*x5), tmp0, None)
''', device_str='cuda')


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/ug/cugbji6bhbidsgqsu26comyervaiipzw57w7jalt54lpmm6d2rbx.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_5 => add_9
#   hidden_states => view_1
#   hidden_states_1 => add_tensor_68, view_28
#   hidden_states_3 => add_10, add_11, mul_4, mul_5, rsqrt_1, sub_3, var_mean_1
# Graph fragment:
#   %arg25_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %mm_default_68 : Tensor "f32[512, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_68]
#   %addmm : Tensor "f32[512, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %getitem_3 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf32 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=buf32]
#   %arg26_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %view_1 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [4, 128, 256]), kwargs = {})
#   %add_tensor_68 : Tensor "f32[512, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg25_1, %mm_default_68), kwargs = {})
#   %view_28 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_68, [4, 128, 256]), kwargs = {})
#   %add_9 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_28, %view_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_9, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_9, %getitem_3), kwargs = {})
#   %add_10 : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_4 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %arg26_1), kwargs = {})
#   %add_11 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %arg27_1), kwargs = {})
#   return %getitem_3,%buf32,%add_11
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2100224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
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


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/g5/cg5lghiugx7lw3vfalme5znn5ofhkwm2pzulwuzvjuhtxp7sllw3.py
# Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_4 => add_tensor_67, view_30
#   hidden_states_5 => add_12, erf, mul_6, mul_7, mul_8
# Graph fragment:
#   %arg29_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %mm_default_67 : Tensor "f32[512, 1024][1024, 1]cuda:0" = PlaceHolder[target=mm_default_67]
#   %add_tensor_67 : Tensor "f32[512, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg29_1, %mm_default_67), kwargs = {})
#   %view_30 : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_67, [4, 128, 1024]), kwargs = {})
#   %mul_6 : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_30, 0.5), kwargs = {})
#   %mul_7 : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_30, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_7,), kwargs = {})
#   %add_12 : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_8 : Tensor "f32[4, 128, 1024][131072, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %add_12), kwargs = {})
#   return %mul_8
triton_poi_fused__unsafe_view_addmm_gelu_12 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6295552}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_12(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /artifact/work/followup-attention/cache/tmphuu67_gz/3a/c3abvfgj2arhdl7ogaeps6tzj3hhaykla5v2ow32lddv7gfd7sfb.py
# Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_6, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
# Source node to ATen node mapping:
#   add_6 => add_13
#   hidden_states_6 => add_tensor_66, view_32
#   hidden_states_8 => add_14, add_15, mul_10, mul_9, rsqrt_2, sub_4, var_mean_2
#   transpose_6 => permute_19
#   x_3 => convolution_2
# Graph fragment:
#   %arg31_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %mm_default_66 : Tensor "f32[512, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_66]
#   %add_11 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0" = PlaceHolder[target=add_11]
#   %getitem_5 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf39 : Tensor "f32[4, 128, 1][128, 1, 512]cuda:0" = PlaceHolder[target=buf39]
#   %arg32_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_15 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0" = PlaceHolder[target=add_15]
#   %add_tensor_66 : Tensor "f32[512, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, %mm_default_66), kwargs = {})
#   %view_32 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_66, [4, 128, 256]), kwargs = {})
#   %add_13 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_32, %add_11), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_13, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_13, %getitem_5), kwargs = {})
#   %add_14 : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-12), kwargs = {})
#   %rsqrt_2 : Tensor "f32[4, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_9 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_10 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %arg32_1), kwargs = {})
#   %add_15 : Tensor "f32[4, 128, 256][32768, 256, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %arg33_1), kwargs = {})
#   %permute_19 : Tensor "f32[4, 256, 128][32768, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_15, [0, 2, 1]), kwargs = {})
#   %convolution_2 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_19, %arg38_1, None, [1], [4], [1], False, [0], 256), kwargs = {})
#   return %getitem_5,%buf39,%add_15,%buf54
triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 1048576, 'r0_': 2624512}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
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
    tl.store(out_ptr2 + (128*r0_1 + 32768*(x0 // 128) + ((x0 % 128))), tmp30, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg4_1, arg3_1, arg5_1, arg2_1, arg6_1, arg7_1, arg8_1), ((4, 128), (30522, 128), (1, 512), (512, 128), (1, 512), (2, 128), (128, ), (128, )), ((128, 1), (128, 1), (512, 1), (128, 1), (512, 1), (128, 1), (1, ), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((4, 128, 128), (16384, 128, 1), torch.float32)
            buf4 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, position_ids, position_embeddings, add, buffered_token_type_ids, buffered_token_type_ids_expanded, token_type_embeddings, embeddings, embeddings_1], Original ATen: [aten.embedding, aten.slice, aten.add, aten.expand, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_expand_native_layer_norm_slice_0.run(buf4, arg0_1, arg4_1, arg3_1, arg5_1, arg2_1, arg6_1, arg7_1, arg8_1, 512, 128, stream=raw_stream0)
            del arg0_1
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            del arg6_1
            del arg7_1
            del arg8_1
            assert_size_stride_grouped((arg10_1, arg9_1), ((256, ), (256, 128)), ((1, ), (1, 256)), 'input')
            buf5 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embeddings_1, hidden_states], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg10_1, reinterpret_tensor(buf4, (512, 128), (128, 1), 0), reinterpret_tensor(arg9_1, (128, 256), (256, 1), 0), alpha=1, beta=1, out=buf5)
            del arg10_1
            del arg9_1
            assert_size_stride(arg18_1, (128, 256), (1, 128), 'input')
            buf6 = reinterpret_tensor(buf4, (512, 128), (128, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, mixed_query_layer], Original ATen: [aten._unsafe_view, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(buf5, reinterpret_tensor(arg18_1, (256, 128), (128, 1), 0), out=buf6)
            del arg18_1
            assert_size_stride(arg11_1, (128, 256), (1, 128), 'input')
            buf7 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, mixed_key_layer], Original ATen: [aten._unsafe_view, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(buf5, reinterpret_tensor(arg11_1, (256, 128), (128, 1), 0), out=buf7)
            del arg11_1
            assert_size_stride(arg19_1, (128, ), (1, ), 'input')
            buf8 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg19_1, buf6, buf8, 65536, stream=raw_stream0)
            assert_size_stride(arg12_1, (128, ), (1, ), 'input')
            buf9 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer, view_1, key_layer, transpose_5, attention_scores], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg12_1, buf7, buf9, 512, 128, stream=raw_stream0)
            del arg12_1
            del buf7
            buf10 = empty_strided_cuda((8, 128, 128), (16384, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, view, query_layer, attention_scores, mixed_key_layer, view_1, key_layer, transpose_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf8, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf9, (8, 64, 128), (8192, 128, 1), 0), out=buf10)
            assert_size_stride(arg1_1, (4, 128), (128, 1), 'input')
            arg1_1 = copy_if_misaligned(arg1_1)
            buf14 = reinterpret_tensor(buf10, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf14, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg13_1, (128, 256), (1, 128), 'input')
            buf13 = reinterpret_tensor(buf9, (512, 128), (128, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, mixed_value_layer], Original ATen: [aten._unsafe_view, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(buf5, reinterpret_tensor(arg13_1, (256, 128), (128, 1), 0), out=buf13)
            del arg13_1
            assert_size_stride(arg14_1, (128, ), (1, ), 'input')
            buf15 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer, view_2, value_layer, context_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg14_1, buf13, buf15, 65536, stream=raw_stream0)
            del arg14_1
            buf16 = reinterpret_tensor(buf13, (8, 128, 64), (8192, 64, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [attention_scores, attention_scores_1, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_2, attention_probs, context_layer, mixed_value_layer, view_2, value_layer], Original ATen: [aten.view, aten.div, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf14, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf15, (8, 128, 64), (8192, 64, 1), 0), out=buf16)
            assert_size_stride_grouped((arg23_1, arg22_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf17 = reinterpret_tensor(buf15, (512, 128), (128, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, conv_out_layer], Original ATen: [aten._unsafe_view, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg23_1, buf5, reinterpret_tensor(arg22_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf17)
            del arg22_1
            del arg23_1
            buf18 = reinterpret_tensor(buf14, (4, 256, 128), (32768, 128, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_4.run(buf5, buf18, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg15_1, (256, 1, 9), (1, 1, 256), 'input')
            buf19 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg15_1, buf19, 256, 9, stream=raw_stream0)
            del arg15_1
            # Topologically Sorted Source Nodes: [hidden_states, transpose, x], Original ATen: [aten._unsafe_view, aten.transpose, aten.convolution]
            buf20 = extern_kernels.convolution(buf18, buf19, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf20, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf19
            assert_size_stride(arg16_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf21 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg16_1, buf21, 128, 256, stream=raw_stream0)
            del arg16_1
            # Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.convolution]
            buf22 = extern_kernels.convolution(buf20, buf21, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf22, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf21
            assert_size_stride(arg17_1, (128, 1), (1, 1), 'input')
            buf23 = reinterpret_tensor(buf6, (4, 128, 128), (16384, 128, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_2, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf23, buf22, arg17_1, arg19_1, 512, 128, stream=raw_stream0)
            del arg17_1
            del arg19_1
            del buf22
            assert_size_stride(arg20_1, (18, 128), (1, 18), 'input')
            buf24 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer, x_2, conv_attn_layer, conv_kernel_layer], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf23, (512, 128), (128, 1), 0), reinterpret_tensor(arg20_1, (128, 18), (18, 1), 0), out=buf24)
            del arg20_1
            del buf23
            assert_size_stride(arg21_1, (18, ), (1, ), 'input')
            buf25 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf26 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer, conv_kernel_layer_1], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf24, arg21_1, buf25, buf26, 1024, 9, stream=raw_stream0)
            buf29 = reinterpret_tensor(buf20, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf20  # reuse
            buf27 = reinterpret_tensor(buf29, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer, pad, windows, windows_1, conv_kernel_layer, conv_kernel_layer_1, conv_kernel_layer_2, weights, mul, conv_out_layer_1], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf17, buf24, arg21_1, buf25, buf26, buf27, 1024, 64, 9, stream=raw_stream0)
            del arg21_1
            del buf17
            del buf24
            del buf25
            del buf26
            buf28 = reinterpret_tensor(buf29, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer, permute, context_layer_1], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf16, buf28, 65536, stream=raw_stream0)
            del buf16
            assert_size_stride(arg24_1, (256, 256), (1, 256), 'input')
            del buf27
            del buf28
            buf30 = reinterpret_tensor(buf18, (512, 256), (256, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [context_layer_3, hidden_states_1], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf29, (512, 256), (256, 1), 0), reinterpret_tensor(arg24_1, (256, 256), (256, 1), 0), out=buf30)
            del arg24_1
            del buf29
            assert_size_stride_grouped((arg25_1, arg26_1, arg27_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf34 = reinterpret_tensor(buf30, (4, 128, 256), (32768, 256, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_5, hidden_states_3], Original ATen: [aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf34, arg25_1, buf5, arg26_1, arg27_1, 512, 256, stream=raw_stream0)
            del arg25_1
            del arg26_1
            del arg27_1
            del buf5
            assert_size_stride(arg28_1, (1024, 256), (1, 1024), 'input')
            buf35 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf34, (512, 256), (256, 1), 0), reinterpret_tensor(arg28_1, (256, 1024), (1024, 1), 0), out=buf35)
            del arg28_1
            assert_size_stride(arg29_1, (1024, ), (1, ), 'input')
            buf36 = reinterpret_tensor(buf35, (4, 128, 1024), (131072, 1024, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf36, arg29_1, 524288, stream=raw_stream0)
            del arg29_1
            assert_size_stride(arg30_1, (256, 1024), (1, 256), 'input')
            buf37 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf36, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg30_1, (1024, 256), (256, 1), 0), out=buf37)
            del arg30_1
            del buf36
            assert_size_stride_grouped((arg31_1, arg32_1, arg33_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf41 = reinterpret_tensor(buf37, (4, 128, 256), (32768, 256, 1), 0); del buf37  # reuse
            buf54 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_6, add_6, hidden_states_8, transpose_6, x_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf41, arg31_1, buf34, arg32_1, arg33_1, buf54, 512, 256, stream=raw_stream0)
            del arg31_1
            del arg32_1
            del arg33_1
            assert_size_stride(arg41_1, (128, 256), (1, 128), 'input')
            buf42 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (512, 256), (256, 1), 0), reinterpret_tensor(arg41_1, (256, 128), (128, 1), 0), out=buf42)
            del arg41_1
            assert_size_stride(arg34_1, (128, 256), (1, 128), 'input')
            buf43 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (512, 256), (256, 1), 0), reinterpret_tensor(arg34_1, (256, 128), (128, 1), 0), out=buf43)
            del arg34_1
            assert_size_stride(arg42_1, (128, ), (1, ), 'input')
            buf44 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, view_4, query_layer_1, attention_scores_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg42_1, buf42, buf44, 65536, stream=raw_stream0)
            assert_size_stride(arg35_1, (128, ), (1, ), 'input')
            buf45 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_1, view_5, key_layer_1, transpose_11, attention_scores_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg35_1, buf43, buf45, 512, 128, stream=raw_stream0)
            del arg35_1
            del buf43
            buf46 = reinterpret_tensor(buf34, (8, 128, 128), (16384, 128, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, view_4, query_layer_1, attention_scores_3, mixed_key_layer_1, view_5, key_layer_1, transpose_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf44, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf45, (8, 64, 128), (8192, 128, 1), 0), out=buf46)
            buf50 = reinterpret_tensor(buf46, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf50, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg36_1, (128, 256), (1, 128), 'input')
            buf49 = reinterpret_tensor(buf45, (512, 128), (128, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_1], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (512, 256), (256, 1), 0), reinterpret_tensor(arg36_1, (256, 128), (128, 1), 0), out=buf49)
            del arg36_1
            assert_size_stride(arg37_1, (128, ), (1, ), 'input')
            buf51 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_1, view_6, value_layer_1, context_layer_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg37_1, buf49, buf51, 65536, stream=raw_stream0)
            del arg37_1
            buf52 = reinterpret_tensor(buf49, (8, 128, 64), (8192, 64, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_3, attention_scores_4, attention_scores_5, attention_probs_2, context_layer_4, mixed_value_layer_1, view_6, value_layer_1], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf50, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf51, (8, 128, 64), (8192, 64, 1), 0), out=buf52)
            del buf50
            assert_size_stride_grouped((arg46_1, arg45_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf53 = reinterpret_tensor(buf51, (512, 128), (128, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_3], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg46_1, reinterpret_tensor(buf41, (512, 256), (256, 1), 0), reinterpret_tensor(arg45_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf53)
            del arg45_1
            del arg46_1
            assert_size_stride(arg38_1, (256, 1, 9), (1, 1, 256), 'input')
            buf55 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_6, x_3], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg38_1, buf55, 256, 9, stream=raw_stream0)
            del arg38_1
            # Topologically Sorted Source Nodes: [transpose_6, x_3], Original ATen: [aten.transpose, aten.convolution]
            buf56 = extern_kernels.convolution(buf54, buf55, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf56, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf55
            assert_size_stride(arg39_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf57 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg39_1, buf57, 128, 256, stream=raw_stream0)
            del arg39_1
            # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.convolution]
            buf58 = extern_kernels.convolution(buf56, buf57, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf58, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf57
            assert_size_stride(arg40_1, (128, 1), (1, 1), 'input')
            buf59 = reinterpret_tensor(buf42, (4, 128, 128), (16384, 128, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_5, conv_attn_layer_1, conv_kernel_layer_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf59, buf58, arg40_1, arg42_1, 512, 128, stream=raw_stream0)
            del arg40_1
            del arg42_1
            del buf58
            assert_size_stride(arg43_1, (18, 128), (1, 18), 'input')
            buf60 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_1, x_5, conv_attn_layer_1, conv_kernel_layer_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf59, (512, 128), (128, 1), 0), reinterpret_tensor(arg43_1, (128, 18), (18, 1), 0), out=buf60)
            del arg43_1
            del buf59
            assert_size_stride(arg44_1, (18, ), (1, ), 'input')
            buf61 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf62 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_3, conv_kernel_layer_4], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf60, arg44_1, buf61, buf62, 1024, 9, stream=raw_stream0)
            buf65 = reinterpret_tensor(buf56, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf56  # reuse
            buf63 = reinterpret_tensor(buf65, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_3, pad_1, windows_2, windows_3, conv_kernel_layer_3, conv_kernel_layer_4, conv_kernel_layer_5, weights_1, mul_1, conv_out_layer_4], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf53, buf60, arg44_1, buf61, buf62, buf63, 1024, 64, 9, stream=raw_stream0)
            del arg44_1
            del buf53
            del buf60
            del buf61
            del buf62
            buf64 = reinterpret_tensor(buf65, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_4, permute_1, context_layer_5], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf52, buf64, 65536, stream=raw_stream0)
            del buf52
            assert_size_stride(arg47_1, (256, 256), (1, 256), 'input')
            del buf63
            del buf64
            buf66 = reinterpret_tensor(buf54, (512, 256), (256, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [context_layer_7, hidden_states_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf65, (512, 256), (256, 1), 0), reinterpret_tensor(arg47_1, (256, 256), (256, 1), 0), out=buf66)
            del arg47_1
            del buf65
            assert_size_stride_grouped((arg48_1, arg49_1, arg50_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf70 = reinterpret_tensor(buf66, (4, 128, 256), (32768, 256, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, add_8, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf70, arg48_1, buf41, arg49_1, arg50_1, 512, 256, stream=raw_stream0)
            del arg48_1
            del arg49_1
            del arg50_1
            del buf41
            assert_size_stride(arg51_1, (1024, 256), (1, 1024), 'input')
            buf71 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf70, (512, 256), (256, 1), 0), reinterpret_tensor(arg51_1, (256, 1024), (1024, 1), 0), out=buf71)
            del arg51_1
            assert_size_stride(arg52_1, (1024, ), (1, ), 'input')
            buf72 = reinterpret_tensor(buf71, (4, 128, 1024), (131072, 1024, 1), 0); del buf71  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf72, arg52_1, 524288, stream=raw_stream0)
            del arg52_1
            assert_size_stride(arg53_1, (256, 1024), (1, 256), 'input')
            buf73 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf72, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg53_1, (1024, 256), (256, 1), 0), out=buf73)
            del arg53_1
            del buf72
            assert_size_stride_grouped((arg54_1, arg55_1, arg56_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf77 = reinterpret_tensor(buf73, (4, 128, 256), (32768, 256, 1), 0); del buf73  # reuse
            buf90 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_14, add_9, hidden_states_16, transpose_12, x_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf77, arg54_1, buf70, arg55_1, arg56_1, buf90, 512, 256, stream=raw_stream0)
            del arg54_1
            del arg55_1
            del arg56_1
            assert_size_stride(arg64_1, (128, 256), (1, 128), 'input')
            buf78 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (512, 256), (256, 1), 0), reinterpret_tensor(arg64_1, (256, 128), (128, 1), 0), out=buf78)
            del arg64_1
            assert_size_stride(arg57_1, (128, 256), (1, 128), 'input')
            buf79 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (512, 256), (256, 1), 0), reinterpret_tensor(arg57_1, (256, 128), (128, 1), 0), out=buf79)
            del arg57_1
            assert_size_stride(arg65_1, (128, ), (1, ), 'input')
            buf80 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, view_8, query_layer_2, attention_scores_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg65_1, buf78, buf80, 65536, stream=raw_stream0)
            assert_size_stride(arg58_1, (128, ), (1, ), 'input')
            buf81 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_2, view_9, key_layer_2, transpose_17, attention_scores_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg58_1, buf79, buf81, 512, 128, stream=raw_stream0)
            del arg58_1
            del buf79
            buf82 = reinterpret_tensor(buf70, (8, 128, 128), (16384, 128, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, view_8, query_layer_2, attention_scores_6, mixed_key_layer_2, view_9, key_layer_2, transpose_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf80, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf81, (8, 64, 128), (8192, 128, 1), 0), out=buf82)
            buf86 = reinterpret_tensor(buf82, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf86, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg59_1, (128, 256), (1, 128), 'input')
            buf85 = reinterpret_tensor(buf81, (512, 128), (128, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (512, 256), (256, 1), 0), reinterpret_tensor(arg59_1, (256, 128), (128, 1), 0), out=buf85)
            del arg59_1
            assert_size_stride(arg60_1, (128, ), (1, ), 'input')
            buf87 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_2, view_10, value_layer_2, context_layer_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg60_1, buf85, buf87, 65536, stream=raw_stream0)
            del arg60_1
            buf88 = reinterpret_tensor(buf85, (8, 128, 64), (8192, 64, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_6, attention_scores_7, attention_scores_8, attention_probs_4, context_layer_8, mixed_value_layer_2, view_10, value_layer_2], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf86, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf87, (8, 128, 64), (8192, 64, 1), 0), out=buf88)
            del buf86
            assert_size_stride_grouped((arg69_1, arg68_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf89 = reinterpret_tensor(buf87, (512, 128), (128, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg69_1, reinterpret_tensor(buf77, (512, 256), (256, 1), 0), reinterpret_tensor(arg68_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf89)
            del arg68_1
            del arg69_1
            assert_size_stride(arg61_1, (256, 1, 9), (1, 1, 256), 'input')
            buf91 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_12, x_6], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg61_1, buf91, 256, 9, stream=raw_stream0)
            del arg61_1
            # Topologically Sorted Source Nodes: [transpose_12, x_6], Original ATen: [aten.transpose, aten.convolution]
            buf92 = extern_kernels.convolution(buf90, buf91, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf92, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf91
            assert_size_stride(arg62_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf93 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg62_1, buf93, 128, 256, stream=raw_stream0)
            del arg62_1
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.convolution]
            buf94 = extern_kernels.convolution(buf92, buf93, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf94, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf93
            assert_size_stride(arg63_1, (128, 1), (1, 1), 'input')
            buf95 = reinterpret_tensor(buf78, (4, 128, 128), (16384, 128, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_8, conv_attn_layer_2, conv_kernel_layer_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf95, buf94, arg63_1, arg65_1, 512, 128, stream=raw_stream0)
            del arg63_1
            del arg65_1
            del buf94
            assert_size_stride(arg66_1, (18, 128), (1, 18), 'input')
            buf96 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_2, x_8, conv_attn_layer_2, conv_kernel_layer_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf95, (512, 128), (128, 1), 0), reinterpret_tensor(arg66_1, (128, 18), (18, 1), 0), out=buf96)
            del arg66_1
            del buf95
            assert_size_stride(arg67_1, (18, ), (1, ), 'input')
            buf97 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf98 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_6, conv_kernel_layer_7], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf96, arg67_1, buf97, buf98, 1024, 9, stream=raw_stream0)
            buf101 = reinterpret_tensor(buf92, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf92  # reuse
            buf99 = reinterpret_tensor(buf101, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_6, pad_2, windows_4, windows_5, conv_kernel_layer_6, conv_kernel_layer_7, conv_kernel_layer_8, weights_2, mul_2, conv_out_layer_7], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf89, buf96, arg67_1, buf97, buf98, buf99, 1024, 64, 9, stream=raw_stream0)
            del arg67_1
            del buf89
            del buf96
            del buf97
            del buf98
            buf100 = reinterpret_tensor(buf101, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_8, permute_2, context_layer_9], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf88, buf100, 65536, stream=raw_stream0)
            del buf88
            assert_size_stride(arg70_1, (256, 256), (1, 256), 'input')
            del buf100
            del buf99
            buf102 = reinterpret_tensor(buf90, (512, 256), (256, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [context_layer_11, hidden_states_17], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf101, (512, 256), (256, 1), 0), reinterpret_tensor(arg70_1, (256, 256), (256, 1), 0), out=buf102)
            del arg70_1
            del buf101
            assert_size_stride_grouped((arg71_1, arg72_1, arg73_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf106 = reinterpret_tensor(buf102, (4, 128, 256), (32768, 256, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, add_11, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf106, arg71_1, buf77, arg72_1, arg73_1, 512, 256, stream=raw_stream0)
            del arg71_1
            del arg72_1
            del arg73_1
            del buf77
            assert_size_stride(arg74_1, (1024, 256), (1, 1024), 'input')
            buf107 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf106, (512, 256), (256, 1), 0), reinterpret_tensor(arg74_1, (256, 1024), (1024, 1), 0), out=buf107)
            del arg74_1
            assert_size_stride(arg75_1, (1024, ), (1, ), 'input')
            buf108 = reinterpret_tensor(buf107, (4, 128, 1024), (131072, 1024, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf108, arg75_1, 524288, stream=raw_stream0)
            del arg75_1
            assert_size_stride(arg76_1, (256, 1024), (1, 256), 'input')
            buf109 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf108, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg76_1, (1024, 256), (256, 1), 0), out=buf109)
            del arg76_1
            del buf108
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf113 = reinterpret_tensor(buf109, (4, 128, 256), (32768, 256, 1), 0); del buf109  # reuse
            buf126 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_22, add_12, hidden_states_24, transpose_18, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf113, arg77_1, buf106, arg78_1, arg79_1, buf126, 512, 256, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            assert_size_stride(arg87_1, (128, 256), (1, 128), 'input')
            buf114 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf113, (512, 256), (256, 1), 0), reinterpret_tensor(arg87_1, (256, 128), (128, 1), 0), out=buf114)
            del arg87_1
            assert_size_stride(arg80_1, (128, 256), (1, 128), 'input')
            buf115 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf113, (512, 256), (256, 1), 0), reinterpret_tensor(arg80_1, (256, 128), (128, 1), 0), out=buf115)
            del arg80_1
            assert_size_stride(arg88_1, (128, ), (1, ), 'input')
            buf116 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, view_12, query_layer_3, attention_scores_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg88_1, buf114, buf116, 65536, stream=raw_stream0)
            assert_size_stride(arg81_1, (128, ), (1, ), 'input')
            buf117 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_3, view_13, key_layer_3, transpose_23, attention_scores_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg81_1, buf115, buf117, 512, 128, stream=raw_stream0)
            del arg81_1
            del buf115
            buf118 = reinterpret_tensor(buf106, (8, 128, 128), (16384, 128, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, view_12, query_layer_3, attention_scores_9, mixed_key_layer_3, view_13, key_layer_3, transpose_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf116, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf117, (8, 64, 128), (8192, 128, 1), 0), out=buf118)
            buf122 = reinterpret_tensor(buf118, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf122, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg82_1, (128, 256), (1, 128), 'input')
            buf121 = reinterpret_tensor(buf117, (512, 128), (128, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_3], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf113, (512, 256), (256, 1), 0), reinterpret_tensor(arg82_1, (256, 128), (128, 1), 0), out=buf121)
            del arg82_1
            assert_size_stride(arg83_1, (128, ), (1, ), 'input')
            buf123 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_3, view_14, value_layer_3, context_layer_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg83_1, buf121, buf123, 65536, stream=raw_stream0)
            del arg83_1
            buf124 = reinterpret_tensor(buf121, (8, 128, 64), (8192, 64, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_9, attention_scores_10, attention_scores_11, attention_probs_6, context_layer_12, mixed_value_layer_3, view_14, value_layer_3], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf122, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf123, (8, 128, 64), (8192, 64, 1), 0), out=buf124)
            del buf122
            assert_size_stride_grouped((arg92_1, arg91_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf125 = reinterpret_tensor(buf123, (512, 128), (128, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg92_1, reinterpret_tensor(buf113, (512, 256), (256, 1), 0), reinterpret_tensor(arg91_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf125)
            del arg91_1
            del arg92_1
            assert_size_stride(arg84_1, (256, 1, 9), (1, 1, 256), 'input')
            buf127 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_18, x_9], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg84_1, buf127, 256, 9, stream=raw_stream0)
            del arg84_1
            # Topologically Sorted Source Nodes: [transpose_18, x_9], Original ATen: [aten.transpose, aten.convolution]
            buf128 = extern_kernels.convolution(buf126, buf127, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf128, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf127
            assert_size_stride(arg85_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf129 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg85_1, buf129, 128, 256, stream=raw_stream0)
            del arg85_1
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten.convolution]
            buf130 = extern_kernels.convolution(buf128, buf129, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf130, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf129
            assert_size_stride(arg86_1, (128, 1), (1, 1), 'input')
            buf131 = reinterpret_tensor(buf114, (4, 128, 128), (16384, 128, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_11, conv_attn_layer_3, conv_kernel_layer_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf131, buf130, arg86_1, arg88_1, 512, 128, stream=raw_stream0)
            del arg86_1
            del arg88_1
            del buf130
            assert_size_stride(arg89_1, (18, 128), (1, 18), 'input')
            buf132 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_3, x_11, conv_attn_layer_3, conv_kernel_layer_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf131, (512, 128), (128, 1), 0), reinterpret_tensor(arg89_1, (128, 18), (18, 1), 0), out=buf132)
            del arg89_1
            del buf131
            assert_size_stride(arg90_1, (18, ), (1, ), 'input')
            buf133 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf134 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_9, conv_kernel_layer_10], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf132, arg90_1, buf133, buf134, 1024, 9, stream=raw_stream0)
            buf137 = reinterpret_tensor(buf128, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf128  # reuse
            buf135 = reinterpret_tensor(buf137, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_9, pad_3, windows_6, windows_7, conv_kernel_layer_9, conv_kernel_layer_10, conv_kernel_layer_11, weights_3, mul_3, conv_out_layer_10], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf125, buf132, arg90_1, buf133, buf134, buf135, 1024, 64, 9, stream=raw_stream0)
            del arg90_1
            del buf125
            del buf132
            del buf133
            del buf134
            buf136 = reinterpret_tensor(buf137, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_12, permute_3, context_layer_13], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf124, buf136, 65536, stream=raw_stream0)
            del buf124
            assert_size_stride(arg93_1, (256, 256), (1, 256), 'input')
            del buf135
            del buf136
            buf138 = reinterpret_tensor(buf126, (512, 256), (256, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [context_layer_15, hidden_states_25], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf137, (512, 256), (256, 1), 0), reinterpret_tensor(arg93_1, (256, 256), (256, 1), 0), out=buf138)
            del arg93_1
            del buf137
            assert_size_stride_grouped((arg94_1, arg95_1, arg96_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf142 = reinterpret_tensor(buf138, (4, 128, 256), (32768, 256, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, add_14, hidden_states_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf142, arg94_1, buf113, arg95_1, arg96_1, 512, 256, stream=raw_stream0)
            del arg94_1
            del arg95_1
            del arg96_1
            del buf113
            assert_size_stride(arg97_1, (1024, 256), (1, 1024), 'input')
            buf143 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf142, (512, 256), (256, 1), 0), reinterpret_tensor(arg97_1, (256, 1024), (1024, 1), 0), out=buf143)
            del arg97_1
            assert_size_stride(arg98_1, (1024, ), (1, ), 'input')
            buf144 = reinterpret_tensor(buf143, (4, 128, 1024), (131072, 1024, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf144, arg98_1, 524288, stream=raw_stream0)
            del arg98_1
            assert_size_stride(arg99_1, (256, 1024), (1, 256), 'input')
            buf145 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29, hidden_states_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf144, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg99_1, (1024, 256), (256, 1), 0), out=buf145)
            del arg99_1
            del buf144
            assert_size_stride_grouped((arg100_1, arg101_1, arg102_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf149 = reinterpret_tensor(buf145, (4, 128, 256), (32768, 256, 1), 0); del buf145  # reuse
            buf162 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_30, add_15, hidden_states_32, transpose_24, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf149, arg100_1, buf142, arg101_1, arg102_1, buf162, 512, 256, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg102_1
            assert_size_stride(arg110_1, (128, 256), (1, 128), 'input')
            buf150 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (512, 256), (256, 1), 0), reinterpret_tensor(arg110_1, (256, 128), (128, 1), 0), out=buf150)
            del arg110_1
            assert_size_stride(arg103_1, (128, 256), (1, 128), 'input')
            buf151 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (512, 256), (256, 1), 0), reinterpret_tensor(arg103_1, (256, 128), (128, 1), 0), out=buf151)
            del arg103_1
            assert_size_stride(arg111_1, (128, ), (1, ), 'input')
            buf152 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, view_16, query_layer_4, attention_scores_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg111_1, buf150, buf152, 65536, stream=raw_stream0)
            assert_size_stride(arg104_1, (128, ), (1, ), 'input')
            buf153 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_4, view_17, key_layer_4, transpose_29, attention_scores_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg104_1, buf151, buf153, 512, 128, stream=raw_stream0)
            del arg104_1
            del buf151
            buf154 = reinterpret_tensor(buf142, (8, 128, 128), (16384, 128, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, view_16, query_layer_4, attention_scores_12, mixed_key_layer_4, view_17, key_layer_4, transpose_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf152, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf153, (8, 64, 128), (8192, 128, 1), 0), out=buf154)
            buf158 = reinterpret_tensor(buf154, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf158, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg105_1, (128, 256), (1, 128), 'input')
            buf157 = reinterpret_tensor(buf153, (512, 128), (128, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf149, (512, 256), (256, 1), 0), reinterpret_tensor(arg105_1, (256, 128), (128, 1), 0), out=buf157)
            del arg105_1
            assert_size_stride(arg106_1, (128, ), (1, ), 'input')
            buf159 = buf152; del buf152  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_4, view_18, value_layer_4, context_layer_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg106_1, buf157, buf159, 65536, stream=raw_stream0)
            del arg106_1
            buf160 = reinterpret_tensor(buf157, (8, 128, 64), (8192, 64, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_12, attention_scores_13, attention_scores_14, attention_probs_8, context_layer_16, mixed_value_layer_4, view_18, value_layer_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf158, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf159, (8, 128, 64), (8192, 64, 1), 0), out=buf160)
            del buf158
            assert_size_stride_grouped((arg115_1, arg114_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf161 = reinterpret_tensor(buf159, (512, 128), (128, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_12], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg115_1, reinterpret_tensor(buf149, (512, 256), (256, 1), 0), reinterpret_tensor(arg114_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf161)
            del arg114_1
            del arg115_1
            assert_size_stride(arg107_1, (256, 1, 9), (1, 1, 256), 'input')
            buf163 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_24, x_12], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg107_1, buf163, 256, 9, stream=raw_stream0)
            del arg107_1
            # Topologically Sorted Source Nodes: [transpose_24, x_12], Original ATen: [aten.transpose, aten.convolution]
            buf164 = extern_kernels.convolution(buf162, buf163, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf164, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf163
            assert_size_stride(arg108_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf165 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg108_1, buf165, 128, 256, stream=raw_stream0)
            del arg108_1
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.convolution]
            buf166 = extern_kernels.convolution(buf164, buf165, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf166, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf165
            assert_size_stride(arg109_1, (128, 1), (1, 1), 'input')
            buf167 = reinterpret_tensor(buf150, (4, 128, 128), (16384, 128, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_14, conv_attn_layer_4, conv_kernel_layer_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf167, buf166, arg109_1, arg111_1, 512, 128, stream=raw_stream0)
            del arg109_1
            del arg111_1
            del buf166
            assert_size_stride(arg112_1, (18, 128), (1, 18), 'input')
            buf168 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_4, x_14, conv_attn_layer_4, conv_kernel_layer_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf167, (512, 128), (128, 1), 0), reinterpret_tensor(arg112_1, (128, 18), (18, 1), 0), out=buf168)
            del arg112_1
            del buf167
            assert_size_stride(arg113_1, (18, ), (1, ), 'input')
            buf169 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf170 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_12, conv_kernel_layer_13], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf168, arg113_1, buf169, buf170, 1024, 9, stream=raw_stream0)
            buf173 = reinterpret_tensor(buf164, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf164  # reuse
            buf171 = reinterpret_tensor(buf173, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_12, pad_4, windows_8, windows_9, conv_kernel_layer_12, conv_kernel_layer_13, conv_kernel_layer_14, weights_4, mul_4, conv_out_layer_13], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf161, buf168, arg113_1, buf169, buf170, buf171, 1024, 64, 9, stream=raw_stream0)
            del arg113_1
            del buf161
            del buf168
            del buf169
            del buf170
            buf172 = reinterpret_tensor(buf173, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_16, permute_4, context_layer_17], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf160, buf172, 65536, stream=raw_stream0)
            del buf160
            assert_size_stride(arg116_1, (256, 256), (1, 256), 'input')
            del buf171
            del buf172
            buf174 = reinterpret_tensor(buf162, (512, 256), (256, 1), 0); del buf162  # reuse
            # Topologically Sorted Source Nodes: [context_layer_19, hidden_states_33], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf173, (512, 256), (256, 1), 0), reinterpret_tensor(arg116_1, (256, 256), (256, 1), 0), out=buf174)
            del arg116_1
            del buf173
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf178 = reinterpret_tensor(buf174, (4, 128, 256), (32768, 256, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_33, add_17, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf178, arg117_1, buf149, arg118_1, arg119_1, 512, 256, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            del buf149
            assert_size_stride(arg120_1, (1024, 256), (1, 1024), 'input')
            buf179 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf178, (512, 256), (256, 1), 0), reinterpret_tensor(arg120_1, (256, 1024), (1024, 1), 0), out=buf179)
            del arg120_1
            assert_size_stride(arg121_1, (1024, ), (1, ), 'input')
            buf180 = reinterpret_tensor(buf179, (4, 128, 1024), (131072, 1024, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf180, arg121_1, 524288, stream=raw_stream0)
            del arg121_1
            assert_size_stride(arg122_1, (256, 1024), (1, 256), 'input')
            buf181 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37, hidden_states_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf180, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg122_1, (1024, 256), (256, 1), 0), out=buf181)
            del arg122_1
            del buf180
            assert_size_stride_grouped((arg123_1, arg124_1, arg125_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf185 = reinterpret_tensor(buf181, (4, 128, 256), (32768, 256, 1), 0); del buf181  # reuse
            buf198 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_38, add_18, hidden_states_40, transpose_30, x_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf185, arg123_1, buf178, arg124_1, arg125_1, buf198, 512, 256, stream=raw_stream0)
            del arg123_1
            del arg124_1
            del arg125_1
            assert_size_stride(arg133_1, (128, 256), (1, 128), 'input')
            buf186 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf185, (512, 256), (256, 1), 0), reinterpret_tensor(arg133_1, (256, 128), (128, 1), 0), out=buf186)
            del arg133_1
            assert_size_stride(arg126_1, (128, 256), (1, 128), 'input')
            buf187 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf185, (512, 256), (256, 1), 0), reinterpret_tensor(arg126_1, (256, 128), (128, 1), 0), out=buf187)
            del arg126_1
            assert_size_stride(arg134_1, (128, ), (1, ), 'input')
            buf188 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, view_20, query_layer_5, attention_scores_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg134_1, buf186, buf188, 65536, stream=raw_stream0)
            assert_size_stride(arg127_1, (128, ), (1, ), 'input')
            buf189 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_5, view_21, key_layer_5, transpose_35, attention_scores_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg127_1, buf187, buf189, 512, 128, stream=raw_stream0)
            del arg127_1
            del buf187
            buf190 = reinterpret_tensor(buf178, (8, 128, 128), (16384, 128, 1), 0); del buf178  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, view_20, query_layer_5, attention_scores_15, mixed_key_layer_5, view_21, key_layer_5, transpose_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf188, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf189, (8, 64, 128), (8192, 128, 1), 0), out=buf190)
            buf194 = reinterpret_tensor(buf190, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf194, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg128_1, (128, 256), (1, 128), 'input')
            buf193 = reinterpret_tensor(buf189, (512, 128), (128, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_5], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf185, (512, 256), (256, 1), 0), reinterpret_tensor(arg128_1, (256, 128), (128, 1), 0), out=buf193)
            del arg128_1
            assert_size_stride(arg129_1, (128, ), (1, ), 'input')
            buf195 = buf188; del buf188  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_5, view_22, value_layer_5, context_layer_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg129_1, buf193, buf195, 65536, stream=raw_stream0)
            del arg129_1
            buf196 = reinterpret_tensor(buf193, (8, 128, 64), (8192, 64, 1), 0); del buf193  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_15, attention_scores_16, attention_scores_17, attention_probs_10, context_layer_20, mixed_value_layer_5, view_22, value_layer_5], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf194, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf195, (8, 128, 64), (8192, 64, 1), 0), out=buf196)
            del buf194
            assert_size_stride_grouped((arg138_1, arg137_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf197 = reinterpret_tensor(buf195, (512, 128), (128, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_15], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg138_1, reinterpret_tensor(buf185, (512, 256), (256, 1), 0), reinterpret_tensor(arg137_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf197)
            del arg137_1
            del arg138_1
            assert_size_stride(arg130_1, (256, 1, 9), (1, 1, 256), 'input')
            buf199 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_30, x_15], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg130_1, buf199, 256, 9, stream=raw_stream0)
            del arg130_1
            # Topologically Sorted Source Nodes: [transpose_30, x_15], Original ATen: [aten.transpose, aten.convolution]
            buf200 = extern_kernels.convolution(buf198, buf199, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf200, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf199
            assert_size_stride(arg131_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf201 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg131_1, buf201, 128, 256, stream=raw_stream0)
            del arg131_1
            # Topologically Sorted Source Nodes: [x_16], Original ATen: [aten.convolution]
            buf202 = extern_kernels.convolution(buf200, buf201, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf202, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf201
            assert_size_stride(arg132_1, (128, 1), (1, 1), 'input')
            buf203 = reinterpret_tensor(buf186, (4, 128, 128), (16384, 128, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_17, conv_attn_layer_5, conv_kernel_layer_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf203, buf202, arg132_1, arg134_1, 512, 128, stream=raw_stream0)
            del arg132_1
            del arg134_1
            del buf202
            assert_size_stride(arg135_1, (18, 128), (1, 18), 'input')
            buf204 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_5, x_17, conv_attn_layer_5, conv_kernel_layer_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf203, (512, 128), (128, 1), 0), reinterpret_tensor(arg135_1, (128, 18), (18, 1), 0), out=buf204)
            del arg135_1
            del buf203
            assert_size_stride(arg136_1, (18, ), (1, ), 'input')
            buf205 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf206 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_15, conv_kernel_layer_16], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf204, arg136_1, buf205, buf206, 1024, 9, stream=raw_stream0)
            buf209 = reinterpret_tensor(buf200, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf200  # reuse
            buf207 = reinterpret_tensor(buf209, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_15, pad_5, windows_10, windows_11, conv_kernel_layer_15, conv_kernel_layer_16, conv_kernel_layer_17, weights_5, mul_5, conv_out_layer_16], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf197, buf204, arg136_1, buf205, buf206, buf207, 1024, 64, 9, stream=raw_stream0)
            del arg136_1
            del buf197
            del buf204
            del buf205
            del buf206
            buf208 = reinterpret_tensor(buf209, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_20, permute_5, context_layer_21], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf196, buf208, 65536, stream=raw_stream0)
            del buf196
            assert_size_stride(arg139_1, (256, 256), (1, 256), 'input')
            del buf207
            del buf208
            buf210 = reinterpret_tensor(buf198, (512, 256), (256, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [context_layer_23, hidden_states_41], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf209, (512, 256), (256, 1), 0), reinterpret_tensor(arg139_1, (256, 256), (256, 1), 0), out=buf210)
            del arg139_1
            del buf209
            assert_size_stride_grouped((arg140_1, arg141_1, arg142_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf214 = reinterpret_tensor(buf210, (4, 128, 256), (32768, 256, 1), 0); del buf210  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, add_20, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf214, arg140_1, buf185, arg141_1, arg142_1, 512, 256, stream=raw_stream0)
            del arg140_1
            del arg141_1
            del arg142_1
            del buf185
            assert_size_stride(arg143_1, (1024, 256), (1, 1024), 'input')
            buf215 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf214, (512, 256), (256, 1), 0), reinterpret_tensor(arg143_1, (256, 1024), (1024, 1), 0), out=buf215)
            del arg143_1
            assert_size_stride(arg144_1, (1024, ), (1, ), 'input')
            buf216 = reinterpret_tensor(buf215, (4, 128, 1024), (131072, 1024, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf216, arg144_1, 524288, stream=raw_stream0)
            del arg144_1
            assert_size_stride(arg145_1, (256, 1024), (1, 256), 'input')
            buf217 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45, hidden_states_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf216, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg145_1, (1024, 256), (256, 1), 0), out=buf217)
            del arg145_1
            del buf216
            assert_size_stride_grouped((arg146_1, arg147_1, arg148_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf221 = reinterpret_tensor(buf217, (4, 128, 256), (32768, 256, 1), 0); del buf217  # reuse
            buf234 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_46, add_21, hidden_states_48, transpose_36, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf221, arg146_1, buf214, arg147_1, arg148_1, buf234, 512, 256, stream=raw_stream0)
            del arg146_1
            del arg147_1
            del arg148_1
            assert_size_stride(arg156_1, (128, 256), (1, 128), 'input')
            buf222 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf221, (512, 256), (256, 1), 0), reinterpret_tensor(arg156_1, (256, 128), (128, 1), 0), out=buf222)
            del arg156_1
            assert_size_stride(arg149_1, (128, 256), (1, 128), 'input')
            buf223 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf221, (512, 256), (256, 1), 0), reinterpret_tensor(arg149_1, (256, 128), (128, 1), 0), out=buf223)
            del arg149_1
            assert_size_stride(arg157_1, (128, ), (1, ), 'input')
            buf224 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, view_24, query_layer_6, attention_scores_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg157_1, buf222, buf224, 65536, stream=raw_stream0)
            assert_size_stride(arg150_1, (128, ), (1, ), 'input')
            buf225 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_6, view_25, key_layer_6, transpose_41, attention_scores_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg150_1, buf223, buf225, 512, 128, stream=raw_stream0)
            del arg150_1
            del buf223
            buf226 = reinterpret_tensor(buf214, (8, 128, 128), (16384, 128, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, view_24, query_layer_6, attention_scores_18, mixed_key_layer_6, view_25, key_layer_6, transpose_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf224, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf225, (8, 64, 128), (8192, 128, 1), 0), out=buf226)
            buf230 = reinterpret_tensor(buf226, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf230, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg151_1, (128, 256), (1, 128), 'input')
            buf229 = reinterpret_tensor(buf225, (512, 128), (128, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf221, (512, 256), (256, 1), 0), reinterpret_tensor(arg151_1, (256, 128), (128, 1), 0), out=buf229)
            del arg151_1
            assert_size_stride(arg152_1, (128, ), (1, ), 'input')
            buf231 = buf224; del buf224  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_6, view_26, value_layer_6, context_layer_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg152_1, buf229, buf231, 65536, stream=raw_stream0)
            del arg152_1
            buf232 = reinterpret_tensor(buf229, (8, 128, 64), (8192, 64, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_18, attention_scores_19, attention_scores_20, attention_probs_12, context_layer_24, mixed_value_layer_6, view_26, value_layer_6], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf230, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf231, (8, 128, 64), (8192, 64, 1), 0), out=buf232)
            del buf230
            assert_size_stride_grouped((arg161_1, arg160_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf233 = reinterpret_tensor(buf231, (512, 128), (128, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_18], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg161_1, reinterpret_tensor(buf221, (512, 256), (256, 1), 0), reinterpret_tensor(arg160_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf233)
            del arg160_1
            del arg161_1
            assert_size_stride(arg153_1, (256, 1, 9), (1, 1, 256), 'input')
            buf235 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_36, x_18], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg153_1, buf235, 256, 9, stream=raw_stream0)
            del arg153_1
            # Topologically Sorted Source Nodes: [transpose_36, x_18], Original ATen: [aten.transpose, aten.convolution]
            buf236 = extern_kernels.convolution(buf234, buf235, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf236, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf235
            assert_size_stride(arg154_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf237 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg154_1, buf237, 128, 256, stream=raw_stream0)
            del arg154_1
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            buf238 = extern_kernels.convolution(buf236, buf237, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf238, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf237
            assert_size_stride(arg155_1, (128, 1), (1, 1), 'input')
            buf239 = reinterpret_tensor(buf222, (4, 128, 128), (16384, 128, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_20, conv_attn_layer_6, conv_kernel_layer_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf239, buf238, arg155_1, arg157_1, 512, 128, stream=raw_stream0)
            del arg155_1
            del arg157_1
            del buf238
            assert_size_stride(arg158_1, (18, 128), (1, 18), 'input')
            buf240 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_6, x_20, conv_attn_layer_6, conv_kernel_layer_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf239, (512, 128), (128, 1), 0), reinterpret_tensor(arg158_1, (128, 18), (18, 1), 0), out=buf240)
            del arg158_1
            del buf239
            assert_size_stride(arg159_1, (18, ), (1, ), 'input')
            buf241 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf242 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_18, conv_kernel_layer_19], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf240, arg159_1, buf241, buf242, 1024, 9, stream=raw_stream0)
            buf245 = reinterpret_tensor(buf236, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf236  # reuse
            buf243 = reinterpret_tensor(buf245, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_18, pad_6, windows_12, windows_13, conv_kernel_layer_18, conv_kernel_layer_19, conv_kernel_layer_20, weights_6, mul_6, conv_out_layer_19], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf233, buf240, arg159_1, buf241, buf242, buf243, 1024, 64, 9, stream=raw_stream0)
            del arg159_1
            del buf233
            del buf240
            del buf241
            del buf242
            buf244 = reinterpret_tensor(buf245, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_24, permute_6, context_layer_25], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf232, buf244, 65536, stream=raw_stream0)
            del buf232
            assert_size_stride(arg162_1, (256, 256), (1, 256), 'input')
            del buf243
            del buf244
            buf246 = reinterpret_tensor(buf234, (512, 256), (256, 1), 0); del buf234  # reuse
            # Topologically Sorted Source Nodes: [context_layer_27, hidden_states_49], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf245, (512, 256), (256, 1), 0), reinterpret_tensor(arg162_1, (256, 256), (256, 1), 0), out=buf246)
            del arg162_1
            del buf245
            assert_size_stride_grouped((arg163_1, arg164_1, arg165_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf250 = reinterpret_tensor(buf246, (4, 128, 256), (32768, 256, 1), 0); del buf246  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_49, add_23, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf250, arg163_1, buf221, arg164_1, arg165_1, 512, 256, stream=raw_stream0)
            del arg163_1
            del arg164_1
            del arg165_1
            del buf221
            assert_size_stride(arg166_1, (1024, 256), (1, 1024), 'input')
            buf251 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf250, (512, 256), (256, 1), 0), reinterpret_tensor(arg166_1, (256, 1024), (1024, 1), 0), out=buf251)
            del arg166_1
            assert_size_stride(arg167_1, (1024, ), (1, ), 'input')
            buf252 = reinterpret_tensor(buf251, (4, 128, 1024), (131072, 1024, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf252, arg167_1, 524288, stream=raw_stream0)
            del arg167_1
            assert_size_stride(arg168_1, (256, 1024), (1, 256), 'input')
            buf253 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53, hidden_states_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf252, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg168_1, (1024, 256), (256, 1), 0), out=buf253)
            del arg168_1
            del buf252
            assert_size_stride_grouped((arg169_1, arg170_1, arg171_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf257 = reinterpret_tensor(buf253, (4, 128, 256), (32768, 256, 1), 0); del buf253  # reuse
            buf270 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_54, add_24, hidden_states_56, transpose_42, x_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf257, arg169_1, buf250, arg170_1, arg171_1, buf270, 512, 256, stream=raw_stream0)
            del arg169_1
            del arg170_1
            del arg171_1
            assert_size_stride(arg179_1, (128, 256), (1, 128), 'input')
            buf258 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf257, (512, 256), (256, 1), 0), reinterpret_tensor(arg179_1, (256, 128), (128, 1), 0), out=buf258)
            del arg179_1
            assert_size_stride(arg172_1, (128, 256), (1, 128), 'input')
            buf259 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf257, (512, 256), (256, 1), 0), reinterpret_tensor(arg172_1, (256, 128), (128, 1), 0), out=buf259)
            del arg172_1
            assert_size_stride(arg180_1, (128, ), (1, ), 'input')
            buf260 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, view_28, query_layer_7, attention_scores_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg180_1, buf258, buf260, 65536, stream=raw_stream0)
            assert_size_stride(arg173_1, (128, ), (1, ), 'input')
            buf261 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_7, view_29, key_layer_7, transpose_47, attention_scores_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg173_1, buf259, buf261, 512, 128, stream=raw_stream0)
            del arg173_1
            del buf259
            buf262 = reinterpret_tensor(buf250, (8, 128, 128), (16384, 128, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, view_28, query_layer_7, attention_scores_21, mixed_key_layer_7, view_29, key_layer_7, transpose_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf260, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf261, (8, 64, 128), (8192, 128, 1), 0), out=buf262)
            buf266 = reinterpret_tensor(buf262, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf266, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg174_1, (128, 256), (1, 128), 'input')
            buf265 = reinterpret_tensor(buf261, (512, 128), (128, 1), 0); del buf261  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_7], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf257, (512, 256), (256, 1), 0), reinterpret_tensor(arg174_1, (256, 128), (128, 1), 0), out=buf265)
            del arg174_1
            assert_size_stride(arg175_1, (128, ), (1, ), 'input')
            buf267 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_7, view_30, value_layer_7, context_layer_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg175_1, buf265, buf267, 65536, stream=raw_stream0)
            del arg175_1
            buf268 = reinterpret_tensor(buf265, (8, 128, 64), (8192, 64, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_21, attention_scores_22, attention_scores_23, attention_probs_14, context_layer_28, mixed_value_layer_7, view_30, value_layer_7], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf266, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf267, (8, 128, 64), (8192, 64, 1), 0), out=buf268)
            del buf266
            assert_size_stride_grouped((arg184_1, arg183_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf269 = reinterpret_tensor(buf267, (512, 128), (128, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_21], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg184_1, reinterpret_tensor(buf257, (512, 256), (256, 1), 0), reinterpret_tensor(arg183_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf269)
            del arg183_1
            del arg184_1
            assert_size_stride(arg176_1, (256, 1, 9), (1, 1, 256), 'input')
            buf271 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_42, x_21], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg176_1, buf271, 256, 9, stream=raw_stream0)
            del arg176_1
            # Topologically Sorted Source Nodes: [transpose_42, x_21], Original ATen: [aten.transpose, aten.convolution]
            buf272 = extern_kernels.convolution(buf270, buf271, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf272, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf271
            assert_size_stride(arg177_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf273 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg177_1, buf273, 128, 256, stream=raw_stream0)
            del arg177_1
            # Topologically Sorted Source Nodes: [x_22], Original ATen: [aten.convolution]
            buf274 = extern_kernels.convolution(buf272, buf273, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf274, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf273
            assert_size_stride(arg178_1, (128, 1), (1, 1), 'input')
            buf275 = reinterpret_tensor(buf258, (4, 128, 128), (16384, 128, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_23, conv_attn_layer_7, conv_kernel_layer_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf275, buf274, arg178_1, arg180_1, 512, 128, stream=raw_stream0)
            del arg178_1
            del arg180_1
            del buf274
            assert_size_stride(arg181_1, (18, 128), (1, 18), 'input')
            buf276 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_7, x_23, conv_attn_layer_7, conv_kernel_layer_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf275, (512, 128), (128, 1), 0), reinterpret_tensor(arg181_1, (128, 18), (18, 1), 0), out=buf276)
            del arg181_1
            del buf275
            assert_size_stride(arg182_1, (18, ), (1, ), 'input')
            buf277 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf278 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_21, conv_kernel_layer_22], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf276, arg182_1, buf277, buf278, 1024, 9, stream=raw_stream0)
            buf281 = reinterpret_tensor(buf272, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf272  # reuse
            buf279 = reinterpret_tensor(buf281, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_21, pad_7, windows_14, windows_15, conv_kernel_layer_21, conv_kernel_layer_22, conv_kernel_layer_23, weights_7, mul_7, conv_out_layer_22], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf269, buf276, arg182_1, buf277, buf278, buf279, 1024, 64, 9, stream=raw_stream0)
            del arg182_1
            del buf269
            del buf276
            del buf277
            del buf278
            buf280 = reinterpret_tensor(buf281, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_28, permute_7, context_layer_29], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf268, buf280, 65536, stream=raw_stream0)
            del buf268
            assert_size_stride(arg185_1, (256, 256), (1, 256), 'input')
            del buf279
            del buf280
            buf282 = reinterpret_tensor(buf270, (512, 256), (256, 1), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [context_layer_31, hidden_states_57], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf281, (512, 256), (256, 1), 0), reinterpret_tensor(arg185_1, (256, 256), (256, 1), 0), out=buf282)
            del arg185_1
            del buf281
            assert_size_stride_grouped((arg186_1, arg187_1, arg188_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf286 = reinterpret_tensor(buf282, (4, 128, 256), (32768, 256, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_57, add_26, hidden_states_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf286, arg186_1, buf257, arg187_1, arg188_1, 512, 256, stream=raw_stream0)
            del arg186_1
            del arg187_1
            del arg188_1
            del buf257
            assert_size_stride(arg189_1, (1024, 256), (1, 1024), 'input')
            buf287 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf286, (512, 256), (256, 1), 0), reinterpret_tensor(arg189_1, (256, 1024), (1024, 1), 0), out=buf287)
            del arg189_1
            assert_size_stride(arg190_1, (1024, ), (1, ), 'input')
            buf288 = reinterpret_tensor(buf287, (4, 128, 1024), (131072, 1024, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf288, arg190_1, 524288, stream=raw_stream0)
            del arg190_1
            assert_size_stride(arg191_1, (256, 1024), (1, 256), 'input')
            buf289 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61, hidden_states_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf288, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg191_1, (1024, 256), (256, 1), 0), out=buf289)
            del arg191_1
            del buf288
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf293 = reinterpret_tensor(buf289, (4, 128, 256), (32768, 256, 1), 0); del buf289  # reuse
            buf306 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_62, add_27, hidden_states_64, transpose_48, x_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf293, arg192_1, buf286, arg193_1, arg194_1, buf306, 512, 256, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            assert_size_stride(arg202_1, (128, 256), (1, 128), 'input')
            buf294 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf293, (512, 256), (256, 1), 0), reinterpret_tensor(arg202_1, (256, 128), (128, 1), 0), out=buf294)
            del arg202_1
            assert_size_stride(arg195_1, (128, 256), (1, 128), 'input')
            buf295 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf293, (512, 256), (256, 1), 0), reinterpret_tensor(arg195_1, (256, 128), (128, 1), 0), out=buf295)
            del arg195_1
            assert_size_stride(arg203_1, (128, ), (1, ), 'input')
            buf296 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, view_32, query_layer_8, attention_scores_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg203_1, buf294, buf296, 65536, stream=raw_stream0)
            assert_size_stride(arg196_1, (128, ), (1, ), 'input')
            buf297 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_8, view_33, key_layer_8, transpose_53, attention_scores_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg196_1, buf295, buf297, 512, 128, stream=raw_stream0)
            del arg196_1
            del buf295
            buf298 = reinterpret_tensor(buf286, (8, 128, 128), (16384, 128, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, view_32, query_layer_8, attention_scores_24, mixed_key_layer_8, view_33, key_layer_8, transpose_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf296, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf297, (8, 64, 128), (8192, 128, 1), 0), out=buf298)
            buf302 = reinterpret_tensor(buf298, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf302, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg197_1, (128, 256), (1, 128), 'input')
            buf301 = reinterpret_tensor(buf297, (512, 128), (128, 1), 0); del buf297  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_8], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf293, (512, 256), (256, 1), 0), reinterpret_tensor(arg197_1, (256, 128), (128, 1), 0), out=buf301)
            del arg197_1
            assert_size_stride(arg198_1, (128, ), (1, ), 'input')
            buf303 = buf296; del buf296  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_8, view_34, value_layer_8, context_layer_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg198_1, buf301, buf303, 65536, stream=raw_stream0)
            del arg198_1
            buf304 = reinterpret_tensor(buf301, (8, 128, 64), (8192, 64, 1), 0); del buf301  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_24, attention_scores_25, attention_scores_26, attention_probs_16, context_layer_32, mixed_value_layer_8, view_34, value_layer_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf302, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf303, (8, 128, 64), (8192, 64, 1), 0), out=buf304)
            del buf302
            assert_size_stride_grouped((arg207_1, arg206_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf305 = reinterpret_tensor(buf303, (512, 128), (128, 1), 0); del buf303  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_24], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg207_1, reinterpret_tensor(buf293, (512, 256), (256, 1), 0), reinterpret_tensor(arg206_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf305)
            del arg206_1
            del arg207_1
            assert_size_stride(arg199_1, (256, 1, 9), (1, 1, 256), 'input')
            buf307 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_48, x_24], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg199_1, buf307, 256, 9, stream=raw_stream0)
            del arg199_1
            # Topologically Sorted Source Nodes: [transpose_48, x_24], Original ATen: [aten.transpose, aten.convolution]
            buf308 = extern_kernels.convolution(buf306, buf307, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf308, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf307
            assert_size_stride(arg200_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf309 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg200_1, buf309, 128, 256, stream=raw_stream0)
            del arg200_1
            # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.convolution]
            buf310 = extern_kernels.convolution(buf308, buf309, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf310, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf309
            assert_size_stride(arg201_1, (128, 1), (1, 1), 'input')
            buf311 = reinterpret_tensor(buf294, (4, 128, 128), (16384, 128, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_26, conv_attn_layer_8, conv_kernel_layer_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf311, buf310, arg201_1, arg203_1, 512, 128, stream=raw_stream0)
            del arg201_1
            del arg203_1
            del buf310
            assert_size_stride(arg204_1, (18, 128), (1, 18), 'input')
            buf312 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_8, x_26, conv_attn_layer_8, conv_kernel_layer_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf311, (512, 128), (128, 1), 0), reinterpret_tensor(arg204_1, (128, 18), (18, 1), 0), out=buf312)
            del arg204_1
            del buf311
            assert_size_stride(arg205_1, (18, ), (1, ), 'input')
            buf313 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf314 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_24, conv_kernel_layer_25], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf312, arg205_1, buf313, buf314, 1024, 9, stream=raw_stream0)
            buf317 = reinterpret_tensor(buf308, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf308  # reuse
            buf315 = reinterpret_tensor(buf317, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_24, pad_8, windows_16, windows_17, conv_kernel_layer_24, conv_kernel_layer_25, conv_kernel_layer_26, weights_8, mul_8, conv_out_layer_25], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf305, buf312, arg205_1, buf313, buf314, buf315, 1024, 64, 9, stream=raw_stream0)
            del arg205_1
            del buf305
            del buf312
            del buf313
            del buf314
            buf316 = reinterpret_tensor(buf317, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_32, permute_8, context_layer_33], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf304, buf316, 65536, stream=raw_stream0)
            del buf304
            assert_size_stride(arg208_1, (256, 256), (1, 256), 'input')
            del buf315
            del buf316
            buf318 = reinterpret_tensor(buf306, (512, 256), (256, 1), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [context_layer_35, hidden_states_65], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf317, (512, 256), (256, 1), 0), reinterpret_tensor(arg208_1, (256, 256), (256, 1), 0), out=buf318)
            del arg208_1
            del buf317
            assert_size_stride_grouped((arg209_1, arg210_1, arg211_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf322 = reinterpret_tensor(buf318, (4, 128, 256), (32768, 256, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_65, add_29, hidden_states_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf322, arg209_1, buf293, arg210_1, arg211_1, 512, 256, stream=raw_stream0)
            del arg209_1
            del arg210_1
            del arg211_1
            del buf293
            assert_size_stride(arg212_1, (1024, 256), (1, 1024), 'input')
            buf323 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf322, (512, 256), (256, 1), 0), reinterpret_tensor(arg212_1, (256, 1024), (1024, 1), 0), out=buf323)
            del arg212_1
            assert_size_stride(arg213_1, (1024, ), (1, ), 'input')
            buf324 = reinterpret_tensor(buf323, (4, 128, 1024), (131072, 1024, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf324, arg213_1, 524288, stream=raw_stream0)
            del arg213_1
            assert_size_stride(arg214_1, (256, 1024), (1, 256), 'input')
            buf325 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69, hidden_states_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf324, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg214_1, (1024, 256), (256, 1), 0), out=buf325)
            del arg214_1
            del buf324
            assert_size_stride_grouped((arg215_1, arg216_1, arg217_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf329 = reinterpret_tensor(buf325, (4, 128, 256), (32768, 256, 1), 0); del buf325  # reuse
            buf342 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_70, add_30, hidden_states_72, transpose_54, x_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf329, arg215_1, buf322, arg216_1, arg217_1, buf342, 512, 256, stream=raw_stream0)
            del arg215_1
            del arg216_1
            del arg217_1
            assert_size_stride(arg225_1, (128, 256), (1, 128), 'input')
            buf330 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf329, (512, 256), (256, 1), 0), reinterpret_tensor(arg225_1, (256, 128), (128, 1), 0), out=buf330)
            del arg225_1
            assert_size_stride(arg218_1, (128, 256), (1, 128), 'input')
            buf331 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf329, (512, 256), (256, 1), 0), reinterpret_tensor(arg218_1, (256, 128), (128, 1), 0), out=buf331)
            del arg218_1
            assert_size_stride(arg226_1, (128, ), (1, ), 'input')
            buf332 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, view_36, query_layer_9, attention_scores_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg226_1, buf330, buf332, 65536, stream=raw_stream0)
            assert_size_stride(arg219_1, (128, ), (1, ), 'input')
            buf333 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_9, view_37, key_layer_9, transpose_59, attention_scores_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg219_1, buf331, buf333, 512, 128, stream=raw_stream0)
            del arg219_1
            del buf331
            buf334 = reinterpret_tensor(buf322, (8, 128, 128), (16384, 128, 1), 0); del buf322  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, view_36, query_layer_9, attention_scores_27, mixed_key_layer_9, view_37, key_layer_9, transpose_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf332, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf333, (8, 64, 128), (8192, 128, 1), 0), out=buf334)
            buf338 = reinterpret_tensor(buf334, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf334  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf338, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg220_1, (128, 256), (1, 128), 'input')
            buf337 = reinterpret_tensor(buf333, (512, 128), (128, 1), 0); del buf333  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf329, (512, 256), (256, 1), 0), reinterpret_tensor(arg220_1, (256, 128), (128, 1), 0), out=buf337)
            del arg220_1
            assert_size_stride(arg221_1, (128, ), (1, ), 'input')
            buf339 = buf332; del buf332  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_9, view_38, value_layer_9, context_layer_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg221_1, buf337, buf339, 65536, stream=raw_stream0)
            del arg221_1
            buf340 = reinterpret_tensor(buf337, (8, 128, 64), (8192, 64, 1), 0); del buf337  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_27, attention_scores_28, attention_scores_29, attention_probs_18, context_layer_36, mixed_value_layer_9, view_38, value_layer_9], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf338, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf339, (8, 128, 64), (8192, 64, 1), 0), out=buf340)
            del buf338
            assert_size_stride_grouped((arg230_1, arg229_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf341 = reinterpret_tensor(buf339, (512, 128), (128, 1), 0); del buf339  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_27], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg230_1, reinterpret_tensor(buf329, (512, 256), (256, 1), 0), reinterpret_tensor(arg229_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf341)
            del arg229_1
            del arg230_1
            assert_size_stride(arg222_1, (256, 1, 9), (1, 1, 256), 'input')
            buf343 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_54, x_27], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg222_1, buf343, 256, 9, stream=raw_stream0)
            del arg222_1
            # Topologically Sorted Source Nodes: [transpose_54, x_27], Original ATen: [aten.transpose, aten.convolution]
            buf344 = extern_kernels.convolution(buf342, buf343, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf344, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf343
            assert_size_stride(arg223_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf345 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg223_1, buf345, 128, 256, stream=raw_stream0)
            del arg223_1
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            buf346 = extern_kernels.convolution(buf344, buf345, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf346, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf345
            assert_size_stride(arg224_1, (128, 1), (1, 1), 'input')
            buf347 = reinterpret_tensor(buf330, (4, 128, 128), (16384, 128, 1), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_29, conv_attn_layer_9, conv_kernel_layer_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf347, buf346, arg224_1, arg226_1, 512, 128, stream=raw_stream0)
            del arg224_1
            del arg226_1
            del buf346
            assert_size_stride(arg227_1, (18, 128), (1, 18), 'input')
            buf348 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_9, x_29, conv_attn_layer_9, conv_kernel_layer_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf347, (512, 128), (128, 1), 0), reinterpret_tensor(arg227_1, (128, 18), (18, 1), 0), out=buf348)
            del arg227_1
            del buf347
            assert_size_stride(arg228_1, (18, ), (1, ), 'input')
            buf349 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf350 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_27, conv_kernel_layer_28], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf348, arg228_1, buf349, buf350, 1024, 9, stream=raw_stream0)
            buf353 = reinterpret_tensor(buf344, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf344  # reuse
            buf351 = reinterpret_tensor(buf353, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_27, pad_9, windows_18, windows_19, conv_kernel_layer_27, conv_kernel_layer_28, conv_kernel_layer_29, weights_9, mul_9, conv_out_layer_28], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf341, buf348, arg228_1, buf349, buf350, buf351, 1024, 64, 9, stream=raw_stream0)
            del arg228_1
            del buf341
            del buf348
            del buf349
            del buf350
            buf352 = reinterpret_tensor(buf353, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_36, permute_9, context_layer_37], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf340, buf352, 65536, stream=raw_stream0)
            del buf340
            assert_size_stride(arg231_1, (256, 256), (1, 256), 'input')
            del buf351
            del buf352
            buf354 = reinterpret_tensor(buf342, (512, 256), (256, 1), 0); del buf342  # reuse
            # Topologically Sorted Source Nodes: [context_layer_39, hidden_states_73], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf353, (512, 256), (256, 1), 0), reinterpret_tensor(arg231_1, (256, 256), (256, 1), 0), out=buf354)
            del arg231_1
            del buf353
            assert_size_stride_grouped((arg232_1, arg233_1, arg234_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf358 = reinterpret_tensor(buf354, (4, 128, 256), (32768, 256, 1), 0); del buf354  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_73, add_32, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf358, arg232_1, buf329, arg233_1, arg234_1, 512, 256, stream=raw_stream0)
            del arg232_1
            del arg233_1
            del arg234_1
            del buf329
            assert_size_stride(arg235_1, (1024, 256), (1, 1024), 'input')
            buf359 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf358, (512, 256), (256, 1), 0), reinterpret_tensor(arg235_1, (256, 1024), (1024, 1), 0), out=buf359)
            del arg235_1
            assert_size_stride(arg236_1, (1024, ), (1, ), 'input')
            buf360 = reinterpret_tensor(buf359, (4, 128, 1024), (131072, 1024, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf360, arg236_1, 524288, stream=raw_stream0)
            del arg236_1
            assert_size_stride(arg237_1, (256, 1024), (1, 256), 'input')
            buf361 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77, hidden_states_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf360, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg237_1, (1024, 256), (256, 1), 0), out=buf361)
            del arg237_1
            del buf360
            assert_size_stride_grouped((arg238_1, arg239_1, arg240_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf365 = reinterpret_tensor(buf361, (4, 128, 256), (32768, 256, 1), 0); del buf361  # reuse
            buf378 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_78, add_33, hidden_states_80, transpose_60, x_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf365, arg238_1, buf358, arg239_1, arg240_1, buf378, 512, 256, stream=raw_stream0)
            del arg238_1
            del arg239_1
            del arg240_1
            assert_size_stride(arg248_1, (128, 256), (1, 128), 'input')
            buf366 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf365, (512, 256), (256, 1), 0), reinterpret_tensor(arg248_1, (256, 128), (128, 1), 0), out=buf366)
            del arg248_1
            assert_size_stride(arg241_1, (128, 256), (1, 128), 'input')
            buf367 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf365, (512, 256), (256, 1), 0), reinterpret_tensor(arg241_1, (256, 128), (128, 1), 0), out=buf367)
            del arg241_1
            assert_size_stride(arg249_1, (128, ), (1, ), 'input')
            buf368 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, view_40, query_layer_10, attention_scores_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg249_1, buf366, buf368, 65536, stream=raw_stream0)
            assert_size_stride(arg242_1, (128, ), (1, ), 'input')
            buf369 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_10, view_41, key_layer_10, transpose_65, attention_scores_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg242_1, buf367, buf369, 512, 128, stream=raw_stream0)
            del arg242_1
            del buf367
            buf370 = reinterpret_tensor(buf358, (8, 128, 128), (16384, 128, 1), 0); del buf358  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, view_40, query_layer_10, attention_scores_30, mixed_key_layer_10, view_41, key_layer_10, transpose_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf368, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf369, (8, 64, 128), (8192, 128, 1), 0), out=buf370)
            buf374 = reinterpret_tensor(buf370, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf374, arg1_1, 1024, 128, stream=raw_stream0)
            assert_size_stride(arg243_1, (128, 256), (1, 128), 'input')
            buf373 = reinterpret_tensor(buf369, (512, 128), (128, 1), 0); del buf369  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf365, (512, 256), (256, 1), 0), reinterpret_tensor(arg243_1, (256, 128), (128, 1), 0), out=buf373)
            del arg243_1
            assert_size_stride(arg244_1, (128, ), (1, ), 'input')
            buf375 = buf368; del buf368  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_10, view_42, value_layer_10, context_layer_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg244_1, buf373, buf375, 65536, stream=raw_stream0)
            del arg244_1
            buf376 = reinterpret_tensor(buf373, (8, 128, 64), (8192, 64, 1), 0); del buf373  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_30, attention_scores_31, attention_scores_32, attention_probs_20, context_layer_40, mixed_value_layer_10, view_42, value_layer_10], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf374, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf375, (8, 128, 64), (8192, 64, 1), 0), out=buf376)
            del buf374
            assert_size_stride_grouped((arg253_1, arg252_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf377 = reinterpret_tensor(buf375, (512, 128), (128, 1), 0); del buf375  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_30], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg253_1, reinterpret_tensor(buf365, (512, 256), (256, 1), 0), reinterpret_tensor(arg252_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf377)
            del arg252_1
            del arg253_1
            assert_size_stride(arg245_1, (256, 1, 9), (1, 1, 256), 'input')
            buf379 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_60, x_30], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg245_1, buf379, 256, 9, stream=raw_stream0)
            del arg245_1
            # Topologically Sorted Source Nodes: [transpose_60, x_30], Original ATen: [aten.transpose, aten.convolution]
            buf380 = extern_kernels.convolution(buf378, buf379, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf380, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf379
            assert_size_stride(arg246_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf381 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg246_1, buf381, 128, 256, stream=raw_stream0)
            del arg246_1
            # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.convolution]
            buf382 = extern_kernels.convolution(buf380, buf381, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf382, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf381
            assert_size_stride(arg247_1, (128, 1), (1, 1), 'input')
            buf383 = reinterpret_tensor(buf366, (4, 128, 128), (16384, 128, 1), 0); del buf366  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_32, conv_attn_layer_10, conv_kernel_layer_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf383, buf382, arg247_1, arg249_1, 512, 128, stream=raw_stream0)
            del arg247_1
            del arg249_1
            del buf382
            assert_size_stride(arg250_1, (18, 128), (1, 18), 'input')
            buf384 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_10, x_32, conv_attn_layer_10, conv_kernel_layer_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf383, (512, 128), (128, 1), 0), reinterpret_tensor(arg250_1, (128, 18), (18, 1), 0), out=buf384)
            del arg250_1
            del buf383
            assert_size_stride(arg251_1, (18, ), (1, ), 'input')
            buf385 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf386 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_30, conv_kernel_layer_31], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf384, arg251_1, buf385, buf386, 1024, 9, stream=raw_stream0)
            buf389 = reinterpret_tensor(buf380, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf380  # reuse
            buf387 = reinterpret_tensor(buf389, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_30, pad_10, windows_20, windows_21, conv_kernel_layer_30, conv_kernel_layer_31, conv_kernel_layer_32, weights_10, mul_10, conv_out_layer_31], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf377, buf384, arg251_1, buf385, buf386, buf387, 1024, 64, 9, stream=raw_stream0)
            del arg251_1
            del buf377
            del buf384
            del buf385
            del buf386
            buf388 = reinterpret_tensor(buf389, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_40, permute_10, context_layer_41], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf376, buf388, 65536, stream=raw_stream0)
            del buf376
            assert_size_stride(arg254_1, (256, 256), (1, 256), 'input')
            del buf387
            del buf388
            buf390 = reinterpret_tensor(buf378, (512, 256), (256, 1), 0); del buf378  # reuse
            # Topologically Sorted Source Nodes: [context_layer_43, hidden_states_81], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (512, 256), (256, 1), 0), reinterpret_tensor(arg254_1, (256, 256), (256, 1), 0), out=buf390)
            del arg254_1
            del buf389
            assert_size_stride_grouped((arg255_1, arg256_1, arg257_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf394 = reinterpret_tensor(buf390, (4, 128, 256), (32768, 256, 1), 0); del buf390  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_81, add_35, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf394, arg255_1, buf365, arg256_1, arg257_1, 512, 256, stream=raw_stream0)
            del arg255_1
            del arg256_1
            del arg257_1
            del buf365
            assert_size_stride(arg258_1, (1024, 256), (1, 1024), 'input')
            buf395 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf394, (512, 256), (256, 1), 0), reinterpret_tensor(arg258_1, (256, 1024), (1024, 1), 0), out=buf395)
            del arg258_1
            assert_size_stride(arg259_1, (1024, ), (1, ), 'input')
            buf396 = reinterpret_tensor(buf395, (4, 128, 1024), (131072, 1024, 1), 0); del buf395  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf396, arg259_1, 524288, stream=raw_stream0)
            del arg259_1
            assert_size_stride(arg260_1, (256, 1024), (1, 256), 'input')
            buf397 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85, hidden_states_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf396, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg260_1, (1024, 256), (256, 1), 0), out=buf397)
            del arg260_1
            del buf396
            assert_size_stride_grouped((arg261_1, arg262_1, arg263_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf401 = reinterpret_tensor(buf397, (4, 128, 256), (32768, 256, 1), 0); del buf397  # reuse
            buf414 = empty_strided_cuda((4, 256, 128), (32768, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_86, add_36, hidden_states_88, transpose_66, x_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_transpose_13.run(buf401, arg261_1, buf394, arg262_1, arg263_1, buf414, 512, 256, stream=raw_stream0)
            del arg261_1
            del arg262_1
            del arg263_1
            assert_size_stride(arg271_1, (128, 256), (1, 128), 'input')
            buf402 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf401, (512, 256), (256, 1), 0), reinterpret_tensor(arg271_1, (256, 128), (128, 1), 0), out=buf402)
            del arg271_1
            assert_size_stride(arg264_1, (128, 256), (1, 128), 'input')
            buf403 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf401, (512, 256), (256, 1), 0), reinterpret_tensor(arg264_1, (256, 128), (128, 1), 0), out=buf403)
            del arg264_1
            assert_size_stride(arg272_1, (128, ), (1, ), 'input')
            buf404 = empty_strided_cuda((4, 2, 128, 64), (16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, view_44, query_layer_11, attention_scores_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg272_1, buf402, buf404, 65536, stream=raw_stream0)
            assert_size_stride(arg265_1, (128, ), (1, ), 'input')
            buf405 = empty_strided_cuda((4, 2, 64, 128), (16384, 8192, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_key_layer_11, view_45, key_layer_11, transpose_71, attention_scores_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_2.run(arg265_1, buf403, buf405, 512, 128, stream=raw_stream0)
            del arg265_1
            del buf403
            buf406 = reinterpret_tensor(buf394, (8, 128, 128), (16384, 128, 1), 0); del buf394  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, view_44, query_layer_11, attention_scores_33, mixed_key_layer_11, view_45, key_layer_11, transpose_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf404, (8, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf405, (8, 64, 128), (8192, 128, 1), 0), out=buf406)
            buf410 = reinterpret_tensor(buf406, (4, 2, 128, 128), (32768, 16384, 128, 1), 0); del buf406  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_add_arange_bitwise_and_div_expand_ge_index_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_zeros_3.run(buf410, arg1_1, 1024, 128, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg266_1, (128, 256), (1, 128), 'input')
            buf409 = reinterpret_tensor(buf405, (512, 128), (128, 1), 0); del buf405  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_11], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf401, (512, 256), (256, 1), 0), reinterpret_tensor(arg266_1, (256, 128), (128, 1), 0), out=buf409)
            del arg266_1
            assert_size_stride(arg267_1, (128, ), (1, ), 'input')
            buf411 = buf404; del buf404  # reuse
            # Topologically Sorted Source Nodes: [mixed_value_layer_11, view_46, value_layer_11, context_layer_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_transpose_view_1.run(arg267_1, buf409, buf411, 65536, stream=raw_stream0)
            del arg267_1
            buf412 = reinterpret_tensor(buf409, (8, 128, 64), (8192, 64, 1), 0); del buf409  # reuse
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_6, result_2, attention_mask_1, zeros, mask, attention_scores_33, attention_scores_34, attention_scores_35, attention_probs_22, context_layer_44, mixed_value_layer_11, view_46, value_layer_11], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.zeros, aten.scalar_tensor, aten.where, aten.view, aten.div, aten._softmax, aten.addmm, aten._unsafe_view, aten.transpose, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf410, (8, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf411, (8, 128, 64), (8192, 64, 1), 0), out=buf412)
            del buf410
            assert_size_stride_grouped((arg276_1, arg275_1), ((128, ), (128, 256)), ((1, ), (1, 128)), 'input')
            buf413 = reinterpret_tensor(buf411, (512, 128), (128, 1), 0); del buf411  # reuse
            # Topologically Sorted Source Nodes: [conv_out_layer_33], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg276_1, reinterpret_tensor(buf401, (512, 256), (256, 1), 0), reinterpret_tensor(arg275_1, (256, 128), (128, 1), 0), alpha=1, beta=1, out=buf413)
            del arg275_1
            del arg276_1
            assert_size_stride(arg268_1, (256, 1, 9), (1, 1, 256), 'input')
            buf415 = empty_strided_cuda((256, 1, 9), (9, 9, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_66, x_33], Original ATen: [aten.transpose, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_transpose_5.run(arg268_1, buf415, 256, 9, stream=raw_stream0)
            del arg268_1
            # Topologically Sorted Source Nodes: [transpose_66, x_33], Original ATen: [aten.transpose, aten.convolution]
            buf416 = extern_kernels.convolution(buf414, buf415, stride=(1,), padding=(4,), dilation=(1,), transposed=False, output_padding=(0,), groups=256, bias=None)
            assert_tensor_metadata(buf416, (4, 256, 128), (32768, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf415
            assert_size_stride(arg269_1, (128, 256, 1), (1, 128, 32768), 'input')
            buf417 = empty_strided_cuda((128, 256, 1), (256, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_6.run(arg269_1, buf417, 128, 256, stream=raw_stream0)
            del arg269_1
            # Topologically Sorted Source Nodes: [x_34], Original ATen: [aten.convolution]
            buf418 = extern_kernels.convolution(buf416, buf417, stride=(1,), padding=(0,), dilation=(1,), transposed=False, output_padding=(0,), groups=1, bias=None)
            assert_tensor_metadata(buf418, (4, 128, 128), (16384, 128, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del buf417
            assert_size_stride(arg270_1, (128, 1), (1, 1), 'input')
            buf419 = reinterpret_tensor(buf402, (4, 128, 128), (16384, 128, 1), 0); del buf402  # reuse
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_35, conv_attn_layer_11, conv_kernel_layer_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_mul_transpose_7.run(buf419, buf418, arg270_1, arg272_1, 512, 128, stream=raw_stream0)
            del arg270_1
            del arg272_1
            del buf418
            assert_size_stride(arg273_1, (18, 128), (1, 18), 'input')
            buf420 = empty_strided_cuda((512, 18), (18, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mixed_query_layer_11, x_35, conv_attn_layer_11, conv_kernel_layer_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.transpose, aten.mul, aten.clone, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf419, (512, 128), (128, 1), 0), reinterpret_tensor(arg273_1, (128, 18), (18, 1), 0), out=buf420)
            del arg273_1
            del buf419
            assert_size_stride(arg274_1, (18, ), (1, ), 'input')
            buf421 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            buf422 = empty_strided_cuda((1024, 1, 1), (1, 1024, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [conv_kernel_layer_33, conv_kernel_layer_34], Original ATen: [aten._unsafe_view, aten.add, aten.view, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_prepare_softmax_online_view_8.run(buf420, arg274_1, buf421, buf422, 1024, 9, stream=raw_stream0)
            buf425 = reinterpret_tensor(buf416, (4, 128, 4, 64), (32768, 256, 64, 1), 0); del buf416  # reuse
            buf423 = reinterpret_tensor(buf425, (4, 128, 2, 64), (32768, 256, 64, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [conv_out_layer_33, pad_11, windows_22, windows_23, conv_kernel_layer_33, conv_kernel_layer_34, conv_kernel_layer_35, weights_11, mul_11, conv_out_layer_34], Original ATen: [aten._unsafe_view, aten.constant_pad_nd, aten.unfold, aten.view, aten.add, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_constant_pad_nd_mul_sum_unfold_view_9.run(buf413, buf420, arg274_1, buf421, buf422, buf423, 1024, 64, 9, stream=raw_stream0)
            del arg274_1
            del buf413
            del buf420
            del buf421
            del buf422
            buf424 = reinterpret_tensor(buf425, (4, 128, 2, 64), (32768, 256, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [context_layer_44, permute_11, context_layer_45], Original ATen: [aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_permute_view_10.run(buf412, buf424, 65536, stream=raw_stream0)
            del buf412
            assert_size_stride(arg277_1, (256, 256), (1, 256), 'input')
            del buf423
            del buf424
            buf426 = reinterpret_tensor(buf414, (512, 256), (256, 1), 0); del buf414  # reuse
            # Topologically Sorted Source Nodes: [context_layer_47, hidden_states_89], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf425, (512, 256), (256, 1), 0), reinterpret_tensor(arg277_1, (256, 256), (256, 1), 0), out=buf426)
            del arg277_1
            del buf425
            assert_size_stride_grouped((arg278_1, arg279_1, arg280_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf430 = reinterpret_tensor(buf426, (4, 128, 256), (32768, 256, 1), 0); del buf426  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_89, add_38, hidden_states_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf430, arg278_1, buf401, arg279_1, arg280_1, 512, 256, stream=raw_stream0)
            del arg278_1
            del arg279_1
            del arg280_1
            del buf401
            assert_size_stride(arg281_1, (1024, 256), (1, 1024), 'input')
            buf431 = empty_strided_cuda((512, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf430, (512, 256), (256, 1), 0), reinterpret_tensor(arg281_1, (256, 1024), (1024, 1), 0), out=buf431)
            del arg281_1
            assert_size_stride(arg282_1, (1024, ), (1, ), 'input')
            buf432 = reinterpret_tensor(buf431, (4, 128, 1024), (131072, 1024, 1), 0); del buf431  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_12.run(buf432, arg282_1, 524288, stream=raw_stream0)
            del arg282_1
            assert_size_stride(arg283_1, (256, 1024), (1, 256), 'input')
            buf433 = empty_strided_cuda((512, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93, hidden_states_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf432, (512, 1024), (1024, 1), 0), reinterpret_tensor(arg283_1, (1024, 256), (256, 1), 0), out=buf433)
            del arg283_1
            del buf432
            assert_size_stride_grouped((arg284_1, arg285_1, arg286_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf437 = reinterpret_tensor(buf433, (4, 128, 256), (32768, 256, 1), 0); del buf433  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, add_39, hidden_states_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf437, arg284_1, buf430, arg285_1, arg286_1, 512, 256, stream=raw_stream0)
            del arg284_1
            del arg285_1
            del arg286_1
            del buf430
        return (buf437, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((4, 128), (128, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((4, 128), (128, 1), device='cuda:0', dtype=torch.int64)
    arg2_1 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((30522, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((2, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((256, 128), (1, 256), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((256, 1, 9), (1, 1, 256), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((128, 256, 1), (1, 128, 32768), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((18, 128), (1, 18), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((18, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((128, 256), (1, 128), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((256, 256), (1, 256), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((1024, 256), (1, 1024), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((256, 1024), (1, 256), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

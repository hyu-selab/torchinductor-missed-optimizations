# AOT ID: ['0_forward']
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


# kernel path: /workspace/work/survey/cache/yz/cyzez6ir4n3alozjxnucm5x5awaayj2gc5rneyr4x2fo2y2ezpbj.py
# Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, layer_norm_1], Original ATen: [aten.embedding, aten.native_layer_norm]
# Source node to ATen node mapping:
#   inputs_embeds => embedding
#   layer_norm => add_3, add_4, mul_3, mul_4, rsqrt, sub_2, var_mean
#   layer_norm_1 => add_8, mul_10
# Graph fragment:
#   %primals_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[50304, 512][512, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=embedding]
#   %buf6 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf6]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_4 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_5 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_10 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_10]
#   %primals_11 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_11]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_2, %primals_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%embedding, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %sub_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %primals_4), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %primals_5), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %primals_10), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %primals_11), kwargs = {})
#   return %embedding,%getitem_1,%buf6,%rsqrt,%add_4,%add_8
triton_per_fused_embedding_native_layer_norm_0 = async_compile.triton('triton_per_fused_embedding_native_layer_norm_0', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_embedding_native_layer_norm_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 1536, 'r0_': 794624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_embedding_native_layer_norm_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tl.full([1, 1], 512.0, tl.float32)
    tmp19 = (tmp17 / tmp18)
    tmp20 = tl.full([1, 1], 1e-05, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tmp2 - tmp11
    tmp24 = tmp23 * tmp22
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr0 + (r0_1 + 512*x0), tmp2, xmask)
    tl.store(in_out_ptr0 + (x0), tmp22, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp28, xmask)
    tl.store(out_ptr3 + (r0_1 + 512*x0), tmp32, xmask)
    tl.store(out_ptr1 + (x0), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sa/csa6kykwdmke5bs7xpenwegw7huci76v6tzoux3g6p2lgt6if4mo.py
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_expand_slice_sub_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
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


# kernel path: /workspace/work/survey/cache/i2/ci2jku2iroocrbldgq5nposoepedz4xvk5bzwc3ssin6oxdxayfv.py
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
#   return %buf2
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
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


# kernel path: /workspace/work/survey/cache/gj/cgje3l2z45vp2utjfosjigby3wofj43jvdmd3245wzcuhw7fnnla.py
# Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
# Source node to ATen node mapping:
#   ne => ne
#   packed_sequence_mask => cumsum
#   position_diff => slice_2, slice_3, sub_1
# Graph fragment:
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0" = PlaceHolder[target=cat]
#   %slice_2 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 0, 32), kwargs = {})
#   %slice_3 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 1, 33), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cumsum_ne_slice_sub_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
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


# kernel path: /workspace/work/survey/cache/sd/csdo4s2bexhkutfbf7nlotiotqn4hxxz5ti36tp4tjkelv3c3wwn.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, linear, view, qkv, chunk, cos_3, sin_3, q_rot, q_pass, k_rot, k_pass, mul_3, x1, x2, neg, cat_1, mul_4, q_embed, mul_5, x1_1, x2_1, neg_1, cat_2, mul_6, k_embed, q_embed_1, k_embed_1], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   cat_2 => cat_2
#   chunk => split
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_9 => unsqueeze_10
#   k_embed => add_6
#   k_embed_1 => cat_4
#   k_pass => slice_7
#   k_rot => slice_6
#   linear => view_2
#   mul_3 => mul_5
#   mul_4 => mul_6
#   mul_5 => mul_7
#   mul_6 => mul_8
#   neg => neg
#   neg_1 => neg_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   q_embed => add_5
#   q_embed_1 => cat_3
#   q_pass => slice_5
#   q_rot => slice_4
#   qkv => permute_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   view => view_3
#   x1 => slice_8
#   x1_1 => slice_10
#   x2 => slice_9
#   x2_1 => slice_11
# Graph fragment:
#   %addmm : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=addmm]
#   %primals_3 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=primals_3]
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %primals_3), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 8][256, 8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 8][256, 8, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 8]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 8][512, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 16]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %sin : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 1536]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 192]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 192][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_1, 64, -1), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %slice_4 : Tensor "f32[2, 8, 32, 16][49152, 192, 1536, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_2, 3, 0, 16), kwargs = {})
#   %slice_5 : Tensor "f32[2, 8, 32, 48][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_2, 3, 16, 9223372036854775807), kwargs = {})
#   %slice_6 : Tensor "f32[2, 8, 32, 16][49152, 192, 1536, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_3, 3, 0, 16), kwargs = {})
#   %slice_7 : Tensor "f32[2, 8, 32, 48][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_3, 3, 16, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_4, %unsqueeze_12), kwargs = {})
#   %slice_8 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_4, 3, 0, 8), kwargs = {})
#   %slice_9 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_4, 3, 8, 9223372036854775807), kwargs = {})
#   %neg : Tensor "f32[2, 8, 32, 8][2048, 8, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_9,), kwargs = {})
#   %cat_1 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_8], -1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_5 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %mul_7 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_6, %unsqueeze_12), kwargs = {})
#   %slice_10 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_6, 3, 0, 8), kwargs = {})
#   %slice_11 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_6, 3, 8, 9223372036854775807), kwargs = {})
#   %neg_1 : Tensor "f32[2, 8, 32, 8][2048, 8, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_11,), kwargs = {})
#   %cat_2 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_10], -1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_2, %unsqueeze_13), kwargs = {})
#   %add_6 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %cat_3 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%add_5, %slice_5], -1), kwargs = {})
#   %cat_4 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%add_6, %slice_7], -1), kwargs = {})
#   return %cat_3,%cat_4
triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1048608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x4 = xindex // 64
    x2 = ((xindex // 512) % 32)
    x1 = ((xindex // 64) % 8)
    x3 = xindex // 16384
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 16, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (192*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (((x0) % 8)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp9 = (x2).to(tl.float32)
    tmp10 = (tmp9).to(tl.float32)
    tmp11 = tmp10 * tmp8
    tmp12 = tl_math.cos(tmp11)
    tmp13 = tmp7 * tmp12
    tmp14 = (x0).to(tl.int32)
    tmp15 = tl.full([1], 0, tl.int64)
    tmp16 = tmp14 >= tmp15
    tmp17 = (x0).to(tl.int64)
    tmp18 = (tmp17).to(tl.int64)
    tmp19 = tl.full([1], 8, tl.int64)
    tmp20 = tmp18 < tmp19
    tmp21 = tmp20 & tmp6
    tmp22 = tl.load(in_ptr0 + (8 + 192*x4 + (x0)), tmp21, eviction_policy='evict_last', other=0.0)
    tmp23 = -tmp22
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp21, tmp23, tmp24)
    tmp26 = tmp14 >= tmp19
    tmp27 = tl.full([1], 16, tl.int64)
    tmp28 = tmp14 < tmp27
    tmp29 = tmp26 & tmp6
    tmp30 = tl.load(in_ptr0 + (192*x4 + ((-8) + (x0))), tmp29, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.where(tmp20, tmp25, tmp30)
    tmp32 = tl_math.sin(tmp11)
    tmp33 = tmp31 * tmp32
    tmp34 = tmp13 + tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp6, tmp34, tmp35)
    tmp37 = tmp0 >= tmp5
    tmp38 = tl.full([1], 64, tl.int64)
    tmp39 = tmp0 < tmp38
    tmp40 = tl.load(in_ptr0 + (16 + 192*x4 + ((-16) + x0)), tmp37, eviction_policy='evict_last', other=0.0)
    tmp41 = tl.where(tmp6, tmp36, tmp40)
    tmp42 = tl.load(in_ptr0 + (64 + 192*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp42 * tmp12
    tmp44 = tl.load(in_ptr0 + (72 + 192*x4 + (x0)), tmp21, eviction_policy='evict_last', other=0.0)
    tmp45 = -tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp21, tmp45, tmp46)
    tmp48 = tl.load(in_ptr0 + (64 + 192*x4 + ((-8) + (x0))), tmp29, eviction_policy='evict_last', other=0.0)
    tmp49 = tl.where(tmp20, tmp47, tmp48)
    tmp50 = tmp49 * tmp32
    tmp51 = tmp43 + tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp6, tmp51, tmp52)
    tmp54 = tl.load(in_ptr0 + (80 + 192*x4 + ((-16) + x0)), tmp37, eviction_policy='evict_last', other=0.0)
    tmp55 = tl.where(tmp6, tmp53, tmp54)
    tl.store(out_ptr0 + (x0 + 64*x2 + 2048*x1 + 16384*x3), tmp41, None)
    tl.store(out_ptr1 + (x0 + 64*x2 + 2048*x1 + 16384*x3), tmp55, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ls/clst5mjnpquywyowatoatzeoasme33ywgdaqb5bkkinn5yj5mast.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, result, getitem_5, getitem_6, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.arange, aten.new_ones, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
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
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   return %where
triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_5 = async_compile.triton('triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/qf/cqfxhkigcvd4fexhxi55nkgrqeffugt2lw3cbhtogjvvs4egfhtd.py
# Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2], Original ATen: [aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_1 => view_9
#   hidden_states_2 => add_9, erf, mul_11, mul_12, mul_13
# Graph fragment:
#   %addmm_2 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=addmm_2]
#   %view_9 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_2, [2, 32, 2048]), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.5), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_12,), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %add_9), kwargs = {})
#   return %mul_13
triton_poi_fused__unsafe_view_gelu_6 = async_compile.triton('triton_poi_fused__unsafe_view_gelu_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_gelu_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_gelu_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tl.full([1], 0.5, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp4 = tmp0 * tmp3
    tmp5 = libdevice.erf(tmp4)
    tmp6 = tl.full([1], 1.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp2 * tmp7
    tl.store(out_ptr0 + (x0), tmp8, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/um/cumahvd62iwiqh52rdwnri3m2hob3kgyxde22hhtalcfx25af7hn.py
# Topologically Sorted Source Nodes: [attn_output_4, hidden_states_3, add_5, hidden_states_4, layer_norm_2, layer_norm_3, div_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_5 => add_10
#   attn_output_4 => add_tensor_11, view_7
#   div_9 => div_9
#   hidden_states_3 => add_tensor_10, view_11
#   hidden_states_4 => add_11
#   layer_norm_2 => add_12, add_13, mul_14, mul_15, rsqrt_2, sub_4, var_mean_2
#   layer_norm_3 => add_17, mul_21
# Graph fragment:
#   %primals_15 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_15]
#   %mm_default_10 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_10]
#   %primals_9 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_9]
#   %mm_default_11 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_11]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=embedding]
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_11]
#   %getitem_12 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf26 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf26]
#   %mul_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_14]
#   %primals_16 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_17 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_17]
#   %primals_22 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_22]
#   %primals_23 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_23]
#   %add_tensor_11 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_9, %mm_default_11), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_11, [2, 32, 512]), kwargs = {})
#   %add_tensor_10 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_15, %mm_default_10), kwargs = {})
#   %view_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_10, [2, 32, 512]), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_11, %view_7), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %embedding), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %sub_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_11, %getitem_12), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %primals_16), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %primals_17), kwargs = {})
#   %mul_21 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %primals_22), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %primals_23), kwargs = {})
#   %div_9 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_2, 512), kwargs = {})
#   return %add_11,%getitem_12,%buf26,%mul_14,%add_13,%add_17,%div_9
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 9, 'num_store': 5, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 1454080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr2, out_ptr3, out_ptr4, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr6 + (r0_1), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr7 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 512.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp36 = tmp30 * tmp35
    tmp38 = tmp36 + tmp37
    tmp39 = tl.full([1, 1], 0.001953125, tl.float32)
    tmp40 = tmp29 * tmp39
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp30, xmask)
    tl.store(out_ptr3 + (r0_1 + 512*x0), tmp34, xmask)
    tl.store(out_ptr4 + (r0_1 + 512*x0), tmp38, xmask)
    tl.store(out_ptr5 + (x0), tmp40, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/v4/cv4w2syycycoxd7uzmnadbgsr2nnhqfyylhkxdqok763ce2tbqab.py
# Topologically Sorted Source Nodes: [attn_output_34, hidden_states_23, add_25, hidden_states_24, hidden_states_25, div], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_25 => add_55
#   attn_output_34 => add_tensor_1, view_62
#   div => div
#   hidden_states_23 => add_tensor, view_66
#   hidden_states_24 => add_56
#   hidden_states_25 => add_57, add_58, mul_69, mul_70, rsqrt_12, sub_14, var_mean_12
# Graph fragment:
#   %primals_75 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_75]
#   %mm_default : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_69 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_69]
#   %mm_default_1 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_1]
#   %add_47 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_47]
#   %add_56 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_56]
#   %getitem_67 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_67]
#   %buf121 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf121]
#   %mul_69 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_69]
#   %primals_76 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_76]
#   %primals_77 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_77]
#   %add_tensor_1 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_69, %mm_default_1), kwargs = {})
#   %view_62 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_1, [2, 32, 512]), kwargs = {})
#   %add_tensor : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_75, %mm_default), kwargs = {})
#   %view_66 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 32, 512]), kwargs = {})
#   %add_55 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_66, %view_62), kwargs = {})
#   %add_56 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %add_47), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_56, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_57 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_66, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %sub_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_56, %getitem_67), kwargs = {})
#   %mul_69 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_12), kwargs = {})
#   %mul_70 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_69, %primals_76), kwargs = {})
#   %add_58 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_70, %primals_77), kwargs = {})
#   %div : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_12, 512), kwargs = {})
#   return %add_56,%getitem_67,%buf121,%mul_69,%add_58,%div
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_8 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_8', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 925696}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 512.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tl.full([1, 1], 0.001953125, tl.float32)
    tmp36 = tmp29 * tmp35
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp30, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp34, xmask)
    tl.store(out_ptr3 + (x0), tmp36, xmask)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78 = args
        args.clear()
        assert_size_stride_grouped((primals_1, primals_2, primals_4, primals_5, primals_10, primals_11), ((2, 32), (50304, 512), (512, ), (512, ), (512, ), (512, )), ((32, 1), (512, 1), (1, ), (1, ), (1, ), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            primals_1 = copy_if_misaligned(primals_1)
            buf0 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf5 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            buf6 = empty_strided_cuda((2, 32, 1), (32, 1, 64), torch.float32)
            buf8 = reinterpret_tensor(buf6, (2, 32, 1), (32, 1, 1), 0); del buf6  # reuse
            buf9 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf20 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, layer_norm_1], Original ATen: [aten.embedding, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_embedding_native_layer_norm_0.run(buf8, primals_1, primals_2, primals_4, primals_5, primals_10, primals_11, buf0, buf5, buf9, buf20, 64, 512, stream=raw_stream0)
            del primals_11
            del primals_2
            del primals_5
            buf3 = empty_strided_cuda((2, 33), (33, 1), torch.int64)
            buf1 = reinterpret_tensor(buf3, (2, 1), (33, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_slice_sub_unsqueeze_1.run(buf1, 2, stream=raw_stream0)
            buf2 = reinterpret_tensor(buf3, (2, 32), (33, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_2.run(buf2, 64, stream=raw_stream0)
            buf4 = empty_strided_cuda((2, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cumsum_ne_slice_sub_3.run(buf3, buf4, 2, 32, stream=raw_stream0)
            del buf1
            del buf2
            del buf3
            assert_size_stride_grouped((primals_7, primals_6), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf10 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, linear], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_7, reinterpret_tensor(buf9, (64, 512), (512, 1), 0), reinterpret_tensor(primals_6, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf10)
            del primals_7
            assert_size_stride(primals_3, (8, ), (1, ), 'input')
            buf11 = empty_strided_cuda((2, 8, 32, 64), (16384, 2048, 64, 1), torch.float32)
            buf12 = empty_strided_cuda((2, 8, 32, 64), (16384, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, linear, view, qkv, chunk, cos_3, sin_3, q_rot, q_pass, k_rot, k_pass, mul_3, x1, x2, neg, cat_1, mul_4, q_embed, mul_5, x1_1, x2_1, neg_1, cat_2, mul_6, k_embed, q_embed_1, k_embed_1], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf10, primals_3, buf11, buf12, 32768, stream=raw_stream0)
            buf13 = empty_strided_cuda((2, 1, 32, 32), (1024, 1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, result, getitem_5, getitem_6, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.arange, aten.new_ones, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_5.run(buf4, buf13, 2048, stream=raw_stream0)
            del buf4
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, attn_output], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf11, buf12, reinterpret_tensor(buf10, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf15 = buf14[0]
            assert_tensor_metadata(buf15, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf15, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf16 = buf14[1]
            assert_tensor_metadata(buf16, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf16, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf17 = buf14[2]
            assert_tensor_metadata(buf17, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf17, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf18 = buf14[3]
            assert_tensor_metadata(buf18, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf18, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf14
            assert_size_stride(primals_8, (512, 512), (512, 1), 'input')
            buf19 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_1, reshape_1, attn_output_4], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf15, (64, 512), (512, 1), 0), reinterpret_tensor(primals_8, (512, 512), (1, 512), 0), out=buf19)
            assert_size_stride_grouped((primals_13, primals_12), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf21 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, layer_norm_1, hidden_states_1], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_13, reinterpret_tensor(buf20, (64, 512), (512, 1), 0), reinterpret_tensor(primals_12, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf21)
            del primals_13
            buf22 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf21, buf22, 131072, stream=raw_stream0)
            assert_size_stride(primals_14, (512, 2048), (2048, 1), 'input')
            buf23 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2, hidden_states_3], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf22, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_14, (2048, 512), (1, 2048), 0), out=buf23)
            assert_size_stride_grouped((primals_15, primals_9, primals_16, primals_17, primals_22, primals_23), ((512, ), (512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = reinterpret_tensor(buf23, (2, 32, 512), (16384, 512, 1), 0); del buf23  # reuse
            buf28 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf29 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf39 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf131 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_4, hidden_states_3, add_5, hidden_states_4, layer_norm_2, layer_norm_3, div_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7.run(buf24, primals_15, primals_9, buf19, buf0, primals_16, primals_17, primals_22, primals_23, buf28, buf29, buf39, buf131, 64, 512, stream=raw_stream0)
            del primals_15
            del primals_17
            del primals_23
            del primals_9
            assert_size_stride_grouped((primals_19, primals_18), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf30 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_2, linear_4], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_19, reinterpret_tensor(buf29, (64, 512), (512, 1), 0), reinterpret_tensor(primals_18, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf30)
            del primals_19
            buf31 = reinterpret_tensor(buf19, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf19  # reuse
            buf32 = empty_strided_cuda((2, 8, 32, 64), (16384, 2048, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, cos_3, sin_3, linear_4, view_1, qkv_1, chunk_1, q_rot_1, q_pass_1, k_rot_1, k_pass_1, mul_7, x1_2, x2_2, neg_2, cat_5, mul_8, q_embed_2, mul_9, x1_3, x2_3, neg_3, cat_6, mul_10, k_embed_2, q_embed_3, k_embed_3], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf30, primals_3, buf31, buf32, 32768, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attn_output, linear_4, view_1, qkv_1, chunk_1, attn_output_6], Original ATen: [aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf33 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf31, buf32, reinterpret_tensor(buf30, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf34 = buf33[0]
            assert_tensor_metadata(buf34, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf34, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf35 = buf33[1]
            assert_tensor_metadata(buf35, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf35, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf36 = buf33[2]
            assert_tensor_metadata(buf36, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf36, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf37 = buf33[3]
            assert_tensor_metadata(buf37, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf37, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf33
            assert_size_stride(primals_20, (512, 512), (512, 1), 'input')
            buf38 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_3, attn_output_10], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf34, (64, 512), (512, 1), 0), reinterpret_tensor(primals_20, (512, 512), (1, 512), 0), out=buf38)
            assert_size_stride_grouped((primals_25, primals_24), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf40 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, hidden_states_5], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_25, reinterpret_tensor(buf39, (64, 512), (512, 1), 0), reinterpret_tensor(primals_24, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf40)
            del primals_25
            buf41 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf40, buf41, 131072, stream=raw_stream0)
            assert_size_stride(primals_26, (512, 2048), (2048, 1), 'input')
            buf42 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6, hidden_states_7], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_26, (2048, 512), (1, 2048), 0), out=buf42)
            assert_size_stride_grouped((primals_27, primals_21, primals_28, primals_29, primals_34, primals_35), ((512, ), (512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = reinterpret_tensor(buf42, (2, 32, 512), (16384, 512, 1), 0); del buf42  # reuse
            buf47 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf48 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf58 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf130 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_10, hidden_states_7, add_9, hidden_states_8, layer_norm_4, layer_norm_5, div_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7.run(buf43, primals_27, primals_21, buf38, buf24, primals_28, primals_29, primals_34, primals_35, buf47, buf48, buf58, buf130, 64, 512, stream=raw_stream0)
            del primals_21
            del primals_27
            del primals_29
            del primals_35
            assert_size_stride_grouped((primals_31, primals_30), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf49 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_4, linear_8], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_31, reinterpret_tensor(buf48, (64, 512), (512, 1), 0), reinterpret_tensor(primals_30, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf49)
            del primals_31
            buf50 = reinterpret_tensor(buf38, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf38  # reuse
            buf51 = reinterpret_tensor(buf24, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, cos_3, sin_3, linear_8, view_2, qkv_2, chunk_2, q_rot_2, q_pass_2, k_rot_2, k_pass_2, mul_11, x1_4, x2_4, neg_4, cat_9, mul_12, q_embed_4, mul_13, x1_5, x2_5, neg_5, cat_10, mul_14, k_embed_4, q_embed_5, k_embed_5], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf49, primals_3, buf50, buf51, 32768, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attn_output, linear_8, view_2, qkv_2, chunk_2, attn_output_12], Original ATen: [aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf52 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf50, buf51, reinterpret_tensor(buf49, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf53 = buf52[0]
            assert_tensor_metadata(buf53, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf53, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf54 = buf52[1]
            assert_tensor_metadata(buf54, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf54, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf55 = buf52[2]
            assert_tensor_metadata(buf55, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf55, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf56 = buf52[3]
            assert_tensor_metadata(buf56, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf56, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf52
            assert_size_stride(primals_32, (512, 512), (512, 1), 'input')
            buf57 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_5, reshape_5, attn_output_16], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf53, (64, 512), (512, 1), 0), reinterpret_tensor(primals_32, (512, 512), (1, 512), 0), out=buf57)
            assert_size_stride_grouped((primals_37, primals_36), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf59 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_5, hidden_states_9], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_37, reinterpret_tensor(buf58, (64, 512), (512, 1), 0), reinterpret_tensor(primals_36, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf59)
            del primals_37
            buf60 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_9, hidden_states_10], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf59, buf60, 131072, stream=raw_stream0)
            assert_size_stride(primals_38, (512, 2048), (2048, 1), 'input')
            buf61 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_9, hidden_states_10, hidden_states_11], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf60, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_38, (2048, 512), (1, 2048), 0), out=buf61)
            assert_size_stride_grouped((primals_39, primals_33, primals_40, primals_41, primals_46, primals_47), ((512, ), (512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = reinterpret_tensor(buf61, (2, 32, 512), (16384, 512, 1), 0); del buf61  # reuse
            buf66 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf67 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf77 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf129 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_16, hidden_states_11, add_13, hidden_states_12, layer_norm_6, layer_norm_7, div_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7.run(buf62, primals_39, primals_33, buf57, buf43, primals_40, primals_41, primals_46, primals_47, buf66, buf67, buf77, buf129, 64, 512, stream=raw_stream0)
            del primals_33
            del primals_39
            del primals_41
            del primals_47
            assert_size_stride_grouped((primals_43, primals_42), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf68 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_6, linear_12], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_43, reinterpret_tensor(buf67, (64, 512), (512, 1), 0), reinterpret_tensor(primals_42, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf68)
            del primals_43
            buf69 = reinterpret_tensor(buf57, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf57  # reuse
            buf70 = reinterpret_tensor(buf43, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, cos_3, sin_3, linear_12, view_3, qkv_3, chunk_3, q_rot_3, q_pass_3, k_rot_3, k_pass_3, mul_15, x1_6, x2_6, neg_6, cat_13, mul_16, q_embed_6, mul_17, x1_7, x2_7, neg_7, cat_14, mul_18, k_embed_6, q_embed_7, k_embed_7], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf68, primals_3, buf69, buf70, 32768, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attn_output, linear_12, view_3, qkv_3, chunk_3, attn_output_18], Original ATen: [aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf71 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf69, buf70, reinterpret_tensor(buf68, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf72 = buf71[0]
            assert_tensor_metadata(buf72, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf72, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf73 = buf71[1]
            assert_tensor_metadata(buf73, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf73, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf74 = buf71[2]
            assert_tensor_metadata(buf74, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf74, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf75 = buf71[3]
            assert_tensor_metadata(buf75, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf75, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf71
            assert_size_stride(primals_44, (512, 512), (512, 1), 'input')
            buf76 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_7, reshape_7, attn_output_22], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf72, (64, 512), (512, 1), 0), reinterpret_tensor(primals_44, (512, 512), (1, 512), 0), out=buf76)
            assert_size_stride_grouped((primals_49, primals_48), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf78 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_7, hidden_states_13], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_49, reinterpret_tensor(buf77, (64, 512), (512, 1), 0), reinterpret_tensor(primals_48, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf78)
            del primals_49
            buf79 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf78, buf79, 131072, stream=raw_stream0)
            assert_size_stride(primals_50, (512, 2048), (2048, 1), 'input')
            buf80 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, hidden_states_15], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf79, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_50, (2048, 512), (1, 2048), 0), out=buf80)
            assert_size_stride_grouped((primals_51, primals_45, primals_52, primals_53, primals_58, primals_59), ((512, ), (512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf81 = reinterpret_tensor(buf80, (2, 32, 512), (16384, 512, 1), 0); del buf80  # reuse
            buf85 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf86 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf96 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf128 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_22, hidden_states_15, add_17, hidden_states_16, layer_norm_8, layer_norm_9, div_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7.run(buf81, primals_51, primals_45, buf76, buf62, primals_52, primals_53, primals_58, primals_59, buf85, buf86, buf96, buf128, 64, 512, stream=raw_stream0)
            del primals_45
            del primals_51
            del primals_53
            del primals_59
            assert_size_stride_grouped((primals_55, primals_54), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf87 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_8, linear_16], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_55, reinterpret_tensor(buf86, (64, 512), (512, 1), 0), reinterpret_tensor(primals_54, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf87)
            del primals_55
            buf88 = reinterpret_tensor(buf76, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf76  # reuse
            buf89 = reinterpret_tensor(buf62, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, cos_3, sin_3, linear_16, view_4, qkv_4, chunk_4, q_rot_4, q_pass_4, k_rot_4, k_pass_4, mul_19, x1_8, x2_8, neg_8, cat_17, mul_20, q_embed_8, mul_21, x1_9, x2_9, neg_9, cat_18, mul_22, k_embed_8, q_embed_9, k_embed_9], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf87, primals_3, buf88, buf89, 32768, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attn_output, linear_16, view_4, qkv_4, chunk_4, attn_output_24], Original ATen: [aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf90 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf88, buf89, reinterpret_tensor(buf87, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf91 = buf90[0]
            assert_tensor_metadata(buf91, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf91, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf92 = buf90[1]
            assert_tensor_metadata(buf92, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf92, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf93 = buf90[2]
            assert_tensor_metadata(buf93, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf93, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf94 = buf90[3]
            assert_tensor_metadata(buf94, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf94, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf90
            assert_size_stride(primals_56, (512, 512), (512, 1), 'input')
            buf95 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_9, reshape_9, attn_output_28], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf91, (64, 512), (512, 1), 0), reinterpret_tensor(primals_56, (512, 512), (1, 512), 0), out=buf95)
            assert_size_stride_grouped((primals_61, primals_60), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf97 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_9, hidden_states_17], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_61, reinterpret_tensor(buf96, (64, 512), (512, 1), 0), reinterpret_tensor(primals_60, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf97)
            del primals_61
            buf98 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf97, buf98, 131072, stream=raw_stream0)
            assert_size_stride(primals_62, (512, 2048), (2048, 1), 'input')
            buf99 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18, hidden_states_19], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf98, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_62, (2048, 512), (1, 2048), 0), out=buf99)
            assert_size_stride_grouped((primals_63, primals_57, primals_64, primals_65, primals_70, primals_71), ((512, ), (512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf100 = reinterpret_tensor(buf99, (2, 32, 512), (16384, 512, 1), 0); del buf99  # reuse
            buf104 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf105 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf115 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf127 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_28, hidden_states_19, add_21, hidden_states_20, layer_norm_10, layer_norm_11, div_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_7.run(buf100, primals_63, primals_57, buf95, buf81, primals_64, primals_65, primals_70, primals_71, buf104, buf105, buf115, buf127, 64, 512, stream=raw_stream0)
            del primals_57
            del primals_63
            del primals_65
            del primals_71
            assert_size_stride_grouped((primals_67, primals_66), ((1536, ), (1536, 512)), ((1, ), (512, 1)), 'input')
            buf106 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_10, linear_20], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_67, reinterpret_tensor(buf105, (64, 512), (512, 1), 0), reinterpret_tensor(primals_66, (512, 1536), (1, 512), 0), alpha=1, beta=1, out=buf106)
            del primals_67
            buf107 = reinterpret_tensor(buf95, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf95  # reuse
            buf108 = reinterpret_tensor(buf81, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, sin_1, cos_3, sin_3, linear_20, view_5, qkv_5, chunk_5, q_rot_5, q_pass_5, k_rot_5, k_pass_5, mul_23, x1_10, x2_10, neg_10, cat_21, mul_24, q_embed_10, mul_25, x1_11, x2_11, neg_11, cat_22, mul_26, k_embed_10, q_embed_11, k_embed_11], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_4.run(buf106, primals_3, buf107, buf108, 32768, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attn_output, linear_20, view_5, qkv_5, chunk_5, attn_output_30], Original ATen: [aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf109 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf107, buf108, reinterpret_tensor(buf106, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf13, (2, 8, 32, 32), (1024, 0, 32, 1), 0), True, scale=0.125)
            buf110 = buf109[0]
            assert_tensor_metadata(buf110, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf110, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf111 = buf109[1]
            assert_tensor_metadata(buf111, (2, 8, 32), (256, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf111, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf112 = buf109[2]
            assert_tensor_metadata(buf112, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf112, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf113 = buf109[3]
            assert_tensor_metadata(buf113, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf113, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf109
            assert_size_stride(primals_68, (512, 512), (512, 1), 'input')
            buf114 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_11, reshape_11, attn_output_34], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf110, (64, 512), (512, 1), 0), reinterpret_tensor(primals_68, (512, 512), (1, 512), 0), out=buf114)
            assert_size_stride_grouped((primals_73, primals_72), ((2048, ), (2048, 512)), ((1, ), (512, 1)), 'input')
            buf116 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_11, hidden_states_21], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_73, reinterpret_tensor(buf115, (64, 512), (512, 1), 0), reinterpret_tensor(primals_72, (512, 2048), (1, 512), 0), alpha=1, beta=1, out=buf116)
            del primals_73
            buf117 = empty_strided_cuda((2, 32, 2048), (65536, 2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_21, hidden_states_22], Original ATen: [aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_6.run(buf116, buf117, 131072, stream=raw_stream0)
            assert_size_stride(primals_74, (512, 2048), (2048, 1), 'input')
            buf118 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_21, hidden_states_22, hidden_states_23], Original ATen: [aten._unsafe_view, aten.gelu, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf117, (64, 2048), (2048, 1), 0), reinterpret_tensor(primals_74, (2048, 512), (1, 2048), 0), out=buf118)
            assert_size_stride_grouped((primals_75, primals_69, primals_76, primals_77), ((512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf119 = reinterpret_tensor(buf118, (2, 32, 512), (16384, 512, 1), 0); del buf118  # reuse
            buf123 = buf119; del buf119  # reuse
            buf124 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf126 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_34, hidden_states_23, add_25, hidden_states_24, hidden_states_25, div], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_native_layer_norm_backward_8.run(buf123, primals_75, primals_69, buf114, buf100, primals_76, primals_77, buf124, buf126, 64, 512, stream=raw_stream0)
            del buf100
            del buf114
            del primals_69
            del primals_75
            del primals_77
            assert_size_stride(primals_78, (50304, 512), (512, 1), 'input')
            buf125 = empty_strided_cuda((64, 50304), (50304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_25, logits], Original ATen: [aten.native_layer_norm, aten.t, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf124, (64, 512), (512, 1), 0), reinterpret_tensor(primals_78, (512, 50304), (1, 512), 0), out=buf125)
        return (reinterpret_tensor(buf125, (2, 32, 50304), (1609728, 50304, 1), 0), primals_1, primals_3, primals_4, primals_6, primals_8, primals_10, primals_12, primals_14, primals_16, primals_18, primals_20, primals_22, primals_24, primals_26, primals_28, primals_30, primals_32, primals_34, primals_36, primals_38, primals_40, primals_42, primals_44, primals_46, primals_48, primals_50, primals_52, primals_54, primals_56, primals_58, primals_60, primals_62, primals_64, primals_66, primals_68, primals_70, primals_72, primals_74, primals_76, primals_78, buf0, buf5, buf8, reinterpret_tensor(buf9, (64, 512), (512, 1), 0), reinterpret_tensor(buf10, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf11, buf12, buf13, buf15, buf16, buf17, buf18, reinterpret_tensor(buf20, (64, 512), (512, 1), 0), buf21, reinterpret_tensor(buf22, (64, 2048), (2048, 1), 0), buf28, reinterpret_tensor(buf29, (64, 512), (512, 1), 0), reinterpret_tensor(buf30, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf31, buf32, buf34, buf35, buf36, buf37, reinterpret_tensor(buf39, (64, 512), (512, 1), 0), buf40, reinterpret_tensor(buf41, (64, 2048), (2048, 1), 0), buf47, reinterpret_tensor(buf48, (64, 512), (512, 1), 0), reinterpret_tensor(buf49, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf50, buf51, buf53, buf54, buf55, buf56, reinterpret_tensor(buf58, (64, 512), (512, 1), 0), buf59, reinterpret_tensor(buf60, (64, 2048), (2048, 1), 0), buf66, reinterpret_tensor(buf67, (64, 512), (512, 1), 0), reinterpret_tensor(buf68, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf69, buf70, buf72, buf73, buf74, buf75, reinterpret_tensor(buf77, (64, 512), (512, 1), 0), buf78, reinterpret_tensor(buf79, (64, 2048), (2048, 1), 0), buf85, reinterpret_tensor(buf86, (64, 512), (512, 1), 0), reinterpret_tensor(buf87, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf88, buf89, buf91, buf92, buf93, buf94, reinterpret_tensor(buf96, (64, 512), (512, 1), 0), buf97, reinterpret_tensor(buf98, (64, 2048), (2048, 1), 0), buf104, reinterpret_tensor(buf105, (64, 512), (512, 1), 0), reinterpret_tensor(buf106, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), buf107, buf108, buf110, buf111, buf112, buf113, reinterpret_tensor(buf115, (64, 512), (512, 1), 0), buf116, reinterpret_tensor(buf117, (64, 2048), (2048, 1), 0), buf123, reinterpret_tensor(buf124, (64, 512), (512, 1), 0), buf126, buf127, buf128, buf129, buf130, buf131, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((50304, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_12 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_16 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_19 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_20 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_21 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_22 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_23 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_24 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_25 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_26 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_27 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_28 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_29 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_30 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_31 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_32 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_33 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_34 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_35 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_36 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_37 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_38 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_39 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_40 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_41 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_42 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_43 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_44 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_45 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_46 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_47 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_48 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_49 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_50 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_51 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_52 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_53 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_54 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_55 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_56 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_57 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_58 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_59 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_60 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_61 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_62 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_63 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_64 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_65 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_66 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_67 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_68 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_69 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_70 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_71 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_72 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_73 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_74 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_75 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_76 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_77 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_78 = rand_strided((50304, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

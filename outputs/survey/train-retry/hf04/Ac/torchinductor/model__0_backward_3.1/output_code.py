# AOT ID: ['0_backward']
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


# kernel path: /workspace/work/survey/cache/f6/cf64klzq2nqmlf3wgzzs6zpugd5fp7zq5g3colu7gyfntvxfwxwh.py
# Topologically Sorted Source Nodes: [mul_27, mul_28, sum_1, mul_29, sum_2, mul_30, sub_6, sub_7, mul_31, convert_element_type_1, mul_33, mul_34], Original ATen: [aten.native_layer_norm_backward, aten.native_dropout_backward]
# Source node to ATen node mapping:
#   convert_element_type_1 => convert_element_type_1
#   mul_27 => mul_27
#   mul_28 => mul_28
#   mul_29 => mul_29
#   mul_30 => mul_30
#   mul_31 => mul_31
#   mul_33 => mul_33
#   mul_34 => mul_34
#   sub_6 => sub_6
#   sub_7 => sub_7
#   sum_1 => sum_1
#   sum_2 => sum_2
# Graph fragment:
#   %tangents_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_39 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_39]
#   %mul_26 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_26]
#   %div : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div]
#   %sum_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_2]
#   %mul_31 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_31]
#   %gt_4 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_4]
#   %mul_27 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %primals_39), kwargs = {})
#   %mul_28 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_27, 128), kwargs = {})
#   %sum_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_27, [2], True), kwargs = {})
#   %mul_29 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_27, %mul_26), kwargs = {})
#   %sum_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_29, [2], True), kwargs = {})
#   %mul_30 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %sum_2), kwargs = {})
#   %sub_6 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_28, %sum_1), kwargs = {})
#   %sub_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_6, %mul_30), kwargs = {})
#   %mul_31 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %sub_7), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_4, torch.float32), kwargs = {})
#   %mul_33 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, 1.1111111111111112), kwargs = {})
#   %mul_34 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %mul_33), kwargs = {})
#   return %sum_1,%sum_2,%mul_31,%mul_34
triton_per_fused_native_dropout_backward_native_layer_norm_backward_0 = async_compile.triton('triton_per_fused_native_dropout_backward_native_layer_norm_backward_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*i1', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_dropout_backward_native_layer_norm_backward_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 205312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_dropout_backward_native_layer_norm_backward_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr4 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp2 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tl.full([1, 1], 128.0, tl.float32)
    tmp15 = tmp2 * tmp14
    tmp16 = tmp15 - tmp6
    tmp17 = tmp7 * tmp12
    tmp18 = tmp16 - tmp17
    tmp19 = tmp13 * tmp18
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp19 * tmp23
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp19, xmask)
    tl.store(out_ptr3 + (r0_1 + 128*x0), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iw/ciw2ng2pni3huhjxqlhfznq3ujpejecmbczymzuvbgorzvxcocjt.py
# Topologically Sorted Source Nodes: [mul_32, sum_3, sum_4], Original ATen: [aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_32 => mul_32
#   sum_3 => sum_3
#   sum_4 => sum_4
# Graph fragment:
#   %tangents_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_26 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_26]
#   %mul_32 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul_26), kwargs = {})
#   %sum_3 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_32, [0, 1]), kwargs = {})
#   %sum_4 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [0, 1]), kwargs = {})
#   return %sum_3,%sum_4
triton_per_fused_native_layer_norm_backward_1 = async_compile.triton('triton_per_fused_native_layer_norm_backward_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_backward_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 67584, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_backward_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
    tl.store(out_ptr1 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/v6/cv6qxpei5jeoy6f65qjuyye4g57ue7l72mg54eczblky262iuefe.py
# Topologically Sorted Source Nodes: [convert_element_type_1, mul_33, mul_34, view_34, sum_5], Original ATen: [aten.native_dropout_backward, aten.view, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_1 => convert_element_type_1
#   mul_33 => mul_33
#   mul_34 => mul_34
#   sum_5 => sum_5
#   view_34 => view_34
# Graph fragment:
#   %mul_34 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_34]
#   %convert_element_type_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_4, torch.float32), kwargs = {})
#   %mul_33 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, 1.1111111111111112), kwargs = {})
#   %mul_34 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %mul_33), kwargs = {})
#   %view_34 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_34, [64, 128]), kwargs = {})
#   %sum_5 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_34, [0], True), kwargs = {})
#   return %sum_5
triton_per_fused_native_dropout_backward_sum_view_2 = async_compile.triton('triton_per_fused_native_dropout_backward_sum_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_dropout_backward_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 33792, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_dropout_backward_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nm/cnmjfqurqmgf7e7mv3nhto7xiopvhgud232bhthg3a6cgwsajmxp.py
# Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
# Source node to ATen node mapping:
#   add_21 => add_21
#   exp => exp
#   hidden_states_11 => view_31
#   hidden_states_12 => add_16, erf_1, mul_20
#   mul_36 => mul_36
#   mul_37 => mul_37
#   mul_38 => mul_38
#   mul_39 => mul_39
#   mul_40 => mul_40
#   mul_41 => mul_41
#   view_36 => view_36
# Graph fragment:
#   %mm : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm]
#   %addmm_10 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_10]
#   %view_36 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 512]), kwargs = {})
#   %view_31 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_10, [2, 32, 512]), kwargs = {})
#   %mul_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_20,), kwargs = {})
#   %add_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_36 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_16, 0.5), kwargs = {})
#   %mul_37 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %view_31), kwargs = {})
#   %mul_38 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, -0.5), kwargs = {})
#   %exp : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%mul_38,), kwargs = {})
#   %mul_39 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%exp, 0.3989422804014327), kwargs = {})
#   %mul_40 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %mul_39), kwargs = {})
#   %add_21 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %mul_40), kwargs = {})
#   %mul_41 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_36, %add_21), kwargs = {})
#   return %mul_41
triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3 = async_compile.triton('triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 524288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None)
    tmp1 = tl.load(in_ptr0 + (x0), None)
    tmp2 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = libdevice.erf(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = tl.full([1], 0.5, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp1 * tmp1
    tmp10 = tl.full([1], -0.5, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = libdevice.exp(tmp11)
    tmp13 = tl.full([1], 0.3989422804014327, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp1 * tmp14
    tmp16 = tmp8 + tmp15
    tmp17 = tmp0 * tmp16
    tl.store(in_out_ptr0 + (x0), tmp17, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/as/cas7r2uni3qcwivfyt3vwynbe7gekcpfrnuf6axkpcp5fjp42nek.py
# Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41, view_37, sum_6], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
# Source node to ATen node mapping:
#   add_21 => add_21
#   exp => exp
#   hidden_states_11 => view_31
#   hidden_states_12 => add_16, erf_1, mul_20
#   mul_36 => mul_36
#   mul_37 => mul_37
#   mul_38 => mul_38
#   mul_39 => mul_39
#   mul_40 => mul_40
#   mul_41 => mul_41
#   sum_6 => sum_6
#   view_36 => view_36
#   view_37 => view_37
# Graph fragment:
#   %mul_41 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_41]
#   %view_36 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 32, 512]), kwargs = {})
#   %view_31 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_10, [2, 32, 512]), kwargs = {})
#   %mul_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_20,), kwargs = {})
#   %add_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_36 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_16, 0.5), kwargs = {})
#   %mul_37 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %view_31), kwargs = {})
#   %mul_38 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, -0.5), kwargs = {})
#   %exp : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%mul_38,), kwargs = {})
#   %mul_39 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%exp, 0.3989422804014327), kwargs = {})
#   %mul_40 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %mul_39), kwargs = {})
#   %add_21 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %mul_40), kwargs = {})
#   %mul_41 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_36, %add_21), kwargs = {})
#   %view_37 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_41, [64, 512]), kwargs = {})
#   %sum_6 : Tensor "f32[1, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_37, [0], True), kwargs = {})
#   return %sum_6
triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4 = async_compile.triton('triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 135168, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/k6/ck6g3ohma2rkj4qhbk23puvl6dhlzkv3czftrqkmdlmxcavgecdz.py
# Topologically Sorted Source Nodes: [view_39, add_22, mul_43, mul_44, sum_7, mul_45, sum_8, mul_46, sub_9, sub_10, mul_47, convert_element_type_2, mul_49, mul_50], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward, aten.native_dropout_backward]
# Source node to ATen node mapping:
#   add_22 => add_22
#   convert_element_type_2 => convert_element_type_2
#   mul_43 => mul_43
#   mul_44 => mul_44
#   mul_45 => mul_45
#   mul_46 => mul_46
#   mul_47 => mul_47
#   mul_49 => mul_49
#   mul_50 => mul_50
#   sub_10 => sub_10
#   sub_9 => sub_9
#   sum_7 => sum_7
#   sum_8 => sum_8
#   view_39 => view_39
# Graph fragment:
#   %mul_31 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_31]
#   %mm_2 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %primals_33 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_33]
#   %mul_17 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_17]
#   %div_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div_1]
#   %sum_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_7]
#   %sum_8 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_8]
#   %mul_47 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_47]
#   %gt_3 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_3]
#   %view_39 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 32, 128]), kwargs = {})
#   %add_22 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %view_39), kwargs = {})
#   %mul_43 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_22, %primals_33), kwargs = {})
#   %mul_44 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_43, 128), kwargs = {})
#   %sum_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_43, [2], True), kwargs = {})
#   %mul_45 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_43, %mul_17), kwargs = {})
#   %sum_8 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_45, [2], True), kwargs = {})
#   %mul_46 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, %sum_8), kwargs = {})
#   %sub_9 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_44, %sum_7), kwargs = {})
#   %sub_10 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_9, %mul_46), kwargs = {})
#   %mul_47 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_10), kwargs = {})
#   %convert_element_type_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_3, torch.float32), kwargs = {})
#   %mul_49 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_2, 1.1111111111111112), kwargs = {})
#   %mul_50 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_47, %mul_49), kwargs = {})
#   return %sum_7,%sum_8,%mul_47,%mul_50
triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5 = async_compile.triton('triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*i1', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 238080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp15 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr5 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp10 = tmp4 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(xmask, tmp11, 0)
    tmp14 = tl.sum(tmp13, 1)[:, None].to(tl.float32)
    tmp16 = tl.full([1, 1], 128.0, tl.float32)
    tmp17 = tmp4 * tmp16
    tmp18 = tmp17 - tmp8
    tmp19 = tmp9 * tmp14
    tmp20 = tmp18 - tmp19
    tmp21 = tmp15 * tmp20
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp21 * tmp25
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp21, xmask)
    tl.store(out_ptr3 + (r0_1 + 128*x0), tmp26, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sb/csbwfjcjk37ax4uiynqthwp6civ2d7pvl4d4nxkvt6na7hqyj6kz.py
# Topologically Sorted Source Nodes: [view_39, add_22, mul_48, sum_9, sum_10], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_22 => add_22
#   mul_48 => mul_48
#   sum_10 => sum_10
#   sum_9 => sum_9
#   view_39 => view_39
# Graph fragment:
#   %mul_31 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_31]
#   %mm_2 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mul_17 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_17]
#   %view_39 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 32, 128]), kwargs = {})
#   %add_22 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %view_39), kwargs = {})
#   %mul_48 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_22, %mul_17), kwargs = {})
#   %sum_9 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_48, [0, 1]), kwargs = {})
#   %sum_10 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_22, [0, 1]), kwargs = {})
#   return %sum_9,%sum_10
triton_per_fused_add_native_layer_norm_backward_view_6 = async_compile.triton('triton_per_fused_add_native_layer_norm_backward_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_native_layer_norm_backward_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 100352, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_native_layer_norm_backward_view_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp9 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr1 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bv/cbvihyn5qylptawjjy6mwvldtfocrkjiownqfk7td6qj4sop3yfo.py
# Topologically Sorted Source Nodes: [view_48, add_23, view_52, add_24, view_56, add_25, mul_52, mul_53, sum_15, mul_54, sum_16, mul_55, sub_12, sub_13, mul_56, convert_element_type_3, mul_58, mul_59], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward, aten.native_dropout_backward]
# Source node to ATen node mapping:
#   add_23 => add_23
#   add_24 => add_24
#   add_25 => add_25
#   convert_element_type_3 => convert_element_type_3
#   mul_52 => mul_52
#   mul_53 => mul_53
#   mul_54 => mul_54
#   mul_55 => mul_55
#   mul_56 => mul_56
#   mul_58 => mul_58
#   mul_59 => mul_59
#   sub_12 => sub_12
#   sub_13 => sub_13
#   sum_15 => sum_15
#   sum_16 => sum_16
#   view_48 => view_48
#   view_52 => view_52
#   view_56 => view_56
# Graph fragment:
#   %mul_47 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_47]
#   %mm_6 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %mm_8 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %mm_10 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %primals_23 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_23]
#   %mul_52 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_52]
#   %mul_13 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_13]
#   %div_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div_2]
#   %sum_15 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_15]
#   %sum_16 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_16]
#   %mul_56 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_56]
#   %gt_2 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_2]
#   %view_48 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2, 32, 128]), kwargs = {})
#   %add_23 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %view_48), kwargs = {})
#   %view_52 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 32, 128]), kwargs = {})
#   %add_24 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_23, %view_52), kwargs = {})
#   %view_56 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 32, 128]), kwargs = {})
#   %add_25 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %view_56), kwargs = {})
#   %mul_52 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_25, %primals_23), kwargs = {})
#   %mul_53 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, 128), kwargs = {})
#   %sum_15 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_52, [2], True), kwargs = {})
#   %mul_54 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %mul_13), kwargs = {})
#   %sum_16 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_54, [2], True), kwargs = {})
#   %mul_55 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %sum_16), kwargs = {})
#   %sub_12 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_53, %sum_15), kwargs = {})
#   %sub_13 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_12, %mul_55), kwargs = {})
#   %mul_56 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, %sub_13), kwargs = {})
#   %convert_element_type_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_2, torch.float32), kwargs = {})
#   %mul_58 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_3, 1.1111111111111112), kwargs = {})
#   %mul_59 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_56, %mul_58), kwargs = {})
#   return %mul_52,%sum_15,%sum_16,%mul_56,%mul_59
triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_7 = async_compile.triton('triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_7', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*i1', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 303616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp19 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr7 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tmp8 * tmp13
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tmp20 = tl.full([1, 1], 128.0, tl.float32)
    tmp21 = tmp8 * tmp20
    tmp22 = tmp21 - tmp12
    tmp23 = tmp13 * tmp18
    tmp24 = tmp22 - tmp23
    tmp25 = tmp19 * tmp24
    tmp27 = tmp26.to(tl.float32)
    tmp28 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp25 * tmp29
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp25, xmask)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3e/c3ed6no2i7xpjp32dp66fazw6upbut753otl5gsqyy2lzt2czznn.py
# Topologically Sorted Source Nodes: [view_48, add_23, view_52, add_24, view_56, add_25, mul_57, sum_17, sum_18], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_23 => add_23
#   add_24 => add_24
#   add_25 => add_25
#   mul_57 => mul_57
#   sum_17 => sum_17
#   sum_18 => sum_18
#   view_48 => view_48
#   view_52 => view_52
#   view_56 => view_56
# Graph fragment:
#   %mul_47 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_47]
#   %mm_6 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %mm_8 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %mm_10 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %mul_13 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_13]
#   %view_48 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2, 32, 128]), kwargs = {})
#   %add_23 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %view_48), kwargs = {})
#   %view_52 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 32, 128]), kwargs = {})
#   %add_24 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_23, %view_52), kwargs = {})
#   %view_56 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 32, 128]), kwargs = {})
#   %add_25 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %view_56), kwargs = {})
#   %mul_57 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_25, %mul_13), kwargs = {})
#   %sum_17 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_57, [0, 1]), kwargs = {})
#   %sum_18 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_25, [0, 1]), kwargs = {})
#   return %sum_17,%sum_18
triton_per_fused_add_native_layer_norm_backward_view_8 = async_compile.triton('triton_per_fused_add_native_layer_norm_backward_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_native_layer_norm_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 165888, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_native_layer_norm_backward_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr4 + (x0 + 128*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp13 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp12, xmask)
    tl.store(out_ptr1 + (x0), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/34/c342warcuzmshvhj244wi64kbbfvi3qtydeuedu3scqpliicxryf.py
# Topologically Sorted Source Nodes: [ge_2, lt_1, bitwise_and_4, ne_1, bitwise_and_5, unsqueeze_10, full_default_7, _unsafe_masked_index_put_accumulate_1], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate_1 => _unsafe_masked_index_put_accumulate_1
#   bitwise_and_4 => bitwise_and_4
#   bitwise_and_5 => bitwise_and_5
#   full_default_7 => full_default_7
#   ge_2 => ge_2
#   lt_1 => lt_1
#   ne_1 => ne_1
#   unsqueeze_10 => unsqueeze_10
# Graph fragment:
#   %ge_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%expand_1, 0), kwargs = {})
#   %lt_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%expand_1, 2), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_2, %lt_1), kwargs = {})
#   %ne_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%expand_1, -1), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ne_1), kwargs = {})
#   %unsqueeze_10 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_5, -1), kwargs = {})
#   %full_default_7 : Tensor "f32[2, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate_1 : Tensor "f32[2, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_7, %unsqueeze_10, [%expand_1], %mul_83), kwargs = {})
#   return %_unsafe_masked_index_put_accumulate_1
triton_poi_fused_embedding_dense_backward_9 = async_compile.triton('triton_poi_fused_embedding_dense_backward_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_embedding_dense_backward_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_9(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7q/c7qcymtzeds7f7tuxwpvr52f6zpbptpixl7c6oy3kma3i6cklkvs.py
# Topologically Sorted Source Nodes: [ge_3, lt_2, bitwise_and_6, ne_2, bitwise_and_7, unsqueeze_11, full_default_8, _unsafe_masked_index_put_accumulate_2], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate_2 => _unsafe_masked_index_put_accumulate_2
#   bitwise_and_6 => bitwise_and_6
#   bitwise_and_7 => bitwise_and_7
#   full_default_8 => full_default_8
#   ge_3 => ge_3
#   lt_2 => lt_2
#   ne_2 => ne_2
#   unsqueeze_11 => unsqueeze_11
# Graph fragment:
#   %ge_3 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%primals_1, 0), kwargs = {})
#   %lt_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%primals_1, 30522), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_3, %lt_2), kwargs = {})
#   %ne_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%primals_1, 0), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %ne_2), kwargs = {})
#   %unsqueeze_11 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_7, -1), kwargs = {})
#   %full_default_8 : Tensor "f32[30522, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([30522, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate_2 : Tensor "f32[30522, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_8, %unsqueeze_11, [%primals_1], %mul_83), kwargs = {})
#   return %_unsafe_masked_index_put_accumulate_2
triton_poi_fused_embedding_dense_backward_10 = async_compile.triton('triton_poi_fused_embedding_dense_backward_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_embedding_dense_backward_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 31254528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_10(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3906816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2a/c2au5bkgzr47eeiv3zw6v6utqlaecengojaoshjetscodomsru7d.py
# Topologically Sorted Source Nodes: [view_71, add_29, view_75, add_30, view_79, add_31, convert_element_type_5, mul_76, mul_77, mul_79, mul_80, sum_29, mul_81, sum_30, mul_82, sub_18, sub_19, mul_83, ge_2, lt_1, bitwise_and_4, ne_1, bitwise_and_5, unsqueeze_10, full_default_7, _unsafe_masked_index_put_accumulate_1, ge_3, lt_2, bitwise_and_6, ne_2, bitwise_and_7, unsqueeze_11, full_default_8, _unsafe_masked_index_put_accumulate_2], Original ATen: [aten.view, aten.add, aten.native_dropout_backward, aten.native_layer_norm_backward, aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate_1 => _unsafe_masked_index_put_accumulate_1
#   _unsafe_masked_index_put_accumulate_2 => _unsafe_masked_index_put_accumulate_2
#   add_29 => add_29
#   add_30 => add_30
#   add_31 => add_31
#   bitwise_and_4 => bitwise_and_4
#   bitwise_and_5 => bitwise_and_5
#   bitwise_and_6 => bitwise_and_6
#   bitwise_and_7 => bitwise_and_7
#   convert_element_type_5 => convert_element_type_5
#   full_default_7 => full_default_7
#   full_default_8 => full_default_8
#   ge_2 => ge_2
#   ge_3 => ge_3
#   lt_1 => lt_1
#   lt_2 => lt_2
#   mul_76 => mul_76
#   mul_77 => mul_77
#   mul_79 => mul_79
#   mul_80 => mul_80
#   mul_81 => mul_81
#   mul_82 => mul_82
#   mul_83 => mul_83
#   ne_1 => ne_1
#   ne_2 => ne_2
#   sub_18 => sub_18
#   sub_19 => sub_19
#   sum_29 => sum_29
#   sum_30 => sum_30
#   unsqueeze_10 => unsqueeze_10
#   unsqueeze_11 => unsqueeze_11
#   view_71 => view_71
#   view_75 => view_75
#   view_79 => view_79
# Graph fragment:
#   %mul_72 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_72]
#   %mm_18 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_18]
#   %mm_20 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_20]
#   %mm_22 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_22]
#   %gt : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt]
#   %mul_77 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_77]
#   %primals_7 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_7]
#   %mul : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul]
#   %div_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div_4]
#   %sum_29 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_29]
#   %sum_30 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_30]
#   %expand_1 : Tensor "i64[2, 32][0, 1]cuda:0" = PlaceHolder[target=expand_1]
#   %mul_83 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_83]
#   %_unsafe_masked_index_put_accumulate_1 : Tensor "f32[2, 128][128, 1]cuda:0" = PlaceHolder[target=_unsafe_masked_index_put_accumulate_1]
#   %primals_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %_unsafe_masked_index_put_accumulate_2 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=_unsafe_masked_index_put_accumulate_2]
#   %view_71 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_18, [2, 32, 128]), kwargs = {})
#   %add_29 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_72, %view_71), kwargs = {})
#   %view_75 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_20, [2, 32, 128]), kwargs = {})
#   %add_30 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_29, %view_75), kwargs = {})
#   %view_79 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_22, [2, 32, 128]), kwargs = {})
#   %add_31 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_30, %view_79), kwargs = {})
#   %convert_element_type_5 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt, torch.float32), kwargs = {})
#   %mul_76 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, 1.1111111111111112), kwargs = {})
#   %mul_77 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_31, %mul_76), kwargs = {})
#   %mul_79 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %primals_7), kwargs = {})
#   %mul_80 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, 128), kwargs = {})
#   %sum_29 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_79, [2], True), kwargs = {})
#   %mul_81 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %mul), kwargs = {})
#   %sum_30 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_81, [2], True), kwargs = {})
#   %mul_82 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_30), kwargs = {})
#   %sub_18 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_80, %sum_29), kwargs = {})
#   %sub_19 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_18, %mul_82), kwargs = {})
#   %mul_83 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_4, %sub_19), kwargs = {})
#   %ge_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%expand_1, 0), kwargs = {})
#   %lt_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%expand_1, 2), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_2, %lt_1), kwargs = {})
#   %ne_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%expand_1, -1), kwargs = {})
#   %bitwise_and_5 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %ne_1), kwargs = {})
#   %unsqueeze_10 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_5, -1), kwargs = {})
#   %full_default_7 : Tensor "f32[2, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate_1 : Tensor "f32[2, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_7, %unsqueeze_10, [%expand_1], %mul_83), kwargs = {})
#   %ge_3 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%primals_1, 0), kwargs = {})
#   %lt_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%primals_1, 30522), kwargs = {})
#   %bitwise_and_6 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_3, %lt_2), kwargs = {})
#   %ne_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%primals_1, 0), kwargs = {})
#   %bitwise_and_7 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %ne_2), kwargs = {})
#   %unsqueeze_11 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_7, -1), kwargs = {})
#   %full_default_8 : Tensor "f32[30522, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([30522, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate_2 : Tensor "f32[30522, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_8, %unsqueeze_11, [%primals_1], %mul_83), kwargs = {})
#   return %mul_77,%sum_29,%sum_30,%mul_83,%buf80,%buf82
triton_per_fused_add_embedding_dense_backward_native_dropout_backward_native_layer_norm_backward_view_11 = async_compile.triton('triton_per_fused_add_embedding_dense_backward_native_dropout_backward_native_layer_norm_backward_view_11', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i1', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*i64', 'in_ptr8': '*i64', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_dense_backward_native_dropout_backward_native_layer_norm_backward_view_11', 'mutated_arg_names': ['in_out_ptr0', 'out_ptr3', 'out_ptr4'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': True, 'num_load': 10, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1024, 'r0_': 303616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_dense_backward_native_dropout_backward_native_layer_norm_backward_view_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    x2 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp12 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr5 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp24 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr7 + (x2), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp7.to(tl.float32)
    tmp9 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp6 * tmp10
    tmp13 = tmp11 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp19 = tmp13 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp25 = tl.full([1, 1], 128.0, tl.float32)
    tmp26 = tmp13 * tmp25
    tmp27 = tmp26 - tmp17
    tmp28 = tmp18 * tmp23
    tmp29 = tmp27 - tmp28
    tmp30 = tmp24 * tmp29
    tmp32 = tl.full([1, 1], 1, tl.int64)
    tmp33 = tl.minimum(tmp32, tmp31, tl.PropagateNan.ALL)
    tmp34 = tl.full([1, 1], -2, tl.int64)
    tmp35 = tl.maximum(tmp34, tmp33, tl.PropagateNan.ALL)
    tmp36 = (tl.full([1, 1], 2, tl.int32)).to(tl.int32)
    tmp37 = tmp35 + tmp36
    tmp38 = tmp35 < 0
    tmp39 = tl.where(tmp38, tmp37, tmp35)
    tmp40 = tl.full([1, 1], 0, tl.int64)
    tmp41 = tmp31 >= tmp40
    tmp42 = tl.full([1, 1], 2, tl.int64)
    tmp43 = tmp31 < tmp42
    tmp44 = tmp41 & tmp43
    tmp45 = tl.full([1, 1], -1, tl.int64)
    tmp46 = tmp31 != tmp45
    tmp47 = tmp44 & tmp46
    tmp48 = tl.full([1, 1], 0.0, tl.float32)
    tmp49 = tl.where(tmp47, tmp30, tmp48)
    tmp51 = tl.full([1, 1], 30521, tl.int64)
    tmp52 = tl.minimum(tmp51, tmp50, tl.PropagateNan.ALL)
    tmp53 = tl.full([1, 1], -30522, tl.int64)
    tmp54 = tl.maximum(tmp53, tmp52, tl.PropagateNan.ALL)
    tmp55 = (tl.full([1, 1], 30522, tl.int32)).to(tl.int32)
    tmp56 = tmp54 + tmp55
    tmp57 = tmp54 < 0
    tmp58 = tl.where(tmp57, tmp56, tmp54)
    tmp59 = tmp50 >= tmp40
    tmp60 = tl.full([1, 1], 30522, tl.int64)
    tmp61 = tmp50 < tmp60
    tmp62 = tmp59 & tmp61
    tmp63 = tmp50 != tmp40
    tmp64 = tmp62 & tmp63
    tmp65 = tl.where(tmp64, tmp30, tmp48)
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp11, xmask)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp30, xmask)
    tl.atomic_add(out_ptr3 + (tl.broadcast_to(r0_1 + 128*tmp39, [XBLOCK, R0_BLOCK])), tmp49, xmask, sem='relaxed')
    tl.atomic_add(out_ptr4 + (tl.broadcast_to(r0_1 + 128*tmp58, [XBLOCK, R0_BLOCK])), tmp65, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cl/ccl43wm36u2g7zgjxfqa54dmbxhbfn3ebar3ajwdqn6z3dul4xvj.py
# Topologically Sorted Source Nodes: [sum_33, position_ids, ge_1, lt, bitwise_and_2, ne, bitwise_and_3, unsqueeze_9, full_default_6, _unsafe_masked_index_put_accumulate], Original ATen: [aten.sum, aten.slice, aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate => _unsafe_masked_index_put_accumulate
#   bitwise_and_2 => bitwise_and_2
#   bitwise_and_3 => bitwise_and_3
#   full_default_6 => full_default_6
#   ge_1 => ge_1
#   lt => lt
#   ne => ne
#   position_ids => slice_1
#   sum_33 => sum_33
#   unsqueeze_9 => unsqueeze_9
# Graph fragment:
#   %sum_33 : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_83, [0], True), kwargs = {})
#   %slice_1 : Tensor "i64[1, 32][512, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_2, 1, 0, 32), kwargs = {})
#   %ge_1 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%slice_1, 0), kwargs = {})
#   %lt : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%slice_1, 512), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_1, %lt), kwargs = {})
#   %ne : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%slice_1, -1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %ne), kwargs = {})
#   %unsqueeze_9 : Tensor "b8[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_3, -1), kwargs = {})
#   %full_default_6 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([512, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_6, %unsqueeze_9, [%slice_1], %sum_33), kwargs = {})
#   return %_unsafe_masked_index_put_accumulate
triton_poi_fused_embedding_dense_backward_slice_sum_12 = async_compile.triton('triton_poi_fused_embedding_dense_backward_slice_sum_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_embedding_dense_backward_slice_sum_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 524288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_slice_sum_12(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ek/cekj6cqwj57nahb6evj3q25yythyusxfodgpxoc2akejxfpwqch7.py
# Topologically Sorted Source Nodes: [sum_33, position_ids, ge_1, lt, bitwise_and_2, ne, bitwise_and_3, unsqueeze_9, full_default_6, _unsafe_masked_index_put_accumulate], Original ATen: [aten.sum, aten.slice, aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate => _unsafe_masked_index_put_accumulate
#   bitwise_and_2 => bitwise_and_2
#   bitwise_and_3 => bitwise_and_3
#   full_default_6 => full_default_6
#   ge_1 => ge_1
#   lt => lt
#   ne => ne
#   position_ids => slice_1
#   sum_33 => sum_33
#   unsqueeze_9 => unsqueeze_9
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %mul_83 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_83]
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=_unsafe_masked_index_put_accumulate]
#   %sum_33 : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_83, [0], True), kwargs = {})
#   %slice_1 : Tensor "i64[1, 32][512, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_2, 1, 0, 32), kwargs = {})
#   %ge_1 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%slice_1, 0), kwargs = {})
#   %lt : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%slice_1, 512), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_1, %lt), kwargs = {})
#   %ne : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%slice_1, -1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %ne), kwargs = {})
#   %unsqueeze_9 : Tensor "b8[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_3, -1), kwargs = {})
#   %full_default_6 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([512, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_6, %unsqueeze_9, [%slice_1], %sum_33), kwargs = {})
#   return %buf78
triton_poi_fused_embedding_dense_backward_slice_sum_13 = async_compile.triton('triton_poi_fused_embedding_dense_backward_slice_sum_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_embedding_dense_backward_slice_sum_13', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 33024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_slice_sum_13(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 128
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr1 + (x2), None)
    tmp18 = tl.load(in_ptr1 + (4096 + x2), None)
    tmp1 = tl.full([1], 511, tl.int64)
    tmp2 = tl.minimum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp3 = tl.full([1], -512, tl.int64)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp5 = (tl.full([XBLOCK], 512, tl.int32)).to(tl.int32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp4 < 0
    tmp8 = tl.where(tmp7, tmp6, tmp4)
    tmp9 = tl.full([1], 0, tl.int64)
    tmp10 = tmp0 >= tmp9
    tmp11 = tl.full([1], 512, tl.int64)
    tmp12 = tmp0 < tmp11
    tmp13 = tmp10 & tmp12
    tmp14 = tl.full([1], -1, tl.int64)
    tmp15 = tmp0 != tmp14
    tmp16 = tmp13 & tmp15
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0.0, tl.float32)
    tmp21 = tl.where(tmp16, tmp19, tmp20)
    tl.atomic_add(out_ptr0 + (x0 + 128*tmp8), tmp21, None, sem='relaxed')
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
        primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, expand_1, mul, gt, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, gt_1, mul_6, addmm_4, gt_2, mul_13, permute_11, permute_13, permute_15, getitem_10, getitem_11, getitem_12, getitem_13, gt_3, mul_17, addmm_10, gt_4, mul_26, div, permute_22, permute_25, div_1, permute_33, div_2, permute_44, permute_47, div_3, permute_55, div_4, tangents_1 = args
        args.clear()
        assert_size_stride_grouped((tangents_1, primals_39, mul_26, div, gt_4), ((2, 32, 128), (128, ), (2, 32, 128), (2, 32, 1), (2, 32, 128)), ((4096, 128, 1), (1, ), (4096, 128, 1), (32, 1, 1), (4096, 128, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            tangents_1 = copy_if_misaligned(tangents_1)
            buf2 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf5 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_27, mul_28, sum_1, mul_29, sum_2, mul_30, sub_6, sub_7, mul_31, convert_element_type_1, mul_33, mul_34], Original ATen: [aten.native_layer_norm_backward, aten.native_dropout_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_native_layer_norm_backward_0.run(tangents_1, primals_39, mul_26, div, gt_4, buf2, buf5, 64, 128, stream=raw_stream0)
            del div
            del gt_4
            del primals_39
            buf3 = empty_strided_cuda((128, ), (1, ), torch.float32)
            buf4 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [mul_32, sum_3, sum_4], Original ATen: [aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_1.run(tangents_1, mul_26, buf3, buf4, 128, 64, stream=raw_stream0)
            del mul_26
            del tangents_1
            assert_size_stride(primals_37, (128, 512), (1, 128), 'input')
            buf6 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_1, mul_33, mul_34, view_34, hidden_states_13, permute_21, mm], Original ATen: [aten.native_dropout_backward, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf5, (64, 128), (128, 1), 0), primals_37, out=buf6)
            del primals_37
            assert_size_stride(permute_22, (512, 64), (1, 512), 'input')
            buf7 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_1, mul_33, mul_34, view_34, mm_1], Original ATen: [aten.native_dropout_backward, aten.view, aten.mm]
            extern_kernels.mm(permute_22, reinterpret_tensor(buf5, (64, 128), (128, 1), 0), out=buf7)
            del permute_22
            buf8 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_1, mul_33, mul_34, view_34, sum_5], Original ATen: [aten.native_dropout_backward, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf5, buf8, 128, 64, stream=raw_stream0)
            assert_size_stride(addmm_10, (64, 512), (512, 1), 'input')
            buf9 = reinterpret_tensor(buf6, (2, 32, 512), (16384, 512, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf9, addmm_10, 32768, stream=raw_stream0)
            del addmm_10
            assert_size_stride(primals_35, (512, 128), (1, 512), 'input')
            buf10 = reinterpret_tensor(buf5, (64, 128), (128, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41, view_37, permute_24, mm_2], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf9, (64, 512), (512, 1), 0), primals_35, out=buf10)
            del primals_35
            assert_size_stride(permute_25, (128, 64), (1, 128), 'input')
            buf11 = empty_strided_cuda((128, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41, view_37, mm_3], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.mm]
            extern_kernels.mm(permute_25, reinterpret_tensor(buf9, (64, 512), (512, 1), 0), out=buf11)
            del permute_25
            buf12 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_36, hidden_states_11, hidden_states_12, mul_36, mul_37, mul_38, exp, mul_39, mul_40, add_21, mul_41, view_37, sum_6], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf9, buf12, 512, 64, stream=raw_stream0)
            assert_size_stride_grouped((primals_33, mul_17, div_1, gt_3), ((128, ), (2, 32, 128), (2, 32, 1), (2, 32, 128)), ((1, ), (4096, 128, 1), (32, 1, 1), (4096, 128, 1)), 'input')
            buf15 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf18 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_39, add_22, mul_43, mul_44, sum_7, mul_45, sum_8, mul_46, sub_9, sub_10, mul_47, convert_element_type_2, mul_49, mul_50], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward, aten.native_dropout_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5.run(buf2, buf10, primals_33, mul_17, div_1, gt_3, buf15, buf18, 64, 128, stream=raw_stream0)
            del div_1
            del gt_3
            del primals_33
            buf16 = empty_strided_cuda((128, ), (1, ), torch.float32)
            buf17 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_39, add_22, mul_48, sum_9, sum_10], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_6.run(buf2, buf10, mul_17, buf16, buf17, 128, 64, stream=raw_stream0)
            del buf10
            del mul_17
            assert_size_stride(primals_31, (128, 128), (1, 128), 'input')
            buf19 = reinterpret_tensor(buf2, (64, 128), (128, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [convert_element_type_2, mul_49, mul_50, view_40, hidden_states_8, permute_27, mm_4], Original ATen: [aten.native_dropout_backward, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf18, (64, 128), (128, 1), 0), primals_31, out=buf19)
            del primals_31
            assert_size_stride(getitem_10, (2, 2, 32, 64), (4096, 64, 128, 1), 'input')
            buf20 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_2, mul_49, mul_50, view_40, transpose_7, reshape_3, hidden_states_8, permute_28, mm_5], Original ATen: [aten.native_dropout_backward, aten.view, aten.transpose, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(getitem_10, (128, 64), (1, 128), 0), reinterpret_tensor(buf18, (64, 128), (128, 1), 0), out=buf20)
            buf21 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_2, mul_49, mul_50, view_40, sum_11], Original ATen: [aten.native_dropout_backward, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf18, buf21, 128, 64, stream=raw_stream0)
            assert_size_stride_grouped((permute_11, permute_13, permute_15, expand_3, getitem_11, getitem_12, getitem_13), ((2, 2, 32, 64), (2, 2, 32, 64), (2, 2, 32, 64), (2, 2, 32, 32), (2, 2, 32), (), ()), ((4096, 64, 128, 1), (4096, 64, 128, 1), (4096, 64, 128, 1), (1024, 0, 32, 1), (64, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [view_42, view_43, permute_30, _scaled_dot_product_efficient_attention_backward], Original ATen: [aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf22 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf19, (2, 2, 32, 64), (4096, 64, 128, 1), 0), permute_11, permute_13, permute_15, expand_3, getitem_10, getitem_11, getitem_12, getitem_13, 0.1, [True, True, True, False], scale=0.125)
            del getitem_10
            del getitem_11
            del getitem_12
            del getitem_13
            del permute_11
            del permute_13
            del permute_15
            buf23 = buf22[0]
            assert_tensor_metadata(buf23, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf23, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf24 = buf22[1]
            assert_tensor_metadata(buf24, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf24, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf25 = buf22[2]
            assert_tensor_metadata(buf25, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf25, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf22
            assert_size_stride(primals_29, (128, 128), (1, 128), 'input')
            buf26 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [permute_31, view_45, view_46, linear_8, permute_32, mm_6], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf25, (64, 128), (128, 1), 0), primals_29, out=buf26)
            del primals_29
            assert_size_stride(permute_33, (128, 64), (1, 128), 'input')
            buf27 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_31, view_45, view_46, mm_7], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_33, reinterpret_tensor(buf25, (64, 128), (128, 1), 0), out=buf27)
            buf28 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_31, view_45, view_46, sum_12], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf25, buf28, 128, 64, stream=raw_stream0)
            assert_size_stride(primals_27, (128, 128), (1, 128), 'input')
            buf29 = reinterpret_tensor(buf25, (64, 128), (128, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [permute_35, view_49, view_50, linear_7, permute_36, mm_8], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf24, (64, 128), (128, 1), 0), primals_27, out=buf29)
            del primals_27
            buf30 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_35, view_49, view_50, mm_9], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_33, reinterpret_tensor(buf24, (64, 128), (128, 1), 0), out=buf30)
            buf31 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_35, view_49, view_50, sum_13], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf24, buf31, 128, 64, stream=raw_stream0)
            assert_size_stride(primals_25, (128, 128), (1, 128), 'input')
            buf32 = reinterpret_tensor(buf24, (64, 128), (128, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [permute_39, view_53, view_54, linear_6, permute_40, mm_10], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf23, (64, 128), (128, 1), 0), primals_25, out=buf32)
            del primals_25
            buf33 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_39, view_53, view_54, mm_11], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_33, reinterpret_tensor(buf23, (64, 128), (128, 1), 0), out=buf33)
            del permute_33
            buf34 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_39, view_53, view_54, sum_14], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf23, buf34, 128, 64, stream=raw_stream0)
            assert_size_stride_grouped((primals_23, mul_13, div_2, gt_2), ((128, ), (2, 32, 128), (2, 32, 1), (2, 32, 128)), ((1, ), (4096, 128, 1), (32, 1, 1), (4096, 128, 1)), 'input')
            buf35 = reinterpret_tensor(buf23, (2, 32, 128), (4096, 128, 1), 0); del buf23  # reuse
            buf38 = buf35; del buf35  # reuse
            buf41 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [view_48, add_23, view_52, add_24, view_56, add_25, mul_52, mul_53, sum_15, mul_54, sum_16, mul_55, sub_12, sub_13, mul_56, convert_element_type_3, mul_58, mul_59], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward, aten.native_dropout_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_7.run(buf38, buf15, buf26, buf29, buf32, primals_23, mul_13, div_2, gt_2, buf41, 64, 128, stream=raw_stream0)
            del div_2
            del gt_2
            del primals_23
            buf39 = empty_strided_cuda((128, ), (1, ), torch.float32)
            buf40 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_48, add_23, view_52, add_24, view_56, add_25, mul_57, sum_17, sum_18], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_8.run(buf15, buf26, buf29, buf32, mul_13, buf39, buf40, 128, 64, stream=raw_stream0)
            del buf15
            del buf26
            del mul_13
            assert_size_stride(primals_21, (128, 512), (1, 128), 'input')
            buf42 = reinterpret_tensor(buf9, (64, 512), (512, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [convert_element_type_3, mul_58, mul_59, view_57, hidden_states_5, permute_43, mm_12], Original ATen: [aten.native_dropout_backward, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf41, (64, 128), (128, 1), 0), primals_21, out=buf42)
            del primals_21
            assert_size_stride(permute_44, (512, 64), (1, 512), 'input')
            buf43 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_3, mul_58, mul_59, view_57, mm_13], Original ATen: [aten.native_dropout_backward, aten.view, aten.mm]
            extern_kernels.mm(permute_44, reinterpret_tensor(buf41, (64, 128), (128, 1), 0), out=buf43)
            del permute_44
            buf44 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_3, mul_58, mul_59, view_57, sum_19], Original ATen: [aten.native_dropout_backward, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf41, buf44, 128, 64, stream=raw_stream0)
            assert_size_stride(addmm_4, (64, 512), (512, 1), 'input')
            buf45 = reinterpret_tensor(buf42, (2, 32, 512), (16384, 512, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [view_59, hidden_states_3, hidden_states_4, mul_61, mul_62, mul_63, exp_1, mul_64, mul_65, add_27, mul_66], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf45, addmm_4, 32768, stream=raw_stream0)
            del addmm_4
            assert_size_stride(primals_19, (512, 128), (1, 512), 'input')
            buf46 = reinterpret_tensor(buf41, (64, 128), (128, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [view_59, hidden_states_3, hidden_states_4, mul_61, mul_62, mul_63, exp_1, mul_64, mul_65, add_27, mul_66, view_60, permute_46, mm_14], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf45, (64, 512), (512, 1), 0), primals_19, out=buf46)
            del primals_19
            assert_size_stride(permute_47, (128, 64), (1, 128), 'input')
            buf47 = empty_strided_cuda((128, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_59, hidden_states_3, hidden_states_4, mul_61, mul_62, mul_63, exp_1, mul_64, mul_65, add_27, mul_66, view_60, mm_15], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.mm]
            extern_kernels.mm(permute_47, reinterpret_tensor(buf45, (64, 512), (512, 1), 0), out=buf47)
            del permute_47
            buf48 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_59, hidden_states_3, hidden_states_4, mul_61, mul_62, mul_63, exp_1, mul_64, mul_65, add_27, mul_66, view_60, sum_20], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf45, buf48, 512, 64, stream=raw_stream0)
            del buf45
            assert_size_stride_grouped((primals_17, mul_6, div_3, gt_1), ((128, ), (2, 32, 128), (2, 32, 1), (2, 32, 128)), ((1, ), (4096, 128, 1), (32, 1, 1), (4096, 128, 1)), 'input')
            buf51 = reinterpret_tensor(buf32, (2, 32, 128), (4096, 128, 1), 0); del buf32  # reuse
            buf54 = reinterpret_tensor(buf29, (2, 32, 128), (4096, 128, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [view_62, add_28, mul_68, mul_69, sum_21, mul_70, sum_22, mul_71, sub_15, sub_16, mul_72, convert_element_type_4, mul_74, mul_75], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward, aten.native_dropout_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_dropout_backward_native_layer_norm_backward_view_5.run(buf38, buf46, primals_17, mul_6, div_3, gt_1, buf51, buf54, 64, 128, stream=raw_stream0)
            del div_3
            del gt_1
            del primals_17
            buf52 = empty_strided_cuda((128, ), (1, ), torch.float32)
            buf53 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_62, add_28, mul_73, sum_23, sum_24], Original ATen: [aten.view, aten.add, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_6.run(buf38, buf46, mul_6, buf52, buf53, 128, 64, stream=raw_stream0)
            del buf38
            del mul_6
            assert_size_stride(primals_15, (128, 128), (1, 128), 'input')
            buf55 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [convert_element_type_4, mul_74, mul_75, view_63, hidden_states, permute_49, mm_16], Original ATen: [aten.native_dropout_backward, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf54, (64, 128), (128, 1), 0), primals_15, out=buf55)
            del primals_15
            assert_size_stride(getitem_2, (2, 2, 32, 64), (4096, 64, 128, 1), 'input')
            buf56 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_4, mul_74, mul_75, view_63, transpose_3, reshape_1, hidden_states, permute_50, mm_17], Original ATen: [aten.native_dropout_backward, aten.view, aten.transpose, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(getitem_2, (128, 64), (1, 128), 0), reinterpret_tensor(buf54, (64, 128), (128, 1), 0), out=buf56)
            buf57 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_4, mul_74, mul_75, view_63, sum_25], Original ATen: [aten.native_dropout_backward, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf54, buf57, 128, 64, stream=raw_stream0)
            del buf54
            assert_size_stride_grouped((permute_1, permute_3, permute_5, getitem_3, getitem_4, getitem_5), ((2, 2, 32, 64), (2, 2, 32, 64), (2, 2, 32, 64), (2, 2, 32), (), ()), ((4096, 64, 128, 1), (4096, 64, 128, 1), (4096, 64, 128, 1), (64, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [view_65, view_66, permute_52, _scaled_dot_product_efficient_attention_backward_1], Original ATen: [aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf58 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf55, (2, 2, 32, 64), (4096, 64, 128, 1), 0), permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, 0.1, [True, True, True, False], scale=0.125)
            del expand_3
            del getitem_2
            del getitem_3
            del getitem_4
            del getitem_5
            del permute_1
            del permute_3
            del permute_5
            buf59 = buf58[0]
            assert_tensor_metadata(buf59, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf59, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf60 = buf58[1]
            assert_tensor_metadata(buf60, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf60, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf61 = buf58[2]
            assert_tensor_metadata(buf61, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf61, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf58
            assert_size_stride(primals_13, (128, 128), (1, 128), 'input')
            buf62 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [permute_53, view_68, view_69, linear_2, permute_54, mm_18], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf61, (64, 128), (128, 1), 0), primals_13, out=buf62)
            del primals_13
            assert_size_stride(permute_55, (128, 64), (1, 128), 'input')
            buf63 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_53, view_68, view_69, mm_19], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_55, reinterpret_tensor(buf61, (64, 128), (128, 1), 0), out=buf63)
            buf64 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_53, view_68, view_69, sum_26], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf61, buf64, 128, 64, stream=raw_stream0)
            assert_size_stride(primals_11, (128, 128), (1, 128), 'input')
            buf65 = reinterpret_tensor(buf61, (64, 128), (128, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [permute_57, view_72, view_73, linear_1, permute_58, mm_20], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf60, (64, 128), (128, 1), 0), primals_11, out=buf65)
            del primals_11
            buf66 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_57, view_72, view_73, mm_21], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_55, reinterpret_tensor(buf60, (64, 128), (128, 1), 0), out=buf66)
            buf67 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_57, view_72, view_73, sum_27], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf60, buf67, 128, 64, stream=raw_stream0)
            assert_size_stride(primals_9, (128, 128), (1, 128), 'input')
            buf68 = reinterpret_tensor(buf60, (64, 128), (128, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [permute_61, view_76, view_77, linear, permute_62, mm_22], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf59, (64, 128), (128, 1), 0), primals_9, out=buf68)
            del primals_9
            buf69 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_61, view_76, view_77, mm_23], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(permute_55, reinterpret_tensor(buf59, (64, 128), (128, 1), 0), out=buf69)
            del permute_55
            buf70 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_61, view_76, view_77, sum_28], Original ATen: [aten.transpose, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_dropout_backward_sum_view_2.run(buf59, buf70, 128, 64, stream=raw_stream0)
            buf79 = empty_strided_cuda((2, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [ge_2, lt_1, bitwise_and_4, ne_1, bitwise_and_5, unsqueeze_10, full_default_7, _unsafe_masked_index_put_accumulate_1], Original ATen: [aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_9.run(buf79, 256, stream=raw_stream0)
            buf81 = empty_strided_cuda((30522, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [ge_3, lt_2, bitwise_and_6, ne_2, bitwise_and_7, unsqueeze_11, full_default_8, _unsafe_masked_index_put_accumulate_2], Original ATen: [aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_10.run(buf81, 3906816, stream=raw_stream0)
            assert_size_stride_grouped((gt, primals_7, mul, div_4, expand_1, primals_1), ((2, 32, 128), (128, ), (2, 32, 128), (2, 32, 1), (2, 32), (2, 32)), ((4096, 128, 1), (1, ), (4096, 128, 1), (32, 1, 1), (0, 1), (32, 1)), 'input')
            primals_1 = copy_if_misaligned(primals_1)
            buf71 = buf51; del buf51  # reuse
            buf74 = reinterpret_tensor(buf59, (2, 32, 128), (4096, 128, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [view_71, add_29, view_75, add_30, view_79, add_31, convert_element_type_5, mul_76, mul_77, mul_79, mul_80, sum_29, mul_81, sum_30, mul_82, sub_18, sub_19, mul_83, ge_2, lt_1, bitwise_and_4, ne_1, bitwise_and_5, unsqueeze_10, full_default_7, _unsafe_masked_index_put_accumulate_1, ge_3, lt_2, bitwise_and_6, ne_2, bitwise_and_7, unsqueeze_11, full_default_8, _unsafe_masked_index_put_accumulate_2], Original ATen: [aten.view, aten.add, aten.native_dropout_backward, aten.native_layer_norm_backward, aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_dense_backward_native_dropout_backward_native_layer_norm_backward_view_11.run(buf71, buf62, buf65, buf68, gt, primals_7, mul, div_4, expand_1, primals_1, buf74, buf79, buf81, 64, 128, stream=raw_stream0)
            del buf62
            del buf65
            del buf68
            del div_4
            del expand_1
            del gt
            del primals_1
            del primals_7
            buf75 = empty_strided_cuda((128, ), (1, ), torch.float32)
            buf76 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [mul_84, sum_31, sum_32], Original ATen: [aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_1.run(buf71, mul, buf75, buf76, 128, 64, stream=raw_stream0)
            del buf71
            del mul
            buf77 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_33, position_ids, ge_1, lt, bitwise_and_2, ne, bitwise_and_3, unsqueeze_9, full_default_6, _unsafe_masked_index_put_accumulate], Original ATen: [aten.sum, aten.slice, aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_slice_sum_12.run(buf77, 65536, stream=raw_stream0)
            assert_size_stride(primals_2, (1, 512), (512, 1), 'input')
            # Topologically Sorted Source Nodes: [sum_33, position_ids, ge_1, lt, bitwise_and_2, ne, bitwise_and_3, unsqueeze_9, full_default_6, _unsafe_masked_index_put_accumulate], Original ATen: [aten.sum, aten.slice, aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_slice_sum_13.run(primals_2, buf74, buf77, 4096, stream=raw_stream0)
            del buf74
            del primals_2
        return (None, None, None, buf81, buf79, buf77, buf75, buf76, reinterpret_tensor(buf69, (128, 128), (1, 128), 0), reinterpret_tensor(buf70, (128, ), (1, ), 0), reinterpret_tensor(buf66, (128, 128), (1, 128), 0), reinterpret_tensor(buf67, (128, ), (1, ), 0), reinterpret_tensor(buf63, (128, 128), (1, 128), 0), reinterpret_tensor(buf64, (128, ), (1, ), 0), reinterpret_tensor(buf56, (128, 128), (1, 128), 0), reinterpret_tensor(buf57, (128, ), (1, ), 0), buf52, buf53, reinterpret_tensor(buf47, (512, 128), (1, 512), 0), reinterpret_tensor(buf48, (512, ), (1, ), 0), reinterpret_tensor(buf43, (128, 512), (1, 128), 0), reinterpret_tensor(buf44, (128, ), (1, ), 0), buf39, buf40, reinterpret_tensor(buf33, (128, 128), (1, 128), 0), reinterpret_tensor(buf34, (128, ), (1, ), 0), reinterpret_tensor(buf30, (128, 128), (1, 128), 0), reinterpret_tensor(buf31, (128, ), (1, ), 0), reinterpret_tensor(buf27, (128, 128), (1, 128), 0), reinterpret_tensor(buf28, (128, ), (1, ), 0), reinterpret_tensor(buf20, (128, 128), (1, 128), 0), reinterpret_tensor(buf21, (128, ), (1, ), 0), buf16, buf17, reinterpret_tensor(buf11, (512, 128), (1, 512), 0), reinterpret_tensor(buf12, (512, ), (1, ), 0), reinterpret_tensor(buf7, (128, 512), (1, 128), 0), reinterpret_tensor(buf8, (128, ), (1, ), 0), buf3, buf4, None, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    primals_7 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_19 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    primals_21 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_23 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_25 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_27 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_29 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_31 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_33 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_35 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    primals_37 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_39 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    expand_1 = rand_strided((2, 32), (0, 1), device='cuda:0', dtype=torch.int64)
    mul = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    gt = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bool)
    permute_1 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    permute_3 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    permute_5 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    expand_3 = rand_strided((2, 2, 32, 32), (1024, 0, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_2 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    getitem_3 = rand_strided((2, 2, 32), (64, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_4 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_5 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    gt_1 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bool)
    mul_6 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    addmm_4 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    gt_2 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bool)
    mul_13 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    permute_11 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    permute_13 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    permute_15 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    getitem_10 = rand_strided((2, 2, 32, 64), (4096, 64, 128, 1), device='cuda:0', dtype=torch.float32)
    getitem_11 = rand_strided((2, 2, 32), (64, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_12 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_13 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    gt_3 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bool)
    mul_17 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    addmm_10 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    gt_4 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.bool)
    mul_26 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    div = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_22 = rand_strided((512, 64), (1, 512), device='cuda:0', dtype=torch.float32)
    permute_25 = rand_strided((128, 64), (1, 128), device='cuda:0', dtype=torch.float32)
    div_1 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_33 = rand_strided((128, 64), (1, 128), device='cuda:0', dtype=torch.float32)
    div_2 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_44 = rand_strided((512, 64), (1, 512), device='cuda:0', dtype=torch.float32)
    permute_47 = rand_strided((128, 64), (1, 128), device='cuda:0', dtype=torch.float32)
    div_3 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_55 = rand_strided((128, 64), (1, 128), device='cuda:0', dtype=torch.float32)
    div_4 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((2, 32, 128), (4096, 128, 1), device='cuda:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, expand_1, mul, gt, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, gt_1, mul_6, addmm_4, gt_2, mul_13, permute_11, permute_13, permute_15, getitem_10, getitem_11, getitem_12, getitem_13, gt_3, mul_17, addmm_10, gt_4, mul_26, div, permute_22, permute_25, div_1, permute_33, div_2, permute_44, permute_47, div_3, permute_55, div_4, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

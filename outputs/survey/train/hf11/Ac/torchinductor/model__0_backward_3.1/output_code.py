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


# kernel path: /workspace/work/survey/cache/lq/clq2vkyqppkr7t2ym3jf7h6csklesdvekzewufaeezgx5gqkedsb.py
# Topologically Sorted Source Nodes: [view_70, mul_72, mul_73, sum_1, mul_74, sum_2, mul_75, sub_16, sub_17, mul_76], Original ATen: [aten.view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_72 => mul_72
#   mul_73 => mul_73
#   mul_74 => mul_74
#   mul_75 => mul_75
#   mul_76 => mul_76
#   sub_16 => sub_16
#   sub_17 => sub_17
#   sum_1 => sum_1
#   sum_2 => sum_2
#   view_70 => view_70
# Graph fragment:
#   %mm_2 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %primals_76 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_76]
#   %mul_69 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_69]
#   %div : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div]
#   %sum_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_2]
#   %view_70 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 32, 512]), kwargs = {})
#   %mul_72 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_70, %primals_76), kwargs = {})
#   %mul_73 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, 512), kwargs = {})
#   %sum_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_72, [2], True), kwargs = {})
#   %mul_74 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %mul_69), kwargs = {})
#   %sum_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_74, [2], True), kwargs = {})
#   %mul_75 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_69, %sum_2), kwargs = {})
#   %sub_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_73, %sum_1), kwargs = {})
#   %sub_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_16, %mul_75), kwargs = {})
#   %mul_76 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %sub_17), kwargs = {})
#   return %sum_1,%sum_2,%mul_76
triton_per_fused_native_layer_norm_backward_view_0 = async_compile.triton('triton_per_fused_native_layer_norm_backward_view_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_backward_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 526336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_backward_view_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp2 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tl.full([1, 1], 512.0, tl.float32)
    tmp15 = tmp2 * tmp14
    tmp16 = tmp15 - tmp6
    tmp17 = tmp7 * tmp12
    tmp18 = tmp16 - tmp17
    tmp19 = tmp13 * tmp18
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/we/cwe3vpkk4ram4sw4zo5ht6ng62ff5umb63zpct3zs2l23t7fpasi.py
# Topologically Sorted Source Nodes: [view_70, mul_77, sum_3, sum_4], Original ATen: [aten.view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_77 => mul_77
#   sum_3 => sum_3
#   sum_4 => sum_4
#   view_70 => view_70
# Graph fragment:
#   %mm_2 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mul_69 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_69]
#   %view_70 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 32, 512]), kwargs = {})
#   %mul_77 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_70, %mul_69), kwargs = {})
#   %sum_3 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_77, [0, 1]), kwargs = {})
#   %sum_4 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_70, [0, 1]), kwargs = {})
#   return %sum_3,%sum_4
triton_per_fused_native_layer_norm_backward_view_1 = async_compile.triton('triton_per_fused_native_layer_norm_backward_view_1', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_backward_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 270336, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_backward_view_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/rq/crqwvmoohy4ftbekkfkynst3q7a2qjqfs7ld3oqoj4ezgchaaax6.py
# Topologically Sorted Source Nodes: [view_71, sum_5, sum_11], Original ATen: [aten.view, aten.sum]
# Source node to ATen node mapping:
#   sum_11 => sum_11
#   sum_5 => sum_5
#   view_71 => view_71
# Graph fragment:
#   %mul_76 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_76]
#   %view_71 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_76, [64, 512]), kwargs = {})
#   %sum_5 : Tensor "f32[1, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_71, [0], True), kwargs = {})
#   %sum_11 : Tensor "f32[1, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_71, [0], True), kwargs = {})
#   return %sum_5,%sum_11
triton_per_fused_sum_view_2 = async_compile.triton('triton_per_fused_sum_view_2', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 139264, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_sum_view_2(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr1 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rj/crjybvwfp7hb3quufu3r6nacysdr4mta6bhsgnirrjicmgnmbrmo.py
# Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
# Source node to ATen node mapping:
#   add_60 => add_60
#   exp => exp
#   hidden_states_21 => view_64
#   hidden_states_22 => add_54, erf_5, mul_67
#   mul_79 => mul_79
#   mul_80 => mul_80
#   mul_81 => mul_81
#   mul_82 => mul_82
#   mul_83 => mul_83
#   mul_84 => mul_84
#   view_73 => view_73
# Graph fragment:
#   %mm_3 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %addmm_22 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=addmm_22]
#   %view_73 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 2048]), kwargs = {})
#   %view_64 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_22, [2, 32, 2048]), kwargs = {})
#   %mul_67 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, 0.7071067811865476), kwargs = {})
#   %erf_5 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_67,), kwargs = {})
#   %add_54 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_5, 1), kwargs = {})
#   %mul_79 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_54, 0.5), kwargs = {})
#   %mul_80 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, %view_64), kwargs = {})
#   %mul_81 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, -0.5), kwargs = {})
#   %exp : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%mul_81,), kwargs = {})
#   %mul_82 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%exp, 0.3989422804014327), kwargs = {})
#   %mul_83 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, %mul_82), kwargs = {})
#   %add_60 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %mul_83), kwargs = {})
#   %mul_84 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_73, %add_60), kwargs = {})
#   return %mul_84
triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3 = async_compile.triton('triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2097152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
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


# kernel path: /workspace/work/survey/cache/pm/cpmz3kbp7x3xj6ub2cf4augr3a75iza66b7z4d4e65rpgjv3xk3j.py
# Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84, view_74, sum_6], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
# Source node to ATen node mapping:
#   add_60 => add_60
#   exp => exp
#   hidden_states_21 => view_64
#   hidden_states_22 => add_54, erf_5, mul_67
#   mul_79 => mul_79
#   mul_80 => mul_80
#   mul_81 => mul_81
#   mul_82 => mul_82
#   mul_83 => mul_83
#   mul_84 => mul_84
#   sum_6 => sum_6
#   view_73 => view_73
#   view_74 => view_74
# Graph fragment:
#   %mul_84 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0" = PlaceHolder[target=mul_84]
#   %view_73 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 2048]), kwargs = {})
#   %view_64 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_22, [2, 32, 2048]), kwargs = {})
#   %mul_67 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, 0.7071067811865476), kwargs = {})
#   %erf_5 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_67,), kwargs = {})
#   %add_54 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_5, 1), kwargs = {})
#   %mul_79 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_54, 0.5), kwargs = {})
#   %mul_80 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, %view_64), kwargs = {})
#   %mul_81 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, -0.5), kwargs = {})
#   %exp : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%mul_81,), kwargs = {})
#   %mul_82 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%exp, 0.3989422804014327), kwargs = {})
#   %mul_83 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_64, %mul_82), kwargs = {})
#   %add_60 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %mul_83), kwargs = {})
#   %mul_84 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_73, %add_60), kwargs = {})
#   %view_74 : Tensor "f32[64, 2048][2048, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_84, [64, 2048]), kwargs = {})
#   %sum_6 : Tensor "f32[1, 2048][2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_74, [0], True), kwargs = {})
#   return %sum_6
triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4 = async_compile.triton('triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 540672, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2048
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
    tmp0 = tl.load(in_ptr0 + (x0 + 2048*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ys/cysnfckmdl27mwel4nspwphpebc7syiy4bxseawej4cxmzo4h3f3.py
# Topologically Sorted Source Nodes: [slice_52, slice_53, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, mul_92, slice_56, slice_57, neg_12, full_default_13, add_62, cos_1, cos_3, mul_93, add_63, full_default_17, add_66], Original ATen: [aten.slice, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.neg, aten.slice_backward]
# Source node to ATen node mapping:
#   add_62 => add_62
#   add_63 => add_63
#   add_66 => add_66
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   float_1 => convert_element_type
#   freqs => mul
#   full_default_13 => full_default_13
#   full_default_17 => full_default_17
#   getitem_9 => unsqueeze_10
#   mul_92 => mul_92
#   mul_93 => mul_93
#   neg_12 => neg_12
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   slice_52 => slice_52
#   slice_53 => slice_53
#   slice_56 => slice_56
#   slice_57 => slice_57
# Graph fragment:
#   %getitem_69 : Tensor "f32[2, 8, 32, 64][16384, 64, 512, 1]cuda:0" = PlaceHolder[target=getitem_69]
#   %primals_3 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=primals_3]
#   %slice_52 : Tensor "f32[2, 8, 32, 16][16384, 64, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_69, 3, 0, 16), kwargs = {})
#   %slice_53 : Tensor "f32[2, 8, 32, 48][16384, 64, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_69, 3, 16, 64), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %primals_3), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 8][256, 8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 8][256, 8, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 8]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 8][512, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 16]), kwargs = {})
#   %sin : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %mul_92 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_52, %unsqueeze_13), kwargs = {})
#   %slice_56 : Tensor "f32[2, 8, 32, 8][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_92, 3, 0, 8), kwargs = {})
#   %slice_57 : Tensor "f32[2, 8, 32, 8][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_92, 3, 8, 16), kwargs = {})
#   %neg_12 : Tensor "f32[2, 8, 32, 8][2048, 8, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_56,), kwargs = {})
#   %full_default_13 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=24] = call_function[target=torch.ops.aten.full.default](args = ([2, 8, 32, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_13, %neg_12, 3, 8, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_13, %slice_57, 3, 0, 8), kwargs = {})
#   %add_62 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %cos : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %mul_93 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_52, %unsqueeze_12), kwargs = {})
#   %add_63 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_62, %mul_93), kwargs = {})
#   %full_default_17 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=24] = call_function[target=torch.ops.aten.full.default](args = ([2, 8, 32, 64], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_4 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_17, %slice_53, 3, 16, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_5 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_17, %add_63, 3, 0, 16), kwargs = {})
#   %add_66 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_4, %slice_scatter_default_5), kwargs = {})
#   return %add_66
triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5 = async_compile.triton('triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 655392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x4 = xindex
    x2 = ((xindex // 512) % 32)
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 16, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.load(in_ptr0 + (x4), tmp3, other=0.0)
    tmp5 = tl.full([1], 0.0, tl.float32)
    tmp6 = tl.where(tmp3, tmp4, tmp5)
    tmp7 = tmp1 < tmp2
    tmp8 = (x0).to(tl.int64)
    tmp9 = (tmp8).to(tl.int64)
    tmp10 = tl.full([1], 8, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tmp11 & tmp7
    tmp13 = tl.load(in_ptr0 + ((-8) + x4), tmp12, other=0.0)
    tmp14 = tl.load(in_ptr1 + ((x4 % 8)), tmp12, eviction_policy='evict_last', other=0.0)
    tmp15 = (x2).to(tl.float32)
    tmp16 = (tmp15).to(tl.float32)
    tmp17 = tmp16 * tmp14
    tmp18 = tl_math.sin(tmp17)
    tmp19 = tmp13 * tmp18
    tmp20 = -tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp12, tmp20, tmp21)
    tmp23 = tl.full([1], 0.0, tl.float32)
    tmp24 = tl.where(tmp11, tmp22, tmp23)
    tmp25 = tmp9 < tmp10
    tmp26 = tmp25 & tmp7
    tmp27 = tl.load(in_ptr0 + (8 + x4), tmp26, other=0.0)
    tmp28 = tl.load(in_ptr1 + ((x4 % 8)), tmp26, eviction_policy='evict_last', other=0.0)
    tmp29 = (x2).to(tl.float32)
    tmp30 = (tmp29).to(tl.float32)
    tmp31 = tmp30 * tmp28
    tmp32 = tl_math.sin(tmp31)
    tmp33 = tmp27 * tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp26, tmp33, tmp34)
    tmp36 = tl.where(tmp25, tmp35, tmp23)
    tmp37 = tmp24 + tmp36
    tmp38 = tl.load(in_ptr0 + (x4), tmp7, other=0.0)
    tmp39 = tl.load(in_ptr1 + ((x4 % 8)), tmp7, eviction_policy='evict_last', other=0.0)
    tmp40 = (x2).to(tl.float32)
    tmp41 = (tmp40).to(tl.float32)
    tmp42 = tmp41 * tmp39
    tmp43 = tl_math.cos(tmp42)
    tmp44 = tmp38 * tmp43
    tmp45 = tmp37 + tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp7, tmp45, tmp46)
    tmp48 = tl.where(tmp7, tmp47, tmp5)
    tmp49 = tmp6 + tmp48
    tl.store(out_ptr0 + (x4), tmp49, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vf/cvffnm33sanrkewemz3oid5ood6aktce3fu52y5fkj7uv7nyomyj.py
# Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2], Original ATen: [aten.cat, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   cat_25 => cat_25
#   clone_2 => clone_2
#   permute_54 => permute_54
# Graph fragment:
#   %add_67 : Tensor "f32[2, 8, 32, 64][16384, 64, 512, 1]cuda:0" = PlaceHolder[target=add_67]
#   %add_66 : Tensor "f32[2, 8, 32, 64][16384, 64, 512, 1]cuda:0" = PlaceHolder[target=add_66]
#   %getitem_70 : Tensor "f32[2, 8, 32, 64][16384, 64, 512, 1]cuda:0" = PlaceHolder[target=getitem_70]
#   %cat_25 : Tensor "f32[2, 8, 32, 192][49152, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_67, %add_66, %getitem_70], 3), kwargs = {})
#   %permute_54 : Tensor "f32[2, 32, 8, 192][49152, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%cat_25, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_54,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused_cat_clone_transpose_6 = async_compile.triton('triton_poi_fused_cat_clone_transpose_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_clone_transpose_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1179648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_transpose_6(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 192)
    x1 = xindex // 192
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 64, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (64*x1 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 128, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr1 + (64*x1 + ((-64) + x0)), tmp11, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp0 >= tmp9
    tmp14 = tl.full([1], 192, tl.int64)
    tmp15 = tmp0 < tmp14
    tmp16 = tl.load(in_ptr2 + (64*x1 + ((-128) + x0)), tmp13, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.where(tmp11, tmp12, tmp16)
    tmp18 = tl.where(tmp6, tmp7, tmp17)
    tl.store(out_ptr0 + (x2), tmp18, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7g/c7gmqnp7obpoxbdgwf2of4eu3adanf2bzbszbldoaoyheko7cuzz.py
# Topologically Sorted Source Nodes: [view_76, mul_86, mul_87, sum_7, mul_88, sum_8, mul_89, sub_19, sub_20, mul_90, add_61, view_85, mul_97, mul_98, sum_13, mul_99, sum_14, mul_100, sub_22, sub_23, mul_101, add_68], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_61 => add_61
#   add_68 => add_68
#   mul_100 => mul_100
#   mul_101 => mul_101
#   mul_86 => mul_86
#   mul_87 => mul_87
#   mul_88 => mul_88
#   mul_89 => mul_89
#   mul_90 => mul_90
#   mul_97 => mul_97
#   mul_98 => mul_98
#   mul_99 => mul_99
#   sub_19 => sub_19
#   sub_20 => sub_20
#   sub_22 => sub_22
#   sub_23 => sub_23
#   sum_13 => sum_13
#   sum_14 => sum_14
#   sum_7 => sum_7
#   sum_8 => sum_8
#   view_76 => view_76
#   view_85 => view_85
# Graph fragment:
#   %mm_5 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %primals_70 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_70]
#   %mul_58 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_58]
#   %mm_9 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %primals_64 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_64]
#   %mul_76 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_76]
#   %div_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=div_1]
#   %sum_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_7]
#   %sum_8 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_8]
#   %sum_13 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_13]
#   %sum_14 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_14]
#   %view_76 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 512]), kwargs = {})
#   %mul_86 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_76, %primals_70), kwargs = {})
#   %mul_87 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, 512), kwargs = {})
#   %sum_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_86, [2], True), kwargs = {})
#   %mul_88 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %mul_58), kwargs = {})
#   %sum_8 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_88, [2], True), kwargs = {})
#   %mul_89 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %sum_8), kwargs = {})
#   %sub_19 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_87, %sum_7), kwargs = {})
#   %sub_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_19, %mul_89), kwargs = {})
#   %mul_90 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_20), kwargs = {})
#   %add_61 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_76, %mul_90), kwargs = {})
#   %view_85 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 32, 512]), kwargs = {})
#   %mul_97 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_85, %primals_64), kwargs = {})
#   %mul_98 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_97, 512), kwargs = {})
#   %sum_13 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_97, [2], True), kwargs = {})
#   %mul_99 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_97, %mul_58), kwargs = {})
#   %sum_14 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_99, [2], True), kwargs = {})
#   %mul_100 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %sum_14), kwargs = {})
#   %sub_22 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_98, %sum_13), kwargs = {})
#   %sub_23 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_22, %mul_100), kwargs = {})
#   %mul_101 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_23), kwargs = {})
#   %add_68 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_61, %mul_101), kwargs = {})
#   return %sum_7,%sum_8,%sum_13,%sum_14,%add_68
triton_per_fused_add_native_layer_norm_backward_view_7 = async_compile.triton('triton_per_fused_add_native_layer_norm_backward_view_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_native_layer_norm_backward_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 790528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_native_layer_norm_backward_view_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr5 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp26 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp2 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp15 * tmp7
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(xmask, tmp21, 0)
    tmp24 = tl.sum(tmp23, 1)[:, None].to(tl.float32)
    tmp27 = tl.full([1, 1], 512.0, tl.float32)
    tmp28 = tmp2 * tmp27
    tmp29 = tmp28 - tmp6
    tmp30 = tmp7 * tmp12
    tmp31 = tmp29 - tmp30
    tmp32 = tmp26 * tmp31
    tmp33 = tmp25 + tmp32
    tmp34 = tmp15 * tmp27
    tmp35 = tmp34 - tmp19
    tmp36 = tmp7 * tmp24
    tmp37 = tmp35 - tmp36
    tmp38 = tmp26 * tmp37
    tmp39 = tmp33 + tmp38
    tl.store(out_ptr4 + (r0_1 + 512*x0), tmp39, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nw/cnwhvvnqmehfflpkb2sciw5vp4ofpbwviwcijq7mylt2wzv5alw7.py
# Topologically Sorted Source Nodes: [view_76, mul_91, sum_9, sum_10, view_85, mul_102, sum_15, sum_16], Original ATen: [aten.view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_102 => mul_102
#   mul_91 => mul_91
#   sum_10 => sum_10
#   sum_15 => sum_15
#   sum_16 => sum_16
#   sum_9 => sum_9
#   view_76 => view_76
#   view_85 => view_85
# Graph fragment:
#   %mm_5 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %mul_58 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=mul_58]
#   %mm_9 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %view_76 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 512]), kwargs = {})
#   %mul_91 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_76, %mul_58), kwargs = {})
#   %sum_9 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_91, [0, 1]), kwargs = {})
#   %sum_10 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_76, [0, 1]), kwargs = {})
#   %view_85 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 32, 512]), kwargs = {})
#   %mul_102 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_85, %mul_58), kwargs = {})
#   %sum_15 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_102, [0, 1]), kwargs = {})
#   %sum_16 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_85, [0, 1]), kwargs = {})
#   return %sum_9,%sum_10,%sum_15,%sum_16
triton_per_fused_native_layer_norm_backward_view_8 = async_compile.triton('triton_per_fused_native_layer_norm_backward_view_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 409600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_backward_view_8(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp11 = tl.load(in_ptr2 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp12 = tmp11 * tmp1
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp17 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
    tl.store(out_ptr1 + (x0), tmp10, xmask)
    tl.store(out_ptr2 + (x0), tmp16, xmask)
    tl.store(out_ptr3 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w7/cw7hntrowrwjsbofmgxzeade5efiuvgng6py5sw5ihbedte3vrw6.py
# Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2, view_82, view_83, sum_12], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
# Source node to ATen node mapping:
#   cat_25 => cat_25
#   clone_2 => clone_2
#   permute_54 => permute_54
#   sum_12 => sum_12
#   view_82 => view_82
#   view_83 => view_83
# Graph fragment:
#   %clone_2 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0" = PlaceHolder[target=clone_2]
#   %cat_25 : Tensor "f32[2, 8, 32, 192][49152, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_67, %add_66, %getitem_70], 3), kwargs = {})
#   %permute_54 : Tensor "f32[2, 32, 8, 192][49152, 192, 6144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%cat_25, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_54,), kwargs = {memory_format: torch.contiguous_format})
#   %view_82 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [2, 32, 1536]), kwargs = {})
#   %view_83 : Tensor "f32[64, 1536][1536, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%view_82, [64, 1536]), kwargs = {})
#   %sum_12 : Tensor "f32[1, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_83, [0], True), kwargs = {})
#   return %sum_12
triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9 = async_compile.triton('triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 405504, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1536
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
    tmp0 = tl.load(in_ptr0 + (x0 + 1536*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jo/cjodagqwde2b3vrovbfuirlf7bhhy2xnzhdviuqudheqxol7lawj.py
# Topologically Sorted Source Nodes: [ge, lt, bitwise_and_2, ne_1, bitwise_and_3, unsqueeze_24, full_default_61, _unsafe_masked_index_put_accumulate], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate => _unsafe_masked_index_put_accumulate
#   bitwise_and_2 => bitwise_and_2
#   bitwise_and_3 => bitwise_and_3
#   full_default_61 => full_default_61
#   ge => ge
#   lt => lt
#   ne_1 => ne_1
#   unsqueeze_24 => unsqueeze_24
# Graph fragment:
#   %ge : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%primals_1, 0), kwargs = {})
#   %lt : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%primals_1, 50304), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %lt), kwargs = {})
#   %ne_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%primals_1, -1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %ne_1), kwargs = {})
#   %unsqueeze_24 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_3, -1), kwargs = {})
#   %full_default_61 : Tensor "f32[50304, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([50304, 512], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[50304, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_61, %unsqueeze_24, [%primals_1], %add_118), kwargs = {})
#   return %_unsafe_masked_index_put_accumulate
triton_poi_fused_embedding_dense_backward_10 = async_compile.triton('triton_poi_fused_embedding_dense_backward_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_embedding_dense_backward_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 206045184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_10(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25755648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i3/ci3r33ai5xxn3s74r5gfsgyhz76y2edghsumbcfd2wjqpprloclt.py
# Topologically Sorted Source Nodes: [view_151, mul_211, mul_212, sum_67, layer_norm, mul_213, sum_68, mul_214, sub_49, sub_50, div_11, mul_215, add_111, view_160, mul_222, mul_223, sum_73, mul_224, sum_74, mul_225, sub_52, sub_53, mul_226, add_118, ge, lt, bitwise_and_2, ne_1, bitwise_and_3, unsqueeze_24, full_default_61, _unsafe_masked_index_put_accumulate], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm, aten.add, aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _unsafe_masked_index_put_accumulate => _unsafe_masked_index_put_accumulate
#   add_111 => add_111
#   add_118 => add_118
#   bitwise_and_2 => bitwise_and_2
#   bitwise_and_3 => bitwise_and_3
#   div_11 => div_11
#   full_default_61 => full_default_61
#   ge => ge
#   layer_norm => mul_3, sub_2
#   lt => lt
#   mul_211 => mul_211
#   mul_212 => mul_212
#   mul_213 => mul_213
#   mul_214 => mul_214
#   mul_215 => mul_215
#   mul_222 => mul_222
#   mul_223 => mul_223
#   mul_224 => mul_224
#   mul_225 => mul_225
#   mul_226 => mul_226
#   ne_1 => ne_1
#   sub_49 => sub_49
#   sub_50 => sub_50
#   sub_52 => sub_52
#   sub_53 => sub_53
#   sum_67 => sum_67
#   sum_68 => sum_68
#   sum_73 => sum_73
#   sum_74 => sum_74
#   unsqueeze_24 => unsqueeze_24
#   view_151 => view_151
#   view_160 => view_160
# Graph fragment:
#   %mm_45 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_45]
#   %primals_10 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_10]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=embedding]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %mm_49 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %primals_4 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=primals_4]
#   %add_108 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_108]
#   %sum_67 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_67]
#   %sum_68 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_68]
#   %sum_73 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_73]
#   %sum_74 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=sum_74]
#   %primals_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %add_118 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_118]
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[50304, 512][512, 1]cuda:0" = PlaceHolder[target=_unsafe_masked_index_put_accumulate]
#   %view_151 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_45, [2, 32, 512]), kwargs = {})
#   %mul_211 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_151, %primals_10), kwargs = {})
#   %mul_212 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_211, 512), kwargs = {})
#   %sum_67 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_211, [2], True), kwargs = {})
#   %sub_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt), kwargs = {})
#   %mul_213 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_211, %mul_3), kwargs = {})
#   %sum_68 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_213, [2], True), kwargs = {})
#   %mul_214 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %sum_68), kwargs = {})
#   %sub_49 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_212, %sum_67), kwargs = {})
#   %sub_50 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_49, %mul_214), kwargs = {})
#   %div_11 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 512), kwargs = {})
#   %mul_215 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_11, %sub_50), kwargs = {})
#   %add_111 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_108, %mul_215), kwargs = {})
#   %view_160 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 32, 512]), kwargs = {})
#   %mul_222 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_160, %primals_4), kwargs = {})
#   %mul_223 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_222, 512), kwargs = {})
#   %sum_73 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_222, [2], True), kwargs = {})
#   %mul_224 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_222, %mul_3), kwargs = {})
#   %sum_74 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_224, [2], True), kwargs = {})
#   %mul_225 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %sum_74), kwargs = {})
#   %sub_52 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_223, %sum_73), kwargs = {})
#   %sub_53 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_52, %mul_225), kwargs = {})
#   %mul_226 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_11, %sub_53), kwargs = {})
#   %add_118 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_111, %mul_226), kwargs = {})
#   %ge : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%primals_1, 0), kwargs = {})
#   %lt : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%primals_1, 50304), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %lt), kwargs = {})
#   %ne_1 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%primals_1, -1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %ne_1), kwargs = {})
#   %unsqueeze_24 : Tensor "b8[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_3, -1), kwargs = {})
#   %full_default_61 : Tensor "f32[50304, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([50304, 512], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %_unsafe_masked_index_put_accumulate : Tensor "f32[50304, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_masked_index_put_accumulate.default](args = (%full_default_61, %unsqueeze_24, [%primals_1], %add_118), kwargs = {})
#   return %sum_67,%sum_68,%sum_73,%sum_74,%add_118,%buf182
triton_per_fused_add_embedding_dense_backward_native_layer_norm_native_layer_norm_backward_view_11 = async_compile.triton('triton_per_fused_add_embedding_dense_backward_native_layer_norm_native_layer_norm_backward_view_11', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*i64', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_dense_backward_native_layer_norm_native_layer_norm_backward_view_11', 'mutated_arg_names': ['out_ptr5'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': True, 'num_load': 9, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 1024, 'r0_': 528384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_dense_backward_native_layer_norm_native_layer_norm_backward_view_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr5 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp18 = tl.load(in_ptr6 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr7 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp45 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp9 = tmp7 - tmp8
    tmp11 = tmp9 * tmp10
    tmp12 = tmp2 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp19 = tmp17 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp19 * tmp11
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(xmask, tmp25, 0)
    tmp28 = tl.sum(tmp27, 1)[:, None].to(tl.float32)
    tmp30 = tl.full([1, 1], 0.001953125, tl.float32)
    tmp31 = tmp10 * tmp30
    tmp32 = tl.full([1, 1], 512.0, tl.float32)
    tmp33 = tmp2 * tmp32
    tmp34 = tmp33 - tmp6
    tmp35 = tmp11 * tmp16
    tmp36 = tmp34 - tmp35
    tmp37 = tmp31 * tmp36
    tmp38 = tmp29 + tmp37
    tmp39 = tmp19 * tmp32
    tmp40 = tmp39 - tmp23
    tmp41 = tmp11 * tmp28
    tmp42 = tmp40 - tmp41
    tmp43 = tmp31 * tmp42
    tmp44 = tmp38 + tmp43
    tmp46 = tl.full([1, 1], 50303, tl.int64)
    tmp47 = tl.minimum(tmp46, tmp45, tl.PropagateNan.ALL)
    tmp48 = tl.full([1, 1], -50304, tl.int64)
    tmp49 = tl.maximum(tmp48, tmp47, tl.PropagateNan.ALL)
    tmp50 = (tl.full([1, 1], 50304, tl.int32)).to(tl.int32)
    tmp51 = tmp49 + tmp50
    tmp52 = tmp49 < 0
    tmp53 = tl.where(tmp52, tmp51, tmp49)
    tmp54 = tl.full([1, 1], 0, tl.int64)
    tmp55 = tmp45 >= tmp54
    tmp56 = tl.full([1, 1], 50304, tl.int64)
    tmp57 = tmp45 < tmp56
    tmp58 = tmp55 & tmp57
    tmp59 = tl.full([1, 1], -1, tl.int64)
    tmp60 = tmp45 != tmp59
    tmp61 = tmp58 & tmp60
    tmp62 = tl.full([1, 1], 0.0, tl.float32)
    tmp63 = tl.where(tmp61, tmp44, tmp62)
    tl.atomic_add(out_ptr5 + (tl.broadcast_to(r0_1 + 512*tmp53, [XBLOCK, R0_BLOCK])), tmp63, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zn/cznnfdnbvz5asdosvt7jlsg2dvdnyejzuecsmcunlddwqxpvzzbh.py
# Topologically Sorted Source Nodes: [view_151, layer_norm, mul_216, sum_69, sum_70, view_160, mul_227, sum_75, sum_76], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   layer_norm => mul_3, sub_2
#   mul_216 => mul_216
#   mul_227 => mul_227
#   sum_69 => sum_69
#   sum_70 => sum_70
#   sum_75 => sum_75
#   sum_76 => sum_76
#   view_151 => view_151
#   view_160 => view_160
# Graph fragment:
#   %mm_45 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_45]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=embedding]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %mm_49 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %view_151 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_45, [2, 32, 512]), kwargs = {})
#   %sub_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt), kwargs = {})
#   %mul_216 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_151, %mul_3), kwargs = {})
#   %sum_69 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_216, [0, 1]), kwargs = {})
#   %sum_70 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_151, [0, 1]), kwargs = {})
#   %view_160 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 32, 512]), kwargs = {})
#   %mul_227 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_160, %mul_3), kwargs = {})
#   %sum_75 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_227, [0, 1]), kwargs = {})
#   %sum_76 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_160, [0, 1]), kwargs = {})
#   return %sum_69,%sum_75,%sum_70,%sum_76
triton_per_fused_native_layer_norm_native_layer_norm_backward_view_12 = async_compile.triton('triton_per_fused_native_layer_norm_native_layer_norm_backward_view_12', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_native_layer_norm_backward_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 409600, 'r0_': 512}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_native_layer_norm_backward_view_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0 + 512*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 - tmp2
    tmp5 = tmp3 * tmp4
    tmp6 = tmp0 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp12 = tmp11 * tmp5
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp17 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(xmask, tmp21, 0)
    tmp24 = tl.sum(tmp23, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr1 + (x0), tmp16, xmask)
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr3 + (x0), tmp24, xmask)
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
        primals_1, primals_3, primals_4, primals_6, primals_8, primals_10, primals_12, primals_14, primals_16, primals_18, primals_20, primals_22, primals_24, primals_26, primals_28, primals_30, primals_32, primals_34, primals_36, primals_38, primals_40, primals_42, primals_44, primals_46, primals_48, primals_50, primals_52, primals_54, primals_56, primals_58, primals_60, primals_62, primals_64, primals_66, primals_68, primals_70, primals_72, primals_74, primals_76, primals_78, embedding, getitem_1, rsqrt, view_1, getitem_4, cat_3, cat_4, where, getitem_5, getitem_6, getitem_7, getitem_8, view_8, addmm_2, view_10, mul_14, view_12, getitem_15, cat_7, cat_8, getitem_16, getitem_17, getitem_18, getitem_19, view_19, addmm_6, view_21, mul_25, view_23, getitem_26, cat_11, cat_12, getitem_27, getitem_28, getitem_29, getitem_30, view_30, addmm_10, view_32, mul_36, view_34, getitem_37, cat_15, cat_16, getitem_38, getitem_39, getitem_40, getitem_41, view_41, addmm_14, view_43, mul_47, view_45, getitem_48, cat_19, cat_20, getitem_49, getitem_50, getitem_51, getitem_52, view_52, addmm_18, view_54, mul_58, view_56, getitem_59, cat_23, cat_24, getitem_60, getitem_61, getitem_62, getitem_63, view_63, addmm_22, view_65, mul_69, view_67, div, div_1, div_3, div_5, div_7, div_9, tangents_1 = args
        args.clear()
        assert_size_stride_grouped((tangents_1, view_67), ((2, 32, 50304), (64, 512)), ((1609728, 50304, 1), (512, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            tangents_1 = copy_if_misaligned(tangents_1)
            buf0 = empty_strided_cuda((50304, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_69, permute_37, mm_1], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(tangents_1, (50304, 64), (1, 50304), 0), view_67, out=buf0)
            del view_67
            assert_size_stride(primals_78, (50304, 512), (512, 1), 'input')
            buf1 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_69, logits, permute_39, mm_2], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(tangents_1, (64, 50304), (50304, 1), 0), primals_78, out=buf1)
            del primals_78
            del tangents_1
            assert_size_stride_grouped((primals_76, mul_69, div), ((512, ), (2, 32, 512), (2, 32, 1)), ((1, ), (16384, 512, 1), (32, 1, 1)), 'input')
            buf4 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_70, mul_72, mul_73, sum_1, mul_74, sum_2, mul_75, sub_16, sub_17, mul_76], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_0.run(buf1, primals_76, mul_69, div, buf4, 64, 512, stream=raw_stream0)
            del div
            del primals_76
            buf5 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf6 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_70, mul_77, sum_3, sum_4], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_1.run(buf1, mul_69, buf5, buf6, 512, 64, stream=raw_stream0)
            del mul_69
            assert_size_stride(primals_74, (512, 2048), (2048, 1), 'input')
            buf7 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_71, hidden_states_23, permute_41, mm_3], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf4, (64, 512), (512, 1), 0), primals_74, out=buf7)
            del primals_74
            assert_size_stride(view_65, (64, 2048), (2048, 1), 'input')
            buf8 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_71, permute_42, mm_4], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf4, (512, 64), (1, 512), 0), view_65, out=buf8)
            del view_65
            buf9 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf20 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_71, sum_5, sum_11], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf4, buf9, buf20, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_22, (64, 2048), (2048, 1), 'input')
            buf10 = reinterpret_tensor(buf7, (2, 32, 2048), (65536, 2048, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf10, addmm_22, 131072, stream=raw_stream0)
            del addmm_22
            assert_size_stride(primals_72, (2048, 512), (512, 1), 'input')
            buf11 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84, view_74, permute_45, mm_5], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf10, (64, 2048), (2048, 1), 0), primals_72, out=buf11)
            del primals_72
            assert_size_stride(view_63, (64, 512), (512, 1), 'input')
            buf12 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84, view_74, permute_46, mm_6], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf10, (2048, 64), (1, 2048), 0), view_63, out=buf12)
            del view_63
            buf13 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_73, hidden_states_21, hidden_states_22, mul_79, mul_80, mul_81, exp, mul_82, mul_83, add_60, mul_84, view_74, sum_6], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf10, buf13, 2048, 64, stream=raw_stream0)
            assert_size_stride(primals_68, (512, 512), (512, 1), 'input')
            buf18 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_71, attn_output_34, permute_49, mm_7], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf4, (64, 512), (512, 1), 0), primals_68, out=buf18)
            del primals_68
            assert_size_stride_grouped((cat_23, cat_24, getitem_59, where, getitem_60, getitem_61, getitem_62, getitem_63), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 1, 32, 32), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (1024, 1024, 32, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [view_79, view_80, permute_53, attn_output, _scaled_dot_product_efficient_attention_backward], Original ATen: [aten.view, aten.transpose, aten.expand, aten._scaled_dot_product_efficient_attention_backward]
            buf21 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf18, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_23, cat_24, getitem_59, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_60, getitem_61, getitem_62, getitem_63, 0.0, [True, True, True, False], scale=0.125)
            del cat_23
            del cat_24
            del getitem_59
            del getitem_61
            del getitem_62
            del getitem_63
            buf24 = buf21[2]
            assert_tensor_metadata(buf24, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf24, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf23 = buf21[1]
            assert_tensor_metadata(buf23, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf23, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_size_stride(primals_3, (8, ), (1, ), 'input')
            buf25 = reinterpret_tensor(buf18, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [slice_52, slice_53, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, mul_92, slice_56, slice_57, neg_12, full_default_13, add_62, cos_1, cos_3, mul_93, add_63, full_default_17, add_66], Original ATen: [aten.slice, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.neg, aten.slice_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf23, primals_3, buf25, 32768, stream=raw_stream0)
            buf22 = buf21[0]
            assert_tensor_metadata(buf22, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf22, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf21
            buf26 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [slice_54, slice_55, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, mul_94, slice_58, slice_59, neg_13, add_64, mul_95, add_65, full_default_17, add_67], Original ATen: [aten.slice, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf22, primals_3, buf26, 32768, stream=raw_stream0)
            del buf22
            buf27 = empty_strided_cuda((2, 32, 8, 192), (49152, 1536, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf26, buf25, buf24, buf27, 98304, stream=raw_stream0)
            del buf24
            assert_size_stride(primals_66, (1536, 512), (512, 1), 'input')
            buf28 = reinterpret_tensor(buf26, (64, 512), (512, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2, view_82, view_83, linear_20, permute_55, mm_9], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 1536), (1536, 1), 0), primals_66, out=buf28)
            del primals_66
            assert_size_stride_grouped((primals_70, mul_58, primals_64, div_1), ((512, ), (2, 32, 512), (512, ), (2, 32, 1)), ((1, ), (16384, 512, 1), (1, ), (32, 1, 1)), 'input')
            buf35 = reinterpret_tensor(buf25, (2, 32, 512), (16384, 512, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [view_76, mul_86, mul_87, sum_7, mul_88, sum_8, mul_89, sub_19, sub_20, mul_90, add_61, view_85, mul_97, mul_98, sum_13, mul_99, sum_14, mul_100, sub_22, sub_23, mul_101, add_68], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_7.run(buf11, primals_70, mul_58, buf28, primals_64, buf4, div_1, buf35, 64, 512, stream=raw_stream0)
            del div_1
            del primals_64
            del primals_70
            buf16 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf17 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf33 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf34 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_76, mul_91, sum_9, sum_10, view_85, mul_102, sum_15, sum_16], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_8.run(buf11, mul_58, buf28, buf16, buf17, buf33, buf34, 512, 64, stream=raw_stream0)
            del buf11
            del mul_58
            buf19 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_71, permute_42, transpose_11, reshape_11, attn_output_34, mm_8], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf4, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_60, (64, 512), (512, 1), 0), out=buf19)
            del getitem_60
            assert_size_stride(view_56, (64, 512), (512, 1), 'input')
            buf29 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2, view_82, view_83, permute_56, mm_10], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf27, (1536, 64), (1, 1536), 0), view_56, out=buf29)
            del view_56
            buf30 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_25, permute_54, clone_2, view_82, view_83, sum_12], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf27, buf30, 1536, 64, stream=raw_stream0)
            assert_size_stride(primals_62, (512, 2048), (2048, 1), 'input')
            buf36 = reinterpret_tensor(buf10, (64, 2048), (2048, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [view_86, hidden_states_19, permute_59, mm_11], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf35, (64, 512), (512, 1), 0), primals_62, out=buf36)
            del primals_62
            assert_size_stride(view_54, (64, 2048), (2048, 1), 'input')
            buf37 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_86, permute_60, mm_12], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf35, (512, 64), (1, 512), 0), view_54, out=buf37)
            del view_54
            buf38 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf49 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_86, sum_17, sum_23], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf35, buf38, buf49, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_18, (64, 2048), (2048, 1), 'input')
            buf39 = reinterpret_tensor(buf36, (2, 32, 2048), (65536, 2048, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [view_88, hidden_states_17, hidden_states_18, mul_104, mul_105, mul_106, exp_1, mul_107, mul_108, add_70, mul_109], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf39, addmm_18, 131072, stream=raw_stream0)
            del addmm_18
            assert_size_stride(primals_60, (2048, 512), (512, 1), 'input')
            buf40 = reinterpret_tensor(buf4, (64, 512), (512, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [view_88, hidden_states_17, hidden_states_18, mul_104, mul_105, mul_106, exp_1, mul_107, mul_108, add_70, mul_109, view_89, permute_63, mm_13], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf39, (64, 2048), (2048, 1), 0), primals_60, out=buf40)
            del primals_60
            assert_size_stride(view_52, (64, 512), (512, 1), 'input')
            buf41 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_88, hidden_states_17, hidden_states_18, mul_104, mul_105, mul_106, exp_1, mul_107, mul_108, add_70, mul_109, view_89, permute_64, mm_14], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf39, (2048, 64), (1, 2048), 0), view_52, out=buf41)
            del view_52
            buf42 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_88, hidden_states_17, hidden_states_18, mul_104, mul_105, mul_106, exp_1, mul_107, mul_108, add_70, mul_109, view_89, sum_18], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf39, buf42, 2048, 64, stream=raw_stream0)
            assert_size_stride(primals_56, (512, 512), (512, 1), 'input')
            buf47 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [view_86, attn_output_28, permute_67, mm_15], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf35, (64, 512), (512, 1), 0), primals_56, out=buf47)
            del primals_56
            assert_size_stride_grouped((cat_19, cat_20, getitem_48, getitem_49, getitem_50, getitem_51, getitem_52), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [attn_output, view_94, view_95, permute_71, _scaled_dot_product_efficient_attention_backward_1], Original ATen: [aten.expand, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf50 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf47, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_19, cat_20, getitem_48, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_49, getitem_50, getitem_51, getitem_52, 0.0, [True, True, True, False], scale=0.125)
            del cat_19
            del cat_20
            del getitem_48
            del getitem_50
            del getitem_51
            del getitem_52
            buf53 = buf50[2]
            assert_tensor_metadata(buf53, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf53, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf52 = buf50[1]
            assert_tensor_metadata(buf52, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf52, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf54 = reinterpret_tensor(buf47, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_60, slice_61, mul_117, slice_64, slice_65, neg_14, add_72, mul_118, add_73, add_76], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf52, primals_3, buf54, 32768, stream=raw_stream0)
            buf51 = buf50[0]
            assert_tensor_metadata(buf51, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf51, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf50
            buf55 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_62, slice_63, mul_119, slice_66, slice_67, neg_15, add_74, mul_120, add_75, add_77], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf51, primals_3, buf55, 32768, stream=raw_stream0)
            del buf51
            buf56 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [cat_26, permute_72, clone_3], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf55, buf54, buf53, buf56, 98304, stream=raw_stream0)
            del buf53
            assert_size_stride(primals_54, (1536, 512), (512, 1), 'input')
            buf57 = reinterpret_tensor(buf55, (64, 512), (512, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [cat_26, permute_72, clone_3, view_97, view_98, linear_16, permute_73, mm_17], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf56, (64, 1536), (1536, 1), 0), primals_54, out=buf57)
            del primals_54
            assert_size_stride_grouped((primals_58, mul_47, primals_52, div_3), ((512, ), (2, 32, 512), (512, ), (2, 32, 1)), ((1, ), (16384, 512, 1), (1, ), (32, 1, 1)), 'input')
            buf64 = reinterpret_tensor(buf54, (2, 32, 512), (16384, 512, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [view_91, mul_111, mul_112, sum_19, mul_113, sum_20, mul_114, sub_25, sub_26, mul_115, add_71, view_100, mul_122, mul_123, sum_25, mul_124, sum_26, mul_125, sub_28, sub_29, mul_126, add_78], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_7.run(buf40, primals_58, mul_47, buf57, primals_52, buf35, div_3, buf64, 64, 512, stream=raw_stream0)
            del div_3
            del primals_52
            del primals_58
            buf45 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf46 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf62 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf63 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_91, mul_116, sum_21, sum_22, view_100, mul_127, sum_27, sum_28], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_8.run(buf40, mul_47, buf57, buf45, buf46, buf62, buf63, 512, 64, stream=raw_stream0)
            del buf40
            del mul_47
            buf48 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_86, permute_60, transpose_9, reshape_9, attn_output_28, mm_16], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf35, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_49, (64, 512), (512, 1), 0), out=buf48)
            del getitem_49
            assert_size_stride(view_45, (64, 512), (512, 1), 'input')
            buf58 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_26, permute_72, clone_3, view_97, view_98, permute_74, mm_18], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf56, (1536, 64), (1, 1536), 0), view_45, out=buf58)
            del view_45
            buf59 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_26, permute_72, clone_3, view_97, view_98, sum_24], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf56, buf59, 1536, 64, stream=raw_stream0)
            assert_size_stride(primals_50, (512, 2048), (2048, 1), 'input')
            buf65 = reinterpret_tensor(buf39, (64, 2048), (2048, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [view_101, hidden_states_15, permute_77, mm_19], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf64, (64, 512), (512, 1), 0), primals_50, out=buf65)
            del primals_50
            assert_size_stride(view_43, (64, 2048), (2048, 1), 'input')
            buf66 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_101, permute_78, mm_20], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf64, (512, 64), (1, 512), 0), view_43, out=buf66)
            del view_43
            buf67 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf78 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_101, sum_29, sum_35], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf64, buf67, buf78, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_14, (64, 2048), (2048, 1), 'input')
            buf68 = reinterpret_tensor(buf65, (2, 32, 2048), (65536, 2048, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [view_103, hidden_states_13, hidden_states_14, mul_129, mul_130, mul_131, exp_2, mul_132, mul_133, add_80, mul_134], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf68, addmm_14, 131072, stream=raw_stream0)
            del addmm_14
            assert_size_stride(primals_48, (2048, 512), (512, 1), 'input')
            buf69 = reinterpret_tensor(buf35, (64, 512), (512, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [view_103, hidden_states_13, hidden_states_14, mul_129, mul_130, mul_131, exp_2, mul_132, mul_133, add_80, mul_134, view_104, permute_81, mm_21], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf68, (64, 2048), (2048, 1), 0), primals_48, out=buf69)
            del primals_48
            assert_size_stride(view_41, (64, 512), (512, 1), 'input')
            buf70 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_103, hidden_states_13, hidden_states_14, mul_129, mul_130, mul_131, exp_2, mul_132, mul_133, add_80, mul_134, view_104, permute_82, mm_22], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf68, (2048, 64), (1, 2048), 0), view_41, out=buf70)
            del view_41
            buf71 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_103, hidden_states_13, hidden_states_14, mul_129, mul_130, mul_131, exp_2, mul_132, mul_133, add_80, mul_134, view_104, sum_30], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf68, buf71, 2048, 64, stream=raw_stream0)
            assert_size_stride(primals_44, (512, 512), (512, 1), 'input')
            buf76 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [view_101, attn_output_22, permute_85, mm_23], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf64, (64, 512), (512, 1), 0), primals_44, out=buf76)
            del primals_44
            assert_size_stride_grouped((cat_15, cat_16, getitem_37, getitem_38, getitem_39, getitem_40, getitem_41), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [attn_output, view_109, view_110, permute_89, _scaled_dot_product_efficient_attention_backward_2], Original ATen: [aten.expand, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf79 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf76, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_15, cat_16, getitem_37, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_38, getitem_39, getitem_40, getitem_41, 0.0, [True, True, True, False], scale=0.125)
            del cat_15
            del cat_16
            del getitem_37
            del getitem_39
            del getitem_40
            del getitem_41
            buf82 = buf79[2]
            assert_tensor_metadata(buf82, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf82, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf81 = buf79[1]
            assert_tensor_metadata(buf81, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf81, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf83 = reinterpret_tensor(buf76, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_68, slice_69, mul_142, slice_72, slice_73, neg_16, add_82, mul_143, add_83, add_86], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf81, primals_3, buf83, 32768, stream=raw_stream0)
            buf80 = buf79[0]
            assert_tensor_metadata(buf80, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf80, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf79
            buf84 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_70, slice_71, mul_144, slice_74, slice_75, neg_17, add_84, mul_145, add_85, add_87], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf80, primals_3, buf84, 32768, stream=raw_stream0)
            del buf80
            buf85 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [cat_27, permute_90, clone_4], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf84, buf83, buf82, buf85, 98304, stream=raw_stream0)
            del buf82
            assert_size_stride(primals_42, (1536, 512), (512, 1), 'input')
            buf86 = reinterpret_tensor(buf84, (64, 512), (512, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [cat_27, permute_90, clone_4, view_112, view_113, linear_12, permute_91, mm_25], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf85, (64, 1536), (1536, 1), 0), primals_42, out=buf86)
            del primals_42
            assert_size_stride_grouped((primals_46, mul_36, primals_40, div_5), ((512, ), (2, 32, 512), (512, ), (2, 32, 1)), ((1, ), (16384, 512, 1), (1, ), (32, 1, 1)), 'input')
            buf93 = reinterpret_tensor(buf83, (2, 32, 512), (16384, 512, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [view_106, mul_136, mul_137, sum_31, mul_138, sum_32, mul_139, sub_31, sub_32, mul_140, add_81, view_115, mul_147, mul_148, sum_37, mul_149, sum_38, mul_150, sub_34, sub_35, mul_151, add_88], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_7.run(buf69, primals_46, mul_36, buf86, primals_40, buf64, div_5, buf93, 64, 512, stream=raw_stream0)
            del div_5
            del primals_40
            del primals_46
            buf74 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf75 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf91 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf92 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_106, mul_141, sum_33, sum_34, view_115, mul_152, sum_39, sum_40], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_8.run(buf69, mul_36, buf86, buf74, buf75, buf91, buf92, 512, 64, stream=raw_stream0)
            del buf69
            del mul_36
            buf77 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_101, permute_78, transpose_7, reshape_7, attn_output_22, mm_24], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf64, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_38, (64, 512), (512, 1), 0), out=buf77)
            del getitem_38
            assert_size_stride(view_34, (64, 512), (512, 1), 'input')
            buf87 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_27, permute_90, clone_4, view_112, view_113, permute_92, mm_26], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf85, (1536, 64), (1, 1536), 0), view_34, out=buf87)
            del view_34
            buf88 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_27, permute_90, clone_4, view_112, view_113, sum_36], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf85, buf88, 1536, 64, stream=raw_stream0)
            assert_size_stride(primals_38, (512, 2048), (2048, 1), 'input')
            buf94 = reinterpret_tensor(buf68, (64, 2048), (2048, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [view_116, hidden_states_11, permute_95, mm_27], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf93, (64, 512), (512, 1), 0), primals_38, out=buf94)
            del primals_38
            assert_size_stride(view_32, (64, 2048), (2048, 1), 'input')
            buf95 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_116, permute_96, mm_28], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf93, (512, 64), (1, 512), 0), view_32, out=buf95)
            del view_32
            buf96 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf107 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_116, sum_41, sum_47], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf93, buf96, buf107, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_10, (64, 2048), (2048, 1), 'input')
            buf97 = reinterpret_tensor(buf94, (2, 32, 2048), (65536, 2048, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [view_118, hidden_states_9, hidden_states_10, mul_154, mul_155, mul_156, exp_3, mul_157, mul_158, add_90, mul_159], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf97, addmm_10, 131072, stream=raw_stream0)
            del addmm_10
            assert_size_stride(primals_36, (2048, 512), (512, 1), 'input')
            buf98 = reinterpret_tensor(buf64, (64, 512), (512, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [view_118, hidden_states_9, hidden_states_10, mul_154, mul_155, mul_156, exp_3, mul_157, mul_158, add_90, mul_159, view_119, permute_99, mm_29], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf97, (64, 2048), (2048, 1), 0), primals_36, out=buf98)
            del primals_36
            assert_size_stride(view_30, (64, 512), (512, 1), 'input')
            buf99 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_118, hidden_states_9, hidden_states_10, mul_154, mul_155, mul_156, exp_3, mul_157, mul_158, add_90, mul_159, view_119, permute_100, mm_30], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf97, (2048, 64), (1, 2048), 0), view_30, out=buf99)
            del view_30
            buf100 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_118, hidden_states_9, hidden_states_10, mul_154, mul_155, mul_156, exp_3, mul_157, mul_158, add_90, mul_159, view_119, sum_42], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf97, buf100, 2048, 64, stream=raw_stream0)
            assert_size_stride(primals_32, (512, 512), (512, 1), 'input')
            buf105 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [view_116, attn_output_16, permute_103, mm_31], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf93, (64, 512), (512, 1), 0), primals_32, out=buf105)
            del primals_32
            assert_size_stride_grouped((cat_11, cat_12, getitem_26, getitem_27, getitem_28, getitem_29, getitem_30), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [attn_output, view_124, view_125, permute_107, _scaled_dot_product_efficient_attention_backward_3], Original ATen: [aten.expand, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf108 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf105, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_11, cat_12, getitem_26, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_27, getitem_28, getitem_29, getitem_30, 0.0, [True, True, True, False], scale=0.125)
            del cat_11
            del cat_12
            del getitem_26
            del getitem_28
            del getitem_29
            del getitem_30
            buf111 = buf108[2]
            assert_tensor_metadata(buf111, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf111, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf110 = buf108[1]
            assert_tensor_metadata(buf110, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf110, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf112 = reinterpret_tensor(buf105, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_76, slice_77, mul_167, slice_80, slice_81, neg_18, add_92, mul_168, add_93, add_96], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf110, primals_3, buf112, 32768, stream=raw_stream0)
            buf109 = buf108[0]
            assert_tensor_metadata(buf109, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf109, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf108
            buf113 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_78, slice_79, mul_169, slice_82, slice_83, neg_19, add_94, mul_170, add_95, add_97], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf109, primals_3, buf113, 32768, stream=raw_stream0)
            del buf109
            buf114 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [cat_28, permute_108, clone_5], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf113, buf112, buf111, buf114, 98304, stream=raw_stream0)
            del buf111
            assert_size_stride(primals_30, (1536, 512), (512, 1), 'input')
            buf115 = reinterpret_tensor(buf113, (64, 512), (512, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [cat_28, permute_108, clone_5, view_127, view_128, linear_8, permute_109, mm_33], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf114, (64, 1536), (1536, 1), 0), primals_30, out=buf115)
            del primals_30
            assert_size_stride_grouped((primals_34, mul_25, primals_28, div_7), ((512, ), (2, 32, 512), (512, ), (2, 32, 1)), ((1, ), (16384, 512, 1), (1, ), (32, 1, 1)), 'input')
            buf122 = reinterpret_tensor(buf112, (2, 32, 512), (16384, 512, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [view_121, mul_161, mul_162, sum_43, mul_163, sum_44, mul_164, sub_37, sub_38, mul_165, add_91, view_130, mul_172, mul_173, sum_49, mul_174, sum_50, mul_175, sub_40, sub_41, mul_176, add_98], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_7.run(buf98, primals_34, mul_25, buf115, primals_28, buf93, div_7, buf122, 64, 512, stream=raw_stream0)
            del div_7
            del primals_28
            del primals_34
            buf103 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf104 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf120 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf121 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_121, mul_166, sum_45, sum_46, view_130, mul_177, sum_51, sum_52], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_8.run(buf98, mul_25, buf115, buf103, buf104, buf120, buf121, 512, 64, stream=raw_stream0)
            del buf115
            del mul_25
            buf106 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_116, permute_96, transpose_5, reshape_5, attn_output_16, mm_32], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf93, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_27, (64, 512), (512, 1), 0), out=buf106)
            del getitem_27
            assert_size_stride(view_23, (64, 512), (512, 1), 'input')
            buf116 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_28, permute_108, clone_5, view_127, view_128, permute_110, mm_34], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf114, (1536, 64), (1, 1536), 0), view_23, out=buf116)
            del view_23
            buf117 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_28, permute_108, clone_5, view_127, view_128, sum_48], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf114, buf117, 1536, 64, stream=raw_stream0)
            assert_size_stride(primals_26, (512, 2048), (2048, 1), 'input')
            buf123 = reinterpret_tensor(buf97, (64, 2048), (2048, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [view_131, hidden_states_7, permute_113, mm_35], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf122, (64, 512), (512, 1), 0), primals_26, out=buf123)
            del primals_26
            assert_size_stride(view_21, (64, 2048), (2048, 1), 'input')
            buf124 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_131, permute_114, mm_36], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf122, (512, 64), (1, 512), 0), view_21, out=buf124)
            del view_21
            buf125 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf136 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_131, sum_53, sum_59], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf122, buf125, buf136, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_6, (64, 2048), (2048, 1), 'input')
            buf126 = reinterpret_tensor(buf123, (2, 32, 2048), (65536, 2048, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [view_133, hidden_states_5, hidden_states_6, mul_179, mul_180, mul_181, exp_4, mul_182, mul_183, add_100, mul_184], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf126, addmm_6, 131072, stream=raw_stream0)
            del addmm_6
            assert_size_stride(primals_24, (2048, 512), (512, 1), 'input')
            buf127 = reinterpret_tensor(buf93, (64, 512), (512, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [view_133, hidden_states_5, hidden_states_6, mul_179, mul_180, mul_181, exp_4, mul_182, mul_183, add_100, mul_184, view_134, permute_117, mm_37], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf126, (64, 2048), (2048, 1), 0), primals_24, out=buf127)
            del primals_24
            assert_size_stride(view_19, (64, 512), (512, 1), 'input')
            buf128 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_133, hidden_states_5, hidden_states_6, mul_179, mul_180, mul_181, exp_4, mul_182, mul_183, add_100, mul_184, view_134, permute_118, mm_38], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf126, (2048, 64), (1, 2048), 0), view_19, out=buf128)
            del view_19
            buf129 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_133, hidden_states_5, hidden_states_6, mul_179, mul_180, mul_181, exp_4, mul_182, mul_183, add_100, mul_184, view_134, sum_54], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf126, buf129, 2048, 64, stream=raw_stream0)
            assert_size_stride(primals_20, (512, 512), (512, 1), 'input')
            buf134 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [view_131, attn_output_10, permute_121, mm_39], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf122, (64, 512), (512, 1), 0), primals_20, out=buf134)
            del primals_20
            assert_size_stride_grouped((cat_7, cat_8, getitem_15, getitem_16, getitem_17, getitem_18, getitem_19), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [attn_output, view_139, view_140, permute_125, _scaled_dot_product_efficient_attention_backward_4], Original ATen: [aten.expand, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf137 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf134, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_7, cat_8, getitem_15, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_16, getitem_17, getitem_18, getitem_19, 0.0, [True, True, True, False], scale=0.125)
            del cat_7
            del cat_8
            del getitem_15
            del getitem_17
            del getitem_18
            del getitem_19
            buf140 = buf137[2]
            assert_tensor_metadata(buf140, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf140, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf139 = buf137[1]
            assert_tensor_metadata(buf139, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf139, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf141 = reinterpret_tensor(buf134, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_84, slice_85, mul_192, slice_88, slice_89, neg_20, add_102, mul_193, add_103, add_106], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf139, primals_3, buf141, 32768, stream=raw_stream0)
            buf138 = buf137[0]
            assert_tensor_metadata(buf138, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf138, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf137
            buf142 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_86, slice_87, mul_194, slice_90, slice_91, neg_21, add_104, mul_195, add_105, add_107], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf138, primals_3, buf142, 32768, stream=raw_stream0)
            del buf138
            buf143 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [cat_29, permute_126, clone_6], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf142, buf141, buf140, buf143, 98304, stream=raw_stream0)
            del buf140
            assert_size_stride(primals_18, (1536, 512), (512, 1), 'input')
            buf144 = reinterpret_tensor(buf142, (64, 512), (512, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [cat_29, permute_126, clone_6, view_142, view_143, linear_4, permute_127, mm_41], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf143, (64, 1536), (1536, 1), 0), primals_18, out=buf144)
            del primals_18
            assert_size_stride_grouped((primals_22, mul_14, primals_16, div_9), ((512, ), (2, 32, 512), (512, ), (2, 32, 1)), ((1, ), (16384, 512, 1), (1, ), (32, 1, 1)), 'input')
            buf151 = reinterpret_tensor(buf141, (2, 32, 512), (16384, 512, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [view_136, mul_186, mul_187, sum_55, mul_188, sum_56, mul_189, sub_43, sub_44, mul_190, add_101, view_145, mul_197, mul_198, sum_61, mul_199, sum_62, mul_200, sub_46, sub_47, mul_201, add_108], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_7.run(buf127, primals_22, mul_14, buf144, primals_16, buf122, div_9, buf151, 64, 512, stream=raw_stream0)
            del div_9
            del primals_16
            del primals_22
            buf132 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf133 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf149 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf150 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_136, mul_191, sum_57, sum_58, view_145, mul_202, sum_63, sum_64], Original ATen: [aten.view, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_8.run(buf127, mul_14, buf144, buf132, buf133, buf149, buf150, 512, 64, stream=raw_stream0)
            del buf127
            del mul_14
            buf135 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_131, permute_114, transpose_3, reshape_3, attn_output_10, mm_40], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf122, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_16, (64, 512), (512, 1), 0), out=buf135)
            del getitem_16
            assert_size_stride(view_12, (64, 512), (512, 1), 'input')
            buf145 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_29, permute_126, clone_6, view_142, view_143, permute_128, mm_42], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf143, (1536, 64), (1, 1536), 0), view_12, out=buf145)
            del view_12
            buf146 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_29, permute_126, clone_6, view_142, view_143, sum_60], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf143, buf146, 1536, 64, stream=raw_stream0)
            assert_size_stride(primals_14, (512, 2048), (2048, 1), 'input')
            buf152 = reinterpret_tensor(buf126, (64, 2048), (2048, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [view_146, hidden_states_3, permute_131, mm_43], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf151, (64, 512), (512, 1), 0), primals_14, out=buf152)
            del primals_14
            assert_size_stride(view_10, (64, 2048), (2048, 1), 'input')
            buf153 = empty_strided_cuda((512, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_146, permute_132, mm_44], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf151, (512, 64), (1, 512), 0), view_10, out=buf153)
            del view_10
            buf154 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            buf165 = empty_strided_cuda((1, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_146, sum_65, sum_71], Original ATen: [aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_sum_view_2.run(buf151, buf154, buf165, 512, 64, stream=raw_stream0)
            assert_size_stride(addmm_2, (64, 2048), (2048, 1), 'input')
            buf155 = reinterpret_tensor(buf152, (2, 32, 2048), (65536, 2048, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [view_148, hidden_states_1, hidden_states_2, mul_204, mul_205, mul_206, exp_5, mul_207, mul_208, add_110, mul_209], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_gelu_backward_view_3.run(buf155, addmm_2, 131072, stream=raw_stream0)
            del addmm_2
            assert_size_stride(primals_12, (2048, 512), (512, 1), 'input')
            buf156 = reinterpret_tensor(buf122, (64, 512), (512, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [view_148, hidden_states_1, hidden_states_2, mul_204, mul_205, mul_206, exp_5, mul_207, mul_208, add_110, mul_209, view_149, permute_135, mm_45], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf155, (64, 2048), (2048, 1), 0), primals_12, out=buf156)
            del primals_12
            assert_size_stride(view_8, (64, 512), (512, 1), 'input')
            buf157 = empty_strided_cuda((2048, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_148, hidden_states_1, hidden_states_2, mul_204, mul_205, mul_206, exp_5, mul_207, mul_208, add_110, mul_209, view_149, permute_136, mm_46], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf155, (2048, 64), (1, 2048), 0), view_8, out=buf157)
            del view_8
            buf158 = empty_strided_cuda((1, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_148, hidden_states_1, hidden_states_2, mul_204, mul_205, mul_206, exp_5, mul_207, mul_208, add_110, mul_209, view_149, sum_66], Original ATen: [aten.view, aten._unsafe_view, aten.gelu, aten.gelu_backward, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_gelu_gelu_backward_sum_view_4.run(buf155, buf158, 2048, 64, stream=raw_stream0)
            del buf155
            assert_size_stride(primals_8, (512, 512), (512, 1), 'input')
            buf163 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [view_146, attn_output_4, permute_139, mm_47], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf151, (64, 512), (512, 1), 0), primals_8, out=buf163)
            del primals_8
            assert_size_stride_grouped((cat_3, cat_4, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8), ((2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32, 64), (2, 8, 32), (), ()), ((16384, 2048, 64, 1), (16384, 2048, 64, 1), (49152, 192, 1536, 1), (16384, 64, 512, 1), (256, 32, 1), (), ()), 'input')
            # Topologically Sorted Source Nodes: [attn_output, view_154, view_155, permute_143, _scaled_dot_product_efficient_attention_backward_5], Original ATen: [aten.expand, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention_backward]
            buf166 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(reinterpret_tensor(buf163, (2, 8, 32, 64), (16384, 64, 512, 1), 0), cat_3, cat_4, getitem_4, reinterpret_tensor(where, (2, 8, 32, 32), (1024, 0, 32, 1), 0), getitem_5, getitem_6, getitem_7, getitem_8, 0.0, [True, True, True, False], scale=0.125)
            del cat_3
            del cat_4
            del getitem_4
            del getitem_6
            del getitem_7
            del getitem_8
            del where
            buf169 = buf166[2]
            assert_tensor_metadata(buf169, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf169, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf168 = buf166[1]
            assert_tensor_metadata(buf168, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf168, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            buf170 = reinterpret_tensor(buf163, (2, 8, 32, 64), (16384, 64, 512, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_92, slice_93, mul_217, slice_96, slice_97, neg_22, add_112, mul_218, add_113, add_116], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf168, primals_3, buf170, 32768, stream=raw_stream0)
            buf167 = buf166[0]
            assert_tensor_metadata(buf167, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            assert_alignment(buf167, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention_backward.default')
            del buf166
            buf171 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, sin_1, sin_3, full_default_13, cos_1, cos_3, full_default_17, slice_94, slice_95, mul_219, slice_98, slice_99, neg_23, add_114, mul_220, add_115, add_117], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice_backward, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_cat_mul_neg_slice_slice_backward_unsqueeze_5.run(buf167, primals_3, buf171, 32768, stream=raw_stream0)
            del buf167
            del primals_3
            buf172 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [cat_30, permute_144, clone_7], Original ATen: [aten.cat, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_transpose_6.run(buf171, buf170, buf169, buf172, 98304, stream=raw_stream0)
            del buf169
            del buf170
            assert_size_stride(primals_6, (1536, 512), (512, 1), 'input')
            buf173 = reinterpret_tensor(buf171, (64, 512), (512, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [cat_30, permute_144, clone_7, view_157, view_158, linear, permute_145, mm_49], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf172, (64, 1536), (1536, 1), 0), primals_6, out=buf173)
            del primals_6
            buf181 = empty_strided_cuda((50304, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [ge, lt, bitwise_and_2, ne_1, bitwise_and_3, unsqueeze_24, full_default_61, _unsafe_masked_index_put_accumulate], Original ATen: [aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_10.run(buf181, 25755648, stream=raw_stream0)
            assert_size_stride_grouped((primals_10, embedding, getitem_1, rsqrt, primals_4, primals_1), ((512, ), (2, 32, 512), (2, 32, 1), (2, 32, 1), (512, ), (2, 32)), ((1, ), (16384, 512, 1), (32, 1, 1), (32, 1, 1), (1, ), (32, 1)), 'input')
            primals_1 = copy_if_misaligned(primals_1)
            # Topologically Sorted Source Nodes: [view_151, mul_211, mul_212, sum_67, layer_norm, mul_213, sum_68, mul_214, sub_49, sub_50, div_11, mul_215, add_111, view_160, mul_222, mul_223, sum_73, mul_224, sum_74, mul_225, sub_52, sub_53, mul_226, add_118, ge, lt, bitwise_and_2, ne_1, bitwise_and_3, unsqueeze_24, full_default_61, _unsafe_masked_index_put_accumulate], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm, aten.add, aten.embedding_dense_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_dense_backward_native_layer_norm_native_layer_norm_backward_view_11.run(buf156, primals_10, embedding, getitem_1, rsqrt, buf173, primals_4, buf151, primals_1, buf181, 64, 512, stream=raw_stream0)
            del primals_1
            del primals_10
            del primals_4
            buf161 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf178 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf162 = empty_strided_cuda((512, ), (1, ), torch.float32)
            buf179 = empty_strided_cuda((512, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_151, layer_norm, mul_216, sum_69, sum_70, view_160, mul_227, sum_75, sum_76], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_native_layer_norm_backward_view_12.run(buf156, embedding, getitem_1, rsqrt, buf173, buf161, buf178, buf162, buf179, 512, 64, stream=raw_stream0)
            del buf156
            del buf173
            del embedding
            del getitem_1
            del rsqrt
            buf164 = empty_strided_cuda((512, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_146, permute_132, transpose_1, reshape_1, attn_output_4, mm_48], Original ATen: [aten.view, aten.t, aten.transpose, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf151, (512, 64), (1, 512), 0), reinterpret_tensor(getitem_5, (64, 512), (512, 1), 0), out=buf164)
            del buf151
            del getitem_5
            assert_size_stride(view_1, (64, 512), (512, 1), 'input')
            buf174 = empty_strided_cuda((1536, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_30, permute_144, clone_7, view_157, view_158, permute_146, mm_50], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf172, (1536, 64), (1, 1536), 0), view_1, out=buf174)
            del view_1
            buf175 = empty_strided_cuda((1, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cat_30, permute_144, clone_7, view_157, view_158, sum_72], Original ATen: [aten.cat, aten.transpose, aten.clone, aten._unsafe_view, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_clone_sum_transpose_view_9.run(buf172, buf175, 1536, 64, stream=raw_stream0)
            del buf172
        return (None, buf181, None, buf178, buf179, buf174, reinterpret_tensor(buf175, (1536, ), (1, ), 0), buf164, reinterpret_tensor(buf165, (512, ), (1, ), 0), buf161, buf162, buf157, reinterpret_tensor(buf158, (2048, ), (1, ), 0), buf153, reinterpret_tensor(buf154, (512, ), (1, ), 0), buf149, buf150, buf145, reinterpret_tensor(buf146, (1536, ), (1, ), 0), buf135, reinterpret_tensor(buf136, (512, ), (1, ), 0), buf132, buf133, buf128, reinterpret_tensor(buf129, (2048, ), (1, ), 0), buf124, reinterpret_tensor(buf125, (512, ), (1, ), 0), buf120, buf121, buf116, reinterpret_tensor(buf117, (1536, ), (1, ), 0), buf106, reinterpret_tensor(buf107, (512, ), (1, ), 0), buf103, buf104, buf99, reinterpret_tensor(buf100, (2048, ), (1, ), 0), buf95, reinterpret_tensor(buf96, (512, ), (1, ), 0), buf91, buf92, buf87, reinterpret_tensor(buf88, (1536, ), (1, ), 0), buf77, reinterpret_tensor(buf78, (512, ), (1, ), 0), buf74, buf75, buf70, reinterpret_tensor(buf71, (2048, ), (1, ), 0), buf66, reinterpret_tensor(buf67, (512, ), (1, ), 0), buf62, buf63, buf58, reinterpret_tensor(buf59, (1536, ), (1, ), 0), buf48, reinterpret_tensor(buf49, (512, ), (1, ), 0), buf45, buf46, buf41, reinterpret_tensor(buf42, (2048, ), (1, ), 0), buf37, reinterpret_tensor(buf38, (512, ), (1, ), 0), buf33, buf34, buf29, reinterpret_tensor(buf30, (1536, ), (1, ), 0), buf19, reinterpret_tensor(buf20, (512, ), (1, ), 0), buf16, buf17, buf12, reinterpret_tensor(buf13, (2048, ), (1, ), 0), buf8, reinterpret_tensor(buf9, (512, ), (1, ), 0), buf5, buf6, buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    primals_3 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_12 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_16 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_20 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_22 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_24 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_26 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_28 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_30 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_32 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_34 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_36 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_38 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_40 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_42 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_44 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_46 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_48 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_50 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_52 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_54 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_56 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_58 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_60 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_62 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_64 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_66 = rand_strided((1536, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_68 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_70 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_72 = rand_strided((2048, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    primals_74 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    primals_76 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_78 = rand_strided((50304, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    embedding = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_1 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    view_1 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_4 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_3 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_4 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    where = rand_strided((2, 1, 32, 32), (1024, 1024, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_5 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_6 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_7 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_8 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_8 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_2 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_10 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_14 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_12 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_15 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_7 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_8 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    getitem_16 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_17 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_18 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_19 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_19 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_6 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_21 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_25 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_23 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_26 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_11 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_12 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    getitem_27 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_28 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_29 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_30 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_30 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_10 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_32 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_36 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_34 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_37 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_15 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_16 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    getitem_38 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_39 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_40 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_41 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_41 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_14 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_43 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_47 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_45 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_48 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_19 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_20 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    getitem_49 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_50 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_51 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_52 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_52 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_18 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_54 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_58 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_56 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    getitem_59 = rand_strided((2, 8, 32, 64), (49152, 192, 1536, 1), device='cuda:0', dtype=torch.float32)
    cat_23 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    cat_24 = rand_strided((2, 8, 32, 64), (16384, 2048, 64, 1), device='cuda:0', dtype=torch.float32)
    getitem_60 = rand_strided((2, 8, 32, 64), (16384, 64, 512, 1), device='cuda:0', dtype=torch.float32)
    getitem_61 = rand_strided((2, 8, 32), (256, 32, 1), device='cuda:0', dtype=torch.float32)
    getitem_62 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    getitem_63 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    view_63 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    addmm_22 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    view_65 = rand_strided((64, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    mul_69 = rand_strided((2, 32, 512), (16384, 512, 1), device='cuda:0', dtype=torch.float32)
    view_67 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    div = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    div_1 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    div_3 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    div_5 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    div_7 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    div_9 = rand_strided((2, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((2, 32, 50304), (1609728, 50304, 1), device='cuda:0', dtype=torch.float32)
    return [primals_1, primals_3, primals_4, primals_6, primals_8, primals_10, primals_12, primals_14, primals_16, primals_18, primals_20, primals_22, primals_24, primals_26, primals_28, primals_30, primals_32, primals_34, primals_36, primals_38, primals_40, primals_42, primals_44, primals_46, primals_48, primals_50, primals_52, primals_54, primals_56, primals_58, primals_60, primals_62, primals_64, primals_66, primals_68, primals_70, primals_72, primals_74, primals_76, primals_78, embedding, getitem_1, rsqrt, view_1, getitem_4, cat_3, cat_4, where, getitem_5, getitem_6, getitem_7, getitem_8, view_8, addmm_2, view_10, mul_14, view_12, getitem_15, cat_7, cat_8, getitem_16, getitem_17, getitem_18, getitem_19, view_19, addmm_6, view_21, mul_25, view_23, getitem_26, cat_11, cat_12, getitem_27, getitem_28, getitem_29, getitem_30, view_30, addmm_10, view_32, mul_36, view_34, getitem_37, cat_15, cat_16, getitem_38, getitem_39, getitem_40, getitem_41, view_41, addmm_14, view_43, mul_47, view_45, getitem_48, cat_19, cat_20, getitem_49, getitem_50, getitem_51, getitem_52, view_52, addmm_18, view_54, mul_58, view_56, getitem_59, cat_23, cat_24, getitem_60, getitem_61, getitem_62, getitem_63, view_63, addmm_22, view_65, mul_69, view_67, div, div_1, div_3, div_5, div_7, div_9, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
